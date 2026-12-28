"""只在临时目录里用合成三角形和小图测试修复，不启动宿主或操作实际模型。"""
import contextlib
import io
import json
import os
from pathlib import Path
import runpy
import sys
import tempfile
from types import SimpleNamespace as N
import unittest
from unittest.mock import Mock, patch
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image

SCRIPTS = Path(__file__).resolve().parents[1] / ".agents/skills/xiaofeng-game-prop-production/scripts"
sys.path.insert(0, str(SCRIPTS))
import prop_tools as tools
import repair_atlas as worker
import repair_review as review
import uv_approval

with patch.dict(sys.modules, {"bpy": N(app=N(background=True)), "bmesh": N(),
                              "blender_backend.job": N(TaskDefinition=None)}):
    import repair_fbx as fbx
    from tasks.xiaofeng_prop_export import task


class Layers(list):
    @property
    def active(self):
        return self[0]


class RepairApproval(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.model = self.root / "input.glb"
        self.model.write_bytes(b"synthetic-test-input")
        self.folder = self.root / "pending/review"
        self.pending = self.folder / "review.json"
        self.receipt = self.root / "decision.json"
        runner = self.root / "backend/run_blender_task.py"
        runner.parent.mkdir()
        runner.touch()
        for module in (review, fbx, worker):
            self.enterContext(patch.object(module, "SIZE", 128))

        raw = io.BytesIO()
        Image.frombytes("RGB", (128, 128), bytes(range(256)) * 192).save(raw, format="PNG")
        self.image = Mock(size=(128, 128), packed_file=N(data=raw.getvalue()))
        self.image.name = "synthetic"
        node = N(type="TEX_IMAGE", image=self.image, inputs={"Vector": N(is_linked=False)},
                 interpolation="Linear", extension="REPEAT")
        tri = [(0.5, 0.5), (0.625, 0.5), (0.5, 0.625)]
        self.mesh = N(uv_layers=Layers([N(data=[N(uv=p) for p in tri * 2])]),
                      polygons=[N(loop_total=3, area=1, loop_indices=range(i, i+3)) for i in (0, 3)],
                      materials=[N(node_tree=N(nodes=[node]))])
        self.base = N(import_meshes=Mock(return_value=[N(data=self.mesh)]), validate_glb=Mock(),
                      write_bundle=self.bundle, export=Mock(side_effect=self.export))
        self.enterContext(patch.object(fbx, "load_local", return_value=self.base))
        self.preflight = self.enterContext(patch.object(fbx, "check_weld"))
        self.weld = self.enterContext(patch.object(fbx, "weld", return_value=0))
        self.enterContext(patch.object(fbx, "subprocess", N(run=self.pillow)))
        self.enterContext(patch.object(task, "runpy", N(run_path=lambda _: {"export": fbx.export})))
        self.enterContext(patch.object(tools, "validate"))
        self.enterContext(patch.object(tools, "subprocess", N(run=self.backend)))
        self.enterContext(patch.dict(os.environ, {"PROP_PYTHON": sys.executable,
                                                "XF_PROP_CASE_HOME": str(self.root / "cases")}))

    def test_open_mesh_is_rejected_before_request(self):
        self.preflight.side_effect = ValueError("not closed")
        with self.assertRaisesRegex(ValueError, "not closed"):
            fbx.export(self.model, self.folder, False)
        self.assertFalse(self.pending.exists())
        self.weld.assert_not_called()

    def backend(self, args, **kwargs):
        """走真实参数和任务分流，只替代后台进程通信。"""
        job = args[args.index("--job-id") + 1]
        task_id = args[args.index("--task") + 1]
        self.result = task.run(N(log=Mock()), json.loads(args[-1]))
        receipt = self.root / "outputs" / job / "result.json"
        receipt.parent.mkdir(parents=True)
        receipt.write_text(json.dumps(dict(ok=True, job_id=job, task_id=task_id)), encoding="utf-8")

    def pillow(self, args, input, **kwargs):
        stdout = io.StringIO()
        with patch.object(sys, "argv", args[4:]), patch.object(sys, "stdin", io.StringIO(input.decode())), \
                contextlib.redirect_stdout(stdout):
            runpy.run_path(args[4], run_name="__main__")
        return N(returncode=0, stdout=stdout.getvalue().encode())

    def export(self, source, dest, flat):
        self.base.write_bundle(source, dest, flat)

    def bundle(self, source, dest, flat):
        self.assertIs(self.base.import_meshes(source)[0].data, self.mesh)
        for name in ("model.blend", "model.fbx"):
            (dest / name).write_bytes(b"synthetic")
        info = dict(fbx_sha256=tools.digest(dest / "model.fbx"), textures=[])
        (dest / "export.json").write_text(json.dumps(info), encoding="utf-8")
        return ["model.blend", "model.fbx", "export.json"]

    def cli(self, name, *options):
        argv = ["prop_tools.py", "repair", str(self.model), str(self.root / name),
                "--toolbox", str(self.root), *map(str, options)]
        with patch.object(sys, "argv", argv), contextlib.redirect_stdout(io.StringIO()):
            tools.main()

    def approve_synthetic(self):
        self.cli("pending")
        ident = tools.read(self.pending)["review_id"]
        uv_approval.record(self.pending, self.receipt, ident=ident,
                           reference="unittest/synthetic", reply="本版 UV 通过")
        return tools.read(self.folder / "repair-plan.json")

    def test_review_only(self):
        original = fbx.read_uv(self.mesh)
        with patch.object(Image, "open", side_effect=AssertionError("提前打开贴图")):
            self.cli("pending")
        self.assertEqual(self.result["review"], str(self.pending))
        self.assertNotIn("fbx", self.result)
        self.assertEqual({p.name for p in self.folder.iterdir()},
                         {"review.json", "repair-plan.json", "repair-uv.svg"})
        self.assertFalse((self.root / "pending/export").exists())
        self.assertFalse((self.root / "cases").exists())
        self.base.export.assert_not_called()
        self.image.unpack.assert_not_called()
        self.weld.assert_not_called()
        np.testing.assert_array_equal(fbx.read_uv(self.mesh), original)
        doc = uv_approval.review_at(self.pending)
        self.assertEqual((doc["kind"], doc["atlas"], doc["status"]),
                         ("repair", "repair-uv0", "awaiting_user"))
        self.assertEqual(doc["model"], uv_approval.evidence(self.model))
        self.assertEqual(doc["summary"]["plan_sha256"], tools.digest(self.folder / "repair-plan.json"))
        svg = ET.parse(self.folder / "repair-uv.svg")
        self.assertEqual(len(svg.findall(".//{*}polygon")), 4)
        plan = tools.read(self.folder / "repair-plan.json")
        self.assertEqual(len(plan["moves"]), 1)
        self.assertFalse(fbx.overlap_examples(np.array(plan["uv"])))

    def test_approved_transfer_and_audit(self):
        plan = self.approve_synthetic()
        self.cli("done", "--uv-approval", self.receipt, "--no-record")
        self.assertIn("fbx", self.result)
        report = tools.read(self.root / "done/export/repair.json")
        self.assertEqual(report["review_id"], tools.read(self.pending)["review_id"])
        self.assertEqual((report["uv_pairs_before"], report["uv_pairs"], report["samples_per_face"]),
                         (1, 0, 7))
        self.assertLessEqual(report["max_abs_delta_255"], 1)
        self.assertEqual(len(report["mip_box_centroid_rgb8"][0]), 4)
        self.image.pack.assert_called_once()
        self.weld.assert_called_once_with(self.mesh)
        np.testing.assert_array_equal(fbx.read_uv(self.mesh), plan["uv"])
        self.assertEqual(self.model.read_bytes(), b"synthetic-test-input")
        self.assertFalse((self.root / "cases").exists())

    def test_technical_pass_and_review_are_not_approval(self):
        self.cli("pending")
        ident = tools.read(self.pending)["review_id"]
        with self.assertRaises(ValueError):
            uv_approval.record(self.pending, self.receipt, ident=ident,
                               reference="unittest/synthetic", reply="技术检查通过")
        with self.assertRaises(ValueError):
            self.cli("bad", "--uv-approval", self.pending)
        with self.assertRaises(ValueError):
            fbx.export(self.model, self.root, False, uv_approval=self.pending)
        plan = tools.read(self.folder / "repair-plan.json")
        with self.assertRaises(ValueError):
            worker.main(self.root, self.model, plan["source"], self.pending)
        self.assertFalse((self.root / "bad").exists())
        self.base.export.assert_not_called()
        self.image.unpack.assert_not_called()

    def test_reject_changed_inputs_and_review_material(self):
        plan = self.approve_synthetic()
        other = self.root / "other.glb"
        other.write_bytes(self.model.read_bytes())
        with self.assertRaises(ValueError):
            worker.main(self.root, other, plan["source"], self.receipt)
        for path in (self.model, self.pending, self.folder / "repair-plan.json",
                     self.folder / "repair-uv.svg"):
            before = path.read_bytes()
            with self.subTest(path=path.name), self.assertRaises(ValueError):
                path.write_bytes(before + b" ")
                self.cli("bad", "--uv-approval", self.receipt)
            path.write_bytes(before)
        self.base.export.assert_not_called()

    def test_reject_recomputed_difference_before_copying_pixels(self):
        plan = self.approve_synthetic()
        source = plan["source"]
        moves = {int(i): (dx + 1, dy) for i, (dx, dy) in plan["moves"].items()}
        with self.assertRaisesRegex(ValueError, "审核版本"):
            worker.main(self.root, self.model, source, self.receipt, expected_id="stale")
        with patch.object(worker, "place", return_value=moves), self.assertRaisesRegex(ValueError, "预案"):
            worker.main(self.root, self.model, source, self.receipt)
        (self.root / "src_0.png").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "原图"):
            worker.main(self.root, self.model, source, self.receipt)
        self.assertFalse((self.root / "dst_0.png").exists())
        self.mesh.uv_layers.active.data[-1].uv = (.5, .62501)
        with patch.object(Image, "open", side_effect=AssertionError("预案不符仍打开原图")), \
                self.assertRaisesRegex(ValueError, "预案"):
            self.cli("bad", "--uv-approval", self.receipt)
        self.image.unpack.assert_not_called()
        self.base.export.assert_not_called()

    def test_decision_swapped_between_cli_and_backend(self):
        plan = self.approve_synthetic()
        other = self.root / "other"
        other.mkdir()
        replacement = review.write_review(self.model, other, plan)
        uv_approval.record(other / "review.json", other / "decision.json", ident=replacement["review_id"],
                           reference="unittest/synthetic", reply="本版 UV 通过")

        def replace(*args):
            self.receipt.write_bytes((other / "decision.json").read_bytes())

        tools.validate.side_effect = replace
        with self.assertRaisesRegex(ValueError, "启动后台任务"):
            self.cli("bad", "--uv-approval", self.receipt)
        self.image.unpack.assert_not_called()
        self.base.export.assert_not_called()

    def test_plain_export_keeps_original_entry(self):
        dest = self.root / "plain"
        ordinary = Mock()
        loader = Mock(return_value={"export": ordinary})
        with patch.object(task, "runpy", N(run_path=loader)):
            result = task.run(N(log=Mock()), dict(input_glb=str(self.model), output_dir=str(dest)))
        self.assertEqual(Path(loader.call_args.args[0]).name, "export_fbx.py")
        ordinary.assert_called_once_with(self.model, dest, False)
        self.assertEqual(result["fbx"], str(dest / "model.fbx"))

    def test_reject_overlaps_before_review(self):
        with patch.object(fbx, "run_worker", return_value={"moves": {}}), self.assertRaisesRegex(
                ValueError, "正面积重叠"):
            self.cli("pending")
        self.assertFalse(self.pending.exists())
        self.base.export.assert_not_called()

    def test_matching_summary_cannot_replace_complete_plan(self):
        self.cli("pending")
        original = tools.read(self.pending)
        plan = tools.read(self.folder / "repair-plan.json")
        plan["uv"][-1][-1][1] += 1e-9
        changed = self.root / "changed.json"
        changed.write_text(json.dumps(plan, sort_keys=True, separators=(",", ":")), encoding="utf-8")
        extra = self.root / "other.json"
        files = dict(plan=changed, preview=self.folder / "repair-uv.svg")
        other = uv_approval.create_review("repair", self.model, review.ATLAS, files, original["summary"], extra)
        uv_approval.record(extra, self.receipt, ident=other["review_id"],
                           reference="unittest/synthetic", reply="本版 UV 通过")
        with self.assertRaisesRegex(ValueError, "预案"):
            worker.main(self.root, self.model, plan["source"], self.receipt)
        self.assertFalse((self.root / "dst_0.png").exists())

    def test_failed_sampling_stops_before_mesh_write(self):
        plan = self.approve_synthetic()
        result = dict(moves=plan["moves"], review_id=tools.read(self.pending)["review_id"],
                      samples_per_face=7, max_abs_delta_255=2)
        with patch.object(fbx, "run_worker", return_value=result), self.assertRaisesRegex(
                ValueError, "七点采样"):
            self.cli("bad", "--uv-approval", self.receipt)
        np.testing.assert_array_equal(fbx.read_uv(self.mesh), plan["source"]["uv"])
        self.image.unpack.assert_not_called()
        self.base.export.assert_not_called()

    def test_post_weld_drift_stops_export(self):
        self.approve_synthetic()

        def drift(mesh):
            mesh.uv_layers.active.data[-1].uv = (.5, .62501)
            return 0

        self.weld.side_effect = drift
        with self.assertRaisesRegex(ValueError, "最终 UV"):
            self.cli("bad", "--uv-approval", self.receipt)
        self.base.export.assert_not_called()

    def test_task_rejects_flags_instead_of_receipt(self):
        for options in (dict(repair=True, approved=True), dict(repair=True, uv_approval=True),
                        dict(repair=True, uv_review_id="stale"),
                        dict(repair=False, uv_approval=str(self.model))):
            with self.subTest(options=options), self.assertRaises(ValueError):
                task.run(None, dict(input_glb=str(self.model), output_dir=str(self.root / "bad"), **options))
        self.assertFalse((self.root / "bad").exists())
