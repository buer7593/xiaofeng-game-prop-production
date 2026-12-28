"""Local checks for the optional perceptual inspector. No GPU, host or downloads."""
import contextlib
import io
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

SCRIPTS = Path(__file__).resolve().parents[1] / ".agents/skills/xiaofeng-game-prop-production/scripts"
sys.path.insert(0, str(SCRIPTS))
import compare_views as views
import flip_review


class MatchedImages(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.before = self.root/"before"/"settings.json"
        self.after = self.root/"after"/"settings.json"
        self.regions = self.root/"regions.json"
        self.out = self.root/"metrics.json"
        self.dump(self.regions, {"detail": {
            "badge": {"box": [0, 0, .5, 1], "goal": "observe"},
            "trim": {"box": [.5, 0, 1, 1], "goal": "protect", "tolerance": 0}}})
        self.sample(self.before)
        self.sample(self.after, order=("still", "detail"))

    def dump(self, path, obj):
        path.write_text(json.dumps(obj), encoding="utf8")

    def sample(self, path, *, order=("detail", "still"), shape=(72, 44), changed=False,
               offset=0, uv="a", alpha=255, depth=False, mode="RGB"):
        path.parent.mkdir(exist_ok=True)
        frames = []
        for i, label in enumerate(order):
            if depth:
                image = Image.new("I;16", shape)
            else:
                image = Image.new(mode, shape, (24, 40, 65) if mode == "RGB" else (24, 40, 65, alpha))
                if label == "detail" and path == self.after:
                    image.putpixel((2, 3), (255, 50, 0))
                    if changed:
                        image.putpixel((58, 21), (99, 2, 12))
            file = path.parent/(str(i)+".png")
            image.save(file)
            frames.append(dict(view=label, file=file.name, sha=views.digest(file),
                               setup=dict(cam=[label, offset], lights=["key"], model=[1], world=[1],
                                          lens=50, render=["Cycles", "sRGB"])))
        self.dump(path, dict(geometry=dict(geo="g", mesh="m", norm="n", uv=uv), views=frames))

    def run_metric(self, *args, all_views=False):
        views.main([str(self.before), str(self.after), "-" if all_views else str(self.regions),
                    str(self.out), "--flip", *args])
        return views.decode(self.out)

    def mock_metric(self):
        # Test indexing and reporting independently of whether the optional wheel is installed.
        def eval_pair(a, b, kind, *, inputsRGB, applyMagma, computeMeanError, parameters):
            self.assertEqual((kind, inputsRGB, computeMeanError), ("LDR", True, True))
            self.assertEqual(a.dtype, np.float32)
            self.assertGreaterEqual(float(b.min()), 0.)
            self.assertLessEqual(float(b.max()), 1.)
            # Return a maximum at a known *screen* location. This is a test double, not a FLIP formula.
            field = np.zeros(a.shape[:2]+(1,), "f")
            if not np.array_equal(a, b):
                field[3:5, 2:5, 0] = .75
            output = field.repeat(3, axis=2) if applyMagma else field
            return output, .03, {"ppd": parameters.get("ppd", 51.25)}
        ctx = patch.dict(sys.modules, flip_evaluator=types.SimpleNamespace(evaluate=eval_pair))
        ctx.start()
        self.addCleanup(ctx.stop)
        ctx = patch("importlib.metadata.version", return_value="fixture")
        ctx.start()
        self.addCleanup(ctx.stop)

    def test_view_names_and_coordinates_not_fixed(self):
        self.mock_metric()
        r = self.run_metric("--ppd", "32.5", "--window", "3", "2", all_views=True)
        self.assertEqual(set(r["flip"]["views"]), {"still", "detail"})
        d = r["flip"]["views"]["detail"]
        self.assertAlmostEqual(d["mean"], .75*6/(72*44))
        self.assertNotEqual(d["api_mean"], d["mean"])
        self.assertEqual(d["ppd"], 32.5)
        self.assertEqual(d["window"], {"box": [2, 3, 5, 5], "mean": .75})
        self.assertIsNone(r["flip"]["views"]["still"]["peak_xy"])
        self.assertEqual(r["flip"]["views"]["still"]["mean"], 0)
        for key in ("heatmap", "error16"):
            p = self.root/r["flip"]["directory"]/d[key]["file"]
            self.assertEqual(views.digest(p), d[key]["sha256"])
            with Image.open(p) as im:
                self.assertEqual(im.size, (72,44))
                if key == "error16":
                    self.assertEqual(im.getpixel((3,4)), round(65535*.75))
                    self.assertEqual(im.getpixel((5,5)), 0)

    def test_perceptual_evidence_has_no_pass_fail(self):
        self.mock_metric()
        r = self.run_metric()
        row = r["flip"]["views"]["detail"]
        self.assertEqual(row["ppd"], 51.25)
        self.assertEqual(row["regions"]["badge"]["peak_xy"], [2,3])
        self.assertNotIn("passed", row["regions"]["trim"])
        self.assertNotIn("window", row)
        self.assertEqual(r["visual_review"], "required")
        self.assertEqual(r["issues"], [])

    def test_region_observed_even_without_peak_in_it(self):
        self.mock_metric()
        self.sample(self.after, changed=True)
        with self.assertRaises(SystemExit):
            self.run_metric()
        report = views.decode(self.out)
        self.assertEqual(report["issues"], [["detail", "trim"]])
        self.assertEqual(report["flip"]["views"]["detail"]["regions"]["trim"]["mean"], 0.)
        self.assertGreater(report["regions"]["detail"]["trim"]["peak"], 0)

    def test_rgb_only_needs_no_flip(self):
        with patch.dict(sys.modules, flip_evaluator=None):
            views.main([str(p)for p in (self.before,self.after,self.regions,self.out)])
        report = views.decode(self.out)
        self.assertNotIn("flip", report)
        self.assertEqual(report["protected_regions"], 1)

    def test_missing_wheel_never_looks_successful(self):
        with patch.dict(sys.modules, flip_evaluator=None), contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as z:
                self.run_metric()
            self.assertNotEqual(z.exception.code,0)
        self.assertFalse(self.out.exists())
        self.assertFalse((self.root/"metrics.json.flip").exists())

    def test_camera_geometry_and_image_binding(self):
        for what in ("lights", "cam", "render", "geo", "mesh", "norm", "file", "digest",
                     "duplicate", "missing", "status", "baseline"):
            with self.subTest(what=what):
                self.sample(self.after)
                doc = views.decode(self.after)
                frame = doc["views"][-1]
                if what in ("lights","cam","render"):
                    frame["setup"][what] = ["different"]
                elif what in ("geo","mesh","norm"):
                    doc["geometry"][what] = "changed"
                elif what == "file":
                    frame["file"] = "../before/1.png"
                elif what == "digest":
                    (self.after.parent/frame["file"]).write_bytes(b"invalid")
                elif what == "duplicate":
                    frame["view"] = doc["views"][0]["view"]
                elif what == "missing":
                    frame["setup"].pop("world")
                elif what == "status":
                    doc["status"] = "failed"
                else:
                    doc["baseline_sha256"] = "unrelated"
                self.dump(self.after,doc)
                with self.assertRaises(ValueError):
                    views.compare(self.before,self.after,views.decode(self.regions),allow_uv_change=True)

    def test_uv_change_deliberately_selected(self):
        self.mock_metric()
        self.sample(self.after,uv="other")
        with self.assertRaises(ValueError):
            self.run_metric()
        self.assertTrue(self.run_metric("--allow-uv-change")["uv_changed"])

    def test_no_partial_or_overwritten_output(self):
        self.mock_metric()
        for kw in ({"shape":(50,60)},{"mode":"RGBA","alpha":88},{"depth":True}):
            self.sample(self.after, **kw)
            with self.assertRaises(ValueError):
                self.run_metric()
            self.assertFalse(self.out.exists())
            self.assertFalse((self.root/"metrics.json.flip").exists())
        self.sample(self.after)
        self.out.write_text("saved",encoding="utf8")
        with self.assertRaises(FileExistsError):
            self.run_metric()
        self.assertEqual(self.out.read_text(encoding="utf8"),"saved")

    def test_invalid_options(self):
        self.mock_metric()
        for args in (("--ppd","nan"),("--ppd","0"),("--window","73","4"),("--window","5","0")):
            with self.assertRaises(ValueError):
                self.run_metric(*args)
        self.assertFalse(self.out.exists())

    def test_window_matches_brute_force(self):
        z=np.random.default_rng(512).random((9,13),dtype=np.float32)
        for w,h in ((3,2),(1,1),(9,9),(13,9)):
            expected=max(float(z[i:i+h,j:j+w].mean(dtype="d"))
                         for i in range(10-h) for j in range(14-w))
            self.assertAlmostEqual(flip_review.strongest(z,(w,h))["mean"],expected)
