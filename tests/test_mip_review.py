"""纯内存的 NPZ、PNG 端到端样例。"""
import contextlib
import io
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / ".agents" / "skills" / "xiaofeng-game-prop-production" / "scripts"))
import mip_review as mip


def npz(**arrays):
    buf = io.BytesIO()
    np.savez_compressed(buf, **arrays)
    return buf.getvalue()


def png(*points, size=(8, 8), mode="RGB"):
    buf = io.BytesIO()
    image = Image.new(mode, size)
    for x, y in points:  # 从左下数像素
        image.putpixel((x, size[1] - 1 - y), (255, 255, 255))
    image.save(buf, "PNG")
    return buf.getvalue()


def mesh(n=4):
    offsets = np.array([[0, 0], [4, 0], [1, 1], [5, 1]])[:n]
    uv = (offsets[:, None, :] + [[0, 0], [2, 0], [0, 2]]) / 8
    v = np.array([[i+x, y, 0] for i in range(n) for x, y in [(0, 0), (1, 0), (0, 1)]])
    return dict(v=v, f=np.arange(3*n).reshape(n, 3), uv=uv, poly=np.arange(n)*10+10)


def points():
    return dict(tri=[0, 0, 1], bary=[[.5, .25, .25]] * 3, view=[11, 11, 27])


class MipReviewTests(unittest.TestCase):
    def setUp(self):
        self.files = dict(a=npz(**mesh()), b=npz(**mesh()), x=png((1, 1)), y=png((5, 1)),
                          rays=npz(**points()))
        self.reader = patch.object(Path, "open", lambda path, mode: io.BytesIO(self.files[str(path)]))
        self.reader.start()
        self.addCleanup(self.reader.stop)

    def review(self, samples="rays", **kwargs):
        return mip.review("a", "b", "x", "y", samples=samples, **kwargs)

    def test_embedded_sample_provenance(self):
        self.assertEqual(self.review(sizes=[2])["sample_binding"], "external_order_not_verified")
        self.files["rays"] = npz(**mesh(), **points())
        self.assertEqual(self.review(sizes=[2])["sample_binding"], "embedded_mesh_matched")
        changed = mesh()
        changed["f"] = changed["f"][::-1]
        self.files["rays"] = npz(**changed, **points())
        with self.assertRaisesRegex(ValueError, "采样来源"):
            self.review(sizes=[2])

    def test_global_drop_does_not_hide_local_bright_seam(self):
        report = self.review(sizes=[4, 2, 1])
        self.assertEqual(report["sampling"], "provided")
        self.assertEqual((report["samples"], report["unprobed_triangles"]), (3, 2))
        self.assertEqual(report["base"]["before_cross"], 0)
        self.assertEqual(report["base"]["color_change_max"], 0)
        self.assertEqual(list(report["levels"]), ["4", "2", "1"])
        row = report["levels"]["4"]
        total = row["total"]
        self.assertEqual(total["before"]["cross"], 3)
        self.assertEqual((total["before"]["high"], total["after"]["high"]), (2, 1))
        self.assertEqual(total["delta"]["cross_high"], -1)
        self.assertEqual((total["new"]["cross_high"], total["resolved"]["cross_high"]), (1, 2))
        for local in (row["by_view"]["27"], row["by_poly"]["20"]):
            self.assertTrue(local["possible_regression"])
            self.assertEqual(local["delta"]["cross_high"], 1)
            self.assertEqual(local["samples"], 1)
            # 2x2 方框中 1 个白像素，右侧样点再乘双线性权重 0.75。
            expected = 255*(1.055*(.25*.75)**(1/2.4)-.055)
            self.assertAlmostEqual(local["after"]["mae"], expected, places=4)
        self.assertEqual(row["by_view"]["11"]["delta"]["high"], -2)
        self.assertEqual(row["new_cross_high_examples"][0]["sample"], 2)
        self.assertEqual(row["coverage"]["after"], dict(missed=2, area_pct=50.0))
        self.assertEqual(report["levels"]["2"]["coverage"]["after"]["missed"], 4)
        self.assertEqual(report["levels"]["1"]["total"]["after"]["cross_high"], 3)
        self.assertEqual(self.review(sizes=[4], threshold=125)["levels"]["4"]["total"]["after"]["high"], 0)

    def test_background_high_error_is_not_another_island(self):
        self.files["a"] = self.files["b"] = npz(**mesh(1))
        self.files["rays"] = npz(tri=[0], bary=[[.5, .25, .25]], view=[99999])
        self.files["y"] = png((1, 6))
        row = self.review(sizes=[4])["levels"]["4"]["total"]
        self.assertEqual(row["before"]["high"], 1)
        self.assertEqual(row["before"]["cross"], 0)
        self.assertEqual(row["before"]["cross_high"], 0)
        self.assertAlmostEqual(row["before"]["mae"], 136.960176, places=4)
        self.assertEqual(row["after"]["mae"], 0)

    def test_new_and_resolved_do_not_cancel_in_one_view(self):
        self.files["rays"] = npz(tri=[0, 1], bary=[[.5, .25, .25]]*2, view=[7, 7])
        row = self.review(sizes=[4])["levels"]["4"]["by_view"]["7"]
        self.assertLess(row["delta"]["mae"], 0)
        self.assertEqual(row["delta"]["cross_high"], 0)
        self.assertEqual((row["new"]["cross_high"], row["resolved"]["cross_high"]), (1, 1))
        self.assertTrue(row["possible_regression"])

    def test_zero_weight_neighbour_is_ignored(self):
        m = mesh(2)
        m["uv"] = np.array([[[0, 0], [3, 0], [0, 3]], [[2, 1], [4, 1], [2, 3]]]) / 8
        self.files["a"] = self.files["b"] = npz(**m)
        self.files["rays"] = npz(tri=[0], bary=[[1/3]*3], view=[0])
        self.assertEqual(self.review(sizes=[4])["levels"]["4"]["total"]["before"]["cross"], 0)

    def test_relocated_uv_and_small_triangle(self):
        m = mesh(1)
        self.files["a"] = npz(**m)
        self.files["rays"] = npz(tri=[0], bary=[[.5, .25, .25]], view=[0])
        self.files["x"], self.files["y"] = png((0, 0)), png((4, 0))
        self.files["b"] = npz(**dict(m, uv=m["uv"] + [.5, 0]))
        self.assertEqual(self.review()["base"]["color_change_max"], 0)
        self.files["b"] = npz(**dict(m, uv=m["uv"] * .1))
        base = self.review()["base"]
        self.assertEqual(base["color_change_high"], 1)
        self.assertEqual(base["coverage"]["new"], 1)
        self.assertEqual(base["coverage"]["new_examples"], [dict(tri=0, poly=10)])
        self.assertEqual(base["coverage"]["delta"]["area_pct"], 100)

    def test_shared_edge_and_finite_sampling(self):
        m = dict(v=[[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]],
                 f=[[0, 1, 2], [1, 2, 3]], poly=[0, 0],
                 uv=[[[.1, .1], [.3, .2], [.2, .4]], [[.3, .2], [.2, .4], [.8, .8]]])
        self.files["a"] = self.files["b"] = npz(**m)
        result = self.review(samples=None)
        self.assertEqual(result["sampling"], "finite_surface_4_per_triangle")
        self.assertEqual(result["samples"], 8)
        self.assertEqual(result["levels"]["1"]["by_poly"]["0"]["after"]["cross"], 0)
        uv = np.array(m["uv"])
        uv[1] -= 1e-13
        self.files["b"] = npz(**dict(m, uv=uv))
        with self.assertRaisesRegex(ValueError, "重叠"):
            self.review(samples=None)

    def test_reject_invalid_geometry(self):
        m = mesh()
        for change in (dict(v=m["v"]+1), dict(f=m["f"][:, ::-1]), dict(poly=m["poly"]+1),
                       dict(f=m["f"]*9), dict(uv=m["uv"]-1), dict(uv=m["uv"]*np.nan),
                       dict(uv=m["uv"]*0), dict(uv=m["uv"][[0, 0, 2, 3]]),
                       dict(poly=np.array([object()]*4, dtype=object))):
            self.files["b"] = npz(**dict(m, **change))
            with self.subTest(key=list(change)), self.assertRaises(ValueError):
                self.review()

    def test_declared_size_is_checked_before_allocation(self):
        header, buf = io.BytesIO(), io.BytesIO()
        np.lib.format.write_array_header_1_0(
            header, dict(shape=(mip.MAX_POINTS+1,), fortran_order=False, descr="<i4"))
        with ZipFile(buf, "w") as z:
            z.writestr("tri.npy", header.getvalue())
        self.files["invalid"] = buf.getvalue()
        with patch.object(np, "load", side_effect=AssertionError("不应分配数组")):
            with self.assertRaisesRegex(ValueError, "声明尺寸"):
                mip._arrays("invalid", dict(tri=mip.MAX_POINTS))

    def test_reject_bad_samples_sizes_threshold_and_image(self):
        for change in (dict(tri=[0, 0, 4]), dict(view=[0]), dict(view=[-1, 2, 3]),
                       dict(bary=[[.5, .2, .2]]*3), dict(bary=[[.6, -.1, .5]]*3),
                       dict(bary=[[0, 1, np.inf]]*3), dict(tri=[.1, .2, .3])):
            self.files["bad"] = npz(**dict(points(), **change))
            with self.subTest(key=list(change)), self.assertRaises(ValueError):
                self.review(samples="bad")
        for sizes in ([3], [4, 4], [], [8], [0], [True]):
            with self.subTest(sizes=sizes), self.assertRaises(ValueError):
                self.review(sizes=sizes)
        with self.assertRaises(ValueError):
            self.review(threshold=float("nan"))
        for data in (png(size=(8, 4)), png(size=(4, 4)), png(mode="L")):
            self.files["y"] = data
            with self.assertRaises(ValueError):
                self.review()

    def test_cli_json_and_no_overwrite(self):
        argv = "--before a --after b --before-color x --after-color y --samples rays --sizes 2".split()
        with contextlib.redirect_stdout(io.StringIO()) as out:
            mip.main(argv)
        self.assertEqual(list(json.loads(out.getvalue())["levels"]), ["2"])
        with patch.object(Path, "exists", return_value=True), contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as error:
                mip.main(argv + ["--out", "a"])
            self.assertEqual(error.exception.code, 2)

    def test_cli_writes_exclusive_utf8_report(self):
        argv = "--before a --after b --before-color x --after-color y --sizes 4 --out new.json".split()
        buf = io.StringIO()

        def open_report(path, mode, **kwargs):
            if mode == "rb":
                return io.BytesIO(self.files[str(path)])
            self.assertEqual((str(path), mode, kwargs), ("new.json", "x", {"encoding": "utf-8"}))
            return contextlib.nullcontext(buf)

        with patch.object(Path, "exists", return_value=False), patch.object(Path, "open", open_report):
            mip.main(argv)
        self.assertEqual(json.loads(buf.getvalue())["levels"]["4"]["total"]["samples"], 16)

    def test_block_boundary_and_default_resolutions(self):
        with patch.object(mip, "BLOCK", 2):
            row = self.review()["levels"]["4"]
            self.assertEqual(row["total"]["new"]["cross_high"], 1)
            self.assertEqual(row["new_cross_high_examples"][0]["sample"], 2)
        self.files["x"] = self.files["y"] = png(size=(128, 128))
        result = self.review()
        self.assertEqual(list(result["levels"]), ["64", "32", "16", "8", "4"])
        for layer in result["levels"].values():
            self.assertEqual(layer["total"]["delta"]["mae"], 0)


if __name__ == "__main__":
    unittest.main()
