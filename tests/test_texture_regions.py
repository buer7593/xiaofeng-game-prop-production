"""Offline texture handoffs. No GUI, plugin calls, network, or user resources."""
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
from PIL.PngImagePlugin import PngInfo

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / ".agents" / "skills" / "xiaofeng-game-prop-production" / "scripts"))
import texture_regions as tool


class TextureRegions(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.d = Path(tmp.name)
        self.base = np.full((2, 3, 3), 80, dtype=np.uint8)
        self.save("base", self.base)
        self.save("new", self.base + 60)
        self.save("region", [[255, 128, 0], [0, 0, 255]])
        self.save("protected", [[0, 0, 0], [0, 0, 1]])
        self.save("valid", [[255, 255, 255], [255, 255, 0]])

    def save(self, name, data, **extra):
        Image.fromarray(np.asarray(data, "u1")).save(self.d/(name+".png"), **extra)

    def read(self, name):
        with Image.open(self.d/(name+".png")) as im:
            return np.array(im)

    def run_cli(self, line, code=0):
        args = [str(self.d/t) if t.endswith((".png", ".npz")) else t for t in line.split()]
        out, err = io.StringIO(), io.StringIO()
        # 原有 3×2 合成图只核对像素算法。实际授权和尺寸检查由 test_uv_workflow 的端到端场景覆盖。
        with patch.object(tool, "approved_size", return_value=(2, 3)), \
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                actual = tool.main(args)
            except SystemExit as stop:
                actual = stop.code
        self.assertEqual(actual, code, err.getvalue() or out.getvalue())
        if code == 2:
            self.assertIn("error:", err.getvalue())
        else:
            return json.loads(out.getvalue())

    def test_projection_with_coverage_and_veto(self):
        result = self.run_cli("stencil base.png region.png mask.png --coverage region.png --protect protected.png")
        self.assertEqual(result["mask_pixels"], 2)
        np.testing.assert_array_equal(self.read("mask"), [[255, 64, 0], [0, 0, 0]])

    def test_color_coverage_not_inferred(self):
        self.run_cli("stencil base.png region.png out.png", 2)
        self.run_cli("stencil base.png region.png out.png --coverage region.png --levels 100 100", 2)
        self.run_cli("stencil base.png region.png out.png --coverage region.png --protect region.png", 2)
        self.assertFalse((self.d/"out.png").exists())

    def test_projection_alpha_and_inverted_luminance(self):
        rgba = np.dstack([self.base, self.read("region")])
        self.save("sample", rgba)
        self.run_cli("stencil sample.png region.png mask.png --levels 160 0")
        np.testing.assert_array_equal(self.read("mask"), [[128, 32, 0], [0, 0, 128]])

    def test_aligned_tint_soft_edge_and_source_preservation(self):
        result = self.run_cli("apply base.png base.png new.png region.png out.png --protect protected.png")
        self.assertEqual(result["changed"], 2)
        np.testing.assert_array_equal(self.read("out")[:, :, 0], [[140, 110, 80], [80, 80, 80]])
        np.testing.assert_array_equal(self.read("base"), self.base)
        self.assertTrue(self.run_cli("audit base.png out.png region.png --protect protected.png")["bounds_ok"])

    def test_matching_alpha_and_profile_kept(self):
        info = PngInfo()
        info.add(b"gAMA", (45455).to_bytes(4, "big"))
        rgba = np.dstack([self.base, self.read("region")])
        self.save("a", rgba, pnginfo=info)
        b = rgba.copy()
        b[:, :, 0] += 30
        self.save("b", b, pnginfo=info)
        self.run_cli("apply a.png a.png b.png region.png out.png --limit 10")
        self.assertEqual(self.read("out")[0, 0, 0], 90)
        self.assertTrue(self.run_cli("audit a.png out.png region.png")["bounds_ok"])
        np.testing.assert_array_equal(self.read("out")[:, :, 3], rgba[:, :, 3])
        self.run_cli("apply a.png a.png new.png region.png out2.png", 2)

    def test_mismatched_alpha_flagged_even_in_edit_region(self):
        a = np.dstack([self.base, self.read("region")])
        self.save("a", a)
        a[0, 0, 3] = 0
        self.save("b", a)
        self.assertEqual(self.run_cli("audit a.png b.png region.png", 1)["alpha_changed"], 1)
        self.run_cli("apply a.png a.png b.png region.png out.png", 2)

    def test_stale_version_sizes_depth_and_no_overwrite(self):
        self.save("small", self.base[:, :2])
        Image.fromarray(np.ones((2, 3), np.uint16)).save(self.d/"deep.png")
        self.run_cli("apply base.png new.png new.png region.png out.png", 2)
        self.run_cli("apply base.png small.png small.png region.png out.png", 2)
        self.run_cli("apply base.png base.png small.png region.png out.png", 2)
        self.run_cli("apply base.png base.png new.png deep.png out.png", 2)
        self.run_cli("apply base.png base.png new.png region.png base.png", 2)
        np.testing.assert_array_equal(self.read("base"), self.base)
        self.assertFalse((self.d/"out.png").exists())

    def test_bilinear_delta_mapped_to_atlas(self):
        self.save("before", np.full((2, 2, 3), 50))
        self.save("after", np.repeat(np.array([[50, 70], [90, 110]])[:, :, None], 3, axis=2))
        np.savez(self.d/"map.npz", i=[1, 0, 0], j=[2, 0, 1], u=[1, .5, 0], v=[1, .5, 1],
                 weight=[1, .5, .5])
        result = self.run_cli("apply base.png before.png after.png region.png out.png --lookup map.npz --protect protected.png")
        self.assertEqual(result["changed"], 2)
        np.testing.assert_array_equal(self.read("out")[:, :, 0], [[95, 100, 80], [80, 80, 80]])

    def test_bad_maps_cannot_write(self):
        good = dict(i=[0, 1], j=[1, 2], u=[.1, 1], v=[.3, 0])
        for patch in (dict(i=[1, 1], j=[2, 2]), dict(u=[np.nan, 1]), dict(i=[2, 0]),
                      dict(j=[-.5, 1]), dict(weight=[2, 1]), dict(v=[1.1, 1]),
                      dict(i=[0]), dict(u=[-1, 0]), dict(v=np.array([{}, {}], dtype=object)),
                      dict(i=[1, 1], j=[0, 1])):
            with self.subTest(patch=patch):
                np.savez(self.d/"map.npz", **{**good, **patch})
                self.run_cli("apply base.png base.png new.png region.png out.png --lookup map.npz", 2)
                self.assertFalse((self.d/"out.png").exists())

    def test_padding_is_explicit_and_protection_wins(self):
        data = self.base.copy()
        data[1, 2] = 15
        self.save("padded", data)
        cmd = "audit base.png padded.png region.png --valid valid.png"
        r = self.run_cli(cmd)
        self.assertEqual((r["padding_changed"], r["changed_valid"]), (1, 0))
        self.assertEqual(self.run_cli(cmd+" --protect protected.png", 1)["protected_changed"], 1)
        self.assertEqual(self.run_cli("audit base.png new.png region.png --valid valid.png", 1)["outside_valid"], 3)

    def test_occluded_inside_same_material_is_not_an_editable_texel(self):
        self.save("valid", [[255, 255, 255], [0, 255, 0]])
        self.save("visible", [[255, 0, 0], [0, 0, 0]])
        image = self.base.copy()
        image[0, :2] += 2
        image[1, 0] += 3
        image[1, 2] += 5
        self.save("test", image)
        cmd = "audit base.png test.png region.png --valid valid.png"
        r = self.run_cli(cmd)
        self.assertTrue(r["bounds_ok"])
        self.assertIsNone(r["outside_visible"])
        self.assertEqual((r["inside_valid"], r["outside_valid"]), (2, 0))
        self.assertEqual((r["inside_padding"], r["outside_padding"]), (1, 1))
        blocked = self.run_cli(cmd+" --visible visible.png", 1)
        self.assertEqual(blocked["outside_visible"], 1)
        self.assertFalse(blocked["bounds_ok"])
        image[0, 1] = self.base[0, 1]
        self.save("test", image)
        self.assertEqual(self.run_cli(cmd+" --visible visible.png")["outside_visible"], 0)

    def test_same_bake_roundtrip_and_missing_or_empty_masks(self):
        cmd = "audit base.png base.png region.png"
        clean = self.run_cli(cmd)
        self.assertEqual((clean["inside_valid"], clean["outside_padding"]), (0, 0))
        self.save("none", np.zeros((2, 3), dtype="u1"))
        self.save("wrong", np.zeros((3, 3), dtype="u1"))
        self.run_cli(cmd+" --visible wrong.png", 2)
        self.run_cli(cmd+" --visible missing.png", 2)
        # No coverage can correctly mean that a view contributes nothing.
        self.assertEqual(self.run_cli(cmd+" --visible none.png")["visible_target_pixels"], 0)
        self.assertFalse(self.run_cli("audit base.png new.png region.png --visible none.png", 1)["bounds_ok"])

    def test_valid_limits_write_even_when_mask_includes_padding(self):
        self.run_cli("stencil base.png region.png stencil.png --coverage region.png --valid valid.png")
        self.assertEqual(self.read("stencil")[1, 2], 0)
        self.run_cli("apply base.png base.png new.png region.png out.png --valid valid.png")
        self.assertEqual(self.read("out")[1, 2, 0], 80)
        self.assertEqual(self.run_cli("audit base.png out.png region.png --valid valid.png")["padding_changed"], 0)
        self.save("empty", np.zeros((2, 3)))
        self.run_cli("apply base.png base.png new.png region.png out2.png --valid empty.png", 2)

    def test_protection_and_region_counts_can_overlap(self):
        data = self.base.copy()
        data[1, 2] = 17
        self.save("marked", data)
        result = self.run_cli("audit base.png marked.png region.png --protect protected.png", 1)
        self.assertEqual((result["outside_valid"], result["protected_changed"], result["outside_region"]), (1, 1, 1))

    def test_mix_relative_weights_per_pixel_and_permutation(self):
        self.save("blue", np.broadcast_to([20, 60, 200], self.base.shape))
        self.save("warm", np.broadcast_to([200, 90, 20], self.base.shape))
        self.save("paper", np.broadcast_to([200, 210, 200], self.base.shape))
        self.save("all", np.full((2, 3), 255))
        self.save("a", [[1, 1, 0], [0, 4, 2]])
        self.save("b", [[1, 2, 0], [1, 0, 2]])
        self.save("c", [[1, 0, 0], [0, 0, 8]])
        layers = [" --source blue.png a.png", " --source warm.png b.png", " --source paper.png c.png"]
        result = self.run_cli("mix base.png all.png blend.png" + "".join(layers))
        self.run_cli("mix base.png all.png reverse.png" + "".join(reversed(layers)))
        self.assertEqual((result["sources"], result["covered"], result["changed"]), (3, 5, 5))
        np.testing.assert_array_equal(self.read("blend"), self.read("reverse"))
        np.testing.assert_array_equal(self.read("blend"),
                                      [[[140, 120, 140], [140, 80, 80], [80, 80, 80]],
                                       [[200, 90, 20], [20, 60, 200], [170, 165, 170]]])
        np.testing.assert_array_equal(self.read("base"), self.base)

    def test_mix_strength_once_and_zero_weight_fallback(self):
        self.save("weight", [[2, 1, 0], [1, 1, 0]])
        self.run_cli("mix base.png region.png blend.png --source new.png weight.png")
        np.testing.assert_array_equal(self.read("blend")[:, :, 0], [[140, 110, 80], [80, 80, 80]])
        self.assertTrue(self.run_cli("audit base.png blend.png region.png")["bounds_ok"])

    def test_mix_respects_valid_protection_and_alpha(self):
        opaque = self.read("region")
        self.save("one", np.dstack([self.base, opaque]))
        self.save("two", np.dstack([self.base + 60, opaque]))
        self.save("all", np.full((2, 3), 255))
        veto = "--protect protected.png --protect region.png --valid valid.png"
        meta = self.run_cli("mix one.png all.png d.png --source two.png all.png " + veto)
        self.assertEqual(meta["changed"], 3)
        np.testing.assert_array_equal(self.read("d")[:, :, 3], opaque)
        self.assertTrue(self.run_cli("audit one.png d.png all.png " + veto)["bounds_ok"])
        np.testing.assert_array_equal(self.read("d")[:, :, 0], [[80, 80, 140], [140, 140, 80]])

    def test_mix_rejects_bad_input_before_writing(self):
        self.save("zero", np.zeros((2, 3)))
        self.save("small", [[255]])
        self.save("alpha", np.dstack([self.base, self.read("valid")]))
        info = PngInfo()
        info.add(b"gAMA", (45455).to_bytes(4, "big"))
        self.save("profile", self.base, pnginfo=info)
        for extra in ("", "--source new.png zero.png", "--source new.png small.png",
                      "--source new.png region.png --source profile.png region.png",
                      "--source alpha.png region.png", "--source new.png region.png --protect region.png"):
            with self.subTest(extra=extra):
                self.run_cli("mix base.png region.png rejected.png " + extra, 2)
                self.assertFalse((self.d / "rejected.png").exists())
        self.run_cli("mix base.png region.png base.png --source new.png region.png", 2)
        np.testing.assert_array_equal(self.read("base"), self.base)

    def test_zero_change_is_reported(self):
        result = self.run_cli("apply base.png base.png base.png region.png out.png")
        self.assertEqual(result["changed"], 0)
        self.assertEqual(self.run_cli("audit base.png out.png region.png")["changed_valid"], 0)


if __name__ == "__main__":
    unittest.main()
