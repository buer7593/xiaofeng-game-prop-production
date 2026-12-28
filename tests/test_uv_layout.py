"""用合成三角形回算排布结果，按实际像素核查间距与边界。"""
import json
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / ".agents" / "skills" / "xiaofeng-game-prop-production" / "scripts"))
import prop_atlas
from uv_layout import pack_units


def rect(w=1., h=1., x=0., y=0.):
    return np.array([[[0, 0], [w, 0], [w, h]], [[0, 0], [w, h], [0, h]]], float)+[x, y]


def unit(name, uv, weight=1, rotate=True):
    return dict(name=name, uv=uv, weight=weight, rotate=rotate)


class LayoutTests(unittest.TestCase):
    def check_layout(self, units, size=1024, gap=4., margin=6.):
        result = pack_units(units, size, gap, margin)
        result = json.loads(json.dumps(result, allow_nan=False))
        self.assertEqual(set(result["transforms"]), {u["name"] for u in units})
        self.assertGreater(result["scale"], 0)
        groups, triangles = [], []
        for i, u in enumerate(units):
            transform = result["transforms"][u["name"]]
            m = np.array(transform["matrix"])
            offset = np.array(transform["offset"])
            self.assertEqual(m.shape, (2, 2))
            self.assertEqual(offset.shape, (2,))
            basis = m/(result["scale"]*u["weight"])
            if u["rotate"] and abs(basis[0, 0]) < 1e-10:
                np.testing.assert_allclose(basis, [[0., 1.], [-1., 0.]], atol=1e-12)
            else:
                np.testing.assert_allclose(basis, np.eye(2), atol=1e-12)
            triangles.append((u["uv"]@m+offset)*size)
            groups.extend([i]*len(u["uv"]))
        px = np.concatenate(triangles)
        ids = np.array(groups)
        for coords in (px, (px/size).astype(np.float32).astype(float)*size):
            self.assertGreaterEqual(min(coords.min(), size-coords.max()), margin-1e-5)
            self.assertFalse(prop_atlas.overlap_examples(coords))
            self.assertFalse(prop_atlas.small_gaps(coords, ids, max(0., gap-1e-5)))
        return result, triangles

    def test_global_scale_and_weights(self):
        units = [unit("A", rect(1, 1, -3.25, 1.5), 2, False)]
        units += [unit(str(i), rect(), 1., False) for i in range(5)]
        result, triangles = self.check_layout(units)
        self.assertGreater(9*result["scale"]**2, .95)
        spans = [np.ptp(t[:, :, 0]) for t in triangles]
        np.testing.assert_allclose(spans[0], 2*np.array(spans[1:]), atol=1e-5)

    def test_rotation_improves_fit_only_when_allowed(self):
        a = unit("A", rect(2., 1.), rotate=False)
        b = unit("B", rect(1., 2.), rotate=False)
        fixed, _ = self.check_layout([a, b])
        turned, _ = self.check_layout([a, dict(b, rotate=True)])
        self.assertGreater(turned["scale"], 1.45*fixed["scale"])
        self.assertGreater(turned["transforms"]["B"]["matrix"][0][1], 0)

    def test_concave_and_disconnected_units(self):
        shape = np.concatenate([rect(1., .3), rect(.3, .7, 0., .3)])
        result, _ = self.check_layout([unit("L", shape), unit("S", rect(.68, .68))])
        self.assertGreater(result["scale"], .97)
        frame = np.concatenate([rect(1., .15), rect(.2, .7, 0, .15),
                                rect(.2, .7, .8, .15), rect(1., .15, 0, .85)])
        result, (outside, inside) = self.check_layout(
            [unit("A", frame, rotate=False), unit("B", rect(.66, .55))], 512, 3.125, 7.375)
        self.assertGreater(result["scale"], .95)
        self.assertGreater(result["transforms"]["B"]["matrix"][0][1], 0)
        self.assertTrue((inside.min((0, 1)) > outside.min((0, 1))).all())
        self.assertTrue((inside.max((0, 1)) < outside.max((0, 1))).all())

    def test_diagonal_and_thin_strip(self):
        a = np.array([[[0., 0.], [1., 0.], [0., 1.]]])
        result, _ = self.check_layout([unit("A", a), unit("B", 1.-a)], 1024, 4.25, 2.5)
        self.assertGreater(result["scale"], .95)
        thin = np.array([[[0., 0.], [.8, .7], [.8, .70001]]])
        self.check_layout([unit("A", thin), unit("B", rect(.3, .2))], 256, .75, 0.)

    def test_compact_fractional_contours(self):
        # 两个互补三角形几乎能填满整个内框，不能被占位网格留下的空隙限制。
        tri = np.array([[[0., 0.], [1., 0.], [0., 1.]]])
        result, _ = self.check_layout(
            [unit("A", tri, rotate=False), unit("B", 1.-tri, rotate=False)], 1024, 0., 2.5)
        self.assertGreater(result["scale"]*1024, 1018.9)

    def test_single_unit_and_zero_gap(self):
        result, _ = self.check_layout([unit("A", rect(.75, .3), 1.5)], 512, 600, 4.5)
        self.assertAlmostEqual(result["scale"]*512*.75*1.5, 503., delta=1e-5)
        result, _ = self.check_layout([unit(str(i), rect()) for i in range(4)], 512, 0., 0.)
        self.assertAlmostEqual(result["scale"], .5, delta=1e-5)

    def test_fractional_spacing_after_rounding(self):
        units = [unit(str(i), rect(), 1.5 if i % 3 else 1) for i in range(9)]
        self.check_layout(units, 4096, 5.1, 7.3)

    def test_read_only_and_order_independent(self):
        original = rect(.5, .75, 1.5, -2.).astype(np.float32)
        uv = original[:, ::-1]
        uv.flags.writeable = False
        a = unit("A", uv, np.float32(1.25))
        b = unit("B", rect(.125, 1.), rotate=False)
        units = [b, a]
        result, _ = self.check_layout(units)
        self.assertEqual(result, pack_units([a, b], 1024, 4., 6.))
        self.assertIs(units[0], b)
        self.assertIs(units[1]["uv"], uv)
        np.testing.assert_array_equal(original, rect(.5, .75, 1.5, -2.))

    def test_invalid_input(self):
        good = unit("A", rect())
        with self.assertRaises(ValueError):
            pack_units([unit(str(i), rect()) for i in range(5)], 16, 8, 1)
        for args in [(0, 0, 0), (16, 0, 8), (16, 20, 1), (16, -1, 1),
                     (16, 1, -1), (16, np.nan, 0), (np.inf, 0, 0)]:
            with self.subTest(args=args), self.assertRaises(ValueError):
                pack_units([good, dict(good, name="B")], *args)
        for items in ([], [good, good], [dict(good, name="")], [dict(good, weight=True)],
                      [dict(good, weight=0)], [dict(good, weight=np.inf)], [dict(good, rotate=1)],
                      [dict(good, uv=rect()[:0])], [dict(good, uv=np.zeros((1, 3, 2)))],
                      [dict(good, uv=rect()[:, :2])], [dict(good, uv=rect()*np.nan)]):
            with self.subTest(items=items), self.assertRaises(ValueError):
                pack_units(items, 512, 2, 3)

    def test_many_irregular_units(self):
        """固定种子构造 60 个不规则单元，共 1500 个三角形。"""
        rng = np.random.default_rng(49)
        angles = np.arange(25)*(2*np.pi/25)
        circle = np.stack([np.cos(angles), np.sin(angles)], axis=1)
        units = []
        for i in range(60):
            w, h = rng.uniform(.035, .26, 2)
            if i % 4 == 1:
                w, h = w*1.3, h*.22
            rim = circle*rng.uniform(.4, 1., (25, 1))
            fan = np.stack([np.zeros_like(rim), rim, np.roll(rim, -1, axis=0)], axis=1)
            uv = fan*[w/2, h/2]+rng.uniform(-2., 2., 2)
            units.append(unit(str(i), uv, (.7, 1., 1.25, 1.)[i % 4], i % 5 != 0))
        _, triangles = self.check_layout(units, 2048, 8., 12.)
        px = np.concatenate(triangles)
        a, b = px[:, 1]-px[:, 0], px[:, 2]-px[:, 0]
        area = np.abs(a[:, 0]*b[:, 1]-a[:, 1]*b[:, 0]).sum()/2
        self.assertGreater(area/2048**2, .48)


if __name__ == "__main__":
    unittest.main()
