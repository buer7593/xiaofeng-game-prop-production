"""用合成网格检查只读候选，区分物理分件、采样位置和材质证据。"""
import copy
import json
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / ".agents" / "skills" / "xiaofeng-game-prop-production" / "scripts"))
from uv_candidates import suggest


SQUARE = np.array([[0., 0.], [1., 0.], [1., 1.], [0., 1.]])
A = [[0, 1, 2], [0, 2, 3]]
B = [[0, 1, 3], [1, 2, 3]]
FAN = [[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]]


def snapshot(*parts):
    """一个对象内放多个不焊接的面片，初始 UV 取各自局部坐标。"""
    vertices, indices, uv = [], [], []
    for i, (points, faces) in enumerate(parts):
        indices.extend(np.asarray(faces) + len(vertices))
        vertices.extend(np.column_stack((points, np.zeros(len(points)))) + [3*i, 0, 0])
        uv.extend(points[faces]*.5+.125)
    obj = dict(first_triangle=0, equivalent_triangles=len(indices), uv="UV",
               materials=[dict(slot=0, base_color=None)])
    return dict(v=np.asarray(vertices), f=np.asarray(indices), uv=np.asarray(uv),
                poly=np.arange(len(indices)), meta=dict(objects=[obj]))


def pair():
    return snapshot((SQUARE, A), (SQUARE, B))


def matches(result, field):
    return [row for row in result["candidates"] if row["evidence"].get(field)]


class Parts(unittest.TestCase):
    def test_mirror_rotation_scale_without_uv(self):
        points = np.array([[0., 0.], [1., 0.], [.7, .8], [0., .4]])
        data = snapshot((points, A), (points, B), (points*3, A), (points*[.2, 1], A))
        del data["uv"]
        data["v"][4:8] = data["v"][:4, [1, 2, 0]]*[-1.05, 1.05, 1.05] + [6, -2, 8]
        for scale in (1e-5, 1., 1e5):
            result = suggest(dict(data, v=data["v"]*scale))
            self.assertFalse(result["has_uv"])
            self.assertEqual(len(result["candidates"]), 1)
            group, = matches(result, "shape")
            self.assertEqual(group["members"], ["part_000000", "part_000002"])
            self.assertAlmostEqual(group["evidence"]["radius_ratio"], 1.05)
            self.assertEqual(group["evidence"]["binding"], "structure_only")
            self.assertFalse(matches(result, "uv_footprint"))

    def test_slot_boundaries_and_legacy(self):
        data = pair()
        obj = data["meta"]["objects"][0]
        obj["materials"] = [dict(slot=i, name="M", base_color=None) for i in (2, 3)]
        data["slot"] = np.array([2, 3, 2, 3])
        result = suggest(data)
        self.assertEqual(len(result["regions"]), 4)
        self.assertEqual([[result["regions"][m]["faces"] for m in c["members"]]
                          for c in result["candidates"]], [[[0], [2]], [[1], [3]]])
        del data["slot"]
        unknown = suggest(data)
        self.assertFalse(unknown["candidates"])
        self.assertEqual(unknown["manual"]["unresolved_slot_faces"], list(range(4)))
        obj["materials"].pop()
        group, = suggest(data)["candidates"]
        self.assertEqual(group["evidence"]["slot"], 2)

    def test_same_slot_is_local_to_object(self):
        data = pair()
        left = data["meta"]["objects"][0]
        left["equivalent_triangles"] = 2
        image = dict(sha256="a", colorspace="sRGB", uv="UV")
        left["materials"] = [dict(slot=0, name="M", base_color=image)]
        right = copy.deepcopy(left)
        right["first_triangle"] = 2
        data["meta"]["objects"].append(right)
        mat = right["materials"][0]
        group, = suggest(data)["candidates"]
        self.assertEqual(group["evidence"]["binding"], "matching_binding")
        left["uv"] = right["uv"] = "Other"
        group, = suggest(data)["candidates"]
        self.assertEqual(group["evidence"]["binding"], "structure_only")
        left["uv"] = right["uv"] = "UV"
        mat["name"] = "N"
        self.assertFalse(suggest(data)["candidates"])
        mat["name"] = "M"
        mat["base_color"]["sha256"] = "b"
        self.assertFalse(suggest(data)["candidates"])
        mat["base_color"] = left["materials"][0]["base_color"] = None
        group, = suggest(data)["candidates"]
        self.assertEqual(group["evidence"]["binding"], "structure_only")

    def test_disconnected_by_index_and_legacy_without_image(self):
        data = pair()
        data["v"][4:] = data["v"][:4]
        data["meta"]["objects"][0]["materials"] = [dict(slot=0, base_color=None)]
        result = suggest(data)
        self.assertEqual(len(result["regions"]), 2)
        group, = result["candidates"]
        self.assertTrue(group["evidence"]["shape"])
        self.assertTrue(group["evidence"]["uv_footprint"])
        self.assertEqual(group["evidence"]["binding"], "structure_only")
        self.assertNotIn("reuse", result)
        self.assertNotIn("approved", group)

    def test_invalid_slot_or_split_polygon(self):
        for slot in (np.array([0]), np.array([0, 1, 0, -1]), np.zeros(4), np.arange(4)):
            with self.subTest(slot=slot), self.assertRaises(ValueError):
                suggest(dict(pair(), slot=slot, poly=np.array([0, 0, 1, 1])))

    def test_connected_and_tiny(self):
        data = snapshot((SQUARE, A))
        result = suggest(data)
        self.assertEqual(len(result["regions"]), 1)
        self.assertIn("faces", result["manual"]["hint"])
        data = pair()
        data["uv"] *= 1e-6
        self.assertFalse(matches(suggest(data), "uv_footprint"))
        data["v"][:] = 0
        self.assertFalse(suggest(data)["candidates"])


class Footprints(unittest.TestCase):
    def test_four_components_different_diagonals_and_subdivision(self):
        fan = np.vstack((SQUARE, [.5, .5]))
        data = snapshot((SQUARE, A), (SQUARE, B), (SQUARE, A), (fan, FAN))
        data["v"][:, 1] *= 4
        data["v"][4:8, 1] *= 1.06
        data["v"][12:, 1] *= 1.4
        data["poly"] = np.array([9, 9, 20, 20, 41, 42, 50, 51, 52, 53])
        result = suggest(data, 64)
        group, = matches(result, "uv_footprint")
        self.assertEqual([result["regions"][m]["faces"] for m in group["members"]],
                         [[9], [20], [41, 42], [50, 51, 52, 53]])
        self.assertEqual(group["evidence"]["sampled_pixels"], 32*32)
        self.assertEqual(group["evidence"]["binding"], "structure_only")
        self.assertEqual(json.loads(json.dumps(result, allow_nan=False)), result)
        for key in ("poly", "f", "uv"):
            data[key] = data[key][::-1]
        self.assertEqual(result, suggest(data, 64))

    def test_fractional_grid_has_no_diagonal_pinholes(self):
        points = np.array([(x/3, y/3) for y in range(4) for x in range(4)])
        faces = []
        for k in (0, 1, 2, 4, 5, 6, 8, 9, 10):
            faces.extend([[k, k+1, k+5], [k, k+5, k+4]])
        data = snapshot((points, faces), (SQUARE, B))
        group, = matches(suggest(data), "uv_footprint")
        self.assertEqual(group["evidence"]["sampled_pixels"], 512**2)

    def test_continuous_island_across_material_boundary(self):
        points = np.array([[0., 0.], [.5, 0.], [1., 0.], [0., 1.], [.5, 1.], [1., 1.]])
        strip = (points, [[0, 1, 4], [0, 4, 3], [1, 2, 5], [1, 5, 4]])
        data = snapshot(strip, (SQUARE, A))
        data["slot"] = np.array([0, 0, 1, 1, 1, 1])
        data["meta"]["objects"][0]["materials"].append(dict(slot=1, base_color=None))
        data["uv"][:4, :, 0] += .625
        data["uv"][4:, :, 0] = (data["uv"][4:, :, 0]-.125)/2
        self.assertFalse(matches(suggest(data, 64, repeat=True), "uv_footprint"))

    def test_same_bounds_or_partial_overlap_insufficient(self):
        data = snapshot((SQUARE, A[:1]), (SQUARE, A[1:]))
        self.assertFalse(matches(suggest(data, 64), "uv_footprint"))
        data = pair()
        data["uv"][2:, :, 0] += .125
        self.assertFalse(matches(suggest(data, 64, repeat=True), "uv_footprint"))

    def test_repeat_opt_in_inclusive_boundary_and_read_only(self):
        data = pair()
        data["uv"] = (data["uv"]-.125)*2
        data["uv"][2:, :, 0] += 1
        before = copy.deepcopy(data)
        for key in ("uv", "f", "poly", "v"):
            data[key].setflags(write=False)
        self.assertFalse(matches(suggest(data, 32), "uv_footprint"))
        group, = suggest(data, 32, repeat=True)["candidates"]
        self.assertTrue(group["evidence"]["shape"])
        self.assertEqual(group["evidence"]["sampled_pixels"], 32*32)
        self.assertEqual(group["evidence"]["shifted_members"], ["part_000002"])
        with self.assertRaises(ValueError):
            suggest(data, 32, repeat="false")
        for key in ("uv", "f", "poly", "v"):
            np.testing.assert_array_equal(before[key], data[key])
        self.assertEqual(before["meta"], data["meta"])

    def test_fold_only_whole_islands(self):
        points = np.array([[0., 0.], [.5, 0.], [1., 0.], [0., 1.], [.5, 1.], [1., 1.]])
        strip = (points, [[0, 1, 4], [0, 4, 3], [1, 2, 5], [1, 5, 4]])
        data = snapshot(strip, strip)
        data["uv"][6:, :, 0] += 1
        self.assertTrue(matches(suggest(data, 64, repeat=True), "uv_footprint"))
        data = snapshot(strip, strip)
        data["uv"][:, :, 0] += .625
        data["uv"][6:, :, 0] -= 1
        self.assertFalse(matches(suggest(data, 64, repeat=True), "uv_footprint"))
        data["uv"][6:, :, 0] += 1
        self.assertTrue(matches(suggest(data, 64, repeat=True), "uv_footprint"))


if __name__ == "__main__":
    unittest.main()
