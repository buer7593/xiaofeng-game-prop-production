"""Independent skill package, Blender-free tests for the optional fit evidence."""
from pathlib import Path
from types import SimpleNamespace as NS
import runpy
import unittest
root = Path(__file__).resolve().parents[1]
if not (root/"scripts").is_dir():
    root = next((root/".agents/skills").glob("xiaofeng-*"))
tool = runpy.run_path(str(root/"scripts/fit_evidence.py"))
cfg = tool["settings"]


class FitReview(unittest.TestCase):
    def test_choose_independently(self):
        s, i, times, n, _ = cfg({"islands": True}, 5.5)
        self.assertIs(s, False)
        self.assertEqual(list(times), [5.5])
        self.assertEqual(i["gap"], 0)
        s, i, times, n, _ = cfg({"shots": [{"camera": "A", "size": [900, 800]},
            {"camera": "A", "size": [900, 800], "frame": 13}]}, 7)
        self.assertIs(i, False)
        self.assertEqual(list(times), [7, 13])

    def test_empty_and_ambiguous_are_not_clean(self):
        for x in ({}, False, {"shots": []}, {"limit": 0, "surfaces": True},
                  {"islands": {"gap": .3, "search": .1}}, {"shots": [{"camera": "x", "size": [3,0]}]},
                  {"islands": {"anchors": [["A", -1]]}}, {"islands": {"gap": float("nan")}},
                  {"shots": [{"camera": "a", "size": [9,9]}] * 2},
                  {"islands": [], "misc": "yes"}, {"surfaces": True, "hit_tolerance": -1}):
            with self.subTest(value=x), self.assertRaises(ValueError):
                cfg(x, 1)

    def test_chains_and_loose_vertices(self):
        a,b,c,d,e = tool["roots"](5, [(1,0),(2,1),(1,2),(4,4)])
        self.assertEqual(a,b)
        self.assertEqual(a,c)
        self.assertNotIn(d,[a,e])

    def test_counts_not_limited_by_examples(self):
        shared, other = NS(name="metal"), NS(name="wood")
        def ob(name, material):
            return NS(name=name, material_slots=[NS(material=material)],
                      data=NS(polygons=[NS(material_index=0)]))
        def scanner(group, mode, opts, on_same):
            for j,name in enumerate(("A","B","C","D","D")):
                on_same("partial_same",dict(a=["A",0],b=[name,0],point=[j,0,0]))
            return dict(counts=dict(duplicate_same=0,partial_same=5,partial_contact=70), issues=["partial_same"])
        mesh=[ob("A",shared),ob("B",shared),ob("C",None),ob("D",other)]
        def partial(point):
            return ("exposed" if point[0]>=2 else "occluded"),[3,4]
        def second(point):
            return ("exposed" if point[0]==4 else "outside"),[3,4]
        s=tool["surfaces"](mesh,{},{"one":partial,"two":second},1,scanner)
        self.assertEqual([s[key] for key in ("same_facing","exposed","exposed_different",
                                               "unassigned","cross_object")],[5,3,2,1,4])
        self.assertEqual(len(s["examples"]["exposed_different"]),1)
        self.assertEqual(s["omitted"]["exposed_different"],1)
        self.assertIsNone(tool["surfaces"](mesh,{}, {},1,scanner)["exposed"])

if __name__ == "__main__":
    unittest.main()
