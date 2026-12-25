"""Geometry and comparison regressions. No host, external services or case database."""
import json
import math
from pathlib import Path
import runpy
from types import SimpleNamespace
import unittest

BASE = Path(__file__).resolve().parents[1]
SKILL = BASE if (BASE / "scripts/asset_review.py").is_file() else next((BASE/".agents/skills").glob("xiaofeng-*"))
LIB = SKILL / "scripts"
g = runpy.run_path(str(LIB / "asset_review.py"))["geometry_tools"]()
func = runpy.run_path(str(LIB / "local_review.py"))
local = SimpleNamespace(**{k:v for k,v in func.items() if not k.startswith("_")})
compare = runpy.run_path(str(LIB / "compare_reviews.py"))["compare"]


def sheet(points, faces, smooth=None, sharp=None, threshold=None, limit=6):
    tess = {}
    for k, (a,b,c,d) in enumerate(faces):
        tess[k] = [(a,b,c), (a,c,d)]
    return local.shape_report(g, points, faces, tess, smooth if smooth is not None else [True]*len(faces),
                              sharp or set(), limit, threshold)


def strip(degrees, spacing=None, **options):
    p = [(0, 0, 0), (0, 1, 0)]
    faces = []
    for k, angle in enumerate(degrees):
        x, _, z = p[-1]
        scale = spacing[k] if spacing is not None else 1.
        radians = math.radians(angle)
        n = len(p)
        p.extend((x+math.cos(radians)*scale, y, z+math.sin(radians)*scale) for y in (0,1))
        faces.append((n-2,n,n+1,n-1))
    return sheet(p, faces, **options)["surface"]


def prism(size, lower, upper, center=0):
    p = [(x*size+center, y*size, z) for z in [lower,upper] for x,y in [(-1,-1),(1,-1),(1,1),(-1,1)]]
    t = [(0,2,1),(0,3,2),(4,5,6),(4,6,7)]
    for i in range(4):
        j = (i+1) % 4
        t += [(i,j,j+4),(i,j+4,i+4)]
    return p,t


class Source(unittest.TestCase):
    def test_quad_warp_uses_supplied_diagonal(self):
        p = [(0,0,0),(2,0,0),(2,1,0),(0,1,1)]
        a = sheet(p,[(0,1,2,3)],threshold=30)["quads"]
        b = sheet(p,[(1,2,3,0)],threshold=30)["quads"]
        self.assertNotEqual(a["max_warp_deg"],b["max_warp_deg"])
        self.assertEqual(a["largest_twists"][0]["diagonal"],[0,2])
        self.assertEqual(b["largest_twists"][0]["diagonal"],[1,3])
        self.assertEqual(a["above"]["faces"],[0])

    def test_concavity_not_twist(self):
        for size in (1., 1e-6, -100):
            p=[(x*size, y*abs(size), 0)for x,y in [(0,0),(2,0),(.1,.1),(0,2)]]
            a = sheet(p,[(0,1,2,3)])["quads"]
            self.assertEqual(a["shapes"],{"concave_projection":[0]})
            self.assertEqual(a["max_warp_deg"],0)
            self.assertNotIn("above",a)

    def test_bowtie(self):
        a = sheet([(0,0,0),(1,1,0),(0,1,0),(1,0,0)],[(0,1,2,3)])["quads"]
        self.assertEqual(a["shapes"], {"crossed_projection":[0]})

    def test_flat_and_no_triangles_are_not_a_pass(self):
        p = [(i,0,0) for i in range(4)]
        for t in ({}, {0:[(0,1,2),(0,2,3)]}):
            row=local.shape_report(g,p,[(0,1,2,3)],t,[True],set())["quads"]
            self.assertIsNone(row["max_warp_deg"])
            self.assertEqual(row["unmeasured"],1)
            self.assertEqual(row["shapes"],{"degenerate_projection":[0]})

    def test_edge_lengths_and_corner(self):
        a = sheet([(0,0,0),(4,0,0),(4,1,0),(0,1,0)],[(0,1,2,3)])["quads"]["narrow_corners"][0]
        self.assertAlmostEqual(a["min_corner_deg"],90)
        self.assertAlmostEqual(a["edge_ratio"],4)

    def test_plane(self):
        s = strip([0,0,0,0])
        self.assertEqual(s["strip_samples"],1)
        self.assertEqual(s["max_deviation_deg"],0)

    def test_regular_arc(self):
        s = strip([0,13,26,39,52])
        self.assertAlmostEqual(s["max_turn_deg"],13)
        self.assertAlmostEqual(s["max_deviation_deg"],0)
        self.assertEqual(s["strip_samples"],2)

    def test_local_turn_has_physical_neighbors(self):
        s = strip([0,12,51,63])
        self.assertAlmostEqual(s["max_deviation_deg"],27)
        self.assertEqual(s["changes"][0]["edge"],[4,5])
        self.assertEqual(s["changes"][0]["faces"],[1,2])

    def test_variable_density_uses_shared_span(self):
        s=strip([0,10,30,40],[.01,.01,5,.01])
        self.assertLessEqual(s["max_deviation_deg"],30.)
        self.assertAlmostEqual(s["changes"][0]["common_span"],.01)

    def test_marked_sharp_or_flat_breaks_chain(self):
        for s in (strip([0,10,80,90],sharp={(4,5)}),strip([0,10,80,90],smooth=[True,False,True,True])):
            self.assertIsNone(s["max_deviation_deg"])
            self.assertGreater(s["omitted"]["sharp_or_flat"],0)
            self.assertLess(s["max_turn_deg"],11)

    def test_nonmanifold_is_separate(self):
        p=[(0,0,0),(1,0,0),(1,1,0),(0,1,0)]
        z=sheet(p,[(0,1,2,3)]*3)["surface"]
        self.assertEqual(z["omitted"]["nonmanifold"],4)
        self.assertIsNone(z["max_turn_deg"])

    def test_examples_cap_no_effect_on_counts(self):
        p=[(0,0,0),(2,0,0),(2,1,0),(0,1,1)]
        a=sheet(p,[(0,1,2,3)]*4,limit=1,threshold=10)["quads"]
        self.assertEqual(len(a["largest_twists"]),1)
        self.assertEqual(a["above"]["faces"],[0,1,2,3])


class Joint(unittest.TestCase):
    def test_seated(self):
        s=local.section(g,prism(.8,-5,.4),prism(1,0,1),[0,0,4])
        self.assertEqual(s["samples"],4)
        self.assertAlmostEqual(s["minimum"],.2)
        self.assertAlmostEqual(s["axial_overlap"],.4)
        self.assertEqual(s["outside"],0)

    def test_one_sided_protrusion(self):
        s=local.section(g,prism(.8,-2,.5,.3),prism(1,0,1),[0,0,1])
        self.assertEqual(s["outside"],2)
        self.assertAlmostEqual(s["minimum"],-.1)

    def test_flush_is_not_outside(self):
        s=local.section(g,prism(1,-2,.5),prism(1,0,1),[0,0,1])
        self.assertEqual((s["outside"],s["on_boundary"]),(0,4))

    def test_axis_and_origin(self):
        def tilted(solid):
            p,t=solid
            c=math.sqrt(.5)
            return [(c*(z+x)+100,y-2,c*(z-x)-71) for x,y,z in p],t
        s=local.section(g,tilted(prism(.8,-2,.4)),tilted(prism(1,0,1)),[1,0,1])
        self.assertEqual(s["outside"],0)
        self.assertAlmostEqual(s["minimum"],.2)

    def test_plane_through_axial_end_is_unknown(self):
        for z in (0,1,2):
            s=local.section(g,prism(.9,-3,z),prism(1,0,1),[0,0,1])
            self.assertEqual(s["coverage"],"unmeasured")
            self.assertNotIn("minimum",s)

    def test_open_wall_is_unknown(self):
        p,t=prism(1,0,1)
        self.assertEqual(local.section(g,prism(.8,-1,.5),(p,t[:-1]),[0,0,1])["coverage"],"unmeasured")

    def test_two_contours_not_reduced_to_one(self):
        p,t=prism(1,0,1)
        v,s=prism(2,0,1)
        closed=p+v,t+[tuple(x+8 for x in tri)for tri in s]
        self.assertEqual(local.section(g,prism(.8,-1,.5),closed,[0,0,1])["coverage"],"unmeasured")

    def test_points_at_tips_do_not_define_a_cap(self):
        p,t=prism(.8,-2,.4)
        p[6]=(.8,.8,.6)
        self.assertEqual(local.section(g,(p,t),prism(1,0,1),[0,0,1])["reason"],"no_planar_end")


class Visibility(unittest.TestCase):
    def test_blocker_owns_pixel_with_location(self):
        sample = [(2,1,.9,"a",.9),(2,2,.8,"b",.5),(4,5,.8,"b",.75)]
        s=local.blockers("a",sample)
        self.assertEqual((s["isolated"],s["visible"]),(3,1))
        self.assertEqual(s["blockers"]["b"]["box"],[2,2,4,5])
        self.assertEqual(s["blockers"]["b"]["example"],[2,2])
        self.assertAlmostEqual(s["blockers"]["b"]["max_lead"],.3)

    def test_unseen_unresolved_and_ties(self):
        self.assertEqual(local.blockers("a",[])["coverage"],"empty")
        z=local.blockers("a",[(0,0,.05,None,None),(5,5,1.,"b",1.)])
        self.assertEqual(z["coverage"],"partial")
        self.assertEqual(z["unresolved"],1)
        self.assertEqual(z["blockers"]["b"]["coincident"],1)

    def test_non_finite_direction(self):
        item=dict(insert="a",housing="b",axis=[0,0,1])
        for axis in ([0,0,0],[0,1],[0,True,1],[0,math.inf,1]):
            with self.assertRaises(ValueError):
                local.settings({"sections":[dict(item,axis=axis)]},{"a","b"},[])
        with self.assertRaises(ValueError):
            local.settings({"sections":[item,dict(item,axis=[0,0,2])]},{"a","b"},[])

    def test_omit_views_and_flags(self):
        plan=local.settings({"targets":["b"],"cameras":[]},{"a","b"},["cam"])
        self.assertEqual(plan[:3],(["b"],0,[]))
        self.assertIsNone(plan[-1])
        self.assertIsNone(local.inspect(None,None,{}, {}, {}, {}, None, None))
        self.assertIsNone(local.inspect(None,None,{}, {}, {"b":{}}, {"local_review":False}, None, None))

    def test_invalid_options_and_scope(self):
        for o in (None,{"near":True},{"near":-1},{"near":float("nan")},{"limit":0},
                  {"limit":False},{"warp_deg":181},{"warp_deg":float("inf")},
                  {"targets":["a","a"]},{"targets":[]},{"cameras":["other"]},{"unknown":1}):
            with self.subTest(options=o), self.assertRaises(ValueError):
                local.settings(o,{"a"},["cam"])


def scene(side, pixels=(), frame=1, projection="cam"):
    samples = [(0,0,2.,"shell",2.)]+[(x,y,2.,"pin",1.5)for x,y in pixels]
    row = local.blockers("shell",samples)
    contact = dict(pair=["pin","shell"],kind="crossing",surface_gap=0,declared=True)
    change = dict(schema=1,frame=frame,units=["METRIC",1],near=0,scope=["shell","pin"],
                  targets=["pin"], contacts=[contact],
                  cameras={"front":dict(projection=projection,items={"shell":row})})
    return dict(sha256="x",objects=[dict(name="shell",geometry="s"),dict(name="pin",geometry=side)],
                local_review=change)


def delta(a,b):
    return compare(a,b)["local_review"]


class History(unittest.TestCase):
    def test_hidden_change_at_same_contact(self):
        d=delta(scene("x"),scene("y",[(2,3)]))
        self.assertEqual(d["contacts"]["unchanged_neighbors"],["shell"])
        v=d["cameras"]["front"]["changes"][0]
        self.assertEqual((v["target"],v["blocker"],v["before"],v["after"]),("shell","pin",0,1))
        self.assertTrue(v["neighbors_in_both"])
        self.assertEqual(v["modified"],["pin"])
        self.assertFalse(d["contacts"]["pairs"][0]["changed"])

    def test_equal_counts_different_pixels(self):
        x=scene("x",[(1,1),(2,2),(4,4)])
        y=scene("y",[(1,1),(2,3),(4,4)])
        self.assertEqual(len(delta(x,y)["cameras"]["front"]["changes"]),1)
        self.assertFalse(delta(x,x)["cameras"]["front"]["changes"])

    def test_missing_not_zero(self):
        x=scene("x")
        self.assertFalse(delta(x,{})["same_snapshot_basis"])
        y=scene("y")
        y["local_review"]["cameras"]["front"]["items"]["shell"]=local.blockers("shell",[])
        v=delta(x,y)["cameras"]["front"]
        self.assertEqual(v["unmeasured"],["shell"])
        self.assertEqual(v["changes"],[])

    def test_changed_frame_or_camera(self):
        for l in (scene("y",[(1,1)],frame=2),scene("y",[(1,1)],projection="another")):
            v=delta(scene("x"),l)["cameras"]["front"]
            self.assertFalse(v["comparable"])
            self.assertEqual(v["changes"],[])

    def test_changed_cut_and_scope(self):
        a,b=scene("x"),scene("y")
        b["local_review"].update(contacts=[],targets=["other"])
        self.assertIsNone(delta(a,b)["contacts"]["pairs"][0]["changed"])
        b["local_review"].update(near=.1,targets=["pin"])
        self.assertFalse(delta(a,b)["contacts"]["same_radius"])

    def test_shading_topology_and_threshold(self):
        p=[(0,0,0),(1,0,0),(1,1,0),(0,1,1)]
        x=sheet(p,[(0,1,2,3)],threshold=10)
        x.update(index_map="a",shading="hard")
        a,b=scene("x"),scene("y")
        a["local_review"]["shape"]={"pin":x}
        b["local_review"]["shape"]={"pin":dict(x,index_map="b",shading="curved")}
        row=delta(a,b)["shape"]["pin"]
        self.assertFalse(row["above"]["comparable"])
        self.assertFalse(row["same_shading"])
        self.assertFalse(row["edge_samples_comparable"])
        b["local_review"]["shape"]["pin"]=dict(x,quads=dict(x["quads"],above=dict(degrees=40,faces=[])))
        self.assertFalse(delta(a,b)["shape"]["pin"]["above"]["comparable"])

    def test_sections_missing_units_or_changed_axis(self):
        a,b=scene("x"),scene("y")
        s=dict(spec=dict(insert="pin",housing="shell",axis=[0,0,1]),coverage="measured",minimum=-.1)
        a["local_review"]["sections"]=[s]
        b["local_review"]["sections"]=[dict(s,minimum=.3)]
        self.assertAlmostEqual(delta(a,b)["sections"][0]["minimum_change"],.4)
        b["local_review"]["units"]=["METRIC",.01]
        self.assertIsNone(delta(a,b)["sections"][0]["minimum_change"])
        b["local_review"].update(units=["METRIC",1],sections=[dict(s,coverage="unmeasured")])
        self.assertFalse(delta(a,b)["sections"][0]["comparable"])
        b["local_review"]["sections"]=[dict(s,spec=dict(s["spec"],axis=[0,0,-1]))]
        self.assertEqual([row["comparable"] for row in delta(a,b)["sections"]],[False,False])

    def test_old_reports_without_extra_data(self):
        self.assertNotIn("local_review",compare({},{}))
        json.dumps(delta(scene("x"),{}),allow_nan=False)


    def test_new_cover_and_recovery_are_directional(self):
        x,y=scene("v1"),scene("v2",[(3,4),(3,5)])
        v=delta(x,y)["cameras"]["front"]
        self.assertEqual(len(v["new_cover"]),1)
        self.assertFalse(v["cleared_cover"])
        r=delta(y,x)["cameras"]["front"]
        self.assertEqual(len(r["cleared_cover"]),1)
        self.assertFalse(r["new_cover"])

    def test_coplanar_or_near_only_do_not_imply_cover(self):
        x,y=scene("v1"),scene("v2",[(3,4)])
        for a in [x,y]:
            a["local_review"]["contacts"][0]["kind"]="near"
        self.assertFalse(delta(x,y)["cameras"]["front"]["new_cover"])
        for a in [x,y]:
            a["local_review"]["contacts"][0]["kind"]="crossing"
        y["local_review"]["cameras"]["front"]["items"]["shell"]=local.blockers(
            "shell",[(0,0,2.,"shell",2.),(2,1,2.,"pin",2.)])
        v=delta(x,y)["cameras"]["front"]
        self.assertTrue(v["changes"])
        self.assertFalse(v["new_cover"])

    def test_changes_on_both_sides_are_still_listed(self):
        x,y=scene("v1"),scene("v2",[(3,4)])
        y["objects"][0]["geometry"]="s2"
        v=delta(x,y)["cameras"]["front"]
        self.assertEqual(len(v["changes"]),1)
        self.assertEqual(v["changes"][0]["modified"],["pin","shell"])
        self.assertFalse(v["new_cover"])

    def test_sub_rounding_coordinate_changes(self):
        a,b=scene("rounded"),scene("rounded")
        a["local_review"]["exact"]={"shell":"a"}
        b["local_review"]["exact"]={"shell":"b"}
        self.assertEqual(delta(a,b)["objects"]["changed"],{"shell":["geometry"]})

    def test_faces_aligned_only_when_coverage_is_comparable(self):
        p=[(0,0,0),(1,0,0),(1,1,0),(0,1,1)]
        x=sheet(p,[(0,1,2,3)],threshold=10)
        y=sheet(p[:-1]+[(0,1,0)],[(0,1,2,3)],threshold=10)
        a,b=scene("x"),scene("y")
        for doc,v in [(a,x),(b,y)]:
            doc["local_review"]["shape"]={"pin":dict(v,index_map="a",shading="s")}
        self.assertEqual(delta(a,b)["shape"]["pin"]["above"]["removed"],[0])
        b["local_review"]["shape"]["pin"]["quads"]["unmeasured"]=1
        self.assertFalse(delta(a,b)["shape"]["pin"]["above"]["comparable"])

    def test_visible_part_with_unchanged_contact_is_not_scored(self):
        a,b=scene("x"),scene("y",[(1,3)])
        row=delta(a,b)
        for field in ["score","grade","pass","reject","auto_fix"]:
            self.assertNotIn(field,row)

    def test_changed_blocker_without_visibility_gain(self):
        a,b=scene("a",[(1,1),(5,5)]),scene("b")
        v=b["local_review"]["cameras"]["front"]
        v["items"]["shell"]=local.blockers("shell",[(0,0,2.,"shell",2.),
                    (1,1,2.,"strap",1.),(5,5,2.,"strap",1.)])
        result=delta(a,b)["cameras"]["front"]
        lost=result["cleared_cover"][0]
        self.assertEqual((lost["before"],lost["after"]),(2,0))
        self.assertEqual(lost["visible_change"],0)
        self.assertEqual(lost["target_visible"],[1,1])
        self.assertEqual(lost["target_isolated"],[3,3])

    def test_directionally_separate_seen_and_missing(self):
        x,y=scene("v1"),scene("v2")
        y["local_review"].pop("cameras")
        self.assertFalse(delta(x,y)["cameras"]["front"]["comparable"])


class MoreShape(unittest.TestCase):
    def test_smooth_band_with_reversed_face(self):
        p=[(0,0,0),(1,0,0),(2,0,0),(0,1,0),(1,1,0),(2,1,0)]
        row=sheet(p,[(0,1,4,3),(1,4,5,2)])["surface"]
        self.assertEqual(row["omitted"]["inconsistent"],1)
        self.assertIsNone(row["max_turn_deg"])

    def test_non_convex_cut_is_unmeasured(self):
        p,t=prism(1,0,1)
        for i in (2,6):
            p[i]=(-.5,-.5,p[i][2])
        data=local.section(g,prism(.2,-1,.5),(p,t),[0,0,1])
        self.assertEqual(data["coverage"],"unmeasured")
        self.assertNotIn("outside",data)

    def test_rim_is_independent_of_triangle_order(self):
        p,t=prism(.9,-1,.5)
        r=local.section(g,(p,list(reversed(t))),prism(1,0,1),[0,0,1])
        self.assertEqual(r["samples"],4)
        self.assertAlmostEqual(r["minimum"],.1)


if __name__ == "__main__":
    unittest.main()
