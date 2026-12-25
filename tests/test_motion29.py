"""Offline probes. Run with python -B -m unittest discover -s tests."""
from itertools import product
from pathlib import Path
import json
import math
import runpy
import unittest

BASE=Path(__file__).resolve().parents[1]
SCRIPTS=BASE/"scripts" if (BASE/"scripts/asset_review.py").is_file() else next((BASE/".agents/skills").glob("xiaofeng-*"))/"scripts"
g=runpy.run_path(str(SCRIPTS/"geometry_motion.py"))
compare=runpy.run_path(str(SCRIPTS/"compare_reviews.py"))["compare"]


def box(lo,hi):
    coords=list(product(*zip(lo,hi)))
    faces=[]
    for k in range(3):
        for val in [lo[k],hi[k]]:
            a,b,c,d=[i for i,p in enumerate(coords) if p[k]==val]
            faces.extend([(a,b,d),(a,d,c)])
    return coords,faces,(lo,hi),None


def wheel(center=.5,r=.25,angle=.09):
    vertices=[(math.sin(ang)*r,y,center+math.cos(ang)*r)
              for y in [-.11,.11] for ang in (i*math.tau/16+angle for i in range(16))]
    ids=[]
    for i in range(16):
        j=(i+1)%16
        ids.extend([(i,j,i+16),(i+16,j,j+16)])
    bounds=tuple(tuple(fn(v[k] for v in vertices) for k in range(3)) for fn in (min,max))
    return vertices,ids,bounds,None


class RepairCases(unittest.TestCase):
    def test_returning_tip_disjoint_quads(self):
        vs=[(-1,-1,0),(1,-1,0),(1,1,0),(-1,1,0),
            (-.5,.2,-1),(.5,.2,-1),(.5,.2,1),(-.5,.2,1)]
        polys=[(0,1,2,3),(4,5,6,7)]
        ts=[(0,1,2),(0,2,3),(4,5,6),(4,6,7)]
        pairs=list(product(range(4),repeat=2))
        def scan(rows):return g["nonadjacent"](rows,polys,ts,[0,0,1,1],pairs)
        before=scan(vs)
        self.assertEqual(before["face_pairs"],[[0,1]])
        self.assertGreater(before["triangle_pairs"],1)
        self.assertFalse(scan(vs[:4]+[(x,y,z+2)for x,y,z in vs[4:]])["faces"])
        self.assertFalse(g["nonadjacent"](vs,[polys[0],(0,4,5,6,7)],ts,[0,0,1,1],pairs)["faces"])

    def test_surface_contacts_do_not_become_crossings(self):
        a=[(0,0,0),(2,0,0),(0,2,0)]
        for b in (a,[(0,0,0),(0,1,0),(1,0,0)],[(0,0,-1),(0,0,1),(-1,-1,0)],
                  [(1,0,0),(1,1,0),(1,1,1)],[(0,0,0)]*3):
            self.assertFalse(g["crosses"](a,b))

    def test_rim_coachwork_all_angles(self):
        for i in range(16):
            w=wheel(angle=i*.031)
            for old,expected in [(True,"negative"),(False,"positive")]:
                d=box((-.9,-.6,.709 if old else .78),(.9,.6,.84))
                result,state=g["plane_gap"](g["box_bounds"](d),w,"-Z")
                self.assertEqual(state,"measured")
                self.assertEqual("negative" if result<0 else "positive",expected)
                if old:self.assertEqual(g["classify"](d,w,d[2],None),"inside_box")
            self.assertEqual(list(g["group_pairs"](["deck","wheel"],{"deck":d,"wheel":w}.__getitem__)),[])

    def test_clipped_tread_at_rail(self):
        rail=box((-1,-.04,0),(1,.05,.25))
        dist=g["plane_gap"]
        for pos,answer in [(.5,0),(.502,.002),(.497,-.003)]:
            v,status=dist(rail[2],wheel(pos,angle=0),"+Z")
            self.assertEqual(status,"measured")
            self.assertAlmostEqual(v,answer)

    def test_projection_miss_is_not_zero(self):
        w=wheel()
        box2=box((.19,-.25,.75),(.4,.23,.83))
        d,status=g["plane_gap"](box2[2],w,"-Z")
        self.assertGreater(d,.05)
        for lo,hi in [((.4,-1,.74),(.6,1,.83)),((-1,-1,.2),(1,1,.21))]:
            self.assertIsNone(g["plane_gap"]((lo,hi),w,"-Z")[0])

    def test_non_box_reference_is_unmeasured(self):
        b=box((0,0,0),(1,1,1))
        b[0][-1]=(.8,1,1)
        self.assertIsNone(g["box_bounds"](b))
        self.assertEqual(g["plane_gap"](None,wheel(),"+Z"),(None,"unsupported_reference"))

    def test_chamfered_footprint(self):
        ring=[(-1,-.6),(-.6,-1),(.6,-1),(1,-.6),(1,.6),(.6,1),(-.6,1),(-1,.6)]
        vs=[(x,y,.3)for x,y in ring]
        ref=(vs,[(0,i,i+1)for i in range(1,7)],((-1,-1,0),(1,1,.3)),None)
        for pos,value in [(.3,0),(.31,.01),(.28,-.02)]:
            body=box((-.3,-.04,pos),(.3,.04,.5))
            gap,state=g["patch_gap"](ref,body,"+Z")
            self.assertEqual(state,"measured")
            self.assertAlmostEqual(gap,value)
        outside=box((.86,.86,.3),(.96,.96,.5))
        self.assertEqual(g["patch_gap"](ref,outside,"+Z")[1],"no_footprint")
        self.assertEqual(g["patch_gap"](ref,outside,"-Z")[1],"unsupported_reference")

    def test_midpoints_and_negative_frames(self):
        ts=g["sample_times"]([-.5,-1,.25,.25],0,2)
        self.assertEqual(ts,[-1,-.75,-.5,-.125,.25])
        self.assertEqual(g["sample_times"]([],7.25),[7.25])
        class Scene:
            def frame_set(self,t,subframe):
                self.frame_current=t
                self.frame_subframe=subframe
        s=Scene()
        g["seek"](s,-.25)
        self.assertEqual((s.frame_current,s.frame_subframe),(-1,.75))
        for f in (True,float("inf"),float("nan"),"5",1048575):
            with self.assertRaises(ValueError):g["sample_times"]([f],0)
        for v in (0,True,1.2):
            with self.assertRaises(ValueError):g["sample_times"]([0,1],0,v)

    def test_axis_and_handoff_windows(self):
        vals=g["probes"]([{"pair":["axis","wheel"],"axis":"Y","when":[3.5,4]}],["axis","wheel"])
        for t in (3,3.5,4.5):
            g["monitor_frame"](t,None,{},[],[],vals,{},{"axis":(1,3,2),"wheel":(1,20,2.03)}.__getitem__)
        stat=g["conclude"](vals,{}, {},[], [3,3.5,4.5],set())["probes"][0]
        self.assertEqual(stat["minimum"][0],3.5)
        self.assertAlmostEqual(stat["maximum"][1],.03)
        self.assertEqual(stat["coverage"],"complete")
        for k in [{"axis":"Y","face":"+X"},{"face":"bad"},{"face":"-Z","when":[2,1]},{"axis":"X","tolerance":-1}]:
            with self.assertRaises(ValueError):g["probes"]([dict(k,pair=["a","b"])],["a","b"])

    def test_expected_does_not_erase_contact(self):
        events={}
        group={"cart":["rim","deck"]}
        a=box((-.5,-.55,.71),(.5,.55,.86))
        fetch={"rim":wheel(),"deck":a}.__getitem__
        g["monitor_frame"](8.25,fetch,group,["cart"],{("rim","deck")},[],events,None)
        item=next(iter(events.values()))
        self.assertTrue(item["expected_contact"])
        self.assertEqual(item["penetration_frames"],[8.25])


class Boundaries(unittest.TestCase):
    def test_crossing_on_tessellation_diagonal(self):
        vs=[(-1,-1,0),(1,-1,0),(1,1,0),(-1,1,0),
            (-.5,-.5,-1),(.5,.5,-1),(.5,.5,1),(-.5,-.5,1)]
        polys=[(0,1,2,3),(4,5,6,7)]
        for cut in [[(0,1,2),(0,2,3)],[(1,2,3),(1,3,0)]]:
            r=g["nonadjacent"](vs,polys,cut+[(4,5,6),(4,6,7)],[0,0,1,1],product(range(4),repeat=2))
            self.assertEqual(r["face_pairs"],[[0,1]])
        # Two sheets on the same side meet on a real edge. This is not a crossing.
        vs[1]=(-.3,.8,0)
        r=g["nonadjacent"](vs,polys,[(0,1,2),(0,2,3),(4,5,6),(4,6,7)],
                            [0,0,1,1],product(range(4),repeat=2))
        self.assertFalse(r["pair_count"])

    def test_loose_vertices_excluded(self):
        r=runpy.run_path(str(SCRIPTS/"asset_review.py"))
        wheel_v,faces,bounds,_=wheel(angle=0)
        vs,ts=r["triangle_surface"]([(0,0,.81)]+wheel_v,[tuple(i+1 for i in x)for x in faces])
        self.assertEqual(ts,faces)
        self.assertEqual(vs,wheel_v)
        plate=box((-.9,-.6,.78),(.9,.6,.84))
        gap,_=g["plane_gap"](plate[2],(vs,ts,bounds,None),"-Z")
        self.assertAlmostEqual(gap,.03)

    def test_touches_chamfer_corner_only(self):
        ring=[(-1,-.5),(-.5,-1),(.5,-1),(1,-.5),(1,.5),(.5,1),(-.5,1),(-1,.5)]
        ref=([(x,y,.3)for x,y in ring],[(0,i,i+1)for i in range(1,7)],((-1,-1,0),(1,1,.3)),None)
        for at in [.75,.751]:
            body=box((at,at,.28),(.95,.95,.5))
            self.assertEqual(g["patch_gap"](ref,body,"+Z"),(None,"no_footprint"))
        body=box((.74,.74,.28),(.95,.95,.5))
        self.assertAlmostEqual(g["patch_gap"](ref,body,"+Z")[0],-.02)

    def test_declared_contact_union_and_frame_restore(self):
        from types import SimpleNamespace as NS
        r=runpy.run_path(str(SCRIPTS/"asset_review.py"))
        fn=r["motion_review"]
        class Scene:
            frame_current=10
            frame_subframe=.125
            def frame_set(self,t,subframe=0):
                self.frame_current,self.frame_subframe=t,subframe
        scene=Scene()
        source={k:NS(evaluated_get=lambda graph, name=k:name)for k in ("wheel","deck")}
        solids={"deck":box((-.5,-.55,.71),(.5,.55,.86)),"wheel":wheel()}
        fn.__globals__["solid"]=solids.__getitem__
        fn.__globals__["separation"]=lambda *unused:0
        out=fn(scene,None,source,{"cart":list(source)},dict(frames=[1,8.5,12],keys=False,substeps=2,
                    within=["cart"],contacts=[["wheel","deck"]],pairs=[["deck","wheel"]]))
        self.assertEqual(out["declared_contacts"][0]["hit_frames"],[1,4.75,8.5,10.25,12])
        self.assertEqual(out["frames"],out["internal"]["hits"][0]["penetration_frames"])
        self.assertEqual((scene.frame_current,scene.frame_subframe),(10,.125))
        fn.__globals__["solid"]=lambda n:1/0
        with self.assertRaises(ZeroDivisionError):
            fn(scene,None,source,{"cart":list(source)},dict(frames=[.5],keys=False,within=["cart"]))
        self.assertEqual((scene.frame_current,scene.frame_subframe),(10,.125))

    def test_declared_and_unmarked_events_stay_separate(self):
        h=[{"pair":["deck","wheel"],"expected_contact":False,"penetration_frames":[1]},
           {"pair":["axle","wheel"],"expected_contact":True,"penetration_frames":[1]}]
        a={"motion":{"frames":[1],"clearance":h}}
        b=json.loads(json.dumps(a))
        for row in b["motion"]["clearance"]:row["penetration_frames"]=[]
        report=compare(a,b)["pairs"]
        self.assertEqual(len(report["removed"]),2)
        self.assertEqual(report["unmarked"]["removed"],[("deck","wheel")])
        b["motion"]["clearance"][0]["expected_contact"]=True
        self.assertIsNone(compare(a,b)["pairs"]["unmarked"])

    def test_compare_contact_frames_and_scope(self):
        d={"source_faces":{"cap":{"folds":[11]}},"motion":{"frames":[1,2],
           "clearance":[{"pair":["a","b"],"surface_frames":[],"minimum":[1,.001],"penetration_frames":[]}],
           "internal":{"groups":{"u":["a","b"],"v":["c","d"]},"hits":[],"declared":[["a","b"]]}}}
        e=json.loads(json.dumps(d))
        e["source_faces"]["cap"]["folds"]=[]
        e["motion"]["internal"]["declared"]=[["b","a"],["c","d"]]
        e["motion"]["clearance"][0].update(minimum=[1,0],surface_frames=[1,2])
        diff=compare(d,e)
        self.assertFalse(diff["within"]["u"]["declarations_changed"])
        self.assertTrue(diff["within"]["v"]["declarations_changed"])
        self.assertEqual(diff["pairs"]["changes"][0]["surface_frames"]["added"],[1,2])
        self.assertEqual(diff["face_quality"]["cap"]["folds"],[[11],[]])
        self.assertEqual(diff["pairs"]["changes"][0]["minimum"],[[1,.001],[1,0]])


class MatchTest(unittest.TestCase):
    def test_no_missing_as_zero(self):
        row={"source_faces":{"a":{"nonadjacent":{"pair_count":0}}}}
        weaker={"source_faces":{"a":{"folds":[]}}}
        val=compare(weaker,row)["self_crossings"]["a"]
        self.assertIsNone(val["before"])
        self.assertFalse(val["comparable"])

    def test_same_coverage_before_claiming_removal(self):
        a={"motion":{"frames":[1,2],"internal":{"groups":{"cart":["a","b"]},"hits":[
            {"group":"cart","pair":["a","b"],"penetration_frames":[1]}]}}}
        b=json.loads(json.dumps(a))
        b["motion"]["internal"]["hits"]=[]
        self.assertEqual(compare(a,b)["within"]["cart"]["removed"],[("a","b")])
        b["motion"]["frames"]=[1.5,2]
        self.assertFalse(compare(a,b)["within"]["cart"]["comparable"])
        b["motion"]["frames"]=[1,2]
        b["motion"]["internal"]["groups"]["cart"].append("c")
        self.assertFalse(compare(a,b)["within"]["cart"]["comparable"])

    def test_camera_and_probe_alignment(self):
        m={"members":{"a":{}},"frame":1,"visible":15,"projection":"p"}
        a={"views":{"cam":{"focus":{"cart":m}}},"motion":{"internal":{"probes":[
            {"spec":{"axis":"X","pair":["a","b"]},"coverage":"complete","samples":[[1,0]]}]}}}
        b=json.loads(json.dumps(a))
        b["views"]["cam"]["focus"]["cart"]["projection"]="q"
        b["motion"]["internal"]["probes"][0]["coverage"]="partial"
        diff=compare(a,b)
        self.assertFalse(diff["probes"][0]["comparable"])
        self.assertFalse(next(iter(diff["visibility"].values()))["comparable"])


if __name__=="__main__":
    unittest.main()
