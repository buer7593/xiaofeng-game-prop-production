"""离线投影、相对转角和缺测回归，不需要安装 Blender。"""
import json
import math
from pathlib import Path
import runpy
from types import SimpleNamespace
import unittest

BASE = Path(__file__).resolve().parents[1]
SKILL = BASE if (BASE/"scripts/asset_review.py").is_file() else next((BASE/".agents/skills").glob("xiaofeng-*"))
LIB = SKILL/"scripts"
GM = SimpleNamespace(**runpy.run_path(str(LIB/"geometry_motion.py")))
Measure = runpy.run_path(str(LIB/"mechanism.py"))["Measurements"]
compare = runpy.run_path(str(LIB/"compare_reviews.py"))["compare"]


def mat(angle=0, xyz=(0,0,0), axis=2):
    c,s = math.cos(math.radians(angle)), math.sin(math.radians(angle))
    a,b = (axis+1)%3,(axis+2)%3
    m = [[int(i==j) for j in range(3)]+[float(xyz[i])] for i in range(3)]
    m[a][a]=m[b][b]=c
    m[a][b],m[b][a]=-s,s
    return m


def strips(*limits, axis=0):
    vertices,faces = [],[]
    for l,h in limits:
        a = len(vertices)
        for v,e in [(l,0),(l,1),(h,0)]:
            p = [0,0,0]
            p[axis]=v
            p[(axis+1)%3]=e
            vertices.append(p)
        faces.append([a,a+1,a+2])
    return (vertices,faces,None,None)


def setup(kind, **args):
    spec = dict(pair=["a","b"],axis="X" if kind=="engagements" else "Z")
    if kind=="drives":
        spec.update(ratio=.5)
    spec.update(args)
    return Measure(GM,{kind:[spec]},set("ab"),set("abr"))


def guide(a, b, ref=None, other=None, **opts):
    tool = setup("engagements",**opts)
    tool.observe(1,dict(a=a,b=b).__getitem__,dict(a=mat(),b=other or mat(),r=ref).__getitem__)
    return tool.finish()["engagements"][0]


def spin(poses, plane=2, **opts):
    tool = setup("drives",**opts)
    for t,p in enumerate(poses):
        def at(n):
            return mat(p["abr".index(n)],axis=plane)
        tool.observe(t,None,at)
    return tool.finish()["drives"][0]


def as_report(key,measure):
    # 模拟 JSON 往返，确保没有 NaN、Infinity 或 Blender 对象。
    value={"motion":{key:[measure],"frames":[s["frame"] for s in measure["samples"]]}}
    return json.loads(json.dumps(value,allow_nan=False))


class Engagement(unittest.TestCase):
    def test_inside_and_extension(self):
        value=guide(strips((0,10)),strips((5,8)),min_length=4)
        self.assertEqual(value["minimum_length"],[1,3])
        self.assertEqual(value["short_frames"],[1])
        self.assertEqual(value["maximum_gap"],[1,0])
        self.assertEqual(value["coverage"],"complete")

    def test_separated_ends(self):
        value=guide(strips((0,5)),strips((7,16)))
        self.assertEqual(value["separated_frames"],[1])
        self.assertEqual(value["minimum_signed"],[1,-2])
        self.assertEqual(value["minimum_length"],[1,0])
        self.assertEqual(value["maximum_gap"],[1,2])

    def test_tip_contact_is_not_overlap(self):
        row=guide(strips((0,3)),strips((3,4)))
        self.assertEqual(row["separated_frames"],[])
        self.assertEqual(row["minimum_signed"],[1,0])
        self.assertEqual(row["short_frames"],[])

    def test_separate_bushings(self):
        row=guide(strips((0,2),(8,11)),strips((1,10)))["samples"][0]
        self.assertEqual(row["total_overlap"],3)
        self.assertEqual(row["length"],2)
        row=guide(strips((0,2),(8,11)),strips((3,5)))
        self.assertEqual(row["maximum_gap"][1],1)

    def test_trim_obeys_axis_and_units(self):
        a,b=strips((0,8)),strips((4,20))
        self.assertEqual(guide(a,b,trim=[[0,1],[2,0]])["minimum_length"][1],1)
        self.assertEqual(guide(a,b,trim=[[1,0],[0,2]],axis="-X")["minimum_length"][1],1)
        bad=guide(a,b,trim=[[8,0],[0,0]])
        self.assertEqual(bad["coverage"],"unmeasured")
        self.assertIsNone(bad["minimum_signed"])

    def test_reference_rotates_without_rescaling(self):
        ref=mat(90)
        for row in ref:
            row[0]*=2
        value=guide(strips((0,4),axis=1),strips((3,6),axis=1),reference="r",ref=ref)
        self.assertAlmostEqual(value["minimum_signed"][1],1,places=6)

    def test_non_cardinal_axis(self):
        value=guide(strips((0,3)),strips((1,8)),axis=[2,2,0])
        self.assertAlmostEqual(value["minimum_signed"][1],math.sqrt(2),places=6)

    def test_offset_is_separate_from_length(self):
        row=guide(strips((0,5)),strips((3,7)),max_offset=.9,other=mat(0,(0,.8,.6)))
        self.assertEqual(row["maximum_offset"],[1,1])
        self.assertEqual(row["minimum_signed"],[1,2])
        self.assertEqual(row["offset_frames"],[1])
        self.assertIsNone(row["minimum_length"])
        self.assertEqual(row["coverage"],"unmeasured")

    def test_invalid_and_empty_window(self):
        for kw in (dict(axis=[0,0,0]), dict(trim=[[1,1],[0,-1]]),dict(min_length=True),
                   dict(max_offset=-1),dict(pair=["a","r"]),dict(when=[8,1]),dict(axis="Q"),
                   dict(when=[0,float("nan")]),dict(extra=1),dict(reference="missing")):
            with self.subTest(kw=kw),self.assertRaises(ValueError):
                setup("engagements",**kw)
        row=guide(strips((0,1)),strips((0,1)),when=[2,3])
        self.assertEqual(row["coverage"],"unmeasured")
        self.assertIsNone(row["minimum_length"])

    def test_offset_partial_coverage(self):
        z=setup("engagements",max_offset=.1)
        for i,y in enumerate([0,1,0]):
            z.observe(i,lambda _:strips((1,5)),lambda n:mat(0,(0,y if n=="b" else 0,0)))
        row=z.finish()["engagements"][0]
        self.assertEqual(row["coverage"],"partial")
        self.assertEqual(row["offset_frames"],[1])
        self.assertEqual([x["length"] for x in row["samples"]],[4,None,4])


class Phase(unittest.TestCase):
    def test_output_returns_on_time_after_drift(self):
        measure=spin([(0,0),(90,75),(180,90)],max_error_deg=1)
        self.assertAlmostEqual(measure["ending_error_deg"],0)
        self.assertEqual(measure["exceeded_frames"],[1])
        self.assertAlmostEqual(measure["peak_error_deg"][1],30)

    def test_unwrap_multiple_revolutions(self):
        poses=[(170+i*90,-65+i*45) for i in range(17)]
        out=spin(poses,ratio=[20,40])
        self.assertAlmostEqual(out["peak_error_deg"][1],0)
        self.assertAlmostEqual(out["input_range_deg"],1440)
        self.assertAlmostEqual(out["samples"][-1]["output_deg"],720)

    def test_missing_turn_is_not_wrapped_to_zero(self):
        row=spin([(i*90,0)for i in range(9)])
        self.assertAlmostEqual(row["ending_error_deg"],-360)

    def test_external_gears_and_initial_bias(self):
        row=spin([(2,183),(62,153),(122,123)],ratio=[-1,2],initial_error_deg=-5)
        self.assertAlmostEqual(row["ending_error_deg"],-5)
        self.assertEqual(row["exceeded_frames"],[])

    def test_moving_reference(self):
        poses=[(0,0,0),(60,45,30),(120,90,60)]
        self.assertAlmostEqual(spin(poses)["ending_error_deg"],30)
        self.assertAlmostEqual(spin(poses,reference="r")["ending_error_deg"],0)

    def test_axis_orientation_and_reversal(self):
        poses=[(0,0),(60,40),(0,0)]
        for name,idx in [("X",0),("Y",1),("Z",2)]:
            row=spin(poses,idx,axis="-"+name)
            self.assertAlmostEqual(row["peak_error_deg"][1],-10)
            self.assertAlmostEqual(row["ending_error_deg"],0)

    def test_degenerate_marker_does_not_validate(self):
        row=spin([(0,0),(1,1)],markers=["Z","Y"])
        self.assertIsNone(row["peak_error_deg"])
        self.assertEqual(row["coverage"],"unmeasured")
        self.assertEqual(len(row["unmeasured"]),2)

    def test_half_turn_ambiguity_not_bridged(self):
        row=spin([(0,0),(30,15),(210,105),(230,115)])
        self.assertEqual(row["coverage"],"partial")
        self.assertEqual([v[0] for v in row["unmeasured"]],[2,3])
        self.assertEqual(len(row["samples"]),2)

    def test_speed_guard(self):
        for limits in [[180,90],[45,45]]:
            row=spin([(0,0),(60,30)],speed_bounds=limits)
            self.assertEqual(row["coverage"],"unmeasured")
            self.assertIsNone(row["ending_error_deg"])
        self.assertEqual(spin([(0,0),(60,30)],speed_bounds=[90,45])["coverage"],"complete")

    def test_sliced_window_and_insufficient_input(self):
        row=spin([(0,0),(40,30),(120,70)],when=[1,2])
        self.assertAlmostEqual(row["ending_error_deg"],0)
        self.assertEqual(row["samples"][0]["frame"],1)
        self.assertEqual(spin([(0,0)])["coverage"],"unmeasured")
        self.assertEqual(spin([(0,0),(0,0)])["input_range_deg"],0)

    def test_improper_reference(self):
        m=mat()
        m[1][0]=.5
        z=setup("drives",reference="r")
        z.observe(1,None,lambda n: m if n=="r" else mat())
        self.assertTrue(z.finish()["drives"][0]["unmeasured"])

    def test_reject_invalid_ratio_axis_and_context(self):
        for kw in [dict(ratio=0),dict(ratio=[2,0]),dict(ratio=float("inf")),dict(ratio=False),
                   dict(speed_bounds=[0,45]),dict(pair=["a","a"]),dict(reference="a"),
                   dict(max_error_deg=-1),dict(markers=["Y"]),dict(axis=[1,0,False])]:
            with self.subTest(kw=kw),self.assertRaises(ValueError):
                setup("drives",**kw)


class Evidence(unittest.TestCase):
    def test_independent_switches(self):
        self.assertEqual(Measure(GM,{},set(),set()).finish(),{})
        self.assertNotIn("drives",setup("engagements").finish())
        self.assertNotIn("engagements",setup("drives").finish())

    def test_compare_missing_not_zero(self):
        doc=as_report("engagements",guide(strips((0,5)),strips((2,9))))
        comparison=compare({},doc)["engagements"][0]
        self.assertFalse(comparison["comparable"])
        self.assertIsNone(comparison["before"])
        self.assertEqual(comparison["after"]["minimum_length"][1],3)

    def test_compare_same_spec_samples_and_coverage(self):
        def run(poses,**kw):
            return as_report("drives",spin(poses,**kw))
        poses=[(0,0),(80,80),(160,80)]
        before=run(poses)
        after=run([(0,0),(80,40),(160,80)])
        pair=compare(before,after)["drives"][0]
        self.assertTrue(pair["comparable"])
        self.assertAlmostEqual(pair["before"]["peak_error_deg"][1],40)
        self.assertAlmostEqual(pair["after"]["peak_error_deg"][1],0)
        for other in [run(poses,ratio=1),run(poses[:2]),run([(0,0),(180,90),(200,100)])]:
            self.assertFalse(any(x["comparable"] for x in compare(before,other)["drives"]))

    def test_no_implicit_default_tolerances(self):
        row=spin([(1,0),(91,1)])
        self.assertGreater(abs(row["ending_error_deg"]),40)
        self.assertEqual(row["exceeded_frames"],[])
        with self.assertRaises(ValueError):
            item=dict(pair=["a","b"],axis="X")
            Measure(GM,{"engagements":[item,item]},set("ab"),set("abr"))



class AdditionalEvidence(unittest.TestCase):
    def test_parallel_but_separate(self):
        outer,inner=strips((0,5)),strips((1,4))
        for vertex in inner[0]:
            vertex[1]+=6
        row=guide(outer,inner)
        self.assertEqual(row["minimum_signed"],[1,3])
        self.assertIsNone(row["minimum_length"])
        self.assertEqual(row["disjoint_frames"],[1])
        self.assertEqual(row["coverage"],"unmeasured")

    def test_input_stationary_and_unbounded_sampling(self):
        row=spin([(0,0),(360,360)],ratio=1)
        self.assertEqual(row["sampling"],"assumes_steps_under_180_deg")
        self.assertLess(row["input_range_deg"],.000001)
        self.assertFalse(row["input_motion_observed"])

    def test_phase_does_not_report_end_after_ambiguous_step(self):
        row=spin([(0,0),(20,12),(200,90),(225,120)])
        self.assertEqual(row["coverage"],"partial")
        self.assertAlmostEqual(row["peak_error_deg"][1],2)
        self.assertIsNone(row["ending_error_deg"])
        self.assertEqual(row["unmeasured"][0][0],2)

    def test_drop_and_recover_both_directions(self):
        row=spin([(0,0),(45,42.5),(90,25),(100,50)],markers=["X","Y"])
        self.assertAlmostEqual(row["minimum_error_deg"][1],-20)
        self.assertAlmostEqual(row["maximum_error_deg"][1],20)
        self.assertAlmostEqual(row["ending_error_deg"],0)
        self.assertTrue(row["input_motion_observed"])

    def test_reference_reorients_axis_out_of_world_plane(self):
        def mul(x,y):
            return [[sum(x[k][i]*y[i][j]for i in range(3))for j in range(4)]for k in range(3)]
        tool=setup("drives",reference="r",markers=["X","Y"])
        for i,(u,w,roll) in enumerate([(0,0,0),(90,45,85),(180,90,179),(270,135,260)]):
            ref=mat(roll,axis=0)
            m=dict(r=ref,a=mul(ref,mat(u)),b=mul(ref,mat(w)))
            tool.observe(i,None,m.__getitem__)
        state=tool.finish()["drives"][0]
        self.assertAlmostEqual(state["input_range_deg"],270)
        self.assertAlmostEqual(state["peak_error_deg"][1],0)

    def test_comparison_catches_different_motion_despite_equal_peak(self):
        def item(x):
            return as_report("drives",spin([(0,0),(30,60),(60,x),(90,45)]))
        result=compare(item(40),item(15))["drives"][0]
        self.assertTrue(result["comparable"])
        self.assertAlmostEqual(result["max_change"][1],-25)
        self.assertEqual(result["max_change"][0],2)

    def test_guide_summary_numerically_matches_samples(self):
        v=setup("engagements",min_length=2)
        for t,lo in enumerate([1,3,4,6,4,1]):
            v.observe(t,lambda key:strips((0,5) if key=="a" else (lo,lo+5)),lambda _:mat())
        summary=v.finish()["engagements"][0]
        self.assertEqual(summary["minimum_signed"],[3,-1])
        self.assertEqual(summary["short_frames"],[2,3,4])
        self.assertEqual(summary["separated_frames"],[3])


if __name__=="__main__":
    unittest.main()
