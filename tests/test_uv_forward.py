"""白模到审核的反例回归。使用合成平面，不操作宿主。"""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_uv_workflow import plan, sample
from uv_approval import check_event
from uv_candidates import suggest
from uv_share import evaluate, layout


class Forward(unittest.TestCase):
    def test_review_does_not_guess_front(self):
        from tempfile import TemporaryDirectory
        from uv_sheet import draw
        with TemporaryDirectory() as temp:
            d = sample()
            for j, value in enumerate((None, "+Y", "-X")):
                spec = plan()
                if value:
                    spec["front"] = value
                a, state = evaluate(d, spec)
                f = Path(temp) / f"{j}.svg"
                draw(f, d, spec, state, a)
                text = f.read_text(encoding="utf8")
                self.assertIn("斜前方 · 从 "+value+" 侧" if value else "观察 A", text)
                if not value:
                    self.assertNotIn("斜前方",text)
                self.assertIn("最近岛距", text)
            with self.assertRaises(ValueError):
                evaluate(d, dict(plan(), front="wrong"))

    def test_wrong_sampling_channel_is_not_blank(self):
        d = sample()
        for x in d["meta"]["objects"]:
            x["materials"][0]["base_color"] = dict(sha256="test", colorspace="sRGB", uv="OtherUV")
        with self.assertRaisesRegex(ValueError, "采样层"):
            evaluate(d, plan())

    def test_hand_rotated_locked_grain_and_mirror(self):
        d = sample()
        p = dict(plan(), orientation=["hero"], rotate=True)
        for matrix in [[[0,1],[-1,0]],[[-1,0],[0,1]]]:
            uv = d["uv"].copy()
            v = uv[4:]
            c = (v.min((0,1))+v.max((0,1)))/2
            uv[4:] = (v-c)@np.array(matrix)+c
            a,_ = evaluate(dict(d,uv=uv), p, d)
            self.assertEqual(a["status"],"blocked")
            self.assertIn("纹向",str(a["blockers"]))

    def test_periodic_gap_from_opposite_borders(self):
        d = sample()
        uv = d["uv"]
        for j in range(3):
            v = uv[2*j:2*j+2]
            v[:] = ((v-v.min((0,1)))*40+[2 if j<2 else 52,10])/64
        regular = evaluate(d,dict(plan(),gap_px=6))[0]
        self.assertAlmostEqual(regular["nearest"]["px"],40)
        periodic = evaluate(d,dict(plan(),gap_px=6,repeat=True))[0]
        self.assertAlmostEqual(periodic["nearest"]["px"],4)
        self.assertEqual(periodic["status"],"blocked")

    def test_different_legacy_images_are_not_a_veto_on_geometry(self):
        d=sample(2)
        for i,x in enumerate(d["meta"]["objects"]):
            x["materials"][0]=dict(slot=0,name=f"old_{i}",base_color=dict(sha256=str(i),uv="UVMap"))
        rows=suggest(d,64)
        self.assertEqual(len(rows["structure_candidates"]),1)
        self.assertFalse(rows["candidates"])
        self.assertEqual(rows["structure_candidates"][0]["evidence"]["binding"],"different_binding")

    def test_inconsistent_plan_rejected_on_both_routes(self):
        for f in (layout,evaluate):
            with self.assertRaisesRegex(ValueError, "权重冲突"):
                f(sample(),dict(plan(),weights={"left":1.25,"right":.75}))

    def test_current_user_phrasings(self):
        def event(text):
            return dict(role="user",reference="synthetic",review_id="test",decision="approve_uv",reply=text)
        for t in ("我确认本版UV","同意这版 UV，继续上色。","木柜与收银台的本版UV排布审核通过。",
                  "本版 UV 通过","UV审核通过了，开始画贴图"):
            check_event(event(t),"test")
        for t in ("上次的 UV 审核通过","UV没通过","不批准本版UV","如果通过本版UV","我觉得造型可以",
                  "我说的是未通过的 UV", "确认本版UV？","UV要等我审核通过后再画贴图"):
            with self.assertRaises(ValueError):
                check_event(event(t),"test")
        with self.assertRaises(ValueError):
            check_event(dict(event("本版UV通过"),role="assistant"),"test")

    def test_alert_when_only_reduced_level_misses_a_face(self):
        d = sample(1)
        p = dict(size=64,atlas="trim",objects=["p0"])
        f = np.array([[0,1,4],[1,2,4],[2,3,4],[3,0,4]])
        u = np.array([[2,2],[62,2],[62,62],[2,62],[32,2.9]])/64
        d.update(f=f,uv=u[f],v=np.c_[u,np.zeros(5)],poly=np.arange(4),slot=np.zeros(4,int))
        d["meta"]["objects"][0].update(equivalent_triangles=4,evaluated_triangles=4)
        result,_ = evaluate(d,p)
        self.assertFalse(result["levels"][0]["missed_triangles"])
        self.assertGreater(result["levels"][1]["missed_triangles"],0)
        self.assertIn("32 档漏采",str(result["warnings"]))

    def test_tiny_mask_difference_is_evidence_only(self):
        d = sample(2)
        d["uv"] = d["uv"].copy()
        d["uv"][2:,:,0] += .02/512
        # Align a 128px boundary so the displacement straddles a pixel centre.
        for j in range(2):
            v=d["uv"][2*j:2*j+2]
            v[:] += [(50.49+j*.02)/512-v[:,:,0].min(),0]
        rows=suggest(d,512)
        self.assertTrue(any(c["evidence"].get("near_footprint") for c in rows["candidates"]))
        self.assertNotIn("approved",rows)


if __name__ == "__main__":
    unittest.main()
