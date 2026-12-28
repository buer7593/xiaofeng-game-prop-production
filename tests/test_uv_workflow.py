"""端到端合成平面与临时审核记录，绝不读取项目资产。"""
import argparse
import contextlib
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from xml.etree import ElementTree

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parents[1]/".agents"/"skills"/"xiaofeng-game-prop-production"
sys.path.insert(0, str(HERE/"scripts"))
import production as prod
import uv_approval as gate
import uv_share as share
import texture_regions as paint


def sample(n=3):
    xy = np.array([[0., 0.], [1, 0], [1, 1], [0, 1]])
    v, f, u, rows, edges = [], [], [], [], []
    for j in range(n):
        start = 4*j
        v.extend(np.column_stack((xy, np.full(4, j))))
        t = np.array([[0,1,2],[0,2,3]] if j%2==0 else [[0,1,3],[1,2,3]])
        f.extend(t+start)
        u.extend((.25*xy+[.05 if j<2 else .61, .05])[t])
        edges.extend([(start+k, start+(k+1)%4) for k in range(4)])
        rows.append(dict(object=f"p{j}", uv="UVMap", render_uv="UVMap", uv_layers=1,
                         equivalent_triangles=2, first_triangle=j*2, evaluated_triangles=2,
                         first_face=j, locked={"other_uv":"keep"}, modifiers=[], shape_keys=False,
                         materials=[dict(slot=0, name=None, base_color=None)]))
    return dict(v=np.array(v), f=np.array(f), poly=np.repeat(np.arange(n),2), uv=np.array(u),
                edges=np.array(edges), flags=np.zeros((4*n,2), bool), loop=np.array(f),
                normals=np.broadcast_to([0.,0.,1.], (2*n,3,3)).copy(), slot=np.zeros(2*n,int),
                meta=dict(objects=rows, scope="static_source_mesh", schema=1, source_sha256="0"*64))


def plan():
    return dict(size=64, gap_px=2, margin_px=2, atlas="wood", objects=["p0","p1","p2"],
                regions=dict(left={"faces":[0]}, right={"faces":[1]}, hero={"objects":["p2"]}),
                groups=[dict(name="legs", members=["left","right"])], weights={"hero":1.25})


class SharedLayout(unittest.TestCase):
    def setUp(self):
        self.d = sample()
        self.p = plan()

    def test_blank_mesh_reversed_diagonal_partial_atlas(self):
        a, _ = share.evaluate(self.d, self.p)
        self.assertEqual((a["original_islands"], a["unique_islands"]), (3,2))
        self.assertEqual(a["levels"][0]["pixels"], 512)
        self.assertEqual(a["levels"][0]["paired"][0]["iou"], 1.)
        self.assertEqual(a["status"], "awaiting_user")

    def test_repeated_whole_island_and_crossing(self):
        self.d["uv"][2:4,:,0] += 1
        with self.assertRaises(ValueError):
            share.evaluate(self.d, self.p)
        self.p["repeat"] = True
        a, s = share.evaluate(self.d, self.p)
        self.assertEqual(len(a["shifts"]),1)
        self.assertEqual(a["unique_islands"],2)
        self.d["uv"][2:4,:,0] -= .1
        with self.assertRaisesRegex(ValueError, "跨格"):
            share.evaluate(self.d, self.p)

    def test_not_just_mask_identity(self):
        self.d["uv"][2,0,0] += .004
        with self.assertRaises(ValueError):
            share.evaluate(self.d,self.p)

    def test_unknown_or_undeclared_overlap(self):
        self.p["groups"] = []
        with self.assertRaisesRegex(ValueError,"重叠"):
            share.evaluate(self.d,self.p)

    def test_other_object_intersects_follower(self):
        self.d["uv"][4:] -= [.5,0]
        with self.assertRaisesRegex(ValueError, "重叠"):
            share.evaluate(self.d,self.p)

    def test_same_space_not_a_duplicate(self):
        self.d["v"][4:8] = self.d["v"][:4]
        with self.assertRaisesRegex(ValueError,"同位"):
            share.evaluate(self.d,self.p)

    def test_hidden_side_intersection_not_allowed(self):
        self.p["protect"]=["left"]
        with self.assertRaisesRegex(ValueError,"独占"):
            share.evaluate(self.d,self.p)
        self.p["protect"]=[]
        self.p["objects"].pop()
        with self.assertRaisesRegex(ValueError,"完整"):
            share.evaluate(self.d,self.p)

    def test_slots_do_not_confer_consent(self):
        self.d["meta"]["objects"][0]["materials"][0]["name"]="other"
        with self.assertRaisesRegex(ValueError,"材质不同"):
            share.evaluate(self.d,self.p)

    def test_undefined_and_partial_island(self):
        self.p["regions"]["left"]={"faces":[99]}
        with self.assertRaises(ValueError):
            share.evaluate(self.d,self.p)
        self.d["poly"][1] = 15
        self.p["regions"]["left"]={"faces":[0]}
        with self.assertRaisesRegex(ValueError,"一部分"):
            share.evaluate(self.d,self.p)

    def test_unknown_fields_and_invalid_budget(self):
        for key,value in (("approved",True),("budget",False),("weights",{"hero":0}),
                          ("margin_px",-1),("size",0),("rotate","no"),("repeat",1)):
            with self.subTest(k=key), self.assertRaises(ValueError):
                share.evaluate(self.d,dict(self.p, **{key:value}))

    def test_separate_islands_aligned_then_packed(self):
        self.d["uv"][2:4] += [.27,0]
        self.p["groups"][0]["align"]={"right":"mirror_u"}
        before=self.d["uv"].copy()
        uv, res=share.layout(self.d,self.p)
        self.assertEqual(len(res["transforms"]),2)
        self.assertTrue(np.array_equal(before,self.d["uv"]))
        report,_=share.evaluate(dict(self.d,uv=uv),self.p,before=self.d)
        self.assertFalse(report["blockers"])
        self.assertEqual(report["shape_changes"]["count"],0)
        self.assertGreater(report["levels"][0]["priority_pixels"],256)
        lengths = lambda a: np.ptp(a.reshape(-1,2), axis=0)
        np.testing.assert_allclose(lengths(uv[4:]), 1.25*lengths(uv[:2]), rtol=1e-5, atol=1e-7)

    def test_new_group_does_not_imply_priority_gain(self):
        from uv_reuse import compare_usage
        old = dict(self.d, uv=self.d["uv"].copy())
        old["uv"][2:4] += [0., .5]
        result, state = share.evaluate(self.d, self.p, old)
        compare_usage(result, state, old, self.p)
        evidence = result["reuse_effect"]
        self.assertEqual(evidence["baseline_kind"], "independent")
        self.assertEqual(evidence["released_follower_pixels"], 256)
        self.assertEqual(evidence["priority_pixel_delta"], 0)
        self.assertEqual(evidence["unique_pixel_delta"], -256)
        self.assertEqual(evidence["linked_regions"], [["left", "right"]])
        self.assertEqual(result["status"], "awaiting_user")
        self.assertEqual(self.d["uv"][2, 0, 1], .05)

    def test_existing_alias_and_absent_priority_are_not_new_gains(self):
        from uv_reuse import compare_usage
        self.p.pop("weights")
        out, state = share.evaluate(self.d, self.p, self.d)
        compare_usage(out, state, self.d, self.p)
        note = out["reuse_effect"]
        self.assertEqual(note["baseline_kind"], "same_groups")
        self.assertEqual(note["released_follower_pixels"], 0)
        self.assertIsNone(note["priority_pixel_delta"])
        self.assertEqual(note["unique_pixel_delta"], 0)

    def test_priority_is_measured_and_invalid_baseline_is_not_counted(self):
        from uv_reuse import compare_usage
        old = dict(self.d, uv=self.d["uv"].copy())
        old["uv"][2:4] += [0., .5]
        self.d["uv"][4:] = (self.d["uv"][4:] - [.61, .05])*1.25 + [.52, .05]
        result, state = share.evaluate(self.d, self.p, old)
        compare_usage(result, state, old, self.p)
        self.assertEqual(result["reuse_effect"]["priority_pixel_delta"], 20**2 - 16**2)
        old["uv"][2:4] += [0., 1.]
        result, state = share.evaluate(self.d, self.p, old)
        compare_usage(result, state, old, self.p)
        self.assertIsNone(result["reuse_effect"]["priority_pixel_delta"])
        self.assertIsNone(result["reuse_effect"]["released_follower_pixels"])
        self.assertEqual(result["reuse_effect"]["baseline_kind"], "unavailable")

    def test_solo_is_allowed_and_blocked_layout_stays_blocked(self):
        from uv_reuse import compare_usage
        self.p["groups"] = []
        self.d["uv"][2:4] += [0., .5]
        out, state = share.evaluate(self.d, self.p, self.d)
        compare_usage(out, state, self.d, self.p)
        self.assertEqual(out["reuse_effect"]["linked_regions"], [])
        self.assertEqual(out["reuse_effect"]["released_follower_pixels"], 0)
        self.p["gap_px"] = 21
        out, state = share.evaluate(self.d, self.p, self.d)
        compare_usage(out, state, self.d, self.p)
        self.assertEqual(out["status"], "blocked")
        self.assertIsNone(out["reuse_effect"]["unique_pixel_delta"])

    def test_margin_and_gutter(self):
        self.p["gap_px"]=21
        a,_=share.evaluate(self.d,self.p)
        self.assertIn("不同占位间距不足",a["blockers"])
        self.p.update(gap_px=2,margin_px=5)
        self.assertIn("图集边距不足",share.evaluate(self.d,self.p)[0]["blockers"])

    @unittest.skipUnless(importlib.util.find_spec("scipy"), "optional refinement")
    def test_optional_refinement_does_not_lower_occupancy(self):
        from uv_refine import polish
        draft,_=share.layout(self.d,self.p)
        result,choices=polish(self.d,self.p,draft)
        a=share.evaluate(dict(self.d,uv=result),self.p,before=self.d)[0]
        self.assertGreaterEqual(a["levels"][0]["pixels"],512)
        self.assertGreaterEqual(a["levels"][0]["priority_pixels"],256)
        self.assertTrue(choices["selected"])


class Approval(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        self.model=self.root/"unit.blend"
        self.model.write_bytes(b"synthetic model revision")
        self.snap=self.root/"unit.npz"
        d=sample()
        meta=d.pop("meta")
        meta["source_sha256"]=hashlib.sha256(self.model.read_bytes()).hexdigest()
        np.savez(self.snap,metadata=json.dumps(meta),**d)
        self.spec=self.root/"test.json"
        self.spec.write_text(json.dumps(plan()),encoding="utf8")
        self.output=self.root/"checks"
        self.review=self.output/"review.json"
        self.ack=self.root/"receipt.json"
        self.call("review",self.snap,self.spec,self.output,"--model",self.model)
        self.vid=gate.read(self.review)["review_id"]

    def call(self,*args):
        with contextlib.redirect_stdout(io.StringIO()):
            return prod.main(list(map(str,args)))

    def accept(self,reply="这版 UV 审核通过，可以画贴图",ident=None):
        gate.record(self.review,self.ack,ident=ident or self.vid,reference="synthetic-user-test-1",reply=reply)

    def test_only_review_waits(self):
        self.assertEqual(gate.read(self.review)["status"],"awaiting_user")
        ElementTree.parse(self.output/"parts.svg")
        self.assertFalse(list(self.output.glob("*.png")))
        with self.assertRaises(ValueError):
            gate.require_approval(self.review,self.model,"wood")
        self.assertFalse(self.ack.exists())

    def test_bad_reply_or_other_version(self):
        for raw in ["技术审核通过","模型没问题","可以","还没通过UV审核","UV通过了吗","UV通过就画","UV通过，但先不要画","不批准本版UV","UV未通过"]:
            with self.subTest(reply=raw), self.assertRaises(ValueError):
                self.accept(raw)
        with self.assertRaises(ValueError):
            self.accept(ident="1"*64)
        self.assertFalse(self.ack.exists())

    def test_scope_changed(self):
        self.accept()
        self.assertEqual(gate.require_approval(self.ack,self.model,"wood")["review_id"],self.vid)
        with self.assertRaises(ValueError):
            gate.require_approval(self.ack,self.model,"fabric")
        with self.assertRaises(ValueError):
            gate.require_approval(self.ack,self.model,"wood","repair")
        for path in [self.spec,self.model,self.snap,self.review,self.output/"parts.svg",self.output/"metrics.json"]:
            original=path.read_bytes()
            path.write_bytes(original+b" ")
            with self.subTest(path=path.name),self.assertRaises(ValueError):
                gate.require_approval(self.ack,self.model,"wood")
            path.write_bytes(original)

    def test_incomplete_spec_and_changed_input(self):
        self.model.write_bytes(b"new")
        with self.assertRaises(ValueError):
            self.call("review",self.snap,self.spec,self.root/"rev2","--model",self.model)
        self.assertFalse((self.root/"rev2/review.json").exists())

    def test_cli_pack_without_file_cannot_approve(self):
        out=self.root/"draft"
        self.assertEqual(self.call("pack",self.snap,self.spec,out),0)
        self.assertFalse((out/"review.json").exists())
        self.assertTrue((out/"parts.svg").is_file())
        self.assertEqual(gate.read(out/"metrics.json")["status"],"simulation_only")
        effect = gate.read(out/"metrics.json")["reuse_effect"]
        self.assertEqual(effect["baseline_kind"], "same_groups")
        self.assertEqual(effect["released_follower_pixels"], 0)
        self.assertEqual(effect["linked_regions"], [["left", "right"]])
        self.assertGreater(effect["priority_pixel_delta"], 0)

    def test_candidates_and_manual_recheck(self):
        path=self.root/"candidates.json"
        self.assertEqual(self.call("candidates",self.snap,path,"--size","64"),0)
        self.assertEqual(gate.read(path)["status"],"candidates_only")
        with self.assertRaises(ValueError):
            gate.require_approval(path,self.model,"wood")

    def test_pixel_writes_require_current_approval(self):
        for name,color in (("old",70),("new",120),("mask",255)):
            Image.new("L" if name=="mask" else "RGB",(64,64),color if name=="mask" else (color,)*3).save(
                self.root/(name+".png"))
        self.accept()
        for action in ("apply","mix"):
            out=self.root/(action+".png")
            old,new,mask=[str(self.root/(p+".png"))for p in ("old","new","mask")]
            args=([action,old,old,new,mask,str(out)] if action=="apply" else
                  [action,old,mask,str(out),"--source",new,mask])
            for bad in ([],["--uv-approval",str(self.review),"--model",str(self.model),"--atlas","wood"],
                        ["--uv-approval",str(self.ack),"--model",str(self.model),"--atlas","other"]):
                with contextlib.redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):
                    paint.main(args+bad)
                self.assertFalse(out.exists())
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(paint.main(args+["--uv-approval",str(self.ack),
                                                "--model",str(self.model),"--atlas","wood"]),0)
            with Image.open(out) as im:self.assertEqual(im.getpixel((0,0)),(120,)*3)

    def test_blockers_prevent_issuance(self):
        out=self.root/"unsafe"
        self.spec.write_text(json.dumps(dict(plan(),gap_px=21)),encoding="utf8")
        self.assertEqual(self.call("review",self.snap,self.spec,out,"--model",self.model),1)
        self.assertFalse((out/"review.json").exists())
        self.assertTrue(gate.read(out/"metrics.json")["blockers"])


if __name__ == "__main__":
    unittest.main()
