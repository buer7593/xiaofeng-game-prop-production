"""可用纯 Python 复核样例。另在 Blender 后台对实际工程回读。"""
from pathlib import Path
import sys, unittest
from types import SimpleNamespace as NS
root=Path(__file__).resolve().parents[1]
if not (root/'scripts').is_dir():
    root=next((root/'.agents/skills').glob('xiaofeng-*'))
sys.path.insert(0,str(root/'scripts'))
import asset_review as review


class Checks(unittest.TestCase):
    def test_visible_vs_hidden(self):
        # A is bounded inside the window. B touches the cropped edge.
        sample=lambda x,y: "A" if 2<=x<6 and 3<=y<6 else ("B" if x==0 else None)
        r=review.visible_features((10,10),dict(A=[3,4],B=[0,5],C=[6,7]),sample)
        self.assertEqual(r["A"]["count"],12)
        self.assertEqual(r["A"]["offset_px"],[.5,0])
        self.assertEqual(r["B"]["state"],"clipped")
        self.assertNotIn("offset_px",r["B"])
        self.assertEqual(r["C"]["state"],"unseen")
        self.assertNotIn("offset_px",r["C"])
        roi=review.visible_features((10,10),dict(A=[3,4]),sample,[3,0,8,7])
        self.assertEqual(roi["A"]["state"],"clipped")

    def test_reject_bad_view(self):
        for roi in ([0,0,0,10],[0,0,11,10],[-1,0,7,7]):
            with self.assertRaises(ValueError):
                review.visible_features([10,10],{"a":[1,1]},lambda x,y:None,roi)
        with self.assertRaises(ValueError):
            review.visible_features([10,10],{"a":[float("nan"),1]},lambda x,y:None)

    def test_increment_and_reuse(self):
        rows=[dict(name=k,layer="甲",source=12,evaluated=n,signature=s,mesh=m)
              for k,n,s,m in [("a",108,"形1","U"),("b",108,"形1","V"),("c",108,"形1","U"),("d",6,"形2","D")]]
        out=review.costs(rows)
        self.assertEqual(out["source"],48)
        self.assertEqual(out["evaluated"],330)
        self.assertEqual(out["growth"],282)
        self.assertEqual(out["mesh_count"],3)
        self.assertEqual(out["reuse_candidates"][0]["distinct_meshes"],2)
        self.assertEqual(out["layers"]["甲"]["growth"],282)
        self.assertFalse(review.costs([rows[0],rows[2]])["reuse_candidates"])

    def test_functional_parents(self):
        parent={"root":None,"rotor":"root","blade":"root","case":"root"}
        group=dict(driver="rotor",moves=["blade"],fixed=["case"])
        self.assertEqual(review.assembly(parent,group)["detached"],["blade"])
        parent["blade"]="rotor"
        self.assertTrue(review.assembly(parent,group)["hierarchy_matches"])
        parent["case"]="rotor"
        self.assertEqual(review.assembly(parent,group)["dragged"],["case"])
        with self.assertRaises(ValueError):
            review.assembly(parent,dict(group,moves=["absent"]))

    def test_contact_is_not_always_desired(self):
        self.assertEqual(review.interpret_pair("fixed",False),"check_support")
        self.assertEqual(review.interpret_pair("moving",True),"check_interference")
        self.assertEqual(review.interpret_pair("suspended",False),"check_anchors")
        self.assertEqual(review.interpret_pair("clearance",False),"verify_distance")
        with self.assertRaises(ValueError):
            review.interpret_pair("unknown",True)

    def test_look_changes_are_scoped(self):
        cam=NS(type='CAMERA',name='Hero',matrix_world=[[1.,0.]],data=NS(lens=50.))
        light=NS(type='LIGHT',name='Key',matrix_world=[[0.,1.]],data=NS(energy=100.))
        anchor=NS(type='EMPTY',name='Hook',matrix_world=[[0.,0.]])
        socket=NS(default_value=(.1,.2,.3))
        mat=NS(name='coat',node_tree=NS(nodes=[NS(name='tint',inputs=[socket],outputs=[])],links=[]))
        mesh=NS(type='MESH',name='Cabinet',material_slots=[NS(material=mat)])
        def read():
            return review.look_signals([cam,light,anchor,mesh])
        before=read()
        for k,change in [('camera/Hero',lambda:setattr(cam.data,'lens',40.)),
                         ('light/Key',lambda:setattr(light.data,'energy',150.)),
                         ('anchor/Hook',lambda:setattr(anchor,'matrix_world',[[1.,2.]])),
                         ('material/coat',lambda:setattr(socket,'default_value',(.1,.4,.9)))]:
            change()
            after=read()
            self.assertEqual([key for key in after if after[key]!=before[key]],[k])
            before=after
