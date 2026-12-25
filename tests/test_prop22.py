"""仅使用合成 UV、节点和计数。无需 Blender、场景文件或网络。"""
from pathlib import Path
import sys
from types import SimpleNamespace as N
from unittest.mock import patch
import unittest
import runpy
import hashlib
import json
import tempfile
import numpy as np

SCRIPTS = Path(__file__).resolve().parents[1] / ".agents/skills/xiaofeng-game-prop-production/scripts"
sys.path.insert(0, str(SCRIPTS))
import prop_atlas as atlas
import prop_binding as bind


def panel(key, x=0, width=.5):
    uv = np.array([[x, 0],[x+width, 0],[x+width, 1],[x, 1]], dtype=float)
    ids = [[0,1,2],[2,3,0]]
    return dict(object=key, uv=uv[ids], indices=ids, faces=[4,5])


class AtlasTests(unittest.TestCase):
    spec = dict(name="case", uv="UV0", size=[128,64])

    def test_two_parts_overlap(self):
        a, b = panel("case"), panel("door")
        self.assertTrue(all(atlas.check_atlas(self.spec, [p])["passed"] for p in (a, b)))
        r = atlas.check_atlas(self.spec, [a,b])
        self.assertFalse(r["passed"])
        self.assertEqual(r["coverage_pct"],50)
        self.assertAlmostEqual(r["uv_area_sum_pct"],100)
        self.assertEqual({p["object"] for p in r["overlap_examples"][0]}, {"case","door"})

    def test_seam_and_gap(self):
        a, b = panel("left"), panel("right", .5)
        r = atlas.check_atlas(self.spec, [a,b])
        self.assertEqual((r["passed"],r["coverage_pct"],r["unique_islands"]), (True,100,2))
        strict = dict(self.spec, gap_px=2)
        self.assertFalse(atlas.check_atlas(strict,[a,b])["passed"])
        for pixels in (1,2,3):
            alt=panel("right", .5+pixels/128, .5-pixels/128)
            self.assertEqual(atlas.check_atlas(strict,[a,alt])["passed"],pixels>=2)

    def test_reuse(self):
        a, b = dict(panel("A"),reuse="pair"),dict(panel("B"),reuse="pair")
        b["uv"] = b["uv"][:,::-1]
        r = atlas.check_atlas(self.spec,[a,b])
        self.assertEqual((r["passed"],r["coverage_pct"],r["unique_islands"]),(True,50,1))
        b["uv"] += .01
        with self.assertRaises(ValueError):
            atlas.check_atlas(self.spec,[a,b])

    def test_thin_overlap_and_missed_pixels(self):
        b = panel("small",.5-1e-5,2e-5)
        r = atlas.check_atlas(self.spec,[panel("A"),b])
        self.assertFalse(r["passed"])
        self.assertEqual(r["unsampled"],2)
        self.assertTrue(r["overlap_examples"])

    def test_whole_missing_and_reuse(self):
        cfg=dict(self.spec,size=[1024,1024],min_coverage_pct=80,gap_px=4)
        tiny=panel("pin",.9,.00002)
        tiny["reuse"]="pin_uv"
        copy=dict(tiny,object="second")
        r=atlas.check_atlas(cfg,[panel("body",width=.85),tiny,copy])
        self.assertGreater(r["coverage_pct"],80)
        self.assertEqual(r["unsampled"],2)
        self.assertFalse(r["passed"])
        self.assertEqual(r["unsampled_members"],["pin","second"])
        self.assertEqual(r["members"][2]["sampled_triangles"],0)
        self.assertTrue(atlas.check_atlas(cfg,[panel("body",width=.85),panel("pin",.9,.02)])["passed"])

    def test_bad_uv_and_minimum(self):
        for part in [panel("outside",.65),panel("flat",width=0)]:
            self.assertFalse(atlas.check_atlas(self.spec,[part])["passed"])
        for w in [np.nan,np.inf]:
            with self.assertRaises(ValueError):
                atlas.check_atlas(self.spec,[panel("invalid",width=w)])
        self.assertFalse(atlas.check_atlas(dict(self.spec,min_coverage_pct=50.001),[panel("a")])["passed"])
        with self.assertRaises(ValueError):
            atlas.check_atlas(self.spec,[])

    def test_distortion(self):
        p=panel("A")
        p["world"]=np.pad(p["uv"] * [2.,1.],((0,0),(0,0),(0,1)))
        row=atlas.check_atlas(self.spec,[p])["members"][0]
        self.assertAlmostEqual(row["density_px_per_unit_median"],64)
        self.assertAlmostEqual(row["stretch_p95"],1)
        p["world"][:,:,1]*=2
        self.assertAlmostEqual(atlas.check_atlas(self.spec,[p])["members"][0]["stretch_max"],2)

    def test_repair_cap(self):
        uv=np.tile(panel("x")["uv"],(12,1,1))
        self.assertEqual(len(atlas.overlap_examples(uv,cap=19)),19)


def link(node,socket="Color"):
    return N(links=[N(is_valid=True,from_node=node,from_socket=N(name=socket))],is_linked=True)


def mock_item(key, data):
    image=N(source="FILE",packed_file=N(data=data),size=(2,2),colorspace_settings=N(name="sRGB"))
    tex=N(type="TEX_IMAGE",mute=False,image=image,projection="FLAT",inputs={"Vector":N(is_linked=False)})
    shader=N(type="BSDF_PRINCIPLED",mute=False,inputs={"Base Color":link(tex)})
    output=N(type="OUTPUT_MATERIAL",is_active_output=True,mute=False,inputs={"Surface":link(shader,"BSDF")})
    mat=N(name="paint",use_nodes=True,node_tree=N(nodes=[output,tex,shader]))
    mesh=N(polygons=[N(material_index=0,index=1)],uv_layers=[N(active_render=True,name="UV0")])
    return N(name=key,parent=None,data=mesh,material_slots=[N(material=mat)],matrix_world=N(translation=(0,0,1)))


class MaterialTests(unittest.TestCase):
    def setUp(self):
        self.a=mock_item("box",b"red")
        self.b=mock_item("door",b"blue")
        self.expected={"sha256":hashlib.sha256(b"red").hexdigest(),"uv":"UV0","colorspace":"sRGB"}
        self.row=dict(object="box",material="paint",faces=[1],slot=0,channels={"Base Color":self.expected})

    def verify(self,row=None):
        return bind.check([self.a,self.b], {"bindings":[row or self.row]},atlas.check_atlas)["bindings"][0]

    def test_swapped(self):
        self.assertTrue(self.verify()["passed"])
        self.a.name,self.b.name=self.b.name,self.a.name
        self.assertFalse(self.verify()["passed"])

    def test_roles(self):
        for invalid in (dict(slot=1),dict(faces=[2]),dict(material="absent"),dict(object="absent"),
                        dict(channels={"Normal":self.expected}),dict(channels={"Roughness":self.expected})):
            self.assertFalse(self.verify(dict(self.row,**invalid))["passed"])
        for prop in (dict(uv="UV1"),dict(colorspace="Non-Color")):
            self.assertFalse(self.verify(dict(self.row,channels={"Base Color":dict(self.expected,**prop)}))["passed"])

    def test_inactive_and_mixed(self):
        out,tex,shader=self.a.material_slots[0].material.node_tree.nodes
        out.is_active_output=False
        self.assertFalse(self.verify()["passed"])
        out.is_active_output=True
        shader.type="MIX_SHADER"
        self.assertIn("Base Color:unverified",self.verify()["issues"])
        shader.type="BSDF_PRINCIPLED"
        tex.mute=True
        self.assertFalse(self.verify()["passed"])

    def test_normal_chain_and_unsupported_mapping(self):
        output, tex, shader = self.a.material_slots[0].material.node_tree.nodes
        tex.image.colorspace_settings.name = "Non-Color"
        normal = N(type="NORMAL_MAP", mute=False, inputs={"Color":link(tex)})
        shader.inputs["Normal"] = link(normal, "Normal")
        check = dict(self.row, channels={"Normal":dict(self.expected, colorspace="Non-Color")})
        self.assertTrue(self.verify(check)["passed"])
        tex.inputs["Vector"] = link(N(type="MAPPING",mute=False),"Vector")
        self.assertFalse(self.verify(check)["passed"])

    def test_member_selection_and_empty_layer(self):
        class Matrix:
            def __matmul__(self, p):
                return p

        spec = dict(name="atlas", uv="UV0", size=[16,16],
                    members=[dict(object="box"),dict(object="door", material="paint")])
        def check():
            r=bind.check([self.a,self.b], {"atlases":[spec]}, atlas.check_atlas)
            return r["atlases"][0]
        for obj,u in [(self.a,0.), (self.b,0.)]:
            obj.matrix_world = Matrix()
            obj.data.loop_triangles = [N(polygon_index=1, vertices=[0,1,2], loops=[0,1,2])]
            obj.data.uv_layers = {"UV0":N(data=[N(uv=[u,0]),N(uv=[.5,0]),N(uv=[u,.5])])}
            obj.data.vertices = [N(co=(0,0,0)),N(co=(1,0,0)),N(co=(0,1,0))]
        self.assertFalse(check()["passed"])
        for q in self.b.data.uv_layers["UV0"].data:
            q.uv[0] += .5
        self.assertTrue(check()["passed"])
        spec["uv"]="Missing"
        self.assertFalse(check()["passed"])

    def test_scope_not_expanded(self):
        only_box = self.verify()
        self.assertEqual(only_box["object"],"box")
        self.assertNotIn("door", json.dumps(only_box))

    def test_hinge_and_sweep(self):
        class World:
            translation=[0,0,0]
            def __iter__(self):
                return iter(np.eye(4))
        def item(key,x,y):
            return N(name=key,parent=None,matrix_world=World(),
                     bound_box=[[x+i,y+j,k] for i in (0,.1) for j in (0,.1) for k in (0,.1)])
        objects={"door":item("door",1,0),"wall":item("wall",.67,.71)}
        spec=dict(object="door",origin_xyz=[0,0,0],
                  axis=dict(local="Z",world=[0,0,1],tolerance_deg=.1))
        self.assertTrue(bind.pivot(objects,spec)["passed"])
        bad=dict(spec,axis=dict(spec["axis"],world=[0,0,-1]))
        self.assertFalse(bind.pivot(objects,bad)["passed"])
        sweep=dict(kind="rotate_deg",samples=[0,45,90],against=["wall"])
        r=bind.pivot(objects,dict(spec,sweep=sweep))
        self.assertEqual([x["at"] for x in r["sweep"]["possible_contacts"]],[45])
        slide=dict(kind="translate",samples=[0,.5,1],against=["wall"])
        spec["axis"]=dict(local="X",world=[1,0,0],tolerance_deg=.1)
        objects["wall"]=item("wall",1.52,0)
        r=bind.pivot(objects,dict(spec,sweep=slide))
        self.assertEqual([x["at"] for x in r["sweep"]["possible_contacts"]],[.5])
        with self.assertRaises(ValueError):
            bind.pivot(objects,dict(spec,sweep=dict(slide,against=[])))

    def test_pivot(self):
        r=dict(object="box",origin_xyz=[0,0,1],parent=None)
        self.assertTrue(bind.pivot({"box":self.a},r)["passed"])
        self.assertFalse(bind.pivot({"box":self.a},dict(r,parent="base"))["passed"])
        self.assertFalse(bind.pivot({"box":self.a},dict(r,origin_xyz=[0,0,2]))["passed"])

    def test_reject_unknown_checks(self):
        with tempfile.TemporaryDirectory() as root:
            spec=Path(root)/"spec.json"
            for raw in ('{}','{"bindings":[]}', '{"bad":[1]}','{"bindings":[1],"bindings":[2]}'):
                spec.write_text(raw,encoding="utf8")
                with self.assertRaises(ValueError):
                    bind.read_spec(spec)


class CostTests(unittest.TestCase):
    def test_instance_cost_and_unknown(self):
        with patch.dict(sys.modules,{"blender_backend.job":N(TaskDefinition=None)}):
            f=runpy.run_path(str(SCRIPTS/"tasks/prop_topology/task.py"))["costs"]
        a=dict(mesh_id=0,object="chairA",equivalent_triangles=400,evaluated_triangles=900)
        b=dict(a,object="chairB")
        res=f([a,b])
        self.assertEqual((res["unique_source_triangles"],res["evaluated_object_triangles"]),(400,1800))
        self.assertIsNone(f([a,dict(b,evaluated_triangles=None)])["evaluated_object_triangles"])


if __name__=="__main__":
    unittest.main()
