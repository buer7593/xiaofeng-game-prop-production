"""静态网格复核。临时合成数据验证约束含义，真实后台另测。"""
import contextlib
import copy
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / ".agents" / "skills" / "xiaofeng-game-prop-production" / "scripts"))
import production as prod
import production_uv as uv
import uv_guides as guides
import prop_atlas


def strip():
    # 四块相连的四边面，每个源角可沿纹理缝独立变化。
    v = np.array([(x, y, 0.) for x in range(5) for y in range(2)])
    tri, loop = [], []
    for i in range(4):
        a = 2*i
        tri.extend([[a,a+2,a+3], [a,a+3,a+1]])
        loop.extend([[4*i,4*i+1,4*i+2], [4*i,4*i+2,4*i+3]])
    tri = np.array(tri)
    edges = np.asarray(sorted({tuple(sorted((t[i-1], t[i]))) for t in tri for i in range(3)}))
    tex = v[tri, :2]*.125+.1
    obj = dict(object="木条", first_triangle=0, quads=4, triangles=0, ngons=0, equivalent_triangles=8,
               evaluated_triangles=8, uv="UV", render_uv="UV", uv_layers=1, locked=dict(faces="a"),
               shape_keys=False, modifiers=[], materials=[dict(slot=0, base_color=dict(
                   uv="UV", colorspace="sRGB", sha256="texture"))])
    return dict(v=v, f=tri, loop=np.asarray(loop), uv=tex, poly=np.repeat(np.arange(4), 2),
                normals=np.tile([0.,0.,1.], (len(tri),3,1)), edges=edges,
                flags=np.zeros(edges.shape, bool), meta=dict(scope="static_source_mesh",
                schema=1, source_sha256="fixture", objects=[obj]))


def move_seam(first):
    d = strip()
    d["uv"][d["poly"] >= first, :, 0] += .1
    d["flags"][np.all(d["edges"] == [first*2, first*2+1], axis=1), 0] = True
    return d


def locked(a, b, mode="layout", spec=None):
    return uv.compare_uv(a, b, mode, 128, spec or {}, 0., .01)


def transfer(a, b, tol=1e-6, normalize=False):
    return uv.compare_transfer(a, b, 2048, tol, 1e-6, normalize)


class ShapeAndUV(unittest.TestCase):
    def test_budget_and_world_section(self):
        d = strip()
        profile = prod.profile(d)
        self.assertEqual(profile["triangles"], 8)
        self.assertEqual(profile["face_types"]["quads"], 4)
        self.assertEqual(profile["collapsed_triangles"], 0)
        result = prod.section(d, dict(name="宽度", axis="X", at=2.5))
        self.assertEqual(result["segments_groups"], 1)
        np.testing.assert_allclose(result["bounds"][0], [[2.5,0,0],[2.5,1,0]])
        self.assertEqual(prod.section(d, dict(name="空", axis="X", at=5))["segments_groups"], 0)

    def test_scale_independent_near_zero(self):
        d = strip()
        d["v"][3] = [.6, 1e-18, 0.]
        for scale in (.0001, 100000):
            d["v"] *= scale
            p = prod.profile(d)
            self.assertIn(0,p["near_collapsed_examples"])
            self.assertEqual(p["collapsed_triangles"],0)

    def test_permission_specific_cuts(self):
        a, b = move_seam(1), move_seam(3)
        self.assertEqual(len(uv.cuts(a)), len(uv.cuts(b)))
        bad = locked(a, b)
        self.assertIn("cut_edges", bad["issues"])
        self.assertEqual(bad["added_cuts"], [(6,7)])
        self.assertEqual(bad["removed_cuts"], [(2,3)])
        self.assertEqual(bad["added_marks"], bad["added_cuts"])
        self.assertEqual(bad["removed_marks"], bad["removed_cuts"])
        self.assertFalse(locked(a, b, "unwrap")["issues"])

    def test_real_seams_and_marks_are_separate(self):
        a, b = move_seam(1), move_seam(3)
        b["flags"][:] = a["flags"]
        self.assertEqual(locked(a, b)["issues"], ["cut_edges"])
        b["uv"][:] = a["uv"]
        b["flags"][:] = False
        self.assertEqual(locked(a, b)["removed_marks"], [(2,3)])

    def test_scope_diff(self):
        a, b = strip(), strip()
        b["uv"] += .02
        self.assertNotIn("corner_uv", locked(a, b)["issues"])
        self.assertEqual(locked(a, b, "paint")["bad_corners"], 24)
        for field in ("v", "f", "loop", "normals", "edges"):
            b = strip()
            b[field].flat[0] += 1
            self.assertIn(field, locked(a, b)["issues"])
        b = strip()
        b["meta"]["objects"][0]["locked"]["groups"] = "edited"
        self.assertIn("0.groups", locked(a, b)["issues"])

    def test_changed_modifiers_and_uv_channel(self):
        a, b = strip(), strip()
        b["meta"]["objects"][0].update(render_uv="Lightmap", modifiers=["BEVEL"])
        result = locked(a,b,"paint")
        self.assertEqual(set(result["issues"]), {"0.render_uv","0.deformation_not_verified"})

    def test_same_count_gap_and_flip(self):
        a, b = move_seam(2), move_seam(2)
        b["uv"][4:,:,0] -= .05
        r = locked(a,b)
        self.assertIn("min_gap", r["issues"])
        self.assertAlmostEqual(r["after"]["min_gap"]["px"], 6.4)
        c = strip()
        c["uv"][:,:,1] = 1-c["uv"][:,:,1]
        self.assertIn("flipped", locked(strip(), c)["issues"])

    def test_pair_positions_density_and_direction(self):
        d = move_seam(2)
        spec = dict(regions={"甲":{"seed_faces":[0]}, "乙":{"seed_faces":[3]}},
                    pairs=[{"left":"甲","right":"乙","directions":[[0,5],[13,8]]}])
        result = uv.atlas(d,128,spec)
        self.assertEqual(result["islands"], 2)
        pair = result["pairs"][0]
        self.assertAlmostEqual(pair["gap_px"],12.8)
        self.assertAlmostEqual(pair["density_difference_pct"],0)
        self.assertAlmostEqual(pair["direction_deg"],180)
        self.assertAlmostEqual(result["regions"]["甲"]["density"],16)
        spec["regions"]["乙"] = {"faces":[0,3]}
        with self.assertRaises(ValueError):
            uv.atlas(d,128,spec)

    def test_real_gap_not_bounding_box(self):
        # 包围框相交，两个三角形的斜边却有明显间距。
        tri = np.array([[(0,0),(3,0),(0,3)], [(1,3),(3,1),(3,3)]], float)
        self.assertAlmostEqual(uv.closest(tri,np.array([0,1]))["px"], .5**.5)

    def test_shared_diagonal_vs_subpixel_overlap(self):
        # 非轴向、相距甚远的端点，矩阵融合乘加曾在平台上产生非零的共享投影。
        a, b, c, d = np.asarray([[155.08336,95.754234], [4.180025,94.322266],
                                 [4.18003,4.6806197], [148.96394,4.680629]], "f4").astype(float)
        t = np.array([[a,b,c],[a,c,d]])
        self.assertFalse(prop_atlas.overlap_examples(t))
        t[1] += 1e-10*(b-t[1])
        self.assertEqual(prop_atlas.overlap_examples(t), [[0,1]])

    def test_reuse_requires_explicit_matching_proof(self):
        x = strip()
        second = copy.deepcopy(x["meta"]["objects"][0])
        second.update(object="副件", first_triangle=8)
        x["meta"]["objects"].append(second)
        x["uv"] = np.concatenate([x["uv"]]*2)
        x["f"] = np.concatenate([x["f"]]*2)
        spec = {"reuse":[["木条","副件"]]}
        self.assertEqual(len(uv.unique_faces(x,{})[0]),16)
        self.assertEqual(len(uv.unique_faces(x,spec)[0]),8)
        second["materials"][0]["base_color"]["sha256"] = "other"
        with self.assertRaises(ValueError):
            uv.unique_faces(x,spec)
        second["materials"][0]["base_color"]["sha256"] = "texture"
        x["uv"][8,0,0] += .001
        with self.assertRaises(ValueError):
            uv.unique_faces(x,spec)

    def test_automatic_guide_and_bent_middle(self):
        a, b = strip(), strip()
        plan = guides.draft_guides(a,128,.01,1.5)
        self.assertEqual(plan["guides"][0]["kind"], "rect")
        self.assertFalse(locked(a,b,spec=plan)["issues"])
        b["uv"][b["f"] == 4,1] += .02
        test = locked(a,b,spec=plan)
        self.assertIn("guide:face_0",test["issues"])
        self.assertIn("face_0",test["lost_guides"])

    def test_taper_rail_center_and_reverse(self):
        pts = np.array([(0,0),(1,-1),(2,-2),(0,2),(1,3),(2,4)],float)
        def check(kind, rails):
            plan = {"guides":[dict(name="bar",kind=kind,rails=rails)]}
            return guides.check_guides(plan, dict(enumerate(pts)))["bar"]
        both = [[0,1,2],[3,4,5]]
        self.assertAlmostEqual(check("taper",both)["deviation_px"],0)
        self.assertGreater(check("parallel",both)["deviation_px"],1)
        pts[1,1] += .2
        pts[4,1] -= .2
        self.assertAlmostEqual(check("spine",both)["deviation_px"],0)
        self.assertGreater(check("rail",[both[0]])["deviation_px"],0)
        self.assertFalse(check("rail",[[0,2,1]])["forward"])
        with self.assertRaises(ValueError):
            check("rail",[[0,1,26]])

    def test_transfer_reordered_split_mesh(self):
        a, b = strip(), strip()
        b["v"] = a["v"][a["f"]].reshape(-1,3)*2+3
        b["f"] = np.roll(np.arange(24).reshape(-1,3)[::-1],1,axis=1)
        b["uv"] = np.roll(b["uv"][::-1],1,axis=1)
        self.assertEqual(transfer(a,b)["route"], "unverified")
        r = transfer(a,b,normalize=True)
        self.assertEqual(r["route"], "direct_base_color_candidate")
        self.assertEqual(r["exact_corners"],24)
        b["uv"][1,1,0] += 2e-6
        r = transfer(a,b,normalize=True)
        self.assertEqual(r["route"],"reproject")
        self.assertEqual(r["bad_corners"],1)
        self.assertAlmostEqual(r["max_px_at_size"],.004096)

    def test_transfer_refuses_ambiguous_and_reversed(self):
        a, b = strip(), strip()
        b["f"][0] = b["f"][0,::-1]
        b["uv"][0] = b["uv"][0,::-1]
        self.assertEqual(transfer(a,b)["reversed_count"],1)
        self.assertEqual(transfer(a,b)["route"],"unverified")
        b = strip()
        b["f"][0] = b["f"][1]
        self.assertEqual(transfer(a,b)["route"],"unverified")
        self.assertEqual(uv.compare_transfer(a,a,128,0.,2.,False)["route"],"unverified")

    def test_equivalent_does_not_prove_binding(self):
        a, b = strip(), strip()
        b["meta"]["objects"][0]["materials"][0]["base_color"]["uv"] = None
        r = transfer(a,b)
        self.assertTrue(r["uv_equivalent"])
        self.assertEqual(r["route"], "unverified")


    def test_existing_base_color_slot_protected_and_bad_transfer_has_no_fake_source(self):
        a, b = strip(), strip()
        b["meta"]["objects"][0]["materials"][0]["base_color"] = None
        self.assertIn("0.base_color_binding",locked(a,b)["issues"])
        b["uv"][0,0,0] += .01
        details = transfer(a,b)
        self.assertEqual(details["route"], "unverified")
        self.assertEqual(details["bad_corners"], 1)
        self.assertFalse(details["uv_equivalent"])

    def test_pair_and_image_margin_even_when_global_gap_ok(self):
        a = strip()
        a["uv"][a["poly"] >= 1, :, 0] += .03125
        a["uv"][a["poly"] >= 2, :, 0] += .125
        b = copy.deepcopy(a)
        b["uv"][b["poly"] >= 2, :, 0] -= .09375
        plan = {"regions":{"B":{"faces":[1]},"C":{"faces":[2,3]}},
                "pairs":[{"left":"B","right":"C"}]}
        r = locked(a,b,"layout",plan)
        self.assertAlmostEqual(r["before"]["min_gap"]["px"], r["after"]["min_gap"]["px"])
        self.assertIn("pair_gap:B/C", r["issues"])
        self.assertFalse(locked(a,b,"refine",plan)["issues"])
        plan["pairs"][0]["protect_gap"] = True
        self.assertIn("pair_gap:B/C", locked(a,b,"refine",plan)["issues"])
        plan["pairs"][0]["protect_gap"] = False
        self.assertFalse(locked(a,b,"layout",plan)["issues"])
        b["uv"][:,:,1] -= .1
        self.assertIn("edge_margin",locked(a,b)["issues"])

    def test_uniform_rescale_vs_hidden_local_distortion(self):
        a, b = strip(), strip()
        spec = guides.draft_guides(a, 128, .01, 1)
        b["uv"] = b["uv"]*.8 + .1
        self.assertFalse(locked(a,b,"layout",spec)["issues"])
        b["uv"][np.isin(b["f"], [4,5]),0] += .075
        x = locked(a,b,"layout",spec)
        self.assertTrue(x["after"]["guides"]["face_0"]["forward"])
        self.assertEqual(x["issues"],["island_shape"])
        self.assertEqual(x["shape_changes"]["count"],1)
        y = locked(a,b,"refine",spec)
        self.assertFalse(y["issues"])
        self.assertGreater(y["after"]["valid_shape"]["stretch_max"],3)

    def test_whole_part_visibility_including_approved_copies(self):
        d = strip()
        row = d["meta"]["objects"][0]
        d["meta"]["objects"].append(dict(row,object="副件",first_triangle=8))
        d["uv"] = np.tile(d["uv"],(2,1,1))
        d["f"] = np.tile(d["f"],(2,1))
        d["loop"] = np.vstack([d["loop"], d["loop"]+16])
        d["poly"] = np.r_[d["poly"],d["poly"]+4]
        d["uv"][:,:,1] = d["uv"][:,:,1]*.01 + .25
        r = uv.atlas(d,128,{"reuse":[["木条","副件"]]})
        self.assertEqual(r["missed"],8)
        self.assertEqual(r["unsampled_members"],["木条","副件"])
        self.assertIn("unsampled_members",uv.atlas_issues(r))

    def test_two_coupled_but_unrelated_maps(self):
        d = strip()
        d["meta"]["objects"][0]["materials"].append(
            dict(slot=1,base_color=dict(sha256="another",uv="UV",colorspace="sRGB")))
        self.assertIn("separate_color_atlases",uv.atlas_issues(uv.atlas(d,128,{})))

    def test_cli_saves_failure_and_respects_input(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src, out = root/"in.npz", root/"out.json"
            d = strip()
            meta = d.pop("meta")
            np.savez(src, **d, metadata=json.dumps(meta))
            before = src.read_bytes()
            with contextlib.redirect_stdout(io.StringIO()):
                code = prod.main(["inspect",str(src),str(out),"--budget","7","--atlas","--size","64"])
                self.assertEqual(code,2)
                self.assertIn("budget_exceeded", json.loads(out.read_text("utf8"))["issues"])
                with self.assertRaises(ValueError):
                    prod.main(["inspect",str(src),str(out)])
                self.assertEqual(before,src.read_bytes())
                plan = str(root/"plan.json")
                self.assertEqual(prod.main(["guides",str(src),plan]),0)
                self.assertEqual(prod.main(["compare",str(src),str(src),str(root/"same.json"),
                                            "--mode","layout","--spec",plan,"--size","128"]),0)
        with self.assertRaises(ValueError):
            uv.index_regions({"regions":{"bad":{"faces":[999]}}},strip(),np.arange(8))


if __name__ == "__main__":
    unittest.main()
