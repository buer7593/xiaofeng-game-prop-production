"""合成色块核对锁镜及改动范围。无场景、宿主或渲染。"""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / ".agents/skills/xiaofeng-game-prop-production/scripts"))
import compare_views as cv


class PreviewTests(unittest.TestCase):
    def setUp(self):
        temp=TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root=Path(temp.name)
        self.a=root/"a"/"render.json"
        self.b=root/"b"/"render.json"
        self.regions={"front":{"crest":{"box":[0,0,0.5,1],"goal":"observe"},
                               "frame":{"box":[0.5,0,1,1],"goal":"protect"}}}

    def sample(self,path,spill=False,offset=0,scale=1):
        path.parent.mkdir()
        image=Image.new("RGB",(768,768),(255,0,0))
        if path == self.b:
            image.putpixel((10,10),(0,255,0))
            if spill:
                image.putpixel((701,12),(0,130,0))
        frames=[]
        for view in cv.LABELS:
            name=path.parent/(view+".png")
            image.save(name)
            frames.append(dict(view=view,position=[0,offset,0],rotation=[0,0,0],projection="ORTHO",
                               lens=52,ortho_scale=1.22,sha256=cv.digest(name)))
        report=dict(status="passed",frames=frames,resolution=[768,768],
                    rig=dict(schema=1,low=[0,0,0],high=[1,1,1]),blender_version="fixture",
                    origins={"box":[0,0,offset]},bounds_min=[0,0,0],bounds_max=[scale,1,1])
        if path == self.b:
            report["baseline_sha256"]=cv.digest(self.a)
        path.write_text(json.dumps(report),encoding="utf8")

    def test_change_one_part(self):
        self.sample(self.a)
        self.sample(self.b,scale=1.2)
        result=cv.compare(self.a,self.b,self.regions)
        self.assertEqual(result["issues"],[])
        self.assertEqual(result["after_size"][0],1.2)
        self.assertEqual(result["regions"]["front"]["crest"]["peak"],255)

    def test_single_pixel_spill(self):
        self.sample(self.a)
        self.sample(self.b,spill=True)
        report=cv.compare(self.a,self.b,self.regions)
        self.assertEqual(report["issues"],[["front","frame"]])

    def test_equal_luma_recolor(self):
        a=Image.new("RGB",(3,3),(255,0,0))
        b=Image.new("RGB",(3,3),(0,130,0))
        row=cv.region_stats(a,b,dict(goal="protect",box=[0,0,1,1]))
        self.assertFalse(row["passed"])

    def test_moved_camera(self):
        self.sample(self.a)
        self.sample(self.b,offset=1)
        with self.assertRaises(ValueError):
            cv.compare(self.a,self.b,self.regions)

    def test_wrong_digest(self):
        self.sample(self.a)
        self.sample(self.b)
        (self.a.parent/"side.png").write_bytes(b"changed")
        with self.assertRaises(ValueError):
            cv.compare(self.a,self.b,self.regions)

    def test_20_percent(self):
        base=dict(rig=dict(low=[0,0,0],high=[1,1,1]))
        before=cv.frame_bounds([0,0,0],[1,1,1])[-1]
        auto=cv.frame_bounds([0,0,0],[1.2,1,1])[-1]
        locked=cv.frame_bounds([0,0,0],[1.2,1,1],base)[-1]
        self.assertAlmostEqual(1.2/auto,1/before)
        self.assertAlmostEqual(1.2/locked,1.2/before)
        self.assertEqual(cv.frame_bounds([1,0,0],[2,1,1],base)[2],[.5,.5,.5])

    def test_inverted_region(self):
        im=Image.new("RGB",(8,8))
        with self.assertRaises(ValueError):
            cv.region_stats(im,im,dict(goal="protect",box=[.8,0,.2,1]))


if __name__=="__main__":
    unittest.main()
