"""Offline checks. Use the same tiny PNG for intentional duplicate and stale-source cases."""
import base64
import json
import sys
import subprocess
import tempfile
import unittest
from pathlib import Path

SKILL=next((p for p in Path(__file__).resolve().parents if (p/"scripts/artwork.py").is_file()),None)
if not SKILL:
    SKILL=next((Path(__file__).resolve().parents[1]/".agents/skills").glob("xiaofeng-*"))
sys.path.insert(0,str(SKILL/"scripts"))
import artwork as art

PNG=base64.b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=")


class ArtTest(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.d=Path(tmp.name)
        self.path=self.d/"project.db"
        (self.d/"a.png").write_bytes(PNG)
        self.db=art.connect(self.path,True)
        self.addCleanup(self.db.close)

    def add(self,k="front",**extra):
        return dict({"op":"add","key":k,"file":"a.png","select":True},**extra)

    def save(self,*ops):
        return art.mutate(self.db,"apply",base=art.current(self.db),ops=list(ops),folder=self.d)["ids"]

    def test_freedom(self):
        r=art.plan({"goal":"只想看一盏灯"},self.d)
        self.assertEqual(r["brief"],"只想看一盏灯")
        self.assertFalse(r["submitted"])

    def test_guides(self):
        req=dict(goal="钟",keep="把手",sources={"A":"结构"},views=[
            dict(key="right",mode="turn",axes="前方在左"),dict(key="room",mode="reverse")])
        r=art.plan(req,self.d)["views"]
        self.assertIn("前方在左",r["right"]["brief"])
        self.assertIn("反拍",r["room"]["brief"])
        self.assertEqual(r["right"]["reference"],"standalone")
        req["views"]*=2
        with self.assertRaises(ValueError):
            art.plan(req,self.d)

    def test_director(self):
        path=self.d/art.NAME
        (path/"references").mkdir(parents=True)
        (path/"SKILL.md").write_text("name: "+art.NAME,encoding="utf8")
        for name in art.modules("turn"):
            (path/"references"/(name+".md")).write_text(name,encoding="utf8")
        result=art.guide(dict(goal="侧视",mode="turn"),self.d,True)
        self.assertIn("references/camera-and-perspective.md",result["context"])
        with self.assertRaises(ValueError):
            art.guide(dict(goal="x",modules=["../other"]),self.d)

    def test_batch(self):
        keys=[f"{obj}/{v}" for obj in ("plate","base") for v in ("front","left","back","right")]
        keys+=["all/front","all/side","all/back"]
        self.save(*(self.add(k,group=k.split("/")[0]) for k in keys))
        rep=art.inspect_set(art.read_state(self.db),keys+["test"])
        self.assertEqual(rep["missing"],["test"])
        self.assertEqual(len(rep["warnings"]),8)
        self.assertEqual(len(art.read_state(self.db)["items"]),11)

    def test_history(self):
        i=self.save(self.add())[0]
        c=self.save(self.add(select=False,parent=i))[0]
        self.assertEqual(art.read_state(self.db)["selection"]["front"],i)
        self.save(dict(op="select",key="front",id=c))
        art.mutate(self.db,"revert",base=3,revision=1)
        self.assertEqual(art.read_state(self.db)["selection"]["front"],i)
        self.assertEqual(art.read_state(self.db,3)["selection"]["front"],c)

    def test_mark(self):
        i,j=self.save(self.add(),self.add("left"))
        mid=self.save(dict(op="mark",mark=dict(version=i,kind="arrow",points=[[0,0],[1,1]],text="杆")))[0]
        with self.assertRaises(ValueError):
            self.save(dict(op="resolve",id=mid,result=j))
        rid=self.save(self.add(parent=i))[0]
        self.save(dict(op="resolve",id=mid,result=rid))
        st=art.read_state(self.db)
        self.assertTrue(st["marks"][mid]["closed"])
        self.assertEqual(st["selection"]["left"],j)

    def test_draft(self):
        t=art.mutate(self.db,"begin",base=0)
        out=art.mutate(self.db,"apply",task=t["task"],stamp=t["stamp"],ops=[self.add()],folder=self.d)
        self.assertFalse(art.read_state(self.db)["items"])
        art.mutate(self.db,"fail",task=t["task"])
        db2=art.connect(self.path)
        try:
            art.mutate(db2,"resume",task=t["task"])
            with self.assertRaises(ValueError):
                art.mutate(db2,"commit",task=t["task"],stamp=t["stamp"])
            art.mutate(db2,"commit",task=t["task"],stamp=out["stamp"])
        finally:
            db2.close()
        self.assertIn("front",art.read_state(self.db)["selection"])

    def test_conflict_cancel(self):
        t=art.mutate(self.db,"begin",base=0)
        a=art.mutate(self.db,"apply",task=t["task"],stamp=t["stamp"],ops=[self.add("front")],folder=self.d)
        self.save(self.add("other"))
        with self.assertRaises(ValueError):
            art.mutate(self.db,"commit",task=t["task"],stamp=a["stamp"])
        art.mutate(self.db,"cancel",task=t["task"])
        self.assertEqual(list(art.read_state(self.db)["selection"]),["other"])

    def test_chain(self):
        self.save(self.add("prop"),self.add("scene",uses=["prop"]),self.add("independent"),
                  dict(op="link",key="model",artifact="v1",uses=["scene"]))
        self.save(self.add("prop"))
        self.assertEqual(art.stale(art.read_state(self.db)),{"scene":["prop"],"model":["scene"]})

    def test_atomic(self):
        (self.d/"bad").write_bytes(b"png")
        with self.assertRaises(OSError):
            self.save(self.add(),self.add("back",file="bad"))
        self.assertEqual(art.current(self.db),0)
        with self.assertRaises(ValueError):
            self.save(self.add(),self.add())

    def test_bundle(self):
        self.save(self.add(prompt="private note"),self.add("back"))
        dst=self.d/"bundle"
        art.bundle(self.db,art.read_state(self.db),dst,["front"])
        self.assertNotIn("private note",(dst/"views.json").read_text())
        self.assertEqual(art.inspect_bundle(dst)["count"],1)
        (dst/"view-001.png").write_bytes(b"invalid")
        with self.assertRaises(OSError):
            art.inspect_bundle(dst)
        f=dst/"views.json"
        rows=json.loads(f.read_text())
        rows[0]["file"]="../a.png"
        f.write_text(json.dumps(rows))
        with self.assertRaises(ValueError):
            art.inspect_bundle(dst)

    def test_bad_hash(self):
        self.save(self.add())
        self.db.execute("UPDATE blobs SET content=?",(b"corrupt",))
        with self.assertRaises(ValueError):
            art.validate(self.db,art.read_state(self.db))



    def test_versioned_notes(self):
        i,j=self.save(self.add(),self.add("back"))
        self.save(dict(op="mark",mark=dict(version=i,kind="circle",points=[[0,0],[.2,.4]],text="提亮")))
        self.save(self.add(parent=i))
        st=art.read_state(self.db)
        self.assertFalse(art.revision_briefs(st,["back"],self.d)["edits"])
        edits=art.revision_briefs(st,None,self.d)["edits"]
        self.assertEqual(len(edits),1)
        self.assertTrue(edits[0]["selection_changed"])
        self.assertIn("提亮",edits[0]["brief"])

    def test_alignment(self):
        self.save(self.add("a",group="test",anchors={"top":.1,"base":.9,"hub":.5}),
                  self.add("b",group="test",anchors={"top":.2,"base":.8,"hub":.56}))
        self.assertAlmostEqual(art.snapshot(self.db)["alignment"]["test"]["spread"]["hub"],.1)
        with self.assertRaises(ValueError):
            self.save(self.add("bad",group="test",anchors={"top":.9,"base":.1}))

    def test_receive(self):
        i=self.save(self.add())[0]
        dest=self.d/"bundle"
        art.bundle(self.db,art.read_state(self.db),dest,["front"])
        art.receive(self.db,dest,1)
        st=art.read_state(self.db)
        self.assertEqual(len(st["items"]),2)
        self.assertEqual(st["selection"]["front"],i)

    def test_exact_target_kept(self):
        i=self.save(self.add())[0]
        with self.assertRaises(FileExistsError):
            art.retrieve(self.db,art.read_state(self.db),i,self.d/"a.png")
        self.assertEqual((self.d/"a.png").read_bytes(),PNG)

    def test_text_feedback_from_chat(self):
        vid=self.save(self.add())[0]
        self.save(dict(op="mark", mark=dict(version=vid, kind="note", text="保留投信口")))
        result=art.revision_briefs(art.read_state(self.db), ["front"], self.d)
        self.assertEqual(len(result["edits"]), 1)
        self.assertIn("保留投信口", result["edits"][0]["brief"])
        self.assertFalse(result["submitted"])

    def test_cli_feedback_without_desktop(self):
        proc=subprocess.run([sys.executable, "-IB", art.__file__, "--help"],
                            capture_output=True, check=True, encoding="utf-8")
        self.assertIn("revise", proc.stdout)
        self.assertNotIn("board", proc.stdout)
        self.assertFalse((SKILL/"scripts"/"art_board.py").exists())


if __name__=="__main__":
    unittest.main()
