"""Offline checks. Use the same tiny PNG for intentional duplicate and stale-source cases."""
import base64
import io
import json
import sys
from unittest.mock import patch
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
        failed=art.mutate(self.db,"fail",task=t["task"],stamp=out["stamp"])
        db2=art.connect(self.path)
        try:
            resumed=art.mutate(db2,"resume",task=t["task"],stamp=failed["stamp"])
            with self.assertRaises(ValueError):
                art.mutate(db2,"commit",task=t["task"],stamp=t["stamp"])
            art.mutate(db2,"commit",task=t["task"],stamp=resumed["stamp"])
        finally:
            db2.close()
        self.assertIn("front",art.read_state(self.db)["selection"])

    def test_conflict_cancel(self):
        t=art.mutate(self.db,"begin",base=0)
        a=art.mutate(self.db,"apply",task=t["task"],stamp=t["stamp"],ops=[self.add("front")],folder=self.d)
        self.save(self.add("other"))
        with self.assertRaises(ValueError):
            art.mutate(self.db,"commit",task=t["task"],stamp=a["stamp"])
        art.mutate(self.db,"cancel",task=t["task"],stamp=a["stamp"])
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

    def test_no_desktop_board_entry(self):
        with patch.object(sys, "argv", [art.__file__, "--help"]), patch.object(sys, "stdout", io.StringIO()) as output:
            with self.assertRaises(SystemExit) as stopped:
                art.dispatch()
        self.assertEqual(stopped.exception.code, 0)
        self.assertIn("revise", output.getvalue())
        self.assertNotRegex(output.getvalue(), r"\bboard\b")
        self.assertFalse((SKILL / "scripts" / "art_board.py").exists())

    def test_text_feedback_from_chat(self):
        vid=self.save(self.add())[0]
        self.save(dict(op="mark", mark=dict(version=vid, kind="note", text="保留投信口")))
        args = [art.__file__, "revise", str(self.path), "--key", "front", "--skills", str(self.d)]
        with patch.object(sys, "argv", args):
            result = art.dispatch()
        self.assertEqual(len(result["edits"]), 1)
        self.assertIn("保留投信口", result["edits"][0]["brief"])
        self.assertFalse(result["submitted"])

    def test_edit_preserves_source_versions(self):
        a,i=self.save(self.add("机"),self.add("厅",uses=["机"]),
                      dict(op="link",key="反拍",artifact="R",uses=["厅"]))
        j=self.save(self.add("厅",parent=i))[0]
        self.save(self.add("机"))
        k=self.save(self.add("厅",parent=j))[0]
        st=art.read_state(self.db)
        self.assertEqual(st["items"][k]["inputs"],{"机":a})
        self.assertEqual(art.stale(st),{"厅":["机"],"反拍":["厅"]})
        self.save(self.add("厅",parent=k,uses=[]))
        self.assertNotIn("厅",art.stale(art.read_state(self.db)))
        self.save(self.add("厅",parent=k,uses=["机"]))
        self.assertNotIn("厅",art.stale(art.read_state(self.db)))

    def test_name_clash(self):
        self.save(self.add("A"),self.add("B"),self.add("预选",uses=["A"],select=False))
        with self.assertRaises(ValueError):
            self.save(dict(op="link",key="预选",uses=["B"],artifact="v"))


    def test_whole_not_turn(self):
        i=self.save(self.add("大厅",view="主镜朝北"))[0]
        self.save(dict(op="mark",mark=dict(version=i,kind="whole",text="同机位夜间照明")))
        st=art.read_state(self.db)
        r=art.revision_briefs(st,skills=self.d)["edits"][0]
        self.assertNotIn("换面",r["brief"])
        self.assertNotIn("已确认",r["brief"])
        self.save(dict(op="approve",id=i,evidence="用户只锁定楼梯位置"))
        r=art.revision_briefs(art.read_state(self.db),skills=self.d,mode="light")["edits"][0]
        self.assertIn("原投影",r["brief"])
        self.assertIn("用户只锁定楼梯位置",r["brief"])
        self.assertEqual(r["mode"],"light")

    def test_multiple_intents(self):
        i,j=self.save(self.add(view="主镜"),self.add("房间",view="门外",select=False))
        for vid,mode in ((i,"turn"),(j,"reverse")):
            self.save(dict(op="mark",mark=dict(version=vid,kind="whole",text="看另一面",mode=mode)))
        rows=art.revision_briefs(art.read_state(self.db),skills=self.d)["edits"]
        self.assertEqual({r["key"]:r["mode"] for r in rows},{"front":"turn","房间":"reverse"})
        r=next(r for r in rows if r["key"]=="房间")
        self.assertIn("候选",r["brief"])
        self.assertNotIn("方位与可见面为门外",r["brief"])
        self.assertIn("反拍",r["brief"])

    def test_no_old_or_unrelated_resolution(self):
        a=self.save(self.add())[0]
        b=self.save(self.add(parent=a))[0]
        peer=self.save(self.add(parent=a,select=False))[0]
        mark=self.save(dict(op="mark",mark=dict(kind="note",version=b,text="换色")))[0]
        for bad in (a,peer):
            with self.assertRaises(ValueError):
                self.save(dict(op="resolve",id=mark,result=bad))
        child=self.save(self.add(parent=b))[0]
        grand=self.save(self.add(parent=child))[0]
        self.save(dict(op="resolve",id=mark,result=grand))


    def test_director_focus(self):
        req=dict(mode="light",goal="夜间营业",sources={"A":"空间"})
        plain=art.guide(req,self.d)
        path=self.d/art.NAME
        (path/"references").mkdir(parents=True)
        (path/"SKILL.md").write_text("name: "+art.NAME,encoding="utf8")
        for name in art.modules("light"):
            (path/"references"/(name+".md")).write_text(name,encoding="utf8")
        integrated=art.guide(req,self.d)
        self.assertNotEqual(integrated["brief"],plain["brief"])
        self.assertIn("高光",integrated["brief"])
        tailored=art.guide(dict(req,direction="只重算窗左铜铃反射"),self.d)
        self.assertIn("只重算窗左铜铃反射",tailored["brief"])
        self.assertNotIn("高光",tailored["brief"])
        self.assertFalse(tailored["submitted"])


    def test_share_labels(self):
        for n,key in enumerate(("C:/example/source.png",r"C:\private\a",r"\\host\folder\a","/home/me","//host/home")):
            self.save(self.add(key))
            dest=self.d/str(n)
            with self.assertRaises(ValueError):
                art.bundle(self.db,art.read_state(self.db),dest,[key])
            self.assertFalse(dest.exists())
        self.save(self.add("钟/主图"))
        art.bundle(self.db,art.read_state(self.db),self.d/"ok",["钟/主图"])
        self.assertEqual(art.inspect_bundle(self.d/"ok")["count"],1)


    def test_draft_validation_and_rescue(self):
        t=art.mutate(self.db,"begin",base=0)
        bad=self.add(group="gear",anchors={"top":.9,"base":.1})
        with self.assertRaises(ValueError):
            art.mutate(self.db,"apply",task=t["task"],stamp=t["stamp"],ops=[bad],folder=self.d)
        st=art.snapshot(self.db,t["task"])
        self.assertFalse(st["state"]["items"])
        # Simulate an existing ledger from before anchor validation.
        good=self.save(self.add(group="gear"))[0]
        raw=art.read_state(self.db)
        raw["items"][good]["anchors"]=bad["anchors"]
        self.db.execute("UPDATE tasks SET body=? WHERE id=?",(art.pack(raw),t["task"]))
        snap=art.snapshot(self.db,t["task"])
        self.assertTrue(snap["warnings"])
        art.retrieve(self.db,snap["state"],good,self.d/"rescue.png")
        self.assertEqual((self.d/"rescue.png").read_bytes(),PNG)
        art.mutate(self.db,"apply",task=t["task"],stamp=snap["stamp"],folder=self.d,
                   ops=[self.add(parent=good,group="gear",anchors={"top":.1,"base":.9})])
        self.assertFalse(art.snapshot(self.db,t["task"])["warnings"])

    def test_stale_actions_and_state_stamp(self):
        t=art.mutate(self.db,"begin",base=0)
        task=t["task"]
        update=art.mutate(self.db,"apply",task=task,stamp=t["stamp"],ops=[self.add()],folder=self.d)
        for cmd in ("cancel","fail","progress","resume"):
            for stamp in (None,t["stamp"]):
                with self.assertRaises(ValueError):
                    art.mutate(self.db,cmd,task=task,stamp=stamp)
        progress=art.mutate(self.db,"progress",task=task,stamp=update["stamp"],note="看图")
        self.assertNotEqual(progress["stamp"],update["stamp"])
        with self.assertRaises(ValueError):
            art.mutate(self.db,"cancel",task=task,stamp=update["stamp"])
        failed=art.mutate(self.db,"fail",task=task,stamp=progress["stamp"])
        resumed=art.mutate(self.db,"resume",task=task,stamp=failed["stamp"])
        self.assertNotEqual(resumed["stamp"],update["stamp"])
        self.assertEqual(art.snapshot(self.db,task)["stamp"],resumed["stamp"])
        art.mutate(self.db,"cancel",task=task,stamp=resumed["stamp"])


    def test_directional_evidence(self):
        req=dict(goal="摇柄侧",mode="turn",projection=dict(
            eye=[1,0,0],up=[0,0,1],vectors={"蜡封":[0,-1,0],"摇柄":[1,0,0]}))
        data=art.guide(req,self.d)["axes_check"]
        self.assertEqual(data["蜡封"]["right"],-1)
        self.assertEqual(data["蜡封"]["toward"],0)
        self.assertEqual(data["摇柄"]["projected_fraction"],0)
        req["projection"]["eye"]=[0,0,1]
        with self.assertRaises(ValueError):
            art.guide(req,self.d)


    def test_clean_light_brief(self):
        src=self.save(self.add("厅",view="主镜"))[0]
        mark=self.save(dict(op="mark",mark=dict(kind="whole",version=src,text="台灯保留暖色")))[0]
        packet=art.revision_briefs(art.read_state(self.db),skills=self.d,mode="light")["edits"][0]
        self.assertIn("整图改光",packet["brief"])
        for token in (src,mark[:8],"[]","整张重画"):
            self.assertNotIn(token,packet["brief"])
        self.assertEqual(packet["notes"],[mark])
        self.assertEqual(packet["version"],src)


    def test_linked_model_and_snapshot(self):
        self.save(self.add("稿"),dict(op="link",key="艇",artifact="v1",uses=["稿"]))
        self.save(dict(op="link",key="坞",artifact="坞1",uses=["稿","艇"]),
                  dict(op="link",key="镜头",artifact="cam",uses=["坞"]))
        self.save(dict(op="link",key="艇",artifact="v2",uses=["稿"]))
        self.assertEqual(art.snapshot(self.db)["review"],{"坞":["艇"],"镜头":["坞"]})
        self.assertFalse(art.snapshot(self.db,revision=2)["review"])
        self.save(dict(op="link",key="坞",artifact="坞2",uses=["稿","艇"]))
        self.assertEqual(art.snapshot(self.db)["review"],{"镜头":["坞"]})
        art.mutate(self.db,"revert",base=4,revision=2)
        self.assertFalse(art.snapshot(self.db)["review"])

    def test_reject_cycle_and_unknown_source(self):
        self.save(self.add("稿"),dict(op="link",key="转子",artifact="v",uses=["稿"]))
        self.save(dict(op="link",key="风扇",artifact="v",uses=["转子"]))
        for source in ("转子","风扇","不存在"):
            with self.assertRaises(ValueError):
                self.save(dict(op="link",key="转子",artifact="w",uses=[source]))
        self.assertEqual(art.current(self.db),2)

    def test_scoped_model_edits(self):
        body=dict(op="link",key="艇",artifact="v1",uses=["稿"],parts={"右支架":"1","材质":"A"})
        self.save(self.add("稿"),body)
        self.save(dict(op="link",key="右镜",artifact="shot",uses=["艇"],watch={"艇":["右支架"]}),
                  dict(op="link",key="颜色",artifact="test",uses=["艇"],watch={"艇":["材质"]}),
                  dict(op="link",key="总览",artifact="all",uses=["艇"]))
        self.save(dict(body,artifact="重存"))
        self.assertFalse(art.snapshot(self.db)["review"])
        self.save(dict(body,parts={"右支架":"1","材质":"B"}))
        self.assertEqual(art.snapshot(self.db)["review"],{"颜色":["艇"],"总览":["艇"]})
        self.save(dict(body,parts={"右支架":"2","材质":"A"}))
        self.assertEqual(art.snapshot(self.db)["review"],{"右镜":["艇"],"总览":["艇"]})
        self.save(dict(body,parts={"材质":"A"}))
        self.assertIn("右镜",art.snapshot(self.db)["review"])
        self.assertIn("右支架",art.snapshot(self.db)["changes"]["右镜"]["艇"])
        with self.assertRaises(ValueError):
            self.save(dict(op="link",key="错",artifact="x",uses=["艇"],watch={"艇":["缺失"]}))

    def test_propagate_image_through_model_chain(self):
        self.save(self.add(),dict(op="link",key="M",artifact="m",uses=["front"]),
                  dict(op="link",key="L",artifact="l",uses=["M"]))
        self.save(self.add())
        self.assertEqual(art.snapshot(self.db)["review"],{"M":["front"],"L":["M"]})
        with self.assertRaises(ValueError):
            self.save(dict(op="link",key="bad",artifact="v",uses=["front"],watch={"M":["a"]}))


    def test_model_only_and_preserve_upstream(self):
        self.save(dict(op="link",key="资产",uses=[],artifact="v1",parts={"形体":"A"}))
        self.save(dict(op="link",key="实例",uses=["资产"],artifact="旧摆位"))
        self.save(dict(op="link",key="镜头",uses=["实例"],artifact="旧画面"))
        self.save(dict(op="link",key="资产",artifact="v2",parts={"形体":"B"}))
        self.save(dict(op="link",key="实例",artifact="新摆位"))
        self.assertEqual(art.snapshot(self.db)["review"],{"实例":["资产"],"镜头":["实例"]})
        self.save(dict(op="link",key="实例",artifact="新摆位",uses=["资产"]))
        self.assertEqual(art.snapshot(self.db)["review"],{"镜头":["实例"]})
        with self.assertRaises(ValueError):
            self.save(dict(op="link",key="实例",artifact="新摆位",watch={"资产":["形体"]}))

    def test_bind_legacy_keeps_stale_image(self):
        self.save(self.add(),dict(op="link",key="M",uses=["front"],artifact="v1"),
                  dict(op="link",key="S",uses=["front"],artifact="s1"))
        self.save(self.add())
        self.save(dict(op="bind",key="S",uses=["M"]))
        st=art.snapshot(self.db)
        self.assertEqual(st["review"]["S"],["M","front"])
        self.assertEqual(st["state"]["links"]["S"]["artifact"],"s1")
        with self.assertRaises(ValueError):
            self.save(dict(op="bind",key="M",uses=["S"]))
        with self.assertRaises(ValueError):
            self.save(dict(op="bind",key="S",uses=["M"]))
        with self.assertRaises(ValueError):
            self.save(dict(op="bind",key="S",uses=["front"]))


    def test_checked_model_report(self):
        model=self.d/"a.blend"
        model.write_bytes(b"offline input")
        data=dict(sha256=art.sha(model.read_bytes()),source=model.name,parts={"body/geometry":"a"*64},
                  covered=["body"],uncovered=[])
        path=self.d/"asset-review.json"
        path.write_text(json.dumps(data),encoding="utf8")
        link=dict(op="link",key="body",uses=[],report=path.name,blend=model.name)
        self.save(link,dict(op="link",key="shot",artifact="A",uses=["body"]))
        self.assertEqual(art.read_state(self.db)["links"]["body"]["parts"],dict(data["parts"],**{"@file":data["sha256"]}))
        model.write_bytes(b"new input")
        with self.assertRaises(ValueError):
            self.save(link)
        data.update(sha256=art.sha(model.read_bytes()))
        path.write_text(json.dumps(data),encoding="utf8")
        self.save(link)
        self.assertIn("shot",art.snapshot(self.db)["review"])
        data.update(uncovered=["fan"])
        path.write_text(json.dumps(data),encoding="utf8")
        self.save(link)
        self.assertIn("shot",art.snapshot(self.db)["review"])

    def test_unexpected_report_mix(self):
        with self.assertRaises(ValueError):
            self.save(dict(op="link",key="x",artifact="v",uses=[],report="ignored"))


    def test_changed_material_only_reaches_watched_shot(self):
        model=self.d/"a.blend"
        path=self.d/"asset-review.json"
        link=dict(op="link",key="body",uses=[],report=path.name,blend=model.name)
        def submit(value):
            model.write_bytes(value.encode())
            data=dict(sha256=art.sha(model.read_bytes()),source=model.name,parts={"body/geometry":"a"*64},
                      signals={"material/coat":value*64},covered=["body"],uncovered=[])
            path.write_text(json.dumps(data),encoding="utf8")
            self.save(link)
        submit("a")
        self.save(dict(op="link",key="shot",artifact="A",uses=["body"],watch={"body":["material/coat"]}),
                  dict(op="link",key="collision",artifact="B",uses=["body"],watch={"body":["body/geometry"]}))
        submit("b")
        self.assertEqual(set(art.snapshot(self.db)["review"]),{"shot"})
        with self.assertRaises(ValueError):
            self.save(dict(link,extra={"material/coat":"c"*64}))


    def test_unexplained_digest_with_identical_appearance_needs_review(self):
        model=self.d/"a.blend"
        path=self.d/"asset-review.json"
        link=dict(op="link",key="room",uses=[],report=path.name,blend=model.name)
        def save(payload):
            model.write_bytes(payload)
            audit=dict(sha256=art.sha(payload),source=model.name,parts={"body/geometry":"a"*64},
                       signals={"camera/hero":"b"*64},covered=["body"],uncovered=[])
            path.write_text(json.dumps(audit),encoding="utf8")
            self.save(link)
        save(b'Start')
        self.save(dict(op="link",key="shot",uses=["room"],artifact="A"))
        save(b'Start')
        self.assertFalse(art.snapshot(self.db)["review"])
        save(b'New file')
        self.assertIn("shot",art.snapshot(self.db)["review"])
        save(b'New file')
        self.assertIn("shot",art.snapshot(self.db)["review"])


if __name__=="__main__":
    unittest.main()
