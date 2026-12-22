"""Optional local artwork ledger. Python 3.11+, Pillow. No network or generator."""
import argparse
from contextlib import closing
import hashlib
import io
import json
import math
import os
from pathlib import Path
import sqlite3
import sys
from uuid import uuid4

from PIL import Image

MODES = ("concept", "turn", "part", "finish", "place", "reverse", "light", "fix", "style", "guide")
FORMATS = {"JPEG": "jpg", "PNG": "png", "WEBP": "webp"}

NAME = "xx-reference-image-prompt-director"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def pairs(seq):
    obj = {}
    for k, v in seq:
        require(k not in obj, f"重复字段 {k}")
        obj[k] = v
    return obj


def load(src):
    return json.loads(src, object_pairs_hook=pairs)


def pack(obj):
    return json.dumps(obj, ensure_ascii=False, allow_nan=False, sort_keys=True)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def label(s):
    return isinstance(s, str) and s.strip() == s and 0 < len(s) <= 200 and s.isprintable()


def inspect_image(data):
    require(0 < len(data) <= 100 * 1024**2, "图片为空或超过 100 MiB")
    with Image.open(io.BytesIO(data)) as img:
        require(img.format in FORMATS and img.width * img.height <= 80_000_000, "图片格式或像素数不支持")
        require(not getattr(img, "is_animated", False), "请提供单帧参考")
        fmt = FORMATS[img.format]
        img.verify()
    with Image.open(io.BytesIO(data)) as img:
        img.load()
        return {"sha256": sha(data), "size": list(img.size), "format": fmt,
                "orientation": img.getexif().get(274, 1)}


def read_art(path):
    require(path.is_file() and path.stat().st_size <= 100 * 1024**2, "缺少图片或图片过大")
    data = path.read_bytes()
    return data, inspect_image(data)


def modules(mode, extras=()):
    topics = {
        "turn": ["camera-and-perspective", "batch-asset-consistency"],
        "guide": ["camera-and-perspective", "batch-asset-consistency"],
        "part": ["layered-assembly", "compositing-and-completion"],
        "finish": ["refinement-and-style", "lighting-and-atmosphere"],
        "style": ["refinement-and-style"], "fix": ["compositing-and-completion"],
        "place": ["compositing-and-completion", "camera-and-perspective"],
        "reverse": ["camera-and-perspective", "compositing-and-completion"],
        "light": ["lighting-and-atmosphere"], "concept": []}
    names = ["global-image-rules", "contracts-and-conflicts"] + topics[mode] + list(extras)
    return list(dict.fromkeys(names))


def guide(request, skills=None, full=False):
    """Read only named documents under the host's skill root. Never execute prompts."""
    require(isinstance(request,dict),"请求应为对象")
    mode = request.get("mode", "concept")
    require(mode in MODES and isinstance(request.get("goal"),str) and request["goal"].strip(), "缺少目标或任务类型错误")
    pictures = request.get("sources", {})
    require(isinstance(pictures, dict) and all(label(k) and label(v) for k,v in pictures.items()),
            "sources 应为参考图标识到主要职责的映射")
    wanted = [f"图 {k} 仅负责{v}" for k,v in pictures.items()]
    rule = {
        "turn":"保持同一三维设计。按物体自身轴向换面，明确能看见的面、前方在画面哪侧、遮挡和非对称锚点。统一尺度与基线，不镜像。",
        "guide":"整件校准图按共同基准对齐关键高度。独立部件的画布占比不代表相对实物尺寸。",
        "part":"依安装关系拆件，保持组件曲率、接口与图案，说明缺失面的推断；冻结拆件时只平移，不展开。",
        "place":"沿用场景机位、透视、尺度、支点、遮挡和受光，保持其他资产。",
        "reverse":"从新观察点反拍，按世界方位重算可见面和遮挡。保持门窗与路线关系，不水平翻转。",
        "light":"保持原投影、结构与固有色。仅改变指定照明及相关反射、投影和环境影响。",
        "finish":"保持原投影和形体，按材质分别改善色阶、笔触、反射与边缘。保留安静区域。",
        "fix":"仅修正指定位置，保护未涉及的区域与比例，不带入标注痕迹。",
        "style":"继承指定画法，保留主体身份与结构，不移植风格图的无关物件。", "concept":""}[mode]
    lines = [request["goal"], *wanted, rule]
    for k, text in [("axes","方位与可见面"),("keep","保持"),("change","允许改变"),
                    ("anchors","对齐依据"),("inferred","推定内容"),("finish","绘制"),("output","交付")]:
        if request.get(k):
            require(isinstance(request[k], str), k)
            lines.append(text + "为" + request[k])
    result = {"brief":"\n".join(x for x in lines if x), "submitted":False,
              "mode":mode, "reference":"standalone"}
    if skills is None:
        nearby=Path(__file__).absolute().parents[2]
        skills=(nearby if (nearby/NAME/"SKILL.md").is_file() else
                Path(os.environ.get("CODEX_HOME") or Path.home()/".codex")/"skills")
    refs = Path(skills)/NAME
    if mode == "concept" and not pictures and not request.get("modules"):
        return result
    extras = request.get("modules", [])
    require(isinstance(extras,list) and all(isinstance(n,str) and n and
            all(c in "abcdefghijklmnopqrstuvwxyz-" for c in n) for n in extras), "模块名错误")
    entries = ["SKILL.md"] + ["references/"+n+".md" for n in modules(mode, extras)]
    try:
        docs = {n:(refs/n).read_text(encoding="utf-8-sig") for n in entries}
        if "name: "+NAME not in docs["SKILL.md"].splitlines() or not all(t.strip() for t in docs.values()):
            raise ValueError("技能名称或内容不匹配")
    except (OSError, ValueError) as e:
        result["fallback"] = type(e).__name__
        return result
    result.update(reference=NAME, documents={k:sha(v.encode()) for k,v in docs.items()})
    if full:
        result["context"] = docs
    return result


def check_mark(m, item):
    require(isinstance(m,dict) and m.get("kind") in ("pen","circle","arrow","whole","note"), "标记类型错误")
    require(label(m.get("text")), "给每条意见写明改什么")
    pts=m.get("points", [])
    require(isinstance(pts,list) and len(pts)<=8192 and all(
        isinstance(q,list) and len(q)==2 and all(type(x) in (int,float) and math.isfinite(x)
        and 0<=x<=1 for x in q) for q in pts), "坐标超出原图范围")
    require(len(pts)>=2 if m["kind"]=="pen" else
            len(pts)==(2 if m["kind"] in ("arrow","circle") else 0), "标记点数不符")
    require(m.get("version")==item["id"], "标注对应的原版已经变化")


def empty():
    return {"items":{}, "marks":{}, "selection":{}, "links":{}, "settings":{}}


def stale(state):
    """Downstream records keep their original input IDs; never claim a model was rebuilt."""
    selected=state["selection"]
    edges={k:state["items"][v]["inputs"] for k,v in selected.items()}
    edges.update({k:v["inputs"] for k,v in state["links"].items()})
    dirty={}
    for _ in range(len(edges)+1):
        nxt={k:sorted(x for x,v in deps.items() if selected.get(x)!=v or x in dirty)
             for k,deps in edges.items()}
        nxt={k:v for k,v in nxt.items() if v}
        if nxt==dirty:
            break
        dirty=nxt
    return dirty


def inspect_set(state, expected=None):
    selected=state["selection"]
    items=state["items"]
    seen={}; sizes={}; flags=[]
    for key,i in selected.items():
        it=items[i]
        if it.get("group"):
            g=it["group"]
            if sizes.setdefault(g,it["size"])!=it["size"]:
                flags.append([key,"同组画布尺寸不同，核查尺度"])
            match=(g,it["sha256"])
            if match in seen:
                flags.append([key,"与 "+seen[match]+" 完全同图，核对视向"])
            seen[match]=key
        if it["orientation"]!=1:
            flags.append([key,"包含 EXIF 旋转，核对显示方向"])
    return {"alignment":alignment(items,selected), "missing":sorted(set(expected or [])-selected.keys()), "review":stale(state),
            "warnings":flags,"visual":"需要看图，未验证三维一致性"}


def connect(path, create=False):
    path=Path(path)
    require(not path.is_symlink(),"请使用项目原文件")
    if create:
        path.parent.mkdir(parents=True,exist_ok=True)
        with path.open("xb"):
            pass
    db=sqlite3.connect(path.resolve().as_uri()+"?mode=rw",uri=True,timeout=6,isolation_level=None)
    db.execute("PRAGMA trusted_schema=OFF")
    if create:
        db.executescript("""
        BEGIN IMMEDIATE;
        CREATE TABLE versions(id INTEGER PRIMARY KEY, body TEXT, note TEXT, created DEFAULT CURRENT_TIMESTAMP);
        CREATE TABLE blobs(digest TEXT PRIMARY KEY, content BLOB);
        CREATE TABLE tasks(id TEXT PRIMARY KEY, base INTEGER, body TEXT, state TEXT, note TEXT);
        CREATE TABLE identity(project TEXT NOT NULL);
        PRAGMA user_version=1;
        """)
        db.execute("INSERT INTO identity VALUES(?)",(uuid4().hex,))
        db.execute("INSERT INTO versions VALUES(0,?,'起点',CURRENT_TIMESTAMP)",(pack(empty()),))
        db.commit()
    require(db.execute("PRAGMA user_version").fetchone()[0]==1, "不支持的工程版本")
    return db


def one(db,sql,*params):
    row=db.execute(sql,params).fetchone()
    require(row is not None,"未找到指定的对象或版本")
    return row


def current(db):
    return one(db,"SELECT max(id) FROM versions")[0]


def read_state(db,rev=None):
    return load(one(db,"SELECT body FROM versions WHERE id=?", current(db) if rev is None else rev)[0])


def artwork(db,item):
    data=one(db,"SELECT content FROM blobs WHERE digest=?",item["sha256"])[0]
    require(sha(data)==item["sha256"], "图片摘要不一致，保留旧版")
    return data


def validate(db,state):
    for i in state["items"].values():
        require(inspect_image(artwork(db,i))["sha256"]==i["sha256"], "图片损坏")


def dependencies(state,keys):
    require(isinstance(keys,list) and all(k in state["selection"] for k in keys),"必须引用已选图片")
    return {k:state["selection"][k] for k in keys}


def edit(db,state,ops,folder):
    require(isinstance(ops,list) and ops,"没有要登记的内容")
    results=[]
    chosen_keys=set()
    for op in ops:
        require(isinstance(op,dict),"每个动作须为对象")
        typ=op["op"]
        key=op.get("key")
        if typ in ("add","link","select"):
            require(label(key),"需要稳定的部件或视图名")
        if typ=="select" or (typ=="add" and op.get("select")):
            require(key not in chosen_keys,"同批次不能重复采用同一图位")
            chosen_keys.add(key)
        if typ=="add":
            require(key not in state["links"],"已是下游记录名")
            data,info=read_art(Path(folder)/op["file"])
            if "digest" in op:
                require(op["digest"]==info["sha256"],"图片自上次核对后已更改")
            db.execute("INSERT OR IGNORE INTO blobs VALUES(?,?)",(info["sha256"],data))
            chosen=op.get("select",False)
            require(type(chosen)==bool,"select 只接受 true / false")
            item=dict(info,id=uuid4().hex,key=key,inputs=dependencies(state,op.get("uses",[])))
            require(key not in item["inputs"], "同图改版用 parent 指明原版")
            for field in ("prompt","notes","view","group","anchors","role","inferred","finish","parent","evidence","review"):
                if field in op:
                    item[field]=op[field]
            if item.get("group"):
                require(label(item["group"]),"组名不正确")
            if "parent" in item:
                require(state["items"][item["parent"]]["key"]==key, "原版归属不同")
            state["items"][item["id"]]=item
            results.append(item["id"])
            if chosen:
                state["selection"][key]=item["id"]
        elif typ=="select":
            item=state["items"][op["id"]]
            require(item["key"]==key,"不同视图不能互换")
            state["selection"][key]=item["id"]
        elif typ=="approve":
            version=op["id"]
            require(version in state["items"] and label(op.get("evidence")), "写明实际确认依据")
            state.setdefault("confirmed",{})[version]=op["evidence"]
        elif typ=="mark":
            mark=op["mark"]
            check_mark(mark,state["items"][mark["version"]])
            ident=uuid4().hex
            state["marks"][ident]=dict(mark,closed=False,number=len(state["marks"])+1)
            results.append(ident)
        elif typ=="resolve":
            mark=state["marks"][op["id"]]
            require(not mark["closed"] and mark["version"]!=op["result"], "选择新的修订版本")
            require(state["items"][mark["version"]]["key"]==state["items"][op["result"]]["key"],"意见和成果不匹配")
            mark.update(closed=True,result=op["result"])
        elif typ=="link":
            require(key not in state["selection"] and op.get("uses") and label(op.get("artifact")),"下游名称、来源或版本错误")
            state["links"][key]=dict(artifact=op["artifact"],inputs=dependencies(state,op["uses"]))
        elif typ=="settings":
            require(isinstance(op["values"],dict),"设置应是对象")
            state["settings"].update(op["values"])
        else:
            raise ValueError("未知操作 "+str(typ))
    return results

def mutate(db,cmd,*,base=None,task=None,ops=None,note="",revision=None,folder=".",stamp=None):
    db.execute("BEGIN IMMEDIATE")
    try:
        head=current(db)
        if task:
            require(base is None,"草案与主版本不能混写")
            original,raw,phase=one(db,"SELECT base,body,state FROM tasks WHERE id=?",task)
            require(phase in ("active","failed"),"任务已结束")
            if cmd in ("apply","commit"):
                require(stamp==sha(raw.encode()),"草案已变化，请重新读取任务 stamp")
            state=load(raw)
        else:
            require(base is not None and base==head,"版本冲突，请先读当前版本再决定如何合并")
            state=read_state(db,head)
        result={"revision":head}
        if cmd=="begin":
            require(not task,"不要重复开启")
            task=uuid4().hex
            db.execute("INSERT INTO tasks VALUES(?,?,?,'active',?)",(task,head,pack(state),note))
            result.update(task=task, stamp=sha(pack(state).encode()))
        elif cmd in ("progress","cancel","fail","resume"):
            require(task,"需要任务 ID")
            require(phase=="active" or cmd in ("cancel","resume"),"先恢复或取消任务")
            phase={"fail":"failed","cancel":"cancelled"}.get(cmd,"active")
            db.execute("UPDATE tasks SET state=?,note=? WHERE id=?",(phase,note,task))
            result["state"]=phase
        elif cmd=="apply" and task:
            require(phase=="active","任务未恢复")
            result["ids"]=edit(db,state,ops,folder)
            result["stamp"]=sha(pack(state).encode())
            updated=db.execute("UPDATE tasks SET body=?,note=? WHERE id=? AND body=?",
                               (pack(state),note,task,raw))
            require(updated.rowcount==1,"任务保存冲突")
        else:
            if cmd=="commit":
                require(task and phase=="active","无活动任务")
                require(original==head,"主版本已变化，保留草案，先核对冲突")
                db.execute("UPDATE tasks SET state='done',note=? WHERE id=?",(note,task))
            elif cmd=="revert":
                require(not task and revision is not None,"请选择要还原的已保存版本")
                state=read_state(db,revision)
            elif cmd=="apply":
                result["ids"]=edit(db,state,ops,folder)
            else:
                raise ValueError("不支持的写入")
            validate(db,state)
            inspect_set(state)
            result["revision"]=db.execute("INSERT INTO versions(body,note) VALUES(?,?)",
                                          (pack(state),note)).lastrowid
            result["review"]=stale(state)
        db.commit()
        return result
    except BaseException:
        db.rollback()
        raise


def snapshot(db,ticket=None,revision=None):
    head=current(db)
    obj={"project":one(db,"SELECT project FROM identity")[0],"revision":head,
         "history":db.execute("SELECT id,note,created FROM versions ORDER BY id DESC").fetchall(),
         "tasks":db.execute("SELECT id,base,state,note FROM tasks").fetchall()}
    if ticket:
        base,raw=one(db,"SELECT base,body FROM tasks WHERE id=?",ticket)
        obj.update(base=base,task=ticket,conflict=base!=head,state=load(raw),stamp=sha(raw.encode()))
    else:
        obj.update(viewing=head if revision is None else revision,state=read_state(db,revision if revision is not None else head))
    obj.update(inspect_set(obj["state"]))
    return obj


def bundle(db,state,dest,keys):
    """Export only specified versions, without ledger, prompts, user paths or sidecars."""
    dest=Path(dest)
    require(keys and len(set(keys))==len(keys),"明确列出要交付的已选图")
    entries=[]
    for i,k in enumerate(keys):
        it=state["items"][state["selection"][k]]
        d=artwork(db,it)
        info=inspect_image(d)
        entries.append((dict(info,key=k,file=f"view-{i+1:03d}."+info["format"]),d))
    dest.mkdir(parents=True,exist_ok=False)
    for e,data in entries:
        (dest/e["file"]).write_bytes(data)
    with (dest/"views.json").open("x",encoding="utf-8") as f:
        f.write(pack([e for e,_ in entries]))
    return {"count":len(keys),"warning":"保留原图字节。对外前请另审原图元数据与使用权。"}


def inspect_bundle(folder,entries=False):
    folder=Path(folder).resolve()
    index=folder/"views.json"
    require(index.resolve().parent==folder and index.stat().st_size<4_000_000,"清单有误")
    rows=load(index.read_text(encoding="utf-8-sig"))
    seen=set()
    require(isinstance(rows,list) and rows,"清单为空")
    for i,row in enumerate(rows):
        require(isinstance(row,dict) and label(row.get("key")) and row["key"] not in seen,"重名或缺少图名")
        seen.add(row["key"])
        require(row["format"] in FORMATS.values() and row["file"]==f"view-{i+1:03d}."+row["format"],"图片相对路径错误")
        f=folder/row["file"]
        require(f.resolve().parent==folder and not f.is_symlink(),"外部文件")
        _,info=read_art(f)
        require(all(row[k]==v for k,v in info.items()),"内容与清单不一致")
    return rows if entries else {"count":len(rows),"verified":True}



def plan(request, skills=None, full=False):
    """One common design, any subset of subject/view variations. No implicit images."""
    require(isinstance(request,dict),"请求须为对象")
    if "views" not in request:
        return guide(request,skills,full)
    common=dict(request)
    tasks=common.pop("views")
    require(isinstance(tasks,list) and tasks,"没有指定要补的图")
    prepared={}
    contexts={}
    for item in tasks:
        require(isinstance(item,dict),"每张图需要独立说明")
        spec={**common,**item}
        key=spec.pop("key")
        require(label(key) and key not in prepared,"重复或空白图名")
        if "sources" not in item:
            spec["sources"]=common.get("sources",{})
        if "keep" in common and item.get("keep"):
            spec["keep"]=common["keep"]+"；"+item["keep"]
        part=guide(spec,skills,full)
        contexts.update(part.pop("context",{}))
        prepared[key]=part
    return {"views":prepared,"submitted":False,**({"context":contexts} if full else {})}


def retrieve(db,state,ident,target):
    item=state["items"][ident]
    data=artwork(db,item)
    fmt=inspect_image(data)["format"]
    ext=target.suffix.lower()
    require(ext=="."+fmt or fmt=="jpg" and ext==".jpeg","目标扩展名应为 "+fmt)
    with target.open("xb") as file:
        file.write(data)
    return {"version":ident,"sha256":sha(data)}



def alignment(items, chosen):
    """Compute vertical correspondences from user-supplied normalized landmarks."""
    aligned={}
    for name,ident in chosen.items():
        item=items[ident]
        group=item.get("group")
        pts=item.get("anchors")
        if not group or not isinstance(pts,dict):
            continue
        require(all(label(k) and type(v) in (int,float) and 0<=v<=1 for k,v in pts.items()),
                "高度锚点必须是自上向下的 0–1 坐标")
        if not {"top","base"}<=pts.keys():
            continue
        span=pts["base"]-pts["top"]
        require(span>0,"顶线应高于基线")
        rel={k:round((pts["base"]-y)/span,6) for k,y in pts.items() if k not in ("base","top")}
        aligned.setdefault(group,{})[name]={"height_px":round(span*item["size"][1],3),
                                           "fractions":rel}
    result={}
    for group,views in aligned.items():
        values={}
        for record in views.values():
            for k,v in record["fractions"].items():
                values.setdefault(k,[]).append(v)
        result[group]={"views":views,"spread":{k:round(max(v)-min(v),6)
                        for k,v in values.items() if len(v)>1}}
    return result


def receive(db,folder,base):
    """Receive only validated views as independent candidates; never switch on import."""
    folder=Path(folder).resolve()
    rows=inspect_bundle(folder,entries=True)
    ops=[dict(op="add",key=row["key"],file=row["file"],digest=row["sha256"],
              role="收到的候选") for row in rows]
    return mutate(db,"apply",base=base,ops=ops,folder=folder,note="接收已核对的参考图")



def revision_briefs(state, keys=None, skills=None, full=False):
    """Compile only outstanding, version-specific notes. Keep other views out."""
    requests=[]
    for ident,item in state["items"].items():
        if keys and item["key"] not in keys:
            continue
        notes=[(mid,m) for mid,m in sorted(state["marks"].items(),key=lambda pair:pair[1]["number"]) if m["version"]==ident and not m["closed"]]
        if not notes:
            continue
        whole=any(m["kind"]=="whole" for _,m in notes)
        commands=[]
        for mid,m in notes:
            shape={"whole":"整张重画","note":"文字","circle":"圈内","pen":"笔迹","arrow":"箭头落点"}[m["kind"]]
            commands.append(f"{m['number']} {mid[:8]} {shape} {pack(m.get('points',[]))} {m['text']}")
        spec={"mode":"turn" if whole and item.get("view") else ("concept" if whole else "fix"),
              "goal":("单独重画" if whole else "仅局部修改")+item["key"],
              "sources":{ident:"本版身份与已确认设计"},
              "keep":"其他视图与未点名部件",
              "change":"。".join(commands),
              "output":"独立图片，不出现修改符号、框线和编号"}
        if item.get("view"):
            spec["axes"]=str(item["view"])
        if whole:
            spec["modules"]=["compositing-and-completion"]
        packet=guide(spec,skills,full)
        packet.update(key=item["key"],version=ident,reference_ids=item["inputs"],
                      original_prompt=item.get("prompt"),source_hash=item["sha256"],
                      selection_changed=state["selection"].get(item["key"])!=ident,
                      notes=[mid for mid,_ in notes],check_scope=whole and len(notes)>1)
        requests.append(packet)
    return {"edits":requests,"submitted":False}


def dispatch():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("command",choices="guide init status extract apply begin progress fail resume cancel commit revert check export verify receive revise".split())
    cli.add_argument("path",type=Path,help="项目数据库；guide 用请求 JSON，verify 用交付目录")
    cli.add_argument("--skills",type=Path,help="可信的技能根目录")
    cli.add_argument("--full",action="store_true",help="返回确实读取的提示词规则，供助手使用")
    cli.add_argument("--base",type=int)
    cli.add_argument("--revision",type=int)
    cli.add_argument("--task")
    cli.add_argument("--stamp")
    cli.add_argument("--note",default="")
    cli.add_argument("--ops",type=Path)
    cli.add_argument("--key",action="append",help="交付或本次检查的视图，可重复")
    cli.add_argument("--id")
    cli.add_argument("--out",type=Path)
    cli.add_argument("--folder",type=Path)
    a=cli.parse_args()
    cmd=a.command
    if cmd=="guide":
        return plan(load(a.path.read_text(encoding="utf-8-sig")),a.skills,a.full)
    if cmd=="verify":
        return inspect_bundle(a.path)
    with closing(connect(a.path,cmd=="init")) as db:
        if cmd=="receive":
            require(a.folder and not a.task,"需要已核对的交付目录与主版本")
            return receive(db,a.folder,a.base)
        if cmd in ("init","status","check","export","extract","revise"):
            require(not(a.task and a.revision is not None),"任务和历史版本只能选一项")
            snap=snapshot(db,a.task,a.revision)
            if cmd=="revise":
                return revision_briefs(snap["state"],a.key,a.skills,a.full)
            if cmd=="extract":
                require(a.id and a.out,"请指定 --id 与 --out")
                return retrieve(db,snap["state"],a.id,a.out)
            if cmd=="check":
                validate(db,snap["state"])
                report=inspect_set(snap["state"],a.key)
                require(not report["missing"],"缺图 "+str(report["missing"]))
                return report
            if cmd=="export":
                require(a.out and not a.task,"只导出正式版本，请指定新目录")
                return bundle(db,snap["state"],a.out,a.key)
            return snap
        require(a.revision is None or cmd=="revert","历史版本仅供查看或恢复")
        require((cmd=="apply")==bool(a.ops),"仅 apply 需要 --ops")
        ops=load(a.ops.read_text(encoding="utf-8-sig")) if a.ops else None
        return mutate(db,cmd,base=a.base,task=a.task,ops=ops,note=a.note,revision=a.revision,
                      folder=a.ops.parent if a.ops else ".", stamp=a.stamp)


if __name__=="__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    try:
        print(pack(dispatch()))
    except (ValueError, TypeError, KeyError, OSError, sqlite3.Error, Image.DecompressionBombError) as error:
        print(pack({"error":str(error)}))
        raise SystemExit(2)
