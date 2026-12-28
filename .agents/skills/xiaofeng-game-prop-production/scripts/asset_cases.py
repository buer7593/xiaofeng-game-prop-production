"""Local, versioned game prop cases. No network access, scene edits or paid calls."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import sys
from contextlib import closing

DEFAULT = Path.home() / ".xiaofeng" / "prop-cases"
STATES = ("待验", "已测", "通过", "需修正", "未通过")
DECISIONS = ("待确认", "认可", "需修改", "不采用")
TEXT = {"asset","version","category","scope","method","reason","review","camera","uv","evidence","tech","group","variant",
        "kind","device","lighting","performance","geometry_id","issues","shot","interaction","estimated_at"}
NUM = {"recommended","minimum","maximum","limit","actual","unique","meshes","requested_faces","instances"}
ATTACH = {"reference","preview","evidence_files","source","textures"}
EXT = set(".blend .fbx .obj .glb .gltf .max .spp .png .jpg .jpeg .webp .exr .tga .tif .tiff .psd .bmp .usd .usdz .dae .ma .mb .stl .abc .svg".split())

def encode(x):
    return json.dumps(x, ensure_ascii=False, sort_keys=True, allow_nan=False)

def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

def clean(s):
    if not isinstance(s,str) or not s.strip() or len(s)>2400 or "://" in s or "\x00" in s:
        raise ValueError("请使用简短的本地文本，勿填网址或凭据")
    return s.strip()

def local(path):
    if str(path).startswith(("//","\\\\")):
        raise ValueError("仅支持本机路径")
    return Path(path).expanduser().resolve()

def home():
    return local(os.environ.get("XF_PROP_CASE_HOME") or DEFAULT)

def project_roots(project):
    """Read-only, bounded discovery. Never ascend, recurse or substitute the global library."""
    folder=local(project)
    if not folder.is_dir():
        raise ValueError("需要本地项目目录")
    matches=[]
    for relative in ("制作过程/项目案例","项目案例",".xiaofeng/prop-cases"):
        path=folder/relative
        db=path/"cases.sqlite3"
        if db.is_symlink() or not db.resolve().is_relative_to(folder):
            continue
        if db.is_file() and path.resolve() not in matches:
            matches.append(path.resolve())
    return matches


def connect(root=None, create=False):
    base=local(root or home())
    file=base/"cases.sqlite3"
    if not create and not file.exists():
        return None
    if create:
        base.mkdir(parents=True,exist_ok=True)
    con=sqlite3.connect(file if create else file.as_uri()+"?mode=ro",timeout=10,uri=not create)
    con.row_factory=sqlite3.Row
    if create:
        con.executescript("""
        CREATE TABLE IF NOT EXISTS cases(id TEXT PRIMARY KEY, body TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS history(seq INTEGER PRIMARY KEY, id TEXT NOT NULL,
          kind TEXT NOT NULL, payload TEXT NOT NULL, at TEXT DEFAULT CURRENT_TIMESTAMP);
        CREATE INDEX IF NOT EXISTS by_case ON history(id,seq);
        """)
    return con

def prepare(item, cache):
    if not isinstance(item,dict) or set(item)-TEXT-NUM-ATTACH-{"project","file","sha256","parts","related","rechecked"}:
        raise ValueError("不支持的案例字段")
    project=local(clean(item["project"]))
    if not Path(item["project"]).is_absolute() or not project.is_dir():
        raise ValueError("项目目录不存在")
    def fileinfo(value, role):
        name=clean(value)
        if name.startswith(("//","\\\\")):
            raise ValueError("不接受网络路径")
        p=local(project/name)
        if not p.is_relative_to(project) or not p.is_file():
            raise ValueError("案例文件应位于项目内且存在")
        allowed=EXT | ({".json",".md",".csv",".txt",".html",".npz"} if role=="evidence_files" else set())
        if p.suffix.lower() not in allowed:
            raise ValueError("不支持的文件类型")
        if p not in cache:
            cache[p]=sha(p)
        return {"path":p.relative_to(project).as_posix(),"sha256":cache[p]}
    primary=fileinfo(item["file"],"file")
    if item.get("sha256",primary["sha256"])!=primary["sha256"]:
        raise ValueError("主文件与测量指纹不符")
    data={"project":str(project),"file":primary["path"],"sha256":primary["sha256"]}
    for k in TEXT & item.keys():
        data[k]=clean(item[k])
    if not data.get("asset") or data.get("tech","待验") not in STATES:
        raise ValueError("缺少资产名或技术状态无效")
    if "estimated_at" in data:
        from datetime import datetime
        when=datetime.fromisoformat(data["estimated_at"])
        if when.tzinfo is None or when.utcoffset() is None:
            raise ValueError("估算形成时间需带时区")
    for k in NUM & item.keys():
        n=item[k]
        if n is not None and (type(n) is not int or n<0):
            raise ValueError("数量应为非负整数或 null")
        if n is not None:
            data[k]=n
    if "related" in item:
        links=item["related"]
        if not isinstance(links,list) or any(not isinstance(k,str) or len(k)!=24 for k in links):
            raise ValueError("关联对象应为案例编号列表")
        data["related"]=sorted(set(links))
    if type(item.get("rechecked",False)) is not bool:
        raise ValueError("复核标记应为布尔值")
    data["rechecked"]=item.get("rechecked",False)
    if "parts" in item:
        parts=item["parts"]
        if not isinstance(parts,dict) or any(type(n) is not int or n<0 for n in parts.values()):
            raise ValueError("分件应为名称到三角数的映射")
        data["parts"]={clean(k):n for k,n in parts.items()}
        if sum(data["parts"].values())!=data.get("actual"):
            raise ValueError("分件总数与实测值不一致")
    for role in ATTACH & item.keys():
        paths=item[role]
        if not isinstance(paths,list):
            paths=[paths]
        data[role]=[fileinfo(f,role) for f in paths]
    # A separate variant denotes different deliverables sharing a primary file.
    identity=[os.path.normcase(str(project/primary["path"])),primary["sha256"],data.get("variant","")]
    key=hashlib.sha256(encode(identity).encode()).hexdigest()[:24]
    return key,data

def event(con,key,kind,payload):
    con.execute("INSERT INTO history(id,kind,payload) VALUES(?,?,?)",(key,kind,encode(payload)))

def stamp(con,key,rules):
    row=con.execute("SELECT body FROM cases WHERE id=?",(key,)).fetchone()
    if not row:
        return None
    seq=con.execute("SELECT MAX(seq) FROM history WHERE id=?",(key,)).fetchone()[0]
    return hashlib.sha256(encode([row[0],seq,rules.get(key)]).encode()).hexdigest()


def link_changes(con,d,rules,check):
    changed=[]
    for ref in d.get("related",[]):
        saved=d.get("pins",{}).get(ref)
        if not saved or saved!=stamp(con,ref,rules):
            changed.append(ref)
        elif check:
            row=con.execute("SELECT body FROM cases WHERE id=?",(ref,)).fetchone()
            if verify(json.loads(row[0])):
                changed.append(ref)
    return changed


def record(items,root=None,auto=False):
    cache={}
    batch=[prepare(x,cache) for x in items]
    if not batch:
        raise ValueError("无案例")
    result=[]
    with closing(connect(root,True)) as con,con:
        con.execute("BEGIN IMMEDIATE")
        for key,d in batch:
            row=con.execute("SELECT body FROM cases WHERE id=?",(key,)).fetchone()
            old=json.loads(row[0]) if row else {}
            if old and not auto and old['project']!=d['project']:
                # Same output registered using another containing project root.
                old=dict(old)
                for field in ATTACH & old.keys():
                    old[field]=[dict(info,path=(Path(old['project'])/info['path']).relative_to(d['project']).as_posix()) for info in old[field]]
            # Repeated exporter receipts must not replace a more specific manual assessment.
            if old and auto:
                if old["project"]!=d["project"]:
                    for role in ATTACH & d.keys():
                        d[role]=[dict(f,path=(Path(d["project"])/f["path"]).relative_to(old["project"]).as_posix())
                                 for f in d[role]]
                d={k:v for k,v in d.items() if k in ATTACH or k in {"actual","meshes"}}
                for role in ATTACH & d.keys():
                    incoming={x["path"] for x in d[role]}
                    if role!="textures":
                        d[role]+= [x for x in old.get(role,[]) if x["path"] not in incoming]
            fresh=d.pop("rechecked",False)
            body={**old,**d}
            if old.get("initial") and "estimated_at" in d and d["estimated_at"]!=old["initial"].get("estimated_at"):
                raise ValueError("原始估算不可改写，修订请保留新版本")
            if not old or ("initial" not in old and old.get("actual") is None):
                estimate={k:body[k] for k in ("minimum","maximum","recommended","limit","estimated_at") if k in body}
                if "recommended" in estimate or body.get("actual") is not None:
                    body["initial"]=dict(estimate,timing="同次登记" if body.get("actual") is not None else "事前")
            elif "initial" not in old:
                body["initial"]=dict(timing="缺少原估算")
            watched=ATTACH|{"scope","version","camera","uv","actual","parts","limit","related","geometry_id",
                            "lighting","device","performance","instances","kind","issues","shot","interaction","meshes","unique"}
            changes=sorted(k for k in watched if old and old.get(k)!=body.get(k))
            if old and auto:
                changes+=verify(body)
            if body.get("recommended",0)>body.get("limit",float("inf")):
                raise ValueError("估值超过硬上限，请明确降档或调整约束")
            if fresh:
                if auto or not all(d.get(k) for k in ("tech","review","evidence")) or verify(body):
                    raise ValueError("复核需明确状态、依据、结论及有效文件")
                body.pop("pending",None)
            elif old.get("pending") or (changes and (auto or old.get("tech","待验")!="待验")):
                body["pending"]=sorted(set(old.get("pending",[])+changes))
                if body.get("tech") not in ("未通过","需修正"):
                    body["tech"]="待验"
            if "related" in d:
                stack=list(body["related"])
                seen=set()
                while stack:
                    link=stack.pop()
                    if link==key:
                        raise ValueError("案例不能循环引用")
                    if link in seen:
                        continue
                    target=con.execute("SELECT body FROM cases WHERE id=?",(link,)).fetchone()
                    if not target:
                        raise ValueError("引用的案例不存在")
                    seen.add(link)
                    stack.extend(json.loads(target[0]).get("related",[]))
                if fresh or old.get("related")!=body["related"]:
                    rules=local_exclusions(root)
                    body["pins"]={k:stamp(con,k,rules) for k in body["related"]}
            if body.get('minimum',0)>body.get('maximum',float('inf')):
                raise ValueError("估算区间颠倒")
            if body.get('tech')=='通过' and (not body.get('evidence') or not body.get('review') or
                  (body.get('actual') or 0)>body.get('limit',float('inf'))):
                raise ValueError("通过需要验收依据、结论并符合硬上限")
            if old.get('parts') and sum(body['parts'].values())!=body.get('actual'):
                raise ValueError("更新实测值时请同步分项")
            if body.get('recommended') is not None and not (body.get('minimum',0)<=body['recommended']<=body.get('maximum',float('inf'))):
                raise ValueError("推荐值不在估算区间")
            if old!=body:
                con.execute("INSERT INTO cases VALUES(?,?) ON CONFLICT(id) DO UPDATE SET body=excluded.body",(key,encode(body)))
                event(con,key,"record",body)
                if changes:
                    event(con,key,"feedback",dict(decision="待确认",note="变更待复核",scopes=["未限定"]))
            action="unchanged" if old==body else "review" if old and auto and changes else "update" if old else "new"
            result.append({"id":key,"action":action,"pending":body.get("pending",[])})
    return result

SCOPES=("整体","外观","结构","UV","材质","功能","预算","构图","动线","灯光","性能","未限定")


def append_decision(key,kind,val,root):
    with closing(connect(root,True)) as con,con:
        con.execute("BEGIN IMMEDIATE")
        if not con.execute("SELECT 1 FROM cases WHERE id=?",(key,)).fetchone():
            raise ValueError("未找到案例")
        row=con.execute("SELECT payload FROM history WHERE id=? AND kind=? ORDER BY seq DESC LIMIT 1",
                        (key,kind)).fetchone()
        if not row or json.loads(row[0])!=val:
            event(con,key,kind,val)
    return val


def feedback(key,decision,note="",root=None,*,scopes=None):
    if decision not in DECISIONS:
        raise ValueError("反馈类型无效")
    scopes=["未限定"] if scopes is None else scopes
    if (not isinstance(scopes,list) or not scopes or any(s not in SCOPES for s in scopes)
            or len(set(scopes))!=len(scopes) or
            (len(scopes)>1 and set(scopes)&{"整体","未限定"})):
        raise ValueError("请使用明确的分项或单独的整体、未限定")
    return append_decision(key,"feedback",dict(decision=decision,note=clean(note) if note else "",
                                                scopes=scopes),root)


def usage(key,excluded,reason,root=None):
    if type(excluded) is not bool:
        raise ValueError("排除标记需为布尔值")
    return append_decision(key,"usage",dict(excluded=excluded,reason=clean(reason)),root)


def local_exclusions(root):
    path=local(root or home())/"usage_exclusions.json"
    if not path.exists():
        return {}
    rules=json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(rules,dict) or not all(isinstance(k,str) and len(k)==24 and
            isinstance(v,str) and v.strip() for k,v in rules.items()):
        raise ValueError("暂排清单应为案例编号与原因")
    return rules


def opinions(con,rules):
    latest,aspects,exclusions={},{},{}
    times={}
    for row in con.execute("SELECT id,kind,payload,seq,at FROM history "
                           "WHERE kind IN ('feedback','usage') ORDER BY seq"):
        key=row["id"]
        val=json.loads(row["payload"])
        if row["kind"]=="usage":
            exclusions[key]=val
            continue
        latest[key]=val
        times[key]=row["at"]
        # Historic bare checkboxes remain raw observations. Never infer aspect labels from text.
        scopes=val.get("scopes",["未限定"])
        if "整体" in scopes or "未限定" in scopes:
            aspects[key]={}
        for scope in scopes:
            aspects.setdefault(key,{})[scope]=dict(decision=val["decision"],note=val.get("note",""))
    for k,reason in rules.items():
        exclusions.setdefault(k,dict(excluded=True,reason=reason))
    return latest,aspects,exclusions,times


def inspect_receipt(path,project,changed,verified):
    # A receipt can point only at unique, project-local output files. No directory scans.
    try:
        data=json.loads(path.read_text(encoding="utf-8-sig"))
    except (ValueError,OSError,RecursionError):
        changed.append(path.name+" / 回执不可读")
        return
    delivery=data.get("delivery") if isinstance(data,dict) else None
    if not isinstance(delivery,dict) or not ({"maps","files"} & delivery.keys()):
        return
    maps=delivery.get("maps")
    files=delivery.get("files")
    if not isinstance(maps,dict) or not maps or not isinstance(files,list):
        changed.append(path.name+" / 输出清单不完整")
        return
    images={".jpg",".jpeg",".png",".tiff",".tif",".tga",".exr",".bmp",".webp"}
    used=set()
    for channel,entry in maps.items():
        try:
            name=entry["file"]
            if not name or Path(name).name!=name or Path(name).suffix.lower() not in images or name in used:
                raise ValueError()
            match=[f for f in files if isinstance(f,str) and Path(f).name==name]
            if len(match)!=1 or str(match[0]).replace("\\","/").startswith("//") or "://" in match[0]:
                raise ValueError()
            candidate=Path(match[0])
            f=local(candidate if candidate.is_absolute() else path.parent/candidate)
            if not f.is_relative_to(project) or not f.is_file() or sha(f)!=entry["sha256"]:
                raise ValueError()
            verified.append(dict(channel=channel,path=f.relative_to(project).as_posix()))
            used.add(name)
        except (KeyError,ValueError,TypeError,OSError):
            changed.append(str(path.relative_to(project))+" / "+channel)
    if any(isinstance(f,str) and Path(f).suffix.lower() in images and Path(f).name not in used for f in files):
        changed.append(path.name+" / 有未核对的输出")


def verify(d,verified=None):
    changed=[]
    verified=[] if verified is None else verified
    project=local(d["project"])
    for f in [dict(path=d["file"],sha256=d["sha256"])]+[f for k in ATTACH for f in d.get(k,[])]:
        try:
            p=local(project/f["path"])
            if p.is_relative_to(project) and p.is_file() and sha(p)==f["sha256"]:
                if p.name.lower()=="result.json" and f in d.get("evidence_files",[]):
                    inspect_receipt(p,project,changed,verified)
                continue
        except (OSError,ValueError):
            pass
        changed.append(f["path"])
    return changed


def find(query="",root=None,approved=False,check=False):
    con=connect(root)
    if con is None:
        return []
    hits=[]
    with closing(con):
        con.execute("BEGIN")
        rules=local_exclusions(root)
        latest,aspects,usage_map,times=opinions(con,rules)
        revision,at=con.execute("SELECT seq,at FROM history ORDER BY seq DESC LIMIT 1").fetchone() or (0,None)
        terms=query.casefold().split()
        for row in con.execute("SELECT id,body FROM cases ORDER BY rowid DESC"):
            key=row["id"]
            d=json.loads(row["body"])
            fb=latest.get(key,dict(decision="待确认",note=""))
            rule=usage_map.get(key,{})
            d.update(id=key,feedback=fb,feedback_at=times.get(key),revision=revision,last_event_utc=at,
                     aspects=aspects.get(key,{}),
                     excluded=rule.get("excluded",False),usage_reason=rule.get("reason",""))
            fields={k:encode(d.get(k,"")).casefold() for k in (
                "id","asset","category","version","scope","group","method","variant","project",
                "parts","reason","review","evidence","tech","camera","uv","feedback","aspects",
                "usage_reason","device","performance","lighting","issues","kind","related","geometry_id","shot","interaction")} if terms else {}
            if not all(any(term in value for value in fields.values()) for term in terms):
                continue
            d["matches"]=[k for k,v in fields.items() if any(term in v for term in terms)]
            # Legacy compatibility for bare, unqualified positive checks only.
            legacy="scopes" not in fb and not fb.get("note")
            whole=fb.get("scopes")==["整体"] or legacy
            ok=(not d.get("pending") and not d["excluded"] and whole and d.get("tech")=="通过"
                and fb["decision"]=="认可" and (d.get("actual") or 0)>0)
            if approved and not ok:
                continue
            if check or ok:
                d["verified_maps"]=[]
                d["changed"]=verify(d,d["verified_maps"])
            d["related_changes"]=link_changes(con,d,rules,check or ok)
            d["benchmark"]=bool(ok and not d.get("changed") and not d["related_changes"])
            if not approved or d["benchmark"]:
                hits.append(d)
    return hits


def summary(root=None):
    from collections import Counter
    hits=find(root=root)
    raw=Counter(x["feedback"]["decision"] for x in hits)
    usable=[x for x in hits if not x["excluded"]]
    last=hits[0] if hits else {}
    return dict(directory=str(root or home()),cases=len(hits),revision=last.get("revision",0),
                last_event_utc=last.get("last_event_utc"),
                benchmarks=sum(int(x["benchmark"]) for x in hits),
                raw=dict(raw),eligible=dict(Counter(x["feedback"]["decision"] for x in usable)),
                excluded=len(hits)-len(usable),tech=dict(Counter(x.get("tech","待验") for x in hits)),
                groups=dict(Counter(x.get("group","未分类") for x in hits)),
                scope="原始与非暂排计数均含局部意见，仅供追溯。先独立判断，不按票数作决策。")


def calibrate(query="",root=None):
    """Each row is an observation. No inference of user preference or suggested budgets."""
    rows=[]
    for d in find(query,root,check=True):
        first=d.get("initial",{})
        estimate=first.get("recommended")
        actual=d.get("actual")
        usable=bool(actual and not d["excluded"] and not d["changed"] and not d["related_changes"] and not d.get("pending"))
        diff=actual-estimate if usable and estimate else None
        band=None
        if usable and "minimum" in first and "maximum" in first:
            band="偏低" if actual<first["minimum"] else "偏高" if actual>first["maximum"] else "区间内"
        rows.append(dict(id=d["id"],geometry=d.get("geometry_id") or d["sha256"],asset=d["asset"],
                         kind=d.get("kind"),scope=d.get("scope"),camera=d.get("camera"),device=d.get("device"),
                         instances=d.get("instances"),performance=d.get("performance"),tech=d.get("tech"),
                         initial=first,estimate=estimate,actual=actual,delta=diff,band=band,
                         percent=round(100*diff/estimate,2) if diff is not None else None,
                         excluded=d["excluded"],changed=d["changed"],pending=d.get("pending",[]),
                         reason=d.get("reason"),issues=d.get("issues")))
    return rows


def export_done(source,dest,info,action,root=None):
    """Called once after the verified local bundle is complete. Never rerun an export on logging errors."""
    dest=Path(dest).resolve()
    if action not in ("export","repair") or not info.get("fbx_sha256"):
        raise ValueError("缺少有效的导出指纹")
    for tex in info.get("textures",[]):
        name=tex["file"]
        if Path(name).name!=name or sha(dest/name)!=tex["sha256"]:
            raise ValueError("贴图指纹不符")
    entry=dict(project=str(dest.parent),asset=Path(source).stem,file="export/model.fbx",
        source="export/model.blend",textures=["export/"+t["file"] for t in info["textures"]],
        evidence_files="export/export.json",sha256=info["fbx_sha256"],
        actual=info.get("triangles"),meshes=len(info.get("objects",[])),tech="待验",
        method="GLB 转 FBX" if action=="export" else "FBX UV 修复",
        evidence="导出清单及文件指纹，面数取自导出器，待独立回读")
    return record([entry],root,auto=True)[0]

def main():
    p=argparse.ArgumentParser(description=__doc__)
    where=p.add_mutually_exclusive_group()
    where.add_argument("--root",type=Path)
    where.add_argument("--project",type=Path,help="仅在已知项目目录查找案例，不回退到全局库")
    sub=p.add_subparsers(dest="command",required=True)
    sub.add_parser("record").add_argument("manifest",help="本机 UTF-8 JSON，- 从标准输入读取")
    q=sub.add_parser("find")
    q.add_argument("query",nargs="?",default="")
    q.add_argument("--approved",action="store_true",help="仅筛选符合历史条件的记录，不判定本件方案")
    q.add_argument("--check",action="store_true")
    q.add_argument("--full",action="store_true")
    q=sub.add_parser("feedback")
    q.add_argument("id");q.add_argument("decision",choices=DECISIONS);q.add_argument("note",nargs="?",default="")
    q.add_argument("--scope",action="append",choices=SCOPES)
    q=sub.add_parser("usage")
    q.add_argument("id");q.add_argument("mode",choices=("exclude","restore"));q.add_argument("reason")
    sub.add_parser("history").add_argument("id")
    sub.add_parser("summary")
    sub.add_parser("calibrate").add_argument("query",nargs="?",default="")
    q=sub.add_parser("bundle")
    q.add_argument("dest",type=Path);q.add_argument("--action",choices=("export","repair"),default="export")
    sub.add_parser("discover")
    a=p.parse_args()
    if a.command=="discover" and not a.project:
        p.error("discover 需要 --project 目录")
    if a.project:
        if a.command not in ("find","history","summary","calibrate","discover"):
            p.error("--project 仅查询。写入需明确 --root")
        roots=project_roots(a.project)
        if a.command=="discover":
            print(json.dumps([str(x) for x in roots],ensure_ascii=False))
            return
        if len(roots)!=1:
            p.error("未找到唯一项目库，可用 discover 查看位置。未访问全局库。")
        a.root=roots[0]
    if a.command=="record":
        data=json.loads(sys.stdin.buffer.read().decode("utf-8-sig") if a.manifest=="-" else Path(a.manifest).read_text("utf-8-sig"))
        output=record(data if isinstance(data,list) else [data],a.root)
    elif a.command=="bundle":
        info=json.loads((a.dest/"export.json").read_text("utf-8-sig"))
        output=export_done(info["input"],a.dest,info,a.action,a.root)
    elif a.command=="calibrate":
        output=calibrate(a.query,a.root)
    elif a.command=="summary":
        output=summary(a.root)
    elif a.command=="usage":
        output=usage(a.id,a.mode=="exclude",a.reason,a.root)
    elif a.command=="feedback":
        output=feedback(a.id,a.decision,a.note,a.root,scopes=a.scope)
    elif a.command=="history":
        con=connect(a.root)
        output=[]
        if con:
            with closing(con):
                output=[dict(at=r["at"],event=r["kind"],data=json.loads(r["payload"])) for r in con.execute(
                    "SELECT * FROM history WHERE id=? ORDER BY seq",(a.id,))]
    else:
        output=find(a.query,a.root,a.approved,a.check)
        if not a.full:
            output=[{k:x.get(k) for k in ("id","asset","version","scope","recommended","actual","tech","feedback","feedback_at","aspects","excluded","usage_reason","benchmark","changed","pending","matches","related","related_changes")} for x in output]
    print(json.dumps(output,ensure_ascii=False,indent=2))

if __name__=="__main__":
    sys.stdout.reconfigure(encoding="utf8")
    main()
