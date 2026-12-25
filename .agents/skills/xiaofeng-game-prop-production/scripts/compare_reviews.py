"""对比两份 asset-review.json。只读本地文件，不代替对工程或用户意见的判断。"""
from pathlib import Path
import json
import sys


def _stable(x):
    return json.dumps(x,sort_keys=True,ensure_ascii=False,allow_nan=False,separators=(",",":"))


def _index(items):
    result={}
    for row in items:
        key=_stable(row["spec"])
        if key in result:
            raise ValueError("报告存在重复探针，无法可靠配对")
        result[key]=row
    return result


def _motion(report):
    return report.get("motion") or {}


def _pairs(row):
    return {tuple(sorted(hit["pair"])) for hit in row if hit.get("penetration_frames")}


def _unmarked(rows):
    return _pairs(row for row in rows if not row.get("expected_contact",False))


def _delta(first, second):
    return dict(removed=sorted(first-second),added=sorted(second-first),
                retained=sorted(first&second))


def _event_diff(old,new):
    def by_pair(items):
        return {tuple(sorted(item["pair"])):item for item in items}
    a,b=by_pair(old),by_pair(new)
    changes=[]
    for pair in sorted(a.keys() | b.keys()):
        u,v=a.get(pair,{}),b.get(pair,{})
        event={"pair":list(pair)}
        for tag in ("penetration_frames","surface_frames"):
            oldf,newf=set(u.get(tag,[])),set(v.get(tag,[]))
            if oldf!=newf:
                event[tag]=dict(added=sorted(newf-oldf),removed=sorted(oldf-newf))
        for tag in ("minimum","maximum","expected_contact"):
            if u.get(tag)!=v.get(tag):
                event[tag]=[u.get(tag),v.get(tag)]
        if len(event)>1:
            changes.append(event)
    return changes


def _declared(block,name):
    scope=set(block["groups"][name])
    return {tuple(sorted(p)) for p in block.get("declared",[]) if set(p)<=scope}


def _mechanisms(a,b,kind):
    left,right = _index(a.get(kind,[])),_index(b.get(kind,[]))
    fields = (("minimum_signed","minimum_length","maximum_gap","maximum_offset",
               "separated_frames","short_frames","offset_frames","disjoint_frames") if kind=="engagements" else
              ("peak_error_deg","minimum_error_deg","maximum_error_deg","ending_error_deg",
               "input_range_deg","input_motion_observed","exceeded_frames"))
    rows = []
    for key in sorted(left.keys() | right.keys()):
        x,y = left.get(key),right.get(key)
        def summary(t):
            return {name:t.get(name) for name in ("coverage",*fields)} if t else None
        def times(t):
            return [s["frame"] for s in t.get("samples",[])] if t else []
        complete = bool(x and y and x.get("coverage")==y.get("coverage")=="complete")
        comparable = bool(complete and times(x) and times(x)==times(y)
                          and not x.get("unmeasured") and not y.get("unmeasured")
                          and (kind!="drives" or (len(times(x))>=2 and x.get("markers")==y.get("markers"))))
        # 保留同一时刻的差值。即使两段动作峰值与终点相同，中途也可能不同。
        field = "signed_overlap" if kind=="engagements" else "error_deg"
        delta = None
        if comparable:
            delta = max(([s["frame"],t[field]-s[field]] for s,t in zip(x["samples"],y["samples"])),
                        key=lambda pair:abs(pair[1]))
        rows.append(dict(spec=json.loads(key),comparable=comparable,before=summary(x),after=summary(y),
                         change_field=field,max_change=delta))
    return rows


def _changed(before, after):
    """Keep modified, added and missing objects separate. Bindings are not topology."""
    old = {x["name"]:x for x in before.get("objects", [])}
    new = {x["name"]:x for x in after.get("objects", [])}
    local = [d.get("local_review", {}) for d in (before, after)]
    fields = ("geometry", "binding", "placement")
    details = {}
    for n in sorted(old.keys() & new.keys()):
        keys = [k for k in fields if old[n].get(k) != new[n].get(k)]
        prev, post = (t.get("exact", {}).get(n) for t in local)
        if prev and post and prev != post and "geometry" not in keys:
            keys.append("geometry")
        prev, post = (t.get("shape", {}).get(n) for t in local)
        if prev and post:
            if prev.get("shading") != post.get("shading"):
                keys.append("shading")
            if prev.get("index_map") != post.get("index_map"):
                keys.append("index_map")
        if keys:
            details[n] = keys
    return dict(changed=details, added=sorted(new.keys()-old.keys()), removed=sorted(old.keys()-new.keys()))


def _shape_delta(old, new, aligned):
    p, q = old.get("shape", {}), new.get("shape", {})
    out = {}
    for n in sorted(p.keys() | q.keys()):
        x, y = p.get(n), q.get(n)
        if not (x and y and aligned):
            out[n] = dict(comparable=False)
            continue
        same = x.get("index_map") is not None and x["index_map"] == y.get("index_map")
        normals = x.get("shading") is not None and x["shading"] == y.get("shading")
        row = out[n] = dict(comparable=True, same_index_map=same, same_shading=normals)
        for topic, keys in (("quads", ("count","measured","unmeasured","max_warp_deg")),
                            ("surface", ("smooth_edges","strip_samples","max_turn_deg","max_deviation_deg"))):
            row[topic] = {k:[x[topic].get(k),y[topic].get(k)] for k in keys}
        row["edge_samples_comparable"] = bool(same and normals and x.get("strip_map") and
                                              x.get("strip_map")==y.get("strip_map") and
                                              min(x["surface"]["strip_samples"], y["surface"]["strip_samples"]) > 0)
        row["bend_locations"] = [z["surface"]["changes"][:1]for z in (x,y)]
        row["warp_locations"] = [z["quads"]["largest_twists"][:1]for z in (x,y)]
        a, b = x["quads"].get("above"), y["quads"].get("above")
        if a or b:
            complete = not x["quads"]["unmeasured"] and not y["quads"]["unmeasured"]
            ok = bool(a and b and same and complete and a["degrees"] == b["degrees"])
            row["above"] = dict(comparable=ok)
            if ok:
                row["above"].update(degrees=a["degrees"], **_delta(set(a["faces"]),set(b["faces"])))
    return out


def _section_delta(old, new, aligned):
    a, b = (_index(d.get("sections", [])) for d in (old, new))
    out = []
    for key in sorted(a.keys() | b.keys()):
        x, y = a.get(key), b.get(key)
        ok = bool(aligned and x and y and x["coverage"] == y["coverage"] == "measured")
        out.append(dict(spec=json.loads(key), comparable=ok, before=x, after=y,
                        minimum_change=y["minimum"]-x["minimum"] if ok else None))
    return out


def _contacts_delta(old, new, aligned, touched):
    """A missing pair outside the requested neighborhood isn't a clearance measurement."""
    rows, neighbors = [], set()
    left, right = ({tuple(r["pair"]):r for r in side.get("contacts", [])} for side in (old,new))
    plans = [(set(d.get("scope", [])), set(d.get("targets", []))) for d in (old,new)]
    base = bool(aligned and all("contacts" in d and "near" in d for d in (old,new))
                and old["near"] == new["near"])
    common = {}
    for pair in sorted(left.keys() | right.keys()):
        prev, post = left.get(pair), right.get(pair)
        ok = base and all(set(pair) <= scope and set(pair) & targets for scope,targets in plans)
        if ok and prev and post:
            common[pair] = (prev["kind"], post["kind"])
        if set(pair) & touched:
            if ok:
                neighbors.update(set(pair)-touched)
        elif prev == post and ok:
            continue
        rows.append(dict(pair=list(pair), comparable=ok, before=prev, after=post,
                         changed=(prev!=post if ok else None)))
    return dict(same_radius=base, pairs=rows, unchanged_neighbors=sorted(neighbors)), common


def _local_views(old, new, aligned, touched, common):
    left, right = old.get("cameras", {}), new.get("cameras", {})
    out = {}
    for camera in sorted(left.keys() | right.keys()):
        a, b = left.get(camera, {}), right.get(camera, {})
        ok = bool(aligned and a.get("projection") and a["projection"] == b.get("projection"))
        view = out[camera] = dict(comparable=ok, changes=[], unmeasured=[], new_cover=[], cleared_cover=[])
        if not ok:
            continue
        p, q = a["items"], b["items"]
        for n in sorted(p.keys() | q.keys()):
            x, y = p.get(n, {}), q.get(n, {})
            if not (x.get("coverage") == y.get("coverage") == "sampled" and
                    x["isolated"] and y["isolated"]):
                view["unmeasured"].append(n)
                continue
            u, v = x["blockers"], y["blockers"]
            for name in sorted(u.keys() | v.keys()):
                first, last = u.get(name, {}), v.get(name, {})
                if (first.get("count",0),first.get("box"),first.get("mask"),first.get("coincident",0)) == (
                        last.get("count",0),last.get("box"),last.get("mask"),last.get("coincident",0)):
                    continue
                pair = tuple(sorted((n, name)))
                view["changes"].append(dict(target=n, blocker=name,
                    target_visible=[x["visible"], y["visible"]],
                    target_isolated=[x["isolated"], y["isolated"]],
                    visible_change=y["visible"]-x["visible"], before=first.get("count",0),
                    after=last.get("count",0), boxes=[first.get("box"),last.get("box")],
                    coincident=[first.get("coincident",0),last.get("coincident",0)],
                    modified=[s for s in pair if s in touched], neighbors_in_both=pair in common,
                    same_contact=pair in common and common[pair][0] == common[pair][1] != "near",
                    mask_changed=first.get("mask") != last.get("mask")))
        view["changes"].sort(key=lambda v: (not v["neighbors_in_both"], not bool(v["modified"]),
                                       -abs(v["after"]-v["before"]), v["target"], v["blocker"]))
        view["sampling"] = dict(size=a.get("size"), roi=a.get("roi"),
                                meaning="First opaque hits at this resolution within the crop. Recheck small changes at higher resolution. Blocker changes and net object visibility differ.")
        # A single changed part can uncover its unchanged neighbor. Surface contact
        # may be intentional. Never hide the rest of the changes or issue a grade.
        for item in view["changes"]:
            if len(item["modified"]) != 1 or not item["same_contact"]:
                continue
            first, last = item["before"], item["after"]
            old_ties, new_ties = item["coincident"]
            if first == 0 and last > new_ties:
                view["new_cover"].append(item)
            if last == 0 and first > old_ties:
                view["cleared_cover"].append(item)
    return out


def local_delta(before, after):
    """Compare like samples only. Measurements rank review candidates, never publish a verdict."""
    old, new = before.get("local_review", {}), after.get("local_review", {})
    aligned = bool(old and new and old.get("schema")==new.get("schema")==1 and
                   old.get("frame") is not None and old["frame"] == new.get("frame") and
                   old.get("units") and old["units"] == new.get("units"))
    objects = _changed(before, after)
    touched = set(objects["changed"]) | set(objects["added"]) | set(objects["removed"])
    contacts, common = _contacts_delta(old, new, aligned, touched)
    return dict(same_snapshot_basis=aligned, objects=objects, contacts=contacts,
                cameras=_local_views(old, new, aligned, touched, common),
                sections=_section_delta(old, new, aligned), shape=_shape_delta(old, new, aligned))


def compare(before,after):
    """集合变化只基于相同对象名和采样条件。没有数据不等于没有问题。"""
    a,b=map(_motion,(before,after))
    x,y=a.get("internal",{}),b.get("internal",{})
    same=bool(a.get("frames")) and a.get("frames")==b.get("frames")
    out=dict(before=before.get("sha256"),after=after.get("sha256"),same_samples=same,
             self_crossings={},face_quality={},within={},probes=[],pairs={},visibility={},
             scope="Match by object names and sample plan. Verify identity, purpose and units. Missing evidence is not zero; reported intersections may be intentional.")
    aa,bb=before.get("source_faces",{}),after.get("source_faces",{})
    for obj in sorted(aa.keys() | bb.keys()):
        old,new=(group.get(obj,{}).get("nonadjacent") for group in (aa,bb))
        out["self_crossings"][obj]=dict(before=old.get("pair_count") if old else None,
             after=new.get("pair_count") if new else None,comparable=bool(old and new))
        out["face_quality"][obj]={k:[aa.get(obj,{}).get(k),bb.get(obj,{}).get(k)]
                                   for k in ("folds","zero_area","concave_quads","opposed_neighbors")}
    left,right=x.get("groups",{}),y.get("groups",{})
    for g in sorted(left.keys() | right.keys()):
        if not same or not left.get(g) or left[g]!=right.get(g) or "hits" not in x or "hits" not in y:
            out["within"][g]=dict(comparable=False)
            continue
        u,v=(_pairs(h for h in block["hits"] if h["group"]==g) for block in (x,y))
        expectation_changed=_declared(x,g)!=_declared(y,g)
        pending=[_unmarked(h for h in block["hits"] if h["group"]==g) for block in (x,y)]
        out["within"][g]=dict(comparable=True,**_delta(u,v),
                              unmarked=None if expectation_changed else _delta(*pending),
                              declarations_changed=expectation_changed,
                              changes=_event_diff([z for z in x["hits"] if z["group"]==g],
                                                  [z for z in y["hits"] if z["group"]==g]))
    c,d=a.get("clearance",[]),b.get("clearance",[])
    if c or d:
        named=lambda rows:{tuple(sorted(h["pair"])) for h in rows}
        if same and c and d and named(c)==named(d) and all("penetration_frames" in row for row in c+d):
            changed=named([z for z in c if z.get("expected_contact")])!=named([z for z in d if z.get("expected_contact")])
            out["pairs"]=dict(comparable=True,changes=_event_diff(c,d),declarations_changed=changed,
                              unmarked=None if changed else _delta(_unmarked(c),_unmarked(d)),
                              **_delta(_pairs(c),_pairs(d)))
        else:
            out["pairs"]=dict(comparable=False)
    p,q=_index(x.get("probes",[])),_index(y.get("probes",[]))
    for key in sorted(p.keys() | q.keys()):
        l,r=p.get(key,{}),q.get(key,{})
        times=lambda t:[s[0] for s in t.get("samples",[])]
        ok=bool(times(l)) and times(l)==times(r) and l.get("coverage")==r.get("coverage")=="complete"
        out["probes"].append(dict(spec=json.loads(key),comparable=ok,
                     before_min=l.get("minimum"),after_min=r.get("minimum"),
                     before_max=l.get("maximum"),after_max=r.get("maximum")))
    for kind in ("engagements","drives"):
        if kind in a or kind in b:
            out[kind]=_mechanisms(a,b,kind)
    def views(report):
        found={}
        for camera,shot in report.get("views",{}).items():
            for label,view in shot.get("focus",{}).items():
                found[_stable([camera,label,view["frame"]])]=view
        for camera,rows in _motion(report).get("visibility",{}).items():
            for v in rows:
                found[_stable([camera,"@motion",v["frame"]])]=v
        return found
    p,q=views(before),views(after)
    for key in sorted(p.keys() | q.keys()):
        u,v=p.get(key,{}),q.get(key,{})
        ok=bool(u) and bool(v) and u.get("projection") is not None and u.get("projection")==v.get("projection") and sorted(u["members"])==sorted(v["members"])
        out["visibility"][key]=dict(comparable=ok,before=u.get("visible"),after=v.get("visible"))
    if "local_review" in before or "local_review" in after:
        out["local_review"]=local_delta(before,after)
    return out


def main(args):
    if len(args)!=2:
        raise SystemExit("用法：python compare_reviews.py 修前.json 修后.json")
    docs=[json.loads(Path(f).read_text(encoding="utf-8-sig")) for f in args]
    print(json.dumps(compare(*docs),ensure_ascii=False,indent=2,allow_nan=False))


if __name__=="__main__":
    main(sys.argv[1:])
