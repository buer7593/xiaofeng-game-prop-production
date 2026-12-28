"""按需检查静态生产副本。后台抓取快照，其余命令只读离线数据。"""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np

from prop_binding import unique
from prop_tools import backend, backend_root, digest, require


def capture(args):
    source = args.source.resolve(strict=True)
    out = args.out.absolute()
    require(source.is_file() and source.suffix.lower() in {".blend", ".fbx", ".glb"}, "输入格式错误")
    require(out.suffix.lower() == ".npz" and not out.is_symlink() and not out.exists(), "快照请用新 .npz")
    out.parent.mkdir(parents=True, exist_ok=True)
    root = backend_root(args.toolbox)
    before = digest(source)
    backend(args.blender, root, Path(__file__).resolve().parent / "tasks", "prop_snapshot",
            dict(source=str(source), out=str(out), objects=args.object, uv_layer=args.uv_layer,
                 cameras=args.camera, views=args.view, grid=args.grid))
    snap = load_snapshot(out)
    require(before == digest(source) == snap["meta"]["source_sha256"], "输入或快照不一致")
    print(out, len(snap["f"]), "triangles", len(snap["meta"]["objects"]), "meshes")


def load_snapshot(path):
    with np.load(path, allow_pickle=False) as data:
        d = {key: data[key] for key in data.files}
    meta = json.loads(str(d.pop("metadata")), object_pairs_hook=unique)
    require(meta["schema"] == 1 and meta["scope"] == "static_source_mesh" and meta["objects"],
            "需要由 capture 生成的源网格快照")
    d["meta"] = meta
    n, t = len(d["v"]), len(d["f"])
    shapes = dict(v=(n, 3), f=(t, 3), poly=(t,), loop=(t, 3), normals=(t, 3, 3),
                  edges=(len(d["edges"]), 2), flags=(len(d["edges"]), 2))
    if "slot" in d:
        require(d["slot"].dtype.kind in "iu" and d["slot"].size and d["slot"].min() >= 0, "材质槽无效")
        shapes["slot"] = (t,)
    if "uv" in d:
        shapes["uv"] = (t, 3, 2)
    for k, shape in shapes.items():
        require(d[k].shape == shape and np.isfinite(d[k]).all(), f"异常快照字段 {k}")
    for k in ("f", "edges", "poly", "loop"):
        require(d[k].dtype.kind in "iu" and d[k].size and d[k].min() >= 0, f"索引无效 {k}")
    require(max(d["f"].max(), d["edges"].max()) < n and t == sum(
        r["equivalent_triangles"] for r in meta["objects"]), "顶点索引或分件总数异常")
    return d


def add_capture(commands):
    c = commands.add_parser("capture", help="后台只读打开 .blend、.fbx 或自包含 .glb")
    c.add_argument("source", type=Path)
    c.add_argument("out", type=Path)
    c.add_argument("--object", action="append", default=[], help="指定网格对象，可多次提供")
    c.add_argument("--uv-layer", help="默认取渲染 UV")
    c.add_argument("--camera", action="append", default=[], help="采样已保存的场景相机，可重复")
    c.add_argument("--view", nargs=2, type=float, action="append", default=[], metavar=("AZ", "EL"),
                   help="采样静态正交视角，方位角与仰角用度，可重复")
    c.add_argument("--grid", nargs=2, type=int, default=[160, 160], help="每个采样视角的宽和高")
    c.add_argument("--toolbox", type=Path, required=True, help="可信的 Blender 后台底座或工具箱根")
    c.add_argument("--blender", default="C:/Program Files/Blender Foundation/Blender 5.3/blender.exe")

def profile(data):
    rows = data["meta"]["objects"]
    v, f, poly = data["v"], data["f"], data["poly"]
    tri = v[f]
    sides = np.cross(tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0])
    twice = np.linalg.norm(sides, axis=1)
    zero = np.flatnonzero(twice == 0)
    # 局部面积相对最长边平方，统一缩放后诊断不变。与真正的零面积分报。
    longest_sq = ((tri-np.roll(tri, 1, axis=1))**2).sum(2).max(1)
    thin = np.flatnonzero((twice > 0) & (twice <= 1e-12*longest_sq))
    split = None
    if "uv" in data:
        split = len(np.unique(np.column_stack((f.ravel(), data["normals"].reshape(-1,3),
                                              data["uv"].reshape(-1,2))), axis=0))
    ordered = np.sort(f, axis=1)
    counts = Counter(tuple(row) for row in ordered.tolist())
    edges = Counter(tuple(sorted((a[i-1], a[i]))) for a in f.tolist() for i in range(3))
    costs = [o["evaluated_triangles"] for o in rows]
    return dict(source_sha256=data["meta"]["source_sha256"], vertices=len(v), triangles=len(f),
                evaluated_triangles=None if None in costs else sum(costs), objects=len(rows),
                face_types={k: sum(row[k] for row in rows) for k in ("quads", "triangles", "ngons")},
                bbox=[v.min(0).tolist(), v.max(0).tolist()],
                boundary_edges=sum(n == 1 for n in edges.values()),
                nonmanifold_edges_over_two=sum(n > 2 for n in edges.values()),
                repeated_index_faces=sum(n-1 for n in counts.values()), collapsed_triangles=len(zero),
                collapsed_examples=np.unique(poly[zero]).tolist()[:20], near_collapsed=len(thin),
                near_collapsed_examples=np.unique(poly[thin]).tolist()[:20],
                position_index_uv_normal_records=split,
                parts=[{k: v for k, v in r.items() if k != "locked"} for r in rows])


def section(data, rule):
    """同一世界平面截取三角形。以共享拓扑边连通，不焊接相邻零件。"""
    require(isinstance(rule, dict) and set(rule) == {"name", "axis", "at"} and
            rule["axis"] in ("X", "Y", "Z") and type(rule["at"]) in (float, int) and
            np.isfinite(rule["at"]), "截面需要 name、axis、at")
    axis = "XYZ".index(rule["axis"])
    v, f = data["v"], data["f"]
    dist = v[:, axis] - rule["at"]
    signs = dist[f] < 0
    ids = np.flatnonzero(signs.any(1) & ~signs.all(1))
    root, points = {}, {}

    def find(i):
        while root[i] != i:
            root[i] = root[root[i]]
            i = root[i]
        return i

    for t in f[ids]:
        line = []
        for j in range(3):
            a, b = sorted((int(t[j-1]), int(t[j])))
            if (dist[a] < 0) == (dist[b] < 0):
                continue
            key = (a, a) if not dist[a] else (b, b) if not dist[b] else (a, b)
            root.setdefault(key, key)
            points[key] = v[a]+(v[b]-v[a])*(dist[a]/(dist[a]-dist[b]))
            line.append(key)
        root[find(line[0])] = find(line[1])
    components = {}
    for key, p in points.items():
        components.setdefault(find(key), []).append(p)
    bounds = [[np.min(ps, 0).tolist(), np.max(ps, 0).tolist()]
              for ps in components.values() if len(ps) > 1]
    return dict(axis=rule["axis"], at=rule["at"], segments_groups=len(bounds),
                bounds=sorted(bounds), touches_vertex=bool((dist == 0).any()))


def read_spec(path):
    if not path:
        return {}
    spec = json.loads(path.read_text(encoding="utf-8-sig"), object_pairs_hook=unique)
    require(isinstance(spec, dict) and set(spec) <= {"regions", "pairs", "guides", "sections", "reuse"},
            "检查计划只支持 regions / pairs / guides / sections / reuse")
    for k, v in spec.items():
        require(isinstance(v, dict if k == "regions" else list) and v, f"检查计划 {k} 类型错误或为空")
    return spec


def analyse(args):
    from production_uv import atlas, atlas_issues, compare_transfer, compare_uv
    require(8 <= args.size <= 8192, "检查图幅应在 8–8192 之间")
    require(args.budget is None or args.budget > 0, "预算必须为正整数")
    require(not args.out.exists() and not args.out.is_symlink(), "请指定新报告路径")
    spec = read_spec(args.spec)
    files = [args.input] if args.command == "inspect" else [args.before, args.after]
    mode = args.mode if len(files) > 1 else "inspect"
    need_atlas = mode in ("layout", "refine", "unwrap") or (mode == "inspect" and args.atlas)
    require(need_atlas or not ({"pairs", "regions", "guides", "reuse"} & spec.keys()), "此模式不检查排布，请改用 inspect --atlas 或 layout / refine / unwrap")
    if len(files) > 1:
        for key in ("guide_tol", "shape_tol", "uv_tol", "position_tol"):
            val = getattr(args, key)
            require(np.isfinite(val) and val >= 0, "容差须为有限非负数")
        require(mode == "transfer" or not (args.normalize or args.position_tol), "位置匹配参数仅用于 transfer")
        require(mode in ("paint", "transfer") or args.uv_tol == 0, "仅 paint 和 transfer 使用 --uv-tol")
    arrays = [load_snapshot(p) for p in files]
    reports = []
    for data in arrays:
        report = profile(data)
        sections = {}
        for row in spec.get("sections", []):
            result = section(data, row)
            label = row["name"]
            require(isinstance(label, str) and label and label not in sections, "截面名称错误或重复")
            sections[label] = result
        report["sections"] = sections
        reports.append(report)
    output = dict(mode=mode, scope="offline_static", size=args.size, budget=args.budget,
                  snapshots=[digest(path) for path in files], issues=[], current=reports[-1])
    if args.spec:
        output["spec_sha256"] = digest(args.spec)
    if args.budget is not None:
        evaluated = reports[-1]["evaluated_triangles"]
        if evaluated is None:
            output["issues"].append("budget_unverified")
        elif evaluated > args.budget:
            output["issues"].append("budget_exceeded")
    if len(reports) == 2:
        output["baseline"] = reports[0]
        output["change_in_triangles"] = reports[1]["triangles"]-reports[0]["triangles"]
        if mode == "transfer":
            detail = compare_transfer(*arrays, args.size, args.uv_tol, args.position_tol, args.normalize)
        elif mode == "reduce":
            detail = dict(issues=[], note="compare sections, source wireframe and contact areas manually")
            target = reports[1]
            if target["collapsed_triangles"] or target["near_collapsed"]:
                detail["issues"].append("degenerate_or_near")
            detail["section_changes"] = [k for k, record in reports[0]["sections"].items()
                                         if target["sections"][k]["segments_groups"] != record["segments_groups"]]
        else:
            detail = compare_uv(*arrays, mode, args.size, spec, args.uv_tol, args.guide_tol, args.shape_tol)
            detail.update(uv_tolerance=args.uv_tol, guide_tolerance_px=args.guide_tol)
        output["comparison"] = detail
        output["issues"].extend(detail["issues"])
    elif need_atlas:
        output["atlas"] = atlas(arrays[0], args.size, spec)
        output["issues"].extend(atlas_issues(output["atlas"]))
    output["status"] = "review" if output["issues"] else "measured"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf8") as stream:
        json.dump(output, stream, ensure_ascii=False, allow_nan=False, indent=2)
    print(args.out, mode, output["status"], reports[-1]["triangles"], "triangles",
          "issues:", len(output["issues"]))
    return 2 if output["issues"] else 0


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(required=True, dest="command")
    add_capture(commands)
    from uv_reuse import add_commands
    add_commands(commands)
    draft = commands.add_parser("guides", help="从已确认的旧版提取直条目标草案，供人工取舍")
    draft.add_argument("input", type=Path)
    draft.add_argument("out", type=Path)
    draft.add_argument("--size", type=int, default=2048)
    draft.add_argument("--guide-tol", type=float, default=0.01)
    draft.add_argument("--trim-caps", action="store_true", help="格网缺角时试去单边连接的端面，仅保留主体目标")
    draft.add_argument("--min-aspect", type=float, default=1.5)
    one = commands.add_parser("inspect", help="仅测量本件，另按需提供 --budget 或 --atlas")
    one.add_argument("input", type=Path)
    one.add_argument("--atlas", action="store_true")
    two = commands.add_parser("compare", help="按约定比较，保留问题报告")
    two.add_argument("before", type=Path)
    two.add_argument("after", type=Path)
    two.add_argument("--mode", required=True, choices=["reduce", "paint", "layout", "refine", "unwrap", "transfer"])
    two.add_argument("--shape-tol", type=float, default=0.01, help="同岛等比缩放后允许的边长残差，检查像素")
    two.add_argument("--guide-tol", type=float, default=0.01, help="目标线最大偏离（检查像素）")
    two.add_argument("--uv-tol", type=float, default=0., help="逐角单轴 UV 绝对容差")
    two.add_argument("--position-tol", type=float, default=0., help="回传匹配的位置容差")
    two.add_argument("--normalize", action="store_true", help="仅回传匹配，允许整体等比缩放和平移")
    for sub in (one, two):
        sub.add_argument("out", type=Path)
        sub.add_argument("--budget", type=int, help="仅限明确给定的目标版三角面上限")
        sub.add_argument("--size", type=int, default=2048, help="方形图集的检查尺度")
        sub.add_argument("--spec", type=Path, help="仅指定要测的截面、面组、成对部位或打直目标")
    args = p.parse_args(argv)
    if hasattr(args, "reuse_action"):
        return args.reuse_action(args)
    if args.command == "guides":
        from uv_guides import draft_guides
        spec = draft_guides(load_snapshot(args.input), args.size, args.guide_tol, args.min_aspect, args.trim_caps)
        with args.out.open("x", encoding="utf8") as stream:
            json.dump(spec, stream, ensure_ascii=False, indent=2)
        print("候选直条", len(spec["guides"]), "请核对原版及保护范围", args.out)
        return 0
    return capture(args) if args.command == "capture" else analyse(args)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, KeyError, OSError, TypeError, IndexError, OverflowError) as exc:
        sys.exit(f"检查未完成：{exc}")
