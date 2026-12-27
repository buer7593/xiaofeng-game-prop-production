"""针对固定切分计算 UV 保护、配对和贴图回接证据。索引均从零开始。"""
from collections import defaultdict
from itertools import product
import math

import numpy as np

from prop_atlas import cover, mapping_stats, overlap_examples, unwrap_groups, neighbours, edge_distances
from prop_tools import require


def _align(ref, candidate, tolerance, normalize):
    """仅匹配位置，保留角点身份。不得用待核的 UV 值消除几何歧义。"""
    def frame(v):
        if not normalize:
            return v
        span = np.ptp(v, axis=0).max()
        require(span > 0, "包围盒退化")
        return (v - (v.min(0) + v.max(0)) / 2) / span

    a, b = frame(ref["v"]), frame(candidate["v"])
    # UV/法线引起的拆点可多对一。重叠整面、位置折叠、近邻歧义均单独拒绝。
    points, idx = np.unique(a, axis=0, return_inverse=True)
    idx = idx.reshape(-1)
    if tolerance == 0:
        table = {tuple(v): i for i, v in enumerate(points)}
        mapped = [table.get(tuple(v), -1) for v in b]
        require(-1 not in mapped, "有顶点坐标不一致")
    else:
        cells = defaultdict(list)

        def cell(v):
            return tuple(math.floor(float(x)/tolerance) for x in v)

        for i, v in enumerate(points):
            cells[cell(v)].append(i)
        mapped = []
        for v in b:
            key = cell(v)
            ids = [i for step in product((-1, 0, 1), repeat=3)
                   for i in cells.get(tuple(x+y for x, y in zip(key, step)), ())]
            good = [i for i in ids if np.linalg.norm(points[i]-v) <= tolerance]
            require(len(good) == 1, "位置超差或无法唯一匹配")
            mapped.append(good[0])
    require(len(set(mapped)) == len(points), "存在未覆盖的原始顶点")
    delta = np.linalg.norm(points[mapped] - b, axis=1)
    return idx[ref["f"]], np.asarray(mapped)[candidate["f"]], float(delta.max())


def compare_transfer(a, b, size, uv_tol, pos_tol, normalize):
    """跨文件逐角复核。只给出基础色可否直连的技术条件，不接管外部网格。"""
    require(all(math.isfinite(x) and x >= 0 for x in (pos_tol, uv_tol)), "容差须为非负有限数")
    result = dict(route="unverified", normalized=normalize, uv_tolerance=uv_tol,
                  position_tolerance=pos_tol, matched_triangles=0, issues=[])
    try:
        require("uv" in a and "uv" in b, "缺少完整 UV")
        require(len(a["f"]) == len(b["f"]), "三角形数量变化")
        x, y, dist = _align(a, b, pos_tol, normalize)
        result["max_position_error"] = dist
        mapping = {}
        for i, tri in enumerate(x):
            key = tuple(sorted(tri))
            require(len(set(key)) == 3 and key not in mapping, "源面退化或存在完全重合三角形")
            mapping[key] = i
        aligned = np.empty_like(a["uv"], dtype=float)
        flipped = []
        for j, tri in enumerate(y):
            i = mapping.pop(tuple(sorted(tri)), None)
            require(i is not None, "有增加、缺失、重复或切分不同的三角形")
            order = [list(tri).index(k) for k in x[i]]
            if (order[1]-order[0]) % 3 != 1:
                flipped.append(i)
            aligned[i] = b["uv"][j, order]
            result["matched_triangles"] += 1
        diff = np.abs(a["uv"] - aligned)
        err = diff.max(axis=2)
        bad = np.argwhere(err > uv_tol)
        result.update(corners=int(err.size), exact_corners=int(np.count_nonzero(err == 0)),
                      bad_corners=len(bad), bad_examples=bad[:15].tolist(), max_uv=float(err.max()),
                      max_px_at_size=float(err.max()*size), reversed_count=len(flipped), reversed=flipped[:15])
        require(not flipped, "面绕序改变")
        result["uv_equivalent"] = not len(bad)
        if len(bad):
            result["issues"].append("逐角 UV 超差，不能直接接回")
        require(all(not o["modifiers"] and not o["shape_keys"]
                    for d in (a, b) for o in d["meta"]["objects"]), "存在未求值的形变")
        # 单图集保守路径。多材质/多通道必须另核拆分与接线，不猜图集。
        sources = set()
        for obj in b["meta"]["objects"]:
            require(obj["materials"] and obj["uv"], "没有可核验的贴图绑定")
            for slot in obj["materials"]:
                img = slot["base_color"]
                require(img and img["uv"] == obj["uv"] and img["colorspace"] == "sRGB",
                        "基础色、颜色空间、所用 UV 或纹理变换未核实")
                sources.add(img["sha256"])
        require(len(sources) == 1, "涉及多张基础色，需分图集验收")
        result.update(route="reproject" if len(bad) else "direct_base_color_candidate",
                      base_color_sha256=sources.pop())
    except ValueError as exc:
        result["issues"].append(str(exc))
    return result


def cuts(snapshot):
    """比较实际的共享边端点对应关系，不能仅统计标注的缝数。"""
    seen = defaultdict(set)
    for tri, uv in zip(snapshot["f"].tolist(), snapshot["uv"].tolist()):
        for i in range(3):
            u, v = tri[i-1], tri[i]
            p, q = tuple(uv[i-1]), tuple(uv[i])
            if u > v:
                u, v, p, q = v, u, q, p
            seen[u, v].add((p, q))
    return {e for e, keys in seen.items() if len(keys) > 1}


def closest(tri, groups):
    """扫描的搜索半径从小到大，第一次命中后只保留距离上界内的候选。"""
    if np.unique(groups).size < 2:
        return None
    radius = 1.0
    extent = max(1.0, float(np.linalg.norm(np.ptp(tri.reshape(-1, 2), axis=0))))
    while radius < 4*extent:
        a, b = [], []
        for i, js in neighbours(tri, radius):
            js = js[groups[js] != groups[i]]
            a.extend([i]*len(js))
            b.extend(js.tolist())
        best = None
        for start in range(0, len(a), 8192):
            left, right = tri[a[start:start+8192]], tri[b[start:start+8192]]
            d = edge_distances(left, right)
            j = int(d.argmin())
            if d[j] <= radius and (best is None or d[j] < best["px"]):
                best = dict(px=float(d[j]), triangles=[a[start+j], b[start+j]])
        if best is not None:
            return best
        radius *= 2
    raise ValueError("无法计算有效岛间距")


def area2d(tri):
    x, y = tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0]
    return (x[:, 0]*y[:, 1]-x[:, 1]*y[:, 0])/2


def index_regions(spec, data, islands):
    regions = {}
    for name, rule in spec.get("regions", {}).items():
        require(isinstance(name, str) and name and isinstance(rule, dict) and len(rule) == 1,
                "每个面组只使用一种选择方式")
        key, values = next(iter(rule.items()))
        require(isinstance(values, list) and values and len(values) == len(set(values)), "选择集为空或重复")
        if key == "objects":
            ids = set(values)
            rows = [o for o in data["meta"]["objects"] if o["object"] in ids]
            require(len(rows) == len(ids), "对象名不匹配")
            result = np.concatenate([np.arange(r["first_triangle"], r["first_triangle"]+
                                                r["equivalent_triangles"]) for r in rows])
        else:
            require(key in ("faces", "seed_faces") and all(type(i) is int for i in values), "源面号错误")
            require(set(values) <= set(data["poly"].tolist()), "包含不存在的面")
            mask = np.isin(data["poly"], values)
            result = np.flatnonzero(np.isin(islands, islands[mask]) if key == "seed_faces" else mask)
        require(len(result), "空的面组")
        regions[name] = result
    return regions


def unique_faces(data, spec):
    """只排除已明确声明且同纹理、同 UV 三角集的完整对象副本。"""
    from prop_atlas import signature
    objects = data["meta"]["objects"]
    by_name = {o["object"]: o for o in objects}
    require(len(by_name) == len(objects), "对象名不唯一")
    selected = np.ones(len(data["f"]), dtype=bool)
    exact, intervals = defaultdict(list), {}
    for o in objects:
        start = o["first_triangle"]
        span = slice(start, start+o["equivalent_triangles"])
        intervals[o["object"]] = span
        sig = tuple(signature(data["uv"][span]))
        exact[sig].append(o["object"])
    matches = [group for group in exact.values() if len(group) > 1]
    declared = set()
    for group in spec.get("reuse", []):
        require(isinstance(group, list) and len(group) >= 2 and len(set(group)) == len(group)
                and not declared.intersection(group), "复用组至少两件且不可重复")
        require(any(set(group).issubset(g) for g in matches), "没有相同的 UV 三角集，不可豁免")
        textures = set()
        for name in group:
            obj = by_name[name]
            for slot in obj["materials"]:
                image = slot["base_color"]
                require(image and image["uv"] == obj["uv"], "复用图集的实际采样通道未核实")
                textures.add((image["sha256"], image["colorspace"]))
        require(len(textures) == 1, "复用成员的图集或颜色空间不一致")
        declared.update(group)
        for name in group[1:]:
            selected[intervals[name]] = False
    return np.flatnonzero(selected), matches



def validate_sampling(data, spec, missed):
    from prop_atlas import sampled_members
    names = {row["object"]: row for row in data["meta"]["objects"]}
    aliases = {name: group[0] for group in spec.get("reuse", []) for name in group[1:]}
    members, spans, textures = [], [], set()
    for name, row in names.items():
        source = names[aliases.get(name, name)]
        spans.append((source["first_triangle"], source["equivalent_triangles"]))
        members.append(dict(object=name))
        for slot in row["materials"]:
            img = slot["base_color"]
            if img is not None and img["uv"] == row["uv"]:
                textures.add((img["sha256"], img["colorspace"]))
    missing = sampled_members(members, spans, len(data["f"]), missed)
    return missing, len(textures)


def atlas_issues(report):
    problems = [k for k in ("overlap_examples", "out_of_range", "zero_uv", "unsampled_members")
                if report[k]]
    if report["bound_color_images"] > 1:
        problems.append("separate_color_atlases")
    return problems


def island_shape_changes(a, b, size, tolerance):
    """每岛按全部三角边拟合单一比例。刚性旋转、平移、统一缩放不改变边长比例。"""
    groups = np.asarray(unwrap_groups(a["uv"], a["f"]))
    old, new = [np.linalg.norm((s["uv"]-np.roll(s["uv"],1,axis=1))*size, axis=2) for s in (a,b)]
    weight = np.bincount(groups, weights=(old*old).sum(1))
    dot = np.bincount(groups, weights=(old*new).sum(1))
    scale = np.divide(dot,weight,out=np.zeros_like(dot),where=weight>0)
    delta = np.abs(old*scale[groups,None]-new).max(1)
    hot = np.flatnonzero(delta>tolerance)
    examples = sorted(hot.tolist(), key=lambda t:-delta[t])[:12]
    return dict(tolerance_px=tolerance, count=len(np.unique(groups[hot])),
                max_residual_px=float(delta.max()),
                worst_faces=[int(a["poly"][i]) for i in examples])


def lost_bindings(x, y):
    """贴图重烘可以换图。先前确认的基础色接线、颜色空间与采样层仍需可核实。"""
    slots = {slot["slot"]:slot["base_color"] for slot in y["materials"]}
    for previous in x["materials"]:
        source = previous["base_color"]
        if not source or not source["uv"]:
            continue
        now = slots.get(previous["slot"])
        if (not now or now["uv"] != source["uv"] or now["colorspace"] != source["colorspace"]):
            return True
    return False

def atlas(data, size, spec):
    from uv_guides import loop_positions, check_guides, direction
    require("uv" in data, "缺少完整 UV，请按图集或单个对象抓取")
    uv, poly = data["uv"], data["poly"]
    require(np.abs(uv).max() <= 100, "UV 超出单图集检查范围")
    unique, candidates = unique_faces(data, spec)
    tri = uv * size
    world = data["v"][data["f"]]
    surface = np.linalg.norm(np.cross(world[:, 1]-world[:, 0], world[:, 2]-world[:, 0]), axis=1)/2
    signed = area2d(tri)
    valid = (surface > 5e-13) & (abs(signed) > 1e-12)
    islands = np.asarray(unwrap_groups(uv, data["f"]))
    overlaps = [[int(unique[i]), int(unique[j])] for i, j in overlap_examples(tri[unique])]
    mask = np.zeros((size, size), dtype=bool)
    missing = [i for i in unique if not cover(mask, tri[i])]
    unsampled, color_images = validate_sampling(data, spec, missing)
    closest_pair = None if overlaps else closest(tri[unique], islands[unique])
    if closest_pair is not None:
        closest_pair["triangles"] = unique[closest_pair["triangles"]].tolist()
    regions = index_regions(spec, data, islands)
    for ids in regions.values():
        require(np.isin(ids, unique).all(), "面组选中复用副本，请选择其母件")
    loops = loop_positions(data, size)

    def features(ids):
        part_area = float(surface[ids].sum())
        uv_area = float(abs(signed[ids]).sum())
        return dict(triangles=len(ids), surface=part_area,
                    density=math.sqrt(uv_area/part_area) if part_area else None,
                    area_pct=100*uv_area/(size*size), islands=len(set(islands[ids])))

    groups = {k: features(v) for k, v in regions.items()}
    for name, group in regions.items():
        measured = group[valid[group]]
        if len(measured):
            stats = mapping_stats(tri[measured], world[measured], weighted=True)
            groups[name]["surface_weighted"] = stats["surface_weighted"]
            groups[name]["worst_face"] = int(poly[measured[stats["worst_triangle"]]])
    pairs = []
    for pair in spec.get("pairs", []):
        require(isinstance(pair, dict) and {"left", "right"} <= set(pair) <=
                {"left", "right", "directions", "protect_gap"}, "配对字段错误")
        require(type(pair.get("protect_gap", False)) is bool, "protect_gap 需为布尔值")
        a, b = pair["left"], pair["right"]
        require(a in groups and b in groups and a != b, "配对面组错误")
        x, y = regions[a], regions[b]
        require(not np.intersect1d(islands[x], islands[y]).size, "配对面组必须位于不同岛")
        ga, gb = groups[a], groups[b]
        require(ga["density"] and gb["density"], "退化面组不能比较密度")
        axes = direction(pair, loops, (set(data["loop"][x].flat), set(data["loop"][y].flat)))
        merged = np.concatenate((x, y))
        match = None if overlaps else closest(tri[merged], np.arange(len(merged)) >= len(x))
        pairs.append(dict(left=a, right=b, density_difference_pct=100*abs(ga["density"]/gb["density"]-1),
                          direction_deg=axes, gap_px=match["px"] if match else None))
    quality = {}
    if valid.any():
        ids = np.flatnonzero(valid)
        quality = mapping_stats(tri[valid], world[valid], weighted=True)
        quality["worst_triangle"] = int(ids[quality["worst_triangle"]])
    return dict(unsampled_members=unsampled, bound_color_images=color_images,
                size=size, islands=len(set(islands[unique])), cut_count=len(cuts(data)),
                identical_sets=candidates, declared_reuse=spec.get("reuse", []), unique_triangles=len(unique),
                coverage_pct=float(mask.mean()*100), min_gap=closest_pair,
                edge_margin_px=float(min(tri.min(), size-tri.max())), missed=len(missing),
                missed_faces=np.unique(poly[missing]).tolist()[:20],
                overlap_examples=overlaps, out_of_range=int(np.any((uv < 0) | (uv > 1), (1, 2)).sum()),
                zero_uv=int(np.sum(abs(signed) <= 1e-12)), zero_world=int(np.sum(surface <= 5e-13)),
                negative_uv=int((signed < 0).sum()), valid_shape=quality, regions=groups,
                pairs=pairs, guides=check_guides(spec, loops))


def locked_changes(a, b, mode):
    changes = []
    for key in ("v", "f", "poly", "loop", "edges", "normals"):
        if not np.array_equal(a[key], b[key]):
            changes.append(key)
    if not np.array_equal(a["flags"][:, 1], b["flags"][:, 1]):
        changes.append("sharp")
    if mode != "unwrap" and not np.array_equal(a["flags"][:, 0], b["flags"][:, 0]):
        changes.append("marked_seams")
    left, right = (d["meta"]["objects"] for d in (a, b))
    if len(left) != len(right):
        changes.append("object_count")
    for i, (x, y) in enumerate(zip(left, right)):
        for key in ("uv", "render_uv", "uv_layers", "evaluated_triangles"):
            if x[key] != y[key]:
                changes.append(f"{i}.{key}")
        for key in x["locked"].keys() | y["locked"].keys():
            if x["locked"].get(key) != y["locked"].get(key):
                changes.append(f"{i}.{key}")
        if lost_bindings(x, y):
            changes.append(f"{i}.base_color_binding")
        if x["modifiers"] or x["shape_keys"] or y["modifiers"] or y["shape_keys"]:
            changes.append(f"{i}.deformation_not_verified")
    return sorted(changes)


def compare_uv(a, b, mode, size, spec, uv_tol, guide_tol, shape_tol=.01):
    require(mode in ("paint", "unwrap", "layout", "refine"), "未知返修范围")
    require("uv" in a and "uv" in b, "两个快照都需要完整 UV")
    issues = locked_changes(a, b, mode)
    output = dict(issues=issues, protection=mode)
    if "marked_seams" in issues:
        marks = [{tuple(sorted(int(i) for i in edge)) for edge in d["edges"][d["flags"][:, 0]]}
                 for d in (a, b)]
        output.update(added_marks=sorted(marks[1]-marks[0]), removed_marks=sorted(marks[0]-marks[1]))
    if any(issue not in ("marked_seams", "sharp", "normals") for issue in issues):
        return output  # 面角序号可能已经失效，不在新模型上套用旧映射。
    ca, cb = cuts(a), cuts(b)
    output.update(added_cuts=sorted(cb-ca), removed_cuts=sorted(ca-cb))
    if mode != "unwrap" and ca != cb:
        issues.append("cut_edges")
    if mode == "paint":
        error = np.abs(b["uv"]-a["uv"]).max(axis=2)
        failed = np.argwhere(error > uv_tol)
        output.update(max_uv=float(error.max()), bad_corners=len(failed), examples=failed[:20].tolist())
        if len(failed):
            issues.append("corner_uv")
        return output
    before = atlas(a, size, spec)
    after = atlas(b, size, spec)
    output.update(before=before, after=after)
    issues.extend(atlas_issues(after))
    if mode in ("layout", "refine"):
        if ca == cb:
            changes = island_shape_changes(a, b, size, shape_tol)
            output["shape_changes"] = changes
            if mode == "layout" and changes["count"]:
                issues.append("island_shape")
        if after["edge_margin_px"]+1e-5 < before["edge_margin_px"]:
            issues.append("edge_margin")
        reduced = []
        for rule, x, y in zip(spec.get("pairs", []), before["pairs"], after["pairs"]):
            if x["gap_px"] is not None and (y["gap_px"] is None or y["gap_px"]+1e-5 < x["gap_px"]):
                reduced.append([x["left"], x["right"]])
                if rule.get("protect_gap", mode == "layout"):
                    issues.append("pair_gap:"+x["left"]+"/"+x["right"])
        output["closer_pairs"] = reduced
        if before["overlap_examples"]:
            issues.append("baseline_overlap")
        if before["min_gap"] and (not after["min_gap"] or
                after["min_gap"]["px"] + 1e-5 < before["min_gap"]["px"]):
            issues.append("min_gap")
        if np.any(np.sign(area2d(a["uv"])) != np.sign(area2d(b["uv"]))):
            issues.append("flipped")
    for name, now in after["guides"].items():
        earlier = before["guides"][name]
        failed = not now["forward"] or now["deviation_px"] > guide_tol
        if failed:
            issues.append("guide:" + name)
        if mode in ("layout", "refine") and earlier["forward"] and earlier["deviation_px"] <= guide_tol and failed:
            output.setdefault("lost_guides", []).append(name)
    output["guide_scope"] = "explicit" if after["guides"] else "not_requested"
    return output
