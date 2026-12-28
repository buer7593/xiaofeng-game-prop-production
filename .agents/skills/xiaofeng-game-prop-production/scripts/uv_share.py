"""白模局部共用。仅接受指定的完整 UV 岛，保留物理岛与纹理占位两套索引。"""
from collections import Counter, defaultdict
import math
import numpy as np

from production_uv import area2d, index_regions, cuts, locked_changes, closest
from prop_atlas import cover, unwrap_groups, overlap_examples, small_gaps, mapping_stats
from uv_approval import label, require


def number(x, lo, hi):
    return type(x) in (int, float) and math.isfinite(x) and lo <= x <= hi


def slot_ids(data):
    owners = np.full(len(data["f"]), -1, dtype=int)
    slots = data.get("slot")
    names = {}
    for i, o in enumerate(data["meta"]["objects"]):
        first, count = o["first_triangle"], o["equivalent_triangles"]
        require(type(first) is int and type(count) is int and count > 0 and 0 <= first <= len(owners)-count,
                "对象分段不完整")
        ids = slice(first, first+count)
        require(np.all(owners[ids] == -1), "对象分段重复")
        owners[ids] = i
        records = {m["slot"]: m for m in o["materials"]}
        require(len(records) == len(o["materials"]) > 0, "对象材质槽信息不完整")
        if slots is None:
            require(len(records) == 1, "多槽旧快照需重新 capture")
        else:
            require(set(slots[ids].tolist()) == set(records), "面与材质槽对应关系不完整")
        for slot, m in records.items():
            base = m.get("base_color") or {}
            if base:
                require(base.get("uv") == o.get("uv"), "基础色采样层未核实或不等于本版渲染 UV")
            names[i, slot] = (m.get("name"), base.get("sha256"), base.get("colorspace"), base.get("uv"))
    require((owners >= 0).all(), "未归属的三角面")
    if slots is None:
        slots = np.array([data["meta"]["objects"][i]["materials"][0]["slot"] for i in owners])
    return owners, np.asarray(slots), names


def prepare(data, spec):
    allowed = {"atlas", "objects", "size", "gap_px", "margin_px", "groups", "regions", "weights", "front",
               "protect", "rotate", "repeat", "budget", "art_notes", "orientation"}
    require(isinstance(spec, dict) and not set(spec)-allowed and label(spec.get("atlas")),
            "需要明确目标 atlas，请核对计划字段")
    require(spec.get("front", "-Y") in ("+X", "-X", "+Y", "-Y"), "观察正面需指定水平坐标轴方向")
    if "art_notes" in spec:
        require(isinstance(spec["art_notes"], str) and spec["art_notes"].strip(),
                "原画说明需为非空文字")
    obs = data["meta"]["objects"]
    names = [o["object"] for o in obs]
    require(len(set(names)) == len(names) and isinstance(spec.get("objects"), list)
            and sorted(spec["objects"]) == sorted(names), "对象必须完整列出同一张图集的所有入选网格，不能重复")
    require("uv" in data and all(o["uv"] and o["render_uv"] == o["uv"] for o in obs),
            "仅操作确认的渲染 UV，缺失或通道不符")
    size = spec.get("size", 1024)
    gap, margin = spec.get("gap_px", 4), spec.get("margin_px", 2)
    require(type(size) is int and 32 <= size <= 4096 and number(margin, 0, size/3)
            and number(gap, 0, size/3), "检查方图 32–4096 像素及非负间距、边距")
    for k in ("rotate", "repeat"):
        require(type(spec.get(k, False)) is bool, "旋转、平铺标记只能为布尔值")
    budget = spec.get("budget", 1500)
    require(type(budget) is int and budget > 0, "请按实际交付范围给汇总面数参考线")
    owners, slots, materials = slot_ids(data)
    uv = data["uv"].astype(float, copy=True)
    require(np.abs(uv).max() <= 100, "UV 超出静态图集检查范围")
    require(np.min(np.abs(area2d(uv))) > 1e-14, "存在塌缩 UV，先处理对应面")
    isl = np.array(unwrap_groups(uv, data["f"]), int)
    groups = {int(i): np.flatnonzero(isl == i) for i in np.unique(isl)}
    shifts = {}
    for i, idx in groups.items():
        require(len(np.unique(slots[idx])) == 1, "一个 UV 岛跨材质槽，请先按实际采样关系核实")
        if spec.get("repeat"):
            v = uv[idx]
            offset = np.floor(v.mean(axis=(0, 1)))
            local = v - offset
            require(local.min() >= -1e-7 and local.max() <= 1+1e-7,
                    "连续跨格或平铺，不能对单个顶点按小数取模")
            uv[idx] = local
            if offset.any():
                shifts[str(i)] = offset.astype(int).tolist()
    require(isinstance(spec.get("regions", {}), dict), "regions 必须为命名面组")
    regions = index_regions(spec, data, isl)
    def region(key):
        require(label(key) and key in regions, f"缺少面组 {key}")
        ix = regions[key]
        chosen = {int(x) for x in isl[ix]}
        require(sum(len(groups[k]) for k in chosen) == len(ix), f"{key} 只选了岛的一部分，禁止切断原岛")
        return sorted(chosen)
    protected = set()
    for n in ("protect", "groups", "orientation"):
        require(isinstance(spec.get(n, []), list), f"{n} 需要列表")
    for name in spec.get("protect", []):
        protected.update(region(name))
    fixed = set(k for name in spec.get("orientation", []) for k in region(name))
    weights = {}
    require(isinstance(spec.get("weights", {}), dict), "weights 需要面组到线性权重的映射")
    for name, value in spec.get("weights", {}).items():
        require(number(value, .05, 20), "请检查纹素密度的正权重")
        for i in region(name):
            require(weights.setdefault(i, value) == value, "同一岛不能设置不同权重")
    return dict(uv=uv, isl=isl, islands=groups, shifts=shifts, owners=owners, slots=slots,
                materials=materials, size=size, margin=margin, gap=gap, regions=regions, region=region,
                protected=protected, fixed=fixed, weights=weights, budget=budget)


def border(uv):
    # 消掉共享的三角对角线。外轮廓和孔洞都需核实。
    edges = Counter()
    for t in uv.tolist():
        for a, b in zip(t, t[1:]+t[:1]):
            edges[tuple(sorted((tuple(a), tuple(b))))] += 1
    require(max(edges.values()) <= 2, "同一 UV 边被多次折叠")
    return np.array([e for e, count in edges.items() if count == 1], dtype=float).reshape(-1, 2, 2)


def contains_edges(src, dst, tol):
    """逐边双向覆盖，允许不同对角线及同一直线分段，拒绝只贴近几个端点的假对应。"""
    if not len(src) or not len(dst):
        return False
    for a, b in src:
        edge = b-a
        length = np.linalg.norm(edge)
        if length <= 1e-12:
            return False
        d = edge/length
        diff = dst-a
        near = np.max(np.abs(diff @ np.array([-d[1], d[0]])), axis=1) <= tol
        bounds = np.sort(diff[near] @ d, axis=1)
        end = 0.
        for x, y in bounds[np.argsort(bounds[:, 0])]:
            if x > end+tol:
                break
            end = max(end, y)
        if end < length-tol or end == 0:
            return False
    return True


def equivalent(a, b, size):
    """白模证据不要求先画贴图。几何边界通过后另测像素覆盖。"""
    pa, pb = a*size, b*size
    aa, ab = (float(np.abs(area2d(t)).sum()) for t in (pa, pb))
    require(min(aa, ab) > 0 and abs(aa-ab) <= max(.0001, max(aa, ab)*.001),
            "共用面积不符，先调模板或拆开")
    ea, eb = border(pa), border(pb)
    require(contains_edges(ea, eb, .01) and contains_edges(eb, ea, .01),
            "模板轮廓或孔洞不一致，不可整组豁免")
    return aa


ALIGN = {"shift": [[1, 0], [0, 1]], "mirror_u": [[-1, 0], [0, 1]],
              "mirror_v": [[1, 0], [0, -1]], "half": [[-1, 0], [0, -1]],
              "ccw": [[0, 1], [-1, 0]], "cw": [[0, -1], [1, 0]]}

def co_register(data, spec, state, *, align=False):
    """为完整岛建立一对一对应。只在打包时按明示方向作相似变换，检测不移动实际坐标。"""
    uv, isl, size = state["uv"], state["isl"], state["size"]
    regions, lookup, islands = state["regions"], state["region"], state["islands"]
    aliases, occupied, records, names = {}, set(), [], set()
    ids = np.full(len(uv), -1, int)
    members = np.full(len(uv), -1, int)
    rotate = ALIGN
    for num, g in enumerate(spec.get("groups", [])):
        require(isinstance(g, dict) and set(g) <= {"name", "members", "align", "reason"}
                and label(g.get("name")) and g["name"] not in names, "组名为空、重复或含未知选项")
        names.add(g["name"])
        keys = g.get("members")
        require(isinstance(keys, list) and len(keys) >= 2 and len(set(keys)) == len(keys), "须明确母件和跟随件")
        ops = g.get("align", {})
        require(isinstance(ops, dict) and set(ops) <= set(keys[1:]) and
                all(o in rotate for o in ops.values()), "仅跟随件可指定已知方向")
        master = lookup(keys[0])
        all_pos, slots, stats = set(), set(), []
        for nr, key in enumerate(keys):
            part = lookup(key)
            require(len(part) == len(master), f"{key} 岛数不同，请拆小共用区或先做对应模板")
            require(not occupied.intersection(part) and not state["protected"].intersection(part),
                    "复用面组选区冲突，或包含独占面")
            occupied.update(part)
            ix = regions[key]
            ids[ix] = num
            members[ix] = nr
            for k in part:
                row = islands[k][0]
                owner, slot = int(state["owners"][row]), int(state["slots"][row])
                # 不把两个都叫 0 的槽当成同一材质。无材质只认明示的同目标白模。
                bound = state["materials"][owner, slot]
                slots.add(("material", bound) if any(bound) else ("unbound", slot))
            require(len(slots) == 1, "组内源材质不同，请分别核对通道和目标图集")
            pos = tuple(sorted(map(tuple, np.unique(data["v"][data["f"][ix].ravel()], axis=0))))
            require(pos not in all_pos, "空间位置重合，请排除同位重面")
            all_pos.add(pos)
            if align and key in ops:
                target = uv[regions[keys[0]]].reshape(-1, 2)
                moving = uv[ix] @ np.array(rotate[ops[key]], float)
                raw = moving.reshape(-1, 2)
                ratio = np.ptp(target, axis=0).max() / np.ptp(raw, axis=0).max()
                uv[ix] = (moving-raw.min(0))*ratio+target.min(0)
            require(not overlap_examples(uv[ix], cap=1), f"{key} 内部折叠或存在未声明的多层")
            if nr:
                pending = set(master)
                for k in part:
                    lo = uv[islands[k]].min(axis=(0, 1))
                    hi = uv[islands[k]].max(axis=(0, 1))
                    choices = [m for m in pending if np.max(np.abs(
                        np.array([uv[islands[m]].min((0, 1))-lo, uv[islands[m]].max((0, 1))-hi])
                    ))*size <= .01]
                    require(len(choices) == 1, f"{key} 不是唯一匹配的完整占位，先统一朝向和模板")
                    m = choices[0]
                    equivalent(uv[islands[m]], uv[islands[k]], size)
                    pending.remove(m)
                    aliases[k] = m
            stats.append(dict(region=key, islands=len(part), triangles=len(ix),
                              uv_area=float(abs(area2d(uv[ix])).sum())))
        records.append(dict(name=g["name"], parts=stats, reason=g.get("reason", "")))
    roots = np.array([aliases.get(int(i), int(i)) for i in isl])
    for i in set(roots.tolist()):
        stack = {i} | {j for j, m in aliases.items() if m == i}
        values = {state["weights"][k] for k in stack if k in state["weights"]}
        require(len(values) <= 1, "同一套纹理的密度权重冲突")
        if stack & state["fixed"]:
            state["fixed"].update(stack)
    state.update(roots=roots, aliases=aliases, group_ids=ids, members=members, records=records)
    return state


def layout(data, spec):
    """所有独立占位同批排，配对成员使用同一变换。只产生新数组，不能据此直接绘制。"""
    from uv_layout import pack_units
    s = co_register(data, spec, prepare(data, spec), align=True)
    uv, roots = s["uv"], s["roots"]
    units = []
    for i, ix in s["islands"].items():
        if i in s["aliases"]:
            continue
        stack = {i} | {a for a, b in s["aliases"].items() if b == i}
        weights = {s["weights"][j] for j in stack if j in s["weights"]}
        units.append(dict(name=str(i), uv=uv[ix], weight=next(iter(weights), 1.),
                          rotate=spec.get("rotate", False) and not stack.intersection(s["fixed"])))
    packed = pack_units(units, s["size"], s["gap"], s["margin"])
    require(set(packed["transforms"]) == {u["name"] for u in units}, "未排入整个图集")
    result = np.empty_like(uv)
    for k, xf in packed["transforms"].items():
        ix = roots == int(k)
        result[ix] = uv[ix] @ np.asarray(xf["matrix"]) + np.asarray(xf["offset"])
    # 以宿主单精度结果验算。严格保留原有切边。
    result = result.astype("f4").astype(float)
    require(np.isfinite(result).all() and cuts(data) == cuts(dict(data, uv=result)), "排布改变真实切边")
    return result, packed


def occupancy(state):
    """每个物理岛单独测量。以同组占区并集计一次，检查多档共块和整岛漏采。"""
    n, uv = state["size"], state["uv"]
    level_sizes = [n, n//2, n//4]
    output = []
    by_root = defaultdict(list)
    for i in state["islands"]:
        by_root[state["aliases"].get(i, i)].append(i)
    for dim in level_sizes:
        layer = np.zeros((dim, dim), dtype=np.int32)
        union, missed, empty, spread, primary = 0, [], [], [], 0
        island_pixels = {}
        for ix, (root, ids) in enumerate(by_root.items(), 1):
            indices = np.concatenate([state["islands"][i] for i in ids])
            p = uv[indices]*dim
            start = np.clip(np.floor(p.min((0, 1))).astype(int), 0, dim)
            end = np.clip(np.ceil(p.max((0, 1))).astype(int), 0, dim)
            x, y = start
            w, h = end-start
            either = np.zeros((h, w), bool)
            both = np.ones_like(either)
            for i in ids:
                mask = np.zeros_like(either)
                for t in state["islands"][i]:
                    if not cover(mask, uv[t]*dim-start):
                        missed.append(int(t))
                if not mask.any():
                    empty.append(int(i))
                either |= mask
                both &= mask
            pixels = int(either.sum())
            if len(ids) > 1 and pixels:
                spread.append(dict(island=root, iou=float(both.sum()/pixels),
                                   different_pixels=pixels-int(both.sum())))
            view = layer[y:y+h, x:x+w]
            if np.any(view[either]):
                raise ValueError("不同占位在同一采样点重叠")
            view[either] = ix
            union += pixels
            if dim == n:
                if any(state["weights"].get(j, 1) > 1 for j in ids):
                    primary += pixels
                island_pixels[str(root)] = pixels
        # 连续两个缩图档。只统计混入多个独立占位的数据块，不当作已经串色。
        result = dict(size=dim, pixels=union, coverage=union/(dim*dim), empty_islands=empty,
                      missed_triangles=len(missed), examples=missed[:16], paired=spread)
        if dim == n:
            result.update(island_pixels=island_pixels, priority_pixels=primary)
            levels = []
            for block in (2, 4, 8):
                ht = (dim//block)*block
                v = layer[:ht, :ht].reshape(ht//block, block, ht//block, block)
                mx = v.max((1, 3))
                mn = np.where(v > 0, v, np.iinfo(np.int32).max).min((1, 3))
                levels.append(dict(block=block, mixed_blocks=int((mx > mn).sum())))
            result["mixing"] = levels
        output.append(result)
    return output


def direction_changes(data, spec, state, before):
    """未声明镜像不能靠边长不变过检。显式跟随件变换先作用于原始基准。"""
    transforms = {}
    for group in spec.get("groups", []):
        for name, action in group.get("align", {}).items():
            for i in state["region"](name):
                transforms[i] = action
    problems = []
    for i, ix in state["islands"].items():
        left = before["uv"][ix]
        if i in transforms:
            left = left @ np.asarray(ALIGN[transforms[i]], float)
        right = data["uv"][ix]
        old = (left-np.roll(left, 1, axis=1)).reshape(-1, 2)
        new = (right-np.roll(right, 1, axis=1)).reshape(-1, 2)
        pinned = i in state["fixed"] or not spec.get("rotate", False)
        choices = [old]
        if not pinned:
            quarter = old[:, ::-1]*np.array([-1., 1.])
            choices += [quarter, -old, -quarter]
        def matches(direction):
            t = (direction*new).sum()/max(1e-30, (direction**2).sum())
            return t > 0 and np.max(np.abs(direction*t-new))*state["size"] <= .01
        if (not any(matches(x) for x in choices) or
                np.any(area2d(left)*area2d(right) <= 0)):
            problems.append(int(i))
    return problems


def periodic_distance(px, roots, size, nearest):
    """相邻格的四个方向已包含另四个方向的对称比较。只核不同占位。"""
    from prop_atlas import edge_distances
    if nearest is None:
        return None
    lo, hi = px.min(1), px.max(1)
    for dx, dy in ((1, 0), (0, 1), (1, 1), (1, -1)):
        shift = np.array([dx, dy])*size
        low, high = lo+shift, hi+shift
        near = np.flatnonzero(((low < size+nearest["px"]) & (high > -nearest["px"])).all(1))
        for j in near:
            radius = nearest["px"]
            ids = np.flatnonzero(((lo < high[j]+radius) & (hi > low[j]-radius)).all(1)
                                 & (roots != roots[j]))
            if len(ids):
                dist = edge_distances(px[ids], px[j:j+1]+shift)
                k = int(dist.argmin())
                if dist[k] < radius:
                    nearest = dict(px=float(dist[k]), triangles=[int(ids[k]), int(j)], period=[dx, dy])
    return nearest


def evaluate(data, spec, before=None):
    """只读技术验证。返回问题和证据，不自动产生用户通过记录。"""
    s = co_register(data, spec, prepare(data, spec))
    uv, n, roots = s["uv"], s["size"], s["roots"]
    b, warnings = [], []
    require(uv.min() >= -1e-7 and uv.max() <= 1+1e-7, "整图有越界，不能送审")
    px = uv*n
    world = data["v"][data["f"]]
    a, c = world[:, 1]-world[:, 0], world[:, 2]-world[:, 0]
    require((np.linalg.norm(np.cross(a, c), axis=1) > 0).all(), "存在零面积几何")
    if before is not None:
        changes = locked_changes(before, data, "layout")
        require(not changes and cuts(before) == cuts(data), f"保护的模型、切边或通道发生变化 {changes}")
        require([o["object"] for o in before["meta"]["objects"]] == spec_objects(data), "网格归属改变")
        drift = direction_changes(data, spec, s, before)
        if drift:
            b.append(f"纹向、镜像或岛内边方向与约定不一致 {drift[:8]}")
    elif s["fixed"]:
        warnings.append("未提供原版，锁定纹向不能自动对照，应补 --before 核对或用原画人工确认")
    def approved_pair(i, j):
        return roots[i] == roots[j] and s["members"][i] != s["members"][j]
    pairs = overlap_examples(px, same_placement=approved_pair)
    require(not pairs, f"未声明重叠或岛内折叠，三角面示例 {pairs[:4]}")
    border_px = float(min(px.min(), n-px.max()))
    if border_px+.001 < s["margin"]:
        b.append("图集边距不足")
    nearest = closest(px, roots)
    gaps = small_gaps(px, roots, max(0., s["gap"]-.001))
    if spec.get("repeat"):
        nearest = periodic_distance(px, roots, n, nearest)
        if nearest and nearest["px"]+.001 < s["gap"] and "period" in nearest:
            gaps.append([*nearest["triangles"], nearest["px"]])
    if gaps:
        b.append("不同占位间距不足")
    measured = occupancy(s)
    if measured[0]["empty_islands"]:
        b.append("目标分辨率有整岛未采到")
    if any(p["iou"] < .995 and p["different_pixels"] > 2 for p in measured[0]["paired"]):
        b.append("目标分辨率下复用足迹差异过大")
    for level in measured:
        if level["missed_triangles"] or level["empty_islands"]:
            warnings.append(f'{level["size"]} 档漏采 {level["missed_triangles"]} 个三角面、'
                            f'{len(level["empty_islands"])} 个整岛，复查可见细节和远景')
    if any(a["mixed_blocks"] for a in measured[0]["mixing"]):
        warnings.append("缩图采样块可能混入其他占位，检查扩色与间距")
    rows = data["meta"]["objects"]
    if any(o["modifiers"] or o["shape_keys"] for o in rows):
        b.append("需要固定求值网格或另行核实变形与绑定")
    costs = [r["evaluated_triangles"] for r in rows]
    if None in costs or sum(costs) > s["budget"]:
        warnings.append("求值面数未确认或超过参考线，按对象、机位与用途复核")
    if s["shifts"]:
        warnings.append("以整格重复评估，须人工确认着色器、包裹模式与烘焙通道")
    if measured[0]["coverage"] < .8:
        warnings.append("常规家具整图可继续优化，不能牺牲留边、直纹和主视面强凑覆盖")
    if before is not None:
        from production_uv import island_shape_changes
        distortion = island_shape_changes(before, data, n, .01)
        if distortion["count"]:
            b.append("岛内形状改变，需单独复核调形，不得视为仅排布")
    else:
        distortion = None
    summary = dict(size=n, budget=s["budget"], triangles=len(data["f"]),
                   evaluated_triangles=None if None in costs else sum(costs),
                   objects=spec_objects(data), original_islands=len(s["islands"]),
                   nearest=nearest, art_notes=spec.get("art_notes", ""),
                   unique_islands=len(set(roots)), aliases=len(s["aliases"]),
                   groups=s["records"], shifts=s["shifts"], margin_px=border_px,
                   requested_gap_px=s["gap"], gap_violations=gaps, levels=measured,
                   surface=mapping_stats(px, world, weighted=True), shape_changes=distortion,
                   blockers=b, warnings=warnings, status="blocked" if b else "awaiting_user")
    return summary, s


def spec_objects(data):
    return [o["object"] for o in data["meta"]["objects"]]
