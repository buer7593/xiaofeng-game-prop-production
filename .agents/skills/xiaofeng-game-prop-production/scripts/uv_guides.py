"""以有序源面角标识核对条带。端头和宽度梯度只在特定形状上受约束。"""
import math
import numpy as np

from prop_tools import require


def loop_positions(data, size):
    ids = data["loop"].reshape(-1)
    unique, first, index = np.unique(ids, return_index=True, return_inverse=True)
    pts = data["uv"].reshape(-1, 2)*size
    require(np.array_equal(pts, pts[first][index.reshape(-1)]), "同一源面角有多种 UV")
    return dict(zip(unique.tolist(), pts[first]))


def line(points):
    delta = points[-1]-points[0]
    length = float(np.linalg.norm(delta))
    require(length > 1e-9, "检查线两个端点重合")
    axis = delta/length
    projected = (points-points[0])@axis
    deviation = float(np.max(np.abs((points-points[0])@[-axis[1], axis[0]])))
    return axis, deviation, bool(np.all(np.diff(projected) > 0))


def direction(pair, loops, groups):
    if "directions" not in pair:
        return None
    dirs = pair["directions"]
    require(isinstance(dirs, list) and len(dirs) == 2, "方向必须成对提供")
    axes = []
    for ids, group in zip(dirs, groups):
        require(len(ids) == 2 and all(type(i) is int and i in group for i in ids), "方向端点不在对应面组中")
        axes.append(line(np.array([loops[i] for i in ids]))[0])
    return math.degrees(math.acos(float(np.clip(axes[0]@axes[1], -1, 1))))


def check_guides(spec, loops):
    rows = {}
    for rule in spec.get("guides", []):
        require(isinstance(rule, dict) and set(rule) == {"name", "kind", "rails"}, "目标线字段错误")
        name, kind, rails = rule["name"], rule["kind"], rule["rails"]
        require(isinstance(name, str) and name and name not in rows, "目标线缺名或重名")
        require(kind in ("rect", "parallel", "taper", "rail", "spine"), "未知打直方式")
        counts = (1, 2) if kind == "spine" else (1,) if kind == "rail" else (2,)
        require(isinstance(rails, list) and len(rails) in counts, "检查边数量不符")
        points = []
        for ids in rails:
            require(isinstance(ids, list) and len(ids) >= 2 and len(ids) == len(set(ids)) and
                    all(type(i) is int and i in loops for i in ids), "检查线含无效面角")
            points.append(np.array([loops[i] for i in ids]))
        if kind == "spine" and len(points) == 2:
            require(len(points[0]) == len(points[1]), "中线两岸需逐截面对齐")
            points = [(points[0]+points[1])/2]
        measurements = [line(p) for p in points]
        deviation = max(m[1] for m in measurements)
        forward = all(m[2] for m in measurements)
        if len(points) == 2:
            axis = measurements[0][0]
            forward &= bool(measurements[1][0]@axis > 0)
            a, b = points
            # 长边按同一方向记录，不能把折返算成打直。
            if kind in ("parallel", "rect"):
                side = np.array([-axis[1], axis[0]])
                offset = (b-a[0])@side
                deviation = max(deviation, float(np.abs(offset-offset[0]).max()))
                forward &= bool(np.all(offset*offset[0] > 0))
            if kind == "rect":
                deviation = max(deviation, float(np.abs((b[[0, -1]]-a[[0, -1]])@axis).max()))
        rows[name] = dict(kind=kind, deviation_px=deviation, forward=forward,
                          interior_samples=sum(max(0, len(p)-2) for p in points))
    return rows


def quad_grid(data, triangles):
    """透过同面角重建始于一片四边面的格网。遇分叉、闭环、缺格或混合面就跳过。"""
    poly, loop, v, uv = (data[k] for k in ("poly", "loop", "f", "uv"))
    corners, aliases, pos = {}, {}, {}
    for t in triangles:
        face = corners.setdefault(int(poly[t]), {})
        for lid, vertex, xy in zip(loop[t], v[t], uv[t]):
            key = (int(vertex), *xy)
            anchor = aliases.setdefault(key, int(lid))
            face[int(lid)] = anchor
            pos[anchor] = data["v"][vertex]
    rows = [[row[l] for l in sorted(row)] for row in corners.values()]
    if any(len(row) != 4 or len(set(row)) != 4 for row in rows):
        return None
    edge = {(a, b): i for i, row in enumerate(rows) for a, b in zip(row, row[1:]+row[:1])}
    if len(edge) != 4*len(rows):
        return None
    grid, visited = {}, set()
    pending = [(0, rows[0][0], (0, 0), (1, 0))]
    while pending:
        i, origin, a, b = pending.pop()
        if i in visited:
            continue
        visited.add(i)
        index = rows[i].index(origin)
        ids = rows[i][index:]+rows[i][:index]
        dx, dy = a[1]-b[1], b[0]-a[0]
        for k, xy in zip(ids, (a, b, (b[0]+dx, b[1]+dy), (a[0]+dx, a[1]+dy))):
            if grid.setdefault(k, xy) != xy:
                return None
        for u, w in zip(ids, ids[1:]+ids[:1]):
            j = edge.get((w, u))
            if j is not None and j not in visited:
                pending.append((j, w, grid[w], grid[u]))
    if len(visited) != len(rows) or len(set(grid.values())) != len(grid):
        return None
    ij = np.asarray(list(grid.values()))
    ij -= ij.min(axis=0)
    shape = ij.max(axis=0)+1
    if shape.prod() != len(ij) or (shape-1).prod() != len(rows):
        return None
    a = np.empty(shape, dtype=int)
    a[ij[:, 0], ij[:, 1]] = list(grid)
    p = np.array([[pos[i] for i in row] for row in a])
    lengths = [np.linalg.norm(np.diff(p, axis=ax), axis=2).sum(axis=ax).mean() for ax in (0, 1)]
    if min(lengths) <= 0:
        return None
    return (np.rot90(a) if lengths[1] > lengths[0] else a), max(lengths)/min(lengths)


def _omit_terminal_faces(data, ids):
    """尝试识别仅一条 UV 共边相连的端面。仅去掉一圈，不能逐层蚕食条带。"""
    links = {}
    for t in ids:
        row = [(int(v), *uv) for v, uv in zip(data["f"][t], data["uv"][t])]
        for j in range(3):
            links.setdefault(tuple(sorted((row[j-1], row[j]))), set()).add(int(data["poly"][t]))
    count = {}
    for neighbours in links.values():
        if len(neighbours) > 2:
            return []
        if len(neighbours) == 2:
            for i in neighbours:
                count[i] = count.get(i, 0)+1
    return [t for t in ids if count.get(int(data["poly"][t]), 0) > 1]


def draft_guides(data, size, tolerance, min_aspect, trim_caps=False):
    """仅从旧版提取已有直线作为复查草案。不会按新版本的结果改写目标。"""
    from prop_atlas import unwrap_groups
    require("uv" in data and np.isfinite(tolerance) and tolerance >= 0 and
            1 <= min_aspect < float("inf") and 8 <= size <= 8192, "目标线参数或 UV 不完整")
    loops = loop_positions(data, size)
    groups = {}
    for i, group in enumerate(unwrap_groups(data["uv"], data["f"])):
        groups.setdefault(group, []).append(i)
    guides = []
    for ids in groups.values():
        fit = quad_grid(data, ids)
        trimmed = False
        if fit is None and trim_caps:
            core = _omit_terminal_faces(data, ids)
            if core and len(core) != len(ids):
                fit = quad_grid(data, core)
                trimmed = True
        if fit is None or fit[1] < min_aspect:
            continue
        grid = fit[0]
        if len(grid) < 3:
            continue
        rails = [grid[:, 0].tolist(), grid[:, -1].tolist()]
        middle = [grid[:, grid.shape[1]//2].tolist()] if grid.shape[1] % 2 else rails
        choices = [(k, rails) for k in ("rect", "parallel", "taper")]
        choices += [("rail", [r]) for r in rails]+[("spine", middle)]
        name = ("core_" if trimmed else "face_") + str(int(data["poly"][ids[0]]))
        for kind, sides in choices:
            guide = dict(name=name, kind=kind, rails=sides)
            try:
                info = check_guides({"guides": [guide]}, loops)[name]
            except ValueError:  # 收尖或投影重合，不能据此推定方向
                continue
            if info["forward"] and info["deviation_px"] <= tolerance:
                guides.append(guide)
                break
    require(guides, "没有符合条件的完整直条，请手工指定适合本件的目标")
    return {"guides": guides}
