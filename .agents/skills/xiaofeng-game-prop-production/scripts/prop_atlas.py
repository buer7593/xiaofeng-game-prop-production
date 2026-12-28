"""按指定贴图和 UV 通道检查多个分件。只依赖 Blender 已带的 NumPy。"""
import math
import numpy as np


def neighbours(uv, reach=0.0):
    lo, hi = uv.min(1), uv.max(1)
    order = lo[:, 0].argsort()
    starts = lo[order, 0]
    for k, i in enumerate(order):
        ids = order[k + 1:starts.searchsorted(hi[i, 0] + reach)]
        ids = ids[(lo[ids, 1] < hi[i, 1] + reach) & (hi[ids, 1] > lo[i, 1] - reach)]
        if len(ids):
            yield int(i), ids


def overlap_examples(uv, cap=16, *, same_placement=None):
    """沿用原 FBX 审计的分离轴判断。共边、共点不算有面积交叠。"""
    if not len(uv):
        return []
    pairs = []
    for i, ids in neighbours(uv):
        p = np.concatenate((np.broadcast_to(uv[i], (len(ids), 3, 2)), uv[ids]), axis=1)
        # 每条分离轴以自己的边端点为原点。共享端点的投影严格为零，
        # 避免矩阵乘加误把同一四边面的两片三角形判成微叠，不放宽容差。
        edge = p[:, [1, 2, 0, 4, 5, 3]] - p
        offset = p[:, None, :, :] - p[:, :, None, :]
        side = offset[..., 1]*edge[:, :, 0, None] - offset[..., 0]*edge[:, :, 1, None]
        a, b = side[:, :, :3], side[:, :, 3:]
        hit = ((a.max(2) > b.min(2)) & (b.max(2) > a.min(2))).all(1)
        for j in ids[hit]:
            if same_placement is not None and same_placement(i, j):
                continue
            pairs.append([i, int(j)])
            if len(pairs) == cap:
                return pairs
    return pairs


def _near(a, b):
    edge = np.roll(b, -1, axis=1) - b
    diff = a[:, :, None, :] - b[:, None, :, :]
    seg = edge[:, None, :, :]
    t = (diff * seg).sum(-1) / np.maximum((seg * seg).sum(-1), 1e-30)
    offset = diff - np.clip(t, 0, 1)[..., None] * seg
    return np.sqrt((offset * offset).sum(-1).min(axis=(1, 2)))


def edge_distances(a, b):
    """无交叠三角形之间的双向顶点到边距离，支持成批比较。"""
    return np.minimum(_near(a, b), _near(b, a))


def small_gaps(px, islands, limit, cap=16):
    """无交叠时，三角形最短距是其中一方顶点到另一方边的距离。"""
    if not limit:
        return []
    bad = []
    for i, ids in neighbours(px, limit):
        ids = ids[islands[ids] != islands[i]]
        if not len(ids):
            continue
        a, b = px[i:i+1], px[ids]
        ds = edge_distances(a, b)
        for k in np.flatnonzero(ds + 1e-7 < limit):
            bad.append((i, int(ids[k]), float(ds[k])))
            if len(bad) == cap:
                return bad
    return bad


def cover(mask, tri):
    """以像素中心的水平扫描线求并集。半开边界避免把共享对角线统计成裂缝。"""
    height, width = mask.shape
    y0 = max(0, math.ceil(min(tri[:, 1]) - .5))
    y1 = min(height, math.ceil(max(tri[:, 1]) - .5))
    if y1 <= y0:
        return False
    y = np.arange(y0, y1) + .5
    lo, hi = np.full(len(y), np.inf), np.full(len(y), -np.inf)
    for k in range(3):
        x1, a = tri[k-1]
        x2, b = tri[k]
        if a == b:
            continue
        live = (y >= min(a, b)) & (y < max(a, b))
        x = x1 + (y[live] - a) * (x2 - x1) / (b - a)
        lo[live] = np.minimum(lo[live], x)
        hi[live] = np.maximum(hi[live], x)
    start = np.ceil(np.clip(lo - .5, 0, width)).astype(int)
    end = np.ceil(np.clip(hi - .5, 0, width)).astype(int)
    for row in np.flatnonzero(end > start):
        mask[y0 + row, start[row]:end[row]] = True
    return bool((end > start).any())


def unwrap_groups(tri, indices):
    """只有同一拓扑边且两个端点 UV 都相等，才连接成同一岛。"""
    parent = list(range(len(tri)))
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    seen = {}
    for i, coords in enumerate(tri):
        keys = [(int(idx), *xy) for idx, xy in zip(indices[i], coords)]
        for k in range(3):
            pair = tuple(sorted((keys[k-1], keys[k])))
            parent[find(i)] = find(seen.setdefault(pair, i))
    return [find(i) for i in range(len(tri))]


def mapping_stats(px, world, *, weighted=False):
    # 切平面中的两条边建立局部坐标，给出按源文件世界单位计的密度与形变。
    e, f = (world[:, k] - world[:, 0] for k in (1, 2))
    twice = np.linalg.norm(np.cross(e, f), axis=1)
    if np.any(twice <= 1e-12):
        raise ValueError("世界面退化，无法计算纹素密度")
    le = np.linalg.norm(e, axis=1)
    basis = np.zeros((len(e), 2, 2))
    basis[:, 0, 0] = le
    basis[:, 1, 0] = (e * f).sum(1) / le
    basis[:, 1, 1] = twice / le
    offsets = px[:, 1:] - px[:, :1]
    values = np.linalg.svd(np.linalg.solve(basis, offsets), compute_uv=False)
    ratio = values[:, 0] / np.maximum(values[:, 1], 1e-12)
    density = np.sqrt(np.abs(np.linalg.det(offsets)) / twice)
    stats = dict(density_px_per_unit_median=float(np.median(density)),
                 stretch_p95=float(np.percentile(ratio, 95)), stretch_max=float(max(ratio)),
                 worst_triangle=int(np.argmax(ratio)))
    if weighted:
        def quantile(values, q):
            ids = np.argsort(values)
            acc = np.cumsum(twice[ids])
            return float(values[ids[np.searchsorted(acc, acc[-1]*q)]])
        low = quantile(density, .1)
        stats["surface_weighted"] = dict(stretch_p95=quantile(ratio, .95),
                                         density_p90_p10=quantile(density, .9)/low if low else None)
    return stats


def signature(uv):
    # 只豁免明示复用且 UV 三角形集合一致的副本，允许绕序变化。
    return sorted(tuple(sorted(map(tuple, t))) for t in uv)


def sampled_members(members, spans, count_triangles, missed):
    """复用副本共享母件占图。面级漏采和整件未命中分开报告。"""
    sampled = np.ones(count_triangles, dtype=bool)
    sampled[missed] = False
    missing_members = []
    for row, (start, count) in zip(members, spans):
        row["sampled_triangles"] = int(sampled[start:start+count].sum())
        if not row["sampled_triangles"]:
            missing_members.append(row["object"])
    return missing_members


def check_atlas(spec, parts):
    if len(spec["size"]) != 2:
        raise ValueError("图集需要宽和高")
    w, h = spec["size"]
    if any(type(x) is not int or not 1 <= x <= 8192 for x in (w, h)):
        raise ValueError("图集尺寸需为 1–8192 的整数")
    gap, floor = spec.get("gap_px", 0), spec.get("min_coverage_pct", 0)
    for num, hi in ((gap, max(w, h)), (floor, 100)):
        if type(num) not in (float, int) or not 0 <= num <= hi:
            raise ValueError("图集阈值越界")
    if not parts:
        raise ValueError("没有选中任何图集成员")
    chunks, labels, islands, members, seen = [], [], [], [], {}
    island_base = 0
    spans, reused = [], {}
    for p in parts:
        uv = np.asarray(p["uv"], dtype=float)
        if (uv.shape != (len(p["faces"]), 3, 2) or not len(uv) or
                not np.isfinite(uv).all() or np.abs(uv).max() > 100):
            raise ValueError("图集 UV 数据无效")
        row = dict(object=p["object"], material=p.get("material"), triangles=len(uv))
        if "world" in p:
            stats = mapping_stats(uv * [w, h], np.asarray(p["world"], dtype=float))
            row.update(stats, worst_face=p["faces"][stats["worst_triangle"]])
        members.append(row)
        if p.get("reuse"):
            name = p["reuse"]
            current = signature(uv)
            if name in seen:
                if seen[name] != current:
                    raise ValueError(f"声明复用但 UV 不同：{name}")
                row["reuse_of"] = name
                spans.append(reused[name])
                continue
            seen[name] = current
            reused[name] = (len(labels),len(uv))
        spans.append((len(labels),len(uv)))
        chunks.append(uv)
        labels.extend([dict(object=p["object"], face=int(face)) for face in p["faces"]])
        groups = unwrap_groups(uv, p["indices"])
        islands.extend(island_base + i for i in groups)
        island_base += len(uv)
    uv = np.concatenate(chunks)
    px = uv * [w, h]
    area = np.abs(np.linalg.det(px[:, 1:] - px[:, :1])) / 2
    flat = np.flatnonzero(area <= 1e-8)
    outside = np.flatnonzero(((uv < -1e-5) | (uv > 1.00001)).any(axis=(1, 2)))
    overlap = overlap_examples(uv)
    close = [] if overlap else small_gaps(px, np.array(islands), gap)
    mask = np.zeros((h, w), dtype=bool)
    missed = [i for i, t in enumerate(px) if not cover(mask, t)]
    missing_members = sampled_members(members, spans, len(uv), missed)
    pct = float(mask.mean() * 100)
    return dict(name=spec["name"], uv=spec["uv"], size=[w, h], members=members,
                unique_islands=len(set(islands)), coverage_pct=pct, min_coverage_pct=floor,
                uv_area_sum_pct=float(area.sum() * 100 / (w * h)),
                overlap_examples=[[labels[i], labels[k]] for i, k in overlap],
                gap_px=gap, gap_status=("not_requested" if not gap else "blocked_by_overlap" if overlap
                                        else "too_close" if close else "passed"),
                gap_examples=[[labels[i], labels[k], dist] for i, k, dist in close],
                outside=[labels[i] for i in outside[:16]], zero_area=[labels[i] for i in flat[:16]],
                unsampled=len(missed), unsampled_examples=[labels[i] for i in missed[:16]],
                unsampled_members=missing_members,
                passed=not (missing_members or overlap or close or len(flat) or len(outside)) and pct >= floor)
