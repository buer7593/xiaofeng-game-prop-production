"""可选的全局等比精排。保留原纹向、净距和各占位的最低密度。"""
import numpy as np

from production_uv import area2d, cuts
from uv_share import border, co_register, prepare, evaluate, require


def contact_rows(edges, owners, gap, reach):
    """约束相邻轮廓之间的间隙。直线只等比缩放和平移，因此切向不变。"""
    start, end = edges[:, 0], edges[:, 1]
    vec = end-start
    length2 = np.maximum((vec*vec).sum(1), 1e-28)
    low, high = np.minimum(start, end)-reach, np.maximum(start, end)+reach
    # 一条完整闭环中，端点既可能是起点也可能是终点。
    points = edges.reshape(-1, 2)
    parts = np.repeat(owners, 2)
    for off in range(0, len(points), 128):
        chunk = points[off:off+128]
        left = parts[off:off+128]
        k, j = np.nonzero((left[:, None] != owners) & (chunk[:, 0, None] >= low[:, 0]) &
                          (chunk[:, 0, None] <= high[:, 0]) & (chunk[:, 1, None] >= low[:, 1]) &
                          (chunk[:, 1, None] <= high[:, 1]))
        if not len(k):
            continue
        p = chunk[k]
        t = np.clip(((p-start[j])*vec[j]).sum(1)/length2[j], 0., 1.)
        q = start[j]+vec[j]*t[:, None]
        delta = p-q
        d = np.linalg.norm(delta, axis=1)
        require(np.min(d) >= gap-.001, "起始净距不足，先普通排布")
        keep = (d <= reach) & (d > 1e-9)
        if np.any(keep):
            yield (left[k[keep]], owners[j[keep]], p[keep], q[keep],
                   delta[keep]/d[keep, None], d[keep])


def solve(units, size, gap, margin, linprog, coo_matrix):
    n = len(units)
    arrays = [u["uv"]*size for u in units]
    boundaries = [border(a) for a in arrays]
    points = np.concatenate(boundaries)
    require(len(points) <= 8000 and n <= 512, "请改用普通排布或在宿主中处理高复杂度图集")
    owner = np.repeat(np.arange(n), [len(b) for b in boundaries])
    lo = np.array([v.min((0, 1)) for v in arrays])
    hi = np.array([v.max((0, 1)) for v in arrays])
    center, radius = (lo+hi)/2, (hi-lo)/2
    m = np.array([np.abs(area2d(a)).sum() for a in arrays])
    priority = np.array([u["weight"] for u in units])
    require(gap > .001 and lo.min() >= margin-.001 and hi.max() <= size-margin+.001,
            "精排需有正间距且原布局在边距内")
    delta = np.zeros_like(center)
    factor = np.ones(n)
    # 主视面权重决定增量上限，其他面不能牺牲已有密度。
    upper = np.where(priority > 1, priority, 1. if (priority > 1).any() else 1.08)
    for iteration in range(8):
        step = max(.25, size*.01*(.76**iteration))
        pos = center+delta
        offsets = points-center[owner, None, :]
        e = pos[owner, None, :]+offsets*factor[owner, None, None]
        rows, columns, values, rhs = [], [], [], []
        def add(column, data, bound):
            start = sum(map(len, rhs))
            rows.append(np.broadcast_to(np.arange(len(bound))[:, None]+start, column.shape).ravel())
            columns.append(column.ravel())
            values.append(data.ravel())
            rhs.append(bound)
        for left, right, p, q, normal, dist in contact_rows(e, owner, gap, gap+6*step+.1):
            pl = (normal*(p-pos[left])).sum(1)/factor[left]
            pr = (normal*(q-pos[right])).sum(1)/factor[right]
            add(np.column_stack((3*left,3*left+1,3*left+2,3*right,3*right+1,3*right+2)),
                np.column_stack((-normal,-pl,normal,pr)), dist-gap-2e-4)
        ids = np.arange(n)
        for axis in (0, 1):
            for sign in (-1, 1):
                available = size-pos[:, axis] if sign==1 else pos[:, axis]
                add(np.column_stack((3*ids+axis, 3*ids+2)), np.column_stack((
                    np.full(n, sign), radius[:, axis])), available-margin-radius[:, axis]*factor-2e-4)
        mat = coo_matrix((np.concatenate(values), (np.concatenate(rows), np.concatenate(columns))),
                         shape=(sum(map(len, rhs)), 3*n)).tocsr()
        high = np.minimum(upper-factor, step/np.maximum(1, radius.max(1)))
        bounds = [v for cap in high for v in [(-step, step), (-step, step), (0., max(0., cap))]]
        goal = np.zeros(3*n)
        goal[2::3] = -(m/m.max())*priority
        answer = linprog(goal, A_ub=mat, b_ub=np.concatenate(rhs), bounds=bounds, method="highs")
        if not answer.success or -answer.fun < 1e-8:
            break
        diff = answer.x.reshape(n, 3)
        delta += diff[:, :2]
        factor += diff[:, 2]
    return {u["name"]: dict(matrix=(np.eye(2)*scale).tolist(),
                            offset=((cen*(1-scale)+shift)/size).tolist())
            for u, cen, shift, scale in zip(units, center, delta, factor)}


def polish(data, spec, candidate):
    """比较普通排布和已对齐的旧占位。两项面积均不退步才自动选择，否则留原版。"""
    try:
        from scipy.optimize import linprog
        from scipy.sparse import coo_matrix
    except ImportError as exc:
        raise ValueError("未找到可选的 SciPy，可直接使用普通 pack") from exc
    s = co_register(data, spec, prepare(data, spec), align=True)
    ids = sorted(set(s["roots"].tolist()))
    first = {i: s["islands"][i] for i in ids}
    n = s["size"]
    options, history = [], []
    def consider(uv, method, transformations=None):
        try:
            q = uv.astype("f4").astype(float)
            if cuts(data) != cuts(dict(data, uv=q)):
                raise ValueError("切边改变")
            metrics, _ = evaluate(dict(data, uv=q), spec, before=data)
            if metrics["blockers"]:
                raise ValueError("、".join(metrics["blockers"]))
            m = metrics["levels"][0]
            rec = dict(method=method, pixels=m["pixels"], priority_pixels=m["priority_pixels"])
            options.append((rec, q, transformations))
            history.append(rec)
            return q
        except ValueError as ex:
            history.append(dict(method=method, skipped=str(ex)[:160]))
    for name, start in (("aligned", s["uv"]), ("packed", candidate)):
        q = consider(start, name)
        if q is None:
            continue
        units = []
        for i, ix in first.items():
            weight = max([s["weights"].get(int(j), 1.) for j in
                          {i} | {k for k,v in s["aliases"].items() if v==i}])
            units.append(dict(name=str(i), uv=q[ix], weight=weight))
        try:
            transforms = solve(units, n, s["gap"], s["margin"], linprog, coo_matrix)
        except ValueError as ex:
            history.append(dict(method=name+"_refined", skipped=str(ex)[:160]))
            continue
        improved = q.copy()
        for i in ids:
            ix = s["roots"] == i
            xf = transforms[str(i)]
            improved[ix] = q[ix] @ np.asarray(xf["matrix"])+np.asarray(xf["offset"])
        consider(improved, name+"_refined", transforms)
    require(bool(options), "没有通过复验的排布")
    eligible = options
    initial = options[0][0]
    if initial["method"] == "aligned":
        eligible = [x for x in options if x[0]["pixels"] >= initial["pixels"] and
                    x[0]["priority_pixels"] >= initial["priority_pixels"]]
    best, result, xf = max(eligible, key=lambda x:(x[0]["priority_pixels"], x[0]["pixels"]))
    return result, dict(selected=best["method"], candidates=history, refinement=xf)
