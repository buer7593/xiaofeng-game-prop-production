"""在单张方形图集上排布已对齐的 UV 代表。仅求变换，不修改输入。"""
from dataclasses import dataclass
import math
from numbers import Real

import numpy as np


@dataclass
class _Unit:
    name: str
    uv: np.ndarray
    low: np.ndarray
    local: np.ndarray
    weight: float
    rotate: bool
    w: float
    h: float
    solid: bool


def _number(x):
    if isinstance(x, bool) or not isinstance(x, Real) or not math.isfinite(x):
        raise ValueError("参数必须是有限实数")
    return float(x)


def _prepare(units):
    if not isinstance(units, list) or not units:
        raise ValueError("需要非空单元列表")
    names, result = set(), []
    for item in units:
        if not isinstance(item, dict):
            raise ValueError("单元必须是字典")
        name, uv = item.get("name"), item.get("uv")
        if not isinstance(name, str) or not name.strip() or name in names:
            raise ValueError("单元名必须非空且唯一")
        names.add(name)
        weight, rotate = _number(item.get("weight")), item.get("rotate")
        if weight <= 0 or not isinstance(rotate, bool):
            raise ValueError("权重须为正数，旋转开关须为布尔值")
        if (not isinstance(uv, np.ndarray) or uv.dtype.kind != "f" or uv.ndim != 3
                or uv.shape[1:] != (3, 2) or not len(uv) or not np.isfinite(uv).all()):
            raise ValueError("需要有限的浮点三角形坐标 (K, 3, 2)")
        uv = np.asarray(uv, dtype=float)
        low = uv.min(axis=(0, 1))
        local = (uv-low)*weight
        w, h = map(float, local.max(axis=(0, 1)))
        a, b = local[:, 1]-local[:, 0], local[:, 2]-local[:, 0]
        area = np.abs(a[:, 0]*b[:, 1]-a[:, 1]*b[:, 0]).sum()/2
        if not 0 < w*h < math.inf or not 0 < area < math.inf:
            raise ValueError("单元退化或坐标超出计算范围")
        # 接近满框时直接用矩形占位，误判也只会多占空间。
        solid = math.isclose(area, w*h, rel_tol=1e-10)
        result.append(_Unit(name, uv, low, local, weight, rotate, w, h, solid))
    return result


def _split(free, left, bottom, right, top):
    """扣除已放矩形，保留所有未被其他空矩形包含的候选。"""
    keep, parts = [], []
    for x, y, r, t in free:
        if x >= right or y >= top or r <= left or t <= bottom:
            keep.append((x, y, r, t))
            continue
        if x < left:
            parts.append((x, y, left, t))
        if y < bottom:
            parts.append((x, y, r, bottom))
        if r > right:
            parts.append((right, y, r, t))
        if t > top:
            parts.append((x, top, r, t))
    for box in sorted(set(parts), key=lambda b: (b[0], b[1], -b[2], -b[3])):
        x, y, r, t = box
        if not any(a <= x and b <= y and c >= r and d >= t for a, b, c, d in keep):
            keep.append(box)
    return keep


def _boxes(order, scale, side, gap, bottom_first):
    free, placed = [(0., 0., side, side)], {}
    for u in order:
        w, h = u.w*scale+gap, u.h*scale+gap
        options = [(w, h, False)]
        if u.rotate and w != h:
            options.append((h, w, True))
        best = None
        for x, y, r, t in free:
            for width, height, turn in options:
                dx, dy = r-x-width, t-y-height
                if min(dx, dy) < -side*1e-14:
                    continue
                score = (y+height, x) if bottom_first else (min(dx, dy), max(dx, dy))
                candidate = score, y, x, turn, width, height
                if best is None or candidate < best:
                    best = candidate
        if best is None:
            return None
        _, y, x, turn, width, height = best
        placed[u.name] = (x+width-gap if turn else x, y, turn)
        free = _split(free, x, y, x+width, y+height)
    return placed


# 一行占固定数量的位。内存和搜索精度均与实际贴图分辨率解耦。
_GRID = 256
_ROWS = ((1 << (_GRID*_GRID))-1) // ((1 << _GRID)-1)


def _mask(tri, gap):
    """逐行裁剪三角形，向右和向上外扩间距，取所有相交格的并集。"""
    width, height = np.ceil(tri.max(axis=(0, 1))+gap).astype(int)
    start = np.floor(tri[:, :, 1].min(1)).astype(int)
    count = np.ceil(tri[:, :, 1].max(1)+gap).astype(int)-start
    ids = np.repeat(np.arange(len(tri)), count)
    rows = np.arange(len(ids)) + (start+count-count.cumsum())[ids]
    low, high = rows[:, None]-gap, rows[:, None]+1
    x, y = tri[ids].transpose(2, 0, 1)
    u, v = x[:, [1, 2, 0]], y[:, [1, 2, 0]]
    live = (np.maximum(y, v) >= low) & (np.minimum(y, v) <= high)
    # 水平边保留两个端点，其他边按与行带相交的参数区间取端点。
    a = np.divide(low-y, v-y, out=np.zeros_like(x), where=v != y)
    b = np.divide(high-y, v-y, out=np.ones_like(x), where=v != y)
    p = x+(u-x)*a.clip(0, 1)
    q = x+(u-x)*b.clip(0, 1)
    left = np.where(live, np.minimum(p, q), np.inf).min(1)
    right = np.where(live, np.maximum(p, q), -np.inf).max(1)+gap
    right = np.maximum(left, right)
    diff = np.zeros((height, width+1), dtype=np.int32)
    np.add.at(diff, (rows, np.floor(left).clip(0, width).astype(int)), 1)
    np.add.at(diff, (rows, np.ceil(right).clip(0, width).astype(int)), -1)
    return diff[:, :-1].cumsum(1) > 0


def _rectangle(w, h):
    rows = _ROWS >> ((_GRID-h)*_GRID)
    return (rows << w)-rows


def _spread(bits, length, stride):
    """按位合并连续偏移，依次覆盖两倍长度。"""
    n = 1
    while n < length:
        bits |= bits >> (stride*min(n, length-n))
        n *= 2
    return bits


def _footprint(mask):
    """合并相同的相邻行，将含凹口或空洞的占位分解成矩形。"""
    h, w = mask.shape
    if mask.all():
        return w, h, [(0, w, h)], _rectangle(w, h)
    edges = np.r_[0, np.flatnonzero(np.any(mask[1:] != mask[:-1], axis=1))+1, h]
    row, ends = np.nonzero(np.diff(mask[edges[:-1]], axis=1, prepend=False, append=False))
    blocks, bits = [], 0
    for i, left, right in zip(row[::2], ends[::2], ends[1::2]):
        pos = int(edges[i]*_GRID+left)
        width, height = int(right-left), int(edges[i+1]-edges[i])
        blocks.append((pos, width, height))
        bits |= _rectangle(width, height) << pos
    return w, h, blocks, bits


def _first(board, shape):
    """每一位代表一个候选原点。先限制整框在图内，再排除任一占位碰撞。"""
    if not board:
        return 0, 0
    w, h, blocks, _ = shape
    allowed = _rectangle(_GRID-w+1, _GRID-h+1)
    cache = {}
    for pos, width, height in blocks:
        if width not in cache:
            cache[width] = _spread(board, width, 1)
        allowed &= ~(_spread(cache[width], height, _GRID) >> pos)
        if not allowed:
            return None
    return divmod((allowed & -allowed).bit_length()-1, _GRID)


def _contours(items, trials, scale, side, gap):
    step = side/_GRID
    shapes = {}
    used = 0
    for u in items:
        if u.solid:
            h, w = (math.ceil((d*scale+gap)/step) for d in (u.h, u.w))
            mask = np.ones((h, w), dtype=bool)
        else:
            mask = _mask(u.local*(scale/step), gap/step)
        used += int(mask.sum())
        if max(mask.shape) > _GRID or used > _GRID**2:
            return None
        shapes[u.name] = [(_footprint(mask), 0.)]
        if u.rotate and not (u.solid and mask.shape[0] == mask.shape[1]):
            shapes[u.name].append((_footprint(np.rot90(mask, -1)), mask.shape[0]*step-gap))
    for order, bottom_first in trials:
        board, placed = 0, {}
        for u in order:
            options = []
            for turn, (shape, shift) in enumerate(shapes[u.name]):
                point = _first(board, shape)
                if point is not None:
                    y, x = point
                    score = y if bottom_first else y+shape[1]
                    options.append((score, x, y, bool(turn), shift, shape[3]))
            if not options:
                break
            _, x, y, turn, shift, bits = min(options)
            placed[u.name] = (x*step+shift, y*step, turn)
            board |= bits << (y*_GRID+x)
        else:
            return placed
    return None


def _search(trial, low, high, steps):
    """从几何上界向下试排，只保留实际放得下的结果。"""
    result = None
    for i in range(steps):
        if high <= low:
            break
        scale = (low+high)/2 if i else high
        if scale <= low:
            break
        placed = trial(scale)
        if placed is None:
            high = scale
        else:
            low, result = scale, placed
    return low, result


def _slacks(a, b, gap):
    """两条纵向投影已相交。用分离轴计算两种左右次序下可消耗的水平余量。"""
    p = np.concatenate((a, b), axis=1)
    edges = p[:, [1, 2, 0, 4, 5, 3]]-p
    axes = np.empty((len(p), 7, 2))
    axes[:, 0] = [1., 0.]
    axes[:, 1:, 0], axes[:, 1:, 1] = edges[:, :, 1], -edges[:, :, 0]
    axes[axes[:, :, 0] < 0] *= -1
    nx, norm = axes[:, :, 0], np.abs(axes).sum(2)
    projected = (p-p[:, :1])@axes.transpose(0, 2, 1)

    def room(left, right):
        # 正方形间距在法线上的投影。忽略近乎竖直的轴，只会收紧可动范围。
        d = right.min(1)-left.max(1)-norm*(gap+1e-9)
        return np.divide(d, nx, out=np.full_like(d, -np.inf), where=nx > norm*1e-6).max(1)

    first, second = projected[:, :3], projected[:, 3:]
    return room(first, second), room(second, first)


def _compact(items, placed, scale, usable, gap):
    """按相邻三角形的分离轴余量压紧两轴，再整体等比放大。"""
    origins = np.array([placed[u.name][:2] for u in items])
    turns = [placed[u.name][2] for u in items]
    tri = np.concatenate([u.local[:, :, ::-1]*[-1., 1.] if turn else u.local
                          for u, turn in zip(items, turns)])*scale
    n = len(items)
    ids = np.repeat(np.arange(n), [len(u.local) for u in items])
    tri += origins[ids, None]
    # 单次位移设上限，只需处理可能接近的三角形对。分批投影控制峰值内存。
    budget = usable*.08
    for axis in (0, 1):
        p = tri if not axis else tri[:, :, ::-1]
        x, y = p.min(1).T
        r, t = p.max(1).T
        cost = np.full((n, n), np.inf)
        for start in range(0, len(p), 96):
            batch = slice(start, start+96)
            i, j = np.nonzero((ids[batch, None] < ids) & (x[batch, None] <= r+gap+budget)
                              & (r[batch, None]+gap+budget >= x) & (y[batch, None] < t+gap)
                              & (t[batch, None]+gap > y))
            i += start
            for k in range(0, len(i), 2048):
                a, b = i[k:k+2048], j[k:k+2048]
                ab, ba = _slacks(p[a], p[b], gap)
                np.minimum.at(cost, (ids[a], ids[b]), np.where(ba > 0, np.inf, ab.clip(0)))
                np.minimum.at(cost, (ids[b], ids[a]), np.where(ab > 0, np.inf, ba.clip(0)))
        # 右侧单元可左移的距离不能超过左侧单元的位移加两者余量。
        moves = np.full(n, budget)
        np.minimum.at(moves, ids, x)
        for _ in range(n):
            updated = np.minimum(moves, (moves[:, None]+cost).min(0))
            if np.array_equal(updated, moves):
                break
            moves = updated
        origins[:, axis] -= moves
        p[:, :, 0] -= moves[ids, None]
    factor = usable/float(tri.max())
    if factor <= 1:
        return scale, placed
    out = {u.name: (float(x), float(y), turn) for u, (x, y), turn in zip(items, origins*factor, turns)}
    return scale*factor, out


def pack_units(units, size, gap_px, margin_px):
    """全图统一优化线性倍率，返回行向量变换 uv @ matrix + offset。

    先排连续包围矩形，再用向外取整的轮廓尝试填凹口，最后按三角形
    的分离轴余量压紧。间距按方形扩张保守处理。贪心搜索不保证最优，
    失败也不证明无解。调用方负责同组重叠、跟随件和写回后的复核。
    """
    items = _prepare(units)
    size, gap, margin = map(_number, (size, gap_px, margin_px))
    if size <= 0 or margin < 0 or gap < 0 or 2*margin >= size:
        raise ValueError("图集尺寸、边距或间距不合法")
    # 坐标写为单精度时，[0, 1] 内每个端点的最大舍入误差为 2**-25。
    eps = min(1e-7, (size-2*margin)*1e-8)
    rounding = size*2**-25
    edge = margin/size
    if float(np.float32(edge)) < edge or float(np.float32(1-edge)) > 1-edge:
        margin += rounding
    margin += eps
    gap = gap+2*(eps+rounding) if len(items) > 1 else 0.
    usable = size-2*margin
    count = math.ceil(math.sqrt(len(items)))
    if (count-1)*gap >= usable:
        raise ValueError("可用边长不足以保守留出间距")
    side = usable+gap
    by_length = sorted(items, key=lambda u: (-max(u.w, u.h), -u.w*u.h, u.name))
    by_area = sorted(by_length, key=lambda u: -u.w*u.h)
    orders = [by_length]
    if any(a is not b for a, b in zip(by_length, by_area)):
        orders.append(by_area)

    def boxes(scale):
        for order in orders:
            placed = _boxes(order, scale, side, gap, False)
            if placed:
                return placed
        return _boxes(by_length, scale, side, gap, True)

    limit = usable/max(max(u.w, u.h) for u in items)
    area = math.fsum(u.w*u.h for u in items)
    # 任意矩形都包含一个最短边大小的正方形，限制极大间距下的搜索上界。
    shortest = min(min(u.w, u.h) for u in items)
    upper = min(limit, side/math.sqrt(area), (usable-(count-1)*gap)/(count*shortest))
    scale, placed = _search(boxes, 0., upper, 32 if len(items) <= 16 else 18)
    method = "rectangles"
    irregular = any(not u.solid for u in items)
    if not irregular:
        limit = upper
    if len(items) > 1 and scale < limit:
        trials = [(order, False) for order in orders]

        def contours(s):
            return _contours(by_length, trials, s, side, gap)

        better, candidate = _search(contours, scale, limit, 10)
        if candidate:
            scale, placed, method = better, candidate, "contours"
    if not placed:
        raise ValueError("在给定边距和间距下未找到可行排布")

    # 贪心排布的成功率不单调。保留原结果，在更高面积档改用贴底旋转策略。
    candidates = [(scale, placed, method)]
    if scale < limit and len(items) > 1:
        by_height = sorted(by_length, key=lambda u: -u.h)
        by_perimeter = sorted(by_length, key=lambda u: -u.w-u.h)
        variants = [(order, True) for order in (by_area, by_height, by_perimeter)]
        for gain in (.06, .04, .02, .01):
            higher = scale*math.sqrt(1+gain)
            if higher < limit:
                other = _contours(by_length, variants, higher, side, gap)
                if other:
                    candidates.append((higher, other, "contours"))
                    break
    for raw, plan, kind in candidates:
        if raw < limit and irregular:
            raw, plan = _compact(by_length, plan, raw, usable, gap)
        if raw > scale:
            scale, placed, method = raw, plan, kind

    transforms = {}
    for u in items:
        x, y, turn = placed[u.name]
        basis = np.array([[0., 1.], [-1., 0.]]) if turn else np.eye(2)
        matrix = basis*(u.weight*scale/size)
        origin = np.array([x+margin, y+margin])
        offset = origin/size-u.low@matrix
        actual = (u.uv@matrix+offset)*size
        expected = (u.local@basis)*scale+origin
        if not np.isfinite(actual).all() or np.max(np.abs(actual-expected)) > eps:
            raise ValueError("源坐标精度不足以保持像素间距")
        transforms[u.name] = dict(matrix=matrix.tolist(), offset=offset.tolist())
    return dict(transforms=transforms, scale=scale/size, method=method)
