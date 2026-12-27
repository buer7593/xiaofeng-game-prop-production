"""同一三角切分、同一表面样点的基础色缩图诊断。仅生成离线证据。"""
import argparse
import json
from math import prod
from pathlib import Path
from zipfile import BadZipFile, ZipFile

import numpy as np
from PIL import Image

from prop_atlas import cover, overlap_examples, unwrap_groups


MAX_TRI = 65534  # uint16 的 0 和 65535 分别留给空白的最大、最小岛号
MAX_POINTS = 4_000_000
BLOCK = 65536


def _arrays(path, limits):
    """只读指定键。在 NumPy 分配数组前核对成员大小和 NPY 声明尺寸。"""
    fmt = np.lib.format
    readers = {(1, 0): fmt.read_array_header_1_0, (2, 0): fmt.read_array_header_2_0}
    with Path(path).open("rb") as stream:
        with ZipFile(stream) as z:
            names = z.namelist()
            for name, count in limits.items():
                key = name + ".npy"
                if name in names or names.count(key) != 1 or z.getinfo(key).file_size > count * 8 + 10240:
                    raise ValueError(f"{name} 缺失、重复或过大")
                with z.open(key) as member:
                    reader = readers.get(fmt.read_magic(member))
                    if reader is None:
                        raise ValueError(f"{name} 仅支持标准 NPY 1.0 或 2.0")
                    shape, _, dtype = reader(member)
                    if (dtype.kind not in "iuf" or dtype.itemsize > 8 or not shape or min(shape) <= 0
                            or prod(shape) > count or member.tell() + prod(shape)*dtype.itemsize != z.getinfo(key).file_size):
                        raise ValueError(f"{name} 数组类型或声明尺寸无效")
        stream.seek(0)
        with np.load(stream, allow_pickle=False) as data:
            arrays = [data[name] for name in limits]
    for name, a in zip(limits, arrays):
        if not np.isfinite(a).all():
            raise ValueError(f"{name} 含非有限数")
    return arrays


def _indices(a, shape, upper, name):
    if (a.shape != shape or a.dtype.kind not in "iu" or not a.size
            or a.min() < 0 or int(a.max()) >= upper):
        raise ValueError(f"{name} 需为 {shape} 的零基整数，编号小于 {upper}")
    return a.astype(np.int32, copy=False)


def _mesh(path):
    v, f, uv, poly = _arrays(path, dict(v=MAX_TRI*9, f=MAX_TRI*3, uv=MAX_TRI*6, poly=MAX_TRI))
    n = f.shape[0] if f.ndim else 0
    if v.ndim != 2 or v.shape[1] != 3 or not 0 < n <= MAX_TRI or uv.shape != (n, 3, 2):
        raise ValueError("需要非空 v[N,3]、f[T,3]、uv[T,3,2]、poly[T]")
    f = _indices(f, (n, 3), len(v), "f")
    poly = _indices(poly, (n,), 2**31, "poly")
    uv = uv.astype(float)
    if uv.min() < 0 or uv.max() > 1 or (np.abs(np.linalg.det(uv[:, 1:] - uv[:, :1])) <= 1e-15).any():
        raise ValueError("UV 超出 [0,1] 或三角形退化")
    for i, j in overlap_examples(uv, cap=1):
        raise ValueError(f"UV 重叠，三角形 {i} 与 {j}")
    return v, f, poly, uv


def _samples(path, n):
    if path is None:
        # 质心和三个靠近角点的内点。等权计数，不模拟可见性。
        pattern = np.vstack([np.full(3, 1/3), np.eye(3) * .85 + .05])
        return (np.repeat(np.arange(n, dtype=np.int32), 4), np.tile(pattern, (n, 1)),
                np.zeros(4*n, dtype=np.int32))
    tri, bary, view = _arrays(path, dict(tri=MAX_POINTS, bary=MAX_POINTS*3, view=MAX_POINTS))
    tri = _indices(tri, (tri.size,), n, "tri")
    view = _indices(view, tri.shape, 2**31, "view")
    bary = bary.astype(float, copy=False)
    if (bary.shape != (tri.size, 3) or bary.min() < 0 or bary.max() > 1
            or np.any(np.abs(bary.sum(1) - 1) > 1e-6)):
        raise ValueError("bary 需为 [S,3]，每行在 [0,1] 内且和为 1")
    bary /= bary.sum(1, keepdims=True)
    return tri, bary, view


def _texture(path, expected=None, *, header=False):
    with Path(path).open("rb") as stream:
        info = stream.read(26)
        stream.seek(0)
        with Image.open(stream, formats=["PNG"]) as im:
            n = im.width
            if (info[24:26] not in (b"\x08\x02", b"\x08\x06") or im.is_animated
                    or n != im.height or not 2 <= n <= 4096 or n & (n-1)
                    or expected is not None and n != expected):
                raise ValueError("要求同尺寸、边长 2–4096 的二次幂正方形静态 8 位 RGB/RGBA PNG")
            if header:
                return n
            c = np.arange(256, dtype=np.float32) / 255
            lut = np.where(c <= .04045, c / 12.92, ((c + .055) / 1.055)**2.4)
            return lut[np.asarray(im)[::-1, :, :3]]  # 图像上起行转 Blender 左下原点


class _Owners:
    """为 prop_atlas.cover 的半开行切片附岛号。低档只取逐三角命中结果。"""
    def __init__(self, size, paint):
        self.shape = (size, size)
        self.ids = np.zeros(self.shape, np.uint16) if paint else None

    def __setitem__(self, key, _):
        if self.ids is not None:
            self.ids[key] = self.group


def _raster(uv, groups, size, paint=False):
    mask = _Owners(size, paint)
    missed = np.empty(len(uv), bool)
    for i, t in enumerate(uv * size):
        mask.group = groups[i]
        missed[i] = not cover(mask, t)
    return missed, mask.ids


def _sample(rgb, lo, hi, groups, uv, tri, bary, ref=None):
    """线性光双线性，边界钳制。空白无岛号，颜色仍参与滤波。"""
    size = len(rgb)
    out = np.empty((len(tri), 3) if ref is None else len(tri), np.float32)
    cross = np.zeros(len(tri), bool)
    for start in range(0, len(tri), BLOCK):
        sl = slice(start, start + BLOCK)
        t = tri[sl]
        group = groups[t]
        xy = np.einsum("ij,ijk->ik", bary[sl], uv[t]) * size - .5
        ij = np.floor(xy).astype(np.int32)
        dx, dy = (xy - ij).T
        color = np.zeros((len(t), 3))
        for i, wx in enumerate((1-dx, dx)):
            for j, wy in enumerate((1-dy, dy)):
                w = wx * wy
                x, y = np.clip(ij + [i, j], 0, size - 1).T
                color += rgb[y, x] * w[:, None]
                cross[sl] |= (w > 1e-6) & ((lo[y, x] < group) | (hi[y, x] > group))
        srgb = (255 * np.where(color <= .0031308, color * 12.92,
                               1.055 * color**(1/2.4) - .055)).astype(np.float32)
        out[sl] = srgb if ref is None else np.abs(srgb - ref[sl]).mean(1)
    return out, cross


def _layers(uv, f, path, size, sizes, tri, bary):
    groups = np.asarray(unwrap_groups(uv, f), dtype=np.uint16) + 1
    missed, hi = _raster(uv, groups, size, paint=True)
    lo = np.where(hi == 0, np.uint16(65535), hi)
    rgb = _texture(path, size)
    ref, cross = _sample(rgb, lo, hi, groups, uv, tri, bary)
    yield size, (ref, cross, missed)
    while size > min(sizes):
        size //= 2
        # 每层只保留当前线性 RGB 和足迹中非空岛号的极值，不能用低档重栅格替代。
        rgb = (rgb[0::2, 0::2] + rgb[0::2, 1::2] + rgb[1::2, 0::2] + rgb[1::2, 1::2]) * .25
        lo = lo.reshape(size, 2, size, 2).min(axis=(1, 3))
        hi = hi.reshape(size, 2, size, 2).max(axis=(1, 3))
        if size in sizes:
            missed, _ = _raster(uv, groups, size)
            error, cross = _sample(rgb, lo, hi, groups, uv, tri, bary, ref)
            yield size, (error, cross, missed)


def _coverage(a, b, area, poly):
    def stats(m):
        return dict(missed=int(m.sum()), area_pct=round(float(100 * area[m].sum() / area.sum()), 7))

    def examples(m):
        return [dict(tri=int(i), poly=int(poly[i])) for i in np.flatnonzero(m)[:16]]

    x, y = stats(a), stats(b)
    return dict(before=x, after=y, delta=dict(missed=y["missed"]-x["missed"],
                area_pct=round(y["area_pct"]-x["area_pct"], 7)),
                new=int((b & ~a).sum()), recovered=int((a & ~b).sum()),
                new_examples=examples(b & ~a), after_examples=examples(b))


def _rows(labels, ids, a, b):
    """同一分组内同时记录净变化和逐点新增、消退，避免相互抵消。"""
    def count(values):
        if ids is None:
            return np.array([values.sum(dtype=float)])
        return np.bincount(ids, weights=values)

    samples = np.bincount(ids) if ids is not None else [len(a["mae"])]
    left, right = ({k: count(v) for k, v in side.items()} for side in (a, b))
    new = {k: count(b[k] & ~a[k]) for k in a if k != "mae"}
    rows = {}
    for i, label in enumerate(labels):
        n = int(samples[i])
        x, y = (dict(mae=round(float(side["mae"][i]) / n, 6),
                     **{k: int(side[k][i]) for k in new}) for side in (left, right))
        delta = {k: round(y[k] - x[k], 6) for k in x}
        added = {k: int(v[i]) for k, v in new.items()}
        rows[str(label)] = dict(samples=n, before=x, after=y, delta=delta, new=added,
                                resolved={k: added[k]-delta[k] for k in new},
                                possible_regression=any(added.values()) or delta["mae"] > 0)
    return rows


def _metrics(error, cross, threshold):
    high = error > threshold
    return dict(mae=error, high=high, cross=cross, cross_high=cross & high)


def review(before, after, before_color, after_color, *, samples=None, sizes=None, threshold=20.0):
    """按路径输入。sizes 为目标边长，返回可序列化的诊断字典。"""
    base = _texture(before_color, header=True)
    _texture(after_color, base, header=True)
    if sizes is None:
        sizes = [base >> i for i in range(1, min(6, base.bit_length()))]
    if (not sizes or any(type(s) is not int or s < 1 or s >= base or s & (s-1) for s in sizes)
            or len(set(sizes)) != len(sizes)):
        raise ValueError("sizes 需要互异且小于原图边长的正整数二次幂")
    if type(threshold) not in (int, float) or not 0 <= threshold <= 255:
        raise ValueError("threshold 需在 [0,255] 内")
    v, f, poly, uv0 = _mesh(before)
    v1, f1, p1, uv1 = _mesh(after)
    if not all(np.array_equal(x, y) for x, y in ((v, v1), (f, f1), (poly, p1))):
        raise ValueError("两版 v、f、poly 必须逐项相同，含三角切分和角序")
    world = v.astype(float)[f]
    area = np.linalg.norm(np.cross(world[:, 1]-world[:, 0], world[:, 2]-world[:, 0]), axis=1) / 2
    if (area <= 0).any() or not np.isfinite(area.sum()):
        raise ValueError("世界坐标三角形退化或面积溢出")
    identity = "generated_from_input"
    if samples is not None:
        with Path(samples).open("rb") as stream, ZipFile(stream) as z:
            embedded = set(z.namelist()).intersection(("v.npy", "f.npy", "poly.npy"))
        identity = "external_order_not_verified"
        if embedded:
            sample_mesh = _arrays(samples, dict(v=MAX_TRI*9, f=MAX_TRI*3, poly=MAX_TRI))
            if not all(np.array_equal(x, y) for x, y in zip((v, f, poly), sample_mesh)):
                raise ValueError("采样来源的几何、三角切分或源面序不一致")
            identity = "embedded_mesh_matched"
    tri, bary, view = _samples(samples, len(f))
    by_view = np.unique(view, return_inverse=True)
    by_poly = np.unique(poly[tri], return_inverse=True)
    if len(sizes)*len(tri) > 24_000_000 or len(sizes)*(len(by_view[0])+len(by_poly[0])) > 60000:
        raise ValueError("样点或分组与档位乘积过大，请分批指定 sizes 或视角")
    report = dict(scope="offline_only", base_size=base, threshold=threshold, triangles=len(f),
                  sample_binding=identity, sampling="provided" if samples is not None else "finite_surface_4_per_triangle",
                  samples=len(tri), unprobed_triangles=len(f)-len(np.unique(tri)), levels={})
    prior = dict(_layers(uv0, f, before_color, base, sizes, tri, bary))
    for size, (right, cb, mb) in _layers(uv1, f, after_color, base, sizes, tri, bary):
        left, ca, ma = prior.pop(size)
        coverage = _coverage(ma, mb, area, poly)
        if size == base:
            drift = np.abs(left-right).mean(1)
            report["base"] = dict(coverage=coverage, before_cross=int(ca.sum()), after_cross=int(cb.sum()),
                                  color_change_mae=float(drift.mean()), color_change_high=int((drift > threshold).sum()),
                                  color_change_max=float(drift.max()))
            continue
        a, b = _metrics(left, ca, threshold), _metrics(right, cb, threshold)
        total = _rows(["all"], None, a, b)["all"]
        for key, error in (("before", left), ("after", right)):
            total[key].update(p95=float(np.percentile(error, 95)), max=float(error.max()))
        for key in ("p95", "max"):
            total["delta"][key] = total["after"][key] - total["before"][key]
        ids = np.flatnonzero(b["cross_high"] & ~a["cross_high"])[:16]
        examples = [dict(sample=int(i), view=int(view[i]), tri=int(tri[i]), poly=int(poly[tri[i]]),
                         bary=bary[i].tolist(), before=float(left[i]), after=float(right[i])) for i in ids]
        report["levels"][str(size)] = dict(total=total, coverage=coverage, by_view=_rows(*by_view, a, b),
                                           by_poly=_rows(*by_poly, a, b), new_cross_high_examples=examples)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before", required=True, help="修改前网格 NPZ")
    parser.add_argument("--after", required=True, help="修改后网格 NPZ")
    parser.add_argument("--before-color", required=True, help="修改前 sRGB 基础色 PNG")
    parser.add_argument("--after-color", required=True, help="修改后 sRGB 基础色 PNG")
    parser.add_argument("--samples", help="可选的 tri/bary/view 样点 NPZ")
    parser.add_argument("--sizes", type=int, nargs="+", help="目标边长列表，默认逐级减半至多五档")
    parser.add_argument("--threshold", type=float, default=20, help="RGB 平均绝对差阈值，默认 20/255")
    parser.add_argument("--out", type=Path, help="新 JSON 文件，省略则写标准输出")
    args = vars(parser.parse_args(argv))
    out = args.pop("out")
    try:
        if out is not None and out.exists():
            raise FileExistsError(f"拒绝覆盖 {out}")
        result = review(**args)
        if out is None:
            print(json.dumps(result, ensure_ascii=False, allow_nan=False))
        else:
            with out.open("x", encoding="utf-8") as stream:
                json.dump(result, stream, ensure_ascii=False, allow_nan=False, indent=2)
    except (OSError, ValueError, BadZipFile, EOFError, Image.DecompressionBombError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
