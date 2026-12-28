"""只读发现可复查的分件和采样足迹。候选不能用于豁免重叠或批准复用。"""
from collections import defaultdict
import hashlib

import numpy as np

from prop_atlas import cover, signature, unwrap_groups


def _groups(coords, indices):
    groups = defaultdict(list)
    for i, group in enumerate(unwrap_groups(coords, indices)):
        groups[group].append(i)
    return groups.values()


def _parts(data, unresolved):
    """用槽号代替角坐标做拓扑共边分组。旧快照仅在槽位唯一时推断归属。"""
    slots = data.get("slot")
    if slots is not None and (slots.shape != data["poly"].shape or
                              slots.dtype.kind not in "iu" or np.any(slots < 0)):
        raise ValueError("每个三角形需要一个非负整数槽号")
    for obj in data["meta"]["objects"]:
        start, count = obj["first_triangle"], obj["equivalent_triangles"]
        span = slice(start, start+count)
        materials = {m["slot"]: m for m in obj.get("materials", [])}
        if slots is None:
            if len(materials) > 1:
                unresolved.extend(np.unique(data["poly"][span]).tolist())
                continue
            local = np.full(count, next(iter(materials), 0))
        else:
            local = slots[span]
        labels = np.broadcast_to(local[:, None, None], (count, 3, 1))
        for group in _groups(labels, data["f"][span]):
            ids = np.asarray(group) + start
            slot = int(local[group[0]])
            mat = materials.get(slot, {})
            image = mat.get("base_color")
            binding = None
            if isinstance(image, dict) and image.get("sha256") and image.get("colorspace"):
                binding = (image["sha256"], image["colorspace"], image.get("uv"))
            sampled = bool(binding and "uv" in data and obj.get("uv") and binding[2] == obj["uv"])
            yield ids, (slot, mat.get("name"), binding, sampled)


def _shape(tri):
    """表面积加权的三个主轴半径、面积尺度和最远距离，不依赖绕序或平面内切分。"""
    tri = tri - tri[0, 0]
    twice = np.linalg.norm(np.cross(tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0]), axis=1)
    total = twice.sum()
    if not total:
        return None
    tri -= np.average(tri.mean(1), weights=twice, axis=0)
    # 三角形上均匀积分的二阶矩，包含三顶点外积和与顶点和的外积。
    vectors = np.concatenate((tri, tri.sum(1, keepdims=True)), axis=1)
    moment = (vectors.transpose(0, 2, 1) @ vectors * twice[:, None, None]).sum(0)
    radii = np.sqrt(np.maximum(np.linalg.eigvalsh(moment/(12*total)), 0))
    return np.r_[radii, np.sqrt(total), np.linalg.norm(tri, axis=2).max()]


def _similar(parts, data):
    """以固定参照比较相对尺度，避免相邻近似逐个传递到明显不同的部件。"""
    names, values = [], []
    for name, ids in parts:
        shape = _shape(data["v"][data["f"][ids]].astype(float, copy=False))
        if shape is not None:
            names.append(name)
            values.append(shape)
    values = np.asarray(values)
    used = np.zeros(len(names), bool)
    for i, ref in enumerate(values):
        if used[i]:
            continue
        near = np.abs(values-ref) <= .12*np.maximum(values, ref) + 1e-6*ref[-1]
        hits = near.all(1) & ~used
        used |= hits
        if hits.sum() > 1:
            radii = values[hits, -1]
            yield tuple(names[j] for j in np.flatnonzero(hits)), float(radii.max()/radii.min())


def _coordinates(data, repeat):
    """先按完整岛平移整格。槽界不切岛，连续跨格不动，右上边界随岛移动。"""
    uv = data["uv"].astype(float, copy=repeat)
    shifted = np.zeros(len(uv), bool)
    if not repeat:
        return uv, shifted
    for group in _groups(uv, data["f"]):
        island = uv[group]
        tile = np.floor(island.min((0, 1)))
        if tile.any() and (island.max((0, 1)) <= tile+1).all():
            uv[group] -= tile
            shifted[group] = True
    return uv, shifted


def _footprint(px, width, height):
    """比较同一像素窗口中的实际覆盖，极小足迹留待人工复核。"""
    mask = np.zeros((height, width), bool)
    for tri in px:
        # 共边反向插值的舍入可能相差一个像素。两向并集消除内部对角线针孔。
        cover(mask, tri)
        cover(mask, tri[::-1])
    pixels = int(mask.sum())
    if pixels >= 4:
        return pixels, hashlib.sha256(np.packbits(mask)).digest()


def _coincident(parts, coords, moved, size):
    """先按原像素位置及范围筛选，再核对并集。相同三角集只扫描一次。"""
    windows, shifted = defaultdict(list), set()
    for name, ids in parts:
        px = coords[ids]*size
        origin = np.ceil(px.min((0, 1))-.5)
        extent = np.ceil(px.max((0, 1))-.5) - origin
        if extent.min() <= 0 or extent.max() > size:
            continue
        windows[(*origin, *map(int, extent))].append((name, px-origin))
        if moved[ids].any():
            shifted.add(name)
    for (_, _, width, height), window in windows.items():
        if len(window) < 2:
            continue
        groups, cache = defaultdict(list), {}
        for name, px in window:
            key = tuple(signature(px))
            if key not in cache:
                cache[key] = _footprint(px, width, height)
            if cache[key] is not None:
                groups[cache[key]].append(name)
        for (pixels, _), names in groups.items():
            if len(names) > 1:
                yield tuple(names), pixels, sorted(shifted.intersection(names))


def _near_sample(indices, coords, size):
    """对形状候选补测整组交并集。只给边缘差异证据，不自动豁免。"""
    bounds = np.array([[coords[k].min((0, 1)), coords[k].max((0, 1))] for k in indices])*size
    if np.ptp(bounds, axis=0).max() > 1. or bounds.min() < -1e-5 or bounds.max() > size+1e-5:
        return {}
    start = np.floor(bounds[:, 0].min(0)).astype(int)
    w, h = np.ceil(bounds[:, 1].max(0)).astype(int)-start
    if w*h < 16 or w*h*len(indices) > 128*1024**2:
        return {}
    union = np.zeros((h, w), bool)
    common = np.ones_like(union)
    for ids in indices:
        mask = np.zeros_like(union)
        for tri in coords[ids]*size-start:
            cover(mask, tri)
            cover(mask, tri[::-1])
        union |= mask
        common &= mask
    n, k = int(union.sum()), int(common.sum())
    if n < 16 or k/n < .98 or n == k:
        return {}
    return dict(near_footprint=True, pixel_union=n, pixel_common=k, different_pixels=n-k,
                footprint_iou=k/n)


def suggest(data, size=1024, *, repeat=False):
    """返回草案。regions 只含全场原面号，part_ 后接最小面号；manual 给出补分入口。

    candidates 的 members 引用面组，evidence 分列 shape（形状近似）及
    uv_footprint（同位置像素并集相同）。两个来源独立，成员相同时合并证据。
    radius_ratio 为最大与最小外接半径之比，sampled_pixels 为足迹像素数。
    structure_only 只供结构复核，matching_binding 仅表示底色绑定信息一致。
    """
    if type(size) is not int or not 8 <= size <= 8192 or type(repeat) is not bool:
        raise ValueError("图幅应为 8–8192 的整数，repeat 应为布尔值")
    regions, buckets, unresolved = {}, defaultdict(list), []
    geometry, original_keys = defaultdict(list), {}
    seen = set()
    for ids, key in _parts(data, unresolved):
        faces = np.unique(data["poly"][ids]).tolist()
        if seen.intersection(faces):
            raise ValueError("同一原面被分到多个部件或槽位")
        seen.update(faces)
        name = f"part_{faces[0]:06d}"
        regions[name] = dict(faces=faces)
        buckets[key].append((name, ids))
        geometry[key[0]].append((name, ids))
        original_keys[name] = key

    candidates = []
    if "uv" in data:
        coords, moved = _coordinates(data, repeat)
    for (slot, material, _, sampled), parts in buckets.items():
        if len(parts) < 2:
            continue
        parts.sort()
        evidence = defaultdict(dict)
        for members, ratio in _similar(parts, data):
            evidence[members].update(shape=True, radius_ratio=round(ratio, 5))
        if "uv" in data:
            for members, pixels, shifted in _coincident(parts, coords, moved, size):
                evidence[members].update(uv_footprint=True, sampled_pixels=pixels,
                                         shifted_members=shifted)
        lookup = dict(parts)
        for members, facts in evidence.items():
            if "uv" in data and facts.get("shape") and not facts.get("uv_footprint"):
                facts.update(_near_sample([lookup[name] for name in members], coords, size))
            facts.update(slot=slot, binding="matching_binding" if material and sampled else "structure_only")
            candidates.append(dict(members=list(members), evidence=facts))
    # 同形判断优先于旧材质，不把不同旧图、通道名或槽位直接授权成同一占位。
    structure = []
    for slot, items in geometry.items():
        if len({original_keys[n] for n, _ in items}) < 2:
            continue
        for members, ratio in _similar(sorted(items), data):
            if len({original_keys[n] for n in members}) > 1:
                structure.append(dict(members=list(members), evidence=dict(
                    slot=slot, shape=True, radius_ratio=round(ratio, 5),
                    binding="different_binding", note="原有材质或通道不同。仅供重做白模时复核，不能直接叠放。")))
    manual = dict(unresolved_slot_faces=sorted(unresolved),
                  hint="连体、极小件、跨多格或槽位不明时，按全场原面号在 regions 中补分 faces，再人工核对 members。")
    return dict(regions=dict(sorted(regions.items())), candidates=sorted(candidates, key=lambda c: c["members"]),
                structure_candidates=structure, size=size, repeat=repeat, has_uv="uv" in data, manual=manual)
