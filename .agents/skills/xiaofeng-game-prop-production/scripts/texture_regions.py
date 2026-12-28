"""可选的贴图区域交接。仅处理已对齐的本地 PNG 和显式坐标，不启动宿主。"""
import argparse
import json
from pathlib import Path
import sys
import zipfile

import numpy as np
from PIL import Image
from PIL.PngImagePlugin import PngInfo

from uv_approval import require_approval


def check(ok, detail):
    if not ok:
        raise ValueError(detail)


def load(path, mask=False, shape=None):
    """限制到 8 位数据，避免 Pillow 隐式降位、翻转或丢弃色彩通道。"""
    with Path(path).open("rb") as fp:
        header = fp.read(25)
        check(header[:8] == b"\x89PNG\r\n\x1a\n" and header[24:25] == b"\x08",
              f"需 8 位 PNG：{path}")
        fp.seek(0)
        with Image.open(fp) as im:
            check(im.mode in (("L",) if mask else ("RGB", "RGBA")),
                  f"需{'灰度' if mask else 'RGB 或 RGBA'}图：{path}")
            check(not im.is_animated and im.getexif().get(274, 1) == 1
                  and "transparency" not in im.info, f"请先导出静态、正向、无色键的 PNG：{path}")
            check(shape is None or (im.height, im.width) == shape[:2],
                  f"尺寸或方向不匹配：{path}")
            profile = {k: im.info[k] for k in ("icc_profile", "srgb", "gamma", "chromaticity") if k in im.info}
            return np.array(im), profile


def gate(path, shape, protect, valid=None):
    region, _ = load(path, True, shape)
    veto = np.zeros_like(region, dtype=bool)
    for item in protect:
        veto |= load(item, True, shape)[0] > 0
    region[veto] = 0
    if valid is not None:
        region[load(valid, True, shape)[0] == 0] = 0
    check(region.any(), "选区与保护区、可写范围核对后没有可用像素")
    return region, veto


def save(path, data, profile=None):
    """独占创建，不覆盖原始图或已有候选。"""
    check(path.suffix.lower() == ".png", "输出请指定新的 .png 文件")
    with path.open("xb") as fp:
        info = PngInfo()
        if profile:
            if "srgb" in profile:
                info.add(b"sRGB", bytes([profile["srgb"]]))
            if "gamma" in profile:
                info.add(b"gAMA", round(profile["gamma"]*100000).to_bytes(4, "big"))
            if "chromaticity" in profile:
                info.add(b"cHRM", b"".join(round(v*100000).to_bytes(4, "big") for v in profile["chromaticity"]))
        Image.fromarray(data).save(fp, format="PNG", pnginfo=info,
                                   icc_profile=(profile or {}).get("icc_profile"))


def stencil(a):
    sample, _ = load(a.sample)
    mask, _ = gate(a.region, sample.shape, a.protect, a.valid)
    if a.coverage:
        coverage = load(a.coverage, True, sample.shape)[0]
    else:
        check(sample.shape[2] == 4, "RGB 采样图需另给 --coverage，不能猜测未投射区")
        coverage = sample[:, :, 3]
    weight = mask.astype("f") * coverage / 255
    if a.levels:
        lo, hi = a.levels
        check(0 <= lo <= 255 and 0 <= hi <= 255 and lo != hi, "亮度端点需为两个不同的 0–255 数值")
        value = np.asarray(Image.fromarray(sample).convert("L"), dtype="f")
        weight *= np.clip((value - lo) / (hi - lo), 0, 1)
    out = np.rint(weight).astype("u1")
    count = int(np.count_nonzero(out))
    check(count, "结果为空，请查投射覆盖、材质区域和亮度范围")
    save(a.out, out)
    return {"output": str(a.out), "mask_pixels": count}


def alpha(rgb):
    return rgb[:, :, 3] if rgb.shape[2] == 4 else np.uint8(255)


def mapping(path, shape, size):
    """按图集行列找工作画布的像素。禁止重复落点，以免修改结果依赖遍历顺序。"""
    check(zipfile.is_zipfile(path), "映射应为 NPZ 文件")
    with np.load(path, allow_pickle=False) as data:
        check({"i", "j", "u", "v"} <= set(data.files), "映射缺少 i、j、u 或 v")
        i, j, u, v = (data[k] for k in ("i", "j", "u", "v"))
        w = data["weight"] if "weight" in data.files else np.ones(i.shape, "f")
    check(i.ndim == 1 and i.size and all(x.shape == i.shape for x in (j, u, v, w)),
          "映射需等长、非空的一维数组")
    for name, x, maxval in (("i", i, shape[0]-1), ("j", j, shape[1]-1),
                            ("u", u, size[1]-1), ("v", v, size[0]-1), ("weight", w, 1)):
        check(x.dtype.kind in ("iu" if name in ("i", "j") else "iuf")
              and np.isfinite(x).all() and x.min() >= 0 and x.max() <= maxval,
              f"映射 {name} 的类型或范围异常")
    i, j = i.astype(np.intp), j.astype(np.intp)
    check(np.unique(i * shape[1] + j).size == i.size, "同一图集像素有多个来源，先选主视角或解决冲突")
    return i, j, u, v, w


def bilinear(delta, u, v):
    x, y = u.astype(np.intp), v.astype(np.intp)
    xx, yy = np.minimum(x+1, delta.shape[1]-1), np.minimum(y+1, delta.shape[0]-1)
    fx, fy = (u-x)[:, None], (v-y)[:, None]
    return ((1-fy) * ((1-fx)*delta[y, x] + fx*delta[y, xx])
            + fy * ((1-fx)*delta[yy, x] + fx*delta[yy, xx]))


def approved_size(a):
    receipt = require_approval(a.uv_approval, a.model, a.atlas)
    ident = receipt["review_id"]
    check(getattr(a, "review_id", ident) == ident, "制图期间批准版本发生变化")
    a.review_id = ident
    size = receipt["summary"]["size"]
    return size, size


def approved_base(a):
    shape = approved_size(a)
    base, profile = load(a.base)
    check(base.shape[:2] == shape, "贴图尺寸与送审图集不一致")
    return base, profile


def apply_patch(a):
    base, profile = approved_base(a)
    mask, _ = gate(a.region, base.shape, a.protect, a.valid)
    old, old_profile = load(a.before)
    new, new_profile = load(a.after, shape=old.shape)
    check(old_profile == new_profile == profile, "色彩配置不一致，请先统一基础色与画布的色彩空间")
    if a.limit is not None:
        check(0 < a.limit <= 255, "单通道差值上限需在 (0,255] 内")
    if a.lookup:
        check(np.all(alpha(old) == 255) and np.all(alpha(new) == 255),
              "跨画布请导出同一背景上的不透明画布，用蒙版单独控制覆盖")
        i, j, u, v, confidence = mapping(a.lookup, base.shape, old.shape)
        weights = np.minimum(mask[i, j] / 255.0, confidence)
        delta = new[:, :, :3].astype("f") - old[:, :, :3]
    else:
        check(old.shape[:2] == base.shape[:2], "跨尺寸回填需要显式 --lookup，禁止自动拉伸")
        check(np.all(alpha(old) == alpha(new)), "请保持修前与修后的透明度相同")
        check(np.array_equal(base[:, :, :3], old[:, :, :3]),
              "同图集模式下修前 RGB 必须匹配底图，避免把差值加错版本")
        i, j = np.nonzero(mask)
        weights = mask[i, j] / 255.0
    check(weights.any(), "坐标与可编辑范围不相交")
    total = 0
    for start in range(0, len(i), 262144):
        sel = slice(start, start+262144)
        r, c = i[sel], j[sel]
        src = base[r, c, :3].astype("f")
        change = (bilinear(delta, u[sel], v[sel]) if a.lookup
                  else new[r, c, :3].astype("f") - src)
        if a.limit is not None:
            change = np.clip(change, -a.limit, a.limit)
        result = np.clip(np.rint(src + change*weights[sel, None]), 0, 255).astype("u1")
        total += int(np.any(result != src, axis=-1).sum())
        base[r, c, :3] = result
    check(base.shape[:2] == approved_size(a), "写入前再次核实目标图幅")
    save(a.out, base, profile)
    return {"output": str(a.out), "changed": total}


def mix_sources(a):
    """独立蒙版指定来源间的相对权重。区域灰度只控制最终落笔强度。"""
    base, profile = approved_base(a)
    region, _ = gate(a.region, base.shape, a.protect, a.valid)
    # 逐份累计整数色值与权重，避免堆叠所有候选图。只在最后量化一次。
    sums = np.zeros((*region.shape, 4), dtype=np.float64)
    for source, weight in a.source:
        rgb, other = load(source, shape=base.shape)
        check(other == profile, "混合前请统一各来源与底图的色彩配置")
        check(np.all(alpha(base) == alpha(rgb)), "来源的透明度与底图不一致，覆盖范围请单独提供")
        w, _ = load(weight, True, base.shape)
        for k in range(3):
            sums[:, :, k] += np.multiply(rgb[:, :, k], w, dtype=np.uint16)
        sums[:, :, 3] += w
    covered = changed = 0
    # 分段处理大图。无来源、保护区和有效范围外直接沿用底图。
    for row in range(0, len(region), 128):
        rows = slice(row, row + 128)
        rgb = base[rows, :, :3]
        part = sums[rows]
        active = (region[rows] > 0) & (part[:, :, 3] > 0)
        if not active.any():
            continue
        value = part[active]
        target = value[:, :3] / value[:, 3:]
        before = rgb[active]
        amount = region[rows][active, None] / 255.0
        after = np.rint(before + (target - before) * amount).astype("u1")
        rgb[active] = after
        changed += int(np.count_nonzero(np.any(before != after, axis=1)))
        covered += len(before)
    check(covered, "没有来源覆盖可写区域，请核对权重与选区")
    check(base.shape[:2] == approved_size(a), "写入前再次核实目标图幅")
    save(a.out, base, profile)
    return {"output": str(a.out), "sources": len(a.source), "covered": covered, "changed": changed}


def audit(a):
    base, profile = load(a.base)
    candidate, other_profile = load(a.candidate, shape=base.shape)
    check(base.shape == candidate.shape and profile == other_profile, "颜色通道数或色彩配置不一致")
    region, veto = gate(a.region, base.shape, a.protect)
    valid = load(a.valid, True, base.shape)[0] > 0 if a.valid else np.ones_like(veto)
    check(np.any(valid & (region > 0)), "蒙版没有覆盖有效纹素")
    diff = np.any(candidate[:, :, :3] != base[:, :, :3], axis=-1)
    outside = int((diff & valid & (region == 0)).sum())
    protected = int((diff & veto).sum())
    transparency = int(np.count_nonzero(alpha(base) != alpha(candidate)))
    inside = int((diff & valid & (region > 0)).sum())
    # Visibility is an independent constraint, even within one material. Gutter
    # dilation is not a visibility failure. Never infer visibility from base alpha.
    hidden = eligible = None
    if getattr(a, "visible", None) is not None:
        visible = load(a.visible, True, base.shape)[0] > 0
        eligible = int((visible & valid & (region > 0)).sum())
        hidden = int((diff & valid & ~visible).sum())
    outer_pad = int((diff & ~valid & (region == 0)).sum())
    inner_pad = int((diff & ~valid & (region > 0)).sum())
    return dict(valid_pixels=int(valid.sum()), changed_valid=inside + outside,
                inside_valid=inside, outside_valid=outside, protected_changed=protected,
                outside_region=outside + outer_pad, alpha_changed=transparency,
                padding_changed=inner_pad + outer_pad, inside_padding=inner_pad,
                outside_padding=outer_pad, visible_target_pixels=eligible,
                outside_visible=hidden, bounds_ok=not (outside or protected or transparency or hidden))


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="action", required=True)
    for name, fn, args, desc in (
        ("stencil", stencil, "sample region out", "投射采样与接收区生成灰度蒙版"),
        ("apply", apply_patch, "base before after region out", "将局部颜色差值写入新图集"),
        ("mix", mix_sources, "base region out", "按分区权重混合已对齐的基础色，保留未覆盖的底图"),
        ("audit", audit, "base candidate region", "核对修改范围、透明度及留边"),
    ):
        sub = commands.add_parser(name, help=desc)
        sub.set_defaults(run=fn)
        for key in args.split():
            sub.add_argument(key, type=Path)
        sub.add_argument("--protect", type=Path, action="append", default=[], help="禁止修改的灰度图，可重复")
        sub.add_argument("--valid", type=Path, help="灰度有效区，制图时限制写入，核验时分开统计留边")
        if name in ("apply", "mix"):
            sub.add_argument("--uv-approval", type=Path, help="用户已确认本版的记录")
            sub.add_argument("--model", type=Path, help="本次使用的原始送审模型")
            sub.add_argument("--atlas", help="本次实际目标图集名")
        if name == "audit":
            sub.add_argument("--visible", type=Path, help="本次投射可见区的灰度图，非零表示可见")
        elif name == "stencil":
            sub.add_argument("--coverage", type=Path, help="采样覆盖图，提供后替代采样 Alpha")
            sub.add_argument("--levels", type=float, nargs=2, metavar=("ZERO", "FULL"),
                             help="亮度从不选到全选的端点，可反向")
        elif name == "mix":
            sub.add_argument("--source", nargs=2, action="append", required=True, type=Path,
                             metavar=("IMAGE", "WEIGHT"), help="候选基础色和相对权重灰度图，可重复")
        elif name == "apply":
            sub.add_argument("--lookup", type=Path, help="图集与画布的坐标对应 NPZ")
            sub.add_argument("--limit", type=float, help="回填前可选的 RGB 各通道差值上限")

    a = cli.parse_args(argv)
    try:
        result = a.run(a)
    except (ValueError, OSError, KeyError, TypeError, AttributeError, EOFError, zipfile.BadZipFile) as err:
        cli.error(str(err))
    print(json.dumps(result, ensure_ascii=False))
    return 0 if result.get("bounds_ok", True) else 1


if __name__ == "__main__":
    sys.exit(main())
