"""比较同一预览棚下的两份五视图。只读报告与 PNG，按需通过 Pillow 比较区域。"""
import argparse
import hashlib
import json
import math
from pathlib import Path

LABELS = ("product-preview", "front", "side", "back", "game")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def decode(path):
    def unique(pairs):
        d = dict(pairs)
        require(len(d) == len(pairs), "重复键")
        return d
    return json.loads(path.read_text(encoding="utf-8-sig"), object_pairs_hook=unique)


def bounds(lo, hi):
    for v in (lo, hi):
        require(isinstance(v, list) and len(v) == 3 and all(
            type(x) in (float, int) and math.isfinite(x) for x in v), "包围盒数据无效")
    sizes = [b - a for a, b in zip(lo, hi)]
    require(min(sizes) >= 0 and max(sizes) > 0 and math.isfinite(max(sizes)), "包围盒尺寸无效")
    return sizes


def frame_bounds(lo, hi, baseline=None):
    bounds(lo, hi)
    if baseline is not None:
        lo, hi = baseline["rig"]["low"], baseline["rig"]["high"]
    span = max(bounds(lo, hi))
    center = [(a + b) * .5 for a, b in zip(lo, hi)]
    return lo, hi, center, span


def read_report(path):
    r = decode(path)
    require(r.get("status") == "passed" and r.get("rig", {}).get("schema") == 1,
            "请用 2.2 预览重新生成带取景信息的基准报告")
    require(r["resolution"] == [768, 768], "画幅不符")
    bounds(r["bounds_min"], r["bounds_max"])
    bounds(r["rig"]["low"], r["rig"]["high"])
    require([f["view"] for f in r["frames"]] == list(LABELS), "缺少或重复视图")
    for frame in r["frames"]:
        file = path.parent / (frame["view"] + ".png")
        require(file.is_file() and digest(file) == frame["sha256"], "缺少视图或图片摘要不符")
    return r


def check_lock(before, after):
    require(before["blender_version"] == after["blender_version"], "Blender 版本不同")
    require(before["rig"] == after["rig"], "取景、照明或色彩设置发生变化")
    for old, new in zip(before["frames"], after["frames"]):
        for field in ("view", "position", "rotation", "projection", "lens", "ortho_scale"):
            require(old[field] == new[field], "相机参数不一致：" + field)


def region_stats(a, b, spec):
    # 参考场景工具 image_compare 的归一化区域，改用 RGB 差，避免等亮色差漏检。
    from PIL import ImageChops, ImageStat
    require(a.size == b.size, "图片尺寸不一致")
    require(isinstance(spec, dict) and set(spec) <= {"box", "goal", "tolerance"}, "区域字段无效")
    rect, goal, tol = spec["box"], spec["goal"], spec.get("tolerance", 0)
    require(goal in ("protect", "observe") and type(tol) in (float, int)
            and 0 <= tol <= 255 and (goal == "protect" or "tolerance" not in spec), "区域目标或容差无效")
    require(isinstance(rect, list) and len(rect) == 4 and all(
        type(x) in (float, int) and 0 <= x <= 1 for x in rect), "区域坐标无效")
    box = tuple(round(x * size) for x, size in zip(rect, a.size * 2))
    require(box[0] < box[2] and box[1] < box[3], "区域为空")
    delta = ImageChops.difference(a.crop(box).convert("RGB"), b.crop(box).convert("RGB"))
    peak = max(high for _, high in delta.getextrema())
    return dict(box=box, goal=goal, peak=peak, mae=sum(ImageStat.Stat(delta).mean) / 3,
                tolerance=tol if goal == "protect" else None,
                passed=peak <= tol if goal == "protect" else None)


def compare(a, b, regions):
    from PIL import Image
    before, after = read_report(a), read_report(b)
    require(after.get("baseline_sha256") == digest(a), "候选未锁定到指定报告")
    check_lock(before, after)
    require(isinstance(regions, dict) and regions and set(regions) <= set(LABELS), "指定有效视图")
    result, issues = {}, []
    for view, boxes in regions.items():
        require(isinstance(boxes, dict) and boxes, "缺少待比较区域")
        result[view] = {}
        with Image.open(a.parent / (view + ".png")) as old, Image.open(b.parent / (view + ".png")) as new:
            for image in (old, new):
                require(image.format == "PNG" and list(image.size) == before["resolution"]
                        and image.mode in ("RGB", "RGBA") and
                        ("A" not in image.getbands() or image.getchannel("A").getextrema() == (255,255)),
                        "需要相同尺寸的不透明预览")
            for label, spec in boxes.items():
                row = region_stats(old, new, spec)
                result[view][label] = row
                if row["passed"] is False:
                    issues.append([view, label])
    def dims(r):
        return bounds(r["bounds_min"], r["bounds_max"])
    old, new = before["origins"], after["origins"]
    moved = {n: [old.get(n), new.get(n)] for n in sorted(set(old) | set(new))
             if old.get(n) != new.get(n)}
    return dict(before_sha256=digest(a), after_sha256=digest(b), before_size=dims(before),
                after_size=dims(after), changed_origins=moved, regions=result, issues=issues,
                protected_regions=sum(r["goal"] == "protect" for v in result.values() for r in v.values()),
                visual_review="required")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("baseline", "candidate", "regions", "output"):
        parser.add_argument(field, type=Path)
    args = parser.parse_args()
    report = compare(args.baseline, args.candidate, decode(args.regions))
    with args.output.open("x", encoding="utf8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
    if report["issues"]:
        raise SystemExit("指定保护区域超出容差，检查报告")
