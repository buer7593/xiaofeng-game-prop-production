"""比较同机位成图。保留 RGB 选区检查，可按需附加 NVIDIA FLIP 证据。"""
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


def read_report(path, r=None):
    if r is None:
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


def frame_files(path, report):
    """Named view exports must identify both the image bytes and the rendering setup."""
    require(report.get("status", "passed") == "passed", "清单没有成功完成")
    files = {}
    require(isinstance(report.get("views"), list) and report["views"], "缺少同机位清单")
    for frame in report["views"]:
        name, filename, setup = frame["view"], frame["file"], frame["setup"]
        require(isinstance(name, str) and name.strip() and name not in files, "机位名称缺失或重复")
        require(isinstance(filename, str) and Path(filename).suffix.lower() == ".png"
                and not any(x in filename for x in ("/", "\\", ":")), "仅支持报告同目录 PNG")
        file = path.parent / filename
        require(file.is_file() and file.resolve().parent == path.parent.resolve()
                and digest(file) == frame["sha"], "图片缺失、越界或摘要不符")
        require(isinstance(setup, dict) and all(setup.get(k) for k in
                ("model", "cam", "lens", "lights", "world", "render")), "机位或渲染信息不全")
        files[name] = (file, setup)
    return files


def locked_images(a, b, allow_uv_change):
    before, after = decode(a), decode(b)
    if "frames" in before or "frames" in after:
        require(not allow_uv_change, "旧预览不含逐角 UV 身份，无法验证 UV 变更")
        before, after = read_report(a, before), read_report(b, after)
        require(after.get("baseline_sha256") == digest(a), "候选未锁定到指定报告")
        check_lock(before, after)
        old, new = before["origins"], after["origins"]
        meta = dict(before_size=bounds(before["bounds_min"], before["bounds_max"]),
                    after_size=bounds(after["bounds_min"], after["bounds_max"]),
                    changed_origins={n: [old.get(n), new.get(n)] for n in sorted(set(old) | set(new))
                                     if old.get(n) != new.get(n)})
        files = {v: (a.parent / (v + ".png"), b.parent / (v + ".png")) for v in LABELS}
        return files, before["resolution"], meta

    ga, gb = before.get("geometry"), after.get("geometry")
    require(isinstance(ga, dict) and isinstance(gb, dict), "需要预览报告或带几何摘要的成图清单")
    for key in ("geo", "mesh", "norm", "uv"):
        require(all(isinstance(d.get(key), str) and d[key].strip() for d in (ga, gb)),
                "缺少几何、面序、法线或 UV 摘要")
        if key != "uv" or not allow_uv_change:
            require(ga[key] == gb[key], "清单不匹配：" + key)
    for key in ("blender_version", "rig", "resolution"):
        require(before.get(key) == after.get(key), "清单不匹配：" + key)
    if "baseline_sha256" in after:
        require(after["baseline_sha256"] == digest(a), "候选基准报告不符")
    left, right = frame_files(a, before), frame_files(b, after)
    require(left.keys() == right.keys(), "机位集合不一致")
    files = {}
    for view, (path, setup) in left.items():
        require(setup == right[view][1], "模型姿态、机位、灯光或渲染设置不同：" + view)
        files[view] = path, right[view][0]
    return files, before.get("resolution"), {"uv_changed": ga["uv"] != gb["uv"],
                                             "layout_comparison": allow_uv_change}


def compare(a, b, regions, *, metric=None, allow_uv_change=False):
    from PIL import Image
    files, resolution, meta = locked_images(a, b, allow_uv_change)
    if regions is None and metric is not None:
        regions = {view: {} for view in files}
    require(isinstance(regions, dict) and regions and regions.keys() <= files.keys(), "指定有效视图")
    result, issues = {}, []
    for view, boxes in regions.items():
        require(isinstance(boxes, dict) and (boxes or metric is not None), "缺少待比较区域")
        result[view] = {}
        first, second = files[view]
        with Image.open(first) as old, Image.open(second) as new:
            require(old.size == new.size, "图片尺寸不一致")
            for image in (old, new):
                require(image.format == "PNG" and (resolution is None or list(image.size) == resolution)
                        and image.mode in ("RGB", "RGBA") and
                        ("A" not in image.getbands() or image.getchannel("A").getextrema() == (255,255)),
                        "需要相同尺寸的不透明预览")
            for label, spec in boxes.items():
                row = region_stats(old, new, spec)
                result[view][label] = row
                if row["passed"] is False:
                    issues.append([view, label])
            if metric is not None:
                metric.add(view, old, new, result[view])
    return dict(before_sha256=digest(a), after_sha256=digest(b), **meta,
                regions=result, issues=issues,
                protected_regions=sum(r["goal"] == "protect" for v in result.values() for r in v.values()),
                visual_review="required")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("baseline", "candidate", "regions", "output"):
        parser.add_argument(field, type=Path)
    parser.add_argument("--flip", action="store_true", help="同时记录 NVIDIA LDR-FLIP，不设及格线")
    parser.add_argument("--ppd", type=float, help="实际观看条件的每度像素数，省略时记录官方默认值")
    parser.add_argument("--window", nargs=2, type=int, metavar=("W", "H"), help="查找平均差异最大的像素窗口")
    parser.add_argument("--allow-uv-change", action="store_true", help="明确以 UV 布局为对比变量")
    args = parser.parse_args(argv)
    if not args.flip and (args.ppd is not None or args.window or args.regions == Path("-")):
        parser.error("观看条件、局部窗口或全视图简写 - 需要 --flip")
    if args.output.exists():
        raise FileExistsError(args.output)
    regions = None if args.regions == Path("-") else decode(args.regions)

    def run(metric=None):
        return compare(args.baseline, args.candidate, regions, metric=metric,
                       allow_uv_change=args.allow_uv_change)

    if args.flip:
        from tempfile import TemporaryDirectory
        from flip_review import FlipReview
        folder = args.output.with_name(args.output.name + ".flip")
        if folder.exists():
            raise FileExistsError(folder)
        with TemporaryDirectory(dir=args.output.parent) as stage:
            maps = Path(stage) / "maps"
            maps.mkdir()
            try:
                metric = FlipReview(maps, args.ppd, args.window)
            except (ImportError, OSError) as exc:
                parser.error(f"FLIP 未运行。请使用装有 flip-evaluator、NumPy、Pillow 的解释器。"
                             f"也可指定选区并去掉 FLIP 参数单独检查 RGB。{exc}")
            report = run(metric)
            report["flip"] = dict(metric.result, directory=folder.name, window_size=args.window)
            text = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
            maps.rename(folder)
    else:
        report = run()
        text = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
    with args.output.open("x", encoding="utf8") as stream:
        stream.write(text)
    if report["issues"]:
        raise SystemExit("指定保护区域超出容差，检查报告")


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    try:
        main()
    except (ValueError, KeyError, TypeError, OSError) as exc:
        raise SystemExit(f"未完成对照：{exc}") from exc
