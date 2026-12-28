"""Optional same-frame LDR-FLIP evidence. No ranking, pass threshold or network calls."""
import hashlib
import importlib.metadata
import io
import math
from pathlib import Path
import time


def check_srgb(image):
    """The native extension expects display sRGB, not arbitrary PNG sample values."""
    with Path(image.filename).open("rb") as stream:
        header = stream.read(26)
    if header[24:26] not in (b"\x08\x02", b"\x08\x06") or image.is_animated:
        raise ValueError("FLIP 需要单帧 8 位 RGB 或不透明 RGBA 成图")
    if "icc_profile" in image.info:
        from PIL import ImageCms
        profile = ImageCms.ImageCmsProfile(io.BytesIO(image.info["icc_profile"]))
        if "srgb" not in ImageCms.getProfileName(profile).lower():
            raise ValueError("请先将两张成图各自转换到相同的 sRGB 显示空间")
    if "gamma" in image.info and not math.isclose(image.info["gamma"], 1 / 2.2, abs_tol=1e-5):
        raise ValueError("图像声明的传递曲线与 sRGB 不符")
    if image.mode == "RGB" and "transparency" in image.info:
        raise ValueError("带透明色键的图像应先按相同背景合成")


def strongest(field, size):
    """Find the largest window mean using rolling column sums, without a second full-size image."""
    import numpy as np
    w, h = size
    rows, cols = field.shape
    if not (0 < w <= cols and 0 < h <= rows):
        raise ValueError("局部窗口必须在当前画幅内")
    col = field[:h].sum(axis=0, dtype=np.float64)
    prefix = np.empty(cols + 1, dtype=np.float64)
    prefix[0] = 0
    best = -1.0
    for y in range(rows - h + 1):
        if y:
            col -= field[y - 1]
            col += field[y + h - 1]
        np.cumsum(col, out=prefix[1:])
        sums = prefix[w:] - prefix[:-w]
        x = int(sums.argmax())
        if sums[x] > best:
            best = float(sums[x])
            box = [x, y, x + w, y + h]
    return {"box": box, "mean": best / (w * h)}


def statistics(field):
    import numpy as np
    y, x = np.unravel_index(field.argmax(), field.shape)
    return {"mean": float(field.mean(dtype=np.float64)), "peak": float(field[y, x]),
            "peak_xy": [int(x), int(y)] if field[y, x] > 0 else None}


def save_png(array, root, name):
    from PIL import Image
    file = root / name
    with file.open("xb") as stream:
        Image.fromarray(array).save(stream, format="PNG")
    return {"file": name, "sha256": hashlib.sha256(file.read_bytes()).hexdigest()}


class FlipReview:
    """Run NVlabs flip-evaluator only on caller-validated pairs and predeclared ROIs."""

    def __init__(self, directory, ppd=None, window=None):
        import flip_evaluator
        import numpy
        if ppd is not None and not (math.isfinite(ppd) and ppd > 0):
            raise ValueError("每度像素数必须是有限正数")
        self.evaluate = flip_evaluator.evaluate
        self.directory = directory
        self.ppd = ppd
        self.window = window
        self.result = {
            "metric": "LDR-FLIP", "version": importlib.metadata.version("flip-evaluator"),
            "display": "sRGB", "ppd_source": "library" if ppd is None else "specified",
            "mean": "float64 over native error map", "map_range": [0, 1],
            "numeric_scale": 65535, "views": {}, "interpretation": "difference_only",
        }

    def add(self, view, old, new, regions):
        import numpy as np
        start = time.perf_counter()
        for image in (old, new):
            check_srgb(image)
        if old.info.get("icc_profile") != new.info.get("icc_profile"):
            raise ValueError("色彩配置不一致，请先统一到相同的 sRGB 显示空间")
        if self.window and not all(0 < n <= extent for n, extent in zip(self.window, old.size)):
            raise ValueError("局部窗口必须在当前画幅内")
        a, b = [np.array(im.convert("RGB"), dtype=np.float32) / np.float32(255) for im in (old, new)]

        def evaluate(color):
            # Separate parameter dictionaries: native interfaces can update their arguments.
            args = {} if self.ppd is None else {"ppd": self.ppd}
            field, mean, used = self.evaluate(a, b, "LDR", inputsRGB=True, applyMagma=color,
                                              computeMeanError=True, parameters=args)
            if (field.shape != a.shape[:2] + (3 if color else 1,) or
                    not np.isfinite(field).all() or field.min() < 0 or field.max() > 1):
                raise ValueError("官方 FLIP 返回的误差图无效")
            return field, float(mean), float(used["ppd"])

        raw, reported, ppd = evaluate(False)
        color, _, actual = evaluate(True)
        if not math.isfinite(ppd) or ppd <= 0 or ppd != actual:
            raise ValueError("两次 FLIP 计算采用的观看条件不一致")
        field = raw[:, :, 0]
        stats = statistics(field)
        stats.update(ppd=ppd, size=list(old.size), api_mean=reported, regions={})
        if self.window and stats["peak"] > 0:
            stats["window"] = strongest(field, self.window)
        for key, row in regions.items():
            x, y, x1, y1 = row["box"]
            item = statistics(field[y:y1, x:x1])
            if item["peak_xy"] is not None:
                item["peak_xy"][0] += x
                item["peak_xy"][1] += y
            stats["regions"][key] = dict(item, goal=row["goal"], box=row["box"])
        # Use indices for paths. View labels may contain characters reserved by the file system.
        stem = str(len(self.result["views"]) + 1)
        stats["heatmap"] = save_png(np.rint(color * 255).astype("uint8"), self.directory, stem + ".png")
        numeric = np.rint(field.astype(np.float64) * 65535).astype("uint16")
        stats["error16"] = save_png(numeric, self.directory, stem + "-error16.png")
        stats["seconds"] = time.perf_counter() - start
        self.result["views"][view] = stats
