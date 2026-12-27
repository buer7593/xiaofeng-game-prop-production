"""本地两阶段盲评。协调人保管私有目录，每次只交付当期匿名包。"""
import argparse
import hashlib
import io
import json
import math
import ntpath
from pathlib import Path, PureWindowsPath
import re
import secrets
import stat
import unicodedata

from PIL import Image


STAGES = ("visual", "technical")
_reserved = getattr(ntpath, "isreserved", lambda part: PureWindowsPath(part).is_reserved())


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def _path(value, *, relative=False):
    """禁止网络、设备、父目录跳转、备用数据流和链接（含 Windows 联接）。"""
    _check(isinstance(value, (str, Path)), "路径类型错误")
    raw = str(value)
    win = PureWindowsPath(raw)
    path = Path(raw)
    _check(raw and not win.drive.startswith("\\") and
           (not win.anchor or (not relative and path.is_absolute())) and
           (not relative or not path.is_absolute()), "需要安全的本地路径")
    for part in win.parts[1:] if win.anchor else win.parts:
        _check(not re.search(r'[<>:"|?*\x00-\x1f]', part) and not part.endswith((" ", "."))
               and not _reserved(part), "路径包含不安全的名称")
    if relative:
        _check(path.parts and "\\" not in raw, "图片使用清单旁的相对路径，分隔符用 /")
        return path
    path = path.absolute()
    for item in (*reversed(path.parents), path):
        try:
            info = item.lstat()
        except FileNotFoundError:
            break
        _check(not stat.S_ISLNK(info.st_mode) and
               not getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT,
               "拒绝链接或重解析点")
    return path.resolve()


def _new(value, *separate):
    dest = _path(value)
    _check(not dest.exists() and dest.parent.is_dir(), "输出必须全新，父目录须已存在")
    for other in separate:
        _check(not dest.is_relative_to(other) and not other.is_relative_to(dest),
               "私有目录、匿名包和结果必须分开")
    return dest


def _read(path):
    path = _path(path)
    _check(path.is_file(), "缺少普通文件")
    return path.read_bytes()


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _json(data):
    def unique(pairs):
        obj = dict(pairs)
        _check(len(obj) == len(pairs), "JSON 有重复键")
        return obj
    obj = json.loads(data.decode("utf-8-sig"), object_pairs_hook=unique)
    _check(isinstance(obj, dict), "需要 JSON 对象")
    return obj


def _write(path, obj):
    data = obj if isinstance(obj, bytes) else json.dumps(
        obj, ensure_ascii=False, indent=2, allow_nan=False).encode("utf-8")
    with path.open("xb") as stream:
        stream.write(data)
    return _sha(data)


def _lock(root, name, record):
    digest = _write(root / (name + ".json"), record)
    _write(root / (name + ".sha256"), digest.encode("ascii"))
    _check(_unlock(root, name)[1] == digest, "封存回读失败")
    return digest


def _unlock(root, name):
    data = _read(root / (name + ".json"))
    digest = _sha(data)
    _check(_read(root / (name + ".sha256")) == digest.encode("ascii"), "私有记录有变动")
    return _json(data), digest


def _label(value):
    _check(isinstance(value, str) and re.fullmatch(r"[\w-]+", value), "请使用简短中性标签")
    return unicodedata.normalize("NFKC", value).casefold()


def _number(value):
    try:
        valid = type(value) in (float, int) and math.isfinite(value)
    except OverflowError:
        valid = False
    _check(valid, "需要有限数值")
    return value


def _validate(spec):
    _check({"author", "versions"} <= set(spec) <= {"author", "versions", "rubric", "metrics"},
           "清单字段错误")
    _label(spec["author"])
    versions = spec["versions"]
    _check(isinstance(versions, dict) and len(versions) >= 2, "至少两个版本")
    if "metrics" in spec:
        metrics = spec["metrics"]
        _check(isinstance(metrics, dict) and set(metrics) == set(versions), "技术数字缺少版本")
        fields = None
        for values in metrics.values():
            _check(isinstance(values, dict) and values and
                   len({_label(k) for k in values}) == len(values), "指标名称缺失或重复")
            _check(fields is None or fields == set(values), "技术指标口径不齐")
            fields = set(values)
            for v in values.values():
                _number(v)
    rubrics = spec.get("rubric", {})
    _check(isinstance(rubrics, dict) and set(rubrics) <= set(STAGES), "评分阶段错误")
    for stage in STAGES:
        dims = rubrics.setdefault(stage, ["总评"])
        _check(isinstance(dims, (dict, list)) and dims and
               len({_label(k) for k in dims}) == len(dims), "评分维度缺失或重复")
        if isinstance(dims, dict):
            _check(all(_number(w) > 0 for w in dims.values()), "权重应为正数")
        roles = None
        for name, groups in versions.items():
            _check(name.strip() and isinstance(groups, dict) and set(groups) == set(STAGES),
                   "每版都要有观感和技术组")
            group = groups[stage]
            _check(isinstance(group, dict) and group and
                   len({_label(k) for k in group}) == len(group), "图片角色缺失或重复")
            _check(roles is None or roles == set(group), "各版同阶段图片角色不一致")
            roles = set(group)
            for src in group.values():
                _check(isinstance(src, str), "仅接收图片路径")
                _path(src, relative=True)
    return rubrics


def _png(data):
    with Image.open(io.BytesIO(data), formats=("JPEG", "PNG")) as image:
        # PNG 的 IHDR 位深字段。部分 16 位 RGB 文件会被 Pillow 解码为 8 位 RGB。
        _check(not getattr(image, "is_animated", False) and
               image.mode in ("L", "LA", "P", "RGB", "RGBA") and
               (image.format != "PNG" or data[24] <= 8), "需要单帧、每通道至多 8 位的图片")
        image.load()
        _check(image.getexif().get(274, 1) == 1, "请提供无需按 EXIF 旋转的图片")
        pixels = image.convert("RGBA").tobytes()
        clean = Image.frombytes("RGBA", image.size, pixels)
    out = io.BytesIO()
    clean.save(out, format="PNG")
    with Image.open(out) as result:
        _check(not result.info and result.tobytes() == pixels, "匿名图片回读失败")
    return out.getvalue()


def _snapshot(folder, stage, codes, versions, rubric, base, sources, metrics):
    folder.mkdir()
    images, items, hashes, sizes = {}, {}, {}, {}
    # 按随机号写入，避免目录顺序沿用版本顺序。角色不参与路径拼接。
    for name, code in sorted(codes.items(), key=lambda pair: pair[1]):
        images[code] = {}
        items[code] = {"scores": dict.fromkeys(rubric), "comment": ""}
        for index, (role, src) in enumerate(sorted(versions[name][stage].items()), 1):
            data = _read(base / src)
            digest = _sha(data)
            _check(sources.setdefault(src, digest) == digest, "准备期间来源变化")
            filename = f"{code}_{index}.png"
            png = _png(data)
            with Image.open(io.BytesIO(png)) as img:
                _check(sizes.setdefault(role, img.size) == img.size, "同一角色图片的画幅不一致")
            hashes[filename] = _write(folder / filename, png)
            images[code][role] = filename
    manifest = dict(stage=stage, images=images, rubric=rubric)
    if stage == "technical" and metrics:
        manifest["metrics"] = {code: dict(sorted(metrics[name].items()))
                               for name, code in sorted(codes.items(), key=lambda pair: pair[1])}
    hashes["images.json"] = _write(folder / "images.json", manifest)
    hashes["scores.json"] = _write(folder / "scores.json", dict(reviewer="", items=items))
    return hashes


def _inventory(folder, hashes):
    _check({p.name for p in _path(folder).iterdir()} == set(hashes), "匿名包文件增减")
    for name, digest in hashes.items():
        _check(_sha(_read(folder / name)) == digest, "匿名包已变动")


def _release(src, dest, hashes):
    dest.mkdir()
    for name, digest in hashes.items():
        data = _read(src / name)
        _check(_sha(data) == digest, "私有证据已变动")
        _write(dest / name, data)
    _inventory(dest, hashes)


def prepare(spec, private, visual):
    """生成私有证据和两个独立号表。只向外释放观感包。"""
    spec, root = _path(spec), _new(private)
    visual = _new(visual, root)
    data = _read(spec)
    plan = _json(data)
    rubric = _validate(plan)
    versions = plan["versions"]
    numbers = iter(secrets.SystemRandom().sample(range(10000000, 100000000), 2 * len(versions)))
    codes = {stage: {v: str(next(numbers)) for v in versions} for stage in STAGES}
    root.mkdir(mode=0o700)
    sources = {}
    packages = {stage: _snapshot(root / stage, stage, codes[stage], versions,
                                 rubric[stage], spec.parent, sources, plan.get("metrics")) for stage in STAGES}
    digest = _lock(root, "mapping", dict(spec=str(spec), spec_sha256=_sha(data), sources=sources,
                                        codes=codes, packages=packages, visual=str(visual)))
    _release(root / "visual", visual, packages["visual"])
    return digest


def _scores(submission, author, codes, rubric):
    _check(set(submission) == {"reviewer", "items"} and
           _label(submission["reviewer"]) != _label(author), "需独立评审署名，不能自评")
    items = submission["items"]
    _check(isinstance(items, dict) and set(items) == set(codes.values()), "匿名号不全或串组")
    for row in items.values():
        _check(isinstance(row, dict) and set(row) == {"scores", "comment"} and
               isinstance(row["comment"], str) and row["comment"].strip(), "缺少人工意见")
        scores = row["scores"]
        _check(isinstance(scores, dict) and set(scores) == set(rubric), "评分维度不符")
        for value in scores.values():
            _number(value)


def _verify(root, sealed):
    mapping, previous = _unlock(root, "mapping")
    spec = _path(mapping["spec"])
    data = _read(spec)
    _check(_sha(data) == mapping["spec_sha256"], "清单已变化")
    plan = _json(data)
    rubric = _validate(plan)
    for src, digest in mapping["sources"].items():
        _check(_sha(_read(spec.parent / _path(src, relative=True))) == digest, "来源图片已变化")
    for stage in STAGES:
        _inventory(root / stage, mapping["packages"][stage])
    public = [_path(mapping["visual"])]
    _inventory(public[0], mapping["packages"]["visual"])
    reviews = {}
    for stage in STAGES[:sealed]:
        record, digest = _unlock(root, stage)
        _check(record["previous"] == previous, "封分顺序或记录不符")
        raw = _read(record["source"])
        _check(_sha(raw) == record["sha256"], "提交的评分已变化")
        submission = _json(raw)
        _scores(submission, plan["author"], mapping["codes"][stage], rubric[stage])
        _check(submission == record["submission"], "评分与封存副本不符")
        reviews[stage] = submission
        previous = digest
        if stage == "visual":
            public.append(_path(record["technical"]))
            _inventory(public[-1], mapping["packages"]["technical"])
    return mapping, plan["author"], rubric, public, previous, reviews


def _seal(private, scores, stage, technical=None):
    root = _path(private)
    mapping, author, rubric, public, previous, _ = _verify(root, STAGES.index(stage))
    scores = _path(scores)
    raw = _read(scores)
    submission = _json(raw)
    _scores(submission, author, mapping["codes"][stage], rubric[stage])
    record = dict(previous=previous, source=str(scores), sha256=_sha(raw), submission=submission)
    if stage == "visual":
        dest = _new(technical, root, *public)
        record["technical"] = str(dest)
    digest = _lock(root, stage, record)
    if stage == "visual":
        _release(root / "technical", dest, mapping["packages"]["technical"])
    return digest


def seal_visual(private, scores, technical):
    return _seal(private, scores, "visual", technical)


def seal_technical(private, scores):
    return _seal(private, scores, "technical")


def reveal(private, output):
    root = _path(private)
    mapping, _, rubric, public, digest, reviews = _verify(root, 2)
    result = {}
    for stage in STAGES:
        for version, code in mapping["codes"][stage].items():
            row = reviews[stage]["items"][code]
            entry = dict(code=code, reviewer=reviews[stage]["reviewer"], **row)
            weights = rubric[stage]
            if isinstance(weights, dict):
                scale = max(weights.values())
                normalized = {k: w / scale for k, w in weights.items()}
                total = math.fsum(normalized.values())
                entry["weighted_mean"] = math.fsum(row["scores"][k] * (w / total)
                                                   for k, w in normalized.items())
            result.setdefault(version, {})[stage] = entry
    return _write(_new(output, root, *public), dict(seal_sha256=digest, rubric=rubric, versions=result))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(required=True)
    for action, fields in ((prepare, "spec private visual"), (seal_visual, "private scores technical"),
                           (seal_technical, "private scores"), (reveal, "private output")):
        command = sub.add_parser(action.__name__.replace("_", "-"))
        for field in fields.split():
            command.add_argument(field)
        command.set_defaults(action=action)
    args = vars(parser.parse_args(argv))
    action = args.pop("action")
    try:
        print(action(**args))
    except (ValueError, OSError, OverflowError, Image.DecompressionBombError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
