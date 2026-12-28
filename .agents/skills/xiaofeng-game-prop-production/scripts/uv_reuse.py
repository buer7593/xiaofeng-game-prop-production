"""production.py 的白模共用、排布和送审子命令。"""
from pathlib import Path
from types import SimpleNamespace
import numpy as np

from prop_tools import backend, backend_root, digest
from uv_approval import read, require, store, create_review
from uv_share import evaluate, layout, spec_objects
from uv_sheet import draw


def load(path):
    from production import load_snapshot
    return load_snapshot(path)


def suggest(a):
    from uv_candidates import suggest as candidates
    raw = load(a.input)
    result = candidates(raw, a.size, repeat=a.repeat)
    result.update(source_sha256=raw["meta"]["source_sha256"], objects=spec_objects(raw),
                  status="candidates_only")
    store(a.out, result)
    print("候选", len(result["candidates"]), "组，另有旧绑定不同的结构候选",
          len(result["structure_candidates"]), "组。需结合原画检查主视、镜像和独占范围。")
    return 0


def validate_input(a):
    paths = (a.input, a.plan)
    before = {k: digest(k) for k in paths}
    snap, plan = load(a.input), read(a.plan)
    if a.model:
        require(digest(a.model) == snap["meta"]["source_sha256"], "模型和快照不对应")
        before[a.model] = snap["meta"]["source_sha256"]
    require(not a.out.is_symlink(), "需要独立的新目录")
    return snap, plan, before


def unchanged(before):
    require(all(digest(f) == checksum for f, checksum in before.items()), "处理期间输入版本已改变")


def compare_usage(summary, state, initial, spec):
    """分别报告复用联动、释放的旧占位和实得像素，不替画师选组或批准排布。"""
    effect = dict(linked_regions=[list(g["members"]) for g in spec.get("groups", [])],
                  baseline_kind="unavailable", released_follower_pixels=None,
                  unique_pixel_delta=None, priority_pixel_delta=None)
    summary["reuse_effect"] = effect
    if initial is None:
        return
    # evaluate(current, spec, initial) has already checked the mesh and seam
    # correspondence. A valid, independent layout cannot match new aliases yet.
    try:
        old, previous = evaluate(initial, spec)
    except ValueError:
        if not spec.get("groups"):
            summary["baseline"] = "原排布无法核实，不推断像素增减"
            return
        try:
            old, previous = evaluate(initial, dict(spec, groups=[]))
        except ValueError:
            summary["baseline"] = "旧占位未证实为独立或同组，不推断像素增减"
            return
    if old["blockers"] or summary["blockers"]:
        summary["baseline"] = "排布仍有阻断项，不推断像素增减"
        return
    start, end = old["levels"][0], summary["levels"][0]
    fields = ("coverage", "priority_pixels")
    summary["baseline"] = {k: start[k] for k in fields}
    for k in fields:
        if end[k] < start[k]:
            summary["warnings"].append(f"{k} 低于原版，请先比较取舍，不自动替换原版")
    shared = bool(previous["aliases"])
    effect["baseline_kind"] = "same_groups" if shared else "independent"
    # Trace followers via triangle ownership, not the island numbers of another
    # layout. A previously shared follower never releases another independent slot.
    followers = np.unique(previous["isl"][state["members"] > 0])
    effect["released_follower_pixels"] = 0 if shared else sum(
        start["island_pixels"][str(i)] for i in followers)
    effect["unique_pixel_delta"] = end["pixels"] - start["pixels"]
    if any(w > 1 for w in state["weights"].values()):
        effect["priority_pixel_delta"] = end["priority_pixels"] - start["priority_pixels"]


def emit(a, current, spec, initial, hashes, model, snap, packed=None):
    summary, state = evaluate(current, spec, initial)
    summary["source_sha256"] = current["meta"]["source_sha256"]
    summary["plan_sha256"] = hashes[a.plan]
    if packed:
        summary["packing"] = packed
    compare_usage(summary, state, initial, spec)

    if not model:
        summary["status"] = "simulation_only"
    unchanged(hashes)
    sheet = a.out/"parts.svg"
    draw(sheet, current, spec, state, summary)
    report = a.out/"metrics.json"
    store(report, summary)
    print(summary["status"], summary["original_islands"], "→", summary["unique_islands"],
          "覆盖", format(summary["levels"][0]["coverage"], ".2%"))
    for line in summary["blockers"]+summary["warnings"]:
        print(line)
    if summary["blockers"]:
        return 1
    if model:
        files = dict(plan=a.plan, metrics=report, sheet=sheet, snapshot=snap)
        if initial is not None:
            files["before"] = a.input if packed else a.before
        unchanged(hashes)
        require(digest(model) == current["meta"]["source_sha256"], "送审模型版本已变化")
        request = create_review("layout", model, spec["atlas"], files, summary, a.out/"review.json")
        print("仅待用户确认本版 UV", request["review_id"])
    else:
        print("只量测排布草案，不能据此制贴图。请在实际模型上回读。")
    return 0


def review(a):
    data, spec, hashes = validate_input(a)
    before = None
    if a.before:
        hashes[a.before] = digest(a.before)
        before = load(a.before)
    a.out.mkdir(parents=True, exist_ok=False)
    return emit(a, data, spec, before, hashes, a.model, a.input)


def pack(a):
    from production import capture
    original, spec, hashes = validate_input(a)
    require(bool(a.model) == bool(a.toolbox), "回写时同时给出 .blend 母版和可信后台底座")
    if a.model:
        require(a.model.suffix.lower() == ".blend", "只给 .blend 另存副本，其他格式先导入后重新 capture")
        root = backend_root(a.toolbox)
    result, packed = layout(original, spec)
    if a.refine:
        from uv_refine import polish
        result, comparison = polish(original, spec, result)
        packed = dict(first_trial=packed, **comparison)
    temp = dict(original, uv=result)
    check, _ = evaluate(temp, spec, before=original)
    unchanged(hashes)
    a.out.mkdir(parents=True, exist_ok=False)
    if not a.model or check["blockers"]:
        return emit(a, temp, spec, original, hashes, None, None, packed)
    out = (a.out/"uv_candidate.blend").absolute()
    archive = (a.out/"uv_candidate.npz").absolute()
    scripts = Path(__file__).resolve().parent
    names = spec_objects(original)
    # 补丁是作业临时文件，不携带模型贴图，不落入资产项目。
    from tempfile import TemporaryDirectory
    with TemporaryDirectory() as tmp:
        patch = Path(tmp)/"corners.npz"
        np.savez(patch, old=original["uv"], new=result, loop=original["loop"])
        backend(a.blender, root, scripts/"tasks", "prop_uv_copy",
                dict(source=str(a.model.resolve()), out=str(out), objects=names,
                     source_hash=hashes[a.model], patch=str(patch), digest=digest(patch)))
    capture(SimpleNamespace(source=out, out=archive, object=names, toolbox=root, blender=a.blender,
                            uv_layer=None, camera=[], view=[], grid=[160, 160]))
    hashes[archive] = digest(archive)
    saved = load(archive)
    require(np.array_equal(saved["uv"], result), "回读逐角 UV 不同，保留副本排查，禁止送审")
    return emit(a, saved, spec, original, hashes, out, archive, packed)


def add_commands(commands):
    c = commands.add_parser("candidates", help="基于网格和可选 UV，找共用候选，不依赖已绘贴图")
    c.add_argument("input", type=Path)
    c.add_argument("out", type=Path)
    c.add_argument("--size", type=int, default=1024)
    c.add_argument("--repeat", action="store_true", help="采样已确认整格重复时使用")
    c.set_defaults(reuse_action=suggest)
    for key, action, desc in [
            ("pack", pack, "全图排布，指定母版和后台时另存并回读 .blend"),
            ("review", review, "复核实际模型的整套 UV 并生成待人工确认的送审材料")]:
        p = commands.add_parser(key, help=desc)
        p.add_argument("input", type=Path)
        p.add_argument("plan", type=Path)
        p.add_argument("out", type=Path)
        p.add_argument("--model", type=Path, required=key == "review")
        if key == "pack":
            p.add_argument("--refine", action="store_true", help="可选 SciPy 全局精排，比较原占位与重排方案")
            p.add_argument("--toolbox", type=Path)
            p.add_argument("--blender", default="C:/Program Files/Blender Foundation/Blender 5.3/blender.exe")
        else:
            p.add_argument("--before", type=Path, help="可选原版快照，复核只排布的保护边界")
        p.set_defaults(reuse_action=action)
