"""Run individual prop operations with skill-local tasks. No stage manifest or live Unity writes."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
import uuid


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def validate(scripts, src, out):
    with src.open("rb") as stream:
        require(stream.read(4) == b"glTF", "Expected binary glTF")
    report = out / "gltf.json"
    subprocess.run(["node", scripts / "validate_gltf.mjs", src, report], check=True)
    require(read(report)["issues"]["numErrors"] == 0, "GLB validation failed")


def backend_root(toolbox):
    """Resolve a caller-supplied backend or the single compatible legacy installation."""
    root = toolbox.resolve(strict=True)
    entry = "backend/run_blender_task.py"
    if (root / entry).is_file():
        return root
    runners = [f for f in root.glob("Unity/Blender*/" + entry)
               if f.is_file() and f.resolve().is_relative_to(root)]
    require(len(runners) == 1,
            "Expected one trusted Blender backend. Pass its directory directly with --toolbox.")
    return runners[0].parent.parent


def backend(blender, root, tasks, task, params):
    job = "xiaofeng_prop_" + uuid.uuid4().hex
    runner = root / "backend/run_blender_task.py"
    require(runner.is_file() and (tasks / task / "task.py").is_file(), f"Task unavailable: {task}")
    subprocess.run([blender, "--background", "--factory-startup", "--disable-autoexec",
                    "--python-exit-code", "1", "--python-expr", "import sys; sys.dont_write_bytecode = True",
                    "--python", runner, "--", "--project-root", root,
                    "--tasks-root", tasks, "--job-id", job, "--task", task,
                    "--params-json", json.dumps(params)], check=True,
                   env={**os.environ, "PROP_PYTHON": sys.executable, "PYTHONDONTWRITEBYTECODE": "1"})
    receipt = root / "outputs" / job / "result.json"
    data = read(receipt)
    require(data.get("ok") is True and data["job_id"] == job and data["task_id"] == task,
            f"Check backend receipt: {receipt}")
    if task == "xiaofeng_prop_export" and params.get("repair") and "uv_approval" not in params:
        from uv_approval import review_at
        review = review_at(Path(params["output_dir"]) / "review.json")
        require(review["kind"] == "repair" and review["atlas"] == "repair-uv0"
                and review["model"]["path"] == params["input_glb"], "修复预案与原始 GLB 不符")
    print("Backend receipt:", receipt)


def handoff(scripts, src, out):
    # Only the paired static FBX + base colour path supported by this QA template.
    info = read(src / "export.json")
    require(len(info["objects"]) == 1 and info["material_count"] == 1 and info["textures"],
            "Use project-specific Unity QA for multiple meshes/materials or untextured assets")
    color = info["textures"][0]
    require(color["base_color"] and color["file"] == "texture_01.png" and
            digest(src / color["file"]) == color["sha256"], "Unverified BaseColor")
    # Older bundles do not supply this field. Keep the legacy offline handoff available.
    if "fbx_sha256" in info:
        require(digest(src / "model.fbx") == info["fbx_sha256"], "FBX hash mismatch")
    else:
        print("Legacy bundle without FBX hash. Audit the FBX separately.")
    (out / "export").mkdir()
    for name, expected in (("model.fbx", info.get("fbx_sha256")), ("texture_01.png", color["sha256"])):
        copy = out / "export" / name
        shutil.copyfile(src / name, copy)
        require(digest(copy) == (expected if expected is not None else digest(src / name)),
                f"Changed during handoff: {name}")
    runpy.run_path(str(scripts / "unity_qa.py"))["prepare"](out)
    print("Unity not_verified. Review generated scripts before UnityMCP use.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["validate", "export", "repair", "preview", "unity-plan", "topology"])
    parser.add_argument("--collection", action="append", default=[],
                        help="Source topology only. Select a scene collection recursively. Repeatable.")
    parser.add_argument("--match", type=Path, help="Preview only: lock to a prior 2.2 render.json")
    parser.add_argument("input", type=Path)
    parser.add_argument("out", type=Path, help="A new directory")
    parser.add_argument("--toolbox", type=Path, help="Trusted Blender backend directory or toolbox root")
    parser.add_argument("--blender", default="C:/Program Files/Blender Foundation/Blender 5.3/blender.exe")
    parser.add_argument("--no-record", action="store_true", help="Skip local asset case recording")
    parser.add_argument("--uv-approval", type=Path, help="仅 repair 使用，省略时只生成 UV 预案和审查图")
    args = parser.parse_args()
    src, out = args.input.resolve(strict=True), args.out.resolve()
    action = args.action
    require(not args.collection or action == "topology", "--collection requires topology")
    require(args.match is None or action == "preview", "--match requires preview")
    require(args.uv_approval is None or action == "repair", "--uv-approval requires repair")
    scripts = Path(__file__).resolve().parent
    if action == "unity-plan":
        require(src.is_dir() and not out.is_relative_to(src), "Specify export folder and separate output")
        out.mkdir(parents=True, exist_ok=False)
        return handoff(scripts, src, out)
    suffix = ".blend" if action in ("preview", "topology") else ".glb"
    require(src.is_file() and src.suffix.lower() == suffix, f"Expected {suffix}")
    if action != "validate":
        if args.toolbox is None:
            parser.error(f"{action} requires --toolbox pointing to a trusted backend or toolbox root")
        root = backend_root(args.toolbox)
    if args.uv_approval is not None:
        from uv_approval import require_approval
        receipt = args.uv_approval.resolve(strict=True)
        approved = require_approval(receipt, src, "repair-uv0", kind="repair")
    out.mkdir(parents=True, exist_ok=False)
    if action == "topology":
        before = digest(src)
        backend(args.blender, root, scripts / "tasks", "prop_topology",
                dict(blend=str(src), outdir=str(out), collections=args.collection))
        report = read(out / "topology.json")
        require(report["sha256"] == before == digest(src) and report["objects"],
                "Empty topology report or source changed")
        print(json.dumps(report["summary"], ensure_ascii=False))
        if report["summary"]["all_triangle_objects"]:
            print("注意：有源对象全部为三角面。请核实用途并检查母版，不能仅凭三角预算判定通过。")
        print("Source wireframe review required:", out / "topology.json")
        return
    if action == "preview":
        params = dict(blend=str(src), outdir=str(out))
        if args.match is not None:
            params["match"] = str(args.match.resolve(strict=True))
        backend(args.blender, root, scripts / "tasks", "prop_preview", params)
        report = read(out / "render.json")
        labels = {"front", "back", "side", "game", "product-preview"}
        require(report["sha256"] == digest(src) and len(report["frames"]) == len(labels) and
                {f["view"] for f in report["frames"]} == labels, "Incomplete preview or changed source")
        for frame in report["frames"]:
            require(digest(out / (frame["view"] + ".png")) == frame["sha256"], "Preview hash mismatch")
        return
    validate(scripts, src, out)
    if action == "validate":
        return
    pending = action == "repair" and args.uv_approval is None
    dest = out / ("review" if pending else "export")
    params = dict(input_glb=str(src), output_dir=str(dest), repair=action == "repair")
    if args.uv_approval is not None:
        params.update(uv_approval=str(receipt), uv_review_id=approved["review_id"])
    backend(args.blender, root, scripts / "tasks", "xiaofeng_prop_export", params)
    if pending:
        print("等待用户审核本版 UV，未回填或导出。", dest / "review.json")
        return
    for name in ("model.fbx", "model.blend"):
        require((dest / name).stat().st_size > 0, f"Empty {name}")
    info = read(dest / "export.json")
    require(digest(dest / "model.fbx") == info["fbx_sha256"], "Export FBX mismatch")
    for tex in info["textures"]:
        require(digest(dest / tex["file"]) == tex["sha256"], "Export texture mismatch")
    if action == "repair":
        stats = read(dest / "repair.json")
        require(stats["review_id"] == approved["review_id"], "导出版本与用户批准记录不符")
        require(stats["uv_pairs"] == 0 and stats["max_abs_delta_255"] <= 1, "Review UV transfer")
    print("Exported. Independently audit the final FBX:", dest / "model.fbx")
    if args.no_record:
        print("Skipped local asset case recording.")
        return
    try:
        casebook = runpy.run_path(str(scripts / "asset_cases.py"))
        entry = casebook["export_done"](src, dest, info, action)
        print("Local asset case:", entry["id"], entry["action"])
        if entry.get("pending"):
            print("Review affected evidence:", ", ".join(entry["pending"]))
    except Exception as exc:
        print("Asset exported, case recording failed:", type(exc).__name__,
              "Use asset_cases.py bundle on", dest, "--action", action,
              "after fixing local storage. Do not repeat the export.", file=sys.stderr)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
