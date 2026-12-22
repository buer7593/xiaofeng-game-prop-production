"""Blender backend task for this skill's static prop exporter."""
from pathlib import Path
import runpy

from blender_backend.job import TaskDefinition


def register():
    return TaskDefinition(task_id="xiaofeng_prop_export", display_name="小风道具导出",
                          description="静态 GLB 转 FBX，可选稀疏 UV 修复", handler=run)


def run(context, params):
    # A job can select an operation but cannot supply a script path.
    if set(params) - {"input_glb", "output_dir", "repair"} or type(params.get("repair", False)) is not bool:
        raise ValueError("Invalid export options")
    source = Path(params["input_glb"]).resolve(strict=True)
    dest = Path(params["output_dir"]).resolve()
    script = Path(__file__).resolve().parents[2] / (
        "repair_fbx.py" if params.get("repair") else "export_fbx.py")
    dest.mkdir(parents=True, exist_ok=False)
    context.log("运行技能内导出器", script=str(script), input_glb=str(source))
    runpy.run_path(str(script))["export"](source, dest, False)
    return {"script": str(script), "fbx": str(dest / "model.fbx")}
