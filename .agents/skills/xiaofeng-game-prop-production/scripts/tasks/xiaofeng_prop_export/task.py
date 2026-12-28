"""后台静态导出和稀疏 UV 修复任务。无批准凭证的修复只返回待审资料。"""
from pathlib import Path
import runpy

from blender_backend.job import TaskDefinition


def register():
    return TaskDefinition(task_id="xiaofeng_prop_export", display_name="小风道具导出",
                          description="静态 GLB 转 FBX，可选稀疏 UV 修复", handler=run)


def run(context, params):
    repair = params.get("repair", False)
    allowed = {"input_glb", "output_dir", "repair", "uv_approval", "uv_review_id"}
    if set(params) - allowed or type(repair) is not bool:
        raise ValueError("Invalid export options")
    receipt = None
    if "uv_approval" in params:
        value = params["uv_approval"]
        if not repair or not isinstance(value, str) or not value.strip():
            raise ValueError("仅修复任务接受 UV 批准记录路径")
        receipt = Path(value).resolve(strict=True)
        if not receipt.is_file():
            raise ValueError("UV 批准记录须为文件")
    expected = params.get("uv_review_id")
    if "uv_review_id" in params and (receipt is None or not isinstance(expected, str) or not expected):
        raise ValueError("审核编号仅可随批准记录一起核对")
    source = Path(params["input_glb"]).resolve(strict=True)
    dest = Path(params["output_dir"]).resolve()
    script = Path(__file__).resolve().parents[2] / ("repair_fbx.py" if repair else "export_fbx.py")
    dest.mkdir(parents=True, exist_ok=False)
    context.log("运行技能内道具任务", script=str(script), input_glb=str(source))
    export = runpy.run_path(str(script))["export"]
    if repair:
        export(source, dest, False, uv_approval=receipt, expected_id=expected)
        if receipt is None:
            return {"script": str(script), "review": str((dest / "review.json").resolve(strict=True))}
    else:
        export(source, dest, False)
    return {"script": str(script), "fbx": str(dest / "model.fbx")}
