"""单件图片灰模的离线范围检查。无网络调用，也没有授权或执行选项。"""
import hashlib
import json
import sys
from pathlib import Path


def unique_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("重复字段")
        result[key] = value
    return result


def label(value):
    return isinstance(value, str) and 0 < len(value) <= 160 and value == value.strip()


def review(plan):
    if not isinstance(plan, dict):
        raise ValueError("需要单件方案")
    if any(k in plan for k in ("task_id", "pending_key", "submission_unknown", "creation_tool")):
        if label(plan.get("task_id")):
            return {"status": "lookup_only", "by": "task_id"}
        if label(plan.get("pending_key")) and plan.get("creation_tool") in (
            "tripo_image_to_model", "tripo_multiview_to_model"
        ):
            return {"status": "lookup_only", "by": "original_tool_and_key"}
        return {"status": "pause_unresolved"}
    keys = {"part", "protect", "views", "confirmed_views", "model", "estimate", "cap"}
    if set(plan) != keys:
        raise ValueError("字段不匹配，仅支持单件无贴图图片方案")
    part, protected = plan["part"], plan["protect"]
    if not label(part) or not isinstance(protected, list) or not all(map(label, protected)):
        raise ValueError("检查目标和保护件")
    if part in protected:
        raise ValueError("不能修改保护件")
    views, checked = plan["views"], plan["confirmed_views"]
    if not isinstance(views, dict) or not views or not set(views) <= {"front","back","left","right","single"}:
        raise ValueError("视图方向无效")
    if len(views) > 1 and ("front" not in views or "single" in views):
        raise ValueError("多视图必须含正面，不能混用单图")
    if not all(map(label, views.values())) or len(set(views.values())) != len(views):
        raise ValueError("视图标识缺失或重复")
    if not isinstance(checked, list) or not all(map(label, checked)) or sorted(checked) != sorted(views):
        raise ValueError("输入方向仍需人工核对")
    if not label(plan["model"]) or plan["model"] == "待核对" or any(
        type(plan[k]) is not int or plan[k] < 0 for k in ("estimate","cap")
    ):
        return {"status": "verify_quote"}
    if plan["estimate"] > plan["cap"]:
        return {"status": "over_cap"}
    scope = dict(plan, protect=sorted(protected), confirmed_views=sorted(checked),
                 texture=False, count=1, channel="studio_mcp")
    fingerprint = hashlib.sha256(json.dumps(scope, sort_keys=True).encode()).hexdigest()
    return {"status": "await_user_confirmation", "scope_sha256": fingerprint,
            "tool": "tripo_multiview_to_model" if len(views) > 1 else "tripo_image_to_model",
            "texture": False, "count": 1, "estimate": plan["estimate"], "cap": plan["cap"]}


if __name__ == "__main__":
    try:
        if len(sys.argv) != 2:
            raise ValueError("需要一个本地 JSON 文件")
        data = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8-sig"), object_pairs_hook=unique_pairs)
        result = review(data)
    except (OSError, ValueError, RecursionError):
        result = {"status": "invalid_plan"}
    print(json.dumps(result))
    sys.exit(0 if result["status"] == "await_user_confirmation" else 2)
