"""稀疏 UV 修复的逐角预案。排布和实际回填须使用同一版坐标与原图。"""
import hashlib
import json
from pathlib import Path
import struct

from uv_approval import create_review, require_approval


SIZE = 4096
ATLAS = "repair-uv0"


def make_plan(snapshot, moves):
    """按宿主的单精度舍入，保留全部原始和目标角点以及以像素计的位移。"""
    def single(value):
        return struct.unpack("f", struct.pack("f", value))[0]

    uv = list(snapshot["uv"])
    for index, (dx, dy) in moves.items():
        i = int(index)
        uv[i] = [[single(u + dx / SIZE), single(v - dy / SIZE)] for u, v in uv[i]]
    return dict(schema="prop.repair-uv/1", size=SIZE, source=snapshot,
                moves={str(k): list(v) for k, v in moves.items()}, uv=uv)


def diagram(plan):
    """用可放大的左右对照图标出移动前后的位置，小面加定位圈。"""
    moves = plan["moves"]
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 2100 1130">',
             '<rect width="100%" height="100%" fill="#11171f"/>',
             '<g font-family="sans-serif" font-size="27" fill="#eaf1fa">',
             f'<text x="25" y="43">UV0 · {plan["size"]} px　共 {len(plan["uv"])} 面，'
             f'移动 {len(moves)} 面　灰线为保留面，彩色为移动面</text>']
    for left, title, color, faces in (
            (25, "原始位置", "#ff965e", plan["source"]["uv"]),
            (1075, "修复预案", "#48dfc5", plan["uv"])):
        parts += [f'<text x="{left}" y="92" fill="{color}">{title}</text>',
                  f'<g transform="translate({left} 110)" stroke="#8190a4" fill="none">',
                  '<rect width="1000" height="1000"/>']
        highlights = []
        for i, tri in enumerate(faces):
            xy = [(u * 1000, (1 - v) * 1000) for u, v in tri]
            points = " ".join(f"{x:.6f},{y:.6f}" for x, y in xy)
            if str(i) not in moves:
                parts.append(f'<polygon points="{points}"/>')
                continue
            x, y = (sum(axis) / 3 for axis in zip(*xy))
            highlights += [f'<polygon points="{points}"><title>#{i}</title></polygon>',
                           f'<circle cx="{x:.6f}" cy="{y:.6f}" r="5" fill="none"/>']
        parts += [f'<g stroke="{color}" fill="{color}" fill-opacity=".45" stroke-width="2">',
                  *highlights, '</g></g>']
    return "\n".join([*parts, '</g></svg>']).encode("utf-8")


def materials(plan):
    data = json.dumps(plan, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    summary = dict(plan_sha256=hashlib.sha256(data).hexdigest(), size=plan["size"],
                   triangles=len(plan["uv"]), moved_triangles=len(plan["moves"]),
                   uv_pairs_before=len(plan["source"]["pairs"]), uv_pairs=0)
    return {"plan": data, "preview": diagram(plan)}, summary


def write_review(model, out, plan):
    """只保存预案、图示和待用户审核的记录。"""
    files = {"plan": out / "repair-plan.json", "preview": out / "repair-uv.svg"}
    contents, summary = materials(plan)
    for key, path in files.items():
        with path.open("xb") as stream:
            stream.write(contents[key])
    review = create_review("repair", model, ATLAS, files, summary, out / "review.json")
    if review["model"]["sha256"] != plan["source"]["sha256"]:
        raise ValueError("生成预案时原始 GLB 已变化，请重新计算")
    return review


def approved_plan(receipt, model, plan):
    """先核实用户决定，再逐字节比对重新计算的预案和图示。"""
    review = require_approval(receipt, model, ATLAS, kind="repair")
    contents, summary = materials(plan)
    files = review["files"]
    if (review["model"]["sha256"] != plan["source"]["sha256"] or
            review["summary"] != summary or files.keys() != contents.keys() or
            any(Path(files[k]["path"]).read_bytes() != data for k, data in contents.items())):
        raise ValueError("当前修复预案与批准版本不符，请重新审核 UV")
    return review["review_id"]
