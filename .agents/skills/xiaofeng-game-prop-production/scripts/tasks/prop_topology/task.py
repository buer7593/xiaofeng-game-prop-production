"""只读统计已保存的源网格。折算三角数与实际布线分开记录。"""
from collections import Counter
import hashlib
import json
from pathlib import Path

from blender_backend.job import TaskDefinition


def register():
    return TaskDefinition("prop_topology", "源模型布线核对", "读取原始面类型和三角预算参考值", run)


def measure(obj):
    mesh = obj.data
    sides = Counter(len(face.vertices) for face in mesh.polygons)
    total = sum(sides.values())
    mesh.calc_loop_triangles()
    counts = dict(triangles=sides[3], quads=sides[4], ngons=total-sides[3]-sides[4],
                  equivalent_triangles=len(mesh.loop_triangles))
    if not total:
        kind = "no_faces"
    elif total == sides[3]:
        kind = "all_triangles"
    elif total == sides[4]:
        kind = "all_quads"
    elif total == counts["ngons"]:
        kind = "all_ngons"
    else:
        kind = "mixed"
    return dict(object=obj.name, mesh=mesh.name, face_type=kind, **counts,
                triangulate_modifiers=[m.name for m in obj.modifiers if m.type == "TRIANGULATE"])


def evaluated_cost(obj, graph):
    # 读取依赖图的临时结果。原始网格统计不受修改器或共享实例影响。
    evaluated = mesh = None
    try:
        evaluated = obj.evaluated_get(graph)
        mesh = evaluated.to_mesh()
        if mesh is None:
            return None
        mesh.calc_loop_triangles()
        return len(mesh.loop_triangles)
    except (RuntimeError, ValueError):
        return None
    finally:
        if mesh is not None:
            evaluated.to_mesh_clear()


def costs(rows):
    by_data = {}
    unknown = []
    total = 0
    for row in rows:
        by_data.setdefault(row["mesh_id"], row["equivalent_triangles"])
        if row["evaluated_triangles"] is None:
            unknown.append(row["object"])
        else:
            total += row["evaluated_triangles"]
    return dict(unique_source_meshes=len(by_data), unique_source_triangles=sum(by_data.values()),
                evaluated_object_triangles=total if not unknown else None,
                evaluated_unknown=unknown, scope="selected_direct_mesh_objects",
                export_budget="verify_export_separately")


def run(context, params):
    import bpy
    src = Path(params["blend"])
    out = Path(params["outdir"]) / "topology.json"
    if not src.is_absolute() or not src.is_file() or src.suffix.lower() != ".blend":
        raise ValueError("需要已保存的 .blend 文件绝对路径")
    if not out.is_absolute() or out.exists() or out.is_symlink():
        raise ValueError("需要独立的新输出路径")
    names = params.get("collections", [])
    if not isinstance(names, list) or any(not isinstance(n, str) or not n.strip() for n in names):
        raise ValueError("集合名不能为空")
    with src.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    bpy.ops.wm.open_mainfile(filepath=str(src), load_ui=False, use_scripts=False)
    scene = bpy.context.scene
    selected = set()
    if names:
        groups = [scene.collection, *scene.collection.children_recursive]
        for name in names:
            found = [c for c in groups if c.name == name]
            if len(found) != 1:
                raise ValueError(f"当前场景集合不存在或重名：{name}")
            meshes = {o for o in found[0].all_objects if o.type == "MESH"}
            if not meshes:
                raise ValueError(f"指定集合没有网格：{name}")
            selected.update(meshes)
    else:
        selected.update(o for o in scene.objects if o.type == "MESH")
    if not selected:
        raise ValueError("未找到源网格")
    graph = bpy.context.evaluated_depsgraph_get()
    rows, data_ids = [], {}
    for o in sorted(selected, key=lambda item: item.name):
        row = measure(o)
        row["mesh_id"] = data_ids.setdefault(o.data.as_pointer(), len(data_ids))
        row["evaluated_triangles"] = (evaluated_cost(o, graph)
                                      if o.name in bpy.context.view_layer.objects else None)
        rows.append(row)
    summary = {k: sum(row[k] for row in rows)
               for k in ("triangles", "quads", "ngons", "equivalent_triangles")}
    summary.update(objects=len(rows), face_types=dict(Counter(r["face_type"] for r in rows)),
                   all_triangle_objects=[r["object"] for r in rows if r["face_type"] == "all_triangles"],
                   wireframe_review="required")
    summary.update(costs(rows))
    report = dict(source=src.name, sha256=digest, scene=scene.name, collections=names,
                  summary=summary, objects=rows)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, ensure_ascii=False)
    return dict(report=str(out), summary=summary)
