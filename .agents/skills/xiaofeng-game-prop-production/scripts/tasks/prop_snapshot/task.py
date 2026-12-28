"""读取静态源面、逐角属性与材质路径。只写独立快照，不保存场景。"""
import hashlib
import json
from pathlib import Path
import runpy
import shutil
from tempfile import TemporaryDirectory

from blender_backend.job import TaskDefinition


def register():
    return TaskDefinition("prop_snapshot", "生产副本快照", "对照静态网格、切缝和逐角 UV", run)


def read_scene(bpy, source):
    suffix = source.suffix.lower()
    if suffix == ".blend":
        bpy.ops.wm.open_mainfile(filepath=str(source), load_ui=False, use_scripts=False)
    else:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        # FBX 导入可能解包图片，不能在原件旁生成 .fbm。
        with TemporaryDirectory() as staging:
            tmp = str(shutil.copyfile(source, Path(staging) / source.name))
            if suffix == ".fbx":
                result = bpy.ops.import_scene.fbx(filepath=tmp, use_anim=False, use_image_search=False)
            elif suffix == ".glb":
                result = bpy.ops.import_scene.gltf(filepath=tmp, merge_vertices=False, import_pack_images=True)
            else:
                raise ValueError("仅支持 .blend / .fbx / 自包含 .glb")
            if "FINISHED" not in result:
                raise ValueError("导入未完成")
    bpy.context.view_layer.update()


def digest(data):
    return hashlib.sha256(json.dumps(data, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def capture_samples(params, snap, scene, graph, scripts):
    """在已选静态网格上取双面首命中点。不含场景遮挡、材质透明和灯光。"""
    import numpy as np
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree
    vertex, tris = snap["v"], snap["f"]
    tree = BVHTree.FromPolygons(vertex.tolist(), tris.tolist(), all_triangles=True)
    width, height = params["grid"]
    options = params["cameras"]
    angles = params["views"]
    if min(width, height) <= 0 or width*height*(len(options)+len(angles)) > 4000000:
        raise ValueError("可见面检查最多 400 万条射线，请分批")
    axes = runpy.run_path(str(scripts / "asset_review.py"))["camera_projection"]
    cameras, observations, indices, points = [], [], [], []
    for name in options:
        camera = scene.objects.get(name)
        if camera is None or camera.type != "CAMERA" or camera.data.type not in {"PERSP", "ORTHO"}:
            raise ValueError(f"缺少透视或正交相机 {name}")
        _, _, _, vp, ray, _ = axes(scene, graph, camera, (width, height))
        cameras.append((dict(name=name, matrix=[list(r) for r in vp]), ray))
    center = (vertex.max(0)+vertex.min(0))/2
    span = float(np.linalg.norm(np.ptp(vertex, axis=0)))
    if not np.isfinite(span) or span <= 0:
        raise ValueError("场景尺寸异常")
    for az, el in angles:
        if not np.isfinite([az, el]).all() or not -90 <= el <= 90:
            raise ValueError("检查视角无效")
        a, b = np.radians([az, el])
        front = Vector((np.sin(a)*np.cos(b), -np.cos(a)*np.cos(b), np.sin(b)))
        right = Vector((np.cos(a), np.sin(a), 0))
        up = front.cross(right)
        step = span*1.02/min(width, height)
        eye = Vector(center)+front*span

        def beam(x, y, eye=eye, dx=right*step, dy=up*step, direction=-front):
            return eye+dx*(x+.5-width/2)+dy*(height/2-y-.5), direction, span*2

        cameras.append((dict(azimuth=az, elevation=el), beam))
    for i, (info, ray) in enumerate(cameras):
        start = len(indices)
        for y in range(height):
            for x in range(width):
                point, _, index, _ = tree.ray_cast(*ray(x, y))
                if index is not None:
                    indices.append(index)
                    observations.append(i)
                    points.append(tuple(point))
        info["samples"] = len(indices)-start
        if not info["samples"]:
            raise ValueError(f"视角 {i} 未命中选定网格")
    # 每个三角面只求一次逆。重心位置用于两版独立的 UV 插值。
    faces = vertex[tris]
    basis = (faces[:, 1:]-faces[:, :1]).transpose(0, 2, 1)
    weights = np.einsum("nij,nj->ni", np.linalg.pinv(basis)[indices],
                        points-faces[indices, 0])
    bary = np.column_stack((1-weights.sum(axis=1), weights))
    if not np.isfinite(bary).all() or bary.min() < -0.005:
        raise ValueError("采样存在异常重心坐标，请检查退化或极小三角面")
    bary = np.maximum(bary, 0)
    snap.update(tri=np.asarray(indices), bary=bary/bary.sum(1, keepdims=True), view=np.asarray(observations))
    return dict(grid=[width, height], views=[c[0] for c in cameras], scope="selected_meshes_first_hit")


def run(context, params):
    import bpy
    import numpy as np
    scripts = Path(__file__).resolve().parents[2]
    binding = runpy.run_path(str(scripts / "prop_binding.py"))["channel_info"]
    topo = runpy.run_path(str(scripts / "tasks/prop_topology/task.py"))
    source, out = Path(params["source"]), Path(params["out"])
    if (not source.is_absolute() or not source.is_file() or not out.is_absolute()
            or out.suffix.lower() != ".npz" or out.is_symlink() or out.exists()):
        raise ValueError("需要现有输入和独立的新 .npz 绝对路径")
    with source.open("rb") as stream:
        before = hashlib.file_digest(stream, "sha256").hexdigest()
    read_scene(bpy, source)
    requested = set(params.get("objects", []))
    meshes = sorted((o for o in bpy.context.scene.objects if o.type == "MESH"
                     and (not requested or o.name in requested)), key=lambda o: o.name)
    if not meshes or requested - {o.name for o in meshes}:
        raise ValueError("指定的源网格有缺失")
    graph = bpy.context.evaluated_depsgraph_get()
    rows, positions, indices, tex, polys, normals, edges, flags, loop_ids = [], [], [], [], [], [], [], [], []
    slots = []
    first_vertex = first_poly = first_loop = 0
    for obj in meshes:
        m = obj.data
        if not m.polygons or obj.mode != "OBJECT":
            raise ValueError(f"请在对象模式保存非空源网格 {obj.name}")
        m.calc_loop_triangles()
        matrix = np.array(obj.matrix_world, dtype=float)
        local = np.asarray([tuple(v.co) for v in m.vertices], dtype=float)
        positions.append(local @ matrix[:3, :3].T + matrix[:3, 3])
        edges.extend(tuple(i + first_vertex for i in e.vertices) for e in m.edges)
        flags.extend((e.use_seam, e.use_edge_sharp) for e in m.edges)
        triangles = m.loop_triangles
        indices.append(np.asarray([tuple(t.vertices) for t in triangles], dtype=np.int64) + first_vertex)
        loops = np.asarray([tuple(t.loops) for t in triangles], dtype=np.int64)
        loop_ids.append(loops + first_loop)
        polys.extend(t.polygon_index + first_poly for t in triangles)
        slots.extend(m.polygons[t.polygon_index].material_index for t in triangles)
        normals.append(np.asarray([tuple(x.vector) for x in m.corner_normals], dtype=float)[loops])
        key = params.get("uv_layer")
        layer = m.uv_layers.get(key) if key else next((q for q in m.uv_layers if q.active_render), None)
        if key and layer is None:
            raise ValueError(f"{obj.name} 缺少指定 UV 层 {key}")
        if layer:
            tex.append(np.asarray([tuple(l.uv) for l in layer.data], dtype=float)[loops])
        mats = []
        for slot in sorted({p.material_index for p in m.polygons}):
            mat = obj.material_slots[slot].material if slot < len(obj.material_slots) else None
            info = binding(mat, m, "Base Color") if mat else None
            mats.append(dict(slot=slot, name=mat.name if mat else None, base_color=info))
        row = topo["measure"](obj)
        evaluated = topo["evaluated_cost"](obj, graph) if obj.name in bpy.context.view_layer.objects else None
        locked = dict(
            positions=digest(local.tolist()), transform=digest(matrix.tolist()),
            faces=digest([tuple(p.vertices) for p in m.polygons]),
            smooth=digest([p.use_smooth for p in m.polygons]),
            assignments=digest([p.material_index for p in m.polygons]),
            groups=digest([[g.name for g in obj.vertex_groups],
                           [[(g.group, g.weight) for g in v.groups] for v in m.vertices]]),
            other_uv=digest([(q.name, [tuple(x.uv) for x in q.data]) for q in m.uv_layers
                             if not layer or q.name != layer.name]),
            parent=digest([obj.parent.name if obj.parent else None, obj.parent_type, obj.parent_bone]))
        row.update(first_face=first_poly, first_triangle=len(polys)-len(triangles),
                   evaluated_triangles=evaluated, locked=locked, uv=layer.name if layer else None,
                   render_uv=next((q.name for q in m.uv_layers if q.active_render), None),
                   materials=mats, modifiers=[x.type for x in obj.modifiers],
                   shape_keys=bool(m.shape_keys), uv_layers=len(m.uv_layers))
        rows.append(row)
        first_vertex += len(local)
        first_loop += len(m.loops)
        first_poly += len(m.polygons)
    snap = dict(v=np.vstack(positions), f=np.vstack(indices), poly=np.asarray(polys),
                loop=np.vstack(loop_ids), normals=np.vstack(normals), edges=np.asarray(edges),
                flags=np.asarray(flags, dtype=bool), slot=np.asarray(slots, dtype=np.int32))
    if len(tex) == len(meshes):
        snap["uv"] = np.vstack(tex)
    with source.open("rb") as stream:
        if before != hashlib.file_digest(stream, "sha256").hexdigest():
            raise ValueError("读取期间输入改变")
    meta = dict(schema=1, source_sha256=before, suffix=source.suffix.lower(), objects=rows,
                blender=bpy.app.version_string, scope="static_source_mesh")
    if params.get("cameras") or params.get("views"):
        if any(o["modifiers"] or o["shape_keys"] for o in rows):
            raise ValueError("可见面采样需已固定形变的静态副本")
        meta["sampling"] = capture_samples(params, snap, bpy.context.scene, graph, scripts)
    with out.open("xb") as stream:
        np.savez_compressed(stream, **snap, metadata=json.dumps(meta, ensure_ascii=False, allow_nan=False))
    return dict(snapshot=str(out), objects=len(rows), triangles=len(polys), source_sha256=before)
