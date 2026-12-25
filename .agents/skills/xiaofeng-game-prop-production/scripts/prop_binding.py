"""道具专项约定。只检查用户指定的对象、贴图和 UV 层，不重连节点。"""
import hashlib
import json
import math
import re


def unique(pairs):
    result = {}
    for k, v in pairs:
        if k in result:
            raise ValueError(f"重复字段 {k}")
        result[k] = v
    return result


def fields(row, required, optional=()):
    if not isinstance(row, dict) or set(required) - set(row) or set(row) - set(required) - set(optional):
        raise ValueError(f"必填 {required}，可选 {optional}")


def name(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("名称不能为空")
    return value


def read_spec(path):
    spec = json.loads(path.read_text(encoding="utf-8-sig"), object_pairs_hook=unique)
    fields(spec, (), ("atlases", "bindings", "pivots"))
    if not spec or not all(isinstance(rows, list) and rows for rows in spec.values()):
        raise ValueError("专项检查必须列出非空的检查项")
    return spec


def selection(objects, row):
    obj = objects.get(name(row["object"]))
    if obj is None:
        raise ValueError("对象未找到：" + row["object"])
    mat = name(row["material"]) if "material" in row else None
    slots = {i: s.material for i, s in enumerate(obj.material_slots) if s.material}
    used = {i for i, m in slots.items() if m.name == mat}
    faces = [p for p in obj.data.polygons if mat is None or p.material_index in used]
    if not faces:
        raise ValueError(f"{obj.name} 未使用指定材质或无面")
    return obj, faces


def atlas_part(objects, row, layer_name):
    fields(row, ("object",), ("material", "reuse"))
    if "reuse" in row:
        name(row["reuse"])
    obj, faces = selection(objects, row)
    mesh = obj.data
    layer = mesh.uv_layers.get(layer_name)
    if not layer:
        raise ValueError(f"{obj.name} 缺少通道 {layer_name}")
    ids = {p.index for p in faces}
    tris = [t for t in mesh.loop_triangles if t.polygon_index in ids]
    return dict(**row, faces=[t.polygon_index for t in tris],
                uv=[[tuple(layer.data[i].uv) for i in t.loops] for t in tris],
                indices=[tuple(t.vertices) for t in tris],
                world=[[tuple(obj.matrix_world @ mesh.vertices[i].co) for i in t.vertices] for t in tris])


def upstream(socket, expected=None):
    if socket is None or len(socket.links) != 1:
        return None
    link = socket.links[0]
    if not link.is_valid or getattr(link, "is_muted", False) or link.from_node.mute:
        return None
    if expected is not None and link.from_socket.name != expected:
        return None
    return link.from_node


def channel_info(mat, mesh, channel):
    # 仅接受明确的静态直连，复杂节点不靠搜索同名图片判定通过。
    if not mat.node_tree or not getattr(mat, "use_nodes", True):
        return None
    outputs = [n for n in mat.node_tree.nodes if n.type == "OUTPUT_MATERIAL"
               and n.is_active_output and not n.mute]
    if len(outputs) != 1:
        return None
    shader = upstream(outputs[0].inputs.get("Surface"))
    if shader is None or shader.type != "BSDF_PRINCIPLED":
        return None
    socket = shader.inputs.get(channel)
    if channel == "Normal":
        normal = upstream(socket, "Normal")
        if normal is None or normal.type != "NORMAL_MAP":
            return None
        socket = normal.inputs.get("Color")
    tex = upstream(socket, "Color")
    if tex is None or tex.type != "TEX_IMAGE" or not tex.image:
        return None
    image = tex.image
    if image.source != "FILE" or not image.packed_file or not all(image.size):
        return None
    coords = tex.inputs.get("Vector")
    uv = None
    if coords is not None and tex.projection == "FLAT":
        if not coords.is_linked:
            uv = next((layer.name for layer in mesh.uv_layers if layer.active_render), None)
        else:
            uv_node = upstream(coords, "UV")
            if uv_node is not None and uv_node.type == "UVMAP":
                uv = uv_node.uv_map or next((q.name for q in mesh.uv_layers if q.active_render), None)
                if not mesh.uv_layers.get(uv or ""):
                    uv = None
    return dict(sha256=hashlib.sha256(image.packed_file.data).hexdigest(),
                colorspace=image.colorspace_settings.name, uv=uv)


def binding(objects, row):
    fields(row, ("object", "material", "channels"), ("slot", "faces"))
    obj, faces = selection(objects, row)
    slots = sorted({p.material_index for p in faces})
    issues = []
    if "slot" in row:
        if type(row["slot"]) is not int or row["slot"] < 0:
            raise ValueError("槽位应是非负整数")
        if slots != [row["slot"]]:
            issues.append("slot")
    if "faces" in row:
        indices = row["faces"]
        if not isinstance(indices, list) or not indices or any(type(k) is not int or k < 0 for k in indices):
            raise ValueError("面号必须为非空的非负整数列表")
        if sorted(indices) != sorted(p.index for p in faces):
            issues.append("faces")
    if not isinstance(row["channels"], dict) or not row["channels"]:
        raise ValueError("需指定要验收的通道")
    mat = obj.material_slots[slots[0]].material
    channels = {}
    for k, expected in row["channels"].items():
        if k not in ("Base Color", "Roughness", "Metallic", "Normal"):
            raise ValueError("不支持该通道：" + k)
        fields(expected, ("sha256",), ("uv", "colorspace"))
        if not re.fullmatch("[0-9a-fA-F]{64}", name(expected["sha256"])):
            raise ValueError("预期摘要需为 64 位十六进制")
        expected = {**expected, "sha256": expected["sha256"].lower()}
        for v in expected.values():
            name(v)
        actual = channel_info(mat, obj.data, k)
        if actual is None:
            issues.append(k + ":unverified")
        elif any(actual[field] != value for field, value in expected.items()):
            issues.append(k + ":mismatch")
        channels[k] = dict(expected=expected, actual=actual)
    return dict(object=obj.name, material=mat.name, slots=slots, face_count=len(faces),
                channels=channels, issues=issues, passed=not issues)


def _world_matrix(obj):
    import numpy as np
    mat = np.asarray([tuple(r) for r in obj.matrix_world], dtype=float)
    if mat.shape != (4, 4) or not np.isfinite(mat).all():
        raise ValueError("无效世界矩阵")
    return mat


def _corners(obj):
    import numpy as np
    box = np.asarray(getattr(obj, "bound_box", ()), dtype=float)
    if box.shape != (8, 3) or not np.isfinite(box).all() or (box == -1).all():
        raise ValueError("缺少有效包围盒")
    mat = _world_matrix(obj)
    return box @ mat[:3,:3].T + mat[:3,3]


def _sweep(objects, obj, axis, spec):
    """Conservative discrete bounds only. Never modify a pose or certify collisions."""
    import numpy as np
    fields(spec, ("kind", "samples", "against"))
    kind, steps, targets = spec["kind"], spec["samples"], spec["against"]
    if kind not in ("rotate_deg", "translate") or not isinstance(steps, list) or not steps or any(
            type(n) not in (int, float) or not math.isfinite(n) for n in steps):
        raise ValueError("指定角度或位移采样值")
    if not isinstance(targets, list) or not targets or obj.name in targets:
        raise ValueError("请指定其他静止对象")
    boxes = {key: _corners(objects[name(key)]) for key in targets}
    points = _corners(obj)
    center = np.asarray(obj.matrix_world.translation, dtype=float)
    v = points - center
    contacts = []
    for at in steps:
        if kind == "translate":
            posed = points + at * axis
        else:
            angle = math.radians(at)
            c = math.cos(angle)
            posed = center + v*c + np.cross(axis,v)*math.sin(angle) + np.outer(v@axis,axis)*(1-c)
        for key, box in boxes.items():
            if ((posed.max(0)>=box.min(0)) & (box.max(0)>=posed.min(0))).all():
                contacts.append(dict(at=at, other=key))
    return dict(kind=kind, samples=steps, against=targets, possible_contacts=contacts,
                scope="sampled_world_bounds_only", review_required=bool(contacts))


def pivot(objects, row):
    fields(row, ("object", "origin_xyz"), ("tolerance", "parent", "axis", "sweep"))
    obj = objects.get(name(row["object"]))
    if obj is None:
        raise ValueError("枢轴对象缺失")
    wanted = row["origin_xyz"]
    tol = row.get("tolerance", .001)
    if not isinstance(wanted, list) or len(wanted) != 3 or not all(
            type(z) in (int, float) and math.isfinite(z) for z in [*wanted, tol]) or tol < 0:
        raise ValueError("枢轴坐标或容差无效")
    actual = list(obj.matrix_world.translation)
    owner = obj.parent.name if obj.parent else None
    result = dict(object=obj.name, origin_xyz=actual, parent=owner,
                  passed=owner == row.get("parent", owner) and math.dist(actual, wanted) <= tol)
    if "axis" in row:
        import numpy as np
        spec = row["axis"]
        fields(spec, ("local", "world", "tolerance_deg"))
        local, expected, limit = spec["local"], spec["world"], spec["tolerance_deg"]
        if local not in ("X","Y","Z") or not isinstance(expected, list) or len(expected)!=3 or any(
                type(v) not in (int,float) or not math.isfinite(v) for v in [*expected, limit]) or not 0<=limit<=180:
            raise ValueError("轴向需要局部轴、世界方向和角度容差")
        vec = _world_matrix(obj)[:3,"XYZ".index(local)]
        a, b = math.hypot(*vec), math.hypot(*expected)
        if not (0 < a < math.inf and 0 < b < math.inf):
            raise ValueError("轴向不可为零或无穷")
        axis = vec/a
        angle = math.degrees(math.acos(float(np.clip(axis @ (np.asarray(expected)/b), -1, 1))))
        result.update(axis_world=axis.tolist(), error_deg=angle, passed=result["passed"] and angle<=limit+1e-7)
        if "sweep" in row:
            result["sweep"] = _sweep(objects,obj,axis,row["sweep"])
            result["passed"] = result["passed"] and not result["sweep"]["review_required"]
    elif "sweep" in row:
        raise ValueError("运动抽样需指定轴向")
    return result


def check(objects, spec, check_atlas):
    by_name = {o.name: o for o in objects}
    def atlas(row):
        fields(row, ("name", "uv", "size", "members"), ("gap_px", "min_coverage_pct"))
        name(row["name"])
        name(row["uv"])
        if not isinstance(row["members"], list) or not isinstance(row["size"], list):
            raise ValueError("图集需要成员与宽高列表")
        parts = [atlas_part(by_name, part, row["uv"]) for part in row["members"]]
        covered = set()
        for p in parts:
            faces = {(p["object"], face) for face in p["faces"]}
            if covered & faces:
                raise ValueError("同一图集的成员范围重复")
            covered.update(faces)
        return check_atlas(row, parts)
    report = {}
    for key, fn in (("atlases", atlas), ("bindings", lambda r: binding(by_name, r)),
                    ("pivots", lambda r: pivot(by_name, r))):
        if key in spec:
            report[key] = []
            for index, row in enumerate(spec[key]):
                try:
                    report[key].append(fn(row))
                except (ValueError, TypeError, KeyError, ArithmeticError) as error:
                    report[key].append(dict(index=index, passed=False, error=str(error)))
    return report
