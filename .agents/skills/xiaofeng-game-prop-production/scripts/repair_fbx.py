"""在后台读取原始 GLB，生成稀疏 UV 修复预案或执行用户已批准的同版修复。"""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import bmesh
import bpy
import numpy as np

HERE = Path(__file__).resolve().parent
# 后台任务按文件路径加载，导入同目录模块后还原搜索路径。
sys.path.insert(0, str(HERE))
try:
    from prop_atlas import overlap_examples
    from prop_tools import digest
    from repair_review import ATLAS, SIZE, approved_plan, make_plan, write_review
    from uv_approval import require_approval
finally:
    sys.path.pop(0)


def load_local(name):
    spec = importlib.util.spec_from_file_location(name, HERE / (name + '.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def weld(mesh):
    keys = [tuple(mesh.vertices[l.vertex_index].co) for l in mesh.loops]
    normals = [tuple(n.vector) for n in mesh.corner_normals]
    before = [tuple(l.uv) for l in mesh.uv_layers.active.data]
    bm = bmesh.new()
    try:
        bm.from_mesh(mesh)
        key, targets = {}, {}
        for vertex in bm.verts:
            pos = tuple(vertex.co)
            if pos in key:
                targets[vertex] = key[pos]
            else:
                key[pos] = vertex
        if targets:
            bmesh.ops.weld_verts(bm, targetmap=targets)
        if not all(edge.is_manifold for edge in bm.edges):
            raise ValueError('Open or invalid edges remain after exact weld')
        bm.to_mesh(mesh)
    finally:
        bm.free()
    mesh.update()
    if keys != [tuple(mesh.vertices[l.vertex_index].co) for l in mesh.loops] or (
            before != [tuple(l.uv) for l in mesh.uv_layers.active.data]):
        raise ValueError('Weld changed corner order, coordinates or UVs')
    mesh.normals_split_custom_set(normals)
    return len(targets)


def check_weld(mesh):
    """对临时副本验证可闭合与角点顺序，禁止把不可执行预案交给用户。"""
    probe = mesh.copy()
    try:
        weld(probe)
    finally:
        bpy.data.meshes.remove(probe)


def read_uv(mesh):
    uv = np.array([item.uv[:] for item in mesh.uv_layers.active.data]).reshape(-1, 3, 2)
    return checked_uv(uv)


def checked_uv(uv):
    if not np.isfinite(uv).all() or uv.min() < 0 or uv.max() > 1 or (
            np.abs(np.linalg.det(uv[:, 1:] - uv[:, :1])) < 1e-14).any():
        raise ValueError('Invalid UV coordinates or collapsed triangles')
    return uv


def inspect_source(meshes):
    if len(meshes) != 1:
        raise ValueError('Only a single mesh is supported')
    mesh = meshes[0].data
    if len(mesh.uv_layers) != 1 or len(mesh.materials) != 1 or not mesh.polygons or (
            any(face.loop_total != 3 or face.area < 1e-12 for face in mesh.polygons)):
        raise ValueError('Expected one UV layer, one material and valid triangles')
    material = mesh.materials[0]
    if not material or not material.node_tree:
        raise ValueError('Missing node material')
    images = sorted({n.image for n in material.node_tree.nodes if n.type == 'TEX_IMAGE' and n.image},
                    key=lambda im: im.name)
    if any(n.inputs["Vector"].is_linked or n.interpolation != 'Linear' or n.extension != 'REPEAT'
           for n in material.node_tree.nodes if n.type == 'TEX_IMAGE'):
        raise ValueError('Repair requires untransformed UV0 with linear repeat sampling')
    if not images:
        raise ValueError('Missing embedded textures')
    for image in images:
        if not image.packed_file or tuple(image.size) != (SIZE, SIZE):
            raise ValueError('Only packed 4096 square textures are supported')
    return mesh, images


def run_worker(root, source, snapshot, receipt, review_id):
    """仅通过标准输入传递本次导入的角点，工作进程自行重算和核验。"""
    python = Path(os.environ.get('PROP_PYTHON', ''))
    if not python.is_absolute() or not python.is_file():
        raise ValueError('Set PROP_PYTHON to a Python executable with Pillow installed')
    command = [str(python), '-B', '-X', 'utf8', str(HERE / 'repair_atlas.py'), str(root), str(source)]
    if receipt is not None:
        command.extend(['--uv-approval', str(receipt), '--review-id', review_id])
    result = subprocess.run(command, input=json.dumps(snapshot, allow_nan=False).encode(),
                            capture_output=True, timeout=300)
    if result.returncode:
        raise RuntimeError(result.stderr.decode('utf-8', errors='replace')[-2000:])
    return json.loads(result.stdout)


def export(source: Path, outdir: Path, flat: bool, *, uv_approval=None, expected_id=None):
    """无批准记录时只生成待审材料，不改网格、不解包贴图、不进入导出器。"""
    if not bpy.app.background:
        raise RuntimeError('Dedicated Blender background process required')
    before = digest(source)
    review_id = None
    if uv_approval is not None:
        review_id = require_approval(uv_approval, source, ATLAS, kind="repair")["review_id"]
    if expected_id is not None and expected_id != review_id:
        raise ValueError('启动后台任务时 UV 审核版本已改变')
    base = load_local('export_fbx')
    base.validate_glb(source)
    outdir.mkdir(parents=True, exist_ok=True)
    meshes = base.import_meshes(source)
    mesh, images = inspect_source(meshes)
    check_weld(mesh)
    uv = read_uv(mesh)
    pairs = overlap_examples(uv, cap=4097)
    if len(pairs) > 4096:
        raise ValueError('Dense overlapping UVs require manual remapping')
    snapshot = dict(sha256=before, uv=uv.tolist(), pairs=pairs,
                    textures=[hashlib.sha256(im.packed_file.data).hexdigest() for im in images])
    if digest(source) != before:
        raise ValueError('导入期间原始 GLB 已变化')

    with TemporaryDirectory(dir=outdir) as tmp:
        root = Path(tmp)
        if uv_approval is not None:
            for i, image in enumerate(images):
                (root / f'src_{i}.png').write_bytes(image.packed_file.data)
        report = run_worker(root, source, snapshot, uv_approval, review_id)
        plan = make_plan(snapshot, report['moves'])
        target = checked_uv(np.asarray(plan['uv']))
        if overlap_examples(target, cap=1):
            raise ValueError('修复预案仍有正面积重叠')
        if digest(source) != before:
            raise ValueError('计算预案期间原始 GLB 已变化')
        if uv_approval is None:
            return write_review(source, outdir, plan)

        ident = approved_plan(uv_approval, source, plan)
        if ident != review_id or report['review_id'] != ident:
            raise ValueError('修复期间审核版本已改变')
        if report['samples_per_face'] != 7 or not 0 <= report['max_abs_delta_255'] <= 1:
            raise ValueError('七点采样结果未通过，请检查纹素回填')
        for index in report['moves']:
            i = int(index)
            for loop, point in zip(mesh.polygons[i].loop_indices, target[i]):
                mesh.uv_layers.active.data[loop].uv = point.tolist()
        for i, image in enumerate(images):
            image.unpack(method='REMOVE')
            image.filepath_raw = str(root / f'dst_{i}.png')
            image.reload()
            image.pack()

    report.update(welded_vertices=weld(mesh), moved_triangles=len(report['moves']),
                  uv_pairs_before=len(pairs), triangles=len(mesh.polygons))
    actual = read_uv(mesh)
    report['uv_pairs'] = len(overlap_examples(actual, cap=4097))
    if report['uv_pairs'] or not np.array_equal(actual, target):
        raise ValueError('修复后仍有重叠或最终 UV 与批准预案不符')

    original_bundle = base.write_bundle

    def bundle(path, stage, use_flat):
        names = original_bundle(path, stage, use_flat)
        if approved_plan(uv_approval, source, plan) != ident:
            raise ValueError('导出期间审核版本已改变')
        (stage / 'repair.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
        return [*names, 'repair.json']

    # 只交给本次隔离加载的导出器，沿用原有暂存、发布和异常回滚。
    base.import_meshes = lambda path: meshes
    base.write_bundle = bundle
    base.export(source, outdir, flat)
