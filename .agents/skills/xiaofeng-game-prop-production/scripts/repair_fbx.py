"""Blender backend adapter: weld exact duplicates and transfer sparse UV conflicts."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import bmesh
import bpy
import numpy as np

HERE = Path(__file__).resolve().parent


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


def read_uv(mesh):
    uv = np.array([item.uv[:] for item in mesh.uv_layers.active.data]).reshape(-1, 3, 2)
    if not np.isfinite(uv).all() or uv.min() < 0 or uv.max() > 1 or (
            np.abs(np.linalg.det(uv[:, 1:] - uv[:, :1])) < 1e-14).any():
        raise ValueError('Invalid UV coordinates or collapsed triangles')
    return uv


def repair(meshes, root):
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
    for i, image in enumerate(images):
        if not image.packed_file or tuple(image.size) != (4096, 4096):
            raise ValueError('Only packed 4096 square textures are supported')
        (root / f'src_{i}.png').write_bytes(image.packed_file.data)
    overlaps = load_local('audit_fbx').overlap_examples
    uv = read_uv(mesh)
    pairs = overlaps(uv, cap=4097)  # One beyond repair limit, not the audit sample of 16.
    if len(pairs) > 4096:
        raise ValueError('Dense overlapping UVs require manual remapping')
    (root / 'plan.json').write_text(json.dumps(dict(uv=uv.tolist(), pairs=pairs)), encoding='utf-8')
    python = Path(os.environ.get('PROP_PYTHON', ''))
    if not python.is_absolute() or not python.is_file():
        raise ValueError('Set PROP_PYTHON to a Python executable with Pillow installed')
    result = subprocess.run([str(python), str(HERE / 'repair_atlas.py'), str(root)],
                            capture_output=True, timeout=300)
    if result.returncode:
        raise RuntimeError(result.stderr.decode('utf-8', errors='replace')[-2000:])
    report = json.loads((root / 'transfer.json').read_text(encoding='utf-8'))
    for idx, (dx, dy) in report['moves'].items():
        for loop in mesh.polygons[int(idx)].loop_indices:
            coord = mesh.uv_layers.active.data[loop].uv
            coord.x += dx / 4096
            coord.y -= dy / 4096
    for i, image in enumerate(images):
        image.unpack(method='REMOVE')
        image.filepath_raw = str(root / f'dst_{i}.png')
        image.reload()
        image.pack()
    report.update(welded_vertices=weld(mesh), moved_triangles=len(report['moves']),
                  uv_pairs_before=len(pairs), uv_pairs=len(overlaps(read_uv(mesh), cap=4097)),
                  triangles=len(mesh.polygons))
    if report['uv_pairs']:
        raise ValueError('Positive area UV overlaps remain')
    return report


def export(source: Path, outdir: Path, flat: bool):
    if not bpy.app.background:
        raise RuntimeError('Dedicated Blender background process required')
    # Hooks belong only to this isolated module instance. Preserve atomic publication.
    base = load_local('export_fbx')
    original_import, original_bundle = base.import_meshes, base.write_bundle
    report = {}

    def prepare(path):
        meshes = original_import(path)
        with TemporaryDirectory(dir=outdir) as tmp:
            report.update(repair(meshes, Path(tmp)))
        return meshes

    def bundle(path, stage, use_flat):
        names = original_bundle(path, stage, use_flat)
        (stage / 'repair.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
        return [*names, 'repair.json']

    base.import_meshes, base.write_bundle = prepare, bundle
    base.export(source, outdir, flat)
