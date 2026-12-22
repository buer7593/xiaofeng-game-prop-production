"""Inspect one or more static FBX props in a dedicated Blender background process."""
import argparse
from collections import Counter
import sys
import json
import runpy
import hashlib
import shutil
from tempfile import TemporaryDirectory
from mathutils import Vector
from pathlib import Path
import bpy
import bmesh
import numpy as np
from bpy_extras.mesh_utils import mesh_linked_uv_islands


# 直接运行和 repair_fbx.py 按文件路径载入时均使用同目录实现。
_ATLAS = runpy.run_path(str(Path(__file__).with_name("prop_atlas.py")))
overlap_examples = _ATLAS["overlap_examples"]
_BIND = runpy.run_path(str(Path(__file__).with_name("prop_binding.py")))


def inspect_uv(mesh, resolution=2048):
    uv = mesh.uv_layers.active.data
    if not mesh.loop_triangles:
        raise ValueError("No UV triangles")
    coords = np.array([item.uv[:] for item in uv])
    if not np.isfinite(coords).all():
        raise ValueError("Non-finite UV")
    hits = np.zeros((resolution, resolution), dtype=np.uint16)
    degenerate = 0
    for triangle in mesh.loop_triangles:
        points = coords[list(triangle.loops)] * resolution
        origin, second, third = points
        matrix = np.stack((second - origin, third - origin), axis=1)
        if abs(np.linalg.det(matrix)) < 1e-8:
            degenerate += 1
            continue
        left, bottom = np.clip(np.floor(points.min(axis=0)).astype(int), 0, resolution)
        right, top = np.clip(np.ceil(points.max(axis=0)).astype(int), 0, resolution)
        y, x = np.mgrid[bottom:top, left:right]
        offset = np.stack([x + .5, y + .5], axis=-1) - origin
        weights = offset @ np.linalg.inv(matrix).T
        inside = (weights.min(axis=2) > 1e-8) & (weights.sum(axis=2) < 1 - 1e-8)
        hits[bottom:top, left:right] += inside
    islands = mesh_linked_uv_islands(mesh)
    pairs = overlap_examples(coords[[list(t.loops) for t in mesh.loop_triangles]])
    return dict(intersection=bool(pairs), overlap_examples=pairs, islands=len(islands), single_face_islands=sum(len(i)==1 for i in islands),
                outside=int(((coords < -1e-5) | (coords > 1.00001)).any(axis=1).sum()),
                grid=resolution, coverage_pct=round(float((hits>0).mean()*100),2),
                overlapping_pixels=int((hits>1).sum()), zero_uv_triangles=degenerate)


LIMITS = {"low": 1500, "medium": 6000, "high": 30000}


def edge_diagnostics(mesh):
    # Count edge incidence by exact position, without welding disconnected parts.
    points = [tuple(v.co) for v in mesh.vertices]
    edges = Counter()
    for polygon in mesh.polygons:
        ring = list(polygon.vertices)
        for a, b in zip(ring, ring[1:] + ring[:1]):
            edges[tuple(sorted((points[a], points[b])))] += 1
    return {"open_by_position": sum(n == 1 for n in edges.values()),
            "multiple_by_position": sum(n > 2 for n in edges.values())}


def inspect(path, args):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    # Keep any extracted FBX media away from the user's source directory.
    with TemporaryDirectory() as tmp:
        local = shutil.copyfile(path, Path(tmp) / path.name)
        bpy.ops.import_scene.fbx(filepath=str(local), use_image_search=False)
    bpy.context.view_layer.update()
    objects = [o for o in bpy.context.scene.objects if o.type == 'MESH']
    results = []
    used = set()
    missing = 0
    for obj in objects:
        mesh = obj.data
        for face in mesh.polygons:
            index = face.material_index
            material = obj.material_slots[index].material if index < len(obj.material_slots) else None
            if material:
                used.add(material.name)
            else:
                missing += 1
        mesh.calc_loop_triangles()
        bm = bmesh.new()
        bm.from_mesh(mesh)
        maps = []
        for index in {f.material_index for f in mesh.polygons}:
            if index >= len(obj.material_slots):
                continue
            material = obj.material_slots[index].material
            if not material or not material.node_tree:
                continue
            for node in material.node_tree.nodes:
                if node.type != 'TEX_IMAGE' or not node.image:
                    continue
                image = node.image
                packed = image.packed_file
                maps.append(dict(name=image.name, material=material.name,
                                 base_color=any(link.to_node.type == 'BSDF_PRINCIPLED' and
                                                link.to_socket.name == 'Base Color'
                                                for link in node.outputs[0].links), size=list(image.size),
                                 sha256=hashlib.sha256(packed.data).hexdigest() if packed else None,
                                 connected=node.outputs[0].is_linked))
        uv_info, uv_status = None, "skipped" if args.skip_uv else "missing"
        if not args.skip_uv and mesh.uv_layers.active:
            try:
                uv_info = inspect_uv(mesh)
                uv_status = "measured"
            except (ValueError, ArithmeticError, np.linalg.LinAlgError, RuntimeError) as exc:
                uv_status = f"error: {exc}"
        results.append(dict(parent=obj.parent.name if obj.parent else None,
            origin_xyz=list(obj.matrix_world.translation), name=obj.name, **edge_diagnostics(mesh), triangles=len(mesh.loop_triangles),
            smooth_faces=sum(face.use_smooth for face in mesh.polygons),
            degenerate=sum(tri.area < 1e-12 for tri in mesh.loop_triangles),
            nonmanifold=sum(not e.is_manifold for e in bm.edges),
            materials=len(mesh.materials), images=maps, dimensions=list(obj.dimensions),
            uv_sets=len(mesh.uv_layers), uv_status=uv_status, uv=uv_info))
        bm.free()
    total = sum(item["triangles"] for item in results)
    limit = args.max_tris if args.max_tris is not None else LIMITS.get(args.tier)
    checks = {"geometry": total > 0}
    if limit is not None:
        checks["triangle_budget"] = 0 < total <= limit
    if args.materials is not None:
        checks["materials"] = len(used) == args.materials and missing == 0
    if args.max_materials is not None:
        checks["materials"] = 0 < len(used) <= args.max_materials and missing == 0
    corners = [obj.matrix_world @ Vector(corner) for obj in objects
               for corner in obj.bound_box if len(obj.data.polygons)]
    dimensions = np.ptp(np.array([tuple(p) for p in corners]), axis=0).tolist() if corners else []
    if args.size:
        checks["xyz"] = bool(dimensions) and all(abs(a-b) <= args.tolerance
                                                 for a, b in zip(dimensions, args.size))
    if args.closed:
        checks["closed_meshes"] = bool(results) and all(not x["nonmanifold"] for x in results)
    if args.unique_uv:
        checks["unique_uv_per_mesh"] = bool(results) and all(
            x["uv"] is not None and not any(x["uv"][k] for k in
            ("outside", "intersection", "overlapping_pixels", "zero_uv_triangles")) for x in results)
    if args.flat:
        checks["flat"] = bool(results) and not any(x["smooth_faces"] for x in results)
    expected = {}
    for texture in args.texture:
        expected[str(texture)] = hashlib.sha256(texture.read_bytes()).hexdigest()
    if expected:
        hashes = {im["sha256"] for x in results for im in x["images"] if im["connected"]}
        checks["embedded_textures"] = set(expected.values()) <= hashes
    if args.base_color:
        sha = hashlib.sha256(args.base_color.read_bytes()).hexdigest()
        expected[str(args.base_color)] = sha
        checks["base_color"] = any(im["base_color"] and im["sha256"] == sha
                                   for x in results for im in x["images"])
    checks["nondegenerate"] = all(x["triangles"] and not x["degenerate"] for x in results)
    report = dict(file=path.name, sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                  size_xyz=dimensions, expected_textures=expected, objects=results, triangles=total, limit=limit,
                  used_materials=sorted(used), material_count=len(used),
                  unassigned_faces=missing, checks=checks)
    if args.spec:
        report["spec_sha256"] = args.spec_hash
        details = _BIND["check"](objects, args.spec, _ATLAS["check_atlas"])
        report["specified"] = details
        for label, rows in details.items():
            checks[label] = bool(rows) and all(r["passed"] for r in rows)
    print('PROP_AUDIT', json.dumps(report, allow_nan=False), flush=True)
    return report


def positive(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("Expected a positive integer")
    return number


if __name__ == '__main__':
    if not bpy.app.background or '--' not in sys.argv:
        raise RuntimeError('Use a dedicated background process with -- <file.fbx> ...')
    parser = argparse.ArgumentParser()
    parser.add_argument("--tier", choices=LIMITS)
    parser.add_argument("--max-tris", type=positive)
    materials = parser.add_mutually_exclusive_group()
    materials.add_argument("--materials", type=positive)
    materials.add_argument("--max-materials", type=positive)
    parser.add_argument("--base-color", type=Path, help="Expected packed image wired directly to Principled Base Color")
    parser.add_argument("--texture", action="append", default=[], type=Path, help="Expected embedded texture (repeatable)")
    parser.add_argument("--size", type=float, nargs=3, metavar=("X", "Y", "Z"))
    parser.add_argument("--tolerance", type=float, default=0.001)
    parser.add_argument("--closed", action="store_true", help="Require manifold edges")
    parser.add_argument("--flat", action="store_true")
    uv_mode = parser.add_mutually_exclusive_group()
    uv_mode.add_argument("--skip-uv", action="store_true", help="Skip UV inspection for unrelated checks")
    uv_mode.add_argument("--unique-uv", action="store_true", help="Check the active UV set of each mesh independently")
    parser.add_argument("--spec", type=Path, help="Optional JSON: shared atlases, bindings, pivots")
    parser.add_argument("--strict", action="store_true", help="Fail on false checks after writing reports")
    parser.add_argument("--report", type=Path, help="New JSON file containing one record per FBX")
    parser.add_argument("files", nargs="+")
    args = parser.parse_args(sys.argv[sys.argv.index('--') + 1:])
    paths = [Path(arg).resolve(strict=True) for arg in args.files]
    if not paths or any(p.suffix.lower() != '.fbx' for p in paths):
        raise ValueError('Supply at least one FBX')
    if not np.isfinite(args.tolerance) or args.tolerance < 0 or (
            args.size and not all(np.isfinite(x) and x >= 0 for x in args.size)):
        parser.error("Expected finite nonnegative size and tolerance")
    if args.spec:
        spec_path = args.spec.resolve(strict=True)
        args.spec_hash = hashlib.sha256(spec_path.read_bytes()).hexdigest()
        args.spec = _BIND["read_spec"](spec_path)
        if hashlib.sha256(spec_path.read_bytes()).hexdigest() != args.spec_hash:
            parser.error("Specification changed during audit")
        if args.skip_uv and args.spec.get("atlases"):
            parser.error("--skip-uv cannot check a shared atlas")
    reports = [inspect(path, args) for path in paths]
    if args.report:
        with args.report.open("x", encoding="utf-8") as f:
            json.dump(reports, f, ensure_ascii=False, indent=2, allow_nan=False)
    if args.strict and not all(all(r["checks"].values()) for r in reports):
        raise ValueError("FBX checks failed; inspect PROP_AUDIT")
