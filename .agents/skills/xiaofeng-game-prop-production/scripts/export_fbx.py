"""Convert a self-contained static GLB in a dedicated Blender background process.

Run with --python-exit-code 1 --python export_fbx.py -- input.glb outdir [--flat].
The export.json file describes the prepared outputs. Audit the FBX separately.
"""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import struct
import sys

import bpy


PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def validate_glb(path):
    if path.suffix.lower() != ".glb":
        raise ValueError("Expected a .glb file")
    with path.open("rb") as source:
        header = source.read(20)
        if len(header) != 20:
            raise ValueError("Incomplete GLB header")
        magic, version, length, json_size, chunk_type = struct.unpack("<4sIII4s", header)
        if (
            magic != b"glTF" or version != 2 or length != path.stat().st_size
            or chunk_type != b"JSON" or json_size > length - 20
        ):
            raise ValueError("Expected a GLB 2.0 file with a valid JSON chunk")
        document = json.loads(source.read(json_size))
    for item in (*document.get("buffers", []), *document.get("images", [])):
        uri = item.get("uri")
        if uri is not None and not uri.startswith("data:"):
            raise ValueError("The GLB references an external buffer or image")
    if document.get("animations") or document.get("skins"):
        raise ValueError("Animated or skinned assets are outside the static export scope")
    for mesh in document.get("meshes", []):
        for primitive in mesh.get("primitives", []):
            if primitive.get("targets") or primitive.get("mode", 4) not in {4, 5, 6}:
                raise ValueError("Expected static triangle surfaces without morph targets")


def import_meshes(source):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    status = bpy.ops.import_scene.gltf(filepath=str(source), import_pack_images=True)
    if "FINISHED" not in status:
        raise RuntimeError("GLB import did not complete")
    scene_objects = list(bpy.context.scene.objects)
    meshes = [obj for obj in scene_objects if obj.type == "MESH"]
    if not meshes or any(obj.type not in {"MESH", "EMPTY"} for obj in scene_objects):
        raise ValueError("Expected a static model with meshes and optional empty nodes")
    return meshes


def inspect_meshes(meshes, flat):
    used_materials = set()
    objects = []
    processed = set()
    for obj in meshes:
        mesh = obj.data
        if mesh not in processed:
            if flat:
                for polygon in mesh.polygons:
                    polygon.use_smooth = False
                if mesh.has_custom_normals:
                    mesh.normals_split_custom_set([(0.0, 0.0, 0.0)] * len(mesh.loops))
            mesh.calc_loop_triangles()
            processed.add(mesh)
        if not mesh.loop_triangles:
            raise ValueError(f"Mesh has no triangles: {obj.name}")
        slots = obj.material_slots
        indices = {polygon.material_index for polygon in mesh.polygons}
        materials = {slots[i].material for i in indices if i < len(slots) and slots[i].material}
        used_materials.update(materials)
        objects.append({
            "name": obj.name,
            "triangles": len(mesh.loop_triangles),
            "uv_sets": len(mesh.uv_layers),
            "materials": sorted(material.name for material in materials),
            "smooth_faces": sum(polygon.use_smooth for polygon in mesh.polygons),
            "matrix_world": [list(row) for row in obj.matrix_world],
        })
    return objects, used_materials


def extract_textures(materials, stage):
    # Reserve the first slot for a directly connected base colour, independent of file names.
    colors = {link.from_node.image for mat in materials if mat.node_tree
              for node in mat.node_tree.nodes if node.type == "BSDF_PRINCIPLED"
              for link in node.inputs["Base Color"].links if link.from_node.type == "TEX_IMAGE"}
    images = sorted({
        node.image
        for material in materials if material.node_tree
        for node in material.node_tree.nodes
        if node.type == "TEX_IMAGE" and node.image
    }, key=lambda image: (image not in colors, image.name))
    textures = []
    for index, image in enumerate(images, start=1):
        packed = image.packed_file
        if packed is None or not all(image.size):
            raise ValueError(f"Missing embedded pixels for image: {image.name}")
        path = stage / f"texture_{index:02d}.png"
        data = packed.data
        if data.startswith(PNG_SIGNATURE):
            path.write_bytes(data)
        else:
            image.file_format = "PNG"
            image.save(filepath=str(path), save_copy=True)
            data = path.read_bytes()
            if not data.startswith(PNG_SIGNATURE):
                raise RuntimeError(f"Failed to convert image to PNG: {image.name}")

        image.unpack(method="REMOVE")
        image.filepath_raw = str(path)
        textures.append((image, data, {
            "image": image.name,
            "base_color": image in colors,
            "file": path.name,
            "size": list(image.size),
            "sha256": hashlib.sha256(data).hexdigest(),
        }))
    return textures


def write_bundle(source, stage, flat):
    meshes = import_meshes(source)
    objects, materials = inspect_meshes(meshes, flat)
    textures = extract_textures(materials, stage)
    result = bpy.ops.export_scene.fbx(
        filepath=str(stage / "model.fbx"),
        object_types={"MESH", "EMPTY"},
        apply_unit_scale=True,
        bake_space_transform=False,
        axis_forward="-Z",
        axis_up="Y",
        use_mesh_modifiers=False,
        mesh_smooth_type="FACE",
        bake_anim=False,
        path_mode="COPY",
        embed_textures=True,
    )
    if "FINISHED" not in result:
        raise RuntimeError("FBX export did not complete")

    for image, data, info in textures:
        image.filepath_raw = "//" + info["file"]
        image.pack(data=data, data_len=len(data))
    result = bpy.ops.wm.save_as_mainfile(filepath=str(stage / "model.blend"), relative_remap=False)
    if "FINISHED" not in result:
        raise RuntimeError("Blend save did not complete")

    with (stage / "model.fbx").open("rb") as stream:
        fbx_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    texture_reports = [info for _, _, info in textures]
    report = {
        "schema_version": 1,
        "input": str(source),
        "blender_version": bpy.app.version_string,
        "flat": flat,
        "fbx": "model.fbx",
        "fbx_sha256": fbx_hash,
        "blend": "model.blend",
        "triangles": sum(obj["triangles"] for obj in objects),
        "material_count": len(materials),
        "objects": objects,
        "textures": texture_reports,
    }
    manifest = stage / "export.json"
    manifest.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return ["model.fbx", "model.blend", *(info["file"] for info in texture_reports), manifest.name]


def export(source, outdir, flat):
    validate_glb(source)
    outdir.mkdir(parents=True, exist_ok=True)
    stage = outdir / ".export-fbx.tmp"
    stage.mkdir()
    published = []
    try:
        names = write_bundle(source, stage, flat)
        for name in names:
            destination = outdir / name
            if destination.exists() or destination.is_symlink():
                raise FileExistsError(f"Output already exists: {destination}")
        for name in names:
            destination = outdir / name
            (stage / name).rename(destination)
            published.append(destination)
    except Exception:
        for path in reversed(published):
            path.unlink()
        raise
    finally:
        shutil.rmtree(stage)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("outdir", type=Path)
    parser.add_argument("--flat", action="store_true", help="Disable smooth shading and custom normals")
    if "--" not in sys.argv or not bpy.app.background:
        parser.error("Run in a dedicated Blender background process with -- input.glb outdir")
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:])
    export(args.input.resolve(strict=True), args.outdir.resolve(), args.flat)


if __name__ == "__main__":
    main()
