"""Render a static prop in Blender Z-up space, with the front facing -Y."""
import hashlib
import json
import math
import runpy
from pathlib import Path
from tempfile import TemporaryDirectory

from blender_backend.job import TaskDefinition


VIEWS = {
    "product-preview": (1.8, -2.2, 1.25),
    "front": (0, -3, 0),
    "side": (3, 0, 0),
    "back": (0, 3, 0),
    "game": (-1.5, -2.6, 1.55),
}


def register():
    return TaskDefinition(task_id="prop_preview", display_name="道具五视图",
                          description="从 Blend 渲染展示、正、侧、背和游戏机位", handler=run)


def run(context, params):
    src, out = Path(params["blend"]), Path(params["outdir"])
    if not src.is_absolute() or not out.is_absolute():
        raise ValueError("blend 和 outdir 必须是绝对路径")
    if src.suffix.lower() != ".blend" or not src.is_file():
        raise ValueError(f"缺少 Blend 工程 {src}")
    out.mkdir(parents=True, exist_ok=True)
    for name in [*(f"{label}.png" for label in VIEWS), "render.json"]:
        target = out / name
        if target.exists() or target.is_symlink():
            raise FileExistsError(f"拒绝覆盖 {target}")

    checks = runpy.run_path(str(Path(__file__).resolve().parents[2] / "compare_views.py"))
    reference = None
    ref_hash = None
    if "match" in params:
        baseline = Path(params["match"]).resolve(strict=True)
        ref_hash = checks["digest"](baseline)
        reference = checks["read_report"](baseline)
        if checks["digest"](baseline) != ref_hash:
            raise ValueError("读取期间基准报告发生变化")
    source_hash = checks["digest"](src)
    import bpy
    from mathutils import Vector

    bpy.ops.wm.open_mainfile(filepath=str(src), load_ui=False, use_scripts=False)
    scene = bpy.context.scene
    if reference:
        if reference["blender_version"] != bpy.app.version_string:
            raise ValueError("Blender 版本不同，请重建基准")
        scene.frame_set(reference["rig"]["frame"])
    bpy.context.view_layer.update()
    meshes = [o for o in scene.objects if o.type == "MESH" and not o.hide_render]
    if not meshes:
        raise ValueError("没有可渲染网格")
    corners = [o.matrix_world @ Vector(p) for o in meshes for p in o.bound_box]
    low = Vector([min(p[i] for p in corners) for i in range(3)])
    high = Vector([max(p[i] for p in corners) for i in range(3)])
    measured_low, measured_high = list(low), list(high)
    lo, hi, mid, span = checks["frame_bounds"](measured_low, measured_high, reference)
    low, high, center = Vector(lo), Vector(hi), Vector(mid)
    for marker in scene.timeline_markers:
        if marker.camera:
            marker.camera = None
    colors = scene.view_settings
    if reference:
        saved = reference["rig"]
        for key in ("view_transform", "look", "exposure", "gamma"):
            setattr(colors, key, saved[key])
    for opt in ("use_curve_mapping", "use_white_balance"):
        if hasattr(colors, opt):
            setattr(colors, opt, False)
    rig = dict(schema=1, low=lo, high=hi, frame=scene.frame_current,
               view_transform=colors.view_transform, look=colors.look,
               exposure=colors.exposure, gamma=colors.gamma,
               unit_scale=scene.unit_settings.scale_length, lighting="studio-v1")
    if reference and reference["rig"] != rig:
        raise ValueError("单位或预览设置不一致")
    origins = {o.name: list(o.matrix_world.translation) for o in meshes}
    radius = span * 0.65
    for obj in scene.objects:
        if obj.type == "LIGHT":
            obj.hide_render = True
    bpy.ops.mesh.primitive_plane_add(size=span * 30, location=(center.x, center.y, low.z - span * 0.001))
    ground = bpy.context.object
    mat = bpy.data.materials.new("PreviewGround")
    mat.diffuse_color = (0.12, 0.14, 0.17, 1)
    ground.data.materials.append(mat)
    for name, offset, power, size, color in [
        ("Key", (1.4, -1.5, 2.4), 1100, 1.2, (1, .86, .72)),
        ("Fill", (-1.6, -.8, 1), 700, 1, (.65, .78, 1)),
        ("Rim", (0, 1.8, 1.8), 900, .8, (1, .45, .25)),
    ]:
        light = bpy.data.lights.new(name, "AREA")
        light.energy = power * .16 * span ** 2
        light.shape, light.size, light.color = "DISK", radius * size, color
        obj = bpy.data.objects.new(name, light)
        scene.collection.objects.link(obj)
        obj.location = center + Vector(offset) * radius
        obj.rotation_euler = (center - obj.location).to_track_quat("-Z", "Y").to_euler()

    data = bpy.data.cameras.new("PreviewCamera")
    cam = bpy.data.objects.new("PreviewCamera", data)
    scene.collection.objects.link(cam)
    scene.camera = cam
    data.lens = 52
    data.clip_start, data.clip_end = span * .001, span * 100
    scene.world = bpy.data.worlds.new("PreviewWorld")
    scene.world.color = (.035, .045, .065)
    render = scene.render
    render.engine = "BLENDER_EEVEE"
    render.resolution_x = render.resolution_y = 768
    render.resolution_percentage = 100
    render.pixel_aspect_x = render.pixel_aspect_y = 1
    render.use_border = render.use_sequencer = render.use_compositing = False
    render.image_settings.file_format = "PNG"
    render.image_settings.color_mode = "RGBA"
    render.image_settings.color_depth = "8"
    render.image_settings.color_management = "FOLLOW_SCENE"
    render.use_motion_blur = False
    render.film_transparent = False
    frames = []
    with TemporaryDirectory(dir=out) as tmp:
        for label, direction in VIEWS.items():
            axis = Vector(direction).normalized()
            rotation = (-axis).to_track_quat("-Z", "Y")
            # Fit projected bounds, including depth for the perspective camera.
            local = [rotation.inverted() @ (p - center) for p in corners]
            distance = span * 3
            if label == "product-preview":
                data.type = "PERSP"
                slope = math.tan(data.angle_x / 2)
                distance = max(p.z + 1.16 * max(abs(p.x), abs(p.y)) / slope for p in local)
            else:
                data.type = "ORTHO"
                data.ortho_scale = 1.22 * max(span, 2 * max(max(abs(p.x), abs(p.y)) for p in local))
            cam.location = center + axis * distance
            cam.rotation_euler = rotation.to_euler()
            if reference:
                ref = reference["frames"][len(frames)]
                if ref["view"] != label or ref["projection"] != data.type:
                    raise ValueError("机位定义不兼容")
                cam.location = ref["position"]
                cam.rotation_euler = ref["rotation"]
                data.lens = ref["lens"]
                if data.type == "ORTHO":
                    data.ortho_scale = ref["ortho_scale"]
            path = out / f"{label}.png"
            temp = Path(tmp) / path.name
            render.filepath = str(temp)
            context.log("渲染固定机位", view=label)
            if "FINISHED" not in bpy.ops.render.render(write_still=True):
                raise RuntimeError(f"渲染失败 {label}")
            image = temp.read_bytes()
            if image[:8] != b"\x89PNG\r\n\x1a\n":
                raise ValueError(f"无效 PNG {label}")
            frames.append(dict(view=label, path=str(path), position=list(cam.location),
                               rotation=list(cam.rotation_euler), lens=data.lens,
                               ortho_scale=data.ortho_scale if data.type == "ORTHO" else None,
                               projection=data.type, sha256=hashlib.sha256(image).hexdigest()))
        for frame in frames:
            path = Path(frame["path"])
            with path.open("xb") as stream:
                stream.write((Path(tmp) / path.name).read_bytes())
    if checks["digest"](src) != source_hash:
        raise ValueError("预览期间源文件发生变化")
    report = dict(status="passed", input=str(src), sha256=source_hash, rig=rig,
                  baseline_sha256=ref_hash, origins=origins,
                  blender_version=bpy.app.version_string, resolution=[768, 768], mesh_count=len(meshes),
                  bounds_min=measured_low, bounds_max=measured_high, frames=frames)
    if reference:
        checks["check_lock"](reference, report)
    with (out / "render.json").open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
    return report
