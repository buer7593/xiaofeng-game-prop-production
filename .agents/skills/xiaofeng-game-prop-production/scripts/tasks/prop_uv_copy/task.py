"""仅对已核实的 Blender 源文件另存 UV 审查副本，不画贴图。"""
from pathlib import Path
import hashlib
import numpy as np

from blender_backend.job import TaskDefinition


def register():
    return TaskDefinition("prop_uv_copy", "全图 UV 审查副本", "按原网格的逐角映射另存", run)


def checksum(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def run(context, params):
    import bpy
    if not bpy.app.background or set(params) != {"source", "out", "objects", "patch", "digest", "source_hash"}:
        raise ValueError("从独立的 UV 排布入口运行")
    src, dst, patch = map(Path, (params["source"], params["out"], params["patch"]))
    if not all(p.is_absolute() for p in (src, dst, patch)) or dst.exists() or dst.is_symlink():
        raise ValueError("需要独立的新文件，禁止覆盖")
    if (src.suffix.lower() != ".blend" or dst.suffix.lower() != ".blend" or
            checksum(src) != params["source_hash"] or checksum(patch) != params["digest"]):
        raise ValueError("源文件、补丁或格式已改变")
    bpy.ops.wm.open_mainfile(filepath=str(src), load_ui=False, use_scripts=False)
    with np.load(patch, allow_pickle=False) as z:
        old, new, loops = z["old"], z["new"], z["loop"]
    if (old.shape != new.shape or new.shape != (*loops.shape, 2) or
            not np.isfinite(new).all() or new.min() < 0 or new.max() > 1):
        raise ValueError("无效 UV 坐标")
    first, offset = 0, 0
    names = params["objects"]
    if not names or len(names) != len(set(names)):
        raise ValueError("对象列表为空或重复")
    for name in names:
        obj = bpy.context.scene.objects.get(name)
        if obj is None or obj.type != "MESH" or obj.library or obj.data.library or obj.mode != "OBJECT":
            raise ValueError("缺少本地可编辑对象")
        if obj.data.users > 1:
            obj.data = obj.data.copy()
        mesh = obj.data
        mesh.calc_loop_triangles()
        layer = next((v for v in mesh.uv_layers if v.active_render), None)
        if not layer:
            raise ValueError("原渲染层不存在")
        length = len(mesh.loop_triangles)
        sl = slice(first, first+length)
        idx = np.array([tri.loops[:] for tri in mesh.loop_triangles])
        if not np.array_equal(idx+offset, loops[sl]):
            raise ValueError("三角切分或面角索引发生变化")
        original = np.asarray([item.uv[:] for item in layer.data])
        if not np.array_equal(original[idx], old[sl]):
            raise ValueError("UV 不是该快照的渲染层")
        proposed = original.copy()
        proposed[idx] = new[sl]
        if not np.array_equal(proposed[idx], new[sl]):
            raise ValueError("共享面角被赋予不同坐标")
        layer.data.foreach_set("uv", proposed.astype("f4").ravel())
        mesh.update()
        first += length
        offset += len(mesh.loops)
    if first != len(new) or dst.exists() or dst.is_symlink() or checksum(src) != params["source_hash"]:
        raise ValueError("成员不全或文件发生变化")
    result = bpy.ops.wm.save_as_mainfile(filepath=str(dst), copy=True, check_existing=True, relative_remap=True)
    if "FINISHED" not in result or not dst.is_file() or checksum(src) != params["source_hash"]:
        raise ValueError("另存或源文件复核失败")
    return dict(path=str(dst), sha256=checksum(dst), triangles=first)
