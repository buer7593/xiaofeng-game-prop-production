"""Mesh index shared with the scene skill (level_scene.mesh_tree)."""


def mesh_tree(objects):
    """Use Blender's evaluated tessellation, preserving triangle to object mapping."""
    from mathutils.bvhtree import BVHTree
    import numpy as np

    vertices, triangles, ends, names = [], [], [], []
    offset = faces = 0
    for ob in objects:
        mesh = ob.data
        mesh.calc_loop_triangles()
        xyz = np.empty((len(mesh.vertices), 3), dtype='f')
        tri = np.empty((len(mesh.loop_triangles), 3), dtype='i')
        if not len(tri):
            raise ValueError(f"no triangles in {ob.name}")
        mesh.vertices.foreach_get('co', xyz.ravel())
        mesh.loop_triangles.foreach_get('vertices', tri.ravel())
        m = np.asarray(ob.matrix_world)
        world = xyz @ m[:3, :3].T + m[:3, 3]
        if not np.isfinite(world).all():
            raise ValueError(f"invalid coordinates in {ob.name}")
        vertices.append(world)
        triangles.append(tri + offset)
        offset += len(xyz)
        faces += len(tri)
        names.append(ob.name)
        ends.append(faces)
    tree = BVHTree.FromPolygons(np.concatenate(vertices).tolist(),
                                np.concatenate(triangles).tolist(), all_triangles=True)
    return tree, names, ends
