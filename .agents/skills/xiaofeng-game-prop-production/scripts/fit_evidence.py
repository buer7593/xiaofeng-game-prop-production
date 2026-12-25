"""Optional Blender assembly evidence. Inspection only, no global pass or fixes."""
from collections import Counter, defaultdict
from math import isfinite
from pathlib import Path
import runpy


def require(ok, detail):
    if not ok:
        raise ValueError("fit_check: " + detail)


def number(x):
    return type(x) in (int, float) and isfinite(x)


def settings(config, current):
    if config is True:
        config = {"surfaces": True, "islands": True}
    require(isinstance(config, dict) and set(config) <= {
        "surfaces", "islands", "shots", "limit", "hit_tolerance"}, "unknown setting")
    limit = config.get("limit", 16)
    require(type(limit) is int and limit > 0, "limit must be a positive integer")
    hit = config.get("hit_tolerance", 0.0001)
    require(number(hit) and hit >= 0, "invalid hit tolerance")
    surf, parts = config.get("surfaces", "shots" in config), config.get("islands", False)
    require(all(type(item) is bool or isinstance(item, dict) for item in (surf, parts)),
            "provide bool or settings")
    require(surf is not False or parts is not False, "select surfaces or islands")
    if parts is not False:
        parts = {} if parts is True else dict(parts)
        require(set(parts) <= {"gap", "search", "anchors"}, "unknown islands setting")
        gap = parts.setdefault("gap", 0.0)
        search = parts.setdefault("search", gap)
        require(number(gap) and number(search) and 0 <= gap <= search, "require 0 <= gap <= search")
        anchors = parts.setdefault("anchors", [])
        require(isinstance(anchors, list), "anchors must be a list")
        for entry in anchors:
            require((isinstance(entry, str) and entry.strip()) or (
                isinstance(entry, list) and len(entry) == 2 and isinstance(entry[0], str)
                and entry[0].strip() and type(entry[1]) is int and entry[1] >= 0),
                "anchor must be an object name or [name, vertex]")
    if surf is not False:
        surf = {} if surf is True else dict(surf)
        require("sample_limit" not in surf, "use limit, not sample_limit")
    plan = defaultdict(dict)
    if "shots" not in config:
        plan[current] = {}
    else:
        shots = config["shots"]
        require(surf is not False and isinstance(shots, list) and shots, "shots require surfaces and a nonempty list")
        for shot in shots:
            require(isinstance(shot, dict) and set(shot) <= {"camera", "frame", "size"}, "unknown shot setting")
            name, size = shot.get("camera"), shot.get("size")
            frame = shot.get("frame", current)
            require(number(frame), "non-finite frame")
            require(isinstance(name, str) and name.strip() and name not in plan[frame], "missing or duplicate camera per frame")
            require(isinstance(size, (list, tuple)) and len(size) == 2 and all(
                type(n) is int and n > 0 for n in size), "expected [width,height]")
            plan[frame][name] = list(size)
    return surf, parts, plan, limit, hit


def disjoint(length):
    parent = list(range(length))

    def find(i):
        while i != parent[i]:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def join(u, v):
        a, b = find(u), find(v)
        if a != b:
            parent[b] = a

    return find, join


def roots(length, edges):
    find, join = disjoint(length)
    for u, v in edges:
        join(u, v)
    return [find(i) for i in range(length)]


def split(ob):
    """Retain evaluated vertex identifiers, even for several shells in one mesh."""
    from mathutils.bvhtree import BVHTree
    mesh = ob.data
    mesh.calc_loop_triangles()
    points = [ob.matrix_world @ p.co for p in mesh.vertices]
    labels = roots(len(points), (e.vertices for e in mesh.edges))
    faces = defaultdict(list)
    for tri in mesh.loop_triangles:
        faces[labels[tri.vertices[0]]].append(tuple(tri.vertices))
    indices = defaultdict(list)
    for i, label in enumerate(labels):
        indices[label].append(i)
    for label, ids in indices.items():
        if not faces[label]:
            continue
        remap = {v: i for i, v in enumerate(ids)}
        verts = [points[i] for i in ids]
        tris = [tuple(remap[x] for x in f) for f in faces[label]]
        bounds = tuple([op(v[k] for v in verts) for k in range(3)] for op in (min, max))
        tree = BVHTree.FromPolygons(verts, tris, all_triangles=True)
        yield (ob.name, ids[0]), ids, (verts, tris, bounds, tree)


def connections(objects, opts, limit, bounds_pairs, separation):
    import numpy as np
    labels, solids, anchors = [], [], defaultdict(set)
    by_name = defaultdict(set)
    wanted = {tuple(x) for x in opts["anchors"] if isinstance(x, list)}
    skipped = {}
    for ob in objects:
        vertices = 0
        for label, indices, body in split(ob):
            n = len(labels)
            by_name[ob.name].add(n)
            vertices += len(indices)
            if wanted:
                for i in indices:
                    if (ob.name, i) in wanted:
                        anchors[(ob.name, i)].add(n)
            labels.append(label)
            solids.append(body)
        if vertices != len(ob.data.vertices) or not vertices:
            skipped[ob.name] = len(ob.data.vertices) - vertices
    require(solids, "no triangle shells in scope")
    targets = set()
    for ref in opts["anchors"]:
        found = by_name[ref] if isinstance(ref, str) else anchors[tuple(ref)]
        require(found, "missing anchor " + str(ref))
        targets.update(found)
    lo, hi = (np.array([s[2][i] for s in solids]) for i in (0, 1))
    require(np.isfinite(lo).all() and np.isfinite(hi).all(), "invalid bounds")
    gap, search = opts["gap"], opts["search"]
    find, join = disjoint(len(solids))
    for ii, jj in bounds_pairs(lo, hi, gap):
        for i, j in zip(ii.tolist(), jj.tolist()):
            if find(i) != find(j) and separation(solids[i], solids[j], limit=gap) <= gap:
                join(i, j)
    groups = defaultdict(list)
    labels_by_part = [find(i) for i in range(len(solids))]
    for i, group in enumerate(labels_by_part):
        groups[group].append(i)
    held = {labels_by_part[i] for i in targets}
    closest = {}
    if search > gap and len(groups) > 1:
        for ii, jj in bounds_pairs(lo, hi, search):
            for i, j in zip(ii.tolist(), jj.tolist()):
                a, b = labels_by_part[i], labels_by_part[j]
                if a == b:
                    continue
                d = separation(solids[i], solids[j], limit=search)
                if d > search:
                    continue
                for origin, left, right in ((a, i, j), (b, j, i)):
                    if origin not in closest or d < closest[origin]["distance"]:
                        closest[origin] = dict(part=labels[left], other=labels[right], distance=d)
    items = []
    for key, group in groups.items():
        tags = [labels[i] for i in group]
        items.append(dict(shells=len(tags), anchor=key in held if held else None,
                          members=tags[:limit], omitted=max(0, len(tags)-limit),
                          nearest=closest.get(key), bounds=[lo[group].min(0).tolist(), hi[group].max(0).tolist()]))
    items.sort(key=lambda r: (bool(r["anchor"]), -(r["nearest"] or {}).get("distance", -1), -r["shells"]))
    return dict(shells=len(solids), clusters=len(groups), anchor_clusters=len(held),
                separate_from_anchors=len(groups)-len(held) if held else None,
                items=items[:limit], omitted=max(0, len(items)-limit), skipped_vertices=skipped,
                scope="Vertex/edge islands with surface contacts. Separation from named anchors does not diagnose floating or load transfer.")


def projection(scene, graph, camera, size, tree, tolerance):
    from mathutils import Vector
    require(camera is not None and camera.type == "CAMERA", "missing camera")
    camera = camera.evaluated_get(graph)
    require(camera.data.type in ("PERSP", "ORTHO"), "only perspective and orthographic cameras")
    w, h = size
    eye = camera.matrix_world.normalized().inverted()
    render = scene.render
    clip = camera.calc_matrix_camera(graph, x=w, y=h, scale_x=render.pixel_aspect_x,
                                    scale_y=render.pixel_aspect_y) @ eye
    forward = -camera.matrix_world.normalized().to_3x3().col[2]
    near, far = camera.data.clip_start, camera.data.clip_end

    def project(point):
        if point is None:
            return "no_point", None
        target = Vector(point)
        depth = -(eye @ target).z
        q = clip @ target.to_4d()
        if not near <= depth <= far or q.w <= 0 or abs(q.x) > q.w or abs(q.y) > q.w:
            return "outside", None
        pixel = [(1+q.x/q.w)*w/2, (1-q.y/q.w)*h/2]
        ray = ((target-camera.matrix_world.translation).normalized()
               if camera.data.type == "PERSP" else forward)
        distance = (depth-near)/ray.dot(forward)
        hit = tree.ray_cast(target-ray*distance, ray, distance+tolerance)[3]
        if hit is None:
            return "unresolved", pixel
        return ("exposed" if abs(distance-hit) <= tolerance else "occluded"), pixel
    return project


def material(ob, idx):
    slot = ob.data.polygons[idx].material_index
    return ob.material_slots[slot].material if slot < len(ob.material_slots) else None


def relation(a, b):
    if a is None or b is None:
        return "unassigned"
    return "same" if a == b else "different"


def surfaces(objects, settings, projectors, limit, scan):
    index = {ob.name: ob for ob in objects}
    totals = Counter()
    visibility = {name: Counter() for name in projectors}
    examples = defaultdict(list)

    def sample(kind, pair):
        left, right = pair["a"], pair["b"]
        m, n = [material(index[ob], face) for ob, face in (left, right)]
        relation_name = relation(m, n)
        totals[relation_name] += 1
        totals["cross_object" if left[0] != right[0] else "within_object"] += 1
        views = {}
        for name, project in projectors.items():
            status, pixel = project(pair["point"])
            visibility[name][status] += 1
            if status == "exposed":
                views[name] = pixel
        if views:
            totals["exposed"] += 1
            if relation_name == "different":
                totals["exposed_different"] += 1
        group = ("exposed_" + relation_name) if views else ("not_exposed" if projectors else "unobserved")
        totals["group/" + group] += 1
        if len(examples[group]) < limit:
            names = [v.name if v else None for v in (m, n)]
            examples[group].append(dict(**pair, kind=kind, materials=names, relation=relation_name, pixels=views))

    data = scan(objects, "VIEWPORT", settings, on_same=sample)
    counts = data["counts"]
    n = counts["duplicate_same"] + counts["partial_same"]
    require(n == sum(totals[k] for k in ("same", "different", "unassigned")), "incomplete pair coverage")
    return dict(counts=counts, issues=data["issues"], same_facing=n,
                different_material=totals["different"], unassigned=totals["unassigned"],
                cross_object=totals["cross_object"], within_object=totals["within_object"],
                exposed=totals["exposed"] if projectors else None,
                exposed_different=totals["exposed_different"] if projectors else None,
                shots=visibility, examples=dict(examples),
                omitted={k: totals["group/"+k]-len(v) for k,v in examples.items()},
                scope="One overlap witness per pair. All pairs counted before display limits. Opposite contacts excluded. No shader or runtime flicker inference.")


def inspect(scene, graph, members, config, index_geometry, separation, auxiliary=()):
    from math import floor
    base = Path(__file__).resolve().parent
    core = base / "fit_geometry.py"
    if not core.is_file():
        core = base.parent / "references/scene-reconstruction/scripts/fit_geometry.py"
    common = runpy.run_path(str(core))
    start = scene.frame_current, scene.frame_subframe
    surf, parts, plan, limit, hit = settings(config, sum(start))
    geometry = common["options"]({"geometry": dict(surf, sample_limit=1)}) if surf is not False else None
    results = []
    try:
        for time, cameras in plan.items():
            if (scene.frame_current, scene.frame_subframe) != (floor(time), time % 1):
                scene.frame_set(floor(time), subframe=time % 1)
            require(abs(scene.frame_current + scene.frame_subframe - time) < 1e-5, "frame outside host range")
            group = [o.evaluated_get(graph) for o in members if o.type == "MESH" and o.name not in auxiliary and o.visible_get()]
            require(group and any(len(ob.data.polygons) for ob in group), "no visible mesh faces at requested frame")
            row = dict(frame=time, objects=len(group), cameras=cameras)
            if geometry is not None:
                tree = index_geometry(scene, graph)[0] if cameras else None
                projectors = {n: projection(scene, graph, scene.objects.get(n), size, tree, hit)
                              for n, size in cameras.items()}
                row["surfaces"] = surfaces(group, geometry, projectors, limit, common["scan"])
            if parts is not False:
                row["islands"] = connections(group, parts, limit, common["bounds_pairs"], separation)
            results.append(row)
    finally:
        if (scene.frame_current, scene.frame_subframe) != start:
            scene.frame_set(start[0], subframe=start[1])
    return dict(samples=results, limit=limit, hit_tolerance=hit, islands=parts, excluded_auxiliary=sorted(auxiliary),
                geometry={k:v for k,v in geometry.items() if k != "sample_limit"} if geometry else None,
                scope="Evaluated visible meshes by frame. Coordinates and gaps in world units. Auxiliaries excluded as candidates. All visible view-layer meshes occlude. No instances, transparency or physics. Face and vertex indices are local to each evaluated mesh.")
