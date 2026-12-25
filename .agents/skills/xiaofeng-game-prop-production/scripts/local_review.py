"""Local surface evidence. Pure geometry helpers also run without Blender.

Coordinates and distances use Blender world units. Positions in source topology
are transformed by the linear part only, to avoid translation-dependent loss of
precision. Evaluated contacts and camera coverage are measured independently.
"""
from collections import Counter, defaultdict
from hashlib import sha256
from struct import pack
from math import atan2, degrees, dist, fsum, hypot, isfinite
from pathlib import Path
import runpy


def _unit(vector):
    length = hypot(*vector)
    return tuple(x / length for x in vector) if length else None


def _mean(points):
    return tuple(fsum(c) / len(points) for c in zip(*points))


def _angle(g, a, b):
    return degrees(atan2(hypot(*g.cross(a, b)), g.dot(a, b)))


def _quad(g, q, tessellation, points):
    """Measure the actual Blender diagonal. Winding and scale do not set the sign."""
    v = [points[i] for i in q]
    edges = [g.sub(v[(k+1) % 4], v[k]) for k in range(4)]
    lengths = [hypot(*e) for e in edges]
    scale = max(lengths)
    eps = scale * scale * 1e-10
    turns = [g.cross(edges[k-1], edges[k]) for k in range(4)]
    axis = _unit(_mean(turns))
    pieces = [g.normal([points[j] for j in t]) for t in tessellation]
    valid = (len(pieces) == 2 and all(pieces) and len(set(q)) == 4 and
             len(set(tessellation[0]) & set(tessellation[1])) == 2 and
             set(q) == set(tessellation[0]) | set(tessellation[1]))
    warp = _angle(g, *pieces) if valid else None
    signs = [g.dot(t, axis) for t in turns] if axis else []
    # Opposite edges must cross on both segments, not just on their extensions.
    crossing = False
    projection = axis or _unit(max(turns, key=lambda a: hypot(*a)))
    if projection:
        s = [g.dot(t, projection) for t in turns]
        def opposite(a, b):
            return (a > eps and b < -eps) or (a < -eps and b > eps)
        crossing = any(opposite(s[k], s[(k+1) % 4]) and
                       opposite(s[(k+2) % 4], s[(k+3) % 4]) for k in (0, 1))
    if crossing:
        kind = "crossed_projection"
    elif not valid or not signs or min(abs(s) for s in signs) <= eps:
        kind = "degenerate_projection"
    elif min(signs) < 0:
        kind = "concave_projection"
    else:
        kind = "convex_projection"
    corners = [_angle(g, tuple(-x for x in edges[k-1]), edges[k])
               for k in range(4) if lengths[k-1] and lengths[k]]
    return dict(shape=kind, warp_deg=warp,
                diagonal=sorted(set(tessellation[0]) & set(tessellation[1])) if valid else None,
                min_corner_deg=min(corners, default=None), max_corner_deg=max(corners, default=None),
                edge_ratio=scale/min(lengths) if min(lengths) else None)


def shape_report(g, points, faces, tessellation, smooth, sharp, limit=6, warp_deg=None):
    """Angles at smooth joins, and change of turning rate along regular quad strips."""
    examples = []
    kinds = defaultdict(list)
    edges = defaultdict(list)
    normals = {}
    centers = {}
    for index, face in enumerate(faces):
        if len(face) == 4:
            measure = _quad(g, face, tessellation.get(index, ()), points)
            measure["face"] = index
            examples.append(measure)
            if measure["shape"] != "convex_projection":
                kinds[measure["shape"]].append(index)
        if len(face) < 3:
            continue
        center = centers[index] = _mean([points[i] for i in face])
        offset = [g.sub(points[i], center) for i in face]
        normals[index] = _unit(_mean([g.cross(offset[k-1], offset[k]) for k in range(len(face))]))
        for k, u in enumerate(face):
            v = face[(k+1) % len(face)]
            key = tuple(sorted((u, v)))
            across = (tuple(sorted((face[k-1], face[(k+2) % 4]))) if len(face) == 4 else None)
            edges[key].append((index, u, v, across))
    skipped = Counter()
    joins = {}
    for edge, sides in edges.items():
        if len(sides) != 2:
            skipped["boundary" if len(sides) == 1 else "nonmanifold"] += 1
            continue
        (f, u, v, prev), (h, x, y, following) = sides
        if (u, v) != (y, x) or f == h:
            skipped["inconsistent"] += 1
            continue
        if edge in sharp or not smooth[f] or not smooth[h]:
            skipped["sharp_or_flat"] += 1
            continue
        a, b = normals[f], normals[h]
        tangent = _unit(g.sub(points[v], points[u]))
        if not (a and b and tangent):
            skipped["undefined"] += 1
            continue
        width = sum(hypot(*g.cross(g.sub(centers[k], points[u]), tangent)) for k in (f, h))
        if not width or not isfinite(width):
            skipped["undefined"] += 1
            continue
        bend = _angle(g, a, b)
        if g.dot(g.cross(a, b), tangent) < 0:
            bend = -bend
        joins[edge] = (bend, width, prev, following, f, h)
    bends, changes = [], []
    for edge, (angle, width, prev, following, f, h) in joins.items():
        item = dict(edge=list(edge), faces=[f, h], turn_deg=angle, span=width)
        bends.append(item)
        if prev not in joins or following not in joins or len({prev, following, edge}) < 3:
            continue
        # Compare the local rate to the two neighboring turns. Equal angles
        # sampled at different spacings are not assumed to be equally smooth.
        p, q = joins[prev], joins[following]
        common = min(p[1], width, q[1])
        expected = common * (p[0] + q[0]) / (p[1] + q[1])
        sample = common * angle / width
        changes.append(dict(item, neighbors=[list(prev), list(following)],
                            adjacent_turns_deg=[p[0], q[0]], adjacent_spans=[p[1], q[1]],
                            common_span=common, scaled_deg=sample,
                            estimated_deg=expected, deviation_deg=abs(sample-expected)))
    bends.sort(key=lambda x: (-abs(x["turn_deg"]), x["edge"]))
    changes.sort(key=lambda x: (-x["deviation_deg"], x["edge"]))
    ranked = sorted((row for row in examples if row["warp_deg"] is not None),
                    key=lambda row: (-row["warp_deg"], row["face"]))
    skinny = sorted((row for row in examples if row["min_corner_deg"] is not None),
                    key=lambda row: (row["min_corner_deg"], row["face"]))
    quad = dict(count=len(examples), measured=len(ranked), unmeasured=len(examples)-len(ranked),
                max_warp_deg=ranked[0]["warp_deg"] if ranked else None,
                shapes=dict(kinds), largest_twists=ranked[:limit], narrow_corners=skinny[:limit])
    if warp_deg is not None:
        # A caller-supplied locator, never a pass/fail rule. Keep IDs even when examples are capped.
        quad["above"] = dict(degrees=warp_deg, faces=[x["face"] for x in ranked if x["warp_deg"] > warp_deg])
    ids = sorted(tuple(turn["edge"]) for turn in changes)
    strip_map = sha256(b"".join(pack("<QQ", *e) for e in ids)).hexdigest()
    return dict(quads=quad, strip_map=strip_map, surface=dict(smooth_edges=len(bends), omitted=dict(skipped),
                strip_samples=len(changes), max_turn_deg=abs(bends[0]["turn_deg"]) if bends else None,
                max_deviation_deg=changes[0]["deviation_deg"] if changes else None,
                turns=bends[:limit], changes=changes[:limit]))


def source_report(g, obj, digest, limit, warp_deg):
    mesh = obj.data
    mesh.calc_loop_triangles()
    matrix = obj.matrix_world.to_3x3()
    points = [tuple(matrix @ v.co) for v in mesh.vertices]
    if not all(all(isfinite(x) for x in v) for v in points):
        raise ValueError("源网格含非有限坐标")
    faces = [tuple(p.vertices) for p in mesh.polygons]
    smooth = [p.use_smooth for p in mesh.polygons]
    sharp = {tuple(sorted(e.vertices)) for e in mesh.edges if e.use_edge_sharp}
    tris = defaultdict(list)
    for t in mesh.loop_triangles:
        tris[t.polygon_index].append(tuple(t.vertices))
    row = shape_report(g, points, faces, tris, smooth, sharp, limit, warp_deg)
    row.update(index_map=digest([len(points), faces]), shading=digest([smooth, sorted(sharp)]))
    return row


def _ring(segments):
    """One closed loop only. Multiple walls or branching cuts need explicit interpretation."""
    graph = defaultdict(set)
    for a, b in segments:
        if a != b:
            graph[a].add(b)
            graph[b].add(a)
    if len(graph) < 3 or any(len(n) != 2 for n in graph.values()):
        return None
    start = min(graph)
    path = [start]
    seen = {start}
    while True:
        previous = {path[-2]} if len(path) > 1 else set()
        nxt = min(graph[path[-1]] - previous)
        if nxt == start:
            return path if len(path) == len(graph) else None
        if nxt in seen:
            return None
        path.append(nxt)
        seen.add(nxt)


def _slice(coords, triangles, eps):
    # Intersections are keyed by original edges rather than approximate floating point positions.
    points, segments = {}, set()
    for tri in triangles:
        hits = set()
        if all(abs(coords[i][2]) <= eps for i in tri):
            return None, "coplanar_section"
        for i, j in zip(tri, (*tri[1:], tri[0])):
            a, b = coords[i], coords[j]
            if abs(a[2]) <= eps:
                k = (i, i)
                points[k] = a[:2]
                hits.add(k)
            elif abs(b[2]) > eps and (a[2] < 0) != (b[2] < 0):
                k = tuple(sorted((i, j)))
                f = a[2] / (a[2]-b[2])
                points[k] = tuple(a[c]+(b[c]-a[c])*f for c in (0, 1))
                hits.add(k)
        if len(hits) == 2:
            segments.add(tuple(sorted(hits)))
        elif len(hits) > 2:
            return None, "ambiguous_section"
    loop = _ring(segments)
    if not loop:
        return None, "open_or_multiple_sections" if segments else "no_section"
    return [points[k] for k in loop], None


def _walls(loop, eps):
    # Each inward support line must contain the entire section in its half-plane.
    center = _mean(loop)
    walls = []
    for a, b in zip(loop, loop[1:] + loop[:1]):
        normal = _unit((a[1]-b[1], b[0]-a[0]))
        if not normal or dist(a, b) <= eps:
            return None
        def dot(p):
            return normal[0]*(p[0]-a[0]) + normal[1]*(p[1]-a[1])
        d = dot(center)
        if abs(d) <= eps:
            return None
        sign = 1 if d > 0 else -1
        if any(sign * dot(p) < -eps for p in loop):
            return None
        walls.append((a, (sign*normal[0], sign*normal[1])))
    return walls


def section(g, insert, housing, axis, limit=6):
    """Signed margin of an end rim within a single convex exterior. Not a bore/force test."""
    def missing(reason):
        return dict(coverage="unmeasured", reason=reason)
    axis = _unit(axis)
    if not axis:
        raise ValueError("截面轴不能为零")
    ref = min(((1,0,0), (0,1,0), (0,0,1)), key=lambda v: abs(g.dot(axis, v)))
    x = _unit(g.cross(ref, axis))
    y = g.cross(axis, x)
    v, t = insert[:2]
    w, s = housing[:2]
    if not (len(v) and len(w) and len(t) and len(s)):
        return missing("no_geometry")
    top = max(v, key=lambda p: g.dot(p, axis))
    def coord(p):
        a = g.sub(p, top)
        return (g.dot(a, x), g.dot(a, y), g.dot(a, axis))
    inside, outer = list(map(coord, v)), list(map(coord, w))
    if not all(all(isfinite(c) for c in p) for p in inside+outer):
        return missing("nonfinite_section")
    radial = max(max(c)-min(c) for c in list(zip(*outer))[:2])
    # Use the cross-section scale rather than the length of a potentially long housing.
    eps = max(radial * 2e-6, 1e-12)
    if min(p[2] for p in outer) >= -eps or max(p[2] for p in outer) <= eps:
        return missing("end_not_inside_axial_span")
    terminal = {i for i, p in enumerate(inside) if abs(p[2]) <= eps}
    faces = [tri for tri in t if set(tri) <= terminal]
    if not faces:
        return missing("no_planar_end")
    counts = Counter(tuple(sorted((f[k-1], f[k]))) for f in faces for k in range(3))
    ring = _ring([edge for edge, count in counts.items() if count == 1])
    if (not ring or max(counts.values()) > 2 or
            set().union(*(set(f) for f in faces)) != terminal):
        return missing("ambiguous_end")
    loop, issue = _slice(outer, s, eps)
    if issue:
        return missing(issue)
    walls = _walls(loop, eps)
    if not walls:
        return missing("nonconvex_or_singular_section")
    margin = lambda p: min((p[0]-u[0])*n[0] + (p[1]-u[1])*n[1] for u,n in walls)
    ordered = sorted((margin(inside[i]), i) for i in ring)
    if min(margin(inside[i]) for i in terminal) < ordered[0][0]-eps:
        return missing("ambiguous_end")
    return dict(coverage="measured", samples=len(ring), tolerance=eps,
                outside=sum(d < -eps for d, i in ordered),
                on_boundary=sum(abs(d) <= eps for d, i in ordered),
                minimum=ordered[0][0], maximum=ordered[-1][0],
                axial_overlap=min(max(p[2] for p in outer), max(p[2] for p in inside)) -
                              max(min(p[2] for p in outer), min(p[2] for p in inside)),
                worst=[dict(margin=d, world=list(v[i])) for d, i in ordered[:limit]])


def _loss(stats, x, y, actor, target_depth, first_depth, normal_angle=None):
    loss = stats.setdefault(actor, dict(count=0, box=[x, y, x, y], example=[x, y],
                                        max_lead=0.0, coincident=0))
    loss["count"] += 1
    box = loss["box"]
    box[0], box[1] = min(box[0], x), min(box[1], y)
    box[2], box[3] = max(box[2], x), max(box[3], y)
    lead = target_depth-first_depth
    if lead <= max(abs(target_depth), abs(first_depth), 1e-8)*1e-6:
        loss["coincident"] += 1
    if lead > loss["max_lead"]:
        loss.update(example=[x,y], max_lead=lead)
        if normal_angle is not None:
            loss["normal_angle_at_example_deg"] = normal_angle


def blockers(name, samples):
    """Per-owner counts. Never equate the presence of an occluder with a defect."""
    lost = {}
    masks = defaultdict(sha256)
    solo = seen = unknown = 0
    for x, y, self_depth, other, first_depth, *angles in samples:
        solo += 1
        if other is None:
            unknown += 1
        elif other == name:
            seen += 1
        else:
            _loss(lost, x, y, other, self_depth, first_depth, *angles)
            masks[other].update(pack("<QQ", x, y))
    for actor, loss in lost.items():
        loss["mask"] = masks[actor].hexdigest()
    return dict(isolated=solo, visible=seen, unresolved=unknown,
                blockers=lost, coverage="empty" if not solo else "partial" if unknown else "sampled")


def _camera_map(scene, graph, camera, options, subjects, fetch, full, api):
    from mathutils import Vector
    size, roi = options["size"], options.get("roi")
    w, h = size
    rect = [0, 0, w, h] if roi is None else roi
    api.need(api.numbers(rect,4) and all(type(v) is int for v in rect)
             and 0 <= rect[0] < rect[2] <= w and 0 <= rect[1] < rect[3] <= h, "裁区应位于画幅内")
    cam, _, _, vp, ray, hit = api.camera_projection(scene, graph, camera, size)
    rows = {}
    for name in sorted(subjects):
        verts, _, _, tree = fetch(name)
        # The projected vertex bounds are conservative for triangles in front of the camera.
        corners = [vp @ Vector((*point, 1.0)) for point in verts]
        left, top, right, bottom = rect
        if min(c.w for c in corners) > 0:
            xs = [(c.x/c.w+1)*w/2 for c in corners]
            ys = [(1-c.y/c.w)*h/2 for c in corners]
            left, right = max(left, int(min(xs))-1), min(right, int(max(xs))+2)
            top, bottom = max(top, int(min(ys))-1), min(bottom, int(max(ys))+2)
        def sample():
            if left >= right or top >= bottom:
                return
            for y in range(top, bottom):
                for x in range(left, right):
                    beam = ray(x, y)
                    _, normal, _, depth = tree.ray_cast(*beam)
                    if depth is not None:
                        actor, first, other = hit(beam, full)
                        angle = None
                        if actor and actor != name and normal.length_squared and other.length_squared:
                            angle = degrees(normal.angle(other))
                        yield x, y, depth, actor, first, angle
        rows[name] = blockers(name, sample())
    return dict(camera=cam.name, size=size, roi=rect, items=rows,
                projection=api.fingerprint([cam.data.type, size, rect, [list(row) for row in vp]]))


def settings(value, objects, cameras):
    options = {} if value is True else value
    if not isinstance(options, dict) or set(options)-{"targets","near","cameras","sections","warp_deg","limit"}:
        raise ValueError("local_review 参数无效")
    def names(key, source):
        selected = options.get(key, True)
        if selected is True:
            return sorted(source)
        if not (isinstance(selected,list) and all(isinstance(n,str) and n in source for n in selected)
                and len(set(selected)) == len(selected) and (selected or key == "cameras")):
            raise ValueError("复核对象或镜头为空、重复或不在范围内")
        return sorted(selected)
    chosen = names("targets", objects)
    views = names("cameras", cameras)
    gap, limit, warp = options.get("near", 0.), options.get("limit", 4), options.get("warp_deg")
    def number(x):
        return type(x) in (int, float) and isfinite(x)
    if not number(gap) or gap < 0 or type(limit) is not int or limit < 1:
        raise ValueError("near 需为非负世界距离，limit 需为正整数")
    if "warp_deg" in options and not (number(warp) and 0 <= warp <= 180):
        raise ValueError("warp_deg 为 0 到 180 度间的查询角度")
    sections = options.get("sections", [])
    if not isinstance(sections, list):
        raise ValueError("sections 需为列表")
    keys = set()
    for item in sections:
        if not (isinstance(item, dict) and set(item)=={"insert","housing","axis"} and
                all(isinstance(item[k], str) and item[k] in objects for k in ("insert","housing"))
                and item["insert"] != item["housing"]):
            raise ValueError("指定不同且可见的截面零件")
        axis = item["axis"]
        if not (isinstance(axis, list) and len(axis) == 3 and all(map(number, axis))
                and 0 < hypot(*axis) < float("inf")):
            raise ValueError("截面轴需为非零三维方向")
        key = (item["insert"], item["housing"], _unit(axis))
        if key in keys:
            raise ValueError("重复截面")
        keys.add(key)
    return chosen, gap, views, sections, limit, warp


def _contacts(g, names, targets, near, boxes, fetch, separation, declared):
    import numpy as np
    folder = Path(__file__).resolve().parent
    path = folder / "fit_geometry.py"
    if not path.is_file():
        path = folder.parent / "references/scene-reconstruction/scripts/fit_geometry.py"
    pairs = runpy.run_path(str(path))["bounds_pairs"]
    low, high = (np.array([box[i] for box in boxes]) for i in [0,1])
    adjacent = []
    if not np.isfinite(low).all() or not np.isfinite(high).all():
        raise ValueError("复核范围含非有限坐标")
    indices = (ij for ii, jj in pairs(low, high, near) for ij in zip(ii.tolist(), jj.tolist()))
    for i, j in indices:
        a, b = sorted((names[i], names[j]))
        if a not in targets and b not in targets:
            continue
        left, right = fetch(a), fetch(b)
        kind = g.classify(left, right, g.box_bounds(left), g.box_bounds(right))
        if kind:
            gap = 0. if kind != "inside_box" else None
        elif near > 0:
            gap = separation(left, right, near)
            if not isfinite(gap) or gap > near:
                continue
            kind = "near"
        else:
            continue
        adjacent.append(dict(pair=[a,b], kind=kind, surface_gap=gap, declared=(a,b) in declared))
    return sorted(adjacent, key=lambda row: row["pair"])


def inspect(scene, graph, src, objects, quality, config, api, full):
    """A snapshot before animation sampling. Do not retain evaluated objects across frame changes."""
    enabled = config.get("local_review", False)
    cameras = config.get("views", {})
    focused = {name:opts["focus"] for name,opts in cameras.items() if opts.get("focus")}
    if config.get("local_review") is False or (enabled is False and not quality and not focused):
        return None
    g = api.geometry_tools()
    result = dict(schema=1, frame=scene.frame_current+scene.frame_subframe,
                  units=[scene.unit_settings.system, scene.unit_settings.scale_length])
    limit, warp = 4, None
    shapes = set(quality)
    render = scene.render
    result["render_reference"] = dict(camera=getattr(scene.camera,"name",None),
        resolution=[render.resolution_x, render.resolution_y], percent=render.resolution_percentage,
        pixel_aspect=[render.pixel_aspect_x,render.pixel_aspect_y],
        border=[render.border_min_x,render.border_min_y,render.border_max_x,render.border_max_y]
                if render.use_border else None,
        crop=bool(render.use_border and render.use_crop_to_border))
    result["cameras"] = {}
    cache = {}
    def fetch(n):
        if n not in cache:
            cache[n] = api.solid(objects[n])
        return cache[n]
    views = {}
    if enabled is not False:
        selected, near, views, sections, limit, warp = settings(enabled, objects, cameras)
        names = sorted(objects)
        result["exact"] = {n:api.fingerprint([[tuple(v.co) for v in objects[n].data.vertices],
                            [tuple(f.vertices) for f in objects[n].data.polygons]]) for n in names}
        selected = set(selected)
        # Evaluated world-space bounds, including modified geometry. Loose points never create contact.
        boxes = []
        for n in names:
            ob = objects[n]
            corners = [ob.matrix_world @ v.co for v in ob.data.vertices]
            boxes.append([[op(p[i] for p in corners) for i in range(3)] for op in (min,max)])
        motion = config.get("motion", {})
        contacts = motion.get("contacts", []) if isinstance(motion,dict) else []
        if not isinstance(contacts,list) or not all(isinstance(pair,list) and len(pair)==2
                and all(isinstance(n,str) for n in pair) for pair in contacts):
            raise ValueError("接合声明无效")
        declared = {tuple(sorted(pair)) for pair in contacts}
        adjacent = _contacts(g, names, selected, near, boxes, fetch, api.separation, declared)
        subjects = selected | {n for p in adjacent for n in p["pair"]}
        result.update(targets=sorted(selected), near=near, scope=names, contacts=adjacent,
                      subjects=sorted(subjects), sections=[])
        for spec in sections:
            result["sections"].append(dict(spec=spec, **section(g, fetch(spec["insert"]),
                                      fetch(spec["housing"]), spec["axis"], limit)))
        views = {key:subjects for key in views}
        shapes.update(subjects)
    elif focused:
        groups = config.get("groups", {"all":sorted(src)})
        views = {k:{n for group in keys for n in groups[group] if n in objects} for k,keys in focused.items()}
    if views and full is None:
        full = api.index_geometry(scene, graph)
    for cam, subjects in views.items():
        result["cameras"][cam] = _camera_map(scene, graph, scene.objects[cam],
                                              cameras[cam], subjects, fetch, full, api)
    result["shape"] = {n:source_report(g, src[n], api.fingerprint, limit, warp) for n in sorted(shapes)}
    return result
