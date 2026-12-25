"""按需测量非邻面穿越、组内接触、子帧与方向间隙。只提供证据，不修改数据。"""
from collections import defaultdict
from math import floor, isfinite, sqrt, hypot


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def finite(x):
    return type(x) in (float, int) and isfinite(x)


def valid_time(t):
    return finite(t) and -1048574 <= t <= 1048574


def sample_times(times, current, substeps=1):
    """保留时间轴原始键时刻。substeps=2 在每两个不同样本间补一个中点。"""
    require(type(substeps) is int and substeps >= 1, "substeps 应为正整数")
    points = list(times) or [current]
    require(all(valid_time(t) for t in points), "帧号超出范围或不是有限数")
    keys = sorted(set(points))
    out = []
    for lo, hi in zip(keys, keys[1:]):
        out.append(lo)
        for i in range(1, substeps):
            mid = lo + (hi-lo) * (i/substeps)
            require(out[-1] < mid < hi, "无法区分相邻取样时刻")
            out.append(mid)
    out.append(keys[-1])
    return out


def seek(scene, time):
    # floor 对负时间同样成立。不能用 int(time) 截断负数。
    i = floor(time)
    scene.frame_set(i, subframe=time-i)
    require(abs(scene.frame_current + scene.frame_subframe - time) <= 1e-5, "宿主未到达请求帧")


def sub(a, b):
    return a[0]-b[0], a[1]-b[1], a[2]-b[2]


def dot(a, b):
    return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]


def cross(a, b):
    return (a[1]*b[2] - a[2]*b[1], a[2]*b[0] - a[0]*b[2], a[0]*b[1] - a[1]*b[0])


def normal(tri):
    n = cross(sub(tri[1],tri[0]), sub(tri[2],tri[0]))
    length = sqrt(dot(n,n))
    return tuple(v/length for v in n) if length else None


def internal_edges(vertices, tris, parents=None):
    """记录拆分内边另一侧的顶点，避免把穿越四边面内部对角线误判成贴边。"""
    sides=defaultdict(list)
    for index,tri in enumerate(tris):
        parent = parents[index] if parents is not None else None
        for i,p in enumerate(tri):
            a,b=sorted((tri[i-1],tri[i-2]))
            sides[parent,a,b].append((index,i,p))
    extra=defaultdict(dict)
    for pairs in sides.values():
        if len(pairs)==2:
            (a,i,p),(b,j,q)=pairs
            extra[a][i]=vertices[q]
            extra[b][j]=vertices[p]
    return extra


def cut_interval(tri, origin, unit, axis, eps, extra=None):
    """开三角形与另一面平面的交段。贴边、共面、单点接触不算穿越。"""
    d = [dot(sub(v,origin), unit) for v in tri]
    if min(d) >= -eps or max(d) <= eps:
        on=[i for i,x in enumerate(d) if abs(x)<=eps]
        if len(on)!=2 or not extra:
            return None
        k=3-sum(on)
        if k not in extra:
            return None
        other=dot(sub(extra[k],origin),unit)
        if abs(other)<=eps or (d[k]>0)==(other>0):
            return None
        return tuple(sorted(tri[i][axis] for i in on))
    vals = []
    for i,j in ((0,1),(1,2),(2,0)):
        if abs(d[i]) <= eps:
            vals.append(tri[i][axis])
        elif abs(d[j]) > eps and (d[i] < 0) != (d[j] < 0):
            t = d[i] / (d[i]-d[j])
            vals.append(tri[i][axis] + t*(tri[j][axis] - tri[i][axis]))
    return (min(vals), max(vals)) if len(vals) >= 2 else None


def crosses(x, y, first=None, second=None):
    """两三角片都横穿对方的平面，且穿线在双方内部有正长度。"""
    a, b = normal(x), normal(y)
    if a is None or b is None:
        return False
    line = cross(a,b)
    k = max(range(3), key=lambda i: abs(line[i]))
    if abs(line[k]) < 1e-9:
        return False
    # 取局部最小边长作为误差尺度，避免大平台吞掉小件。
    eps = 1e-7 * min(hypot(*sub(t[i],t[i-1])) for t in (x,y) for i in range(3))
    u = cut_interval(x,y[0],b,k,eps,first)
    if u is None:
        return False
    v = cut_interval(y,x[0],a,k,eps,second)
    return v is not None and min(u[1],v[1])-max(u[0],v[0]) > eps


def nonadjacent(vertices, polygons, tris, parents, overlaps):
    """同一对源面可能含多对相交三角片。保留两种计数，排除共点源面。"""
    candidates = sorted({(i,j) if i<j else (j,i) for i,j in overlaps if i != j})
    faces = [set(p) for p in polygons]
    edges = internal_edges(vertices,tris,parents) if candidates else {}
    hits = defaultdict(int)
    tested = 0
    for i,j in candidates:
        p,q = parents[i],parents[j]
        if p == q or not faces[p].isdisjoint(faces[q]):
            continue
        tested += 1
        if crosses([vertices[k] for k in tris[i]], [vertices[k] for k in tris[j]],edges.get(i),edges.get(j)):
            hits[tuple(sorted((p,q)))] += 1
    return dict(candidates=tested, triangle_pairs=sum(hits.values()), pair_count=len(hits),
                face_pairs=[list(k) for k in sorted(hits)],
                faces=sorted({i for k in hits for i in k}),
                scope="Strict transverse crossings of disjoint source faces. Shared vertices, tangency and coplanar overlap excluded.")


def source_crossings(mesh):
    from mathutils.bvhtree import BVHTree
    mesh.calc_loop_triangles()
    vs = [tuple(v.co) for v in mesh.vertices]
    ts = [tuple(t.vertices) for t in mesh.loop_triangles]
    parents = [t.polygon_index for t in mesh.loop_triangles]
    if not ts:
        return nonadjacent(vs,[],[],[],[])
    tree = BVHTree.FromPolygons(vs,ts,all_triangles=True)
    return nonadjacent(vs, [p.vertices for p in mesh.polygons], ts, parents, tree.overlap(tree))


def box_bounds(solid):
    """只认一个闭合的世界轴向长方体。非箱体不能用包围盒代替真实表面。"""
    vs,ts,(lo,hi),_ = solid
    if len(vs)!=8 or len(ts)!=12:
        return None
    widths = sub(hi,lo)
    if min(widths) <= 0:
        return None
    codes = []
    for v in vs:
        code = []
        for i in range(3):
            d = min(abs(v[i]-lo[i]),abs(v[i]-hi[i]))
            if d > widths[i]*1e-6:
                return None
            code.append(int(v[i]-lo[i] > widths[i]*.5))
        codes.append(tuple(code))
    if len(set(codes)) != 8:
        return None
    sides = defaultdict(list)
    for tri in ts:
        face = [codes[i] for i in tri]
        same = [(k,face[0][k]) for k in range(3) if face[0][k]==face[1][k]==face[2][k]]
        if len(set(tri)) != 3 or len(same)!=1:
            return None
        sides[same[0]].append(set(face))
    if len(sides)!=6:
        return None
    for pieces in sides.values():
        if len(pieces)!=2:
            return None
        common = pieces[0] & pieces[1]
        if len(common)!=2:
            return None
        a,b = common
        if sum(i!=j for i,j in zip(a,b))!=2:
            return None
    return lo,hi


def clipped(poly, axis, value, direction):
    """在一个半空间内保留多边形，包含落在边界上的点。"""
    result = []
    for i,b in enumerate(poly):
        a = poly[i-1]
        da, db = direction*(a[axis]-value), direction*(b[axis]-value)
        if da*db < 0:
            t = da/(da-db)
            result.append(tuple(x+t*(y-x) for x,y in zip(a,b)))
        if db >= 0:
            result.append(b)
    return result


def projected_area(poly,x,y):
    """正面积投影；以首点为局部原点，避免世界平移影响。"""
    if len(poly)<3:
        return False
    origin=poly[0]
    points=[(v[x]-origin[x],v[y]-origin[y]) for v in poly]
    area=sum(a*d-b*c for (a,b),(c,d) in zip(points,points[1:]))
    scale=max(hypot(*p) for p in points)
    return abs(area)>scale*scale*1e-12


def plane_gap(bounds, moving, face):
    """在接收面实际矩形内裁切探测三角片。结果沿指定面外法向，非最小平移量。"""
    if bounds is None:
        return None, "unsupported_reference"
    lo,hi = bounds
    axis = "XYZ".index(face[1])
    sign = 1 if face[0]=="+" else -1
    edge = hi[axis] if sign>0 else lo[axis]
    across = [k for k in range(3) if k!=axis]
    vs,ts,(low,high),_ = moving
    if any(min(high[k],hi[k]) <= max(low[k],lo[k]) for k in across):
        return None, "no_footprint"
    if (low[axis]+high[axis]-lo[axis]-hi[axis])*sign <= 0:
        return None, "opposite_or_ambiguous"
    if all(lo[k] < low[k] and high[k] < hi[k] for k in across):
        if any(projected_area([vs[i] for i in ids],*across) for ids in ts):
            return sign*((low[axis] if sign>0 else high[axis])-edge), "measured"
        return None,"no_footprint"
    best = None
    for tri in ts:
        p = [vs[i] for i in tri]
        for k in across:
            p = clipped(clipped(p,k,lo[k],1),k,hi[k],-1)
            if not p:
                break
        if not projected_area(p,*across):
            continue
        val = min((x[axis]-edge)*sign for x in p)
        best = val if best is None else min(best,val)
    return (best,"measured") if best is not None else (None,"no_footprint")

def patch_gap(reference, moving, face):
    """切角、分段或带孔端面只用极值平面的实际三角片。斜面不作平面推断。"""
    verts, faces, (lo,hi), _ = reference
    axis = "XYZ".index(face[1])
    sign = 1 if face[0]=="+" else -1
    edge = hi[axis] if sign>0 else lo[axis]
    x,y = (axis+1)%3,(axis+2)%3
    span = hi[axis]-lo[axis]
    patches=[]
    for ids in faces:
        if not all(abs(verts[k][axis]-edge) <= span*1e-6 for k in ids):
            continue
        points = [verts[i] for i in ids]
        a,b,c=points
        orient=cross(sub(b,a),sub(c,a))[axis]
        if orient:
            patches.append(points if orient>0 else [a,c,b])
    if not patches:
        return None,"unsupported_reference"
    vs,ts,(low,high),_ = moving
    if (low[axis]+high[axis]-lo[axis]-hi[axis])*sign <= 0:
        return None,"opposite_or_ambiguous"
    best=None
    for patch in patches:
        if any(max(p[j] for p in patch) <= low[j] or min(p[j] for p in patch) >= high[j] for j in (x,y)):
            continue
        for tri in ts:
            poly=[vs[i] for i in tri]
            for i,b in enumerate(patch):
                a=patch[i-1]
                dx,dy=b[x]-a[x],b[y]-a[y]
                distances=[dx*(p[y]-a[y])-dy*(p[x]-a[x]) for p in poly]
                out=[]
                for j,p in enumerate(poly):
                    u,v=distances[j-1],distances[j]
                    if u*v<0:
                        t=u/(u-v)
                        out.append(tuple(l+t*(r-l) for l,r in zip(poly[j-1],p)))
                    if v>=0:
                        out.append(p)
                poly=out
                if not poly:
                    break
            if projected_area(poly,x,y):
                gap=min((p[axis]-edge)*sign for p in poly)
                best=gap if best is None else min(best,gap)
    return (best,"measured") if best is not None else (None,"no_footprint")


def probes(spec, names):
    require(isinstance(spec,list), "probes 应为列表")
    result=[]
    for row in spec:
        require(isinstance(row,dict) and set(row)<={"pair","face","axis","when","tolerance"},
                "探针选项无效")
        pair = row.get("pair")
        require(isinstance(pair,list) and len(pair)==2 and pair[0]!=pair[1] and
                all(isinstance(n,str) and n in names for n in pair), "探针需指定两个不同的网格")
        require(("face" in row) != ("axis" in row), "选择一个接触面或一根轴")
        if "face" in row:
            require(row["face"] in ("+X","-X","+Y","-Y","+Z","-Z"), "面方向应含正负号")
        else:
            require(row["axis"] in ("X","Y","Z"), "轴应为 X、Y 或 Z")
        if "when" in row:
            q = row["when"]
            require(isinstance(q,list) and len(q)==2 and all(valid_time(x) for x in q) and q[0]<=q[1],
                    "when 应为有序帧区间")
        eps = row.get("tolerance",0.0)
        require(finite(eps) and eps>=0, "tolerance 应为非负有限数")
        require(not any(r["spec"] == row for r in result), "重复的探针")
        result.append(dict(spec=dict(row),samples=[],unmeasured=[]))
    return result


def group_pairs(names, fetch):
    """按横轴范围筛选，仍对旋转后的真实网格做窄相检查。"""
    active = []
    for n in sorted(names,key=lambda k:(fetch(k)[2][0][0],k)):
        lo,hi = fetch(n)[2]
        active = [other for other in active if fetch(other)[2][1][0]>=lo[0]]
        for other in active:
            a,b = fetch(other)[2]
            if all(lo[k]<=b[k] and a[k]<=hi[k] for k in (1,2)):
                yield tuple(sorted((other,n)))
        active.append(n)


def classify(a, b, box_a, box_b):
    """接合与穿插分别保留。没有证据时不从包围盒相交推断穿入。"""
    for solid,probe in ((box_a,b),(box_b,a)):
        if solid is not None:
            lo,hi = solid
            eps = min(sub(hi,lo))*1e-6
            if any(all(lo[k]+eps < v[k] < hi[k]-eps for k in range(3)) for v in probe[0]):
                return "inside_box"
    overlaps = a[3].overlap(b[3])
    for i,j in overlaps:
        if crosses([a[0][v] for v in a[1][i]], [b[0][v] for v in b[1][j]]):
            return "crossing"
    if overlaps:
        # 两个物体的交线也可能刚好落在三角切分的内边上。
        ea,eb = internal_edges(a[0],a[1]), internal_edges(b[0],b[1])
        for i,j in overlaps:
            if crosses([a[0][v] for v in a[1][i]], [b[0][v] for v in b[1][j]],ea.get(i),eb.get(j)):
                return "crossing"
        return "surface_only"
    return None


def monitor_frame(time, fetch, groups, within, declarations, measurements, events, origins):
    boxes = {}
    def box(n):
        if n not in boxes:
            boxes[n]=box_bounds(fetch(n))
        return boxes[n]

    for row in measurements:
        spec = row["spec"]
        if "when" in spec and not spec["when"][0] <= time <= spec["when"][1]:
            continue
        a,b = spec["pair"]
        if "face" in spec:
            bounds = box(a)
            if bounds is None:
                gap,state = patch_gap(fetch(a), fetch(b), spec["face"])
            else:
                gap,state = plane_gap(bounds, fetch(b), spec["face"])
            if gap is None:
                row["unmeasured"].append([time,state])
                continue
        else:
            axis = "XYZ".index(spec["axis"])
            diff = sub(origins(a),origins(b))
            gap = hypot(*(d for i,d in enumerate(diff) if i!=axis))
        row["samples"].append([time,gap])

    cache = {}
    for name in within:
        for pair in group_pairs(groups[name],fetch):
            a,b = pair
            if pair not in cache:
                cache[pair] = classify(fetch(a),fetch(b),box(a),box(b))
            reason = cache[pair]
            if not reason:
                continue
            expected = pair in declarations or (b,a) in declarations
            event = events.setdefault((name,pair),dict(group=name,pair=list(pair),
                      expected_contact=expected,penetration_frames=[],surface_frames=[],reasons={}))
            field = "surface_frames" if reason=="surface_only" else "penetration_frames"
            event[field].append(time)
            event["reasons"][reason]=event["reasons"].get(reason,0)+1


def conclude(measurements, events, groups, within, times, declarations):
    for row in measurements:
        spec = row["spec"]
        samples = row["samples"]
        eps = spec.get("tolerance",0.0)
        row["minimum"] = min(samples,key=lambda x:x[1],default=None)
        row["maximum"] = max(samples,key=lambda x:x[1],default=None)
        row["coverage"] = ("partial" if row["unmeasured"] else "complete") if samples else "unmeasured"
        row["negative"] = sum(x[1]<-eps for x in samples)
        row["positive"] = sum(x[1]>eps for x in samples)
        row["within_tolerance"] = len(samples)-row["negative"]-row["positive"]
    rows = [events[k] for k in sorted(events)]
    return dict(groups={name:sorted(groups[name]) for name in within},frames=len(times),hits=rows,
                declared=[list(p) for p in sorted(declarations)
                          if any(set(p)<=set(groups[name]) for name in within)],
                probes=measurements,
                scope="Sampled evaluated meshes in world units. Box inclusion or transverse crossing is evidence, not a verdict. Other containment, contact forces and continuous collision are not covered. Axis offsets use object origins; face gaps measure a world-axis terminal plane in its footprint, not a penetration vector.")
