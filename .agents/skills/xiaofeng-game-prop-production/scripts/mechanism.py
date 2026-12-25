"""可选的轴向套接和传动相位测量。只用当前求值结果，不反解驱动器或改动资产。"""
from math import atan2, degrees, hypot, isfinite


def _unit(v):
    n = hypot(*v)
    if not isfinite(n) or n == 0:
        raise ValueError("无有效方向")
    return tuple(x/n for x in v)


def _direction(value, gm):
    if isinstance(value, str) and value in ("X", "Y", "Z", "+X", "+Y", "+Z", "-X", "-Y", "-Z"):
        sign = -1. if value.startswith("-") else 1.
        return tuple(sign if c == value[-1] else 0. for c in "XYZ")
    gm.require(isinstance(value, list) and len(value) == 3 and all(map(gm.finite, value)),
               "方向需为带符号的轴名或非零三维向量")
    return _unit(value)


def _basis(m):
    return [tuple(m[i][j] for i in range(3)) for j in range(3)]


def _origin(m):
    return tuple(m[i][3] for i in range(3))


def _apply(cols, vector):
    return tuple(sum(a*b for a,b in zip(row, vector)) for row in zip(*cols))


def _reference(m, gm):
    # 只去除载体的平移和旋转，长度仍以世界单位计。镜像和剪切时不猜正向。
    axes = [_unit(v) for v in _basis(m)]
    if gm.dot(gm.cross(*axes[:2]), axes[2]) < 1 - 1e-8:
        raise ValueError("载体存在剪切或镜像")
    return axes


def _intervals(solid, origin, direction, trim, gm):
    """三角面沿轴投影的并集。两个分离导向段之间的空隙不补齐。"""
    vertices, faces = solid[:2]
    p = [gm.dot(gm.sub(v, origin), direction) for v in vertices]
    if not faces or not all(map(isfinite, p)):
        raise ValueError("无有效导向面")
    spans = []
    for ids in faces:
        a,b,c = (p[i] for i in ids)
        if min(a,b,c) < max(a,b,c):
            spans.append((min(a,b,c), max(a,b,c)))
    if not spans:
        raise ValueError("没有轴向长度")
    lo = min(u for u,v in spans) + trim[0]
    hi = max(v for u,v in spans) - trim[1]
    merged = []
    for u,v in sorted(spans):
        u,v = max(lo,u), min(hi,v)
        if v <= u:
            continue
        if merged and u <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], v)
        else:
            merged.append([u,v])
    if not merged:
        raise ValueError("端部扣除后没有导向段")
    return merged


def _overlap(left, right):
    # 最大连续重合，完全分离时为负的最短轴向间距，端部相接为零。
    i = j = 0
    best = -float("inf")
    total = 0.
    while i < len(left) and j < len(right):
        a,b = left[i]
        c,d = right[j]
        segment = min(b,d) - max(a,c)
        best = max(best, segment)
        total += max(0., segment)
        if b <= d:
            i += 1
        else:
            j += 1
    return best, total


def _radial(m, axis, marker, reference, gm):
    # 在随动系内跟踪同一根局部径向标记，不用欧拉角分量代替轴角。
    def project(d):
        world = _unit(_apply(_basis(m), d))
        v = tuple(gm.dot(world, r) for r in reference) if reference else world
        return gm.cross(axis, v)

    if marker is None:
        marker = max((_direction(c, gm) for c in "XYZ"), key=lambda d: hypot(*project(d)))
    tangent = project(marker)
    if hypot(*tangent) < 1e-7:
        raise ValueError("径向标记与传动轴平行")
    return _unit(tangent), marker


def _increments(a, b, axis, gm):
    return degrees(atan2(gm.dot(axis, gm.cross(a,b)), gm.dot(a,b)))


def _parse(kind, spec, gm, meshes, nodes):
    common = {"pair","axis","reference","when"}
    linear = kind == "engagements"
    extra = ({"trim","min_length","max_offset"} if linear else
             {"ratio","markers","max_error_deg","initial_error_deg","speed_bounds"})
    gm.require(isinstance(spec, dict) and spec.keys() <= common | extra, "不支持的机构测量选项")
    pair = spec.get("pair")
    gm.require(isinstance(pair, list) and len(pair)==2 and pair[0]!=pair[1] and
               all(isinstance(n,str) and n in (meshes if linear else nodes) for n in pair),
               "套接需两个不同网格，传动需两个不同的可测轴或网格")
    if "reference" in spec:
        ref = spec["reference"]
        gm.require(isinstance(ref,str) and ref in nodes, "随动参考件不存在")
        gm.require(linear or ref not in pair, "传动参考件不能充当输入或输出")
    if "when" in spec:
        bounds = spec["when"]
        gm.require(isinstance(bounds,list) and len(bounds)==2 and all(map(gm.valid_time,bounds))
                   and bounds[0]<=bounds[1], "when 需为有序的闭区间")
    for k in ("min_length","max_offset","max_error_deg"):
        if k in spec:
            gm.require(gm.finite(spec[k]) and spec[k]>=0, k+" 需为非负有限数")
    axis = _direction(spec.get("axis"), gm)
    if linear:
        trim = spec.get("trim",[[0,0],[0,0]])
        gm.require(isinstance(trim,list) and len(trim)==2 and all(isinstance(p,list) and len(p)==2 and
                   all(gm.finite(v) and v>=0 for v in p) for p in trim), "trim 需为两件各自的低、高端扣除量")
        return dict(axis=axis,trim=trim)
    ratio = spec.get("ratio")
    if isinstance(ratio,list):
        gm.require(len(ratio)==2 and all(gm.finite(x) and x!=0 for x in ratio), "传动比需为两个非零有限数")
        ratio = ratio[0]/ratio[1]
    gm.require(gm.finite(ratio) and ratio!=0, "需要非零有限的输出/输入转角比")
    gm.require(gm.finite(spec.get("initial_error_deg",0)), "初始相位差无效")
    markers = [None, None]
    if "markers" in spec:
        gm.require(isinstance(spec["markers"],list) and len(spec["markers"])==2,"分别指定两轴的局部径向标记")
        markers = [_direction(x,gm) for x in spec["markers"]]
    if "speed_bounds" in spec:
        limits = spec["speed_bounds"]
        gm.require(isinstance(limits,list) and len(limits)==2 and all(gm.finite(x) and x>0 for x in limits),
                   "speed_bounds 为两轴在参考系内的每帧最大转角，单位度")
    return dict(axis=axis,ratio=ratio,markers=markers,angles=[0.,0.],prev=None,lost=False)


def _transverse_gap(solids, axis, gm):
    """仅排除可证实的横向分离。包络有重合不构成装配证明。"""
    base = min((_direction(c,gm) for c in "XYZ"), key=lambda a:abs(gm.dot(axis,a)))
    u = _unit(gm.cross(axis,base))
    centers = [tuple((min(col)+max(col))*.5 for col in zip(*s[0])) for s in solids]
    delta = gm.sub(*centers)
    # 用横向坐标系和两件投影中心的连线作分离方向。
    d = gm.cross(axis,gm.cross(delta,axis))
    normals = [u,gm.cross(axis,u)]
    if hypot(*d)>0:
        normals.append(_unit(d))
    for n in normals:
        a,b = [[gm.dot(v,n) for v in solid[0]] for solid in solids]
        if min(max(a),max(b)) < max(min(a),min(b)):
            return True
    return False


def _linear(gm, fetch, matrices, reference, row, state, f):
    spec = row["spec"]
    a,b = matrices
    axis = _unit(_apply(reference,state["axis"])) if reference else state["axis"]
    origin = _origin(a)
    offset = hypot(*gm.cross(axis,gm.sub(_origin(b),origin)))
    if not isfinite(offset):
        raise ValueError("轴心偏移无效")
    solids = [fetch(n) for n in spec["pair"]]
    signed, total = _overlap(*[_intervals(s,origin,axis,t,gm) for s,t in zip(solids,state["trim"])])
    apart = _transverse_gap(solids,axis,gm)
    outside = "max_offset" in spec and offset > spec["max_offset"]
    # 正投影不表示轴线相容。超出委托的偏轴上限时保留投影证据，实际有效值留空。
    length = None if outside or apart else max(0.,signed)
    row["samples"].append(dict(frame=f,signed_overlap=signed,total_overlap=total,
                               length=length,gap=max(0.,-signed),offset=offset))
    if signed < 0:
        row["separated_frames"].append(f)
    if apart:
        row["disjoint_frames"].append(f)
    if outside:
        row["offset_frames"].append(f)
    if "min_length" in spec and length is not None and length < spec["min_length"]:
        row["short_frames"].append(f)


def _drive(gm, matrices, reference, row, state, f):
    spec = row["spec"]
    axis = state["axis"]
    angles = state["angles"]
    current = []
    for i,m in enumerate(matrices):
        vec, state["markers"][i] = _radial(m,axis,state["markers"][i],reference,gm)
        current.append(vec)
    if state["prev"] is not None:
        dt = f-row["samples"][-1]["frame"]
        steps = [_increments(u,v,axis,gm) for u,v in zip(state["prev"],current)]
        if any(abs(x)>=180-1e-5 for x in steps):
            raise ValueError("相邻姿态相差半圈，转向不唯一")
        for delta,bound in zip(steps,spec.get("speed_bounds",[])):
            if dt*bound >= 180:
                raise ValueError("按给定速度上界，每步可能达到半圈")
            if abs(delta) > dt*bound+1e-5:
                raise ValueError("实际转角超过给定速度上界")
        angles[:] = [a+s for a,s in zip(angles,steps)]
    state["prev"] = current
    expected = state["ratio"]*angles[0]
    error = angles[1]-expected+spec.get("initial_error_deg",0.)
    if not isfinite(error):
        raise ValueError("传动相位溢出")
    row["samples"].append(dict(frame=f,input_deg=angles[0],output_deg=angles[1],
                               expected_deg=expected,error_deg=error))
    if "max_error_deg" in spec and abs(error)>spec["max_error_deg"]:
        row["exceeded_frames"].append(f)


def _extreme(samples,field,fn,absolute=False):
    rows = (s for s in samples if s[field] is not None)
    hit = fn(rows,key=lambda s:abs(s[field]) if absolute else s[field],default=None)
    return [hit["frame"],hit[field]] if hit is not None else None


class Measurements:
    """与原运动检查共用求值帧。仅在选用了本组测量时加载。"""

    def __init__(self, gm, opts, meshes, nodes):
        self.gm = gm
        self.used = set()
        self.jobs = []
        self.out = {}
        for kind in ("engagements","drives"):
            entries = opts.get(kind,[])
            gm.require(isinstance(entries,list),kind+" 应为列表")
            if not entries:
                continue
            rows = self.out[kind] = []
            for item in entries:
                state = _parse(kind,item,gm,meshes,nodes)
                gm.require(not any(t["spec"]==item for t in rows),"重复的机构测量")
                self.used.update(item["pair"])
                if "reference" in item:
                    self.used.add(item["reference"])
                row = dict(spec=dict(item),samples=[],unmeasured=[])
                if kind == "engagements":
                    row.update(separated_frames=[],short_frames=[],offset_frames=[],disjoint_frames=[])
                else:
                    row.update(ratio=state["ratio"],exceeded_frames=[])
                rows.append(row)
                self.jobs.append((kind,row,state))

    def observe(self, frame, fetch, matrix):
        gm = self.gm
        cache = {}
        def read(name):
            if name not in cache:
                cache[name] = matrix(name)
            return cache[name]
        for kind,row,state in self.jobs:
            spec = row["spec"]
            if "when" in spec and not spec["when"][0]<=frame<=spec["when"][1]:
                continue
            if state.get("lost"):
                row["unmeasured"].append([frame,"前段相位不连续"])
                continue
            try:
                ref = _reference(read(spec["reference"]),gm) if "reference" in spec else None
                matrices = [read(n) for n in spec["pair"]]
                if kind == "engagements":
                    _linear(gm,fetch,matrices,ref,row,state,frame)
                else:
                    _drive(gm,matrices,ref,row,state,frame)
            except ValueError as exc:
                row["unmeasured"].append([frame,str(exc)])
                if kind == "drives":
                    state["lost"] = True

    def finish(self):
        for kind,row,state in self.jobs:
            seq = row["samples"]
            row["coverage"] = "unmeasured" if not seq else "partial" if row["unmeasured"] else "complete"
            if kind == "engagements":
                if row["offset_frames"] or row["disjoint_frames"]:
                    row["coverage"] = "partial" if any(t["length"] is not None for t in seq) else "unmeasured"
                row.update(minimum_length=_extreme(seq,"length",min),
                           minimum_signed=_extreme(seq,"signed_overlap",min),
                           maximum_gap=_extreme(seq,"gap",max),
                           maximum_offset=_extreme(seq,"offset",max),
                           scope="Longest continuous overlap of projected guide surfaces after trim, world units. Offset uses origins. Does not prove radial fit or support.")
                continue
            row["markers"] = state["markers"]
            row["sampling"] = "speed_bounds" if "speed_bounds" in row["spec"] else "assumes_steps_under_180_deg"
            row["scope"] = "Signed increments in degrees around the chosen axis, relative to the first sample. Cannot recover turns hidden between samples."
            if len(seq)<2:
                row.update(coverage="unmeasured",peak_error_deg=None,ending_error_deg=None,
                           minimum_error_deg=None,maximum_error_deg=None,input_range_deg=None,
                           input_motion_observed=None,reason="需要至少两个连续有效姿态")
            else:
                span = max(t["input_deg"] for t in seq)-min(t["input_deg"] for t in seq)
                row.update(peak_error_deg=_extreme(seq,"error_deg",max,True),
                           minimum_error_deg=_extreme(seq,"error_deg",min),
                           maximum_error_deg=_extreme(seq,"error_deg",max),
                           ending_error_deg=None if state["lost"] else seq[-1]["error_deg"],
                           input_motion_observed=span>1e-6,input_range_deg=span)
        return self.out
