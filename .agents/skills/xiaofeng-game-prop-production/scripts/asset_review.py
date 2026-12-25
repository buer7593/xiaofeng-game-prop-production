"""Optional, read-only evidence about the current frame. No automatic mesh edits."""
from collections import Counter, defaultdict
from math import isfinite, hypot
from pathlib import Path
from types import SimpleNamespace
from bisect import bisect_right
import runpy
import json
import hashlib


def geometry_tools():
    path=Path(__file__).with_name("geometry_motion.py")
    return SimpleNamespace(**{k:v for k,v in runpy.run_path(str(path)).items() if not k.startswith("_")})


def need(test,message):
    if not test:
        raise ValueError(message)


def numbers(values,n):
    return isinstance(values,(list,tuple)) and len(values)==n and all(
        type(v) in (int,float) and isfinite(v) for v in values)


def visible_features(size,observed,hit,roi=None):
    """Pixel centers indexed from zero. Ignore missing and clipped silhouettes in comparisons."""
    need(numbers(size,2) and all(type(x) is int and x>0 for x in size),"需要正整数画幅")
    w,h=size
    rect=[0,0,w,h] if roi is None else roi
    need(numbers(rect,4) and all(type(x) is int for x in rect)
         and 0<=rect[0]<rect[2]<=w and 0<=rect[1]<rect[3]<=h,"裁区应位于画幅内")
    need(isinstance(observed,dict) and observed,"指定要复看的可见部件")
    for xy in observed.values():
        need(xy is None or (numbers(xy,2) and 0<=xy[0]<w and 0<=xy[1]<h),"参考中心坐标无效")
    left,top,right,bottom=rect
    boxes={}
    for y in range(top,bottom):
        for x in range(left,right):
            name=hit(x,y)
            if name not in observed:
                continue
            if name not in boxes:
                boxes[name]=[x,y,x,y,0]
            b=boxes[name]
            b[0]=min(x,b[0])
            b[2]=max(x,b[2])
            b[3]=y
            b[4]+=1
    result={}
    for key,xy in observed.items():
        row=result[key]=dict(state="unseen",count=0)
        if key not in boxes:
            continue
        x0,y0,x1,y1,n=boxes[key]
        center=[(x0+x1)/2,(y0+y1)/2]
        clipped=x0==left or y0==top or x1==right-1 or y1==bottom-1
        row.update(state="clipped" if clipped else "visible",count=n,
                   visible_box=[x0,y0,x1,y1],center=center)
        if not clipped and xy is not None:
            delta=[a-b for a,b in zip(center,xy)]
            row.update(observed=xy,offset_px=delta,distance_px=hypot(*delta))
    return result


def index_geometry(scene,dg,only=None):
    root=Path(__file__).resolve().parent
    tools=root.parent/"references/scene-reconstruction/scripts/level_scene.py"
    if not tools.is_file():
        tools=root/"mesh_index.py"
    build=runpy.run_path(str(tools))["mesh_tree"]
    return build([o.evaluated_get(dg) for o in scene.objects if o.type=="MESH" and o.visible_get()
                  and (only is None or o.name in only) and len(o.evaluated_get(dg).data.polygons)])


def camera_projection(scene,dg,camera,size):
    from mathutils import Vector
    w,h=size
    render=scene.render
    cam=camera.evaluated_get(dg)
    mat=cam.calc_matrix_camera(dg,x=w,y=h,scale_x=render.pixel_aspect_x,scale_y=render.pixel_aspect_y)
    mv=cam.matrix_world.normalized().inverted()
    vp=mat@mv
    inverse=vp.inverted()
    def ray(x,y):
        xy=(2*(x+.5)/w-1,1-2*(y+.5)/h)
        a=inverse@Vector((*xy,-1,1))
        start=a.to_3d()/a.w
        delta=start-cam.matrix_world.translation if cam.data.type=="PERSP" else -cam.matrix_world.to_3x3().col[2]
        delta.normalize()
        distance=(cam.data.clip_end-cam.data.clip_start)/abs((mv.to_3x3()@delta).z)
        return start,delta,distance
    def hit(beam,index):
        tree,names,ends=index
        _,normal,idx,depth=tree.ray_cast(*beam)
        return (names[bisect_right(ends,idx)],depth,normal) if idx is not None else (None,None,None)
    return cam,mv,mat,vp,ray,hit


def project(scene,dg,objects,camera,options,index):
    from mathutils import Vector
    need(camera.type=='CAMERA' and camera.data.type in ("PERSP","ORTHO"),"仅支持透视和正交相机")
    need(isinstance(options,dict) and set(options)<={"size","observed","roi"},"相机参数无效")
    size=options.get("size")
    need(numbers(size,2) and all(type(x) is int and x>0 for x in size),"需要目标像素尺寸")
    w,h=size
    cam,mv,mat,vp,ray,hit=camera_projection(scene,dg,camera,size)
    def cast(x,y):
        return hit(ray(x,y),index)[0]
    report={"size":size,"screen":{}}
    if "observed" in options:
        need(set(options["observed"])<=set(objects),"特征必须是范围内可见网格的名称")
        report["features"]=visible_features(size,options["observed"],cast,options.get("roi"))
    for name,ob in objects.items():
        pts=[vp@(ob.matrix_world@Vector(t)).to_4d() for t in ob.bound_box]
        # Coarse frustum candidates only. Includes occluded parts.
        if any(all(sign*q[j]>q.w for q in pts) for j in range(3) for sign in (-1,1)):
            continue
        if min(t.w for t in pts)<=0:
            report["screen"][name]={"state":"crosses_camera"}
            continue
        xs=[p.x/p.w for p in pts]
        ys=[p.y/p.w for p in pts]
        row=dict(box_px=[(max(xs)-min(xs))*w/2,(max(ys)-min(ys))*h/2])
        z=-(mv@ob.matrix_world.translation).z
        if cam.data.type=='ORTHO' or z>0:
            scale=mat[0][0]*w/2/(z if cam.data.type=='PERSP' else 1)
            row["bevel_px"]=[mod.width*scale*max(map(abs,ob.matrix_world.to_scale()))
                             for mod in ob.modifiers if mod.type=='BEVEL' and mod.show_viewport
                             and mod.offset_type=='OFFSET']
        report["screen"][name]=row
    return report

def visible_group(scene,graph,src,camera,size,names,roi=None,index=None):
    """相同镜头和裁区分别测全场、孤立组。仍然保留组内遮挡。"""
    members={n:src[n] for n in names}
    opt=dict(size=size,observed=dict.fromkeys(members))
    if roi is not None:
        opt["roi"]=roi
    full=index if index is not None else index_geometry(scene,graph)
    isolated=index_geometry(scene,graph,set(names))
    whole=project(scene,graph,members,camera,opt,full)["features"]
    solo=project(scene,graph,members,camera,opt,isolated)["features"]
    pixels=sum(r["count"] for r in whole.values())
    denominator=sum(r["count"] for r in solo.values())
    rows={}
    for n in sorted(members):
        seen,alone=whole[n]["count"],solo[n]["count"]
        rows[n]=dict(visible=seen,isolated=alone,triangles=len(members[n].evaluated_get(graph).data.loop_triangles),
                     state=whole[n]["state"],isolated_state=solo[n]["state"])
    cam=camera.evaluated_get(graph)
    render=scene.render
    mat=cam.calc_matrix_camera(graph,x=size[0],y=size[1],scale_x=render.pixel_aspect_x,
                               scale_y=render.pixel_aspect_y)@cam.matrix_world.normalized().inverted()
    projection=fingerprint([size,roi,[list(r) for r in mat]])
    return dict(projection=projection,visible=pixels,isolated=denominator,ratio=pixels/denominator if denominator else None,
                members=rows,size=size,roi=roi,frame=scene.frame_current+scene.frame_subframe,
                camera=camera.name,scope="First opaque mesh hit per pixel, within the image or ROI. Includes self-occlusion, not transparency, instances, or GPU performance.")


def costs(rows):
    need(rows,"空的网格范围")
    layers=defaultdict(Counter)
    repeated=defaultdict(list)
    for r in rows:
        layers[r["layer"]].update(objects=1,source=r["source"],evaluated=r["evaluated"],
                                  growth=r["evaluated"]-r["source"])
        repeated[r["signature"]].append(r)
    groups=[]
    for group in repeated.values():
        count=len({r["mesh"] for r in group})
        if count>1:
            groups.append(dict(names=sorted(r["name"] for r in group),distinct_meshes=count,
                               extra_meshes=count-1,
                               evaluated_instances=sum(r["evaluated"] for r in group)))
    total=sum((r["evaluated"] for r in rows))
    source=sum(r["source"] for r in rows)
    return dict(objects=len(rows),mesh_count=len({r["mesh"] for r in rows}),layers=dict(layers),
                source=source,evaluated=total,growth=total-source,
                reuse_candidates=sorted(groups,key=lambda x:-x["distinct_meshes"]),
                reuse_note="Identical evaluated shape and binding signatures are leads only. Check normals, pivots, modifiers, editability and independent motion. No automatic linking or triangle savings.")


def assembly(parents,group):
    need(isinstance(group,dict) and set(group)=={"driver","moves","fixed"},"指定控制件、随动件和固定件")
    root=group["driver"]
    moves,fixed=group["moves"],group["fixed"]
    need(isinstance(moves,list) and moves and isinstance(fixed,list),"随动件需非空，固定件可为空")
    names=[root,*moves,*fixed]
    need(all(n in parents for n in names) and len(names)==len(set(names)),"对象缺失或重复")
    def follows(name):
        seen=set()
        while name is not None:
            need(name in parents and name not in seen,"层级缺失或成环")
            if name==root:
                return True
            seen.add(name)
            name=parents[name]
        return False
    detached=[n for n in moves if not follows(n)]
    dragged=[n for n in fixed if follows(n)]
    return dict(driver=root,detached=detached,dragged=dragged,
                hierarchy_matches=not (detached or dragged))


def interpret_pair(kind,hit):
    need(kind in {"fixed","moving","suspended","clearance"},"未知接触关系")
    if kind=="suspended":
        return "check_anchors"
    if kind=="fixed":
        return "check_fit" if hit else "check_support"
    return "check_interference" if hit else "verify_distance"


def pair_report(objects,relations):
    from mathutils.bvhtree import BVHTree
    cache={}
    def tree(n):
        if n not in cache:
            obj=objects[n]
            mesh=obj.data
            cache[n]=BVHTree.FromPolygons([obj.matrix_world@v.co for v in mesh.vertices],
                                          [tuple(f.vertices) for f in mesh.polygons])
        return cache[n]
    rows=[]
    for pair in relations:
        need(isinstance(pair,dict) and set(pair)=={"a","b","kind"},"需指定对象和关系")
        a,b=pair["a"],pair["b"]
        need(a!=b and a in objects and b in objects,"接触检查对象无效")
        hit=bool(tree(a).overlap(tree(b)))
        rows.append(dict(**pair,surface_overlap=hit,review=interpret_pair(pair["kind"],hit)))
    return rows


def fingerprint(data):
    return hashlib.sha256(json.dumps(data,ensure_ascii=False,sort_keys=True,
                                    allow_nan=False,separators=(",",":")).encode()).hexdigest()


def look_signals(members,world=None):
    """Hash common evaluated appearance inputs without loading external textures or running nodes."""
    out={}
    def plain(v):
        if v is None or isinstance(v,(str,int,float,bool)):
            return v
        try:
            return [plain(x) for x in v]
        except TypeError:
            return None
    def selected(item,keys):
        return {k:plain(getattr(item,k,None)) for k in keys.split()}
    def surface(mat):
        tree=getattr(mat,"node_tree",None)
        nodes=[]
        for node in getattr(tree,"nodes",()):
            image=getattr(node,"image",None)
            nodes.append([selected(node,"name bl_idname mute operation blend_type"),
                          selected(image,"name filepath source"),
                          [plain(getattr(sock,"default_value",None))
                           for sock in (*node.inputs,*node.outputs)]])
        links=sorted((l.from_node.name,l.from_socket.identifier,l.to_node.name,l.to_socket.identifier)
                     for l in getattr(tree,"links",()))
        return fingerprint([selected(mat,"diffuse_color metallic roughness color"),nodes,links])
    if world is not None:
        out["world/lighting"]=surface(world)
    fields={"CAMERA":"type lens shift_x shift_y ortho_scale sensor_width sensor_height sensor_fit clip_start clip_end",
            "LIGHT":"type color energy size size_y spot_size spot_blend angle shadow_soft_size",
            "EMPTY":"empty_display_size empty_display_type"}
    for ob in members:
        if ob.type=="MESH":
            for slot in ob.material_slots:
                mat=slot.material
                if mat is not None:
                    key="material/"+getattr(mat,"name_full",mat.name)
                    if key not in out:
                        out[key]=surface(mat)
        elif ob.type in fields:
            prefix={"CAMERA":"camera","LIGHT":"light","EMPTY":"anchor"}[ob.type]
            data=ob if ob.type=="EMPTY" else ob.data
            out[prefix+"/"+ob.name]=fingerprint([plain(ob.matrix_world),selected(data,fields[ob.type]),
                    getattr(getattr(ob,"parent",None),"name",None),getattr(ob,"hide_render",False),
                    surface(data) if ob.type=="LIGHT" else None])
    return out


def counts(obj,evaluated):
    mesh=evaluated.data
    need(len(mesh.polygons)>0 and len(obj.data.polygons)>0,"没有可测的面："+obj.name)
    verts=[tuple(round(v,6) for v in p.co) for p in mesh.vertices]
    shape=fingerprint([verts,[tuple(p.vertices) for p in mesh.polygons]])
    slots=[s.material.name if s.material else None for s in evaluated.material_slots]
    surface=fingerprint([slots,[p.material_index for p in mesh.polygons],
                         [[layer.name,[tuple(t.uv) for t in layer.data]] for layer in mesh.uv_layers]])
    matrix=[tuple(row) for row in evaluated.matrix_world]
    placement=fingerprint([matrix,obj.parent.name if obj.parent else None])
    return dict(name=obj.name,mesh=obj.data.name_full,layer=obj.users_collection[0].name,
                source=len(obj.data.loop_triangles),evaluated=len(mesh.loop_triangles),
                geometry=shape,binding=surface,placement=placement,
                signature=fingerprint([shape,surface]))


def parts_for(rows,groups):
    by_name={r["name"]:r for r in rows}
    parts={}
    for key,objects in groups.items():
        need(isinstance(key,str) and 0<len(key.strip())<=160 and isinstance(objects,list)
             and objects and set(objects)<=set(by_name) and len(set(objects))==len(objects),
             "部件分组为空、重复或成员缺失")
        for field in ("geometry","binding","placement"):
            parts[key+"/"+field]=fingerprint({n:by_name[n][field] for n in objects})
    return parts

def triangle_quality(signed):
    """Oriented areas against a common face normal; folds and zero area differ."""
    positive=sum(max(0,a) for a in signed)
    negative=sum(max(0,-a) for a in signed)
    scale=positive+negative
    eps=scale*1e-8
    return dict(fold=min(positive,negative)>eps,
                degenerate=any(abs(a)<=eps for a in signed),
                area=scale,projected=abs(positive-negative))


def face_review(obj):
    """Source polygons, before modifiers. Return evidence, never change triangulation."""
    mesh=obj.data
    mesh.calc_loop_triangles()
    areas=defaultdict(list)
    for tri in mesh.loop_triangles:
        a,b,c=(mesh.vertices[i].co for i in tri.vertices)
        areas[tri.polygon_index].append((b-a).cross(c-a).dot(mesh.polygons[tri.polygon_index].normal)*.5)
    folds=[];flat=[];concave=[];reversed_edges=[]
    adjacent={}
    for f in mesh.polygons:
        quality=triangle_quality(areas[f.index])
        if quality["fold"]:
            folds.append(f.index)
        if quality["degenerate"] or not areas[f.index]:
            flat.append(f.index)
        if len(f.vertices)==4:
            v=[mesh.vertices[i].co for i in f.vertices]
            if any((v[i]-v[i-1]).cross(v[(i+1)%4]-v[i]).dot(f.normal)<-1e-8*quality["area"]
                   for i in range(4)):
                concave.append(f.index)
        for edge in f.edge_keys:
            if edge in adjacent:
                other=mesh.polygons[adjacent[edge]]
                if f.normal.dot(other.normal)<-.99999:
                    reversed_edges.append([other.index,f.index])
            else:
                adjacent[edge]=f.index
    return dict(faces=len(mesh.polygons),folds=folds,zero_area=flat,concave_quads=concave,
                opposed_neighbors=reversed_edges)


def budget(rows,groups,auxiliary):
    need(isinstance(auxiliary,list) and all(isinstance(k,str) and k in groups for k in auxiliary),
         "辅助分组不存在")
    excluded={name for k in auxiliary for name in groups[k]}
    need(not any(excluded.intersection(names) for k,names in groups.items() if k not in auxiliary),
         "辅助分组与交付物重叠，请明确分组")
    by_name={r["name"]:r for r in rows}
    total=sum(r["evaluated"] for r in rows)
    aux=sum(by_name[n]["evaluated"] for n in excluded)
    remaining=[r for r in rows if r["name"] not in excluded]
    unique={r["mesh"]:r["source"] for r in remaining}
    def summary(names):
        cost=sum(by_name[n]["evaluated"] for n in set(names))
        return dict(evaluated=cost,percent_of_scene=round(100*cost/total,3) if total else None)
    return dict(scene=total,delivery=total-aux,auxiliary=aux,auxiliary_groups=auxiliary,
                unique_source=sum(unique.values()),unique_meshes=len(unique),
                groups={k:summary(names) for k,names in groups.items()},
                scope="All visible objects in scope. Groups can overlap. No draw call or FPS inference.")


def distance_pixels(camera,graph,size,anchor,distance):
    """Equivalent transverse span at the reference object's origin, not observed pixels."""
    cam=camera.evaluated_get(graph)
    render=graph.scene_eval.render
    width,height=size
    projection=cam.calc_matrix_camera(graph,x=width,y=height,
                 scale_x=render.pixel_aspect_x,scale_y=render.pixel_aspect_y)
    q=cam.matrix_world.normalized().inverted()@anchor
    p=projection@q.to_4d()
    if q.z>=0 or p.w<=0:
        return None
    return abs(distance*width*projection[0][0]/(2*p.w))


def action_curves(ob):
    animation=getattr(ob,"animation_data",None)
    act=getattr(animation,"action",None)
    if act is None:
        return []
    if not getattr(act,"layers",None):
        return list(getattr(act,"fcurves",()))
    slot=getattr(animation,"action_slot",None)
    return [fc for layer in act.layers for strip in layer.strips
            for bag in getattr(strip,"channelbags",()) if slot is None or bag.slot_handle==slot.handle
            for fc in bag.fcurves]


def action_signals(objects):
    result={}
    for ob in objects:
        curves=action_curves(ob)
        if curves:
            result["action/"+ob.name]=fingerprint([
                [fc.data_path,fc.array_index,getattr(fc,"mute",False),getattr(fc,"extrapolation",None),
                 [[list(k.co),list(k.handle_left),list(k.handle_right),k.interpolation] for k in fc.keyframe_points]]
                for fc in curves])
    return result


def merge_actions(signals,parts,groups,objects,changes):
    """Bind action changes to the same roles as static evidence."""
    animated=defaultdict(dict)
    for ob in objects:
        value=changes.get("action/"+ob.name)
        if ob.type in {"CAMERA","LIGHT"}:
            key=ob.type.lower()+"/"+ob.name
            data=action_signals([ob.data]) if ob.data else {}
            if value or data:
                signals[key]=fingerprint([signals.get(key),value,data])
        elif value:
            if ob.type=="MESH":
                matches=[k for k,members in groups.items() if ob.name in members]
                if matches:
                    for group in matches:
                        animated[group][ob.name]=value
                    continue
            signals["action/"+ob.name]=value
    for group,values in animated.items():
        key=group+"/placement"
        parts[key]=fingerprint([parts[key],values])


def framing(boxes,size,intent):
    need(intent in ("keep","exit","observe"),"镜头意图需为 keep、exit 或 observe")
    width,height=size
    clipped=[];outside=[];inside=[]
    for frame,box in boxes:
        if box is None or box[2]<0 or box[0]>width or box[3]<0 or box[1]>height:
            outside.append(frame)
        elif box[0]<0 or box[1]<0 or box[2]>width or box[3]>height:
            clipped.append(frame)
        else:
            inside.append(frame)
    return dict(intent=intent,clipped=clipped,outside=outside,inside=inside,
                review_frames=sorted(clipped+outside) if intent=="keep" else [],samples=boxes)


def triangle_surface(vs,ts):
    """孤立点与游离边不构成支承、间隙或可见表面。"""
    used=sorted({i for t in ts for i in t})
    if len(used)==len(vs):
        return vs,ts
    index={old:new for new,old in enumerate(used)}
    return [vs[k] for k in used],[tuple(index[k] for k in tri) for tri in ts]


def solid(ob):
    from mathutils.bvhtree import BVHTree
    vs=[ob.matrix_world@p.co for p in ob.data.vertices]
    ts=[tuple(t.vertices) for t in ob.data.loop_triangles]
    need(ts and vs,"缺少可测三角面："+ob.name)
    vs,ts=triangle_surface(vs,ts)
    bounds=tuple([op(p[i] for p in vs) for i in range(3)] for op in (min,max))
    return (vs,ts,bounds,BVHTree.FromPolygons(vs,ts,all_triangles=True))


def bound_gap(a,b):
    low,high=a[2];lo,hi=b[2]
    return hypot(*(max(0,x-v,u-y) for x,y,u,v in zip(low,high,lo,hi)))


def separation(a,b,limit=None):
    """Surface distance. If limit is set, infinity means outside that query radius."""
    from mathutils.geometry import intersect_line_line
    av,at,_,aa=a
    bv,bt,_,bb=b
    if aa.overlap(bb):
        return 0.0
    if limit is None:
        best=min(min(bb.find_nearest(p)[3] for p in av),min(aa.find_nearest(p)[3] for p in bv))
    else:
        # A bounded query must still include skew edge pairs, even when no vertex projects onto the other face.
        nearest=(tree.find_nearest(p,limit+1e-8)[3] for verts,tree in ((av,bb),(bv,aa)) for p in verts)
        best=min((d for d in nearest if d is not None and d<=limit),default=float("inf"))
        if best==0:
            return 0.0
    if best<=bound_gap(a,b)+1e-9:
        return best
    def edges(v,t):
        return [(v[i],v[j]) for i,j in {tuple(sorted((tri[k],tri[(k+1)%3])))
                                        for tri in t for k in range(3)} if (v[i]-v[j]).length_squared>0]
    side=edges(bv,bt)
    primary=edges(av,at)
    if limit is not None:
        import numpy as np
        if not side or not primary:
            return best
        if len(primary)>len(side):
            primary,side=side,primary
        ends=np.asarray(side,dtype=float)
        low=ends.min(axis=1)
        high=ends.max(axis=1)
    for p,q in primary:
        candidates=side
        if limit is not None:
            radius=min(limit,best)+1e-8
            keep=((low<=np.maximum(p,q)+radius)&(high>=np.minimum(p,q)-radius)).all(axis=1)
            candidates=(side[k] for k in np.flatnonzero(keep))
        for u,v in candidates:
            line=intersect_line_line(p,q,u,v)
            if line is None:
                continue
            x,y=line
            if (p-x).dot(q-x)<=1e-12 and (u-y).dot(v-y)<=1e-12:
                distance=(x-y).length
                if limit is None or distance<=limit:
                    best=min(best,distance)
    return best


def supports(objects,requests):
    """Nearest surface among named candidates, with an optional project tolerance."""
    cache={}
    def get(k):
        if k not in cache:
            cache[k]=solid(objects[k])
        return cache[k]
    rows=[]
    for r in requests:
        need(isinstance(r,dict) and set(r)<={"part","against","tolerance"} and
             r.get("part") in objects,"请指定要复核的部件")
        key=r["part"]
        targets=r.get("against",[k for k in objects if k!=key])
        need(isinstance(targets,list) and targets and all(n in objects and n!=key for n in targets),
             "支承候选缺失或指向自身")
        tol=r.get("tolerance")
        need(tol is None or (numbers([tol],1) and tol>=0),"容差无效")
        a=get(key)
        nearest=None;distance=float("inf")
        for lower,n in sorted((bound_gap(a,get(n)),n) for n in set(targets)):
            if lower>distance:
                break
            gap=separation(a,get(n))
            if gap<distance:
                nearest,distance=n,gap
        rows.append(dict(part=key,nearest=nearest,gap=distance,candidates=len(set(targets)),
                         outside_tolerance=distance>tol if tol is not None else None))
    return rows


def shots_bounds(camera,graph,size,vertices):
    """Film rectangle from front-facing vertices, before occlusion."""
    w,h=size
    cam=camera.evaluated_get(graph)
    r=graph.scene_eval.render
    m=cam.calc_matrix_camera(graph,x=w,y=h,scale_x=r.pixel_aspect_x,
                             scale_y=r.pixel_aspect_y)@cam.matrix_world.normalized().inverted()
    pts=[m@p.to_4d() for p in vertices]
    pts=[((p.x/p.w+1)*w*.5,(1-p.y/p.w)*h*.5) for p in pts if p.w>0]
    return [op(p[i] for p in pts) for op in (min,max) for i in (0,1)] if pts else None


def motion_review(scene,graph,src,groups,opts):
    gm=geometry_tools()
    allowed={"frames","targets","pairs","shots","against","keys","contacts","within","probes","substeps","engagements","drives"}
    need(isinstance(opts,dict) and set(opts)<=allowed,"不支持的运动选项")
    frames=opts.get("frames",[])
    targets=opts.get("targets",[])
    shots=opts.get("shots",{})
    pairs=opts.get("pairs",[])
    against=opts.get("against",[])
    need(isinstance(frames,list) and all(gm.valid_time(t) for t in frames),"帧号应为 Blender 范围内的有限数")
    within=opts.get("within",[])
    need(isinstance(within,list) and all(isinstance(k,str) and k in groups for k in within)
         and len(set(within))==len(within),"within 请选择不重复的已有分组")
    measures=gm.probes(opts.get("probes",[]),src)
    mechanism = None
    if "engagements" in opts or "drives" in opts:
        factory = runpy.run_path(str(Path(__file__).with_name("mechanism.py")))["Measurements"]
        nodes = set(src) | {ob.name for ob in scene.objects if ob.type=="EMPTY"}
        mechanism = factory(gm,opts,src,nodes)
    observed = mechanism.used if mechanism is not None else set()
    events={};visibility=defaultdict(list)
    need(isinstance(targets,list) and isinstance(against,list) and
         all(k in groups for k in targets+against) and isinstance(shots,dict) and isinstance(pairs,list),
         "运动分组或镜头无效")
    need(type(opts.get("keys",True)) is bool,"keys 应为布尔值")
    actors={n for g in targets for n in groups[g]}
    environment={n for g in against for n in groups[g]}
    need(not actors&environment and (not environment or actors),"运动和环境分组应分离")
    contacts_expected=opts.get("contacts",[])
    need(isinstance(contacts_expected,list) and all(isinstance(p,list) and len(p)==2 and
         p[0]!=p[1] and all(isinstance(n,str) for n in p) and
         ((p[0] in actors and p[1] in environment) or p in pairs or p[::-1] in pairs or
          any(p[0] in groups[g] and p[1] in groups[g] for g in within))
         for p in contacts_expected),"接触需标明运动件及环境件，或同一待检组内的两件")
    intended={tuple(p) for p in contacts_expected}
    for pair in pairs:
        need(isinstance(pair,list) and len(pair)==2 and all(n in src for n in pair) and pair[0]!=pair[1],
             "净距需指定两个不同网格")
    need(targets or shots or pairs or within or measures or observed,"请选择运动件、镜头或测量关系")
    tracks={};screens={}
    for name,shot in shots.items():
        cam=scene.objects.get(name)
        need(cam and cam.type=="CAMERA" and cam.data.type in {"PERSP","ORTHO"} and
             isinstance(shot,dict) and set(shot)<={"size","group","intent","visible_at","roi"} and
             shot.get("group") in groups and numbers(shot.get("size"),2) and
             all(type(n) is int and n>0 for n in shot["size"]),"请指定镜头、分组及输出尺寸")
        vis=shot.get("visible_at",[])
        need(isinstance(vis,list) and all(gm.valid_time(t) for t in vis),"visible_at 需要有效时刻列表")
        need("roi" not in shot or vis,"裁区只用于 visible_at")
        frames=frames+vis
        screens[name]=[]
    if opts.get("keys",True):
        used=actors|environment|set(shots)|observed
        used.update(n for g in within for n in groups[g])
        used.update(n for row in measures for n in row["spec"]["pair"])
        for pair in pairs:
            used.update(pair)
        for shot in shots.values():
            used.update(groups[shot["group"]])
        channels=set()
        for n in used:
            ob=scene.objects[n]
            while ob is not None:
                channels.add(ob)
                if ob.type=="CAMERA":
                    channels.add(ob.data)
                ob=ob.parent
        frames=frames+[pt.co[0] for ob in channels for fc in action_curves(ob)
                       for pt in fc.keyframe_points if scene.frame_start<=pt.co[0]<=scene.frame_end]
    frames=gm.sample_times(frames,scene.frame_current+scene.frame_subframe,opts.get("substeps",1))
    measured=[[] for _ in pairs]
    details=[dict(penetration_frames=[],surface_frames=[],
                  expected_contact=((a,b) in intended or (b,a) in intended)) for a,b in pairs]
    spans=[defaultdict(list) for _ in pairs]
    contacts=defaultdict(list)
    broad=0
    frame,subframe=scene.frame_current,scene.frame_subframe
    try:
        for f in frames:
            gm.seek(scene,f)
            cache={}
            def fetch(name):
                if name not in cache:
                    cache[name]=solid(src[name].evaluated_get(graph))
                return cache[name]
            if observed:
                mechanism.observe(f,fetch,lambda n:scene.objects[n].evaluated_get(graph).matrix_world)
            if within or measures:
                gm.monitor_frame(f,fetch,groups,within,intended,measures,events,
                                 lambda n:src[n].evaluated_get(graph).matrix_world.translation)
            for key in targets:
                coords={n:[[round(x,7) for x in p] for p in fetch(n)[0]] for n in groups[key]}
                tracks.setdefault(key,[]).append((f,fingerprint(coords)))
            for idx,(a,b) in enumerate(pairs):
                gap=separation(fetch(a),fetch(b))
                measured[idx].append((f,gap))
                if bound_gap(fetch(a),fetch(b))==0:
                    reason=gm.classify(fetch(a),fetch(b),gm.box_bounds(fetch(a)),gm.box_bounds(fetch(b)))
                    if reason:
                        label="surface_frames" if reason=="surface_only" else "penetration_frames"
                        details[idx][label].append(f)
                for camera,shot in shots.items():
                    origin=src[a].evaluated_get(graph).matrix_world.translation
                    px=distance_pixels(scene.objects[camera],graph,shot["size"],origin,gap)
                    spans[idx][camera].append((f,px))
            if environment:
                for n in sorted(actors):
                    x=fetch(n)
                    for other in sorted(environment):
                        y=fetch(other)
                        if bound_gap(x,y)>0:
                            continue
                        broad+=1
                        if x[3].overlap(y[3]):
                            contacts[(n,other)].append(f)
            scene_index=None
            for name,shot in shots.items():
                if f in shot.get("visible_at",[]):
                    if scene_index is None:
                        scene_index=index_geometry(scene,graph)
                    measured_view=visible_group(scene,graph,src,scene.objects[name],shot["size"],
                                                groups[shot["group"]],shot.get("roi"),scene_index)
                    visibility[name].append(measured_view)
                pts=(p for n in groups[shot["group"]] for p in fetch(n)[0])
                box=shots_bounds(scene.objects[name],graph,shot["size"],pts)
                screens[name].append((f,box))
    finally:
        scene.frame_set(frame,subframe=subframe)
    evidence=gm.conclude(measures,events,groups,within,frames,intended)
    combined=defaultdict(set)
    for pair,values in contacts.items():
        combined[tuple(sorted(pair))].update(values)
    for pair,detail in list(zip(pairs,details))+[(e["pair"],e) for e in evidence["hits"]]:
        key=tuple(sorted(pair))
        combined[key].update(detail["penetration_frames"])
        combined[key].update(detail["surface_frames"])
    return dict(frames=frames,tracks=tracks,internal=evidence,visibility=dict(visibility),
                **(mechanism.finish() if observed else {}),shots={
        k:framing(v,shots[k]["size"],shots[k].get("intent","observe")) for k,v in screens.items()},
        clearance=[dict(pair=pair,samples=values,projected_px=dict(per_camera),
                        minimum=min(values,key=lambda x:x[1]),
                        maximum=max(values,key=lambda x:x[1]),**why)
                   for pair,values,per_camera,why in zip(pairs,measured,spans,details)],
        surface_hits=[dict(pair=list(k),frames=v,expected_contact=k in intended)
                      for k,v in contacts.items()],
        declared_contacts=[dict(pair=list(k),hit_frames=sorted(combined[tuple(sorted(k))])) for k in sorted(intended)],
        tested=dict(actors=len(actors),environment=len(environment),overlapping_bounds=broad),
        scope="Visible source selection at start. Frame samples only. Visibility measured only at visible_at. No continuous sweep or physics.")


def inspect_scene(scene,graph,config):
    """Inspect the active view layer. No asset writes, no remote calls."""
    allowed={"blend","collection","views","assemblies","pairs","groups","quality","supports","auxiliary","motion","fit_check","local_review"}
    need(isinstance(config,dict) and set(config)<=allowed,"不支持的复核参数")
    group=config.get("collection")
    if "collection" in config:
        need(isinstance(group,str) and group.strip(),"集合名不能为空")
    members=scene.objects
    if group:
        choices=[c for c in (scene.collection,*scene.collection.children_recursive) if c.name==group]
        need(len(choices)==1,"集合缺失或重名")
        members=choices[0].all_objects
    src={ob.name:ob for ob in members if ob.type=="MESH" and ob.visible_get()}
    need(src,"没有可见网格")
    objects={name:ob.evaluated_get(graph) for name,ob in src.items()}
    rows=[counts(src[name],ob) for name,ob in objects.items()]
    groups=config.get("groups",{"all":sorted(objects)})
    need(isinstance(groups,dict) and groups,"分组无效")
    parts=parts_for(rows,groups)
    report_budget=budget(rows,groups,config.get("auxiliary",[]))
    inspect=config.get("quality",[])
    if type(inspect) is bool:
        inspect=sorted(src) if inspect else []
    need(isinstance(inspect,list) and all(n in src for n in inspect),"源面检查对象不存在")
    quality={n:face_review(src[n]) for n in inspect}
    if quality:
        gm=geometry_tools()
        for n,row in quality.items():
            row["nonadjacent"]=gm.source_crossings(src[n].data)
    need(isinstance(config.get("supports",[]),list),"支承检查需给出列表")
    active={k:ob for k,ob in objects.items() if not any(k in groups[g] for g in config.get("auxiliary",[]))}
    nearest=supports(active,config.get("supports",[]))
    parents={ob.name:ob.parent.name if ob.parent else None for ob in scene.objects}
    rig=[assembly(parents,entry) for entry in config.get("assemblies",[])]
    pairs=pair_report(objects,config.get("pairs",[]))
    views={}
    index=None
    for name,opts in config.get("views",{}).items():
        need(name in scene.objects,"找不到指定相机："+name)
        need(isinstance(opts,dict),"镜头设置无效")
        options=dict(opts)
        focus=options.pop("focus",[])
        need(isinstance(focus,list) and all(isinstance(k,str) and k in groups for k in focus),
             "focus 需要已有组名")
        if ("observed" in options or focus) and index is None:
            index=index_geometry(scene,graph)
        views[name]=project(scene,graph,objects,scene.objects[name],options,index)
        if focus:
            views[name]["focus"]={k:visible_group(scene,graph,src,scene.objects[name],
                                  options["size"],groups[k],options.get("roi"),index) for k in focus}
    # Measure the base snapshot while the evaluated mesh handles are still valid.
    local = None
    if quality or config.get("local_review",False) is not False or any("focus" in v for v in views.values()):
        review = runpy.run_path(str(Path(__file__).with_name("local_review.py")))
        api = SimpleNamespace(geometry_tools=geometry_tools, fingerprint=fingerprint, solid=solid,
                              separation=separation, camera_projection=camera_projection,
                              index_geometry=index_geometry, need=need, numbers=numbers)
        local = review["inspect"](scene,graph,src,active,quality,config,api,index)
    tracked=[ob.evaluated_get(graph) for ob in scene.objects if ob.type in ("CAMERA","LIGHT","EMPTY")]
    signals=look_signals([*objects.values(),*tracked],scene.world)
    signals["camera/@render"]=fingerprint([getattr(scene.camera,"name",None),scene.render.resolution_x,
                              scene.render.resolution_y,scene.render.resolution_percentage,
                              scene.render.pixel_aspect_x,scene.render.pixel_aspect_y])
    animated=[*src.values(),*(ob for ob in scene.objects if ob.type in ("CAMERA","LIGHT","EMPTY"))]
    merge_actions(signals,parts,groups,animated,action_signals(animated))
    base_frame=scene.frame_current+scene.frame_subframe
    motion=motion_review(scene,graph,src,groups,config["motion"]) if "motion" in config else None
    if motion:
        for name,track in motion["tracks"].items():
            signals["motion/"+name]=fingerprint(track)
    report = dict(frame=base_frame,evidence_schema=2,cost=costs(rows),objects=rows,parts=parts,signals=signals,
                budget=report_budget,source_faces=quality,supports=nearest,motion=motion,
                covered=sorted(set().union(*groups.values())),
                uncovered=sorted(set(objects)-set().union(*groups.values())),
                hierarchy=rig,relations=pairs,views=views,
                parent_counts=dict(Counter(parents[n] or "<root>" for n in src)),
                scope="Visible meshes. Static fields at base frame. No instancer expansion, "
                      "complete shader evaluation or texture content. Hierarchy only, no rig evaluation. "
                      "Surface overlaps are samples, never proof of support or safe clearance.")

    if local is not None:
        report["local_review"]=local
    if motion and (motion["internal"]["groups"] or motion["internal"]["probes"]):
        report["signals"]["motion/@relations"]=fingerprint(motion["internal"])
    if motion and ("engagements" in motion or "drives" in motion):
        report["signals"]["motion/@mechanism"]=fingerprint(
            {k:motion[k] for k in ("engagements","drives") if k in motion})
    if "fit_check" in config:
        tool = Path(__file__).resolve().with_name("fit_evidence.py")
        report["fit_check"] = runpy.run_path(str(tool))["inspect"](
            scene, graph, members, config["fit_check"], index_geometry, separation, set(src)-set(active))
    return report


def run(context,params):
    import bpy
    path=Path(params["blend"])
    need(path.is_absolute() and path.is_file() and path.suffix.lower()==".blend","需已保存的 .blend 绝对路径")
    def digest():
        with path.open("rb") as stream:
            return hashlib.file_digest(stream,"sha256").hexdigest()
    before=digest()
    bpy.ops.wm.open_mainfile(filepath=str(path),load_ui=False,use_scripts=False)
    report=inspect_scene(bpy.context.scene,bpy.context.evaluated_depsgraph_get(),params)
    need(digest()==before,"源工程在检查时变化")
    report.update(source=path.name,sha256=before,version=bpy.app.version_string)
    target=Path(context.output_dir)/"asset-review.json"
    with target.open("x",encoding="utf-8") as stream:
        json.dump(report,stream,ensure_ascii=False,indent=2,allow_nan=False)
    return dict(report=target.name,source_sha256=before,objects=report["cost"]["objects"],
                evaluated=report["cost"]["evaluated"],views=list(report["views"]))
