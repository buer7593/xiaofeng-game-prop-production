import * as T from 'three'
import {OrbitControls} from 'three/addons/controls/OrbitControls.js'
import {GLTFLoader} from 'three/addons/loaders/GLTFLoader.js'
import {RoomEnvironment} from 'three/addons/environments/RoomEnvironment.js'
const $=s=>document.getElementById(s), all=s=>[...document.querySelectorAll('#tv '+s)]
const cfg=JSON.parse($('viewer-config').textContent)
const entries=new Map(cfg.variants.map(v=>[v.id,v]))
const compareOK=entries.size>1, alternate=k=>cfg.variants.find(v=>v.id!==k)?.id||k
const element=(tag,label)=>{const el=document.createElement(tag);el.textContent=label;return el}
document.title=cfg.title+' · 3D 模型查看器'
$('title').textContent=cfg.title;$('subtitle').textContent=cfg.subtitle
$('manualTitle').textContent=document.title
$('compare').hidden=$('compareHelp').hidden=!compareOK
for (const v of entries.values()){
 const btn=element('button',''),desc=element('div','')
 btn.dataset.ver=v.id
 desc.append(element('b',v.name),element('small',v.note))
 btn.append(element('span',v.id),desc)
 document.querySelector('#tv .variants').append(btn)
 $('leftVersion').add(new Option(v.id+' '+v.name,v.id))
 $('versionInfo').append(element('dt',v.id+' · '+v.name),element('dd',v.note+'　'+v.hint))
}
const cameraKey=i=>i?'cam'+i:'all'
cfg.views.forEach((v,i)=>{
 const btn=element('button',v.name);btn.dataset.cam=cameraKey(i);btn.title=v.name
 document.querySelector('#tv .angles').append(btn)
})
const paths={play:'M7 4l13 8-13 8Z',pause:'M8 5v14m8-14v14',plus:'M5 12h14M12 5v14',minus:'M5 12h14',full:'M3 9V4h5m8 0h5v5m0 6v5h-5m-8 0H3v-5',reset:'M4 11a8 8 0 1 1 2 7M4 4v7h7',info:'M12 11v6M12 7v.2M21 12a9 9 0 1 1-18 0a9 9 0 1 1 18 0'}
function icon(el,n){el.innerHTML='<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.85" stroke-linejoin="round" stroke-linecap="round" aria-hidden="true"><path d="'+paths[n]+'"/></svg>'}
all('i[data-icon]').forEach(el=>icon(el,el.dataset.icon))
let timer
function toast(msg,dur=1400){clearTimeout(timer);$('toast').textContent=msg;$('toast').hidden=false;timer=setTimeout(()=>{$('toast').hidden=true},dur)}
function toggleHelp(open){
 $('tv').hidden=open;$('backToModel').hidden=!open;document.documentElement.classList.toggle('tv-open',!open)
 if(open){window.scrollTo(0,0);$('backToModel').focus()}else{ $('help').focus(); window.dispatchEvent(new Event('resize')) }
}
$('help').onclick=()=>toggleHelp(true);$('backToModel').onclick=()=>toggleHelp(false)
$('fs').onclick=async()=>{try{document.fullscreenElement?await document.exitFullscreen():await document.documentElement.requestFullscreen()}catch{toast('当前窗口不支持全屏，请在 Chrome 独立窗口中打开')}}
document.addEventListener('fullscreenchange',()=>{ $('fs').title=document.fullscreenElement?'退出全屏':'全屏查看';$('fs').setAttribute('aria-label',$('fs').title)})
const data=key=>{const s=$('data-'+key).textContent.trim();return Uint8Array.fromBase64?Uint8Array.fromBase64(s):Uint8Array.from(atob(s),c=>c.charCodeAt(0))}
const urls=new Map()
function uri(k){if(!urls.has(k))urls.set(k,URL.createObjectURL(new Blob([data(k)],{type:entries.get(k).mime})));return urls.get(k)}
const rMotion=matchMedia('(prefers-reduced-motion: reduce)'),notice=$('toast')
const state={ver:cfg.selected,mode:'pbr',cam:'all',playing:false,split:false,against:alternate(cfg.selected),ratio:.5,zoom:1,reduced:rMotion.matches}
const buttons=(k,v)=>all('[data-'+k+']').forEach(b=>b.setAttribute('aria-pressed',String(b.dataset[k]===v)))
const hints=Object.fromEntries(cfg.variants.map(v=>[v.id,v.hint]))
function fail(e){console.error(e);$('loading').hidden=false;$('loading').innerHTML='<b>无法加载 3D 画面</b><small>请下载完整 HTML 文件，用支持 WebGL 2 的 Chrome 独立窗口打开。</small><small></small>';$('loading').lastElementChild.textContent=String(e.message||e).slice(0,110)}
async function init(){
 const canvas=$('model'),box=$('views')
 const renderer=new T.WebGLRenderer({canvas,antialias:true,alpha:true,powerPreference:'high-performance'})
 renderer.setPixelRatio(Math.min(devicePixelRatio||1,2))
 renderer.outputColorSpace=T.SRGBColorSpace
 const scene=new T.Scene(),cam=new T.OrthographicCamera(-.5,.5,.5,-.5,.005,12)
 const orbit=new OrbitControls(cam,canvas)
 orbit.enableDamping=false;orbit.minZoom=.4;orbit.maxZoom=13;orbit.zoomToCursor=true;orbit.autoRotateSpeed=1.45
 const loader=new GLTFLoader()
 const task=loader.parseAsync(data('model').buffer,'')
 const pm=new T.PMREMGenerator(renderer),room=new RoomEnvironment()
 scene.environment=pm.fromScene(room,.052).texture;scene.environmentRotation.y=1.06;room.dispose();pm.dispose()
 const gltf=await task
 const model=gltf.scene,meshes=[],variants=new Map(),mats=new Map()
 // Recenter any static prop. Configured views are in glTF world units.
 const bounds=new T.Box3().setFromObject(model,true),center=bounds.getCenter(new T.Vector3()),size=bounds.getSize(new T.Vector3())
 const maxSize=Math.max(size.x,size.y,size.z)
 if(!(maxSize>0&&Number.isFinite(maxSize)))throw Error('模型无有效尺寸')
 const scale=.6/maxSize,origin=center.clone();origin.y=bounds.min.y
 const group=new T.Group()
 group.scale.setScalar(scale);group.position.copy(origin).multiplyScalar(-scale);group.add(model)
 const cameras=Object.fromEntries(cfg.views.map(({target,azimuth:az,elevation:el,width,height},i)=>{
  const ctr=(target?new T.Vector3(...target):center.clone()).sub(origin).multiplyScalar(scale)
  const a=T.MathUtils.degToRad(az),e=T.MathUtils.degToRad(el)
  const spanX=Math.abs(Math.cos(a))*size.x+Math.abs(Math.sin(a))*size.z
  const depth=Math.abs(Math.sin(a))*size.x+Math.abs(Math.cos(a))*size.z
  const spanY=Math.abs(Math.cos(e))*size.y+Math.abs(Math.sin(e))*depth
  const v=height??Math.max(spanY*1.12,.58*maxSize),b=width??Math.max(spanX*1.13,.58*maxSize)
  return [cameraKey(i),[ctr.toArray(),az,el,v*scale,b*scale]]
 }))
 const aniso=Math.min(8,renderer.capabilities.getMaxAnisotropy())
 let triangles=0
 const res=map=>map?.image?.width?Math.max(map.image.width,map.image.height):0
 let shownVersion
 function refreshStats(){
  if(shownVersion===state.ver)return
  shownVersion=state.ver
  const n=Math.max(...Array.from(mats.values(),m=>res(m.pbr.map)))
  $('resolution').textContent=n?(n>=1024&&n%1024===0?n/1024+'K':String(n)):'无'
 }
 model.traverse(o=>{
  if(o.isLight){o.visible=false;return}
  if(!o.isMesh)return
  const pbr=o.material
  const index=gltf.parser.associations.get(pbr)?.materials
  if(pbr.map)pbr.map.anisotropy=aniso
  if(!mats.has(pbr)){
   const base=new T.MeshBasicMaterial({map:pbr.map,color:pbr.color,side:pbr.side,vertexColors:pbr.vertexColors,
     transparent:pbr.transparent,opacity:pbr.opacity,alphaTest:pbr.alphaTest,alphaMap:pbr.alphaMap})
   const norm=new T.MeshNormalMaterial({side:pbr.side})
   if(pbr.normalMap){norm.normalMap=pbr.normalMap;norm.normalScale.copy(pbr.normalScale)}
   const wire=new T.MeshBasicMaterial({color:0x273946,side:T.DoubleSide,polygonOffset:true,polygonOffsetFactor:1,polygonOffsetUnits:1})
   mats.set(pbr,{pbr,base,norm,wire,original:pbr.map,replace:!cfg.materials||cfg.materials.includes(index),maps:new Map()})
  }
  triangles+=(o.geometry.index||o.geometry.attributes.position).count/3
  meshes.push({node:o,materials:mats.get(pbr)})
 })
 if(!meshes.length||![...mats.values()].some(m=>m.replace))throw Error('在当前场景中没有找到匹配的网格或材质')
 $('parts').textContent=meshes.length.toLocaleString('en-US')
 $('triangles').textContent=triangles.toLocaleString('en-US')
 for(const item of cfg.variants)if(!item.mime)variants.set(item.id,null)
 const divider=$('separator'),ref=$('leftVersion'),button=$('compare'),flag=document.querySelector('#tv .flag')
 let last='',finger=null
 function ratio(x){
  state.ratio=Math.max(0,Math.min(1,x))
  const percent=Math.round(100*state.ratio)
  divider.style.setProperty('--x',100*state.ratio+'%')
  divider.setAttribute('aria-valuenow',percent)
  divider.setAttribute('aria-valuetext','左侧 '+state.against+' 版 '+percent+'%，右侧 '+state.ver+' 版 '+(100-percent)+'%')
  render()
 }
 function emit(){
  const {ver,mode,cam,playing,against,split}=state
  const k=[ver,mode,cam,playing,against,split].join('-')
  if(k===last)return
  last=k
  buttons('mode',mode);buttons('cam',cam);buttons('ver',ver)
  $('sun').disabled=$('power').disabled=mode!=='pbr'
  const auto=$('autoplay')
  if(auto.getAttribute('aria-pressed')!==String(playing)){
   auto.setAttribute('aria-pressed',playing)
   icon(auto.firstElementChild,playing?'pause':'play')
   auto.lastElementChild.textContent=playing?'暂停旋转':'自动旋转'
   auto.title=auto.lastElementChild.textContent+'（空格）'
  }
  $('kind').textContent=document.querySelector('#tv [data-mode="'+mode+'"]').textContent
  const name=v=>document.querySelector('#tv [data-ver="'+v+'"] b').textContent
  $('current').textContent=name(ver);$('code').textContent=ver
  $('look').textContent=split?'左 '+against+' · '+name(against)+'　右 '+ver+' · '+name(ver)+'。拖动分界线，双击居中。':hints[ver]
  button.disabled=!compareOK||mode==='norm'||mode==='wire'
  button.setAttribute('aria-pressed',String(split))
  button.title=button.disabled?'完整材质或纯底色下可用':'同机位滑动对比（V）'
  button.lastElementChild.textContent=split?'退出对比':'滑动对比'
  $('splitControls').hidden=divider.hidden=!split
  flag.hidden=split;ref.value=against
  for(const o of ref.options)o.disabled=o.value===ver
  $('leftName').textContent=against;$('rightName').textContent=ver
  $('rightName').parentElement.title=name(ver)
  all('[data-ver]').forEach(b=>b.toggleAttribute('data-reference',split&&b.dataset.ver===against))
  if(split)ratio(state.ratio)
  else endDrag()
 }
 let magnify=null,zoomTarget=1,pending=false,ready=false,prev=0,tween=null,w=0,h=0,dim=cameras.all.slice(3),internal=false
 const clamp=T.MathUtils.clamp,lerp=T.MathUtils.lerp,rad=T.MathUtils.degToRad
 function render(){if(!pending&&ready&&!$('tv').hidden){pending=true;requestAnimationFrame(frame)}}
 let marginY=0,marginX=0,airShift=0
 function project(){
  const px=Math.max(dim[0]/Math.max(h-marginY,120),dim[1]/Math.max(w-marginX,165))
  cam.left=-w*px/2;cam.right=-cam.left;cam.top=(h/2+airShift)*px;cam.bottom=(airShift-h/2)*px;cam.updateProjectionMatrix()
 }
 function resize(){
  const width=box.clientWidth,height=box.clientHeight;if(!width||!height)return
  w=width;h=height
  const compact=window.matchMedia('(max-width:850px)').matches; marginY=compact?80:76; marginX=8;airShift=compact?0:-26
  renderer.setSize(w,h,false);project();render()
 }
 function stop(){orbit.autoRotate=false;state.playing=false;prev=0}
 function apply(ctr,theta,phi,z,dims){
  internal=true;dim=dims;orbit.target.copy(ctr);cam.zoom=z;project()
  cam.position.setFromSphericalCoords(2.5,phi,theta).add(ctr);orbit.update();internal=false
 }
 function aim(k,instant=false){
  magnify=null
  stop();state.cam=k;state.zoom=1
  const [center,az,el,v,b]=cameras[k],end=new T.Vector3().fromArray(center),to=rad(az),phi=rad(90-el)
  const start=orbit.target.clone(),theta=orbit.getAzimuthalAngle(),delta=to-theta,arc=Math.atan2(Math.sin(delta),Math.cos(delta)),p=orbit.getPolarAngle(),z=cam.zoom,d0=dim
  const now=performance.now(),duration=470+Math.abs(arc)*88
  const lift=clamp(Math.abs(arc)/Math.PI,0,1)*.078
  tween=t=>{
    const f=state.reduced||instant?1:clamp((t-now)/duration,0,1),u=f===1?1:1-Math.pow(1-f,4)*(1+4*f)
    apply(start.clone().lerp(end,u),theta+arc*u,lerp(p,phi,u),lerp(z,1,u),[lerp(d0[0],v,u)+lift*Math.sin(Math.PI*u),lerp(d0[1],b,u)+lift*Math.sin(Math.PI*u)])
    if(f===1)tween=null
  }
  tween(now);emit();render()
 }
 function zoom(f){
  if(tween)tween(Infinity)
  const from=cam.zoom
  zoomTarget=clamp((magnify?zoomTarget:from)*f,orbit.minZoom,orbit.maxZoom)
  const start=performance.now()
  magnify=t=>{
   const u=state.reduced?1:clamp((t-start)/285,0,1)
   cam.zoom=lerp(from,zoomTarget,1-(1-u)**4);state.zoom=cam.zoom
   cam.updateProjectionMatrix();emit()
   if(u>=1)magnify=null
  }
  magnify(start);render()
 }
 function play(on){if(on){if(tween)tween(Infinity);state.zoom=cam.zoom;state.cam='free';state.playing=true;orbit.autoRotate=true;prev=0}else stop();emit();render()}
 orbit.addEventListener('start',()=>{stop();magnify=null;tween=null;state.cam='free';state.zoom=cam.zoom;emit()})
 orbit.addEventListener('change',()=>{if(!internal){if(Math.abs(state.zoom-cam.zoom)>.00001){state.zoom=cam.zoom;emit()}render()}})
 resize();aim('all',true);new ResizeObserver(resize).observe(box)
 window.addEventListener('resize',resize)
 const key=new T.DirectionalLight(0xffead6,1.55),fill=new T.HemisphereLight(0xfff6ef,0xc7bdcc,1.03),rim=new T.DirectionalLight(0xc4dcff,1.05)
 rim.position.set(1,1.2,-1.8);scene.add(key,fill,rim)
 function light(){
  const a=+$('sun').value, p=+$('power').value/100
  key.position.set(Math.sin(a*Math.PI/180),.87,Math.cos(a*Math.PI/180));key.intensity=1.16*p;fill.intensity=1.18*p;rim.intensity=.56*p;scene.environmentIntensity=.19*p
  $('degrees').textContent=a+'°';$('powerVal').textContent=Math.round(p*100)+'%';render()}
 function bg(k){$('stage').dataset.bg=k;buttons('bg',k)}
 all('button[data-bg]').forEach(b=>b.onclick=()=>bg(b.dataset.bg))
 $('sun').oninput=$('power').oninput=light;$('resetLight').onclick=()=>{$('sun').value=-36;$('power').value=100;bg('slate');light()}
 light()
 for(const part of meshes){let line=new T.LineSegments(new T.WireframeGeometry(part.node.geometry),new T.LineBasicMaterial({color:0x9ae8d6,transparent:true,opacity:.93}));line.visible=false;part.node.add(line);part.line=line}
 scene.add(group)
 const shadeCanvas=document.createElement('canvas');shadeCanvas.width=shadeCanvas.height=256
 const ctx=shadeCanvas.getContext('2d'),grad=ctx.createRadialGradient(128,128,0,128,128,128)
 grad.addColorStop(0,'rgba(0,0,0,0.64)');grad.addColorStop(.56,'rgba(0,0,0,0.34)');grad.addColorStop(1,'rgba(0,0,0,0)');ctx.fillStyle=grad;ctx.fillRect(0,0,256,256)
 const sh=new T.Mesh(new T.PlaneGeometry(Math.max(.24,size.x*scale*1.64),Math.max(.24,size.z*scale*1.75)),new T.MeshBasicMaterial({map:new T.CanvasTexture(shadeCanvas),transparent:true,depthWrite:false}))
 sh.rotation.x=-Math.PI/2;sh.position.y=-.001;scene.add(sh)
 const texLoader=new T.TextureLoader()
 const jobs=new Map()
 let desired=state.ver,left=state.against,want=false,seq=0
 function fetchMap(k){
  if(variants.has(k))return Promise.resolve()
  if(!jobs.has(k)){
   const job=texLoader.loadAsync(uri(k)).then(tex=>{
    tex.flipY=false;tex.colorSpace=T.SRGBColorSpace;tex.anisotropy=aniso;tex.needsUpdate=true
    variants.set(k,tex)
   }).finally(()=>jobs.delete(k))
   jobs.set(k,job)
  }
  return jobs.get(k)
 }
 function setMode(k){
  state.mode=k
  for(const p of meshes){p.node.material=p.materials[k];p.line.visible=k==='wire'}
  sh.visible=k==='pbr'
 }
 function mode(k){
  if(k==='wire'||k==='norm'){seq++;desired=state.ver;left=state.against;want=false;state.split=false;notice.hidden=true}
  setMode(k);emit();render()
 }
 async function switchMaps(){
  const token=++seq, keys=want?[desired,left]:[desired]
  const loading=keys.filter(k=>!variants.has(k))
  if(loading.length)toast('正在载入 '+loading.join(' 与 ')+' 版贴图…',12000)
  try{await Promise.all(keys.map(fetchMap))}catch(e){
    if(token===seq){desired=state.ver;left=state.against;want=state.split;ref.value=left;toast('贴图载入失败，请重试');emit()}return
  }
  if(token!==seq)return
  notice.hidden=true;clearTimeout(timer)
  if(state.mode==='wire'||state.mode==='norm')setMode('pbr')
  state.ver=desired;state.against=left;state.split=want;emit();render()
 }
 function version(k){if(k===left)left=desired;desired=k;switchMaps()}
 function compare(enabled,other){
  left=other===desired?alternate(desired):other
  want=enabled;switchMaps()
 }
 function draw(k){
  for(const m of mats.values()){
   if(!m.replace)continue
   if(!m.maps.has(k)){
    const replacement=variants.get(k)
    let map=replacement||m.original
    if(replacement&&m.original){
     // Keep the material's UV transform, channel and sampler settings.
     map=m.original.clone();map.source=replacement.source;map.needsUpdate=true
    }
    m.maps.set(k,map)
   }
   const map=m.maps.get(k)
   if(!!m.pbr.map!==!!map)m.pbr.needsUpdate=m.base.needsUpdate=true
   m.base.map=m.pbr.map=map
  }
  if(k===state.ver)refreshStats()
  renderer.render(scene,cam)
 }
 function frame(t){
  pending=false;if($('tv').hidden)return
  if(tween)tween(t)
  if(magnify)magnify(t)
  if(state.playing){internal=true;orbit.update(prev?clamp((t-prev)/1000,0,.09):0);prev=t;internal=false}
  if(state.split){
   const d=renderer.getPixelRatio(),cut=Math.round(state.ratio*w*d)/d
   renderer.setScissorTest(true)
   if(cut>0){renderer.setScissor(0,0,cut,h);draw(state.against)}
   if(cut<w){renderer.setScissor(cut,0,w-cut,h);draw(state.ver)}
   renderer.setScissorTest(false)
  }else draw(state.ver)
  if(tween||magnify||state.playing)render()
 }
 $('autoplay').onclick=()=>play(!state.playing)
 all('[data-cam]').forEach(b=>b.onclick=()=>aim(b.dataset.cam));$('reset').onclick=()=>aim('all')
 $('plus').onclick=()=>zoom(1.3);$('minus').onclick=()=>zoom(1/1.3)
 rMotion.addEventListener('change',e=>{state.reduced=e.matches;render()})
 function reveal(){
  if(window.matchMedia('(max-width:850px)').matches&&box.getBoundingClientRect().top<0){
   $('stage').scrollIntoView({block:'start',behavior:state.reduced?'instant':'smooth'})
  }
 }
 function toggle(){
  if(button.disabled)return
  if(!want){
   state.ratio=.5
   reveal()
  }
  compare(!want,left)
 }
 button.onclick=toggle
 $('swap').onclick=()=>{$('swap').classList.toggle('flipped');version(left)}
 ref.onchange=()=>compare(true,ref.value)
 function endDrag(){
  if(finger!==null&&divider.hasPointerCapture(finger))divider.releasePointerCapture(finger)
  finger=null;divider.classList.remove('dragging')
 }
 function move(e){
  if(e.pointerId!==finger)return
  const rect=box.getBoundingClientRect()
  ratio((e.clientX-rect.left)/rect.width)
 }
 divider.onpointerdown=e=>{
  if(finger!==null||e.button!==0)return
  e.preventDefault();finger=e.pointerId
  divider.setPointerCapture(finger);divider.focus({preventScroll:true});divider.classList.add('dragging')
 }
 divider.onpointermove=move
 divider.onlostpointercapture=divider.onpointercancel=divider.onpointerup=e=>{if(e.pointerId===finger)endDrag()}
 divider.ondblclick=()=>ratio(.5)
 divider.onkeydown=e=>{
  const step=e.shiftKey ? .1 : .01
  const keys={ArrowLeft:-step,ArrowDown:-step,ArrowUp:step,ArrowRight:step,PageDown:-.1,PageUp:.1}
  if(Object.hasOwn(keys,e.key))ratio(Math.round((state.ratio+keys[e.key])*100)/100)
  else if(e.key==='Home')ratio(0)
  else if(e.key==='End')ratio(1)
  else if(e.key==='Enter'||e.key===' ')ratio(.5)
  else return
  e.preventDefault();e.stopPropagation()
 }
 all('[data-ver]').forEach(b=>b.onclick=()=>{version(b.dataset.ver);if(want)reveal()});all('[data-mode]').forEach(b=>b.onclick=()=>mode(b.dataset.mode))
 document.addEventListener('keydown',ev=>{
  if($('tv').hidden){if(ev.key==='Escape')toggleHelp(false);return}
  if(ev.ctrlKey||ev.metaKey||ev.altKey||ev.target.closest('input,select,textarea')||ev.isComposing)return
  let k=ev.key.toUpperCase()
  if(entries.has(k))version(k)
  if(k==='V'&&!ev.repeat)toggle()
  if(k==='ESCAPE'&&want){toggle();button.focus({preventScroll:true})}
  if(k==='R')aim('all')
  if(k==='+'||k==='=')zoom(1.24)
  if(k==='-')zoom(1/1.24)
  if(k===' '&&!ev.target.closest('button')){ev.preventDefault();play(!state.playing)}
 })
 document.addEventListener('visibilitychange',()=>{if(document.hidden)play(false)})
 $('help').onclick=()=>{play(false);toggleHelp(true)}
 canvas.addEventListener('webglcontextlost',e=>{e.preventDefault();play(false);toast('显卡连接暂时中断，正在恢复…',25000)})
 canvas.addEventListener('webglcontextrestored',()=>{toast('画面已恢复');render()})
 await fetchMap(state.ver)
 ready=true;resize();draw(state.ver);$('loading').hidden=true
}
init().catch(fail)
