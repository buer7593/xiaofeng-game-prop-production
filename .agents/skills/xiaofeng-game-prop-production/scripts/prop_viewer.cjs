'use strict';
// Build an offline, immutable preview of a local static glTF asset.
const fs = require('node:fs');
const path = require('node:path');
const os = require('node:os');
const {createHash} = require('node:crypto');
const validator = require('./vendor/gltf-validator/index.js');
const template = path.resolve(__dirname,'../assets/prop-viewer');
const read = name => fs.readFileSync(path.join(template,name),'utf8');
const deps = process.env.PROP_VIEWER_DEPS || path.join(os.homedir(),'.cache','xiaofeng-prop-viewer','three-188','node_modules');
const check = (ok, why) => { if (!ok) throw Error(why); };
const text = value => {
  check(typeof value === 'string' && value.trim(), '缺少非空文本字段');
  return value.trim();
};
function glbInfo(b) {
  check(b.length >= 20 && b.toString('ascii',0,4)==='glTF' && b.readUInt32LE(4)===2 &&
    b.readUInt32LE(8)===b.length && b.toString('ascii',16,20)==='JSON','需要二进制 GLB 2.0');
  const doc = JSON.parse(b.toString('utf8',20,20+b.readUInt32LE(12)));
  const sources = [...(doc.buffers||[]),...(doc.images||[])];
  check(!sources.some(x=>x.uri!=null && !/^data:[^,]+;base64,/i.test(x.uri)), '模型含外部资源，请改用内嵌 GLB');
  check(![...(doc.extensionsUsed||[]),...(doc.extensionsRequired||[])].some(x=>/draco|meshopt|basisu|gpu_instancing/.test(x)), '请先导出无压缩、无 GPU 实例扩展的静态 GLB');
  check(!doc.skins?.length && !doc.animations?.length && !doc.meshes?.some(m=>m.primitives.some(p=>p.targets?.length || (p.mode??4)!==4)), '此模板仅支持静态三角网格');
  return doc;
}
function imageType(b) {
  if (b.subarray(0,8).toString('hex')==='89504e470d0a1a0a') return 'image/png';
  if (b[0]===255 && b[1]===216 && b[2]===255) return 'image/jpeg';
  if (b.toString('ascii',0,4)==='RIFF' && b.toString('ascii',8,12)==='WEBP') return 'image/webp';
  throw Error('底色需要 PNG、JPEG 或 WebP');
}
function views(input,front=0) {
  check(Number.isFinite(front),'front 必须是有限角度');
  const list=input??[{name:'整体'},{name:'正面',azimuth:0,elevation:0},{name:'左侧',azimuth:-90},
    {name:'右侧',azimuth:90},{name:'俯视',elevation:89,azimuth:0},{name:'背面',azimuth:180}];
  check(Array.isArray(list) && list.length>0 && list.length<=6,'可设置 1 到 6 个常用机位，其余角度自由旋转');
  return list.map(({name,azimuth=16,elevation=8,target,width,height})=>{
    check(Number.isFinite(azimuth)&&Number.isFinite(elevation)&&Math.abs(elevation)<90,'机位角度无效');
    if(target!==undefined||width!==undefined||height!==undefined){
      check(Array.isArray(target)&&target.length===3&&target.every(Number.isFinite)&&
        [width,height].every(x=>Number.isFinite(x)&&x>0),'自定义机位需 target 三维坐标和正值 width、height');
    }
    return {name:text(name),azimuth:input?azimuth:front+azimuth,elevation,target,width,height};
  });
}
async function build(input,output) {
  check(input && output && /\.html$/i.test(output),'用法：node prop_viewer.cjs config.json output.html');
  check(!fs.existsSync(output),'已存在同名文件，请指定新版本');
  const spec=JSON.parse(fs.readFileSync(input,'utf8').replace(/^\uFEFF/,''));
  const file = name => {
    const local=text(name);
    check(!/^(?:[a-z]+:|[\\/]{2})/i.test(local.replace(/^[A-Za-z]:[\\/]/,'')), '只读取本地文件');
    return fs.readFileSync(path.resolve(path.dirname(input),local));
  };
  const model=file(spec.model);
  const doc=glbInfo(model);
  const report=await validator.validateBytes(model,{format:'glb',writeTimestamp:false,maxIssues:200});
  check(!report.issues.numErrors && !report.issues.truncated,'GLB 预检失败，请先运行 validate_gltf.mjs 复核');
  const keys='ABCDEFGHIJKLMNOPQSTUWXYZ';
  const list=spec.variants??[{name:'原始材质'}];
  check(Array.isArray(list)&&list.length>=1&&list.length<=keys.length,'版本数量无效');
  const blobs=new Map([['model',model]]);
  const variants=list.map(({name,note,hint,map},i)=>{
    const id=keys[i], b=map===undefined?null:file(map);
    if (b) blobs.set(id,b);
    return {id,name:text(name),note:note===undefined?(b?'替换底色':'模型内嵌材质'):text(note),
      hint:hint===undefined?'拖动旋转，切换机位检查轮廓和表面细节。':text(hint),mime:b?imageType(b):null};
  });
  check(variants.filter(v=>!v.mime).length<=1,'只能有一个模型原始材质版本');
  const materials=spec.materials??null;
  if (materials!==null) check(Array.isArray(materials)&&materials.length>0&&materials.every(i=>
    Number.isInteger(i)&&i>=0&&doc.materials?.[i]),'materials 必须是实际材质索引数组');
  if(variants.some(v=>v.mime)){
    const targets=doc.meshes.flatMap(m=>m.primitives).filter(p=>!materials||materials.includes(p.material));
    check(targets.length&&targets.every(p=>{
      const ref=doc.materials?.[p.material]?.pbrMetallicRoughness?.baseColorTexture;
      const uv=ref?.extensions?.KHR_texture_transform?.texCoord??ref?.texCoord??0;
      return p.attributes['TEXCOORD_'+uv]!=null;
    }),'替换底色的目标材质缺少 UV');
    const atlases=new Set(targets.map(p=>doc.textures?.[doc.materials?.[p.material]?.pbrMetallicRoughness?.baseColorTexture?.index]?.source));
    check(materials||atlases.size<=1,'多个底色来源，请用 materials 指定同一图集的目标材质索引');
  }
  check(new Set(variants.map(v=>v.name)).size===variants.length,'请为每个版本指定不同的名称');
  const selected=spec.initial??variants.at(-1).id;
  check(variants.some(v=>v.id===selected),'initial 应为实际版本字母');
  const cfg={title:text(spec.title),subtitle:spec.subtitle===undefined?'道具  /  3D 预览':text(spec.subtitle),
    views:views(spec.views,spec.front),variants,materials,selected};
  const pkg = name=>path.join(path.resolve(deps),name);
  for(const [name,ver] of [['esbuild','0.28.2'],['three','0.188.0']]){
    const manifest=path.join(pkg(name),'package.json');
    check(fs.existsSync(manifest)&&JSON.parse(fs.readFileSync(manifest,'utf8')).version===ver,
      '请按三维展示页说明准备 '+name+'@'+ver+'，或设置 PROP_VIEWER_DEPS 指向其 node_modules');
  }
  const code=require(pkg('esbuild')).buildSync({entryPoints:[path.join(template,'viewer.js')],
    nodePaths:[path.resolve(deps)],platform:'browser',bundle:true,write:false,minify:true,
    format:'iife',target:'chrome114',legalComments:'inline',charset:'ascii'}).outputFiles[0].text.trim().replace(/<\/script/gi,'<\\/script');
  const digest=createHash('sha256').update(code).digest('base64');
  const license=fs.readFileSync(path.join(pkg('three'),'LICENSE'),'utf8');
  const page=read('template.html').replace('%%CSP%%',digest)
    .replace('%%STYLE%%',()=>read('style.css'))
    .replace('%%CONFIG%%',()=>JSON.stringify(cfg).replaceAll('<','\\u003c'));
  const [front,end]=page.split('<!-- BUNDLE -->');
  check(front&&end,'页面模板缺少插槽');
  const fd=fs.openSync(output,'wx');
  try {
    fs.writeFileSync(fd,front);
    for (const [id,b] of blobs){
      fs.writeFileSync(fd,'<script type="application/octet-stream" id="data-'+id+'">'+b.toString('base64')+'</script>\n');
    }
    fs.writeFileSync(fd,'<!-- Three.js\n'+license+'\n-->\n<script>'+code+'</script>'+end);
  } finally {fs.closeSync(fd);}
  console.log(JSON.stringify({file:path.resolve(output),bytes:fs.statSync(output).size,
    warnings:report.issues.numWarnings,versions:variants.length,initial:selected,views:cfg.views.length}));
}
build(...process.argv.slice(2)).catch(e=>{console.error(e.message);process.exitCode=1;});
