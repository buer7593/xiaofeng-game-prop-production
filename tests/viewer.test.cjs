'use strict';

const assert = require('node:assert/strict');
const { spawnSync } = require('node:child_process');
const { existsSync, mkdtempSync, readFileSync, rmSync, writeFileSync } = require('node:fs');
const { tmpdir } = require('node:os');
const { join, resolve } = require('node:path');
const { test } = require('node:test');

const viewerScript = process.env.PROP_VIEWER_SCRIPT
  ? resolve(process.env.PROP_VIEWER_SCRIPT)
  : resolve(__dirname, '..', '.agents', 'skills', 'xiaofeng-game-prop-production', 'scripts', 'prop_viewer.cjs');
const imageName = 'b.png';
// 1×1 RGBA PNG。
const pixelPng = Buffer.from(
  'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAAEElEQVR4AQEFAPr/AMhYNf8FlgJV1Wk+DAAAAABJRU5ErkJggg==',
  'base64',
);

function triangleGlb(externalImage) {
  // 位置、法线和 UV 分段存储，换色版可以直接采样贴图。
  const values = [
    -0.5, -0.5, 0, 0.5, -0.5, 0, 0, 0.5, 0,
    0, 0, 1, 0, 0, 1, 0, 0, 1,
    0, 0, 1, 0, 0.5, 1,
  ];
  const binary = Buffer.alloc(values.length * 4);
  values.forEach((value, index) => binary.writeFloatLE(value, index * 4));

  const material = {
    pbrMetallicRoughness: {
      baseColorFactor: [0.8, 0.5, 0.25, 1],
      metallicFactor: 0,
      roughnessFactor: 0.75,
    },
  };
  const gltf = {
    asset: { version: '2.0' },
    scene: 0,
    scenes: [{ nodes: [0] }],
    nodes: [{ mesh: 0 }],
    meshes: [{ primitives: [{ attributes: { POSITION: 0, NORMAL: 1, TEXCOORD_0: 2 }, material: 0 }] }],
    materials: [material],
    buffers: [{ byteLength: binary.length }],
    bufferViews: [
      { buffer: 0, byteOffset: 0, byteLength: 36, target: 34962 },
      { buffer: 0, byteOffset: 36, byteLength: 36, target: 34962 },
      { buffer: 0, byteOffset: 72, byteLength: 24, target: 34962 },
    ],
    accessors: [
      { bufferView: 0, componentType: 5126, count: 3, type: 'VEC3', min: [-0.5, -0.5, 0], max: [0.5, 0.5, 0] },
      { bufferView: 1, componentType: 5126, count: 3, type: 'VEC3' },
      { bufferView: 2, componentType: 5126, count: 3, type: 'VEC2' },
    ],
  };
  if (externalImage) {
    gltf.images = [{ uri: imageName }];
    gltf.textures = [{ source: 0 }];
    material.pbrMetallicRoughness.baseColorTexture = { index: 0 };
  }

  const json = Buffer.from(JSON.stringify(gltf), 'utf8');
  const jsonLength = Math.ceil(json.length / 4) * 4;
  const jsonStart = 20; // 12 字节文件头和 8 字节块头。
  const binChunkStart = jsonStart + jsonLength;
  const binStart = binChunkStart + 8;
  const glb = Buffer.alloc(binStart + binary.length);
  glb.write('glTF', 0, 'ascii');
  glb.writeUInt32LE(2, 4);
  glb.writeUInt32LE(glb.length, 8);
  glb.writeUInt32LE(jsonLength, 12);
  glb.write('JSON', 16, 'ascii');
  glb.fill(0x20, jsonStart, binChunkStart);
  json.copy(glb, jsonStart);
  glb.writeUInt32LE(binary.length, binChunkStart);
  glb.write('BIN\0', binChunkStart + 4, 'ascii');
  binary.copy(glb, binStart);
  return glb;
}

function createFixture(t, { title = '三角道具', variants, externalImage = false } = {}) {
  const directory = mkdtempSync(resolve(tmpdir(), 'prop-viewer-test-'));
  t.after(() => rmSync(directory, { recursive: true, force: true }));

  const model = 'triangle.glb';
  const configPath = join(directory, 'config.json');
  const outputPath = join(directory, 'viewer.html');
  writeFileSync(join(directory, model), triangleGlb(externalImage));
  if (variants || externalImage) {
    writeFileSync(join(directory, imageName), pixelPng);
  }
  writeFileSync(configPath, JSON.stringify({ model, title, variants }), 'utf8');
  return { configPath, outputPath };
}

function runViewer({ configPath, outputPath }) {
  const result = spawnSync(process.execPath, [viewerScript, configPath, outputPath], {
    encoding: 'utf8',
    env: process.env,
    timeout: 30_000,
  });
  assert.ifError(result.error);
  assert.equal(result.signal, null, '查看器进程被信号终止');
  return result;
}

function renderViewer(fixture) {
  const { status, stderr, stdout } = runViewer(fixture);
  assert.equal(status, 0, stderr || stdout || '查看器生成失败');
  return readFileSync(fixture.outputPath, 'utf8');
}

function readViewerConfig(html) {
  const configId = /\sid\s*=\s*(?:"viewer-config"|'viewer-config'|viewer-config(?=\s|$))/;
  const jsonType = /\stype\s*=\s*(?:"application\/json"|'application\/json'|application\/json(?=\s|$))/i;
  for (const [, attributes, json] of html.matchAll(/<script(?=\s|>)([^>]*)>([\s\S]*?)<\/script\s*>/gi)) {
    if (!configId.test(attributes)) {
      continue;
    }
    assert.match(attributes, jsonType, 'viewer-config 必须使用非执行的 application/json 类型');
    assert.doesNotMatch(json, /</, 'viewer-config 原文含未转义的 <');
    return JSON.parse(json);
  }
  assert.fail('缺少 viewer-config 脚本');
}

test('未提供 variants 时生成单版，标题中的脚本闭合标记可安全还原', (t) => {
  const closingMarker = '三角道具 </script>';
  const title = closingMarker + ' & "标题"';
  const html = renderViewer(createFixture(t, { title }));
  assert.ok(!html.includes(closingMarker), '含脚本闭合标记的标题原文出现在 HTML 中');

  const config = readViewerConfig(html);
  assert.equal(config.title, title);
  assert.equal(config.variants.length, 1);
  assert.match(config.variants[0].name, /\S/u, '单版需要非空的版本名称');
});

test('嵌入材质与替换贴图生成两个按输入排序的版本', (t) => {
  const title = '三角道具双版';
  const variants = [{ name: '原版' }, { name: '修复', map: imageName }];
  const html = renderViewer(createFixture(t, { title, variants }));
  const config = readViewerConfig(html);
  assert.equal(config.title, title);
  assert.deepEqual(config.variants.map((variant) => variant.name), ['原版', '修复']);
});

test('GLB 引用外部贴图时拒绝生成 HTML，即使贴图文件存在', (t) => {
  const fixture = createFixture(t, { externalImage: true });
  assert.notEqual(runViewer(fixture).status, 0, '应拒绝带外部资源的 GLB');
  assert.equal(existsSync(fixture.outputPath), false, '拒绝后不应留下 HTML');
});

test('已有目标文件按字节保留', (t) => {
  const fixture = createFixture(t);
  const original = Buffer.from('<!-- 已有 HTML -->\n', 'utf8');
  writeFileSync(fixture.outputPath, original, { flag: 'wx' });
  runViewer(fixture);
  assert.deepEqual(readFileSync(fixture.outputPath), original);
});
