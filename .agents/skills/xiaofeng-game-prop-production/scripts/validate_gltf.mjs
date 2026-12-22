import fs from 'node:fs';
import path from 'node:path';
import validator from './vendor/gltf-validator/index.js';

const input = process.argv[2];
const output = process.argv[3] || `${input}.gltf-validator.json`;
if (!input) {
  console.error('用法: node validate_gltf.mjs <asset.glb> [report.json]');
  process.exit(2);
}
const file = path.resolve(input);
if (!fs.existsSync(file)) {
  console.error(`输入文件不存在: ${file}`);
  process.exit(2);
}
try {
  const report = await validator.validateBytes(new Uint8Array(fs.readFileSync(file)), {
    uri: file,
    format: 'glb',
    writeTimestamp: false,
  });
  fs.writeFileSync(output, JSON.stringify(report, null, 2), { encoding: 'utf8', flag: 'wx' });
  console.log(JSON.stringify({
    input: file,
    report: path.resolve(output),
    errors: report.issues.numErrors,
    warnings: report.issues.numWarnings,
    infos: report.issues.numInfos,
  }));
  process.exitCode = report.issues.numErrors ? 1 : 0;
} catch (error) {
  console.error(String(error));
  process.exit(1);
}
