import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const root = path.dirname(fileURLToPath(import.meta.url));
const build = path.resolve(process.argv[2] ?? path.join(root,'dist'));
const manifest = path.resolve(process.argv[3] ?? path.join(root,'.openai/hosting.json'));
const assets = Object.fromEntries([['/','index.html'],['/showcase.css','showcase.css'],['/showcase.js','showcase.js']]
  .map(([key,name]) => [key,fs.readFileSync(path.join(root,name),'utf8')]));
fs.mkdirSync(path.join(build,'server'),{recursive:true});
fs.mkdirSync(path.join(build,'.openai'),{recursive:true});
fs.copyFileSync(manifest,path.join(build,'.openai/hosting.json'));
fs.writeFileSync(path.join(build,'server/index.js'),
  `const SITE_ASSETS = ${JSON.stringify(assets)};\n${fs.readFileSync(path.join(root,'worker.mjs'),'utf8')}`);
