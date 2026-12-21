import { cp, mkdir, rm, stat } from 'node:fs/promises'
import { fileURLToPath } from 'node:url'
import { build } from 'esbuild'

const root = fileURLToPath(new URL('..', import.meta.url)), out = root + 'dist/'
await rm(out, { recursive: true, force: true })
await mkdir(out + 'ort', { recursive: true })
await build({ entryPoints: [root + 'src/app.ts'], bundle: true, minify: true, format: 'esm', target: 'es2022', outfile: out + 'app.js' })
await Promise.all([
  cp(root + 'public', out, { recursive: true }),
  cp(root + '../starter/dinov2-small-quantized.onnx', out + 'model.onnx'),
  ...['index.html', 'style.css', 'favicon.svg'].map((name) => cp(root + name, out + name)),
  ...['mjs', 'wasm'].map((type) => cp(`${root}node_modules/onnxruntime-web/dist/ort-wasm-simd-threaded.${type}`, `${out}ort/ort-wasm-simd-threaded.${type}`)),
])
for (const name of ['app.js', 'model.onnx', 'ort/ort-wasm-simd-threaded.wasm']) console.log(name, ((await stat(out + name)).size / 1e6).toFixed(1), 'MB')
