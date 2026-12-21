import * as ort from 'onnxruntime-web/wasm'
import { pool } from './matcher.ts'
import { SIZE } from './photo.ts'

let loading: Promise<ort.InferenceSession> | undefined

async function download(url: string, progress: (share: number) => void): Promise<Uint8Array> {
  const response = await fetch(url)
  if (!response.ok || !response.body) throw new Error('The look-alike model could not be loaded. Check your connection and try again.')
  const total = Number(response.headers.get('content-length')) || 24_500_000, parts: Uint8Array[] = []
  let received = 0
  for (const reader = response.body.getReader(); ;) {
    const { done, value } = await reader.read()
    if (done) break
    parts.push(value)
    progress(Math.min(1, (received += value.length) / total))
  }
  const bytes = new Uint8Array(received)
  let at = 0
  for (const part of parts) { bytes.set(part, at); at += part.length }
  return bytes
}

export function loadModel(progress: (share: number) => void): Promise<ort.InferenceSession> {
  ort.env.wasm.numThreads = 1
  ort.env.wasm.wasmPaths = new URL('ort/', document.baseURI).href
  // A failed download must not block the next try.
  return (loading ??= download('model.onnx', progress).then((bytes) => ort.InferenceSession.create(bytes)).catch((error: unknown) => { loading = undefined; throw error }))
}

export async function embed(pixels: Float32Array, progress: (share: number) => void): Promise<Float32Array> {
  const session = await loadModel(progress)
  const output = await session.run({ [session.inputNames[0]!]: new ort.Tensor('float32', pixels, [1, 3, SIZE, SIZE]) })
  const tokens = output[session.outputNames[0]!]!
  return pool(tokens.data as Float32Array, tokens.dims[2]!)
}
