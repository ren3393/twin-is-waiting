import { createReadStream, existsSync } from 'node:fs'
import { createServer } from 'node:http'
import { extname, join, normalize } from 'node:path'
import { fileURLToPath } from 'node:url'

export const dist = fileURLToPath(new URL('../dist/', import.meta.url))
const types = { '.html': 'text/html', '.js': 'text/javascript', '.mjs': 'text/javascript', '.css': 'text/css', '.wasm': 'application/wasm', '.json': 'application/json', '.webp': 'image/webp', '.svg': 'image/svg+xml' }

/** Serves the built site on a free local port. */
export async function serve() {
  const server = createServer((request, response) => {
    const path = join(dist, normalize(new URL(request.url, 'http://x').pathname).replace(/\/$/, '/index.html'))
    if (!path.startsWith(dist) || !existsSync(path)) return response.writeHead(404).end()
    response.writeHead(200, { 'content-type': types[extname(path)] ?? 'application/octet-stream' })
    createReadStream(path).pipe(response)
  }).listen(0, '127.0.0.1')
  await new Promise((ready) => server.once('listening', ready))
  return { server, address: `http://127.0.0.1:${server.address().port}/` }
}
