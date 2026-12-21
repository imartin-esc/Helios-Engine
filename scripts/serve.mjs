#!/usr/bin/env node
// Zero-dependency dev server for Helios examples.
//
// Serves the repository root and strips TypeScript types from `.ts` files on
// the fly using Node's built-in `module.stripTypeScriptTypes` (Node >= 22.13).
// This lets the examples run without `npm install`. For the full toolchain
// (type checking, bundling, HMR) use `npm run dev` (Vite) instead.
//
// Usage: node scripts/serve.mjs [port]

import { createServer } from 'node:http';
import { readFile, stat } from 'node:fs/promises';
import { extname, join, normalize, resolve, sep } from 'node:path';
import { fileURLToPath } from 'node:url';
import module from 'node:module';

const root = resolve(fileURLToPath(new URL('..', import.meta.url)));
const port = Number(process.argv[2] ?? process.env.PORT ?? 5173);

if (typeof module.stripTypeScriptTypes !== 'function') {
  console.error('This server needs Node >= 22.13 (module.stripTypeScriptTypes). Use `npm run dev` instead.');
  process.exit(1);
}

const MIME = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.mjs': 'text/javascript; charset=utf-8',
  '.ts': 'text/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.svg': 'image/svg+xml',
  '.png': 'image/png',
  '.jpg': 'image/jpeg',
  '.hdr': 'application/octet-stream',
  '.glb': 'model/gltf-binary',
  '.gltf': 'model/gltf+json',
  '.wgsl': 'text/plain; charset=utf-8',
};

const server = createServer(async (req, res) => {
  try {
    const url = new URL(req.url ?? '/', 'http://localhost');
    let path = normalize(join(root, decodeURIComponent(url.pathname)));
    if (path !== root && !path.startsWith(root + sep)) {
      res.writeHead(403).end('Forbidden');
      return;
    }
    let info = await stat(path).catch(() => null);
    if (info?.isDirectory()) {
      if (!url.pathname.endsWith('/')) {
        res.writeHead(301, { Location: url.pathname + '/' }).end();
        return;
      }
      path = join(path, 'index.html');
      info = await stat(path).catch(() => null);
    }
    if (!info) {
      res.writeHead(404).end('Not found');
      return;
    }
    const ext = extname(path);
    let body = await readFile(path);
    if (ext === '.ts') {
      body = module.stripTypeScriptTypes(body.toString('utf8'), { mode: 'strip', sourceUrl: url.pathname });
    }
    res.writeHead(200, {
      'Content-Type': MIME[ext] ?? 'application/octet-stream',
      'Cache-Control': 'no-store',
    });
    res.end(body);
  } catch (err) {
    console.error(err);
    res.writeHead(500, { 'Content-Type': 'text/plain' }).end(String(err?.message ?? err));
  }
});

server.listen(port, () => {
  console.log(`Helios dev server: http://localhost:${port}/examples/`);
});
