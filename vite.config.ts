import { defineConfig } from 'vite';
import { readdirSync, existsSync } from 'node:fs';
import { resolve } from 'node:path';

// Dev server + static build for the examples. Every examples/<name>/index.html is a page.
const examplesDir = resolve(import.meta.dirname, 'examples');
const pages: Record<string, string> = { index: resolve(examplesDir, 'index.html') };
for (const entry of readdirSync(examplesDir, { withFileTypes: true })) {
  const html = resolve(examplesDir, entry.name, 'index.html');
  if (entry.isDirectory() && existsSync(html)) pages[entry.name] = html;
}

export default defineConfig({
  server: { open: '/examples/' },
  build: {
    target: 'es2022',
    outDir: 'dist-examples',
    rollupOptions: { input: pages },
  },
});
