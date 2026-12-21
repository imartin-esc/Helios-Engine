import { defineConfig } from 'vite';

// Library build: emits an ES module bundle to dist/. Types come from tsconfig.build.json.
export default defineConfig({
  build: {
    target: 'es2022',
    sourcemap: true,
    lib: {
      entry: 'src/index.ts',
      formats: ['es'],
      fileName: () => 'helios.js',
    },
  },
});
