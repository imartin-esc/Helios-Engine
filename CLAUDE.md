# Helios: working notes for Claude

WebGPU hybrid renderer (raster + ray traced + ray marched). It must stay
general purpose, because it is the base for future projects. It must be
photorealistic and real time on RTX 4070-class GPUs, with settings that scale it
down for slower machines. WebGPU only, never WebGL.

## Rules

- **Changelog.** Every user-visible change adds a line under `## [Unreleased]` in
  `CHANGELOG.md` (Added / Changed / Deprecated / Removed / Fixed / Performance).
  Mark API breaks **BREAKING**. Never edit version numbers by hand: use
  `node scripts/release.mjs <patch|minor|major>`.
- **SemVer.** Use 0.x until the API settles. Minor versions are milestones from
  `docs/ROADMAP.md`; patch versions are fixes.
- **Public API** = exports of `packages/helios/src/index.ts`. Keep it small and
  documented.
- **GPU struct layouts** live in `shaders/common.wgsl.ts`. Update the matching
  TS writer in the same change (the list is at the top of that file).
- TypeScript must stay **erasable-syntax only** (no enums, namespaces or
  parameter properties) and use explicit `.ts` import extensions, so that Node and
  `scripts/serve.mjs` can run it without a build.
- Every new rendering capability gets an example under `examples/` (also link it
  in `examples/index.html`) or extends an existing example.

## Verify

- `node --test tests/*.test.ts` covers the CPU side (BVH, lights, math, version sync).
- `node scripts/serve.mjs` serves the examples on :5173. The Claude desktop browser
  pane has no WebGPU adapter on this Linux machine. Headless Firefox 162 through
  geckodriver does have one: the canvas does not appear in WebDriver screenshots,
  so capture it with `canvas.toDataURL()` right after `helios.renderOnce()`, or
  use `helios.renderer.readPixels()`.
