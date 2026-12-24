# Helios

A general-purpose **WebGPU** renderer for the browser, aiming at photorealistic,
real-time rendering. It runs in real time on RTX 4070-class GPUs and up, and
scales down to slower machines through quality settings.

![Cornell box and materials examples rendered by Helios v0.1.0](docs/images/v0.1.0.jpg)

Helios is growing into a **hybrid renderer**: rasterised primary visibility,
ray-traced light transport, and ray-marched participating media such as clouds
and fog. Today (v0.1) it is a progressive, physically based path tracer that
already uses the module layout the hybrid pipeline will build on. See
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) and [docs/ROADMAP.md](docs/ROADMAP.md).

## Features

- Path tracing in WGSL compute: GGX metal/plastic, rough glass, area lights, a
  sun and sky, next-event estimation with MIS, and depth of field
- Physically based atmosphere (Rayleigh/Mie/ozone) with a sun that follows the time of day, sunsets, twilight and auto exposure
- Light-traced caustics and spectral dispersion (rainbow fringes through glass)
- CPU binned-SAH BVH
- glTF-style PBR materials (metallic/roughness, transmission, IOR, emission) with base colour, metallic-roughness, normal, occlusion and emission textures
- glTF 2.0 loader (.glb / .gltf)
- Orbit/pan/zoom mouse controls plus a WASD/QE + arrow-key fly camera
- Temporal reprojection plus an SVGF-style denoiser, so the image stays clean while the camera moves and converges to the unbiased reference when it stops
- `low` / `medium` / `high` / `ultra` quality presets, with every knob adjustable at runtime, and `auto` (the default), which measures GPU frame times and picks the highest preset that holds 60 fps
- Bloom, god rays, lens flare and vignette; ACES tonemapping, exposure, and internal resolution scaling

## Quick start

Requirements: a WebGPU-capable browser (Chrome/Edge 113+, Safari 26+, Firefox 141+;
on Linux Chrome you may need `chrome://flags/#enable-unsafe-webgpu`) and Node 22.13+.

```bash
npm install
npm run dev          # Vite dev server -> http://localhost:5173/examples/
```

No npm? The zero-dependency server strips TypeScript on the fly:

```bash
node scripts/serve.mjs   # -> http://localhost:5173/examples/
```

## Running the examples on a server

The examples are live at
[experiments.isaacmartin.dev/helios-engine](https://experiments.isaacmartin.dev/helios-engine/).
They build to static files, so the server needs no GPU: rendering happens in each
visitor's browser. The Docker image builds the gallery and serves it with Caddy on
port 80 of the external `experiments` network:

```bash
git pull && docker compose up -d --build
```

WebGPU only works on HTTPS pages (or `localhost`), so put it behind a TLS proxy.

## Using the engine

```ts
import { Engine, Scene, Mesh, Material, Texture, Camera, Environment, Clouds, Fog, loadGLTF, OrbitControls, FlyControls, createSphere, createPlane } from 'helios-engine';

const scene = new Scene();
scene.environment = Environment.daylight();
scene.environment.clouds = new Clouds(); // volumetric cumulus; .wind and .advance(dt) to animate
scene.environment.fog = new Fog();       // height fog with light shafts
scene.add(
  new Mesh(createPlane(20, 20), new Material({ baseColor: [0.5, 0.5, 0.5], roughness: 0.9 })),
  new Mesh(createSphere(1), new Material({ baseColor: [1, 0.8, 0.4], metallic: 1, roughness: 0.2 })).setPosition(0, 1, 0),
);

// Textures: any image, multiplied with the material's factors.
const bricks = new Material({ baseColorMap: await Texture.load('/textures/bricks.jpg'), normalMap: await Texture.load('/textures/bricks-normal.png', { colorSpace: 'linear' }) });

// Or load a model: glTF 2.0, .glb or .gltf.
const model = await loadGLTF('/models/helmet.glb');
scene.add(...model.meshes);

const camera = new Camera({ position: [0, 2, 6], target: [0, 1, 0], fov: 40, bloom: 0.04, godRays: 0.8, lensFlare: 0.4, vignette: 0.4 });
const engine = await Engine.create(document.querySelector('canvas')!, { scene, camera }); // quality: 'auto' by default
new OrbitControls(camera, engine.renderer.canvas);
const fly = new FlyControls(camera); // WASD / QE / arrow keys
engine.onFrame((dt) => fly.update(dt));
engine.start();

// Scale down for slower GPUs:
engine.setQuality('low');
engine.settings.resolutionScale = 0.5;
```

Changing meshes, materials, the camera or the environment is detected
automatically. There is no need to flag anything as dirty.

## Repository layout

| Path               | What                                                       |
| ------------------ | ---------------------------------------------------------- |
| `packages/helios`  | The engine (`helios-engine` package)                       |
| `examples/`        | Runnable examples (one folder each) and a gallery page    |
| `tests/`           | CPU-side tests (`npm test`)                                |
| `docs/`            | Architecture and roadmap                                   |
| `scripts/`         | Dev server and release tooling                             |

## Versioning and changelog

Helios follows [Semantic Versioning](https://semver.org/). Changes are recorded
in [CHANGELOG.md](CHANGELOG.md) using the [Keep a Changelog](https://keepachangelog.com/)
format:

1. With each change, add a line under `## [Unreleased]`.
2. To release, run `npm run release -- patch|minor|major` (add `--dry-run` to preview,
   or `--commit` to commit and tag `vX.Y.Z`). This updates the changelog, both
   `package.json` files and `src/version.ts` (exported as `VERSION`).

## Scripts

| Command             | Does                                                   |
| ------------------- | ------------------------------------------------------ |
| `npm run dev`       | Vite dev server for the examples                       |
| `npm run serve`     | Zero-dependency dev server (no install needed)         |
| `npm run build`     | Library bundle and types, plus a static examples build |
| `npm run typecheck` | `tsc` in strict mode                                   |
| `npm test`          | Node test runner                                       |
| `npm run release`   | Version bump and changelog cut                         |
