# Helios architecture

Helios is a general-purpose WebGPU renderer that aims for photorealism in real
time on high-end GPUs (RTX 4070-class and up) and scales down through settings.
Its end state is a **hybrid** pipeline: rasterisation for primary visibility,
ray tracing for light transport, ray marching for participating media.

## Layout

```
packages/helios/src/
  core/        GPUContext (adapter/device), Engine (loop + facade)
  scene/       Scene, Mesh, Geometry, Material, Texture, Camera, Environment, primitives
  accel/       BVH builder (CPU, binned SAH)
  render/      Renderer (frame orchestration), RenderSettings + presets, TextureArray (texture upload + mips)
    passes/    One class per GPU pass (PathTracePass, PresentPass, ...)
  shaders/     WGSL as TS string modules (common, bvh, bsdf, pathtrace, atmosphere, volumes, post, present)
  loaders/     GLTFLoader (glTF 2.0 .gltf/.glb -> Mesh/Material/Camera)
  controls/    OrbitControls (mouse), FlyControls (keyboard)
  math/        vec3 / mat4 helpers (tuples + Float32Array, no classes)
examples/      One folder per example + shared UI; gallery at examples/index.html
tests/         Node test runner (CPU-side: BVH, lights, math, versions)
scripts/       serve.mjs (zero-dependency dev server), release.mjs (versioning)
```

The public API is whatever `packages/helios/src/index.ts` exports. Everything
else is internal and may change in any release.

## Frame today

```
Scene ──compile()──► world-space triangles + BVH + materials + light CDF ──► GPU storage buffers
                                                                               │
AtmospherePass (compute) ── cloud noise (once), transmittance + multi-scatter LUTs (on atmosphere change),
        │                   sky-view LUT (whenever the sun moves), cloud panorama + sky irradiance
        │                   (whenever the sky or clouds change), Volumes uniforms (clouds, fog)
PathTracePass  visibility (raster)  ── triangle id per pixel, drawn from the triangle buffer by vertex
                                       pulling: at pixel centres (G-buffer) and at this frame's AA point
               lightTrace (compute) ── photons from sun/emitters through glass, splat glass→diffuse hits
               main (compute)       ── camera paths + G-buffer (pixel-centre primary hit) + splats;
                                       the G-buffer and first sample start at the raster hits
        │
TemporalPass (compute)  ── reproject history into the current view (G-buffer consistency tests),
        │                  accumulate, estimate variance from luminance moments
        │
DenoisePass (compute ×N) ─ à-trous wavelet on albedo-demodulated radiance (strides 1,2,4,8,16)
        │
PostPass (compute) ── exposed copy → bloom down/up chain (≤7 levels) ;
        │              god rays: sky-near-sun mask → 2 radial blur cascades (half res)
        │
PresentPass (fullscreen) ─ exposure · + bloom · + god rays · tonemap · sRGB · bilinear upscale
```

Per-pixel buffers (`render/FrameBuffers.ts`): `current`, `gbuffer[2]` and
`history[2]` (ping-pong current/previous for reprojection), `filter[2]`
(à-trous ping-pong) and `output`.

- **While anything moves**, history colour is clipped in YCoCg to the
  current 3×3 neighbourhood (mean ± 1.5σ, same material group; luma only
  behind dispersive glass), and history length is
  shortened by how much the clip changed it. A still image skips this, so it
  converges exactly.
- **Static camera:** history is read 1:1, and the running average is exact, so
  the result converges to the unbiased reference. The denoiser's luminance
  tolerance scales with the *variance of the mean*, so it fades out as samples
  accumulate.
- **Moving camera:** history is reprojected and capped at
  `temporalMaxHistory` samples. Disoccluded pixels restart and borrow a spatial
  variance estimate, so the denoiser blurs them harder.
- **Caustics** use light tracing (the t=1 strategy of bidirectional path
  tracing). Camera paths drop the matching family (camera → diffuse primary →
  glass+ → light), so the two strategies partition the paths and nothing is
  double counted. Splats use fixed-point `atomic<u32>` with stochastic rounding,
  because WGSL has no float atomics.
- **Glass and mirrors** use primary surface replacement. Smooth specular
  chains are followed in the G-buffer, so reprojection and edge-stopping act on
  the surface seen through them, at its virtual (unfolded) position. Their
  material id is `4096 × (first glass/mirror material + 1) + seen material`.
  Curved mirrors place the image with the mirror equation, with the focal
  length estimated from the triangle's vertex-normal curvature.
  A negative filter scale flags chains that refract: there the reprojection
  is approximate, so the plane tests are looser, history is shorter, and the
  history luminance is clipped to the current neighbourhood while anything
  moves.
- **Anti-aliasing** comes from accumulation: every sample goes through a
  random point of a tent filter (`antialiasing` radius) around the pixel. The
  G-buffer stays at the pixel centre. Sky pixels accumulate too, reprojected
  by direction.
- **Random numbers:** the first 16 dimensions of each camera sample read a
  64×64 blue-noise texture (four void-and-cluster masks) at the pixel plus a
  random offset per sample and dimension; 2D samples map one value along a
  Hilbert curve. Later dimensions and the light tracer use PCG white noise.
- **Dispersion** is lazily spectral: paths are RGB until their first dispersive
  refraction, then they carry a single wavelength, drawn in proportion to its
  luminance so that only the hue is noisy.
- **Atmosphere:** escaped rays read a 256×128 world-space sky-view table whose
  rows are packed towards the horizon. The sun disk is not in the table: it is
  sampled explicitly, with its radiance attenuated on the CPU
  (`Atmosphere.transmittance`). Sky irradiance is read back asynchronously
  for auto exposure.
- **Clouds** (`shaders/volumes.wgsl.ts`) are ray marched where a ray escapes:
  per pixel for camera rays and their mirror/glass chains (the steps are
  split between the pixel's samples), from a 512×128 panorama stored after the
  sky table for all other rays. Sun shadows march towards the sun through
  the layer. Units are km around the planet centre; `metersPerUnit` maps the
  scene into it.
- **Post effects** (`shaders/post.wgsl.ts`) run on the denoised image every
  presented frame, so changing them never restarts accumulation. Bloom is
  energy conserving (the image is mixed with its blur pyramid). God rays are
  screen space: they need the sun on or near the screen, unlike fog shafts.
- **Fog** is part of the path tracer: analytic free-flight sampling of an
  exponential height profile, a per-segment single-scattering estimate (sun:
  sampled ∝ σ·T; lamps: equiangular), and collisions with Henyey-Greenstein
  phase sampling for multiple scattering.
- **Scene, material or setting changes** discard history. **Environment
  changes** (a moving sun) keep history but cap it like camera motion does.
  Denoiser setting changes only re-filter.

- **Change detection.** The renderer hashes mesh transforms/visibility/material
  assignment every frame. Geometry changes trigger a rebuild. Material edits
  re-upload only the material buffer, unless the set of emissive materials
  changes, in which case the light list is rebuilt. Camera and
  environment changes reproject or cap history; quality changes restart accumulation. Users normally never call `invalidate`.
- **GPU data layouts** are defined once in `shaders/common.wgsl.ts`, and each has
  a single TypeScript writer (listed at the top of that file). Change both
  together.
- **Shaders as TS modules** (not `.wgsl` files) so that the engine runs with or
  without a bundler and through Node's type stripping.

## Target hybrid frame

```
 1. Raster G-buffer      depth, normals, material IDs, motion vectors (render pipeline)
 2. Ray-traced lighting  GI, reflections, refraction, shadows from G-buffer (compute; reuses bvh.wgsl/bsdf.wgsl)
 3. Ray-marched volumes  clouds, atmosphere, fog (today inside the path tracer; froxel or half-res + upsample for the hybrid mode)
 4. Denoise / temporal   reprojection + SVGF/A-trous; ReSTIR DI/GI for many lights
 5. Composite + post     bloom, TAA/upscaling, auto exposure, tonemap
 6. Present
```

Design rules that keep that path open:

1. **Passes are independent classes** with `init()`, `resize()` and
   `encode(encoder, frame)`. The `Renderer` only wires passes and resources
   together. A render graph will replace this hand wiring once there are more
   than about four passes.
2. **The ray tracing kernels are libraries** (`bvh.wgsl`, `bsdf.wgsl`) and not
   tied to camera rays, so the G-buffer path can start rays from surfaces.
3. **Settings are flat data** (`RenderSettings`) and presets are plain objects,
   so a future adaptive-quality controller can change them each frame.
4. **No global state.** Several `Renderer`s can share one `GPUContext`.

## Moving objects

Meshes are static (baked into one world-space BVH, rebuilt only when the
static set changes) or dynamic (`Mesh.dynamic`, or automatically once a
static mesh moves). Each dynamic mesh's geometry gets an object-space BVH,
built once and shared by its instances; its triangles sit in their own block
of the world-space triangle buffer, after the static ones, and an instance
record in the BVH buffer holds its world box, world→object and
current→previous-frame rows (`INSTANCE_NODES` in scene/Scene.ts). Rays
traverse the static BVH, then each instance whose world box they cross, with
box tests in object space and triangle tests in world space (the same t in
both). Moving a mesh rebakes its triangle block and record (`Scene.update`).

The G-buffer's fourth vec4 holds each pixel's previous world position for
surfaces of moving meshes; the temporal pass reprojects them with it, checks
every pixel's history when anything moved (no trails), and keeps only a few
frames on moving glass and mirrors.

## Towards the hybrid pipeline

Primary visibility is rasterised already (`primaryVisibility: 'raster'`, the
default): a visibility buffer stores the triangle each pixel sees, and the
compute passes intersect the camera ray with that one triangle instead of
traversing the BVH. The image is the same as with traced primary rays (tested
against them). Depth of field keeps tracing its lens samples.

The plan is for the quality presets to trade ray tracing for raster-style
approximations as they go down, all built on that visibility buffer:

| Preset | Direct light | Indirect light | Reflections |
| ------ | ------------ | -------------- | ----------- |
| Ultra  | path traced  | path traced, many bounces | path traced |
| High   | path traced  | path traced; long paths end in the probe cache | path traced |
| Medium | ray-traced shadows (sun + sampled lights) | 1 traced bounce at half resolution, then probes | traced on smooth surfaces, probes on rough |
| Low    | ray-traced shadows (shadow maps for the slowest GPUs, later) | irradiance probes (DDGI-style) + screen-space AO (later) | traced on smooth surfaces, probes on rough |

**Irradiance probes** (`giProbes`, `probeRays`; DDGI, Majercik et al. 2019)
are in. A grid of up to `giProbes` probes covers where the scene's triangles
are (1st–99th percentile of triangle centres, so a huge ground plane does not
stretch it). Every frame each probe traces `probeRays` rays (spherical
Fibonacci, randomly rotated) and the `probes` pass blends them into two
octahedral atlases with a 0.97 hysteresis: irradiance (8×8 texels per probe)
and hit-distance moments (16×16) for a Chebyshev visibility test that stops
leaks through walls. Probes hold indirect light only (no sun disk, no
emission seen directly), and a ray's bounce light comes from last frame's
probes, so they converge to all bounces. Probes with over 25% back-face hits
are inside geometry and are skipped.

A camera path that reaches `maxBounces` takes its direct light in full (no
MIS share left for BSDF sampling) and its indirect light from the probes,
instead of ending dark. With probes on, glass and smooth mirrors do not use up
bounces (up to 4), so light behind glass and sharp reflections are still
traced. Presets: Low 1 bounce + 2048 probes × 64 rays, Medium 2 bounces + 4096
× 64, High 4 bounces + 4096 × 128, Ultra pure path tracing (no probes). In
Sponza this matches the previous presets' error against a converged
reference at the same or lower cost (Low −27% trace time).

**Raster lighting** (`shading: 'raster'`, used by Low) is the bottom tier.
The visibility pass draws the opaque scene and, separately, the nearest glass
in front of it. Then, in one compute pass (`raster-lighting`):

1. `rasterPrepass`: world position and view depth of the opaque surface per pixel.
2. `rasterAO`: screen-space ambient occlusion (4 directions × 4 steps within a
   radius of 0.35 probe spacings), for creases the probes are too coarse for.
3. `rasterMain`: sun from cascaded shadow maps (`ShadowPass`: 3 cascades fitted
   to the view, texel-snapped, 12-tap rotated PCF, slope-scaled normal offset), lamps from one traced shadow
   ray, bounce light from the probes × AO, the sky and clouds, single-scatter
   fog. Smooth mirrors trace their reflection (up to 3).
4. A mip chain of the opaque image, then `rasterGlass`: the refracted ray is
   traced to the glass's back face, bent again (so spheres invert like
   lenses) and traced on to the surface it reaches. That surface's light is
   read from the opaque image where it appears on screen, from a blurrier mip
   the rougher the glass, or lit directly when it is hidden or off screen.
   Plus the reflection (traced on smooth glass, probes on rough) and the sun's
   highlight, by Fresnel.

Glass casts a full shadow in the shadow map, and the caustic photons add back
the light it focuses. In Sponza at the same resolution, raster-lit Low is
within noise of path-traced Low (error 0.236 vs 0.221 against the reference)
at 24% less GPU time, most of it now the probes.

Next: probes that follow the camera in large worlds (scrolling or cascaded
volumes), probe relocation out of walls, screen-space AO and reflections for
Low, and updating only part of the probes per frame on slow GPUs.
`RenderStats.gpuPassMs` (GPU timestamps per pass) measures each step.

## Scalability levers (fast to slow GPUs)

`Engine` quality `'auto'` (the default) chooses among the presets: it starts
from a guess (Low on phones and software adapters, Medium otherwise), then
measures GPU time per frame (timestamp queries; frames that are converged and
no longer traced are ignored). While calibrating it steps up when a frame
takes under 40% of the budget (85% of 1/targetFps) and down when it is over,
never climbing back above a preset that was too slow; then it only steps down,
on frames 25% over budget for about 90 readings. A new scene or canvas size
recalibrates. Ultra is never chosen by default (`maxPreset`). Without
timestamp queries only stepping down works (the frame interval is capped by
the display).

| Lever                    | Where                                | Effect                               |
| ------------------------ | ------------------------------------ | ------------------------------------ |
| `resolutionScale`        | RenderSettings                       | Quadratic cost; upscaled in present  |
| `samplesPerPixel`        | RenderSettings                       | Linear cost per frame                |
| `maxBounces` / RR depth  | RenderSettings                       | Path length                          |
| `maxSamples`             | RenderSettings                       | Stops work once converged            |
| quality `'auto'`         | Engine (core/AutoQuality.ts)         | Picks the preset from GPU frame times |
| `maxPixelRatio`          | RenderSettings                       | Caps the HiDPI backing store         |
| `primaryVisibility`      | RenderSettings                       | Raster first hit: saves 2 rays/pixel |
| `giProbes` / `probeRays` | RenderSettings                       | Bounce light from probes: fewer bounces |
| `denoiseIterations`      | RenderSettings                       | Clean image from few samples         |
| `temporalMaxHistory`     | RenderSettings                       | Smoothness vs lag while moving       |
| *(planned)* dynamic res  | controller targets a frame time      | Holds the frame rate on weak GPUs    |
