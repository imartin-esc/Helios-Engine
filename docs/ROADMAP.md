# Roadmap

Rough order, not a promise. Each milestone ships as a minor version, and its
changes are recorded in [CHANGELOG.md](../CHANGELOG.md).

## 0.2: Real-time image quality
- ~~Temporal reprojection, so accumulation survives camera motion~~ (done; per-object motion vectors come with animation support)
- ~~Spatial denoiser (SVGF / edge-avoiding À-trous) driven by albedo and normal guides~~ (done)
- Specular-aware reprojection for reflections, and separate diffuse/specular denoising
- ~~Caustics via light tracing; spectral dispersion~~ (done). Next: caustics seen in mirrors/through glass (currently camera paths only), and photon guiding for area lights
- ~~Blue-noise sampling for the first dimensions of each path~~ (done). Next: spatiotemporal blue noise (also well spread over frames) or a scrambled Sobol sampler for the deeper bounces
- ~~GPU timestamp queries~~ (done: `RenderStats.gpuPassMs`). Next: a dynamic-resolution controller that targets a frame time

## 0.3: Content pipeline
- ~~glTF 2.0 loader (meshes, PBR materials, transmission/IOR/emissive strength, cameras)~~ (done). Next: punctual lights (with analytic lights), alpha mask/blend, animation
- ~~Textures: base colour, metallic-roughness, normal, occlusion and emissive maps~~ (done: one shared texture array, ray-cone mip selection). Next: alpha-masked foliage (any-hit test in traversal), per-texture sizes (atlas or bindless) so one large texture does not inflate all, transmission maps, a second UV set, vertex tangents from the file
- HDR environment maps with importance sampling
- ~~Moving objects without rebuilds~~ (done: dynamic meshes with their own object-space BVHs, motion vectors). Next: a top-level BVH for many moving objects, skinned/animated meshes with BVH refit, building in a Web Worker

## 0.4: Hybrid renderer (tier plan in ARCHITECTURE.md)
- ~~Raster visibility buffer for primary visibility~~ (done: G-buffer and first sample start at raster hits)
- ~~Irradiance probe volume (DDGI-style)~~ and ~~Low / Medium / High ending paths in the probes~~ (done). Next: camera-following (scrolling/cascaded) probes for large worlds, probe relocation, partial probe updates per frame
- ~~Raster lighting for Low: shadow maps, screen-space AO, screen-space refraction for glass~~ (done). Next: screen-space reflections for rough surfaces, coloured shadow maps for light through windows, fewer probe updates per frame on the slowest GPUs
- TAA / temporal upscaling

## 0.5: Ray-marched volumes
- ~~Physically based atmosphere sky~~ (done early, with time of day and auto exposure). Next: aerial perspective (haze on distant geometry)
- ~~Volumetric clouds that share lighting with the atmosphere~~ (done: cumulus layer, cloud shadows, wind). Next: weather presets (stratus, cirrus), clouds lit by the sun below the horizon at twilight
- ~~Height fog with light shafts~~ (done: path traced, optional box bounds). Next: heterogeneous local volumes (smoke, density grids) via delta tracking

## Later
- ReSTIR DI/GI for many lights
- Analytic lights (point, spot, rect) alongside emissive meshes
- Skinned/animated meshes with BVH refit
- Clearcoat, sheen, anisotropy, subsurface (OpenPBR / glTF extensions)
- Post stack: ~~bloom~~, ~~screen-space god rays~~, ~~lens flare~~, ~~vignette~~ and ~~image-based auto exposure~~ (done). Next: local tone mapping (bright windows and dark rooms in one view), lens dirt, starburst, chromatic aberration
- Wider device support: fallbacks that avoid optional features, plus mobile presets
