# Changelog

All notable changes to Helios are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).
While the version is `0.x`, minor releases may contain breaking API changes; these
are always marked **BREAKING**.

How to use this file:

- Every user-visible change adds a line under **[Unreleased]**, in one of:
  `Added`, `Changed`, `Deprecated`, `Removed`, `Fixed`, `Performance`, `Security`.
- `npm run release -- <patch|minor|major>` moves those lines under a new version
  heading, bumps every version field and (with `--commit`) tags `vX.Y.Z`.

## [Unreleased]

### Added

- **glTF 2.0 loader**: `loadGLTF(url)` and `parseGLTF(data, options)` read
  `.glb` and `.gltf` files (external, embedded or `data:` buffers, or files
  handed over through a `resolve` callback, e.g. drag and drop). The result
  holds `meshes` ready for `scene.add(...)`, `materials`, `cameras`, `bounds`
  and `warnings` for anything skipped.
  - Geometry: the scene's node hierarchy (TRS with quaternions, or
    matrices), mesh instancing (shared `Geometry`), triangle lists, strips and
    fans, any accessor layout (strides, normalised integers, sparse, so
    `KHR_mesh_quantization` works), and flat normals for meshes without any,
    as the spec asks.
  - Materials: PBR metallic-roughness, plus
    `KHR_materials_emissive_strength`, `_transmission`, `_ior` and
    `_dispersion`. In browsers, base colour, metallic-roughness, normal,
    occlusion and emissive textures load as `Texture`s, with their samplers'
    wrap modes and `KHR_texture_transform` (one per material). A transmission
    texture is approximated by its average. Option `textures: false` skips
    them.
  - `TEXCOORD_0` becomes `Geometry.uvs`.
  - Perspective cameras become `Camera` objects.
  - Not yet: alpha mask/blend, second UV sets, punctual lights, animation,
    skins and morph targets (reported in `warnings`). Files that *require*
    Draco or meshopt compression are rejected with a clear error.
- **Textures.** `Material` gains `baseColorMap`, `metallicRoughnessMap`
  (glTF layout: green = roughness, blue = metallic), `normalMap` (+
  `normalScale`), `occlusionMap` (+ `occlusionStrength`), `emissionMap` and a
  shared `uvTransform`. Each map multiplies its factor, as in glTF.
  - `Texture` wraps an `ImageBitmap` or raw RGBA8 pixels (`Texture.fromPixels`,
    `Texture.fromBlob`, `Texture.load`), with a colour space (`'srgb'` for
    colours, `'linear'` for data) and `wrapS`/`wrapT` (`repeat`, `clamp`,
    `mirror`).
  - `Geometry` takes optional `uvs` (texture coordinate (0, 0) = top-left of
    the image). `createBox`, `createPlane` and `createSphere` now have UVs.
  - Textures are sampled per pixel with trilinear filtering; the mip level
    comes from ray cones, so distant and reflected textures do not shimmer.
    Normal maps use a tangent frame from each triangle's UVs (OpenGL / glTF
    convention, +Y up). Occlusion maps dim indirect light only. Emission maps
    weight light sampling by their average and are sampled per point by
    next-event estimation.
  - All of a scene's textures share one mipmapped texture array, resampled to
    the largest texture's size, capped by the new setting
    `RenderSettings.maxTextureSize` (512 / 1024 / 1024 / 2048 for low to
    ultra). A changed set of textures uploads in the background.
- **Lens flare and vignette.** `Camera.lensFlare` (0 = off): tinted ghosts
  of very bright light (the sun, lamps, glints) mirrored through the image
  centre, with chromatic fringes and a halo. `Camera.vignette` (0 = off,
  1 = the natural cos⁴ falloff of a wide lens) darkens the corners before
  tonemapping. Neither restarts accumulation. Both have sliders in the Sky
  example.
- `Mesh.transform`: an optional matrix applied before
  `position`/`rotation`/`scale`. The glTF loader puts each node's place in the
  file's hierarchy there, so loaded meshes can still be moved as usual.
- New example **glTF viewer** (`examples/gltf/`): loads a generated sample
  scene (`scripts/make-gltf-sample.mjs` writes `sample.glb`), any file given
  as `?url=`, or a `.glb`/`.gltf` (with its `.bin` and images) dropped onto
  the page, and lists the loader's warnings. The sample's floor is
  procedural brick with base colour, normal and packed
  occlusion/roughness/metal textures.
  Models placed in `examples/gltf/models/` (git-ignored) open with
  `?url=./models/...`. The loader was checked against 12 Khronos sample
  models, including Sponza (69 textures), DamagedHelmet (all five map types) and a
  1-million-triangle scene.

- Docker setup that builds the example gallery and serves it as static files
  (live at experiments.isaacmartin.dev/helios-engine), and a `package-lock.json`.
- **Temporal reprojection.** Moving the camera no longer throws away the
  accumulated image. Each pixel's primary hit is projected into the previous
  view, and history is resampled from neighbours whose G-buffer matches (same
  material, normal and plane). Only newly revealed areas start fresh. With a
  static camera, accumulation is still an exact running average, so converged
  images are unchanged. Settings: `temporalReprojection`, `temporalMaxHistory`
  (history cap, in samples, while moving).
- **Spatial denoiser.** An SVGF-style edge-avoiding à-trous wavelet filter (up
  to 5 iterations) that works on albedo-demodulated radiance. It is guided by
  normals, plane distance, material and a per-pixel variance estimate taken from
  temporal luminance moments (or spatially for new pixels). The filter fades out
  on its own as samples accumulate, and it holds back on mirror-like metal and
  smooth glass. Settings: `denoiseIterations` (0 = off), `denoiseStrength`.
- The path tracer writes a primary-hit G-buffer (position, depth, normal,
  material, albedo, filter scale) from an un-jittered pixel-centre ray.
- Example panel: temporal reprojection toggle, plus sliders for denoiser
  iterations, denoiser strength and history while moving.
- **Dispersion.** `Material.dispersion` (20 / Abbe number, the
  `KHR_materials_dispersion` model): the IOR depends on wavelength, so glass
  splits white light into rainbow fringes and caustics. Paths stay RGB until
  they first refract through dispersive glass, then pick a single wavelength
  (CIE 1931 analytic fit, with weights normalised so that white averages to
  white).
- **Light-traced caustics.** Each frame, photons are shot from the sun and from
  emissive triangles through glass, and every glass-then-diffuse hit is
  splatted straight onto the image. Sun photons are aimed only at the bounding
  spheres of transmissive meshes. Camera paths skip exactly the paths this
  covers, so nothing is double counted, and the brightness matches brute-force
  path tracing (verified to within 0.15% for both the sun and area lights).
  Setting: `causticPhotons` (0 = off).
- Example panel: an ⓘ button next to every control explains what it does
  (click to expand, or hover for a tooltip). The examples can add their own
  controls (`controls` option); both examples gain a glass dispersion slider,
  the Cornell box an IOR slider and the Materials example a sun elevation slider.
- **Physically based atmosphere** (`Atmosphere`, `Environment.atmosphere`):
  Rayleigh and Mie scattering plus ozone absorption, after Hillaire 2020.
  Transmittance and multiple-scattering lookup tables are built on the GPU
  when the atmosphere changes. A sky-view table is rebuilt whenever the sun
  moves and is read by every ray that escapes the scene. The sun dims,
  turns orange and red near the horizon and fades out as it sets. Twilight
  comes from the same model. Parameters: `turbidity` (haze), `altitude`,
  `groundAlbedo`, plus every scattering coefficient. `Environment.nightSky`
  adds a faint starlight floor.
- **Time of day**: `sunPosition(hours, { latitude, dayOfYear, northAzimuth })`
  and `Environment.setTimeOfDay()` place the sun on its real path through the
  day.
- **Auto exposure** (`Camera.autoExposure`): meters the sun and sky like an
  incident-light meter and adapts smoothly. `Camera.exposure` becomes
  compensation on top, and `RenderStats.autoExposureEV` reports the chosen
  value. Brightening is capped at +4.5 EV, so nights stay dark.
- `Renderer.environmentIlluminance(env)` returns the metered sun + sky light.
- **Pause the sun**: the day-cycle examples have a *Sun* Pause/Resume button
  and a **P** shortcut. Pausing keeps the chosen day length. While paused the
  image converges, and *Time of day* still sets the sun by hand. *Day length*
  now starts at 10 s (0 used to mean paused). The `dayCycle` option accepts
  `paused: true` to start with the sun stopped.
- **`FlyControls`**: keyboard fly camera. W/S move forward and back along the
  view, A/D strafe, Q/E move down and up, the arrow keys turn and tilt, and
  Shift moves 3× faster. It moves the orbit target along with the camera, so
  it combines with `OrbitControls`. Keys are ignored while a form control has
  focus. Call `update(dt)` every frame. All examples have it, and clicking
  the view returns keyboard focus to it.
- **Anti-aliasing setting** (`antialiasing`, in pixels, default 1). Samples
  are spread over a tent filter instead of a 1-pixel box, so edges come out
  smoother. 0 turns it off. There's a new *Anti-aliasing* slider in the
  examples.
- **Light sampling on rough glass.** Glass with roughness ≥ 0.08 now
  evaluates its BSDF (Walter et al. 2007), so it samples the sun and lights
  directly and is MIS weighted like opaque surfaces. Before, sunlight reached
  rough glass only through paths that hit the sun by chance, which produced
  bright coloured fireflies (very visible on Ultra, which had no firefly
  clamp). Converged brightness is unchanged (checked to 0.1% at 19k spp).
- **See-through reprojection for glass and mirrors** (primary surface
  replacement). For smooth glass and mirrors (roughness ≤ 0.15) the G-buffer
  follows the dominant refraction or reflection path to the first surface that
  isn't smooth glass or a mirror, and stores it at its virtual position along
  the unfolded camera ray. Temporal reprojection and the denoiser now track
  what is seen *through* the glass instead of gluing it to the glass surface,
  so moving the camera no longer makes glass look like painted paper. Flat
  mirrors are exact. For curved glass, history is clipped to the current
  frame's luminance range while anything moves (variance clipping).
- New example **Sky & time of day**: a colonnade looking towards the sunset,
  with a 5-minute day, haze and sun-size sliders.
- Example panel: a `dayCycle` option adds *Time of day* and *Day length*
  sliders and an *Auto exposure* toggle. The Materials example now runs a
  5-minute day instead of using a fixed sun elevation slider.
- **Volumetric clouds** (`Environment.clouds = new Clouds()`, needs the
  atmosphere). A layer of cumulus, ray marched through a tileable 3D
  Perlin-Worley noise texture that is generated on the GPU at start-up. The
  clouds are lit by the sun and the sky, with multiple-scattering
  approximation, forward scattering (silver linings) and aerial perspective
  (distant clouds fade into the haze). They follow the time of day (white at
  noon, pink at sunset, dark at night).
  - They cast soft shadows that move across the scene, dim the sky light and
    the auto exposure, and show in reflections and through glass.
  - Camera rays (also via mirrors and glass) march the clouds per pixel for
    sharp detail. All other rays read a 512×128 cloud panorama.
  - Settings: `coverage`, `density`, `altitude`, `thickness`, `scale`,
    `detail`, `forwardScattering`, `wind` (m/s), and `advance(seconds)` to
    animate them. New render setting `cloudSteps`: 32 / 48 / 64 / 96 from
    Low to Ultra.
- **Height fog** (`Environment.fog = new Fog()`). A path-traced
  participating medium, so sunlight and lamps cast light shafts through it
  and it glows around lights.
  - Density falls off exponentially with height (`density`, `heightFalloff`,
    `baseHeight`). Free-flight distances and transmittance have closed
    forms, so there is no ray marching. Also: `color` (albedo), `anisotropy`
    (Henyey-Greenstein), and optional `bounds` (a box, e.g. a room).
  - Low noise: on every ray segment, in-scattered light is estimated at a
    sampled point, not only on paths that happen to scatter. Lamps use
    equiangular sampling, which removes the 1/distance² noise next to them.
  - Shadow rays, sun photons and caustic splats are attenuated by the fog.
    Cloud shadows reach into the fog too.
- `Environment.metersPerUnit` (default 1) places the scene under the clouds
  at the right scale.
- **Sky** example → **Sky, clouds & time of day**: drifting clouds, plus
  sliders for cloud cover, density, base altitude, wind and fog. The
  **Cornell box** example has *Fog density* and *Fog anisotropy* sliders.
- **Bloom** (`Camera.bloom`, default 0.04). The glow a real lens spreads
  around very bright light. It is energy conserving and has no threshold: the
  exposed image is downsampled into up to 7 ever-blurrier levels (13-tap
  filter, with Karis averaging on the first level against fireflies), summed
  back up with a tent filter, and this fraction of the image is replaced by the
  result. Only light far brighter than its surroundings (the sun, lamps,
  glints) shows a visible halo.
- **God rays** (`Camera.godRays`, default 0 = off; `Camera.godRayLength`).
  Screen-space crepuscular rays: sky and clouds well brighter than average
  near the sun are blurred radially towards it, at half resolution. The blur
  is a zoom about the sun, sampled evenly in log scale over two cascaded 32-tap
  passes, so the passes join seamlessly (no noise, no stamped copies) and the
  rays reach the edges of the screen. Gaps in clouds, columns and leaves throw
  streaks across the image. `godRayLength` (default 1) shortens them. The effect fades out as the sun leaves the screen
  or sets. It is cheap compared with fog, whose light shafts are physically
  traced and also work for lamps and off-screen suns.
- The bloom and god-ray passes added no measurable frame time in tests (an
  RTX 4090 at 1100×626, High). They run on the presented image only, so
  changing them never restarts accumulation.
- Examples: the **Sky** example has *God rays* (on, 0.8) and *Bloom* sliders.
  The **Cornell box** has a *Bloom* slider.
- **Blue-noise sampling** (`RenderSettings.blueNoise`, on in every preset).
  The first random numbers of each camera path come from a tileable 64×64
  blue-noise texture instead of white noise. They drive pixel jitter, the
  lens, the light choice and the point on the light, and the BSDF directions
  of the first bounces. Neighbouring pixels then get evenly spread values, so
  the noise of each frame is finer grained, looks smoother and denoises
  better. Each sample shifts the texture by a fresh random offset, so the
  result stays unbiased and converges to the same image.
  - 2D samples take one blue-noise value and place it on the unit square
    along a Hilbert curve. Two separate masks, one per axis, would spread each
    coordinate but not the points. Picking a light and a point on it shares
    one 2D sample.
  - Measured on the Cornell box (direct light, one frame): error after a 3×3
    blur 29% lower, after 7×7 40% lower. With the denoiser, error is 12–25%
    lower after 4–16 frames. Scenes lit mostly by multiple bounces (Sponza's
    interior) gain less, since blue noise only covers the first decisions of
    each path. No measurable frame-time cost.
  - The texture is made at start-up by void-and-cluster (about 90 ms) and
    never changes. Examples: a *Blue noise* checkbox, to compare.
- **Raster primary visibility** (`RenderSettings.primaryVisibility`,
  `'raster'` by default, or `'traced'`): the first step towards the hybrid
  renderer. A raster pass draws the scene into a visibility buffer (the
  triangle each pixel sees), pulling vertices straight from the path
  tracer's triangle buffer, and the G-buffer and each pixel's first sample
  start from those hits instead of traversing the BVH. The image is the same
  (difference from traced primary rays below the noise between two traced
  runs). Saves about 1.4 ms per frame in Sponza on High (13% of the path
  tracer's time at 1 sample per pixel, minus 0.5–1 ms for the raster pass).
  - Anti-aliasing of the first sample now uses one sub-pixel point per frame
    for the whole image (a tent-shaped Halton sequence, as in TAA) rather than
    one per pixel, so the raster view can be drawn through it. It converges to
    the same image. Depth of field still traces its lens samples.
  - Examples: a *Raster primary* checkbox.
- **Irradiance probes** (`RenderSettings.giProbes`, `probeRays`): the second
  step towards the hybrid renderer. A grid of probes over the scene traces a
  few rays each per frame and remembers the bounce light around it
  (DDGI-style: octahedral irradiance and visibility atlases, so light does not
  leak through walls). Paths that reach `maxBounces` take their remaining
  light from the probes instead of going dark, and with probes on, glass and
  smooth mirrors no longer use up bounces. Examples: a *GI probes* slider.
  - The probe grid covers where the triangles are, so a huge ground plane
    does not spread the probes out.
  - Probes adapt to lighting changes over about 30 frames.
- **Raster lighting** (`RenderSettings.shading: 'raster'`, on in Low;
  `shadowMapSize`): lights the scene like a game engine, for slower GPUs. Sun
  shadows come from cascaded shadow maps (3 cascades, stable as the camera
  moves), bounce light from the irradiance probes with screen-space ambient
  occlusion, and glass shows the image behind it, displaced along the
  refracted ray and blurred by roughness (screen-space refraction). The
  refracted ray is traced through the glass's back face to the surface it
  really reaches, so spheres invert like lenses and objects behind glass
  stay solid; that surface's light comes from the opaque image, or is lit
  directly when it is hidden or off screen. Only
  the probes, clouds, fog, smooth mirrors, lamp shadows and caustic photons
  trace rays. Examples: a *Raster lighting* checkbox.
  - Sponza, same resolution: error against a converged reference 0.236
    (path-traced Low 0.221) at 24% less GPU time.
  - Glass keeps only 3 frames of history, tightly clipped, while anything
    moves. Its screen-space image moves with no surface, so longer history
    showed as a second, offset copy of what is behind the glass (glass error
    while orbiting: 0.108 → 0.053, the noise of 2–4 frames).
  - Limits: glass blocks the sun fully in the shadow map (caustic photons add
    the focused light back, but sunlight through large windows is lost);
    rough reflections are soft (probes).
- **Moving objects** (`Mesh.dynamic`): dynamic meshes get their own BVH in
  object space, built once per geometry, and rays test them one by one after
  the static BVH. Moving one rewrites only its own triangles and an instance
  record; nothing is rebuilt. A static mesh that moves after the first frame
  becomes dynamic by itself (one rebuild); set `dynamic = true` up front to
  skip that. Fine for tens of moving objects (many would want a top-level BVH).
  - Motion vectors: the G-buffer now holds where each surface point was last
    frame (a fourth vec4 per pixel), so the temporal pass reprojects moving
    objects along their own motion, even with the camera still. Pixels they
    leave are checked like disocclusions (no trails), and the scene counts as
    changed lighting (moving shadows). Moving glass and mirrors keep only a
    few frames of history, tightly clipped, since what they show does not
    move with them, and reproject it by their own surface's motion (which
    carries their outline and, near enough, their reflection; going through
    the reflected point, as for still mirrors, smeared their reflection and
    rims). Smooth ones are still denoised as the surface they reflect or
    refract, so their reflections stay clean while they move.
  - `Scene.update(compiled)` rebakes moved dynamic meshes; the renderer calls
    it every frame and uploads only what moved.
  - Measured in the new example: rendering identical to the same meshes
    static (0.78% vs 0.77% between two static runs); build 2 ms instead of
    27 ms; no extra CPU time per frame while moving; with history, moving
    pixels are as clean as or cleaner than single frames (glass 0.061 vs
    0.066, mirror 0.035 vs 0.045, lamp 0.052 vs 0.174).
  - Example: **Moving objects** (orbiting plastic, gold and glass balls, a
    spinning mirror cube and a swinging lamp; speed slider).
- **Automatic quality** (`quality: 'auto'`, `engine.setQuality('auto')`,
  `autoQuality: { targetFps, maxPreset, minPreset }`): the engine starts from
  a guess for the device (Low on phones and software adapters, Medium
  otherwise), measures GPU time per frame and settles on the highest preset
  that holds the target frame rate (60 fps by default; Ultra only if
  `maxPreset` allows). Afterwards it steps down only if frames stay well over
  budget, and recalibrates for a new scene or window size.
  `engine.quality`, `engine.activePreset`, `engine.autoQuality` and
  `engine.onQualityChange(cb)` report what it chose; `RenderStats.gpuTimings`
  counts GPU timing readings. Examples: *Auto (High)* in the quality menu.
  On an RTX-class GPU the Cornell box and Sponza settle on High in about a
  second; with a 240 fps target Sponza drops to Low without bouncing back.
- **GPU timings per pass**: `RenderStats.gpuPassMs` (milliseconds per pass
  label, from timestamp queries) and `gpuFrameMs`, when the device supports
  `timestamp-query`. The examples show the GPU time and the costliest passes.

### Changed

- Examples: a *Hide* button (or the H key) collapses the settings panel to a
  small *Settings* button for an unobstructed view; the choice is remembered
  across examples. Long stats lines wrap instead of running past the panel.

- **`Engine.create` defaults to `quality: 'auto'`** (was `'high'`). Pass a
  preset to keep a fixed one. The examples start on Auto too.

- **Low uses raster lighting** (see Added) instead of path tracing one bounce.

- **Lens flare comes only from light sources seen directly**: the sun, the
  sky and emissive surfaces the camera sees, not their reflections in mirrors
  or through glass. The path tracer writes that light into its own buffer
  (`directLight`, pre-exposure, rgba32float) and the flare is built from it.
  Sun glints on chrome and glass no longer set off flashy ghosts (flare
  energy in the Materials example: 0.073 → 0); looking at the sun flares as
  before (87% of the old energy, the rest came from bright reflections).

- **Quality presets use the probes (BREAKING for the look of Low/Medium/High).**
  Low traces 1 bounce + 2048 probes, Medium 2 bounces + 4096, High 4 bounces
  + 4096; Ultra stays pure path tracing. In Sponza the error against a
  converged reference is unchanged at every preset, and Low's tracing is 27%
  cheaper (Medium 11%). Interiors on Low are now lit by bounce light rather
  than by the short paths running out.
- The light tracer follows photons through at least 6 vertices whatever
  `maxBounces` is, so Low keeps its caustics.

- **Auto exposure meters the image**, like a camera or the eye, instead of
  only the incident sun and sky light. A luminance histogram of the rendered
  frame (centre weighted, between the 40th and 95th percentile, so deep
  shadows and the sun or sky do not dominate) sets the exposure. With a sun
  or sky, exposure adapts 75% of the way from the daylight exposure, so
  interiors brighten but still read as darker than outdoors: Sponza's
  arcades no longer need +4 EV by hand. Sunlit outdoor scenes keep their
  exposure (within ±0.2 EV), and night is unchanged. Adapts faster to
  brighter scenes than to darker ones.
- **The sun is as bright as the real one.** `fireflyClamp` now caps only
  light that has bounced off a rough surface (where fireflies come from).
  The sun seen directly, its reflections in mirrors and glass, and its
  highlights on glossy surfaces keep their full brightness, so they bloom
  and flare as in a photograph. Before, every sample was capped, which cut
  the visible sun and its glints to 1/64–1/640 of their real brightness.
- `Environment.sunAngularRadius` defaults to the real sun's 0.267°
  (0.004654 rad) instead of 1.15°. Shadow edges are about 4× sharper and the
  disk is smaller and brighter; the light it casts is unchanged. Set it
  higher for softer shadows.
- Lens flare is proportional to the energy of its light (brightness ×
  area) instead of being clamped per pixel, which made a one-pixel glint on a
  mirror flare almost as much as the sun. It is also steadied over a few
  frames (a three-frame minimum of its source, then a short running
  average), so the sun's tiny images in curved glass and chrome, which
  sampling catches in some frames and not others, no longer make it flicker.
  Frame-to-frame change in the sky example: 25% before, 1% now.
- Triangles take 112 bytes on the GPU instead of 96, to hold texture
  coordinates. Materials take 112 bytes instead of 48.
- Scenes whose GPU data exceeds 64 MB (roughly 600k triangles) upload in the
  background in 32 MB pieces; the previous scene keeps rendering until the new
  one has arrived. Smaller scenes still upload at once.
- Bloom is on by default (`Camera.bloom = 0.04`), so bright lights and the
  sun now have a soft glow. Set `camera.bloom = 0` for the previous look.
- The frame is now *path trace → temporal → denoise → present*. Per-pixel
  buffers live in a new internal `FrameBuffers` object, and accumulation moved
  out of the path tracing shader.
- `RenderStats.samples` now counts samples since the camera last moved or the
  scene last changed. `frames` counts all traced frames.
- `Renderer.readPixels()` returns the displayed (denoised) linear HDR image.
- Quality presets set the new temporal, denoiser and caustic photon options;
  all of them have the denoiser and caustics on.
- The denoiser's edge-stopping now compares per-channel colour as well as
  luminance, so hue boundaries such as dispersion fringes are preserved.
- Materials example: the plinth is now light stone, so caustics are visible
  (on the old near-black plinth they were physically dim).
- `CompiledScene` gains `lightPower`, `casters` and `casterCount`.
- `Environment.daylight()` now uses the physical atmosphere with a white sun
  (`sunIntensity` 8, measured above the atmosphere). The old gradient look is
  available as `Environment.gradient()`.
- Environment changes, such as the sun moving, no longer restart
  accumulation. History is kept and capped like it is during camera motion
  (`temporalMaxHistory`), so animated lighting stays smooth.
- Sun caustic photons start just in front of the glass objects instead of at
  the edge of the scene's bounding sphere, with a shadow ray back towards the
  sun. Scenes with large ground planes no longer waste most sun photons.
- Dispersion samples wavelengths in proportion to their luminance (inverse-CDF
  table) and walks a per-pixel golden-ratio sequence through the spectrum.
  Dispersive glass now adds colour noise but almost no brightness noise
  (luminance std-dev 1.06 → 0.10 per sample), and converges faster.
- The denoiser compares luminance only for pixels seen through refracting
  glass, so dispersion's colour noise is smoothed while the camera moves.
  Colour fringes sharpen again as the image converges.
- **Ultra preset** now uses firefly clamp 100 (was off), 5 denoiser
  iterations and denoiser strength 4 (was 4 and 3), so it looks at least as
  clean as High. For unbiased reference renders, set `fireflyClamp = 0`.
- Rough-glass sampling weights use the exact height-correlated G2/G1 ratio
  (was G1 of the outgoing direction), consistent with the evaluated BSDF.
- `FrameUniforms.pad0` is now `filterRadius`.
- All per-pixel frame buffers have `COPY_SRC` usage, so any stage can be read
  back for debugging and tests.
- `FrameUniforms` gains a row (`nightSky`, `skyModel`); the path tracer binds
  the sky-view table at binding 9.
- New `Volumes` uniform block (`render/volumeUniforms.ts`; clouds and fog).
  The path tracer binds it at binding 10, with the cloud noise texture and
  its sampler at 11 and 12. The sky-view buffer also holds the cloud
  panorama, after the sky table. The sky irradiance integration moved to
  `shaders/volumes.wgsl.ts` and now also returns the clear-sky value and the
  sunlight let through the clouds.
- The denoiser now also smooths sky pixels, against other sky pixels only and
  by luminance. Fog and the cloud march make the sky noisy, and the temporal
  pass now gives sky pixels a variance estimate.

### Fixed

- Raster lighting: a low sun no longer darkens whole areas of flat ground
  (shadow acne; the normal offset now grows with the sun's grazing angle),
  and shadow edges are softer (12 taps over ~5 texels instead of 8 over ~3),
  hiding the texel steps a low sun stretches across the ground.
- Probe lookups past the probe grid's edge, where every nearby probe sits
  inside a wall or under the ground, fall back to the sky's light instead of
  black.

- **Bloom no longer lingers after the sun goes behind an edge.** Pixels next
  to the sun get a few anti-aliasing samples of the sun disk itself, which is
  thousands of times brighter than the surface. When the camera moved and the
  sun went behind a column, that stale sunlight stayed in the surface's
  history and faded over hundreds of frames (longer, the brighter the sun),
  glowing through the bloom. The history clamp now bounds how far a pixel's
  own noise statistics may widen it, so the stale sunlight is cut within the
  move. Measured in Sponza: the brightest stale pixel was 2,000× too bright
  after 240 frames; it is now exact by the end of the move. Ghosting and
  brightness while moving are unchanged.

- **Indirect light no longer starts dark.** After the image restarted, the
  denoiser rejected the rare bright samples that carry most bounce light (as
  in Sponza's arcades) as if they were edges, so the image began about 30%
  too dark and took ~30 frames to brighten. Pixels with short history now get
  a more tolerant noise estimate (the 5×5 neighbourhood's, up to 16 frames,
  plus a boost that fades with history): 91% of the converged brightness on
  the first frame, 95% by the fourth.
- **Indirect light no longer dims while moving.** The temporal history clamp
  measured noise from only 3×3 pixels of the current frame, which made it
  pull correct history down by ~14% while the camera or sun moved, then
  recover slowly. Its brightness range now also uses each pixel's long-run
  spread (in part, so shadows still do not trail): within 5% while moving.
  Ghosting of moving shadows and highlights is unchanged.
- Scenes of about a million triangles or more lost the GPU device ("Out of
  memory") in Firefox, because a few hundred MB were in flight to the GPU at
  once. They now upload in pieces (see Changed).
- `npm run typecheck` and the library's type build pass again with current TypeScript:
  GPU upload arrays are typed `Float32Array<ArrayBuffer>`, and the tests have their
  own `tsconfig.json` with Node's types.
- The sky irradiance readback, used for auto exposure and to light the
  clouds, could stay stale. A sky change made while a readback was in
  flight was never fetched, so a single jump in time (e.g. to night) kept
  the old value. Changes in the sky pass now also count as lighting changes
  for temporal history.

- **Streaks behind bright things while moving**, such as the Cornell box
  light or the sun disk. Bright HDR history took over 100 frames to fade.
  While the camera or lighting moves, every pixel's history luminance is now
  clipped to the current 3×3 neighbourhood (TAA-style variance clipping;
  this was previously only done behind glass). History that had to be
  corrected is also shortened in proportion, so pixels whose content changed
  catch up within a frame or two.
- **Shading lagging behind on spheres while orbiting**: the same fix.
  Reprojected history picked up from slightly wrong places (contact shadows,
  neighbouring curvature) no longer persists for the full history length.
- **Black flicker on the rims of mirror and glass spheres while moving.** The
  surface seen in a reflection changes from frame to frame at a rim, and
  each change reset the history to a raw 2-sample estimate. Seen-through
  pixels now match history and denoiser neighbours by glass/mirror object,
  and the clip falls back to the whole 3×3 neighbourhood when few
  neighbours share the material.
- **Comet tails behind objects reflected in curved mirrors while panning**,
  such as a red sphere reflected in a chrome ball. Two causes, both fixed:
  - Reprojection placed reflections at their full distance behind the
    mirror, which is only right for flat mirrors. Curved mirrors now estimate
    their curvature from the triangle's vertex normals and place the image
    with the mirror equation. A convex mirror's image sits just behind its
    surface, which is why it moves almost with the sphere.
  - History clipping compared only luminance, so a red reflection replaced
    by blue-grey sky of similar brightness was kept. Clipping now works in
    YCoCg (luma + chroma). Pixels seen through dispersive glass still clip
    luma only, because single-wavelength samples would bias the hue.
- **The refracted image in glass flickered and crawled while moving.** No
  simple motion is right for a view through a glass ball, because it flips
  the image. The "virtual position" behind the glass jumped around from pixel
  to pixel. Glass seen directly now reprojects and denoises using the glass
  surface itself, while its material id still names the surface seen. The
  colour clip (which did not exist when this produced the old "paper" look)
  replaces whatever the view has changed to. Mid-motion error against a
  converged reference is the lowest of all versions tried, and column edges
  in the refracted image stay put from frame to frame.
- **Glass balls reflected in a mirror turned into flat, milky discs while
  moving.** Pixels that go mirror, then glass, were tagged with the mirror as
  their object. The denoiser then blended them with the whole mirror
  reflection, sky included. They are now described by the glass ball as the
  camera sees it in the mirror (its mirrored position and normal, grouped by
  that glass object), the same way directly seen glass is. Error against a
  converged reference on those reflections halved.
- **A faint star/X pattern in the middle of mirror spheres while moving.** The
  curved-mirror image distance faded towards grazing rims linearly in
  distance, so reflected sky jumped from the focal point to "far" within a
  few pixels of the centre. The blend is now in 1/distance, which on-screen
  motion is proportional to.
- **Glass and its reflections flickered while the camera moved.**
  - Behind glass, each sample carries a single wavelength, so neighbourhoods
    are very noisy. The history clip kept nudging the history, and each nudge
    shortened it, so the refracted image never averaged and "boiled". Views
    via glass now use a wider clip box (2.5σ instead of 1.5σ), and only large
    corrections shorten their history.
  - The curved-mirror image placement is paraxial, so it fades to flat-mirror
    placement at grazing angles, where it was making mirror rims flicker.
  - The denoiser's plane test is relaxed for anything seen in a mirror or
    through glass, because those virtual positions are not exactly planar.
  - Anything seen via glass (refracted, or reflected off its surface) is
    denoised by glass object.
  - Measured as frame-to-frame second differences while panning: flicker
    fell 12% on the glass ball and 15% on the chrome ball, and the
    mirror-reflection comet tail stays fixed.
- **Reflections smeared and lost detail while the camera moved** (a
  regression in this release). The denoiser had been allowed to blend all
  pixels on the same mirror or glass object, which blurred across the edges
  of reflected objects. The denoiser again needs an exact match of the
  surface seen; only the temporal history matches by object.
- Reflections and refractions that interpolated shading normals bent to the
  wrong side of the actual triangle at grazing angles are now mirrored back
  across it, instead of getting trapped inside the mesh.
- Edges against the sky were jagged and speckled. Sky pixels never
  accumulated history, so a sky pixel whose samples partly hit an object
  flickered between the two instead of averaging. Sky pixels now accumulate,
  reprojected by direction while the camera moves.
- Vertical orbit direction in `OrbitControls` was inverted.
- Caustics from small lights (such as the sun) were very dim: camera paths
  rarely find them, and the firefly clamp cut back the few they did find.
  Light-traced caustics fix this.

## [0.1.0] - 2026-12-20

First public foundation: a progressive WebGPU path tracer with the module
layout the hybrid pipeline will grow into.

### Added

- **Core**: `Engine` facade (render loop, per-frame callbacks, fps stats) and
  `GPUContext` (adapter/device setup, requests the adapter's max buffer limits,
  optional `timestamp-query`, clear `WebGPUUnsupportedError` messages).
- **Scene**: `Scene`, `Mesh` (position/rotation/scale), `Geometry` (indexed
  triangles with generated smooth normals), `createBox` / `createPlane` /
  `createSphere`, and a thin-lens `Camera` (FOV, aperture, focus distance, exposure).
- **Materials**: glTF-style metallic/roughness PBR with transmission, IOR and
  emission (`Material`).
- **Lighting**: emissive triangles as area lights (power-proportional sampling),
  a procedural sky gradient and an importance-sampled sun disk with an adjustable
  angular radius (`Environment.daylight()` / `Environment.black()`).
- **Acceleration**: CPU binned-SAH BVH (16 bins), flattened for GPU traversal with
  nearest-child-first ordering.
- **Path tracer** (WGSL compute): GGX microfacet specular with visible-normal
  sampling, Lambert diffuse, rough dielectric refraction with exact Fresnel,
  next-event estimation with multiple importance sampling (power heuristic),
  Russian roulette, thin-lens depth of field, optional firefly clamp.
- **Progressive accumulation** that restarts automatically when the camera,
  environment, materials, geometry or quality settings change, and stops at a
  configurable sample cap to save power once converged.
- **Present pass**: bilinear upscaling from the internal resolution, exposure,
  ACES (Hill fit) / Reinhard / clamp tonemapping, sRGB encoding and dithering.
- **Quality presets** `low` / `medium` / `high` / `ultra` covering resolution
  scale, samples per frame, bounce count, Russian roulette depth, sample cap,
  firefly clamp and device-pixel-ratio cap. Every setting can also be changed
  on its own at runtime.
- `Renderer.readPixels()` to read back the linear HDR image (for tests,
  screenshots and baking).
- `OrbitControls` (orbit, pan, dolly; pointer and wheel).
- **Examples**: gallery page, *Cornell box*, *Materials* (roughness sweep for
  plastic, metal and glass), shared settings/stats panel.
- **Tooling**: npm workspaces, Vite dev server and library build, strict
  TypeScript (`erasableSyntaxOnly`), a zero-dependency dev server
  (`scripts/serve.mjs`), Node test runner tests for the BVH, lights and math,
  and `scripts/release.mjs` for versioning.
- **Docs**: README, `docs/ARCHITECTURE.md`, `docs/ROADMAP.md`, this changelog.

[Unreleased]: https://github.com/imartin-esc/Helios-Engine/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/imartin-esc/Helios-Engine/releases/tag/v0.1.0
