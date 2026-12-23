export type Tonemap = 'none' | 'aces' | 'reinhard';
export type PrimaryVisibility = 'raster' | 'traced';
export type Shading = 'path' | 'raster';
export type QualityPreset = 'low' | 'medium' | 'high' | 'ultra';

export interface RenderSettings {
  /** Internal render resolution relative to the canvas (0.25 – 2). Biggest single performance lever. */
  resolutionScale: number;
  /** Path samples per pixel traced each frame. */
  samplesPerPixel: number;
  /** Maximum path length (number of surface interactions). */
  maxBounces: number;
  /** Bounce index after which Russian roulette may terminate paths. */
  russianRouletteDepth: number;
  /** Stop accumulating after this many samples per pixel (0 = never stop). Saves power once converged. */
  maxSamples: number;
  /**
   * Suppress fireflies (0 = off): caps the radiance a path brings back after
   * it has bounced off a rough surface. Light seen directly or via mirrors and
   * glass, and direct light on the first surface, are never clamped, so the
   * sun and its glints keep their real brightness. Slightly biased, much
   * faster convergence.
   */
  fireflyClamp: number;
  tonemap: Tonemap;
  /**
   * Anti-aliasing filter radius in pixels (tent filter). Samples are spread over
   * this footprint and averaged over frames. 0 = off (jagged edges), 0.5 ≈ the
   * classic box filter, 1 = smooth (default), larger = softer.
   */
  antialiasing: number;
  /**
   * Reproject accumulated history when the camera moves instead of restarting
   * from black. Disoccluded areas still start fresh.
   */
  temporalReprojection: boolean;
  /** Max history (in samples) carried while the camera moves. Higher = smoother but more lag on lighting changes. */
  temporalMaxHistory: number;
  /** À-trous denoiser iterations, 0–5 (0 = off). Each doubles the filter footprint. */
  denoiseIterations: number;
  /** Denoiser luminance tolerance in standard deviations. Higher = smoother, may blur detail. */
  denoiseStrength: number;
  /**
   * Photons traced from the lights per frame for caustics (light focused through
   * glass onto diffuse surfaces). 0 = off: caustics then come only from camera
   * paths, which is very noisy for small lights such as the sun.
   */
  causticPhotons: number;
  /**
   * Ray-march steps through the cloud layer per pixel and frame, for camera
   * rays that see the sky (shared between the pixel's samples). More =
   * smoother, sharper clouds; the cost scales with the visible sky.
   */
  cloudSteps: number;
  /**
   * Largest texture size in texels. All of a scene's textures share one size
   * (the largest image, rounded to a power of two, capped here), so this
   * bounds texture memory: about 5.6 MB per texture at 1024, 22 MB at 2048.
   */
  maxTextureSize: number;
  /**
   * Draw the first random numbers of each path (pixel jitter, lens, light and
   * BSDF choices at the first bounces) from blue noise instead of white
   * noise. Same average, but the error is spread evenly across neighbouring
   * pixels, so it looks finer and the denoiser removes it much better.
   */
  blueNoise: boolean;
  /**
   * How camera rays find the surface they see first. 'raster' draws the
   * scene with the GPU's rasteriser (a visibility buffer) and starts paths
   * there, saving a BVH traversal per pixel for the G-buffer and one for the
   * first sample. 'traced' traces those rays too (the reference). Both give
   * the same image; depth of field always traces its lens samples.
   */
  primaryVisibility: PrimaryVisibility;
  /**
   * Irradiance probes (0 = off): at most this many probes on a grid over the
   * scene, each tracing `probeRays` rays per frame and remembering the bounce
   * light it sees. Paths that reach `maxBounces` take their remaining light
   * from the probes instead of going dark, and smooth mirrors and glass stop
   * counting as bounces, so a path can stop after one or two bounces and
   * interiors still get their bounce light. Cheaper, smoother, slightly biased
   * (probes blur and can leak at thin walls).
   */
  giProbes: number;
  /** Rays each probe traces per frame (16–256). More = less flicker, slower. */
  probeRays: number;
  /**
   * How surfaces are lit. 'path': path traced (with probes ending long paths
   * when giProbes > 0). 'raster': raster lighting for slow GPUs. The sun casts
   * shadows through cascaded shadow maps, bounce light comes from the probes
   * (always on in this mode) with screen-space ambient occlusion, glass shows
   * the image behind it displaced and blurred (screen-space refraction), and
   * only mirrors, lamps' shadows, the probes, clouds and fog trace rays.
   * Faster, less exact: no caustics through anything but the photon splats,
   * glass refraction is approximate, and bounce light is soft.
   */
  shading: Shading;
  /** Shadow-map size per cascade (raster shading), in texels. */
  shadowMapSize: number;
  /** Cap on device pixel ratio when sizing the canvas backing store. */
  maxPixelRatio: number;
}

export const QUALITY_PRESETS: Record<QualityPreset, RenderSettings> = {
  low: {
    resolutionScale: 0.5,
    samplesPerPixel: 1,
    maxBounces: 1,
    russianRouletteDepth: 2,
    maxSamples: 256,
    fireflyClamp: 10,
    tonemap: 'aces',
    antialiasing: 1,
    temporalReprojection: true,
    temporalMaxHistory: 24,
    denoiseIterations: 5,
    denoiseStrength: 5,
    causticPhotons: 65536,
    cloudSteps: 32,
    maxTextureSize: 512,
    blueNoise: true,
    primaryVisibility: 'raster',
    giProbes: 2048,
    probeRays: 64,
    shading: 'raster',
    shadowMapSize: 1024,
    maxPixelRatio: 1,
  },
  medium: {
    resolutionScale: 0.75,
    samplesPerPixel: 1,
    maxBounces: 2,
    russianRouletteDepth: 3,
    maxSamples: 1024,
    fireflyClamp: 20,
    tonemap: 'aces',
    antialiasing: 1,
    temporalReprojection: true,
    temporalMaxHistory: 32,
    denoiseIterations: 5,
    denoiseStrength: 4,
    causticPhotons: 131072,
    cloudSteps: 48,
    maxTextureSize: 1024,
    blueNoise: true,
    primaryVisibility: 'raster',
    giProbes: 4096,
    probeRays: 64,
    shading: 'path',
    shadowMapSize: 2048,
    maxPixelRatio: 1,
  },
  high: {
    resolutionScale: 1,
    samplesPerPixel: 2,
    maxBounces: 4,
    russianRouletteDepth: 3,
    maxSamples: 4096,
    fireflyClamp: 50,
    tonemap: 'aces',
    antialiasing: 1,
    temporalReprojection: true,
    temporalMaxHistory: 48,
    denoiseIterations: 5,
    denoiseStrength: 4,
    causticPhotons: 262144,
    cloudSteps: 64,
    maxTextureSize: 1024,
    blueNoise: true,
    primaryVisibility: 'raster',
    giProbes: 4096,
    probeRays: 128,
    shading: 'path',
    shadowMapSize: 2048,
    maxPixelRatio: 1.5,
  },
  ultra: {
    resolutionScale: 1,
    samplesPerPixel: 4,
    maxBounces: 10,
    russianRouletteDepth: 4,
    maxSamples: 0,
    // Not 0: an unclamped path tracer needs far more samples than real time allows.
    // Set fireflyClamp = 0 yourself for unbiased reference renders.
    fireflyClamp: 100,
    tonemap: 'aces',
    antialiasing: 1,
    temporalReprojection: true,
    temporalMaxHistory: 64,
    denoiseIterations: 5,
    denoiseStrength: 4,
    causticPhotons: 1048576,
    cloudSteps: 96,
    maxTextureSize: 2048,
    blueNoise: true,
    primaryVisibility: 'raster',
    giProbes: 0,
    probeRays: 128,
    shading: 'path',
    shadowMapSize: 2048,
    maxPixelRatio: 2,
  },
};

export function presetSettings(preset: QualityPreset): RenderSettings {
  return { ...QUALITY_PRESETS[preset] };
}

/** Settings that only affect filtering of the accumulated image. */
export function postSignature(s: RenderSettings): string {
  return [s.denoiseIterations, s.denoiseStrength].join(',');
}

/** Settings that change the converged image (and therefore restart accumulation). */
export function settingsSignature(s: RenderSettings): string {
  return [s.resolutionScale, s.maxBounces, s.russianRouletteDepth, s.fireflyClamp, s.causticPhotons > 0, s.antialiasing, s.cloudSteps, s.giProbes, s.shading].join(',');
}
