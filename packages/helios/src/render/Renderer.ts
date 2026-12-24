import type { GPUContext } from '../core/GPUContext.ts';
import type { Scene, CompiledScene } from '../scene/Scene.ts';
import type { Camera } from '../scene/Camera.ts';
import { Material } from '../scene/Material.ts';
import type { Texture } from '../scene/Texture.ts';
import { PathTracePass } from './passes/PathTracePass.ts';
import { TemporalPass, type ViewState } from './passes/TemporalPass.ts';
import { DenoisePass } from './passes/DenoisePass.ts';
import { PresentPass } from './passes/PresentPass.ts';
import { PostPass } from './passes/PostPass.ts';
import { GpuTimer } from './GpuTimer.ts';
import { ExposurePass, meterHistogram } from './passes/ExposurePass.ts';
import { AtmospherePass } from './passes/AtmospherePass.ts';
import type { Environment } from '../scene/Environment.ts';
import { FrameBuffers } from './FrameBuffers.ts';
import { cloudsEnabled } from './volumeUniforms.ts';
import { presetSettings, settingsSignature, postSignature, type QualityPreset, type RenderSettings } from './RenderSettings.ts';

export interface RenderStats {
  /** Samples per pixel accumulated since the camera last moved or the scene changed. */
  samples: number;
  /** Frames traced since the renderer was created. */
  frames: number;
  converged: boolean;
  renderWidth: number;
  renderHeight: number;
  triangles: number;
  bvhNodes: number;
  bvhDepth: number;
  emissiveTriangles: number;
  lastBuildMs: number;
  /** Exposure (EV) chosen by auto exposure, before the camera's own exposure is added. */
  autoExposureEV: number;
  /**
   * GPU milliseconds per pass label (e.g. 'pathtrace', 'visibility',
   * 'temporal') from timestamp queries, a frame or two old. Empty when the
   * device lacks 'timestamp-query'.
   */
  gpuPassMs: Record<string, number>;
  /** Sum of gpuPassMs: GPU time of a frame (0 when not available). */
  gpuFrameMs: number;
  /** Frames timed so far: changes when gpuPassMs / gpuFrameMs hold a new reading. */
  gpuTimings: number;
}

/** Auto exposure never brightens more than this (EV), so night still looks like night. */
const AUTO_EXPOSURE_MAX_EV = 4.5;
/** Seconds for auto exposure to cover ~63% of a change: quicker towards bright scenes than dark ones, like the eye. */
const AUTO_EXPOSURE_TAU_DARKEN = 0.35;
const AUTO_EXPOSURE_TAU_BRIGHTEN = 0.8;
/**
 * Metered (average log) luminance is exposed to this value. Calibrated so
 * that sunlit outdoor scenes get the same exposure as the incident-light
 * meter gives them (a white diffuse surface in full sun near 1.0).
 */
const AUTO_EXPOSURE_KEY = 0.35;
/**
 * How far exposure adapts from the daylight (incident sun + sky) exposure
 * towards what is in view, 0–1. Below 1, like the eye: a dark interior is
 * brightened a lot but still reads as darker than the daylight outside.
 */
const AUTO_EXPOSURE_ADAPTATION = 0.75;

/**
 * Frame orchestration:
 *   path trace (radiance + G-buffer) -> temporal reprojection/accumulation
 *   -> à-trous denoise -> post (bloom, god rays, lens flare)
 *   -> present (exposure, tonemap, upscale)
 *
 * The hybrid pipeline (docs/ARCHITECTURE.md) adds a raster G-buffer in front
 * and ray-marched volumes before the denoiser.
 */
export class Renderer {
  readonly gpu: GPUContext;
  readonly canvas: HTMLCanvasElement;
  readonly context: GPUCanvasContext;
  settings: RenderSettings;

  private readonly pathTrace: PathTracePass;
  private readonly timer: GpuTimer;
  private readonly temporal: TemporalPass;
  private readonly denoise: DenoisePass;
  private readonly present: PresentPass;
  private readonly post: PostPass;
  private readonly exposure: ExposurePass;
  private readonly atmosphere: AtmospherePass;
  private buffers: FrameBuffers | null = null;

  private sceneSignature = '';
  private compiled: CompiledScene | null = null;
  private uploading = false;
  private sceneArrived = false;
  private materialData: Float32Array<ArrayBuffer> | null = null;
  private imageSignature = '';
  private environmentSignature = '';
  private autoEV: number | null = null;
  private lastTime = 0;
  private cameraSignature = '';
  private filterSignature = '';
  private previousView: ViewState | null = null;
  private forceReset = true;
  private frameIndex = 0;
  private samples = 0;
  private seed = 1;

  private constructor(gpu: GPUContext, canvas: HTMLCanvasElement, settings: RenderSettings) {
    this.gpu = gpu;
    this.canvas = canvas;
    this.settings = settings;
    const context = canvas.getContext('webgpu');
    if (!context) throw new Error('Could not get a WebGPU canvas context');
    this.context = context;
    context.configure({ device: gpu.device, format: gpu.format, alphaMode: 'opaque' });
    this.pathTrace = new PathTracePass(gpu.device);
    this.temporal = new TemporalPass(gpu.device);
    this.denoise = new DenoisePass(gpu.device);
    this.present = new PresentPass(gpu.device, gpu.format);
    this.post = new PostPass(gpu.device);
    this.exposure = new ExposurePass(gpu.device);
    this.timer = new GpuTimer(gpu.device);
    this.atmosphere = new AtmospherePass(gpu.device);
  }

  static async create(gpu: GPUContext, canvas: HTMLCanvasElement, quality: QualityPreset | RenderSettings = 'high'): Promise<Renderer> {
    const settings = typeof quality === 'string' ? presetSettings(quality) : { ...quality };
    const r = new Renderer(gpu, canvas, settings);
    await Promise.all([r.pathTrace.init(), r.temporal.init(), r.denoise.init(), r.present.init(), r.post.init(), r.atmosphere.init(), r.exposure.init()]);
    return r;
  }

  setQuality(preset: QualityPreset): void {
    this.settings = presetSettings(preset);
    this.resetAccumulation();
  }

  /** Discard all accumulated history (call after changes the renderer cannot detect). */
  resetAccumulation(): void {
    this.forceReset = true;
  }

  /** Force a full scene rebuild (geometry/BVH) on the next frame. */
  invalidateScene(): void {
    this.sceneSignature = '';
  }

  get stats(): RenderStats {
    const c = this.compiled;
    const max = this.settings.maxSamples;
    return {
      samples: this.samples,
      frames: this.frameIndex,
      converged: max > 0 && this.samples >= max,
      renderWidth: this.buffers?.width ?? 0,
      renderHeight: this.buffers?.height ?? 0,
      triangles: c?.triangleCount ?? 0,
      bvhNodes: c?.bvhNodeCount ?? 0,
      bvhDepth: c?.bvhDepth ?? 0,
      emissiveTriangles: c?.lightCount ?? 0,
      lastBuildMs: c?.buildTimeMs ?? 0,
      autoExposureEV: this.autoEV ?? 0,
      gpuPassMs: { ...this.timer.latest },
      gpuFrameMs: this.timer.totalMs,
      gpuTimings: this.timer.readings,
    };
  }

  /** Size the canvas backing store to its CSS size × devicePixelRatio (capped). */
  private syncCanvasSize(): void {
    const dpr = Math.min(window.devicePixelRatio || 1, this.settings.maxPixelRatio);
    const w = Math.max(1, Math.round(this.canvas.clientWidth * dpr));
    const h = Math.max(1, Math.round(this.canvas.clientHeight * dpr));
    if (this.canvas.width !== w || this.canvas.height !== h) {
      this.canvas.width = w;
      this.canvas.height = h;
    }
  }

  /**
   * Upload scene changes. Returns true if the image must restart.
   * Large scenes upload in the background (see PathTracePass.uploadScene):
   * the previous scene keeps rendering until the new one has arrived.
   */
  private syncScene(scene: Scene): boolean {
    const sig = scene.geometrySignature() + '#' + this.settings.maxTextureSize;
    if (sig !== this.sceneSignature && !this.uploading) {
      const compiled = scene.compile();
      this.sceneSignature = sig;
      const pending = this.pathTrace.uploadScene(compiled, this.settings.maxTextureSize);
      if (!pending) {
        this.compiled = compiled;
        this.materialData = compiled.materials;
        return true;
      }
      this.uploading = true;
      pending.then(
        () => {
          this.compiled = compiled;
          this.materialData = compiled.materials;
          this.sceneArrived = true;
        },
        (err) => console.error('Helios: scene upload failed', err),
      ).finally(() => (this.uploading = false));
    }
    const arrived = this.sceneArrived;
    this.sceneArrived = false;
    if (!this.compiled) return arrived;
    // Materials are cheap: re-serialise every frame and upload only on change.
    const mats = this.compiled.materialList;
    const data = new Float32Array(mats.length * Material.GPU_FLOATS);
    const layers = this.compiled.textureLayers;
    let newTexture = false;
    const layerOf = (t: Texture) => {
      const l = layers.get(t);
      if (l === undefined) newTexture = true;
      return l ?? -1;
    };
    let emissiveChanged = false;
    mats.forEach((m, i) => {
      const o = i * Material.GPU_FLOATS;
      const wasEmissive = this.materialData![o + 4] > 0 || this.materialData![o + 5] > 0 || this.materialData![o + 6] > 0;
      m.writeGPU(data, o, layerOf);
      if (wasEmissive !== m.isEmissive) emissiveChanged = true;
    });
    if (emissiveChanged || newTexture) {
      // The light list depends on which materials emit, and a new texture
      // needs a new texture array: rebuild (after any upload in progress).
      this.sceneSignature = '';
      if (!this.uploading) return this.syncScene(scene);
    }
    if (!arraysEqual(data, this.materialData!)) {
      this.pathTrace.uploadMaterials(data);
      this.materialData = data;
      return true;
    }
    return arrived;
  }

  /** Render one frame. Returns false if nothing was traced (already converged). */
  render(scene: Scene, camera: Camera): boolean {
    this.syncCanvasSize();
    const s = this.settings;
    const scale = Math.min(2, Math.max(0.1, s.resolutionScale));
    const rw = Math.max(1, Math.round(this.canvas.width * scale));
    const rh = Math.max(1, Math.round(this.canvas.height * scale));

    let reset = this.forceReset;
    this.forceReset = false;
    if (!this.buffers || this.buffers.width !== rw || this.buffers.height !== rh) {
      this.buffers?.destroy();
      this.buffers = new FrameBuffers(this.gpu.device, rw, rh);
      reset = true;
    }
    const fb = this.buffers;
    if (this.syncScene(scene)) reset = true;
    // Dynamic meshes move without a rebuild; their pixels reproject along their own
    // motion, and the rest of the image treats it like changing light (shadows move).
    let sceneMoved = false;
    if (this.compiled && !this.uploading && this.compiled.instances.length) {
      const update = scene.update(this.compiled);
      this.pathTrace.updateDynamic(this.compiled, update.triangleRanges);
      sceneMoved = update.moved;
    }

    const env = scene.environment;
    const imageSig = settingsSignature(s);
    if (imageSig !== this.imageSignature) {
      this.imageSignature = imageSig;
      reset = true;
    }
    // Environment changes (a moving sun) keep reprojected history, capped like camera motion.
    // The sky pass also reports changes the environment object doesn't show
    // (the clouds' sky light, which arrives by GPU readback a frame or two late).
    const encoder = this.gpu.device.createCommandEncoder({ label: 'helios-frame' });
    this.timer.instrument(encoder);
    const skyChanged = this.atmosphere.encode(encoder, env, s.cloudSteps);
    const envSig = JSON.stringify(env);
    const lightingChanged = envSig !== this.environmentSignature || skyChanged || sceneMoved;
    this.environmentSignature = envSig;
    if (lightingChanged && !s.temporalReprojection) reset = true;
    const camSig = camera.signature();
    const moved = camSig !== this.cameraSignature;
    if (moved && !s.temporalReprojection) reset = true;
    // Filter settings don't invalidate history, but a converged image must be re-filtered.
    const filterSig = postSignature(s);
    const refilter = filterSig !== this.filterSignature;
    this.filterSignature = filterSig;

    if (reset || moved || lightingChanged) this.samples = 0;
    const converged = s.maxSamples > 0 && this.samples >= s.maxSamples && !refilter;

    const tanHalf = Math.tan((camera.fov * Math.PI) / 360);
    const pixelAngle = (2 * tanHalf) / rh;
    const spp = Math.max(1, s.samplesPerPixel | 0);

    // Nothing to trace until the first scene has reached the GPU.
    if (!converged && this.compiled) {
      this.pathTrace.encode(encoder, fb, {
        camera, environment: env, settings: s, frameIndex: this.frameIndex, seed: this.seed++, skyView: this.atmosphere.skyView,
        volumes: { uniforms: this.atmosphere.volumes, noise: this.atmosphere.cloudNoiseView, sampler: this.atmosphere.cloudSampler },
      });
      this.temporal.encode(encoder, fb, {
        previousView: this.previousView,
        cameraMoved: moved,
        lightingChanged,
        sceneMoved,
        reset,
        maxHistory: s.temporalMaxHistory,
        pixelAngle,
      });
      this.denoise.encode(encoder, fb, {
        iterations: s.denoiseIterations,
        pixelAngle,
        sigmaLuminance: s.denoiseStrength,
        sigmaNormal: 64,
      });
      fb.swap();
      this.frameIndex++;
      this.samples += spp;
      const { right, up, forward } = camera.basis();
      this.previousView = { position: [...camera.position], right, up, forward, tanHalfFov: tanHalf, aspect: rw / rh };
      this.cameraSignature = camSig;
    }
    if (camera.autoExposure) this.exposure.encode(encoder, fb);
    const exposureEV = camera.exposure + (camera.autoExposure ? this.updateAutoExposure(env) : 0);
    const basis = camera.basis();
    const post = this.post.encode(encoder, fb, {
      exposure: Math.pow(2, exposureEV),
      bloom: camera.bloom,
      godRays: env.sunIntensity > 0 ? camera.godRays : 0,
      godRayLength: camera.godRayLength,
      lensFlare: camera.lensFlare,
      directLight: this.pathTrace.directLight,
      sunDirection: env.sunDirection,
      ...basis,
      tanHalfFov: tanHalf,
      aspect: rw / rh,
    });
    this.present.encode(encoder, fb.output, {
      target: this.context.getCurrentTexture().createView(),
      renderWidth: rw,
      renderHeight: rh,
      outputWidth: this.canvas.width,
      outputHeight: this.canvas.height,
      exposureEV,
      tonemap: s.tonemap,
      post,
      vignette: camera.vignette,
    });
    this.timer.finish(encoder);
    this.gpu.device.queue.submit([encoder.finish()]);
    this.atmosphere.afterSubmit();
    this.exposure.afterSubmit();
    this.timer.afterSubmit();
    return !converged;
  }

  /**
   * Incident light from the sun and sky (ignores the scene's own geometry and
   * lights), like a photographer's dome light meter: the sky as seen by an
   * upward-facing surface, and the sun weighted between straight-on and from
   * above, so a low sun still counts for the walls it lights.
   */
  environmentIlluminance(env: Environment): number {
    const lum = (c: readonly number[]) => 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
    let sun = lum(env.sunIrradiance) * (0.5 + 0.5 * Math.max(0, env.sunDirection[1]));
    let sky: number;
    if (env.atmosphere) {
      // Half weight: a full drop each time a cloud shadow drifts over the origin makes the exposure pump.
      if (cloudsEnabled(env)) sun *= 0.5 + 0.5 * this.atmosphere.sunCloudTransmittance;
      sky = lum(this.atmosphere.skyIrradiance) + Math.PI * lum(env.nightSky);
    } else {
      // Gradient sky: roughly halfway between horizon and zenith over the hemisphere.
      sky = Math.PI * env.intensity * 0.5 * (lum(env.skyZenith) + lum(env.skyHorizon));
    }
    return sun + sky;
  }

  /**
   * Auto exposure, like a camera's meter or the eye: the average log
   * luminance of what is in view (centre weighted, between the 40th and 95th
   * percentile, so deep shadows and the sun or sky do not dominate) is
   * exposed to a fixed key. With a sun or sky, exposure adapts most of the
   * way (AUTO_EXPOSURE_ADAPTATION) from the daylight exposure to that, so
   * interiors brighten but stay darker than outdoors. Until the first
   * measurement arrives, the incident sun and sky light alone is metered.
   * Smoothed over time, adapting faster to brighter scenes than to darker ones.
   */
  private updateAutoExposure(env: Environment): number {
    const now = performance.now();
    const dt = this.lastTime ? Math.min(0.25, (now - this.lastTime) / 1000) : 0;
    this.lastTime = now;
    // Wait for the first sky measurement rather than flashing a wrong exposure.
    if (env.atmosphere && !this.atmosphere.irradianceValid) return this.autoEV ?? 0;
    const E = this.environmentIlluminance(env);
    const daylight = E > 1e-6 ? -Math.log2(E / Math.PI) : null;
    const metered = this.exposure.latest ? meterHistogram(this.exposure.latest) : null;
    const image = metered !== null ? Math.log2(AUTO_EXPOSURE_KEY) - metered : null;
    let target: number;
    if (image === null) target = daylight ?? 0;
    else if (daylight === null) target = image;
    else target = daylight + AUTO_EXPOSURE_ADAPTATION * (image - daylight);
    target = Math.min(AUTO_EXPOSURE_MAX_EV, Math.max(-12, target));
    if (this.autoEV === null || !Number.isFinite(this.autoEV)) this.autoEV = target;
    else {
      const tau = target > this.autoEV ? AUTO_EXPOSURE_TAU_BRIGHTEN : AUTO_EXPOSURE_TAU_DARKEN;
      this.autoEV += (target - this.autoEV) * (1 - Math.exp(-dt / tau));
    }
    return this.autoEV;
  }

  /**
   * Read back the displayed HDR image (linear, after denoising, before
   * exposure/tonemapping) as RGBA float32, row-major from the top-left.
   * Useful for tests, screenshots and baking.
   */
  async readPixels(): Promise<{ width: number; height: number; data: Float32Array }> {
    const fb = this.buffers;
    if (!fb) return { width: 0, height: 0, data: new Float32Array(0) };
    const device = this.gpu.device;
    const src = fb.output;
    const staging = device.createBuffer({ size: src.size, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const enc = device.createCommandEncoder();
    enc.copyBufferToBuffer(src, 0, staging, 0, src.size);
    device.queue.submit([enc.finish()]);
    await staging.mapAsync(GPUMapMode.READ);
    const data = new Float32Array(staging.getMappedRange().slice(0));
    staging.unmap();
    staging.destroy();
    return { width: fb.width, height: fb.height, data };
  }

  destroy(): void {
    this.pathTrace.destroy();
    this.temporal.destroy();
    this.denoise.destroy();
    this.present.destroy();
    this.post.destroy();
    this.exposure.destroy();
    this.timer.destroy();
    this.atmosphere.destroy();
    this.buffers?.destroy();
    this.context.unconfigure();
  }
}

/** Bitwise comparison (material data holds packed integers, some of which read as NaN floats). */
function arraysEqual(a: Float32Array, b: Float32Array): boolean {
  if (a.length !== b.length) return false;
  const x = new Uint32Array(a.buffer, a.byteOffset, a.length), y = new Uint32Array(b.buffer, b.byteOffset, b.length);
  for (let i = 0; i < x.length; i++) if (x[i] !== y[i]) return false;
  return true;
}
