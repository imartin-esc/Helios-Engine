import { GPUContext, type GPUContextOptions } from './GPUContext.ts';
import { Renderer } from '../render/Renderer.ts';
import type { QualityPreset, RenderSettings } from '../render/RenderSettings.ts';
import { AutoQualityController, initialQualityGuess, type AutoQualityOptions } from './AutoQuality.ts';
import { Scene } from '../scene/Scene.ts';
import { Camera } from '../scene/Camera.ts';

export interface EngineOptions extends GPUContextOptions {
  /**
   * A preset, full settings, or 'auto' (the default): start from a guess for
   * the device, then measure GPU frame times while the loop runs and settle
   * on the highest preset that holds `autoQuality.targetFps` (60 by default).
   */
  quality?: QualityPreset | RenderSettings | 'auto';
  /** Tuning for quality 'auto'. */
  autoQuality?: AutoQualityOptions;
  scene?: Scene;
  camera?: Camera;
  /** Share an existing GPU device between several engines/canvases. */
  gpu?: GPUContext;
}

export type FrameCallback = (dt: number, engine: Engine) => void;
export type QualityCallback = (preset: QualityPreset, engine: Engine) => void;

/**
 * Convenience facade: owns a GPU context, a renderer, a scene and a camera,
 * and runs the render loop. Power users can use {@link Renderer} directly.
 */
export class Engine {
  readonly gpu: GPUContext;
  readonly renderer: Renderer;
  scene: Scene;
  camera: Camera;

  /** Smoothed frames per second. */
  fps = 0;
  /** Smoothed CPU-side frame time in ms. */
  frameTime = 0;

  private running = false;
  private rafId = 0;
  private last = 0;
  private readonly callbacks = new Set<FrameCallback>();
  private readonly qualityCallbacks = new Set<QualityCallback>();
  private auto: AutoQualityController | null = null;
  private autoOptions: AutoQualityOptions = {};
  private lastTimings = -1;
  /** Scene and canvas the auto quality was calibrated for (a change recalibrates). */
  private autoContext = '';
  private preset: QualityPreset | null = null;

  private constructor(gpu: GPUContext, renderer: Renderer, scene: Scene, camera: Camera) {
    this.gpu = gpu;
    this.renderer = renderer;
    this.scene = scene;
    this.camera = camera;
  }

  static isSupported(): boolean {
    return GPUContext.isSupported();
  }

  static async create(canvas: HTMLCanvasElement, options: EngineOptions = {}): Promise<Engine> {
    const gpu = options.gpu ?? (await GPUContext.create(options));
    const quality = options.quality ?? 'auto';
    const auto = quality === 'auto';
    const guess = initialQualityGuess(gpu.adapterInfo as { isFallbackAdapter?: boolean } | undefined, typeof navigator === 'undefined' ? '' : navigator.userAgent);
    const renderer = await Renderer.create(gpu, canvas, auto ? guess : quality);
    const engine = new Engine(gpu, renderer, options.scene ?? new Scene(), options.camera ?? new Camera());
    engine.autoOptions = options.autoQuality ?? {};
    if (auto) engine.setQuality('auto');
    else if (typeof quality === 'string') engine.preset = quality;
    return engine;
  }

  get settings(): RenderSettings {
    return this.renderer.settings;
  }

  /**
   * Load a preset, or 'auto' to let the engine choose and keep adjusting it
   * from measured frame times (see EngineOptions.quality).
   */
  setQuality(preset: QualityPreset | 'auto'): void {
    if (preset === 'auto') {
      const start = this.preset ?? initialQualityGuess(this.gpu.adapterInfo as { isFallbackAdapter?: boolean } | undefined, typeof navigator === 'undefined' ? '' : navigator.userAgent);
      this.auto = new AutoQualityController(start, this.autoOptions, this.gpu.hasTimestampQuery);
      this.applyPreset(this.auto.preset);
      return;
    }
    this.auto = null;
    this.applyPreset(preset);
  }

  /** 'auto' while the engine chooses, otherwise the preset last loaded (null after custom settings). */
  get quality(): QualityPreset | 'auto' | null {
    return this.auto ? 'auto' : this.preset;
  }

  /** The preset in use: the one auto quality chose, or the one last loaded. */
  get activePreset(): QualityPreset | null {
    return this.preset;
  }

  /** Auto quality's state (null when a preset was chosen by hand). */
  get autoQuality(): { preset: QualityPreset; phase: 'calibrating' | 'monitoring'; targetFps: number } | null {
    const a = this.auto;
    return a ? { preset: a.preset, phase: a.phase, targetFps: a.targetFps } : null;
  }

  /** Called whenever the preset changes (by hand or by auto quality). Returns an unsubscribe function. */
  onQualityChange(cb: QualityCallback): () => void {
    this.qualityCallbacks.add(cb);
    return () => this.qualityCallbacks.delete(cb);
  }

  private applyPreset(preset: QualityPreset): void {
    this.renderer.setQuality(preset);
    this.preset = preset;
    for (const cb of this.qualityCallbacks) cb(preset, this);
  }

  /** Feed auto quality one frame (after rendering). */
  private updateAutoQuality(dt: number): void {
    const auto = this.auto;
    if (!auto) return;
    const stats = this.renderer.stats;
    const context = `${sceneId(this.scene)}|${stats.triangles}|${this.renderer.canvas.width}x${this.renderer.canvas.height}`;
    if (context !== this.autoContext) {
      // New scene or window size: what fit before may not fit now (or may leave room).
      if (this.autoContext) auto.restart();
      this.autoContext = context;
    }
    // Converged images are not traced any more: their frames say nothing about the cost.
    if (stats.converged || stats.triangles === 0) return;
    let ms = 0;
    if (this.gpu.hasTimestampQuery) {
      if (stats.gpuTimings === this.lastTimings) return;
      this.lastTimings = stats.gpuTimings;
      ms = stats.gpuFrameMs;
    } else {
      ms = dt * 1000;
    }
    const next = auto.sample(ms);
    if (next) this.applyPreset(next);
  }

  /** Register a per-frame callback (runs before rendering). Returns an unsubscribe function. */
  onFrame(cb: FrameCallback): () => void {
    this.callbacks.add(cb);
    return () => this.callbacks.delete(cb);
  }

  renderOnce(): void {
    this.renderer.render(this.scene, this.camera);
  }

  start(): void {
    if (this.running) return;
    this.running = true;
    this.last = performance.now();
    const tick = (now: number) => {
      if (!this.running) return;
      const dt = Math.min(0.1, (now - this.last) / 1000);
      this.last = now;
      if (dt > 0) {
        this.fps = this.fps ? this.fps * 0.9 + (1 / dt) * 0.1 : 1 / dt;
        this.frameTime = this.frameTime ? this.frameTime * 0.9 + dt * 100 : dt * 1000;
      }
      for (const cb of this.callbacks) cb(dt, this);
      this.renderer.render(this.scene, this.camera);
      this.updateAutoQuality(dt);
      this.rafId = requestAnimationFrame(tick);
    };
    this.rafId = requestAnimationFrame(tick);
  }

  stop(): void {
    this.running = false;
    cancelAnimationFrame(this.rafId);
  }

  destroy(): void {
    this.stop();
    this.renderer.destroy();
  }
}

const sceneIds = new WeakMap<Scene, number>();
let nextSceneId = 1;
function sceneId(scene: Scene): number {
  let id = sceneIds.get(scene);
  if (id === undefined) sceneIds.set(scene, (id = nextSceneId++));
  return id;
}
