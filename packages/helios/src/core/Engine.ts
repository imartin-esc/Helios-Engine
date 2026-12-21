import { GPUContext, type GPUContextOptions } from './GPUContext.ts';
import { Renderer } from '../render/Renderer.ts';
import type { QualityPreset, RenderSettings } from '../render/RenderSettings.ts';
import { Scene } from '../scene/Scene.ts';
import { Camera } from '../scene/Camera.ts';

export interface EngineOptions extends GPUContextOptions {
  quality?: QualityPreset | RenderSettings;
  scene?: Scene;
  camera?: Camera;
  /** Share an existing GPU device between several engines/canvases. */
  gpu?: GPUContext;
}

export type FrameCallback = (dt: number, engine: Engine) => void;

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
    const renderer = await Renderer.create(gpu, canvas, options.quality ?? 'high');
    return new Engine(gpu, renderer, options.scene ?? new Scene(), options.camera ?? new Camera());
  }

  get settings(): RenderSettings {
    return this.renderer.settings;
  }

  setQuality(preset: QualityPreset): void {
    this.renderer.setQuality(preset);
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
