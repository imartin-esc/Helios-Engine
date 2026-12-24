import { temporalWGSL, TEMPORAL_WORKGROUP } from '../../shaders/temporal.wgsl.ts';
import { createComputePipeline, bufferKey } from '../gpuUtil.ts';
import type { FrameBuffers } from '../FrameBuffers.ts';
import type { Vec3 } from '../../math/vec3.ts';

/** Camera state of the previous traced frame, for reprojection. */
export interface ViewState {
  position: Vec3;
  right: Vec3;
  up: Vec3;
  forward: Vec3;
  tanHalfFov: number;
  aspect: number;
}

export interface TemporalFrame {
  previousView: ViewState | null;
  cameraMoved: boolean;
  /** Lighting changed (environment animated): keep history but cap it like camera motion. */
  lightingChanged: boolean;
  /** Dynamic meshes moved this frame (every pixel's history is checked). */
  sceneMoved: boolean;
  /** Discard all history (scene/settings changed or first frame). */
  reset: boolean;
  /** History cap in samples while the camera moves. */
  maxHistory: number;
  /** 2 * tan(fov/2) / height: world size of a pixel at unit depth. */
  pixelAngle: number;
}

/** Reprojects and accumulates history; estimates variance for the denoiser. */
export class TemporalPass {
  private readonly device: GPUDevice;
  private pipeline: GPUComputePipeline | null = null;
  private readonly uniforms: GPUBuffer;
  private readonly data = new ArrayBuffer(96);
  private readonly bindGroups = new Map<string, GPUBindGroup>();

  constructor(device: GPUDevice) {
    this.device = device;
    this.uniforms = device.createBuffer({ label: 'temporal-uniforms', size: 96, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  }

  async init(): Promise<void> {
    this.pipeline = await createComputePipeline(this.device, 'temporal', temporalWGSL);
  }

  encode(encoder: GPUCommandEncoder, fb: FrameBuffers, f: TemporalFrame): void {
    if (!this.pipeline) return;
    const F = new Float32Array(this.data), U = new Uint32Array(this.data);
    const v = f.previousView;
    const reset = f.reset || !v;
    if (v) {
      F.set(v.position, 0);
      F.set(v.right, 4);
      F.set(v.up, 8);
      F.set(v.forward, 12);
      F[15] = v.tanHalfFov;
      F[21] = v.aspect;
    }
    U[3] = f.cameraMoved ? 1 : 0;
    U[7] = reset ? 1 : 0;
    F[11] = Math.max(1, f.maxHistory);
    U[16] = fb.width;
    U[17] = fb.height;
    U[18] = f.lightingChanged ? 1 : 0;
    U[19] = f.sceneMoved ? 1 : 0;
    F[20] = f.pixelAngle;
    this.device.queue.writeBuffer(this.uniforms, 0, this.data);

    const buffers = [fb.current, fb.gbufferCurrent, fb.gbufferPrevious, fb.historyPrevious, fb.historyCurrent, fb.filter[0], fb.output];
    const key = bufferKey(...buffers);
    let bg = this.bindGroups.get(key);
    if (!bg) {
      if (this.bindGroups.size > 8) this.bindGroups.clear();
      bg = this.device.createBindGroup({
        label: 'temporal-bg',
        layout: this.pipeline.getBindGroupLayout(0),
        entries: [{ binding: 0, resource: { buffer: this.uniforms } }, ...buffers.map((buffer, i) => ({ binding: i + 1, resource: { buffer } }))],
      });
      this.bindGroups.set(key, bg);
    }
    const pass = encoder.beginComputePass({ label: 'temporal' });
    pass.setPipeline(this.pipeline);
    pass.setBindGroup(0, bg);
    pass.dispatchWorkgroups(Math.ceil(fb.width / TEMPORAL_WORKGROUP), Math.ceil(fb.height / TEMPORAL_WORKGROUP));
    pass.end();
  }

  destroy(): void {
    this.uniforms.destroy();
  }
}
