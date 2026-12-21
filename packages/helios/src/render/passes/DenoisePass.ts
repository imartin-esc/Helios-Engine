import { atrousWGSL, ATROUS_WORKGROUP } from '../../shaders/atrous.wgsl.ts';
import { createComputePipeline, bufferKey } from '../gpuUtil.ts';
import type { FrameBuffers } from '../FrameBuffers.ts';

export const MAX_DENOISE_ITERATIONS = 5;

export interface DenoiseFrame {
  iterations: number;
  pixelAngle: number;
  /** Luminance edge-stopping strength (higher = blurrier). */
  sigmaLuminance: number;
  /** Normal edge-stopping exponent (higher = sharper at creases). */
  sigmaNormal: number;
}

/** SVGF-style à-trous wavelet denoiser: iteration k uses a stride of 2^k. */
export class DenoisePass {
  private readonly device: GPUDevice;
  private pipeline: GPUComputePipeline | null = null;
  /** One uniform buffer per iteration: all iterations are encoded before submit. */
  private readonly uniforms: GPUBuffer[] = [];
  private readonly data = new ArrayBuffer(32);
  private readonly bindGroups = new Map<string, GPUBindGroup>();

  constructor(device: GPUDevice) {
    this.device = device;
    for (let i = 0; i < MAX_DENOISE_ITERATIONS; i++) {
      this.uniforms.push(device.createBuffer({ label: `atrous-uniforms-${i}`, size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST }));
    }
  }

  async init(): Promise<void> {
    this.pipeline = await createComputePipeline(this.device, 'atrous', atrousWGSL);
  }

  encode(encoder: GPUCommandEncoder, fb: FrameBuffers, f: DenoiseFrame): void {
    if (!this.pipeline) return;
    const n = Math.min(MAX_DENOISE_ITERATIONS, Math.max(0, Math.floor(f.iterations)));
    if (n === 0) return;
    const U = new Uint32Array(this.data), F = new Float32Array(this.data);
    if (this.bindGroups.size > 32) this.bindGroups.clear();

    for (let it = 0; it < n; it++) {
      U[0] = fb.width;
      U[1] = fb.height;
      U[2] = 1 << it;
      U[3] = it === n - 1 ? 1 : 0;
      F[4] = f.pixelAngle;
      F[5] = f.sigmaLuminance;
      F[6] = f.sigmaNormal;
      this.device.queue.writeBuffer(this.uniforms[it], 0, this.data);

      const src = fb.filter[it & 1], dst = fb.filter[(it + 1) & 1];
      const buffers = [fb.gbufferCurrent, src, dst, fb.output];
      const key = `${it}|${bufferKey(...buffers)}`;
      let bg = this.bindGroups.get(key);
      if (!bg) {
        bg = this.device.createBindGroup({
          label: `atrous-bg-${it}`,
          layout: this.pipeline.getBindGroupLayout(0),
          entries: [{ binding: 0, resource: { buffer: this.uniforms[it] } }, ...buffers.map((buffer, i) => ({ binding: i + 1, resource: { buffer } }))],
        });
        this.bindGroups.set(key, bg);
      }
      const pass = encoder.beginComputePass({ label: `atrous-${it}` });
      pass.setPipeline(this.pipeline);
      pass.setBindGroup(0, bg);
      pass.dispatchWorkgroups(Math.ceil(fb.width / ATROUS_WORKGROUP), Math.ceil(fb.height / ATROUS_WORKGROUP));
      pass.end();
    }
  }

  destroy(): void {
    for (const u of this.uniforms) u.destroy();
  }
}
