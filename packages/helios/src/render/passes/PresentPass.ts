import { presentWGSL } from '../../shaders/present.wgsl.ts';
import type { Tonemap } from '../RenderSettings.ts';
import type { PostResult } from './PostPass.ts';

const TONEMAP_ID: Record<Tonemap, number> = { none: 0, aces: 1, reinhard: 2 };

export interface PresentFrame {
  target: GPUTextureView;
  renderWidth: number;
  renderHeight: number;
  outputWidth: number;
  outputHeight: number;
  exposureEV: number;
  tonemap: Tonemap;
  post: PostResult;
  /** Vignette strength (0 = none, 1 = natural lens falloff). */
  vignette: number;
}

/** Fullscreen pass: HDR accumulation + bloom + god rays + lens flare + vignette -> tonemapped sRGB swapchain. */
export class PresentPass {
  readonly device: GPUDevice;
  private readonly format: GPUTextureFormat;
  private pipeline: GPURenderPipeline | null = null;
  private readonly uniformBuffer: GPUBuffer;
  private readonly data = new ArrayBuffer(48);
  private bindGroup: GPUBindGroup | null = null;
  private boundSource: GPUBuffer | null = null;
  private boundPost = -1;
  private boundFlare: GPUTextureView | null = null;
  private readonly sampler: GPUSampler;
  private frame = 0;

  constructor(device: GPUDevice, format: GPUTextureFormat) {
    this.device = device;
    this.format = format;
    this.uniformBuffer = device.createBuffer({
      label: 'present-uniforms',
      size: 48,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this.sampler = device.createSampler({ label: 'present-sampler', magFilter: 'linear', minFilter: 'linear' });
  }

  async init(): Promise<void> {
    const module = this.device.createShaderModule({ label: 'present.wgsl', code: presentWGSL });
    this.pipeline = await this.device.createRenderPipelineAsync({
      label: 'present',
      layout: 'auto',
      vertex: { module, entryPoint: 'vs' },
      fragment: { module, entryPoint: 'fs', targets: [{ format: this.format }] },
      primitive: { topology: 'triangle-list' },
    });
  }

  encode(encoder: GPUCommandEncoder, source: GPUBuffer, f: PresentFrame): void {
    if (!this.pipeline) return;
    const u = new Uint32Array(this.data), fl = new Float32Array(this.data);
    u[0] = f.renderWidth; u[1] = f.renderHeight;
    u[2] = f.outputWidth; u[3] = f.outputHeight;
    fl[4] = Math.pow(2, f.exposureEV);
    u[5] = TONEMAP_ID[f.tonemap];
    u[6] = this.frame++;
    fl[7] = f.post.bloomKeep;
    fl[8] = f.post.bloomWeight;
    fl[9] = f.post.rayWeight;
    fl[10] = f.post.flareWeight;
    fl[11] = Math.max(0, f.vignette);
    this.device.queue.writeBuffer(this.uniformBuffer, 0, this.data);

    if (!this.bindGroup || this.boundSource !== source || this.boundPost !== f.post.generation || this.boundFlare !== f.post.flare) {
      this.bindGroup = this.device.createBindGroup({
        label: 'present-bg',
        layout: this.pipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: this.uniformBuffer } },
          { binding: 1, resource: { buffer: source } },
          { binding: 2, resource: f.post.bloom },
          { binding: 3, resource: f.post.rays },
          { binding: 4, resource: this.sampler },
          { binding: 5, resource: f.post.flare },
        ],
      });
      this.boundSource = source;
      this.boundPost = f.post.generation;
      this.boundFlare = f.post.flare;
    }

    const pass = encoder.beginRenderPass({
      label: 'present',
      colorAttachments: [{ view: f.target, loadOp: 'clear', storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 1 } }],
    });
    pass.setPipeline(this.pipeline);
    pass.setBindGroup(0, this.bindGroup);
    pass.draw(3);
    pass.end();
  }

  destroy(): void {
    this.uniformBuffer.destroy();
  }
}
