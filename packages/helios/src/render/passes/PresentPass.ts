import { presentWGSL } from '../../shaders/present.wgsl.ts';
import type { Tonemap } from '../RenderSettings.ts';

const TONEMAP_ID: Record<Tonemap, number> = { none: 0, aces: 1, reinhard: 2 };

export interface PresentFrame {
  target: GPUTextureView;
  renderWidth: number;
  renderHeight: number;
  outputWidth: number;
  outputHeight: number;
  exposureEV: number;
  tonemap: Tonemap;
}

/** Fullscreen pass: HDR accumulation -> tonemapped sRGB swapchain. */
export class PresentPass {
  readonly device: GPUDevice;
  private readonly format: GPUTextureFormat;
  private pipeline: GPURenderPipeline | null = null;
  private readonly uniformBuffer: GPUBuffer;
  private readonly data = new ArrayBuffer(32);
  private bindGroup: GPUBindGroup | null = null;
  private boundSource: GPUBuffer | null = null;
  private frame = 0;

  constructor(device: GPUDevice, format: GPUTextureFormat) {
    this.device = device;
    this.format = format;
    this.uniformBuffer = device.createBuffer({
      label: 'present-uniforms',
      size: 32,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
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
    this.device.queue.writeBuffer(this.uniformBuffer, 0, this.data);

    if (!this.bindGroup || this.boundSource !== source) {
      this.bindGroup = this.device.createBindGroup({
        label: 'present-bg',
        layout: this.pipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: this.uniformBuffer } },
          { binding: 1, resource: { buffer: source } },
        ],
      });
      this.boundSource = source;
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
