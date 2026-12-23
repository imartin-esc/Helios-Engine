import { visibilityWGSL } from '../../shaders/visibility.wgsl.ts';
import type { Camera } from '../../scene/Camera.ts';
import { bufferKey } from '../gpuUtil.ts';

/** Near plane of the raster camera (metres). The path tracer has none; this is only a depth-precision anchor. */
const NEAR = 1e-3;

/** One raster view: per-pixel triangle index + 1 (0 = sky), r32uint. */
export interface VisibilityTarget {
  texture: GPUTexture;
  view: GPUTextureView;
}

/**
 * Rasterises primary visibility (see shaders/visibility.wgsl.ts) into
 * triangle-index targets: one at pixel centres (for the G-buffer, which must
 * stay stable for reprojection) and one shifted by this frame's anti-aliasing
 * offset (the first camera sample). The path tracer then starts its camera
 * rays at those hits instead of traversing the BVH for them.
 */
export class VisibilityPass {
  private readonly device: GPUDevice;
  private pipeline: GPURenderPipeline | null = null;
  private readonly uniforms: GPUBuffer[];
  private readonly data = new Float32Array(20);
  private depth: GPUTexture | null = null;
  private bindGroups: GPUBindGroup[] = [];
  private boundKey = '';
  centre: VisibilityTarget | null = null;
  jittered: VisibilityTarget | null = null;
  /** Changes whenever the targets are recreated (for bind-group caching). */
  generation = 0;

  constructor(device: GPUDevice) {
    this.device = device;
    this.uniforms = [0, 1].map((i) => device.createBuffer({ label: `visibility-uniforms-${i}`, size: 80, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST }));
  }

  async init(): Promise<void> {
    const module = this.device.createShaderModule({ label: 'visibility.wgsl', code: visibilityWGSL });
    const info = await module.getCompilationInfo();
    const errors = info.messages.filter((m) => m.type === 'error');
    if (errors.length) throw new Error('visibility shader failed to compile:\n' + errors.map((m) => `${m.lineNum}:${m.linePos} ${m.message}`).join('\n'));
    this.pipeline = await this.device.createRenderPipelineAsync({
      label: 'visibility',
      layout: 'auto',
      vertex: { module, entryPoint: 'vs' },
      fragment: { module, entryPoint: 'fs', targets: [{ format: 'r32uint' }] },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
      depthStencil: { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'greater' },
    });
  }

  private ensureTargets(width: number, height: number): void {
    if (this.depth && this.depth.width === width && this.depth.height === height) return;
    this.depth?.destroy();
    this.centre?.texture.destroy();
    this.jittered?.texture.destroy();
    this.depth = this.device.createTexture({ label: 'visibility-depth', size: [width, height], format: 'depth32float', usage: GPUTextureUsage.RENDER_ATTACHMENT });
    const target = (label: string): VisibilityTarget => {
      const texture = this.device.createTexture({
        label, size: [width, height], format: 'r32uint',
        usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_SRC,
      });
      return { texture, view: texture.createView() };
    };
    this.centre = target('visibility-centre');
    this.jittered = target('visibility-jittered');
    this.generation++;
  }

  /**
   * Draw both views. `jitter` is the anti-aliasing sample position within the
   * pixel, in pixels from its top-left corner (0.5, 0.5 = centre), matching
   * the path tracer's `jitter`.
   */
  encode(encoder: GPUCommandEncoder, triangles: GPUBuffer, triangleCount: number, camera: Camera, width: number, height: number, jitter: [number, number]): void {
    if (!this.pipeline) return;
    this.ensureTargets(width, height);
    const key = bufferKey(triangles) + '|' + this.generation;
    if (key !== this.boundKey) {
      this.bindGroups = this.uniforms.map((buffer) => this.device.createBindGroup({
        label: 'visibility-bg',
        layout: this.pipeline!.getBindGroupLayout(0),
        entries: [{ binding: 0, resource: { buffer } }, { binding: 1, resource: { buffer: triangles } }],
      }));
      this.boundKey = key;
    }
    const { right, up, forward } = camera.basis();
    const tanHalf = Math.tan((camera.fov * Math.PI) / 360);
    const aspect = width / height;
    const d = this.data;
    d.set(camera.position, 0); d[3] = NEAR;
    d.set(right, 4); d[7] = 1 / (tanHalf * aspect);
    d.set(up, 8); d[11] = 1 / tanHalf;
    d.set(forward, 12); d[15] = 0;
    const views: [VisibilityTarget, number, number][] = [
      [this.centre!, 0, 0],
      // Moving the sample point by +j pixels = moving the image by -j pixels (clip y points up, pixel y down).
      [this.jittered!, (-(jitter[0] - 0.5) * 2) / width, ((jitter[1] - 0.5) * 2) / height],
    ];
    views.forEach(([target, ox, oy], i) => {
      d[16] = ox; d[17] = oy;
      this.device.queue.writeBuffer(this.uniforms[i], 0, d);
      const pass = encoder.beginRenderPass({
        label: 'visibility',
        colorAttachments: [{ view: target.view, clearValue: [0, 0, 0, 0], loadOp: 'clear', storeOp: 'store' }],
        depthStencilAttachment: { view: this.depth!.createView(), depthClearValue: 0, depthLoadOp: 'clear', depthStoreOp: 'discard' },
      });
      pass.setPipeline(this.pipeline!);
      pass.setBindGroup(0, this.bindGroups[i]);
      if (triangleCount > 0) pass.draw(triangleCount * 3);
      pass.end();
    });
  }

  destroy(): void {
    for (const b of this.uniforms) b.destroy();
    this.depth?.destroy();
    this.centre?.texture.destroy();
    this.jittered?.texture.destroy();
  }
}
