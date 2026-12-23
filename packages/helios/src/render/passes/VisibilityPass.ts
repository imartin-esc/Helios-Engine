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
  private depthView: GPUTextureView | null = null;
  private bindGroups: GPUBindGroup[] = [];
  private boundKey = '';
  centre: VisibilityTarget | null = null;
  jittered: VisibilityTarget | null = null;
  /** Raster lighting: the nearest glass in front of the opaque scene (jittered view); 0 = none. */
  glass: VisibilityTarget | null = null;
  /** Changes whenever the targets are recreated (for bind-group caching). */
  generation = 0;

  constructor(device: GPUDevice) {
    this.device = device;
    this.uniforms = [0, 1, 2].map((i) => device.createBuffer({ label: `visibility-uniforms-${i}`, size: 80, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST }));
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
    this.glass?.texture.destroy();
    this.depth = this.device.createTexture({ label: 'visibility-depth', size: [width, height], format: 'depth32float', usage: GPUTextureUsage.RENDER_ATTACHMENT });
    this.depthView = this.depth.createView();
    const target = (label: string): VisibilityTarget => {
      const texture = this.device.createTexture({
        label, size: [width, height], format: 'r32uint',
        usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_SRC,
      });
      return { texture, view: texture.createView() };
    };
    this.centre = target('visibility-centre');
    this.jittered = target('visibility-jittered');
    this.glass = target('visibility-glass');
    this.generation++;
  }

  /**
   * Draw the views. `jitter` is the anti-aliasing sample position within the
   * pixel, in pixels from its top-left corner (0.5, 0.5 = centre), matching
   * the path tracer's `jitter`. With `layered` (raster lighting) the jittered
   * view holds only opaque surfaces and the glass layer the nearest glass in
   * front of them; otherwise the jittered view holds everything.
   */
  encode(encoder: GPUCommandEncoder, triangles: GPUBuffer, materials: GPUBuffer, triangleCount: number, camera: Camera, width: number, height: number, jitter: [number, number], layered: boolean): void {
    if (!this.pipeline) return;
    this.ensureTargets(width, height);
    const key = bufferKey(triangles, materials) + '|' + this.generation;
    if (key !== this.boundKey) {
      this.bindGroups = this.uniforms.map((buffer) => this.device.createBindGroup({
        label: 'visibility-bg',
        layout: this.pipeline!.getBindGroupLayout(0),
        entries: [{ binding: 0, resource: { buffer } }, { binding: 1, resource: { buffer: triangles } }, { binding: 2, resource: { buffer: materials } }],
      }));
      this.boundKey = key;
    }
    const { right, up, forward } = camera.basis();
    const tanHalf = Math.tan((camera.fov * Math.PI) / 360);
    const aspect = width / height;
    const d = this.data;
    const u = new Uint32Array(d.buffer);
    d.set(camera.position, 0); d[3] = NEAR;
    d.set(right, 4); d[7] = 1 / (tanHalf * aspect);
    d.set(up, 8); d[11] = 1 / tanHalf;
    d.set(forward, 12);
    // Moving the sample point by +j pixels = moving the image by -j pixels (clip y points up, pixel y down).
    const jx = (-(jitter[0] - 0.5) * 2) / width, jy = ((jitter[1] - 0.5) * 2) / height;
    const views: { target: VisibilityTarget; ox: number; oy: number; layers: number; keepDepth: boolean; loadDepth: boolean }[] = [
      { target: this.jittered!, ox: jx, oy: jy, layers: layered ? 1 : 3, keepDepth: layered, loadDepth: false },
      { target: this.glass!, ox: jx, oy: jy, layers: layered ? 2 : 0, keepDepth: false, loadDepth: true },
      { target: this.centre!, ox: 0, oy: 0, layers: 3, keepDepth: false, loadDepth: false },
    ];
    views.forEach((v, i) => {
      d[16] = v.ox; d[17] = v.oy; u[15] = v.layers;
      this.device.queue.writeBuffer(this.uniforms[i], 0, d);
      const pass = encoder.beginRenderPass({
        label: 'visibility',
        colorAttachments: [{ view: v.target.view, clearValue: [0, 0, 0, 0], loadOp: 'clear', storeOp: 'store' }],
        depthStencilAttachment: {
          view: this.depthView!,
          depthClearValue: 0, depthLoadOp: v.loadDepth ? 'load' : 'clear', depthStoreOp: v.keepDepth ? 'store' : 'discard',
        },
      });
      pass.setPipeline(this.pipeline!);
      pass.setBindGroup(0, this.bindGroups[i]);
      // Glass layer outside raster lighting: just cleared (0 = no glass).
      if (triangleCount > 0 && v.layers !== 0) pass.draw(triangleCount * 3);
      pass.end();
    });
  }

  destroy(): void {
    for (const b of this.uniforms) b.destroy();
    this.depth?.destroy();
    this.centre?.texture.destroy();
    this.jittered?.texture.destroy();
    this.glass?.texture.destroy();
  }
}
