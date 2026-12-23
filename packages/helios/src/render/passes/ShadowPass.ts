import { shadowWGSL } from '../../shaders/shadow.wgsl.ts';
import type { Camera } from '../../scene/Camera.ts';
import type { Vec3 } from '../../math/vec3.ts';
import { bufferKey } from '../gpuUtil.ts';

export const SHADOW_CASCADES = 3;
/** Bytes of the ShadowCascades uniform (shaders/common.wgsl.ts). */
export const SHADOW_UNIFORM_SIZE = 12 * 16 + 16 + 16 + 16;
/** Blend between uniform (0) and logarithmic (1) cascade splits. */
const SPLIT_LAMBDA = 0.8;
const NEAR = 0.05;

export interface CascadeFit {
  /** 3 rows per cascade (u, v, depth from (p, 1)), 4 floats each. */
  rows: Float32Array<ArrayBuffer>;
  /** Far view depth of each cascade. */
  splits: number[];
  /** World size of one shadow-map texel, per cascade. */
  texelWorld: number[];
}

const dot = (a: ArrayLike<number>, b: ArrayLike<number>) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const norm = (a: number[]) => { const l = Math.hypot(a[0], a[1], a[2]) || 1; return [a[0] / l, a[1] / l, a[2] / l]; };
const cross = (a: number[], b: number[]) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];

/**
 * Fit shadow cascades for the sun to the camera's view out to `far`.
 * Each cascade covers a slice of the view frustum with a square whose size
 * depends only on the slice (its bounding sphere), and whose centre moves in
 * whole texels, so shadows do not shimmer as the camera turns or moves. Depth
 * spans the whole scene (`sceneMin`/`sceneMax`) along the sun, so casters
 * outside the view still cast.
 */
export function fitCascades(
  camera: { position: Vec3; right: Vec3; up: Vec3; forward: Vec3; tanHalfFov: number; aspect: number },
  sunDirection: Vec3, sceneMin: ArrayLike<number>, sceneMax: ArrayLike<number>, far: number, size: number, count = SHADOW_CASCADES,
): CascadeFit {
  const fwd = norm([-sunDirection[0], -sunDirection[1], -sunDirection[2]]);
  const helper = Math.abs(fwd[1]) < 0.99 ? [0, 1, 0] : [1, 0, 0];
  const lr = norm(cross(helper, fwd));
  const lu = cross(fwd, lr);
  // Depth range: the scene box along the light.
  let zmin = Infinity, zmax = -Infinity;
  for (let k = 0; k < 8; k++) {
    const c = [k & 1 ? sceneMax[0] : sceneMin[0], k & 2 ? sceneMax[1] : sceneMin[1], k & 4 ? sceneMax[2] : sceneMin[2]];
    const z = dot(c, fwd);
    zmin = Math.min(zmin, z); zmax = Math.max(zmax, z);
  }
  zmin -= 1e-3; zmax += 1e-3;
  const zr = zmax - zmin;
  const rows = new Float32Array(count * 12);
  const splits: number[] = [], texelWorld: number[] = [];
  const f = Math.max(far, NEAR * 4);
  let near = NEAR;
  for (let i = 0; i < count; i++) {
    const t = (i + 1) / count;
    const split = SPLIT_LAMBDA * NEAR * Math.pow(f / NEAR, t) + (1 - SPLIT_LAMBDA) * (NEAR + (f - NEAR) * t);
    // Bounding sphere of the slice [near, split]: centred on the view axis.
    const tx = camera.tanHalfFov * camera.aspect, ty = camera.tanHalfFov;
    const k2 = tx * tx + ty * ty;
    // Centre depth that minimises the radius, clamped into the slice.
    const zc = Math.min(split, ((near + split) / 2) * (1 + k2));
    const radius = Math.max(Math.hypot(split - zc, split * Math.sqrt(k2)), Math.hypot(zc - near, near * Math.sqrt(k2)));
    const r = Math.ceil(radius * 16) / 16;
    const centre = [0, 1, 2].map((a) => camera.position[a] + camera.forward[a] * zc);
    const texel = (2 * r) / size;
    const cx = Math.floor(dot(centre, lr) / texel) * texel;
    const cy = Math.floor(dot(centre, lu) / texel) * texel;
    const o = i * 12;
    // u = (p·lr - cx) / 2r + 0.5; v = 0.5 - (p·lu - cy) / 2r; depth = (p·fwd - zmin) / zr.
    rows.set([lr[0] / (2 * r), lr[1] / (2 * r), lr[2] / (2 * r), 0.5 - cx / (2 * r)], o);
    rows.set([-lu[0] / (2 * r), -lu[1] / (2 * r), -lu[2] / (2 * r), 0.5 + cy / (2 * r)], o + 4);
    rows.set([fwd[0] / zr, fwd[1] / zr, fwd[2] / zr, -zmin / zr], o + 8);
    splits.push(split);
    texelWorld.push(texel);
    near = split;
  }
  return { rows, splits, texelWorld };
}

/**
 * Cascaded sun shadow maps for raster lighting: renders the opaque scene's
 * depth from the sun into a depth texture array (one layer per cascade) and
 * keeps the ShadowCascades uniform the shading kernel reads.
 */
export class ShadowPass {
  private readonly device: GPUDevice;
  private pipeline: GPURenderPipeline | null = null;
  readonly uniforms: GPUBuffer;
  private readonly cascadeUniforms: GPUBuffer[];
  readonly sampler: GPUSampler;
  private map: GPUTexture | null = null;
  private layerViews: GPUTextureView[] = [];
  view: GPUTextureView | null = null;
  private bindGroups: GPUBindGroup[] = [];
  private boundKey = '';
  /** Changes when the map is recreated (bind-group caching). */
  generation = 0;

  constructor(device: GPUDevice) {
    this.device = device;
    this.uniforms = device.createBuffer({ label: 'shadow-cascades', size: SHADOW_UNIFORM_SIZE, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.cascadeUniforms = Array.from({ length: SHADOW_CASCADES }, (_, i) => device.createBuffer({ label: `shadow-cascade-${i}`, size: 64, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST }));
    this.sampler = device.createSampler({ label: 'shadow', compare: 'less-equal', magFilter: 'linear', minFilter: 'linear', addressModeU: 'clamp-to-edge', addressModeV: 'clamp-to-edge' });
    this.ensureMap(1);
  }

  async init(): Promise<void> {
    const module = this.device.createShaderModule({ label: 'shadow.wgsl', code: shadowWGSL });
    const info = await module.getCompilationInfo();
    const errors = info.messages.filter((m) => m.type === 'error');
    if (errors.length) throw new Error('shadow shader failed to compile:\n' + errors.map((m) => `${m.lineNum}:${m.linePos} ${m.message}`).join('\n'));
    this.pipeline = await this.device.createRenderPipelineAsync({
      label: 'shadow', layout: 'auto',
      vertex: { module, entryPoint: 'vs' },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
      depthStencil: { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'less', depthBias: 2, depthBiasSlopeScale: 2.5, depthBiasClamp: 0.01 },
    });
  }

  private ensureMap(size: number): void {
    if (this.map && this.map.width === size) return;
    this.map?.destroy();
    this.map = this.device.createTexture({
      label: `shadow-map-${size}`, size: [size, size, SHADOW_CASCADES], format: 'depth32float',
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
    });
    this.view = this.map.createView({ dimension: '2d-array' });
    this.layerViews = Array.from({ length: SHADOW_CASCADES }, (_, i) => this.map!.createView({ dimension: '2d', baseArrayLayer: i, arrayLayerCount: 1 }));
    this.generation++;
  }

  /**
   * Render the cascades (or, with `enabled` false, mark shadows off so the
   * shading treats everything as lit). `sceneBounds`: min xyz, max xyz of
   * everything that can cast; `far`: how far from the camera shadows reach.
   */
  encode(
    encoder: GPUCommandEncoder, enabled: boolean, triangles: GPUBuffer, materials: GPUBuffer, triangleCount: number,
    camera: Camera, aspect: number, sunDirection: Vec3, sceneBounds: Float32Array, far: number, size: number,
  ): void {
    const data = new ArrayBuffer(SHADOW_UNIFORM_SIZE);
    const F = new Float32Array(data), U = new Uint32Array(data);
    if (!this.pipeline || !enabled || triangleCount === 0) {
      U[57] = 0;
      this.device.queue.writeBuffer(this.uniforms, 0, data);
      return;
    }
    this.ensureMap(size);
    const { right, up, forward } = camera.basis();
    const fit = fitCascades(
      { position: camera.position, right, up, forward, tanHalfFov: Math.tan((camera.fov * Math.PI) / 360), aspect },
      sunDirection, sceneBounds.subarray(0, 3), sceneBounds.subarray(3, 6), far, size,
    );
    F.set(fit.rows, 0);
    F.set(fit.splits, 48);
    F.set(fit.texelWorld, 52);
    U[56] = SHADOW_CASCADES; U[57] = 1; U[58] = size;
    this.device.queue.writeBuffer(this.uniforms, 0, data);
    const key = bufferKey(triangles);
    if (key !== this.boundKey) {
      this.bindGroups = this.cascadeUniforms.map((buffer) => this.device.createBindGroup({
        label: 'shadow-bg', layout: this.pipeline!.getBindGroupLayout(0),
        entries: [{ binding: 0, resource: { buffer } }, { binding: 1, resource: { buffer: triangles } }],
      }));
      this.boundKey = key;
    }
    for (let i = 0; i < SHADOW_CASCADES; i++) {
      this.device.queue.writeBuffer(this.cascadeUniforms[i], 0, fit.rows.subarray(i * 12, i * 12 + 12));
      const pass = encoder.beginRenderPass({
        label: 'shadow-map',
        colorAttachments: [],
        depthStencilAttachment: { view: this.layerViews[i], depthClearValue: 1, depthLoadOp: 'clear', depthStoreOp: 'store' },
      });
      pass.setPipeline(this.pipeline);
      pass.setBindGroup(0, this.bindGroups[i]);
      pass.draw(triangleCount * 3);
      pass.end();
    }
  }

  destroy(): void {
    this.uniforms.destroy();
    for (const b of this.cascadeUniforms) b.destroy();
    this.map?.destroy();
  }
}
