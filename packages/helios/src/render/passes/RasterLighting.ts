import { pathtraceWGSL, PATHTRACE_WORKGROUP, GLASS_MIP_LEVELS } from '../../shaders/pathtrace.wgsl.ts';

/** GPUShaderStage.COMPUTE (a literal: the global does not exist outside the browser, where this module is also imported). */
const C = 0x4;
type Kernel = 'rasterPrepass' | 'rasterAO' | 'rasterMain' | 'rasterGlass';
const KERNELS: Kernel[] = ['rasterPrepass', 'rasterAO', 'rasterMain', 'rasterGlass'];

/**
 * Bindings of the raster lighting kernels (shaders/pathtrace.wgsl.ts). One
 * explicit layout for all four: they read and write the same per-pixel
 * textures in turn, which one bind group may not hold as both input and
 * output, so each kernel gets its own bind group with small placeholder
 * textures in the slots it does not use.
 */
const LAYOUT: GPUBindGroupLayoutEntry[] = [
  { binding: 0, visibility: C, buffer: { type: 'uniform' } },
  ...[1, 2, 3, 4, 9].map((binding) => ({ binding, visibility: C, buffer: { type: 'read-only-storage' as const } })),
  ...[5, 6, 8].map((binding) => ({ binding, visibility: C, buffer: { type: 'storage' as const } })),
  { binding: 10, visibility: C, buffer: { type: 'uniform' } },
  { binding: 11, visibility: C, texture: { sampleType: 'float', viewDimension: '3d' } },
  { binding: 12, visibility: C, sampler: { type: 'filtering' } },
  { binding: 13, visibility: C, texture: { sampleType: 'float', viewDimension: '2d-array' } },
  { binding: 14, visibility: C, sampler: { type: 'filtering' } },
  { binding: 15, visibility: C, texture: { sampleType: 'unfilterable-float' } },
  { binding: 16, visibility: C, texture: { sampleType: 'uint' } },
  { binding: 17, visibility: C, texture: { sampleType: 'uint' } },
  { binding: 18, visibility: C, buffer: { type: 'uniform' } },
  { binding: 19, visibility: C, texture: { sampleType: 'float' } },
  { binding: 20, visibility: C, texture: { sampleType: 'float' } },
  { binding: 21, visibility: C, sampler: { type: 'filtering' } },
  { binding: 25, visibility: C, storageTexture: { access: 'write-only', format: 'rgba32float' } },
  { binding: 26, visibility: C, texture: { sampleType: 'depth', viewDimension: '2d-array' } },
  { binding: 27, visibility: C, sampler: { type: 'comparison' } },
  { binding: 28, visibility: C, buffer: { type: 'uniform' } },
  { binding: 29, visibility: C, texture: { sampleType: 'uint' } },
  { binding: 30, visibility: C, texture: { sampleType: 'unfilterable-float' } },
  { binding: 32, visibility: C, texture: { sampleType: 'unfilterable-float' } },
  { binding: 33, visibility: C, storageTexture: { access: 'write-only', format: 'rgba32float' } },
  { binding: 35, visibility: C, storageTexture: { access: 'write-only', format: 'r32float' } },
  { binding: 36, visibility: C, storageTexture: { access: 'write-only', format: 'rgba16float' } },
  { binding: 37, visibility: C, texture: { sampleType: 'float' } },
];

/** Format of each per-pixel slot (30–37), for the placeholders. */
const SLOT_FORMAT: Record<number, GPUTextureFormat> = {
  30: 'rgba32float', 32: 'r32float', 33: 'rgba32float', 35: 'r32float', 36: 'rgba16float', 37: 'rgba16float',
};

const mipWGSL = /* wgsl */ `
@group(0) @binding(0) var src: texture_2d<f32>;
@group(0) @binding(1) var dst: texture_storage_2d<rgba16float, write>;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let size = textureDimensions(dst);
  if (any(id.xy >= size)) { return; }
  let last = textureDimensions(src) - 1u;
  var sum = vec4f(0.0);
  for (var k = 0u; k < 4u; k++) {
    sum += textureLoad(src, min(id.xy * 2u + vec2u(k & 1u, k >> 1u), last), 0);
  }
  textureStore(dst, id.xy, sum * 0.25);
}
`;

/**
 * Per-pixel targets and kernels of raster lighting (RenderSettings.shading =
 * 'raster'): opaque surface prepass, ambient occlusion, shading, a mip chain
 * of the opaque image and the glass composite. PathTracePass supplies the
 * shared bindings (scene, sky, probes, shadows, visibility).
 */
export class RasterLighting {
  private readonly device: GPUDevice;
  private layout: GPUBindGroupLayout | null = null;
  private pipelines: Partial<Record<Kernel, GPUComputePipeline>> = {};
  private mipPipeline: GPUComputePipeline | null = null;
  private targets: { pos: GPUTexture; ao: GPUTexture; color: GPUTexture; mipViews: GPUTextureView[] } | null = null;
  private readonly dummies = new Map<number, GPUTextureView>();
  private groups = new Map<string, GPUBindGroup[]>();
  private mipGroups: GPUBindGroup[] = [];

  constructor(device: GPUDevice) {
    this.device = device;
  }

  async init(): Promise<void> {
    const d = this.device;
    this.layout = d.createBindGroupLayout({ label: 'raster-lighting', entries: LAYOUT });
    const pipelineLayout = d.createPipelineLayout({ bindGroupLayouts: [this.layout] });
    const module = d.createShaderModule({ label: 'pathtrace-raster.wgsl', code: pathtraceWGSL });
    const info = await module.getCompilationInfo();
    const errors = info.messages.filter((m) => m.type === 'error');
    if (errors.length) throw new Error('raster lighting shader failed to compile:\n' + errors.map((m) => `${m.lineNum}:${m.linePos} ${m.message}`).join('\n'));
    const made = await Promise.all(KERNELS.map((k) => d.createComputePipelineAsync({ label: k, layout: pipelineLayout, compute: { module, entryPoint: k } })));
    KERNELS.forEach((k, i) => (this.pipelines[k] = made[i]));
    const mipModule = d.createShaderModule({ label: 'raster-mip.wgsl', code: mipWGSL });
    this.mipPipeline = await d.createComputePipelineAsync({ label: 'raster-mip', layout: 'auto', compute: { module: mipModule, entryPoint: 'main' } });
  }

  get ready(): boolean {
    return !!this.mipPipeline && KERNELS.every((k) => this.pipelines[k]);
  }

  private dummy(binding: number): GPUTextureView {
    let v = this.dummies.get(binding);
    if (!v) {
      const t = this.device.createTexture({
        label: `raster-placeholder-${binding}`, size: [1, 1], format: SLOT_FORMAT[binding],
        usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.STORAGE_BINDING,
      });
      this.dummies.set(binding, (v = t.createView()));
    }
    return v;
  }

  private ensureTargets(width: number, height: number): void {
    const t = this.targets;
    if (t && t.pos.width === width && t.pos.height === height) return;
    if (t) for (const x of [t.pos, t.ao, t.color]) x.destroy();
    const make = (label: string, format: GPUTextureFormat, mips = 1) => this.device.createTexture({
      label, size: [width, height], format, mipLevelCount: mips,
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.STORAGE_BINDING,
    });
    const mips = Math.max(1, Math.min(GLASS_MIP_LEVELS, Math.floor(Math.log2(Math.min(width, height))) + 1));
    const color = make('raster-opaque-color', 'rgba16float', mips);
    this.targets = {
      pos: make('raster-surface-pos', 'rgba32float'),
      ao: make('raster-ao', 'r32float'),
      color,
      mipViews: Array.from({ length: mips }, (_, i) => color.createView({ baseMipLevel: i, mipLevelCount: 1 })),
    };
    this.groups.clear();
    this.mipGroups = [];
    for (let i = 1; i < mips; i++) {
      this.mipGroups.push(this.device.createBindGroup({
        label: `raster-mip-${i}`, layout: this.mipPipeline!.getBindGroupLayout(0),
        entries: [{ binding: 0, resource: this.targets.mipViews[i - 1] }, { binding: 1, resource: this.targets.mipViews[i] }],
      }));
    }
  }

  /**
   * Encode the raster lighting kernels. `shared` holds bindings 0–29 (all but
   * the per-pixel slots), identified by `key` for caching.
   */
  encode(encoder: GPUCommandEncoder, width: number, height: number, shared: GPUBindGroupEntry[], key: string): void {
    if (!this.ready) return;
    this.ensureTargets(width, height);
    const t = this.targets!;
    let groups = this.groups.get(key);
    if (!groups) {
      if (this.groups.size > 8) this.groups.clear();
      const real: Record<Kernel, Record<number, GPUTextureView>> = {
        rasterPrepass: { 33: t.pos.createView() },
        rasterAO: { 30: t.pos.createView(), 35: t.ao.createView() },
        rasterMain: { 32: t.ao.createView(), 36: t.mipViews[0] },
        rasterGlass: { 30: t.pos.createView(), 37: t.color.createView() },
      };
      groups = KERNELS.map((k) => this.device.createBindGroup({
        label: `${k}-bg`, layout: this.layout!,
        entries: [...shared, ...[30, 32, 33, 35, 36, 37].map((b) => ({ binding: b, resource: real[k][b] ?? this.dummy(b) }))],
      }));
      this.groups.set(key, groups);
    }
    const wx = Math.ceil(width / PATHTRACE_WORKGROUP), wy = Math.ceil(height / PATHTRACE_WORKGROUP);
    const pass = encoder.beginComputePass({ label: 'raster-lighting' });
    KERNELS.forEach((k, i) => {
      if (k === 'rasterGlass') {
        // Blur chain of the opaque image for rough glass.
        pass.setPipeline(this.mipPipeline!);
        this.mipGroups.forEach((g, m) => {
          pass.setBindGroup(0, g);
          pass.dispatchWorkgroups(Math.ceil(Math.max(1, width >> (m + 1)) / 8), Math.ceil(Math.max(1, height >> (m + 1)) / 8));
        });
      }
      pass.setPipeline(this.pipelines[k]!);
      pass.setBindGroup(0, groups![i]);
      pass.dispatchWorkgroups(wx, wy);
    });
    pass.end();
  }

  destroy(): void {
    const t = this.targets;
    if (t) for (const x of [t.pos, t.ao, t.color]) x.destroy();
  }
}
