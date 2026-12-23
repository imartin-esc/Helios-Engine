import { PROBE_IRRADIANCE_TEXELS, PROBE_DISTANCE_TEXELS, PROBE_MAX_RAYS, PROBE_UNIFORM_SIZE } from '../shaders/pathtrace.wgsl.ts';

export interface ProbeGrid {
  origin: [number, number, number];
  spacing: [number, number, number];
  counts: [number, number, number];
}

/** Most probes along one axis. */
const MAX_PER_AXIS = 128;
/** Fraction of the old value a probe texel keeps each frame (≈ 33-frame memory). */
const HYSTERESIS = 0.97;

/**
 * Regular grid of at most `budget` probes over a box, spaced about equally
 * on every axis. Axes thinner than the spacing (a flat floor) still get two
 * layers, one spacing apart and centred on the box, so a lookup always has a
 * cell of 8 probes around it.
 */
export function fitProbeGrid(min: ArrayLike<number>, max: ArrayLike<number>, budget: number): ProbeGrid {
  const extent = [0, 1, 2].map((a) => Math.max(max[a] - min[a], 1e-3));
  let s = Math.cbrt((extent[0] * extent[1] * extent[2]) / Math.max(8, budget));
  let counts: number[] = [];
  for (let iter = 0; iter < 200; iter++) {
    counts = extent.map((e) => Math.min(MAX_PER_AXIS, Math.max(2, Math.floor(e / s) + 1)));
    if (counts[0] * counts[1] * counts[2] <= Math.max(8, budget)) break;
    s *= 1.05;
  }
  const origin = [0, 0, 0] as [number, number, number];
  const spacing = [0, 0, 0] as [number, number, number];
  for (let a = 0; a < 3; a++) {
    const span = Math.max(extent[a], s * (counts[a] - 1));
    spacing[a] = span / (counts[a] - 1);
    origin[a] = (min[a] + max[a]) / 2 - span / 2;
  }
  return { origin, spacing, counts: counts as [number, number, number] };
}

/**
 * Box the probes should cover: where the scene's triangles are, between the
 * 1st and 99th percentile of their centres on each axis, padded by 5%. A few
 * huge triangles (a ground plane forty times the model's size) would
 * otherwise stretch the grid until its probes were metres apart and mostly
 * out in the open. Surfaces outside the box use the nearest edge probes.
 * `triangles` holds `stride` floats per triangle with its vertices at 0, 4
 * and 8 (the GPU layout). Returns min xyz, max xyz.
 */
export function probeBounds(triangles: Float32Array, count: number, stride: number): Float32Array {
  const out = new Float32Array(6);
  const BINS = 1024;
  for (let a = 0; a < 3; a++) {
    let lo = Infinity, hi = -Infinity;
    for (let i = 0; i < count; i++) {
      const o = i * stride + a;
      const c = (triangles[o] + triangles[o + 4] + triangles[o + 8]) / 3;
      if (c < lo) lo = c;
      if (c > hi) hi = c;
    }
    const hist = new Uint32Array(BINS);
    const scale = hi > lo ? (BINS - 1) / (hi - lo) : 0;
    for (let i = 0; i < count; i++) {
      const o = i * stride + a;
      hist[Math.floor(((triangles[o] + triangles[o + 4] + triangles[o + 8]) / 3 - lo) * scale)]++;
    }
    const cut = Math.floor(count * 0.01);
    let b0 = 0, b1 = BINS - 1, acc = 0;
    while (b0 < BINS - 1 && acc + hist[b0] <= cut) acc += hist[b0++];
    acc = 0;
    while (b1 > 0 && acc + hist[b1] <= cut) acc += hist[b1--];
    const step = scale > 0 ? 1 / scale : 0;
    let mn = lo + b0 * step, mx = lo + (b1 + 1) * step;
    // Few triangles: no percentiles to speak of, keep everything.
    if (count < 200) { mn = lo; mx = hi; }
    // Extend to whole vertices (the centres sit inside the triangles), then pad.
    let vlo = Infinity, vhi = -Infinity;
    for (let i = 0; i < count; i++) {
      const o = i * stride + a;
      const c = (triangles[o] + triangles[o + 4] + triangles[o + 8]) / 3;
      if (c < mn || c > mx) continue;
      vlo = Math.min(vlo, triangles[o], triangles[o + 4], triangles[o + 8]);
      vhi = Math.max(vhi, triangles[o], triangles[o + 4], triangles[o + 8]);
    }
    // Huge triangles inside the band (the ground plane again) must not re-stretch it.
    vlo = Math.max(vlo, mn - (mx - mn) * 0.25);
    vhi = Math.min(vhi, mx + (mx - mn) * 0.25);
    const pad = (vhi - vlo) * 0.05;
    out[a] = vlo - pad;
    out[a + 3] = vhi + pad;
  }
  return out;
}

/**
 * GPU side of the irradiance probe volume (see "probe volume" in
 * shaders/pathtrace.wgsl.ts): the grid uniform, ping-ponged irradiance and
 * distance atlases, and the per-frame ray buffer. PathTracePass dispatches
 * the probe kernels and binds these.
 */
export class ProbeVolume {
  private readonly device: GPUDevice;
  readonly uniforms: GPUBuffer;
  readonly sampler: GPUSampler;
  private readonly data = new ArrayBuffer(PROBE_UNIFORM_SIZE);
  private irradiance: GPUTexture[] = [];
  private distance: GPUTexture[] = [];
  irradianceViews: GPUTextureView[] = [];
  distanceViews: GPUTextureView[] = [];
  rays: GPUBuffer | null = null;
  grid: ProbeGrid = { origin: [0, 0, 0], spacing: [1, 1, 1], counts: [2, 2, 2] };
  rayCount = 1;
  enabled = false;
  /** Which atlas this frame writes (and the camera pass reads). */
  parity = 0;
  /** Changes whenever resources are recreated (for bind-group caching). */
  generation = 0;
  private key = '';
  private reset = true;

  constructor(device: GPUDevice) {
    this.device = device;
    this.uniforms = device.createBuffer({ label: 'probe-grid', size: PROBE_UNIFORM_SIZE, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.sampler = device.createSampler({ label: 'probe-atlas', magFilter: 'linear', minFilter: 'linear', addressModeU: 'clamp-to-edge', addressModeV: 'clamp-to-edge' });
    this.configure(null, 0, 1);
  }

  get count(): number {
    const c = this.grid.counts;
    return c[0] * c[1] * c[2];
  }

  get tileCols(): number {
    return Math.ceil(Math.sqrt(this.count));
  }

  /**
   * Fit the grid to the scene bounds (min xyz, max xyz) with at most `budget`
   * probes (0 = off: a minimal volume stays bound) and `rays` rays each per
   * frame. Resources are rebuilt, and the probes restart, only on change.
   */
  configure(bounds: Float32Array | null, budget: number, rays: number): void {
    const on = !!bounds && budget > 0;
    const r = Math.min(PROBE_MAX_RAYS, Math.max(16, Math.round(rays)));
    const key = on ? `${Array.from(bounds!).join(',')}|${budget}|${r}` : 'off';
    if (key === this.key) return;
    this.key = key;
    this.enabled = on;
    this.grid = on ? fitProbeGrid(bounds!.subarray(0, 3), bounds!.subarray(3, 6), budget) : { origin: [0, 0, 0], spacing: [1, 1, 1], counts: [2, 2, 2] };
    this.rayCount = on ? r : 16;
    for (const t of [...this.irradiance, ...this.distance]) t.destroy();
    this.rays?.destroy();
    const cols = this.tileCols, rows = Math.ceil(this.count / cols);
    const atlas = (label: string, n: number) => this.device.createTexture({
      label, size: [cols * (n + 2), rows * (n + 2)], format: 'rgba16float',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.STORAGE_BINDING,
    });
    this.irradiance = [0, 1].map((i) => atlas(`probe-irradiance-${i}`, PROBE_IRRADIANCE_TEXELS));
    this.distance = [0, 1].map((i) => atlas(`probe-distance-${i}`, PROBE_DISTANCE_TEXELS));
    this.irradianceViews = this.irradiance.map((t) => t.createView());
    this.distanceViews = this.distance.map((t) => t.createView());
    this.rays = this.device.createBuffer({ label: 'probe-rays', size: this.count * this.rayCount * 16, usage: GPUBufferUsage.STORAGE });
    this.reset = true;
    this.generation++;
  }

  /** Start the probes over (e.g. the scene's materials changed beyond recognition). */
  restart(): void {
    this.reset = true;
  }

  /** Write this frame's uniforms and flip the atlases. Call once per frame before dispatching. */
  beginFrame(): void {
    this.parity ^= 1;
    const F = new Float32Array(this.data), U = new Uint32Array(this.data);
    const g = this.grid;
    F.set(g.origin, 0); U[3] = this.rayCount;
    F.set(g.spacing, 4); F[7] = HYSTERESIS;
    U.set(g.counts, 8); U[11] = this.enabled ? 1 : 0;
    const rot = randomRotation();
    F.set(rot.slice(0, 3), 12); F.set(rot.slice(3, 6), 16); F.set(rot.slice(6, 9), 20);
    F[24] = 1.5 * Math.hypot(...g.spacing); U[25] = this.tileCols; U[26] = this.reset ? 1 : 0;
    this.device.queue.writeBuffer(this.uniforms, 0, this.data);
    this.reset = false;
  }

  destroy(): void {
    this.uniforms.destroy();
    for (const t of [...this.irradiance, ...this.distance]) t.destroy();
    this.rays?.destroy();
  }
}

/** Uniformly random rotation matrix (columns), from a random unit quaternion (Shoemake). */
function randomRotation(): number[] {
  const u1 = Math.random(), u2 = Math.random() * 2 * Math.PI, u3 = Math.random() * 2 * Math.PI;
  const a = Math.sqrt(1 - u1), b = Math.sqrt(u1);
  const [x, y, z, w] = [a * Math.sin(u2), a * Math.cos(u2), b * Math.sin(u3), b * Math.cos(u3)];
  return [
    1 - 2 * (y * y + z * z), 2 * (x * y + z * w), 2 * (x * z - y * w),
    2 * (x * y - z * w), 1 - 2 * (x * x + z * z), 2 * (y * z + x * w),
    2 * (x * z + y * w), 2 * (y * z - x * w), 1 - 2 * (x * x + y * y),
  ];
}
