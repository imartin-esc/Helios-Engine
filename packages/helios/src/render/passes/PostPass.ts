import { postWGSL, POST_WORKGROUP } from '../../shaders/post.wgsl.ts';
import type { FrameBuffers } from '../FrameBuffers.ts';
import type { Vec3 } from '../../math/vec3.ts';
import { createComputePipeline } from '../gpuUtil.ts';

type Entry = 'prepare' | 'downsample' | 'upsample' | 'godRayMask' | 'godRayBlur' | 'flareSource' | 'flareSteady' | 'lensFlare';

/** Bloom levels at most (the coarsest is 1/128 of the render size). */
const MAX_BLOOM_LEVELS = 7;
/** Uniform slots (one per dispatch), 256-byte aligned. */
const SLOT = 256;
const MAX_SLOTS = 8 + 2 * MAX_BLOOM_LEVELS;
/** Bytes of PostParams. */
const PARAMS_SIZE = 80;
/** Taps per god-ray cascade (matches godRayBlur). */
const RAY_TAPS = 32;
/** God-ray source clamp (exposed luminance): keeps the sun disk from swamping the rays. */
const RAY_MAX_LUM = 4;
/** God-ray source weight around the sun: cos(angle)^RAY_FALLOFF (half strength ~12° out). */
const RAY_FALLOFF = 32;
/** Weight falloff along each ray, towards the sun (higher = rays fade faster away from gaps). */
const RAY_DECAY = 5;
/** Lens flare: only light this bright (exposed luminance) flares. */
const FLARE_THRESHOLD = 2;
/** Flare brightness at lensFlare = 1: the fraction of a light's energy that ends up in its ghosts. */
const FLARE_GAIN = 0.002;
/** Weight of each new frame in the flare's running average (about 4 frames). */
const FLARE_BLEND = 0.25;

export interface PostFrame {
  /** Linear exposure multiplier. */
  exposure: number;
  /** Bloom strength 0–1 (0 = off). */
  bloom: number;
  /** God-ray strength (0 = off). */
  godRays: number;
  /** How far rays reach, 0–1 (1 = across the whole screen). */
  godRayLength: number;
  /** Lens flare strength (0 = off). */
  lensFlare: number;
  /** Light seen straight from sources (PathTracePass.directLight), the flare's input; no flare without it. */
  directLight: GPUTexture | null;
  sunDirection: Vec3;
  /** Camera basis and lens, to find the sun on screen. */
  right: Vec3;
  up: Vec3;
  forward: Vec3;
  tanHalfFov: number;
  aspect: number;
}

/** What the present pass needs to composite the effects. */
export interface PostResult {
  bloom: GPUTextureView;
  rays: GPUTextureView;
  flare: GPUTextureView;
  /** Fraction of the image kept (1 - bloom strength). */
  bloomKeep: number;
  /** Weight of the bloom texture (it holds the sum of all levels). */
  bloomWeight: number;
  rayWeight: number;
  flareWeight: number;
  /** Changes whenever the textures are reallocated. */
  generation: number;
}

interface Targets {
  width: number;
  height: number;
  full: GPUTexture;
  down: GPUTexture[];
  up: GPUTexture[];
  mask: GPUTexture;
  raysA: GPUTexture;
  rays: GPUTexture;
  /**
   * Lens flare: thresholded source (1/2), its blur (1/4, then 1/8 with the
   * two previous frames' 1/8 kept, and their minimum), the flare (1/4) and its
   * previous frame. The history textures rotate each frame.
   */
  flareSrc: GPUTexture;
  flareA: GPUTexture;
  flareB: GPUTexture;
  flareBPrev: GPUTexture;
  flareBPrev2: GPUTexture;
  flareSteady: GPUTexture;
  flare: GPUTexture;
  flarePrev: GPUTexture;
  bloomView: GPUTextureView;
  raysView: GPUTextureView;
  flareViews: Map<GPUTexture, GPUTextureView>;
}

/**
 * Bloom, screen-space god rays and lens flare (shaders/post.wgsl.ts). Runs every
 * presented frame on the denoised image; roughly 0.2–0.5 ms at 1440p.
 */
export class PostPass {
  private readonly device: GPUDevice;
  private readonly uniforms: GPUBuffer;
  private readonly slotData = new ArrayBuffer(SLOT * MAX_SLOTS);
  private readonly sampler: GPUSampler;
  private pipelines: Record<Entry, GPUComputePipeline> | null = null;
  private targets: Targets | null = null;
  private bindGroups = new Map<string, GPUBindGroup>();
  private generation = 0;
  /** The previous frame's flare can be blended with (false after resizes or while the flare is off). */
  private flareHistory = false;

  constructor(device: GPUDevice) {
    this.device = device;
    this.uniforms = device.createBuffer({ label: 'post-uniforms', size: SLOT * MAX_SLOTS, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.sampler = device.createSampler({ label: 'post-sampler', magFilter: 'linear', minFilter: 'linear', addressModeU: 'clamp-to-edge', addressModeV: 'clamp-to-edge' });
  }

  async init(): Promise<void> {
    const make = (e: Entry) => createComputePipeline(this.device, `post-${e}`, postWGSL, e);
    const [prepare, downsample, upsample, godRayMask, godRayBlur, flareSource, flareSteady, lensFlare] = await Promise.all(
      (['prepare', 'downsample', 'upsample', 'godRayMask', 'godRayBlur', 'flareSource', 'flareSteady', 'lensFlare'] as Entry[]).map(make),
    );
    this.pipelines = { prepare, downsample, upsample, godRayMask, godRayBlur, flareSource, flareSteady, lensFlare };
  }

  encode(encoder: GPUCommandEncoder, fb: FrameBuffers, f: PostFrame): PostResult {
    const t = this.ensureTargets(fb.width, fb.height);
    const bloom = Math.min(1, Math.max(0, f.bloom));
    const levels = t.down.length;
    const sun = this.sunOnScreen(f);
    const rays = f.godRays > 0 && sun.fade > 0 ? f.godRays * sun.fade : 0;
    // Same size as this frame's image, or the flare waits for the path tracer to catch up.
    const directOk = !!f.directLight && f.directLight.width === fb.width && f.directLight.height === fb.height;
    const flare = directOk ? Math.max(0, f.lensFlare) : 0;
    const result: PostResult = {
      bloom: t.bloomView,
      rays: t.raysView,
      flare: t.flareViews.get(t.flare)!,
      bloomKeep: 1 - bloom,
      bloomWeight: bloom / levels,
      rayWeight: rays,
      flareWeight: flare * FLARE_GAIN,
      generation: this.generation,
    };
    if (!this.pipelines || (bloom <= 0 && rays <= 0 && flare <= 0)) {
      result.bloomKeep = 1;
      result.bloomWeight = 0;
      result.rayWeight = 0;
      result.flareWeight = 0;
      this.flareHistory = false;
      return result;
    }

    // Uniform slots, one per dispatch.
    const F = new Float32Array(this.slotData), U = new Uint32Array(this.slotData);
    let slot = 0;
    const param = (src: [number, number], dst: [number, number], p: { karis?: boolean; logRange?: number; decay?: number; tapOffset?: number; blend?: number } = {}) => {
      const o = (slot * SLOT) / 4;
      U[o] = src[0]; U[o + 1] = src[1]; U[o + 2] = dst[0]; U[o + 3] = dst[1];
      F[o + 4] = f.exposure;
      U[o + 5] = p.karis ? 1 : 0;
      F[o + 6] = RAY_MAX_LUM;
      F[o + 7] = p.decay ?? 0;
      F[o + 8] = sun.uv[0]; F[o + 9] = sun.uv[1];
      F[o + 10] = p.logRange ?? 0;
      F[o + 11] = RAY_FALLOFF;
      F.set(f.sunDirection, o + 12);
      F[o + 15] = p.tapOffset ?? 0;
      F[o + 16] = FLARE_THRESHOLD;
      F[o + 17] = f.aspect;
      F[o + 18] = p.blend ?? 1;
      return slot++;
    };

    const pass = encoder.beginComputePass({ label: 'post' });
    const run = (entry: Entry, s: number, size: [number, number], res: { src?: GPUTexture; dst: GPUTexture; add?: GPUTexture; add2?: GPUTexture; direct?: GPUTexture }) => {
      const pipeline = this.pipelines![entry];
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, this.bindGroup(entry, s, fb, res));
      pass.dispatchWorkgroups(Math.ceil(size[0] / POST_WORKGROUP), Math.ceil(size[1] / POST_WORKGROUP));
    };
    const size = (tex: GPUTexture): [number, number] => [tex.width, tex.height];
    const full = size(t.full);

    run('prepare', param(full, full), full, { dst: t.full });
    if (bloom > 0) {
      let prev = t.full;
      t.down.forEach((d, i) => {
        run('downsample', param(size(prev), size(d), { karis: i === 0 }), size(d), { src: prev, dst: d });
        prev = d;
      });
      for (let i = levels - 2; i >= 0; i--) {
        const coarser = i === levels - 2 ? t.down[i + 1] : t.up[i + 1];
        run('upsample', param(size(coarser), size(t.up[i])), size(t.up[i]), { src: coarser, dst: t.up[i], add: t.down[i] });
      }
    }
    if (rays > 0) {
      const half = size(t.mask);
      // Reach 1 zooms down to 2% of the distance to the sun: the rays span the whole screen.
      const reach = Math.min(1, Math.max(0.01, f.godRayLength));
      const logRange = -Math.log(1 - 0.98 * reach);
      run('godRayMask', param(full, half), half, { src: t.full, dst: t.mask });
      run('godRayBlur', param(half, half, { logRange: logRange / RAY_TAPS, tapOffset: 0.5 }), half, { src: t.mask, dst: t.raysA });
      run('godRayBlur', param(half, half, { logRange, decay: RAY_DECAY }), half, { src: t.raysA, dst: t.rays });
    }
    if (flare > 0) {
      run('flareSource', param(full, size(t.flareSrc)), size(t.flareSrc), { direct: f.directLight!, dst: t.flareSrc });
      run('downsample', param(size(t.flareSrc), size(t.flareA)), size(t.flareA), { src: t.flareSrc, dst: t.flareA });
      [t.flareB, t.flareBPrev, t.flareBPrev2] = [t.flareBPrev2, t.flareB, t.flareBPrev];
      [t.flare, t.flarePrev] = [t.flarePrev, t.flare];
      const blend = this.flareHistory ? FLARE_BLEND : 1;
      run('downsample', param(size(t.flareA), size(t.flareB)), size(t.flareB), { src: t.flareA, dst: t.flareB });
      run('flareSteady', param(size(t.flareB), size(t.flareB), { blend }), size(t.flareB), { src: t.flareB, dst: t.flareSteady, add: t.flareBPrev, add2: t.flareBPrev2 });
      run('lensFlare', param(size(t.flareSteady), size(t.flare), { blend }), size(t.flare), { src: t.flareSteady, dst: t.flare, add: t.flarePrev });
      result.flare = t.flareViews.get(t.flare)!;
      this.flareHistory = true;
    } else {
      result.flareWeight = 0;
      this.flareHistory = false;
    }
    pass.end();
    this.device.queue.writeBuffer(this.uniforms, 0, this.slotData, 0, slot * SLOT);
    if (bloom <= 0) { result.bloomKeep = 1; result.bloomWeight = 0; }
    return result;
  }

  /** The sun's position in render UV and how much to show the rays (fades out as it leaves the screen or goes behind). */
  private sunOnScreen(f: PostFrame): { uv: [number, number]; fade: number } {
    const d = f.sunDirection;
    const dot = (a: Vec3) => a[0] * d[0] + a[1] * d[1] + a[2] * d[2];
    const z = dot(f.forward);
    if (z <= 1e-3 || d[1] < -0.05) return { uv: [0.5, 0.5], fade: 0 };
    const nx = dot(f.right) / z / (f.tanHalfFov * f.aspect);
    const ny = dot(f.up) / z / f.tanHalfFov;
    const off = Math.max(Math.abs(nx), Math.abs(ny));
    // Full strength while on screen, gone 1.5 screen widths out; fades in as the sun rises.
    const fade = Math.min(1, Math.max(0, 1 - (off - 1) / 1.5)) * Math.min(1, z / 0.2) * Math.min(1, Math.max(0, (d[1] + 0.05) / 0.1));
    return { uv: [0.5 + 0.5 * nx, 0.5 - 0.5 * ny], fade };
  }

  private ensureTargets(width: number, height: number): Targets {
    if (this.targets && this.targets.width === width && this.targets.height === height) return this.targets;
    this.destroyTargets();
    const tex = (label: string, w: number, h: number) =>
      this.device.createTexture({
        label, size: [Math.max(1, w), Math.max(1, h)], format: 'rgba16float',
        usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_SRC,
      });
    const down: GPUTexture[] = [];
    const up: GPUTexture[] = [];
    let w = width, h = height;
    while (down.length < MAX_BLOOM_LEVELS && (down.length < 2 || Math.min(w, h) >= 16)) {
      w = Math.ceil(w / 2); h = Math.ceil(h / 2);
      down.push(tex(`bloom-down-${down.length}`, w, h));
      up.push(tex(`bloom-up-${up.length}`, w, h));
    }
    const hw = Math.ceil(width / 2), hh = Math.ceil(height / 2);
    const qw = Math.ceil(hw / 2), qh = Math.ceil(hh / 2);
    const rays = tex('godrays', hw, hh);
    const flare = tex('flare', qw, qh), flarePrev = tex('flare-prev', qw, qh);
    this.targets = {
      width, height, down, up, rays, flare, flarePrev,
      full: tex('post-full', width, height),
      mask: tex('godrays-mask', hw, hh),
      raysA: tex('godrays-a', hw, hh),
      flareSrc: tex('flare-src', hw, hh),
      flareA: tex('flare-a', qw, qh),
      flareB: tex('flare-b', Math.ceil(qw / 2), Math.ceil(qh / 2)),
      flareBPrev: tex('flare-b-prev', Math.ceil(qw / 2), Math.ceil(qh / 2)),
      flareBPrev2: tex('flare-b-prev2', Math.ceil(qw / 2), Math.ceil(qh / 2)),
      flareSteady: tex('flare-steady', Math.ceil(qw / 2), Math.ceil(qh / 2)),
      bloomView: up[0].createView(),
      raysView: rays.createView(),
      flareViews: new Map([flare, flarePrev].map((x) => [x, x.createView()])),
    };
    this.bindGroups.clear();
    this.generation++;
    this.flareHistory = false;
    return this.targets;
  }

  private bindGroup(entry: Entry, slot: number, fb: FrameBuffers, res: { src?: GPUTexture; dst: GPUTexture; add?: GPUTexture; add2?: GPUTexture; direct?: GPUTexture }): GPUBindGroup {
    // The source buffers alternate with the frame parity, so they are part of the key.
    const key = [entry, slot, res.src?.label, res.dst.label, res.add?.label, res.add2?.label, res.direct?.label, entry === 'godRayMask' ? fb.parity : '', entry === 'prepare' ? 'o' : ''].join('|');
    let bg = this.bindGroups.get(key);
    if (!bg) {
      const entries: GPUBindGroupEntry[] = [
        { binding: 0, resource: { buffer: this.uniforms, offset: slot * SLOT, size: PARAMS_SIZE } },
        { binding: 5, resource: res.dst.createView() },
      ];
      if (entry === 'prepare') entries.push({ binding: 1, resource: { buffer: fb.output } });
      // The current frame's G-buffer was written to this parity before the swap.
      if (entry === 'godRayMask') entries.push({ binding: 2, resource: { buffer: fb.gbufferPrevious } });
      if (res.src) entries.push({ binding: 3, resource: res.src.createView() });
      if (entry === 'downsample' || entry === 'upsample' || entry === 'godRayBlur' || entry === 'lensFlare') entries.push({ binding: 4, resource: this.sampler });
      if (res.add) entries.push({ binding: 6, resource: res.add.createView() });
      if (res.add2) entries.push({ binding: 7, resource: res.add2.createView() });
      if (res.direct) entries.push({ binding: 8, resource: res.direct.createView() });
      bg = this.device.createBindGroup({ label: `post-${entry}-${slot}`, layout: this.pipelines![entry].getBindGroupLayout(0), entries });
      this.bindGroups.set(key, bg);
    }
    return bg;
  }

  private destroyTargets(): void {
    const t = this.targets;
    if (!t) return;
    for (const x of [t.full, ...t.down, ...t.up, t.mask, t.raysA, t.rays, t.flareSrc, t.flareA, t.flareB, t.flareBPrev, t.flareBPrev2, t.flareSteady, t.flare, t.flarePrev]) x.destroy();
    this.targets = null;
  }

  destroy(): void {
    this.destroyTargets();
    this.uniforms.destroy();
  }
}
