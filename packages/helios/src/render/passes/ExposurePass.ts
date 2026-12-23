import type { FrameBuffers } from '../FrameBuffers.ts';
import { createComputePipeline, bufferKey } from '../gpuUtil.ts';

/** Histogram bins over log2(luminance) from LOG_MIN to LOG_MAX. */
export const EXPOSURE_BINS = 64;
export const EXPOSURE_LOG_MIN = -14;
export const EXPOSURE_LOG_MAX = 18;

const WG = 16;

/**
 * Luminance histogram of the rendered image (linear, before exposure), every
 * second pixel in each direction, weighted towards the centre of the frame
 * (weight 1 at the corners to 4 in the middle). Pixels darker than
 * 2^LOG_MIN fall in the first bin.
 */
const exposureWGSL = /* wgsl */ `
struct Params { size: vec2u, pad: vec2u }

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> image: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> histogram: array<atomic<u32>, ${EXPOSURE_BINS}>;

var<workgroup> local: array<atomic<u32>, ${EXPOSURE_BINS}>;

@compute @workgroup_size(${WG}, ${WG})
fn main(@builtin(global_invocation_id) id: vec3u, @builtin(local_invocation_index) li: u32) {
  if (li < ${EXPOSURE_BINS}u) { atomicStore(&local[li], 0u); }
  workgroupBarrier();
  let p = id.xy * 2u;
  if (all(p < params.size)) {
    let v = image[p.y * params.size.x + p.x];
    let c = v.rgb / max(v.a, 1.0);
    let l = dot(c, vec3f(0.2126, 0.7152, 0.0722));
    if (l == l) {
      let t = (log2(max(l, 1e-9)) - ${EXPOSURE_LOG_MIN}.0) / ${EXPOSURE_LOG_MAX - EXPOSURE_LOG_MIN}.0;
      let bin = u32(clamp(t, 0.0, 0.9999) * ${EXPOSURE_BINS}.0);
      // Centre weighting: 4 in the middle, falling to 1 at the corners.
      let d = (vec2f(p) / vec2f(params.size) - 0.5) * 2.0;
      let w = 1u + u32(round(3.0 * max(0.0, 1.0 - dot(d, d) * 0.5)));
      atomicAdd(&local[bin], w);
    }
  }
  workgroupBarrier();
  if (li < ${EXPOSURE_BINS}u) {
    let n = atomicLoad(&local[li]);
    if (n > 0u) { atomicAdd(&histogram[li], n); }
  }
}
`;

/**
 * Meters the rendered image for auto exposure. The histogram is read back
 * asynchronously, so results lag a frame or two (fine for exposure, which
 * adapts over a fraction of a second anyway).
 */
export class ExposurePass {
  private readonly device: GPUDevice;
  private pipeline: GPUComputePipeline | null = null;
  private readonly uniforms: GPUBuffer;
  private readonly histogram: GPUBuffer;
  private readonly readback: GPUBuffer;
  private bindGroup: GPUBindGroup | null = null;
  private boundKey = '';
  private queued = false;
  private pending = false;
  /** Latest histogram (weighted pixel counts per bin), or null before the first readback. */
  latest: Uint32Array | null = null;
  /** Increments with every new histogram. */
  version = 0;

  constructor(device: GPUDevice) {
    this.device = device;
    this.uniforms = device.createBuffer({ label: 'exposure-params', size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.histogram = device.createBuffer({ label: 'exposure-histogram', size: EXPOSURE_BINS * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
    this.readback = device.createBuffer({ label: 'exposure-readback', size: EXPOSURE_BINS * 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  }

  async init(): Promise<void> {
    this.pipeline = await createComputePipeline(this.device, 'exposure-histogram', exposureWGSL, 'main');
  }

  /** Histogram the displayed image (unless the previous readback is still in flight). */
  encode(encoder: GPUCommandEncoder, fb: FrameBuffers): void {
    if (!this.pipeline || this.pending) return;
    const key = bufferKey(fb.output);
    if (!this.bindGroup || key !== this.boundKey) {
      this.bindGroup = this.device.createBindGroup({
        label: 'exposure-bg',
        layout: this.pipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: this.uniforms } },
          { binding: 1, resource: { buffer: fb.output } },
          { binding: 2, resource: { buffer: this.histogram } },
        ],
      });
      this.boundKey = key;
    }
    this.device.queue.writeBuffer(this.uniforms, 0, new Uint32Array([fb.width, fb.height, 0, 0]));
    encoder.clearBuffer(this.histogram);
    const pass = encoder.beginComputePass({ label: 'exposure-histogram' });
    pass.setPipeline(this.pipeline);
    pass.setBindGroup(0, this.bindGroup);
    pass.dispatchWorkgroups(Math.ceil(fb.width / 2 / WG), Math.ceil(fb.height / 2 / WG));
    pass.end();
    encoder.copyBufferToBuffer(this.histogram, 0, this.readback, 0, EXPOSURE_BINS * 4);
    this.queued = true;
  }

  /** Call after submitting the frame: starts the readback if a histogram was encoded. */
  afterSubmit(): void {
    if (!this.queued) return;
    this.queued = false;
    this.pending = true;
    this.readback.mapAsync(GPUMapMode.READ).then(
      () => {
        this.latest = new Uint32Array(this.readback.getMappedRange().slice(0));
        this.readback.unmap();
        this.version++;
        this.pending = false;
      },
      () => {
        this.pending = false;
      },
    );
  }

  destroy(): void {
    this.uniforms.destroy();
    this.histogram.destroy();
    this.readback.destroy();
  }
}

/**
 * Average log2 luminance of a histogram between two percentiles of its
 * (weighted) pixels: the band a light meter cares about, ignoring the darkest
 * shadows and the brightest highlights (the sun, sky, lamps). Null if empty.
 */
export function meterHistogram(bins: ArrayLike<number>, low = 0.4, high = 0.95): number | null {
  let total = 0;
  for (let i = 0; i < bins.length; i++) total += bins[i];
  if (total <= 0) return null;
  const width = (EXPOSURE_LOG_MAX - EXPOSURE_LOG_MIN) / bins.length;
  const a = low * total, b = high * total;
  let below = 0, sum = 0, weight = 0;
  for (let i = 0; i < bins.length; i++) {
    // Part of this bin that lies between the percentiles.
    const lo = Math.max(below, a), hi = Math.min(below + bins[i], b);
    if (hi > lo) {
      sum += (hi - lo) * (EXPOSURE_LOG_MIN + (i + 0.5) * width);
      weight += hi - lo;
    }
    below += bins[i];
  }
  return weight > 0 ? sum / weight : null;
}
