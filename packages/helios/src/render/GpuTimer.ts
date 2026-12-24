/** Most passes timed per frame (each uses two timestamps). */
const MAX_PASSES = 48;

/**
 * GPU time per render pass, from timestamp queries ('timestamp-query'
 * feature; does nothing without it). `instrument(encoder)` makes every
 * compute and render pass begun on that encoder write a start and end
 * timestamp, keyed by the pass's label, so passes need no changes. Results
 * are read back asynchronously and lag a frame or two; frames whose readback
 * is still in flight are not timed.
 */
export class GpuTimer {
  private readonly querySet: GPUQuerySet | null = null;
  private readonly resolve: GPUBuffer | null = null;
  private readonly readback: GPUBuffer | null = null;
  private labels: string[] = [];
  private pending = false;
  /** Milliseconds per pass label (passes sharing a label are summed), from the latest timed frame. */
  latest: Record<string, number> = {};
  /** Sum of `latest` (GPU time of the timed passes, ignoring gaps between them). */
  totalMs = 0;
  /** Number of frames timed so far (tells a fresh reading from a repeated one). */
  readings = 0;

  constructor(device: GPUDevice) {
    if (!device.features.has('timestamp-query')) return;
    this.querySet = device.createQuerySet({ label: 'gpu-timer', type: 'timestamp', count: MAX_PASSES * 2 });
    this.resolve = device.createBuffer({ label: 'gpu-timer-resolve', size: MAX_PASSES * 16, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
    this.readback = device.createBuffer({ label: 'gpu-timer-readback', size: MAX_PASSES * 16, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  }

  get supported(): boolean {
    return this.querySet !== null;
  }

  /** Time the passes of this frame's encoder (skipped while the previous readback is pending). */
  instrument(encoder: GPUCommandEncoder): void {
    this.labels = [];
    if (!this.querySet || this.pending) return;
    const querySet = this.querySet;
    const slot = (label: string | undefined): GPUComputePassTimestampWrites | undefined => {
      if (this.labels.length >= MAX_PASSES) return undefined;
      const i = this.labels.push(label ?? 'unlabelled') - 1;
      return { querySet, beginningOfPassWriteIndex: i * 2, endOfPassWriteIndex: i * 2 + 1 };
    };
    const compute = encoder.beginComputePass.bind(encoder);
    const render = encoder.beginRenderPass.bind(encoder);
    encoder.beginComputePass = (d?: GPUComputePassDescriptor) => compute({ ...d, timestampWrites: slot(d?.label) });
    encoder.beginRenderPass = (d: GPURenderPassDescriptor) => render({ ...d, timestampWrites: slot(d.label) });
  }

  /** Call before finishing the encoder: resolves this frame's timestamps. */
  finish(encoder: GPUCommandEncoder): void {
    if (!this.querySet || !this.labels.length) return;
    const n = this.labels.length * 2;
    encoder.resolveQuerySet(this.querySet, 0, n, this.resolve!, 0);
    encoder.copyBufferToBuffer(this.resolve!, 0, this.readback!, 0, n * 8);
  }

  /** Call after submitting: starts the readback. */
  afterSubmit(): void {
    if (!this.readback || !this.labels.length || this.pending) return;
    const labels = this.labels;
    this.labels = [];
    this.pending = true;
    this.readback.mapAsync(GPUMapMode.READ, 0, labels.length * 16).then(
      () => {
        const t = new BigInt64Array(this.readback!.getMappedRange(0, labels.length * 16).slice(0));
        this.readback!.unmap();
        const out: Record<string, number> = {};
        let total = 0;
        labels.forEach((label, i) => {
          const ms = Number(t[i * 2 + 1] - t[i * 2]) / 1e6;
          // Zero or negative: the implementation did not write this pair (or clamped it).
          if (!(ms > 0) || ms > 1e4) return;
          out[label] = (out[label] ?? 0) + ms;
          total += ms;
        });
        this.latest = out;
        this.totalMs = total;
        this.readings++;
        this.pending = false;
      },
      () => {
        this.pending = false;
      },
    );
  }

  destroy(): void {
    this.querySet?.destroy();
    this.resolve?.destroy();
    this.readback?.destroy();
  }
}
