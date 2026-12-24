import { GBUFFER_VEC4S } from '../shaders/common.wgsl.ts';
/**
 * Per-pixel GPU buffers shared by the frame's passes, sized to the internal
 * render resolution. G-buffer and history are double-buffered (current/previous)
 * for temporal reprojection; the filter buffers ping-pong between à-trous
 * iterations.
 */
export class FrameBuffers {
  readonly width: number;
  readonly height: number;
  /** This frame's path traced radiance (vec4: rgb, spp). */
  readonly current: GPUBuffer;
  /** G-buffers [even frame, odd frame] (GBUFFER_VEC4S = 4 vec4 per pixel, see shaders/common.wgsl.ts). */
  readonly gbuffer: [GPUBuffer, GPUBuffer];
  /** Accumulated history [even, odd] (2 x vec4 per pixel). */
  readonly history: [GPUBuffer, GPUBuffer];
  /** Denoiser ping-pong (vec4: demodulated rgb, variance). */
  readonly filter: [GPUBuffer, GPUBuffer];
  /** Final linear HDR colour for presentation (vec4: rgb, 1). */
  readonly output: GPUBuffer;
  /** Light-traced caustic splats for the current frame (3 x fixed-point u32 per pixel). */
  readonly caustic: GPUBuffer;
  /** Which G-buffer/history slot the current frame writes. */
  parity = 0;

  constructor(device: GPUDevice, width: number, height: number) {
    this.width = width;
    this.height = height;
    const pixels = Math.max(1, width * height);
    const make = (label: string, vec4PerPixel: number, extra = 0) =>
      // COPY_SRC everywhere so any stage can be read back for debugging and tests.
      device.createBuffer({ label, size: pixels * 16 * vec4PerPixel, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | extra });
    this.current = make('current', 1);
    this.gbuffer = [make('gbuffer-0', GBUFFER_VEC4S), make('gbuffer-1', GBUFFER_VEC4S)];
    this.history = [make('history-0', 2), make('history-1', 2)];
    this.filter = [make('filter-0', 1), make('filter-1', 1)];
    this.output = make('output', 1, GPUBufferUsage.COPY_SRC);
    this.caustic = device.createBuffer({ label: 'caustic', size: pixels * 12, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
  }

  get gbufferCurrent(): GPUBuffer {
    return this.gbuffer[this.parity];
  }
  get gbufferPrevious(): GPUBuffer {
    return this.gbuffer[this.parity ^ 1];
  }
  get historyCurrent(): GPUBuffer {
    return this.history[this.parity];
  }
  get historyPrevious(): GPUBuffer {
    return this.history[this.parity ^ 1];
  }

  swap(): void {
    this.parity ^= 1;
  }

  destroy(): void {
    for (const b of [this.current, ...this.gbuffer, ...this.history, ...this.filter, this.output, this.caustic]) b.destroy();
  }
}
