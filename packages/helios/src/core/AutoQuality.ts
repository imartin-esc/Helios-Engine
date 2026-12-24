import type { QualityPreset } from '../render/RenderSettings.ts';

export const QUALITY_ORDER: QualityPreset[] = ['low', 'medium', 'high', 'ultra'];

export interface AutoQualityOptions {
  /** Frame rate to hold (default 60). */
  targetFps?: number;
  /** Highest preset auto quality may choose (default 'high': Ultra is for stills). */
  maxPreset?: QualityPreset;
  /** Lowest preset it may choose (default 'low'). */
  minPreset?: QualityPreset;
}

/** Share of the frame the GPU may use; the rest is left for the browser, compositor and CPU work. */
const GPU_SHARE = 0.85;
/** Step up only when the frame takes less than this share of the budget: each preset costs about 2–3× the one below. */
const UPGRADE_SHARE = 0.4;
/** While monitoring, step down only when this far over budget (sustained), so short spikes do not cost quality. */
const DOWNGRADE_MARGIN = 1.25;
/** Frames ignored after a change (pipelines warm up, history restarts). */
const SETTLE_FRAMES = 12;
/** Frames per measurement while calibrating, and while monitoring. */
const CALIBRATE_WINDOW = 24;
const MONITOR_WINDOW = 90;

export type AutoQualityPhase = 'calibrating' | 'monitoring';

/**
 * Picks a quality preset from measured frame times (pure logic: feed it one
 * sample per rendered frame). While calibrating it steps up while the frame
 * leaves plenty of room and down when it is over budget, never climbing back
 * above a preset that was too slow; then it monitors, stepping down only if
 * frames stay well over budget (a heavier scene, a bigger window).
 *
 * Samples should be GPU frame times (timestamp queries). Without them the
 * frame interval works only for stepping down: it is capped by the display's
 * refresh rate, so headroom is invisible (`canStepUp` false).
 */
export class AutoQualityController {
  preset: QualityPreset;
  phase: AutoQualityPhase = 'calibrating';
  readonly targetFps: number;
  private readonly min: number;
  private readonly max: number;
  private readonly canStepUp: boolean;
  /** First preset known to be too slow (no climbing to or above it). */
  private ceiling: number;
  private settle = SETTLE_FRAMES;
  private samples: number[] = [];

  constructor(initial: QualityPreset, options: AutoQualityOptions = {}, canStepUp = true) {
    this.targetFps = Math.max(1, options.targetFps ?? 60);
    this.min = QUALITY_ORDER.indexOf(options.minPreset ?? 'low');
    this.max = QUALITY_ORDER.indexOf(options.maxPreset ?? 'high');
    this.canStepUp = canStepUp;
    this.ceiling = this.max + 1;
    this.preset = QUALITY_ORDER[Math.min(this.max, Math.max(this.min, QUALITY_ORDER.indexOf(initial)))];
  }

  /** GPU time a frame may take, in ms. */
  get budgetMs(): number {
    return (1000 / this.targetFps) * GPU_SHARE;
  }

  /** Calibrate again from the current preset (call when the scene or the canvas size changes a lot). */
  restart(): void {
    this.phase = 'calibrating';
    this.ceiling = this.max + 1;
    this.settle = SETTLE_FRAMES;
    this.samples = [];
  }

  /** Add one frame's time in ms. Returns the preset to switch to, or null to keep the current one. */
  sample(ms: number): QualityPreset | null {
    if (!(ms > 0) || !Number.isFinite(ms)) return null;
    if (this.settle > 0) {
      this.settle--;
      return null;
    }
    this.samples.push(ms);
    const window = this.phase === 'calibrating' ? CALIBRATE_WINDOW : MONITOR_WINDOW;
    if (this.samples.length < window) return null;
    const sorted = [...this.samples].sort((a, b) => a - b);
    const median = sorted[sorted.length >> 1];
    this.samples = [];
    const i = QUALITY_ORDER.indexOf(this.preset);
    const budget = this.budgetMs;
    if (this.phase === 'calibrating') {
      if (median > budget && i > this.min) {
        this.ceiling = i;
        return this.switchTo(i - 1);
      }
      if (this.canStepUp && median < budget * UPGRADE_SHARE && i + 1 < this.ceiling && i + 1 <= this.max) {
        return this.switchTo(i + 1);
      }
      this.phase = 'monitoring';
      return null;
    }
    if (median > budget * DOWNGRADE_MARGIN && i > this.min) {
      this.ceiling = i;
      return this.switchTo(i - 1);
    }
    return null;
  }

  private switchTo(i: number): QualityPreset {
    this.preset = QUALITY_ORDER[i];
    this.settle = SETTLE_FRAMES;
    this.samples = [];
    return this.preset;
  }
}

/**
 * Starting preset for a device, before anything is measured: Low for
 * software (fallback) adapters and phones or tablets, Medium otherwise.
 * Calibration then moves up or down from there.
 */
export function initialQualityGuess(adapterInfo?: { isFallbackAdapter?: boolean } | null, userAgent = ''): QualityPreset {
  if (adapterInfo?.isFallbackAdapter) return 'low';
  if (/Android|iPhone|iPad|iPod|Mobile/i.test(userAgent)) return 'low';
  return 'medium';
}
