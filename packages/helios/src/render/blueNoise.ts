/** Side of the tileable blue-noise texture in texels. */
export const BLUE_NOISE_SIZE = 64;
/** Independent blue-noise masks (texture channels). */
export const BLUE_NOISE_CHANNELS = 4;

/**
 * Tileable blue-noise mask made with the void-and-cluster method (Ulichney
 * 1993): every value 0..n-1 appears once, as (rank + 0.5) / n, and pixels of
 * similar value are spread as far apart as possible. Thresholding it at any
 * level gives an evenly spread set of points, so neighbouring pixels get
 * well-separated random numbers. Their error is then high-frequency noise,
 * which the eye and the denoiser average away much better than white noise.
 * Deterministic for a given seed.
 */
export function voidAndCluster(size: number, seed: number): Float32Array {
  const n = size * size;
  // Truncated Gaussian energy kernel (sigma 1.5), wrapped around the torus.
  const SIGMA = 1.5, R = 6, K = 2 * R + 1;
  const kernel = new Float32Array(K * K);
  for (let y = -R; y <= R; y++) {
    for (let x = -R; x <= R; x++) kernel[(y + R) * K + x + R] = Math.exp(-(x * x + y * y) / (2 * SIGMA * SIGMA));
  }
  const energy = new Float32Array(n);
  const on = new Uint8Array(n);
  const splat = (p: number, sign: number) => {
    const px = p % size, py = (p / size) | 0;
    for (let y = -R; y <= R; y++) {
      const row = ((py + y + size) % size) * size;
      for (let x = -R; x <= R; x++) energy[row + ((px + x + size) % size)] += sign * kernel[(y + R) * K + x + R];
    }
  };
  /** Tightest cluster: the set pixel with the most energy. */
  const cluster = () => {
    let best = -1, e = -Infinity;
    for (let i = 0; i < n; i++) if (on[i] && energy[i] > e) { e = energy[i]; best = i; }
    return best;
  };
  /** Largest void: the empty pixel with the least energy. */
  const hole = () => {
    let best = -1, e = Infinity;
    for (let i = 0; i < n; i++) if (!on[i] && energy[i] < e) { e = energy[i]; best = i; }
    return best;
  };

  // Initial pattern: 10% of the pixels at random, then relaxed by moving the
  // tightest cluster into the largest void until that changes nothing.
  let s = seed >>> 0 || 1;
  const random = () => {
    s ^= s << 13; s ^= s >>> 17; s ^= s << 5;
    return (s >>> 0) / 4294967296;
  };
  const ones = Math.max(1, Math.round(n * 0.1));
  for (let placed = 0; placed < ones;) {
    const p = Math.floor(random() * n);
    if (!on[p]) { on[p] = 1; splat(p, 1); placed++; }
  }
  for (let iter = 0; iter < n; iter++) {
    const c = cluster();
    on[c] = 0; splat(c, -1);
    const v = hole();
    on[v] = 1; splat(v, 1);
    if (v === c) break;
  }
  const initial = on.slice(), initialEnergy = energy.slice();

  const rank = new Uint32Array(n);
  // Phase 1: remove clusters from the initial pattern, ranking downwards.
  for (let r = ones - 1; r >= 0; r--) {
    const c = cluster();
    on[c] = 0; splat(c, -1);
    rank[c] = r;
  }
  // Phase 2: fill voids from the initial pattern, ranking upwards.
  on.set(initial); energy.set(initialEnergy);
  for (let r = ones; r < n; r++) {
    const v = hole();
    on[v] = 1; splat(v, 1);
    rank[v] = r;
  }
  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) out[i] = (rank[i] + 0.5) / n;
  return out;
}

let cached: Float32Array<ArrayBuffer> | null = null;

/**
 * The renderer's blue-noise texture: {@link BLUE_NOISE_CHANNELS} independent
 * masks of {@link BLUE_NOISE_SIZE}² interleaved as RGBA, generated once.
 */
export function blueNoiseTexels(): Float32Array<ArrayBuffer> {
  if (cached) return cached;
  const n = BLUE_NOISE_SIZE * BLUE_NOISE_SIZE;
  const out = new Float32Array(n * BLUE_NOISE_CHANNELS);
  for (let c = 0; c < BLUE_NOISE_CHANNELS; c++) {
    const mask = voidAndCluster(BLUE_NOISE_SIZE, 0x9e3779b9 + c * 7919);
    for (let i = 0; i < n; i++) out[i * BLUE_NOISE_CHANNELS + c] = mask[i];
  }
  return (cached = out);
}
