/**
 * Spectral helpers for dispersion.
 *
 * Paths stay RGB until they refract through a dispersive dielectric. At that
 * point they pick one wavelength in [LAMBDA_MIN, LAMBDA_MAX], multiply their
 * throughput by that wavelength's RGB weight, and use the wavelength-dependent
 * IOR from then on. The expected weight is exactly (1, 1, 1): white light stays
 * white on average, but each wavelength bends differently.
 *
 * Wavelengths are importance sampled by luminance (inverse-CDF table), so
 * every weight has luminance 1 and only its hue varies. Dispersion then adds
 * colour noise but no brightness noise, which the denoiser handles far better.
 *
 * Colour matching uses the analytic CIE 1931 fit of Wyman, Sloan & Shirley
 * (2013) and XYZ -> linear sRGB, with negative (out of gamut) values clamped.
 */
export const LAMBDA_MIN = 380;
export const LAMBDA_MAX = 720;

function g(x: number, mu: number, s1: number, s2: number): number {
  const t = (x - mu) / (x < mu ? s1 : s2);
  return Math.exp(-0.5 * t * t);
}

/** Linear sRGB response of a single wavelength (nm), clamped to be non-negative. */
export function wavelengthToRGB(l: number): [number, number, number] {
  const X = 1.056 * g(l, 599.8, 37.9, 31.0) + 0.362 * g(l, 442.0, 16.0, 26.7) - 0.065 * g(l, 501.1, 20.4, 26.2);
  const Y = 0.821 * g(l, 568.8, 46.9, 40.5) + 0.286 * g(l, 530.9, 16.3, 31.1);
  const Z = 1.217 * g(l, 437.0, 11.8, 36.0) + 0.681 * g(l, 459.0, 26.0, 13.8);
  return [
    Math.max(0, 3.2406 * X - 1.5372 * Y - 0.4986 * Z),
    Math.max(0, -0.9689 * X + 1.8758 * Y + 0.0415 * Z),
    Math.max(0, 0.0557 * X - 0.204 * Y + 1.057 * Z),
  ];
}

/** Mean RGB response over the sampled range (numerical integration). */
export const SPECTRAL_MEAN: [number, number, number] = (() => {
  const n = 4096;
  const sum = [0, 0, 0];
  for (let i = 0; i < n; i++) {
    const rgb = wavelengthToRGB(LAMBDA_MIN + ((i + 0.5) / n) * (LAMBDA_MAX - LAMBDA_MIN));
    for (let k = 0; k < 3; k++) sum[k] += rgb[k] / n;
  }
  return sum as [number, number, number];
})();

/** IOR at a wavelength, as defined by glTF KHR_materials_dispersion (dispersion = 20 / Abbe number). */
export function dispersedIor(ior: number, dispersion: number, lambda: number): number {
  if (dispersion <= 0) return ior;
  const abbe = 20 / dispersion;
  return Math.max(ior + ((ior - 1) / abbe) * (523655 / (lambda * lambda) - 1.5168), 1);
}

/** Luminance of the normalised (mean = white) RGB response at a wavelength: the sampling density, up to a constant. */
function luminanceAt(l: number): number {
  const c = wavelengthToRGB(l);
  return 0.2126 * c[0] / SPECTRAL_MEAN[0] + 0.7152 * c[1] / SPECTRAL_MEAN[1] + 0.0722 * c[2] / SPECTRAL_MEAN[2];
}

export const SPECTRAL_TABLE_SIZE = 256;

/** Inverse CDF of luminanceAt: entry k is the wavelength at cumulative probability k / SPECTRAL_TABLE_SIZE. */
export const SPECTRAL_INV_CDF: number[] = (() => {
  const n = 8192;
  const cdf = new Float64Array(n + 1);
  for (let i = 0; i < n; i++) cdf[i + 1] = cdf[i] + luminanceAt(LAMBDA_MIN + ((i + 0.5) / n) * (LAMBDA_MAX - LAMBDA_MIN));
  const out: number[] = [];
  let i = 0;
  for (let k = 0; k <= SPECTRAL_TABLE_SIZE; k++) {
    const target = (k / SPECTRAL_TABLE_SIZE) * cdf[n];
    while (i < n - 1 && cdf[i + 1] < target) i++;
    const t = Math.min(1, Math.max(0, (target - cdf[i]) / Math.max(cdf[i + 1] - cdf[i], 1e-30)));
    out.push(LAMBDA_MIN + ((i + t) / n) * (LAMBDA_MAX - LAMBDA_MIN));
  }
  return out;
})();

/**
 * CPU mirror of the shader's sampleSpectrum: a wavelength drawn from the table
 * and its RGB weight, divided by the table's exact (piecewise constant)
 * density so the estimate is unbiased. Luminance of the weight is ≈ 1.
 */
export function sampleSpectrum(u: number): { lambda: number; weight: [number, number, number] } {
  const x = Math.min(Math.max(u, 0), 1) * SPECTRAL_TABLE_SIZE;
  const k = Math.min(Math.floor(x), SPECTRAL_TABLE_SIZE - 1);
  const width = SPECTRAL_INV_CDF[k + 1] - SPECTRAL_INV_CDF[k];
  const lambda = SPECTRAL_INV_CDF[k] + width * (x - k);
  const c = wavelengthToRGB(lambda);
  const s = (width * SPECTRAL_TABLE_SIZE) / (LAMBDA_MAX - LAMBDA_MIN);
  return { lambda, weight: [(c[0] / SPECTRAL_MEAN[0]) * s, (c[1] / SPECTRAL_MEAN[1]) * s, (c[2] / SPECTRAL_MEAN[2]) * s] };
}

const f = (x: number) => x.toFixed(8);

export const spectralWGSL = /* wgsl */ `
const LAMBDA_MIN: f32 = ${LAMBDA_MIN}.0;
const LAMBDA_RANGE: f32 = ${LAMBDA_MAX - LAMBDA_MIN}.0;
const SPECTRAL_NORM: vec3f = vec3f(${f(1 / SPECTRAL_MEAN[0])}, ${f(1 / SPECTRAL_MEAN[1])}, ${f(1 / SPECTRAL_MEAN[2])});

fn cieLobe(x: f32, mu: f32, s1: f32, s2: f32) -> f32 {
  let t = (x - mu) / select(s2, s1, x < mu);
  return exp(-0.5 * t * t);
}

const SPECTRAL_TABLE_SIZE: u32 = ${SPECTRAL_TABLE_SIZE}u;
const SPECTRAL_INV_CDF = array<f32, ${SPECTRAL_TABLE_SIZE + 1}>(${SPECTRAL_INV_CDF.map((x) => x.toFixed(4)).join(', ')});

/** Normalised RGB response (averages to white over a uniform wavelength). */
fn spectralRGB(l: f32) -> vec3f {
  let X = 1.056 * cieLobe(l, 599.8, 37.9, 31.0) + 0.362 * cieLobe(l, 442.0, 16.0, 26.7) - 0.065 * cieLobe(l, 501.1, 20.4, 26.2);
  let Y = 0.821 * cieLobe(l, 568.8, 46.9, 40.5) + 0.286 * cieLobe(l, 530.9, 16.3, 31.1);
  let Z = 1.217 * cieLobe(l, 437.0, 11.8, 36.0) + 0.681 * cieLobe(l, 459.0, 26.0, 13.8);
  let rgb = max(vec3f(
    3.2406 * X - 1.5372 * Y - 0.4986 * Z,
    -0.9689 * X + 1.8758 * Y + 0.0415 * Z,
    0.0557 * X - 0.2040 * Y + 1.0570 * Z), vec3f(0.0));
  return rgb * SPECTRAL_NORM;
}

/** glTF KHR_materials_dispersion IOR model. */
fn dispersedIor(ior: f32, dispersion: f32, l: f32) -> f32 {
  let abbe = 20.0 / dispersion;
  return max(ior + (ior - 1.0) / abbe * (523655.0 / (l * l) - 1.5168), 1.0);
}

/**
 * Draws a wavelength with density ∝ luminance (inverse-CDF table) and returns
 * (RGB throughput weight, wavelength). The weight divides by the table's exact
 * density, so its expected value is exactly white and its luminance ≈ 1.
 */
fn sampleSpectrum(u: f32) -> vec4f {
  let x = clamp(u, 0.0, 1.0) * f32(SPECTRAL_TABLE_SIZE);
  let k = min(u32(x), SPECTRAL_TABLE_SIZE - 1u);
  let width = SPECTRAL_INV_CDF[k + 1u] - SPECTRAL_INV_CDF[k];
  let l = SPECTRAL_INV_CDF[k] + width * (x - f32(k));
  return vec4f(spectralRGB(l) * (width * f32(SPECTRAL_TABLE_SIZE) / LAMBDA_RANGE), l);
}
`;
