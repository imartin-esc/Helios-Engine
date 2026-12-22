/**
 * Ray-marched volumes: a cumulus cloud layer and exponential height fog.
 *
 * Clouds (Schneider 2015/2017 "Nubis"-style density, Wrenninge 2013 multiple
 * scattering approximation, energy-conserving integration from Hillaire 2016):
 *   - density = Perlin-Worley base shape, cut by a coverage ("weather") map
 *     and a height profile, eroded by finer Worley noise at the edges.
 *   - All noise comes from one tileable 128³ RGBA texture generated on the GPU
 *     at start-up (generateCloudNoise entry point).
 *   - The path tracer marches clouds per pixel for camera rays (and their
 *     mirror/glass chains); every other ray reads a small panorama of the
 *     clouds (cloudView entry point) stored after the sky-view LUT in the
 *     same buffer. Cloud shadows on the scene march towards the sun.
 *
 * Height fog is path traced (shaders/pathtrace.wgsl.ts): analytic free-flight
 * sampling and transmittance for an exponential density profile.
 *
 * Units: clouds use km with the planet centred at the origin (like the
 * atmosphere); fog uses scene units.
 */
import { SKY_LUT_W, SKY_LUT_H, skyLookupWGSL } from './atmosphere.wgsl.ts';

export const CLOUD_NOISE_SIZE = 128;
/** Cloud panorama: upper hemisphere, rows packed towards the horizon. */
export const CLOUD_VIEW_W = 512;
export const CLOUD_VIEW_H = 128;
/** The panorama lives in the sky-view buffer, after the sky LUT. */
export const CLOUD_VIEW_OFFSET = SKY_LUT_W * SKY_LUT_H;
export const SKY_BUFFER_TEXELS = CLOUD_VIEW_OFFSET + CLOUD_VIEW_W * CLOUD_VIEW_H;
export const VOLUMES_WORKGROUP = 8;

/** Keep in sync with render/volumeUniforms.ts (writeVolumeUniforms). 48 floats = 192 bytes. */
export const volumesStructWGSL = /* wgsl */ `
struct Volumes {
  cloudsOn: u32,         coverage: f32,     cloudDensity: f32, detail: f32,
  planetRadius: f32,     cloudBottom: f32,  cloudTop: f32,     viewRadius: f32,
  windOffset: vec2f,                        noiseScale: f32,   cloudG: f32,
  sunIrradiance: vec3f,                                        kmPerUnit: f32,
  ambientTop: vec3f,                                           steps: u32,
  ambientBottom: vec3f,                                        shadowSteps: u32,
  airExtinction: vec3f,                                        weatherScale: f32,
  sunDir: vec3f,                                               detailScale: f32,
  fogOn: u32,            fogDensity: f32,   fogFalloff: f32,   fogBase: f32,
  fogAlbedo: vec3f,                                            fogG: f32,
  fogMin: vec3f,                                               pad0: f32,
  fogMax: vec3f,                                               pad1: f32,
}
`;

/**
 * Cloud density, lighting and lookups. Expects in scope: PI, TWO_PI,
 * \`volumes: Volumes\`, \`cloudNoise: texture_3d<f32>\`, \`cloudSampler\`,
 * and \`skyView: array<vec4f>\` (for the panorama).
 */
export const cloudsWGSL = /* wgsl */ `
const CLOUD_VIEW_W: u32 = ${CLOUD_VIEW_W}u;
const CLOUD_VIEW_H: u32 = ${CLOUD_VIEW_H}u;
const CLOUD_VIEW_OFFSET: u32 = ${CLOUD_VIEW_OFFSET}u;
/** Clouds further than this (km) are lost in the haze anyway. */
const CLOUD_MAX_DIST: f32 = 160.0;

fn vremap(x: f32, a: f32, b: f32, c: f32, d: f32) -> f32 {
  return c + (x - a) / (b - a) * (d - c);
}

fn hgPhase(c: f32, g: f32) -> f32 {
  let g2 = g * g;
  return (1.0 - g2) / (4.0 * PI * pow(max(1.0 + g2 - 2.0 * g * c, 1e-4), 1.5));
}

/** Mostly forward, with some back scattering (the glow of a cloud seen with the sun behind you). */
fn cloudPhase(c: f32, g: f32) -> f32 {
  return mix(hgPhase(c, -0.2), hgPhase(c, g), 0.8);
}

/** Near and far distances to a sphere at the origin, or (-1, -1) if missed. */
fn sphereRoots(ro: vec3f, rd: vec3f, radius: f32) -> vec2f {
  let b = dot(ro, rd);
  let c = dot(ro, ro) - radius * radius;
  let disc = b * b - c;
  if (disc < 0.0) { return vec2f(-1.0); }
  let s = sqrt(disc);
  return vec2f(-b - s, -b + s);
}

/** Part of the ray inside the cloud layer: (t0, t1), empty if t1 <= t0. */
fn cloudSegment(ro: vec3f, rd: vec3f) -> vec2f {
  let r = length(ro);
  let base = sphereRoots(ro, rd, volumes.cloudBottom);
  let top = sphereRoots(ro, rd, volumes.cloudTop);
  var t0 = 0.0;
  var t1 = 0.0;
  if (r < volumes.cloudBottom) {
    // Below the clouds: rays that reach the ground first never get there.
    if (sphereRoots(ro, rd, volumes.planetRadius).x > 0.0) { return vec2f(0.0); }
    t0 = base.y;
    t1 = top.y;
  } else if (r < volumes.cloudTop) {
    t0 = 0.0;
    t1 = select(top.y, base.x, base.x > 0.0);
  } else {
    if (top.x < 0.0) { return vec2f(0.0); }
    t0 = top.x;
    t1 = select(top.y, base.x, base.x > 0.0);
  }
  if (t0 > CLOUD_MAX_DIST) { return vec2f(0.0); }
  return vec2f(t0, min(t1, t0 + CLOUD_MAX_DIST));
}

/** Extinction (1/km) at p (km, planet centred). detail = erode edges with the fine noise. */
fn cloudDensityAt(p: vec3f, detail: bool) -> f32 {
  let r = length(p);
  let h = (r - volumes.cloudBottom) / (volumes.cloudTop - volumes.cloudBottom);
  if (h <= 0.0 || h >= 1.0) { return 0.0; }
  // Flat coordinates: x/z along the ground, y = altitude. Wind slides the pattern.
  let q = vec3f(p.x + volumes.windOffset.x, r - volumes.planetRadius, p.z + volumes.windOffset.y);
  // Both fields are stretched to roughly [0, 1] (the raw noise is narrow: shape
  // spans ~0.73-0.91, the weather map ~0.34-0.66 between the 5th and 95th percentiles).
  let weatherRaw = textureSampleLevel(cloudNoise, cloudSampler, vec3f(q.x * volumes.weatherScale, 0.37, q.z * volumes.weatherScale), 0.0).a;
  let weather = clamp((weatherRaw - 0.5) * 3.0 + 0.5, 0.0, 1.0);
  let n = textureSampleLevel(cloudNoise, cloudSampler, q * volumes.noiseScale, 0.0);
  let fbm = n.g * 0.625 + n.b * 0.375;
  let shape = clamp((vremap(n.r, fbm - 1.0, 1.0, 0.0, 1.0) - 0.7) / 0.25, 0.0, 1.0);
  // Cumulus profile: flat base, rounded top that narrows with height.
  let profile = smoothstep(0.0, 0.07, h) * (1.0 - smoothstep(0.35, 1.0, h));
  // Puffs (shape) grouped into fields (weather); coverage sets the cut-off so
  // that roughly that fraction of the sky is cloud.
  let field = (shape * 0.6 + weather * 0.4) * profile;
  let cutoff = 0.85 - 0.75 * volumes.coverage;
  var d = clamp(vremap(field, cutoff, 1.0, 0.0, 1.0), 0.0, 1.0);
  if (d <= 0.0) { return 0.0; }
  if (detail && volumes.detail > 0.0) {
    let dn = textureSampleLevel(cloudNoise, cloudSampler, q * volumes.detailScale, 0.0);
    let df = dn.g * 0.625 + dn.b * 0.375;
    // Wispy at the base, billowy towards the top.
    let erode = mix(1.0 - df, df, clamp(h * 4.0, 0.0, 1.0));
    d = clamp(vremap(d, erode * volumes.detail * 0.4, 1.0, 0.0, 1.0), 0.0, 1.0);
  }
  return d * volumes.cloudDensity;
}

/** Optical depth towards the sun from p: 6 steps of doubling length (~3 km). */
fn cloudSunDepth(p: vec3f) -> f32 {
  var tau = 0.0;
  var t = 0.0;
  var step = 0.05;
  for (var i = 0u; i < 6u; i++) {
    tau += cloudDensityAt(p + volumes.sunDir * (t + 0.5 * step), false) * step;
    t += step;
    step *= 2.0;
  }
  return tau;
}

struct CloudHit {
  /** Light scattered towards the viewer by the clouds (faded by the air in front). */
  L: vec3f,
  /** How much of the sky behind still shows: sky * alpha + L. */
  alpha: f32,
  /** Transmittance through the clouds alone (for the sun disk). */
  transmittance: f32,
}

/** March the cloud layer along a ray from ro (km, planet centred). jitter in [0, 1). */
fn marchClouds(ro: vec3f, rd: vec3f, steps: u32, jitter: f32) -> CloudHit {
  var res: CloudHit;
  res.L = vec3f(0.0);
  res.alpha = 1.0;
  res.transmittance = 1.0;
  let seg = cloudSegment(ro, rd);
  if (seg.y <= seg.x) { return res; }
  let dt = (seg.y - seg.x) / f32(steps);
  let c = dot(rd, volumes.sunDir);
  let g = volumes.cloudG;
  // Multiple scattering (Wrenninge): each octave scatters less forward and
  // reaches deeper (extinction halved), at half the energy.
  let ph0 = cloudPhase(c, g);
  let ph1 = cloudPhase(c, g * 0.5) * 0.5;
  let ph2 = cloudPhase(c, g * 0.25) * 0.25;
  var T = 1.0;
  var L = vec3f(0.0);
  var tSum = 0.0;
  var wSum = 0.0;
  for (var i = 0u; i < steps; i++) {
    let t = seg.x + (f32(i) + jitter) * dt;
    let p = ro + rd * t;
    let sigma = cloudDensityAt(p, true);
    if (sigma <= 1e-4) { continue; }
    let tau = cloudSunDepth(p);
    let sun = volumes.sunIrradiance * (ph0 * exp(-tau) + ph1 * exp(-0.5 * tau) + ph2 * exp(-0.25 * tau));
    let h = clamp((length(p) - volumes.cloudBottom) / (volumes.cloudTop - volumes.cloudBottom), 0.0, 1.0);
    let ambient = mix(volumes.ambientBottom, volumes.ambientTop, h);
    // Albedo ~1: in-scattering per unit extinction, integrated exactly over the step.
    let segT = exp(-sigma * dt);
    let absorbed = T * (1.0 - segT);
    L += (sun + ambient) * absorbed;
    tSum += t * absorbed;
    wSum += absorbed;
    T *= segT;
    if (T < 0.005) { T = 0.0; break; }
  }
  if (wSum <= 0.0) { return res; }
  // Aerial perspective: the air in front of a distant cloud fades it into the sky behind.
  let air = exp(-volumes.airExtinction * (tSum / wSum));
  res.L = L * air;
  res.alpha = 1.0 - (1.0 - T) * dot(air, vec3f(0.2126, 0.7152, 0.0722));
  res.transmittance = T;
  return res;
}

/** Fraction of sunlight reaching p (km, planet centred) through the clouds. */
fn cloudShadowAt(p: vec3f, jitter: f32) -> f32 {
  if (volumes.cloudsOn == 0u) { return 1.0; }
  let seg = cloudSegment(p, volumes.sunDir);
  if (seg.y <= seg.x) { return 1.0; }
  let n = volumes.shadowSteps;
  let dt = (seg.y - seg.x) / f32(n);
  var tau = 0.0;
  for (var i = 0u; i < n; i++) {
    tau += cloudDensityAt(p + volumes.sunDir * (seg.x + (f32(i) + jitter) * dt), false) * dt;
  }
  return exp(-tau);
}

/** Cloud panorama lookup: rgb = scattered light, a = sky visibility. */
fn sampleCloudView(d: vec3f) -> vec4f {
  if (d.y <= 0.0) { return vec4f(0.0, 0.0, 0.0, 1.0); }
  let el = asin(min(d.y, 1.0));
  let fy = clamp(sqrt(el / (0.5 * PI)) * f32(CLOUD_VIEW_H) - 0.5, 0.0, f32(CLOUD_VIEW_H - 1u));
  let fx = fract(atan2(d.x, d.z) / TWO_PI + 1.0) * f32(CLOUD_VIEW_W) - 0.5;
  let fxw = select(fx, fx + f32(CLOUD_VIEW_W), fx < 0.0);
  let x0 = u32(floor(fxw)) % CLOUD_VIEW_W;
  let x1 = (x0 + 1u) % CLOUD_VIEW_W;
  let y0 = u32(floor(fy));
  let y1 = min(y0 + 1u, CLOUD_VIEW_H - 1u);
  let f = vec2f(fract(fxw), fy - floor(fy));
  let o = CLOUD_VIEW_OFFSET;
  let a = mix(skyView[o + y0 * CLOUD_VIEW_W + x0], skyView[o + y0 * CLOUD_VIEW_W + x1], f.x);
  let b = mix(skyView[o + y1 * CLOUD_VIEW_W + x0], skyView[o + y1 * CLOUD_VIEW_W + x1], f.x);
  return mix(a, b, f.y);
}
`;

/**
 * Height fog for the path tracer: density sigma(y) = density * exp(-(y - base) * falloff),
 * optionally limited to an axis-aligned box.
 * Along a ray the optical depth has a closed form, so free-flight distances
 * are sampled exactly (no ray marching). Expects \`volumes\` and FAR.
 */
export const fogWGSL = /* wgsl */ `
/** Density at height y, ignoring the bounds. */
fn fogSigmaY(y: f32) -> f32 {
  return volumes.fogDensity * exp(clamp(-(y - volumes.fogBase) * volumes.fogFalloff, -80.0, 40.0));
}

/** Extinction at p (zero outside the fog's bounds). */
fn fogSigmaAt(p: vec3f) -> f32 {
  if (any(p < volumes.fogMin) || any(p > volumes.fogMax)) { return 0.0; }
  return fogSigmaY(p.y);
}

/** Part of the ray [0, tMax] inside the fog's bounding box: (t0, t1), empty if t1 <= t0. */
fn fogInterval(ro: vec3f, rd: vec3f, tMax: f32) -> vec2f {
  let safe = select(rd, select(vec3f(-1e-12), vec3f(1e-12), rd >= vec3f(0.0)), abs(rd) < vec3f(1e-12));
  let inv = 1.0 / safe;
  let ta = (volumes.fogMin - ro) * inv;
  let tb = (volumes.fogMax - ro) * inv;
  let lo = min(ta, tb);
  let hi = max(ta, tb);
  return vec2f(max(max(lo.x, max(lo.y, lo.z)), 0.0), min(min(hi.x, min(hi.y, hi.z)), tMax));
}

/** Optical depth from ro along rd over length t, unbounded profile (t may be huge). */
fn fogDepthRaw(ro: vec3f, rd: vec3f, t: f32) -> f32 {
  let s0 = fogSigmaY(ro.y);
  let a = volumes.fogFalloff * rd.y;
  if (abs(a) < 1e-6) { return s0 * t; }
  // integral of s0 * exp(-a s) ds over [0, t]; overflows to +inf for a < 0 and huge t: tau = inf.
  return s0 * (1.0 - exp(min(-a * t, 80.0))) / a;
}

/** Optical depth of the fog from ro along rd up to distance t (t may be FAR). */
fn fogOpticalDepth(ro: vec3f, rd: vec3f, t: f32) -> f32 {
  let iv = fogInterval(ro, rd, t);
  if (iv.y <= iv.x) { return 0.0; }
  return fogDepthRaw(ro + rd * iv.x, rd, iv.y - iv.x);
}

fn fogTransmittance(ro: vec3f, rd: vec3f, t: f32) -> f32 {
  if (volumes.fogOn == 0u) { return 1.0; }
  return exp(-fogOpticalDepth(ro, rd, t));
}

/**
 * Distance to the next scattering event before tMax, or FAR if the ray gets
 * through. u in [0, 1); u * (1 - T(tMax)) samples a distance that always
 * lies before tMax, with pdf proportional to sigma * transmittance.
 */
fn fogSampleDistance(ro: vec3f, rd: vec3f, u: f32, tMax: f32) -> f32 {
  let iv = fogInterval(ro, rd, tMax);
  if (iv.y <= iv.x) { return FAR; }
  let o = ro + rd * iv.x;
  let s0 = fogSigmaY(o.y);
  if (s0 <= 0.0) { return FAR; }
  let tau = -log(1.0 - u);
  let a = volumes.fogFalloff * rd.y;
  var t: f32;
  if (abs(a) < 1e-6) {
    t = tau / s0;
  } else {
    let x = 1.0 - tau * a / s0;
    if (x <= 0.0) { return FAR; } // rising ray: the remaining fog is thinner than tau
    t = -log(x) / a;
  }
  if (t >= iv.y - iv.x) { return FAR; }
  return iv.x + t;
}

/** Henyey-Greenstein direction around the travel direction rd. */
fn sampleHG(rd: vec3f, g: f32, u: vec2f) -> vec3f {
  var cosT: f32;
  if (abs(g) < 1e-3) {
    cosT = 1.0 - 2.0 * u.x;
  } else {
    let s = (1.0 - g * g) / (1.0 - g + 2.0 * g * u.x);
    cosT = clamp((1.0 + g * g - s * s) / (2.0 * g), -1.0, 1.0);
  }
  let sinT = sqrt(max(0.0, 1.0 - cosT * cosT));
  let phi = TWO_PI * u.y;
  return basisFromNormal(rd) * vec3f(sinT * cos(phi), sinT * sin(phi), cosT);
}
`;

/** Compute module: noise generation, the cloud panorama and sky irradiance. */
export const volumesWGSL = /* wgsl */ `
const PI: f32 = 3.14159265358979;
const TWO_PI: f32 = 6.28318530717959;
const NOISE_SIZE: u32 = ${CLOUD_NOISE_SIZE}u;

${volumesStructWGSL}

@group(0) @binding(0) var<uniform> volumes: Volumes;
@group(0) @binding(1) var cloudNoise: texture_3d<f32>;
@group(0) @binding(2) var cloudSampler: sampler;
@group(0) @binding(3) var<storage, read_write> skyView: array<vec4f>;
@group(0) @binding(4) var<storage, read_write> irradianceOut: array<vec4f>;
@group(0) @binding(5) var noiseOut: texture_storage_3d<rgba8unorm, write>;

${skyLookupWGSL}
${cloudsWGSL}

// ------------------------------------------------------ tileable noise

fn pcg3d(v0: vec3u) -> vec3u {
  var v = v0 * 1664525u + 1013904223u;
  v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y;
  v ^= v >> vec3u(16u);
  v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y;
  return v;
}

/** Random point in [0,1)^3 for lattice cell c, wrapping every period cells. */
fn cellRandom(c: vec3i, period: i32, seed: u32) -> vec3f {
  let w = vec3u(((c % period) + period) % period);
  return vec3f(pcg3d(w + vec3u(seed * 101u, seed * 211u, seed * 307u)) >> vec3u(8u)) / 16777216.0;
}

/** Inverted Worley (cellular) noise: 1 at feature points, falling to 0. */
fn worley(p: vec3f, period: i32, seed: u32) -> f32 {
  let cell = vec3i(floor(p));
  let f = fract(p);
  var dmin = 1.0;
  for (var z = -1; z <= 1; z++) {
    for (var y = -1; y <= 1; y++) {
      for (var x = -1; x <= 1; x++) {
        let o = vec3i(x, y, z);
        let d = vec3f(o) + cellRandom(cell + o, period, seed) - f;
        dmin = min(dmin, dot(d, d));
      }
    }
  }
  return 1.0 - clamp(sqrt(dmin), 0.0, 1.0);
}

fn worleyFbm(uvw: vec3f, freq: i32, seed: u32) -> f32 {
  let f = f32(freq);
  return worley(uvw * f, freq, seed) * 0.625
    + worley(uvw * f * 2.0, freq * 2, seed + 1u) * 0.25
    + worley(uvw * f * 4.0, freq * 4, seed + 2u) * 0.125;
}

fn gradAt(c: vec3i, period: i32, seed: u32) -> vec3f {
  return normalize(cellRandom(c, period, seed) * 2.0 - 1.0 + vec3f(1e-5));
}

/** Tileable gradient (Perlin) noise, roughly in [-1, 1]. */
fn perlin(p: vec3f, period: i32, seed: u32) -> f32 {
  let i = vec3i(floor(p));
  let f = fract(p);
  let u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
  let n000 = dot(gradAt(i + vec3i(0, 0, 0), period, seed), f - vec3f(0.0, 0.0, 0.0));
  let n100 = dot(gradAt(i + vec3i(1, 0, 0), period, seed), f - vec3f(1.0, 0.0, 0.0));
  let n010 = dot(gradAt(i + vec3i(0, 1, 0), period, seed), f - vec3f(0.0, 1.0, 0.0));
  let n110 = dot(gradAt(i + vec3i(1, 1, 0), period, seed), f - vec3f(1.0, 1.0, 0.0));
  let n001 = dot(gradAt(i + vec3i(0, 0, 1), period, seed), f - vec3f(0.0, 0.0, 1.0));
  let n101 = dot(gradAt(i + vec3i(1, 0, 1), period, seed), f - vec3f(1.0, 0.0, 1.0));
  let n011 = dot(gradAt(i + vec3i(0, 1, 1), period, seed), f - vec3f(0.0, 1.0, 1.0));
  let n111 = dot(gradAt(i + vec3i(1, 1, 1), period, seed), f - vec3f(1.0, 1.0, 1.0));
  return mix(
    mix(mix(n000, n100, u.x), mix(n010, n110, u.x), u.y),
    mix(mix(n001, n101, u.x), mix(n011, n111, u.x), u.y), u.z);
}

/** Perlin fBm mapped to [0, 1], mean 0.5. */
fn perlinFbm(uvw: vec3f, freq: i32, octaves: u32, seed: u32) -> f32 {
  var sum = 0.0;
  var amp = 1.0;
  var norm = 0.0;
  var f = freq;
  for (var i = 0u; i < octaves; i++) {
    sum += amp * perlin(uvw * f32(f), f, seed + i);
    norm += amp;
    amp *= 0.5;
    f *= 2;
  }
  return clamp(0.5 + 0.8 * sum / norm, 0.0, 1.0);
}

/**
 * r = Perlin-Worley (billowy base shape), g / b = Worley fBm at two
 * frequencies (shape erosion and detail), a = low-frequency Perlin fBm
 * (coverage map).
 */
@compute @workgroup_size(4, 4, 4)
fn generateCloudNoise(@builtin(global_invocation_id) gid: vec3u) {
  if (any(gid >= vec3u(NOISE_SIZE))) { return; }
  let uvw = (vec3f(gid) + 0.5) / f32(NOISE_SIZE);
  let p = perlinFbm(uvw, 4, 5u, 11u);
  let w0 = worleyFbm(uvw, 4, 21u);
  let perlinWorley = clamp(vremap(p, 0.0, 1.0, w0, 1.0), 0.0, 1.0);
  let w1 = worleyFbm(uvw, 8, 31u);
  let w2 = worleyFbm(uvw, 16, 41u);
  let weather = perlinFbm(uvw, 4, 4u, 51u);
  textureStore(noiseOut, gid, vec4f(perlinWorley, w1, w2, weather));
}

fn hash2(p: vec2u) -> f32 {
  return f32(pcg3d(vec3u(p, 7u)).x >> 8u) / 16777216.0;
}

/** Cloud panorama for every ray that is not a camera ray. */
@compute @workgroup_size(${VOLUMES_WORKGROUP}, ${VOLUMES_WORKGROUP})
fn cloudView(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x >= CLOUD_VIEW_W || gid.y >= CLOUD_VIEW_H) { return; }
  let idx = CLOUD_VIEW_OFFSET + gid.y * CLOUD_VIEW_W + gid.x;
  if (volumes.cloudsOn == 0u) {
    skyView[idx] = vec4f(0.0, 0.0, 0.0, 1.0);
    return;
  }
  let v = (f32(gid.y) + 0.5) / f32(CLOUD_VIEW_H);
  let el = v * v * 0.5 * PI;
  let az = (f32(gid.x) + 0.5) / f32(CLOUD_VIEW_W) * TWO_PI;
  let rd = vec3f(cos(el) * sin(az), sin(el), cos(el) * cos(az));
  let ro = vec3f(0.0, volumes.viewRadius, 0.0);
  let c = marchClouds(ro, rd, max(volumes.steps * 3u / 4u, 16u), hash2(gid.xy));
  skyView[idx] = vec4f(c.L, c.alpha);
}

var<workgroup> partialClear: array<vec3f, 64>;
var<workgroup> partialCloudy: array<vec3f, 64>;

/**
 * Irradiance on an upward-facing surface from the sky alone (no sun disk,
 * no scene): [0] clear sky, [1] with clouds, [2].x = sunlight getting
 * through the clouds at the scene origin.
 */
@compute @workgroup_size(64)
fn skyIrradiance(@builtin(local_invocation_index) li: u32) {
  var clear = vec3f(0.0);
  var cloudy = vec3f(0.0);
  let dAz = TWO_PI / f32(SKY_LUT_W);
  for (var y = li; y < SKY_LUT_H; y += 64u) {
    let v = f32(y) / f32(SKY_LUT_H - 1u);
    let cc = 1.0 - 2.0 * v;
    if (cc <= 0.0) { continue; }
    let el = cc * cc * 0.5 * PI;
    // d(elevation)/d(row) for el = c^2 * pi/2 with c = 1 - 2 row/(H-1).
    let dEl = 2.0 * PI * cc / f32(SKY_LUT_H - 1u);
    let w = sin(el) * cos(el) * dEl * dAz; // cos(theta) * solid angle
    for (var x = 0u; x < SKY_LUT_W; x++) {
      let sky = skyView[y * SKY_LUT_W + x].rgb;
      clear += sky * w;
      if (volumes.cloudsOn != 0u) {
        let az = f32(x) / f32(SKY_LUT_W) * TWO_PI;
        let cv = sampleCloudView(vec3f(cos(el) * sin(az), sin(el), cos(el) * cos(az)));
        cloudy += (sky * cv.a + cv.rgb) * w;
      } else {
        cloudy += sky * w;
      }
    }
  }
  partialClear[li] = clear;
  partialCloudy[li] = cloudy;
  workgroupBarrier();
  if (li == 0u) {
    var a = vec3f(0.0);
    var b = vec3f(0.0);
    for (var i = 0u; i < 64u; i++) { a += partialClear[i]; b += partialCloudy[i]; }
    var shadow = 0.0;
    for (var k = 0u; k < 8u; k++) {
      shadow += cloudShadowAt(vec3f(0.0, volumes.viewRadius, 0.0), (f32(k) + 0.5) / 8.0);
    }
    irradianceOut[0] = vec4f(a, 1.0);
    irradianceOut[1] = vec4f(b, 1.0);
    irradianceOut[2] = vec4f(shadow / 8.0, 0.0, 0.0, 1.0);
  }
}
`;
