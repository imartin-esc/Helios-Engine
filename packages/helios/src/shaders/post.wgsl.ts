import { GBUFFER_VEC4S } from './common.wgsl.ts';
/**
 * Post effects on the denoised HDR image, in exposed linear colour
 * (render/passes/PostPass.ts):
 *
 *   - Bloom: the glow real lenses put around bright light. The image is
 *     downsampled into a chain of ever-blurrier levels (Jimenez, "Next
 *     generation post processing in Call of Duty: Advanced Warfare", 2014),
 *     summed back up, and a small fraction of the image is replaced by it.
 *     Energy conserving, no threshold: everything blooms in proportion to its
 *     brightness, so only very bright light shows a visible halo.
 *   - God rays: screen-space crepuscular rays (Mitchell, GPU Gems 3 ch. 13).
 *     Sky pixels around the sun are blurred radially towards it, so gaps in
 *     clouds, leaves or buildings throw streaks of light across the image.
 *     The blur is a zoom about the sun, sampled uniformly in log scale: zooms
 *     compose by multiplying, so a fine pass followed by a coarse one covers
 *     the whole ray seamlessly (~1000 effective taps, no noise, no stamping).
 *   - Lens flare: ghosts and a halo (Chapman, "Pseudo lens flare", 2013).
 *     Only light seen straight from a source (the sun, sky and emitters, not
 *     their reflections in mirrors or glass) can flare: the path tracer
 *     writes it separately. Light far brighter than average is blurred down to 1/8 resolution, then
 *     sampled along the line through the image centre: reflections between
 *     lens elements form tinted, mirrored images of bright sources there.
 */
export const POST_WORKGROUP = 8;

export const postWGSL = /* wgsl */ `
struct PostParams {
  srcSize: vec2u,
  dstSize: vec2u,
  exposure: f32,
  karis: u32,        // 1 on the first bloom downsample: weight taps by 1/(1+luma) against fireflies
  maxLum: f32,       // god-ray source luminance clamp (exposed)
  decay: f32,        // god-ray falloff along the ray (0 = none)
  sunUV: vec2f,
  logRange: f32,     // god rays: this pass zooms towards the sun by scale factors exp(-logRange * t), t in [0, 1)
  falloff: f32,      // god rays: exponent of the cosine weight around the sun
  sunDir: vec3f,
  tapOffset: f32,    // god rays: 0.5 on the fine pass (centred taps), 0 on the coarse one
  threshold: f32,    // lens flare: exposed luminance above which light flares
  aspect: f32,       // width / height
  flareBlend: f32,   // lens flare: weight of this frame against the previous flare (temporal smoothing)
  pad1: f32,
}

@group(0) @binding(0) var<uniform> params: PostParams;
@group(0) @binding(1) var<storage, read> accum: array<vec4f>;
@group(0) @binding(2) var<storage, read> gbuffer: array<vec4f>;
@group(0) @binding(3) var srcTex: texture_2d<f32>;
@group(0) @binding(4) var samp: sampler;
@group(0) @binding(5) var dst: texture_storage_2d<rgba16float, write>;
@group(0) @binding(6) var addTex: texture_2d<f32>;
@group(0) @binding(7) var add2Tex: texture_2d<f32>;
@group(0) @binding(8) var directTex: texture_2d<f32>;   // unfilterable rgba32float, read with textureLoad

const WG: u32 = ${POST_WORKGROUP}u;
const HALF_MAX: f32 = 60000.0;
const RAY_THRESHOLD: f32 = 0.5;   // exposed luminance: only sky clearly brighter than average casts rays

fn luma(c: vec3f) -> f32 { return dot(c, vec3f(0.2126, 0.7152, 0.0722)); }

// Denoised radiance x exposure, sanitised for half floats.
@compute @workgroup_size(WG, WG)
fn prepare(@builtin(global_invocation_id) id: vec3u) {
  if (any(id.xy >= params.dstSize)) { return; }
  let v = accum[id.y * params.dstSize.x + id.x];
  var c = v.rgb / max(v.a, 1.0) * params.exposure;
  c = select(vec3f(0.0), c, c == c);   // NaN -> 0
  textureStore(dst, id.xy, vec4f(clamp(c, vec3f(0.0), vec3f(HALF_MAX)), 1.0));
}

fn tap(uv: vec2f) -> vec3f { return textureSampleLevel(srcTex, samp, uv, 0.0).rgb; }

fn karisAvg(a: vec3f, b: vec3f, c: vec3f, d: vec3f) -> vec3f {
  if (params.karis == 0u) { return (a + b + c + d) * 0.25; }
  let wa = 1.0 / (1.0 + luma(a));
  let wb = 1.0 / (1.0 + luma(b));
  let wc = 1.0 / (1.0 + luma(c));
  let wd = 1.0 / (1.0 + luma(d));
  return (a * wa + b * wb + c * wc + d * wd) / (wa + wb + wc + wd);
}

// 13-tap downsample: five overlapping 2x2 boxes, weighted 0.5 centre / 0.125 corners.
@compute @workgroup_size(WG, WG)
fn downsample(@builtin(global_invocation_id) id: vec3u) {
  if (any(id.xy >= params.dstSize)) { return; }
  let uv = (vec2f(id.xy) + 0.5) / vec2f(params.dstSize);
  let t = 1.0 / vec2f(params.srcSize);
  let a = tap(uv + t * vec2f(-2.0, -2.0));
  let b = tap(uv + t * vec2f(0.0, -2.0));
  let c = tap(uv + t * vec2f(2.0, -2.0));
  let d = tap(uv + t * vec2f(-1.0, -1.0));
  let e = tap(uv + t * vec2f(1.0, -1.0));
  let f = tap(uv + t * vec2f(-2.0, 0.0));
  let g = tap(uv);
  let h = tap(uv + t * vec2f(2.0, 0.0));
  let i = tap(uv + t * vec2f(-1.0, 1.0));
  let j = tap(uv + t * vec2f(1.0, 1.0));
  let k = tap(uv + t * vec2f(-2.0, 2.0));
  let l = tap(uv + t * vec2f(0.0, 2.0));
  let m = tap(uv + t * vec2f(2.0, 2.0));
  let o = karisAvg(d, e, i, j) * 0.5
        + karisAvg(a, b, f, g) * 0.125 + karisAvg(b, c, g, h) * 0.125
        + karisAvg(f, g, k, l) * 0.125 + karisAvg(g, h, l, m) * 0.125;
  textureStore(dst, id.xy, vec4f(min(o, vec3f(HALF_MAX)), 1.0));
}

// 3x3 tent upsample of the coarser level, added to this level's downsample.
@compute @workgroup_size(WG, WG)
fn upsample(@builtin(global_invocation_id) id: vec3u) {
  if (any(id.xy >= params.dstSize)) { return; }
  let uv = (vec2f(id.xy) + 0.5) / vec2f(params.dstSize);
  let t = 1.0 / vec2f(params.srcSize);
  var s = tap(uv) * 4.0;
  s += (tap(uv + vec2f(-t.x, 0.0)) + tap(uv + vec2f(t.x, 0.0)) + tap(uv + vec2f(0.0, -t.y)) + tap(uv + vec2f(0.0, t.y))) * 2.0;
  s += tap(uv - t) + tap(uv + t) + tap(uv + vec2f(t.x, -t.y)) + tap(uv + vec2f(-t.x, t.y));
  let base = textureLoad(addTex, id.xy, 0).rgb;
  textureStore(dst, id.xy, vec4f(min(base + s / 16.0, vec3f(HALF_MAX)), 1.0));
}

// God-ray source at half resolution: sky (and clouds) near the sun, clamped
// so the sun disk does not swamp everything.
@compute @workgroup_size(WG, WG)
fn godRayMask(@builtin(global_invocation_id) id: vec3u) {
  if (any(id.xy >= params.dstSize)) { return; }
  var sum = vec3f(0.0);
  for (var k = 0u; k < 4u; k++) {
    let p = min(id.xy * 2u + vec2u(k & 1u, k >> 1u), params.srcSize - 1u);
    let o = (p.y * params.srcSize.x + p.x) * ${GBUFFER_VEC4S}u;
    let g0 = gbuffer[o];
    if (g0.w >= 0.0) { continue; }                  // geometry blocks the light
    let rd = -gbuffer[o + 1u].xyz;
    let w = pow(max(dot(rd, params.sunDir), 0.0), params.falloff);
    let c = textureLoad(srcTex, p, 0).rgb;
    // Only light well above the surrounding sky casts rays (soft threshold),
    // otherwise the bright sky around a low sun turns into a flat haze.
    let l = luma(c);
    let keep = clamp(l - RAY_THRESHOLD, 0.0, params.maxLum);
    sum += c * (keep / max(l, 1e-6)) * w;
  }
  textureStore(dst, id.xy, vec4f(sum * 0.25, 1.0));
}

// Lens-flare source at half resolution: light above the threshold, at its
// full brightness. Not clamped: a ghost's brightness is proportional to the
// energy (radiance x area) of its light, so the sun's disk flares strongly
// while a sub-pixel glint on a mirror barely does. (Clamping per pixel made a
// one-pixel glint flare nearly as much as the sun, and flicker with its noise.)
@compute @workgroup_size(WG, WG)
fn flareSource(@builtin(global_invocation_id) id: vec3u) {
  if (any(id.xy >= params.dstSize)) { return; }
  var sum = vec3f(0.0);
  for (var k = 0u; k < 4u; k++) {
    let p = min(id.xy * 2u + vec2u(k & 1u, k >> 1u), params.srcSize - 1u);
    // Source: light seen straight from the sun, sky and emitters (not via
    // mirrors or glass), pre-exposure; see directLightOut in the path tracer.
    let raw = textureLoad(directTex, p, 0).rgb * params.exposure;
    let c = select(vec3f(0.0), min(raw, vec3f(HALF_MAX)), raw == raw);
    let l = luma(c);
    sum += c * (max(l - params.threshold, 0.0) / max(l, 1e-6));
  }
  textureStore(dst, id.xy, vec4f(min(sum * 0.25, vec3f(HALF_MAX)), 1.0));
}

// Minimum of the blurred flare source over this and the two previous frames
// (addTex, add2Tex): sparkles that last a frame or two (the sun's tiny image
// through curved glass, caught by some frames' samples and not others) drop
// out; steady light passes at full strength, two frames late.
@compute @workgroup_size(WG, WG)
fn flareSteady(@builtin(global_invocation_id) id: vec3u) {
  if (any(id.xy >= params.dstSize)) { return; }
  let now = textureLoad(srcTex, id.xy, 0).rgb;
  let before = min(textureLoad(addTex, id.xy, 0).rgb, textureLoad(add2Tex, id.xy, 0).rgb);
  textureStore(dst, id.xy, vec4f(select(now, min(now, before), params.flareBlend < 1.0), 1.0));
}

const GHOSTS: u32 = 6u;
const GHOST_SPACING: f32 = 0.38;
const HALO_RADIUS: f32 = 0.42;
const CHROMA: f32 = 0.003;

// Red, green and blue taps pulled apart along 'dir' (lens dispersion).
fn chromaTap(uv: vec2f, dir: vec2f) -> vec3f {
  return vec3f(tap(uv + dir).r, tap(uv).g, tap(uv - dir).b);
}

// 0 at the image edge (as wide as it is tall), 1 at the centre.
fn centreWeight(uv: vec2f) -> f32 {
  let d = (uv - 0.5) * vec2f(params.aspect, 1.0);
  return max(0.0, 1.0 - length(d) / (0.5 * length(vec2f(params.aspect, 1.0))));
}

fn ghostTint(i: u32) -> vec3f {
  switch (i) {
    case 0u: { return vec3f(1.0, 0.85, 0.6); }
    case 1u: { return vec3f(0.45, 0.65, 1.0); }
    case 2u: { return vec3f(0.7, 1.0, 0.6); }
    case 3u: { return vec3f(1.0, 0.55, 0.75); }
    case 4u: { return vec3f(0.55, 0.9, 1.0); }
    default: { return vec3f(1.0, 0.75, 0.45); }
  }
}

// Ghosts and halo from the blurred source, at quarter resolution, blended with
// the previous frame's flare (addTex): rare, very bright samples (the sun seen
// through curved glass) would otherwise make the ghosts flicker.
@compute @workgroup_size(WG, WG)
fn lensFlare(@builtin(global_invocation_id) id: vec3u) {
  if (any(id.xy >= params.dstSize)) { return; }
  let uv = (vec2f(id.xy) + 0.5) / vec2f(params.dstSize);
  // Ghosts lie on the line from a light through the centre, mirrored.
  let flipped = 1.0 - uv;
  let toCentre = 0.5 - flipped;
  let ghostStep = toCentre * GHOST_SPACING;
  let len = length(toCentre * vec2f(params.aspect, 1.0));
  // Unit length in height units (aspect corrected), so the halo is round.
  let dir = toCentre / max(len, 1e-6);
  let ca = dir * CHROMA;
  var sum = vec3f(0.0);
  for (var i = 0u; i < GHOSTS; i++) {
    let o = flipped + ghostStep * f32(i);
    if (any(o < vec2f(0.0)) || any(o > vec2f(1.0))) { continue; }
    sum += chromaTap(o, ca * (1.0 + f32(i))) * ghostTint(i) * pow(centreWeight(o), 4.0);
  }
  // Halo: a ring of fixed radius around the image centre, traced out by lights near it.
  let ho = flipped + dir * HALO_RADIUS;
  if (len > 1e-6 && all(ho >= vec2f(0.0)) && all(ho <= vec2f(1.0))) {
    sum += chromaTap(ho, ca * 3.0) * (0.5 * pow(centreWeight(ho), 5.0));
  }
  let previous = textureLoad(addTex, id.xy, 0).rgb;
  textureStore(dst, id.xy, vec4f(mix(previous, min(sum, vec3f(HALF_MAX)), params.flareBlend), 1.0));
}

// One cascade of the radial blur: a zoom towards the sun. Taps sit at
// sun + (uv - sun) * exp(-logRange * t). The fine pass covers one step of the
// coarse pass exactly, wherever the pixel is, because zoom factors multiply.
@compute @workgroup_size(WG, WG)
fn godRayBlur(@builtin(global_invocation_id) id: vec3u) {
  if (any(id.xy >= params.dstSize)) { return; }
  let uv = (vec2f(id.xy) + 0.5) / vec2f(params.dstSize);
  let rel = uv - params.sunUV;
  const N: u32 = 32u;
  var sum = vec3f(0.0);
  var wsum = 0.0;
  for (var i = 0u; i < N; i++) {
    let t = (f32(i) + params.tapOffset) / f32(N);
    let w = exp(-params.decay * t);
    sum += tap(params.sunUV + rel * exp(-params.logRange * t)) * w;
    wsum += w;
  }
  textureStore(dst, id.xy, vec4f(sum / wsum, 1.0));
}
`;
