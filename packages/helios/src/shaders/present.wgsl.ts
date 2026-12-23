/**
 * Resolve pass: averages the accumulation buffer, applies exposure, adds
 * bloom, god rays and lens flare, darkens the corners (vignette), tonemaps,
 * encodes to sRGB and upscales (bilinear) to the canvas size.
 */
export const presentWGSL = /* wgsl */ `
struct PresentUniforms {
  renderRes: vec2u,
  outputRes: vec2u,
  exposure: f32,      // linear multiplier
  tonemap: u32,       // 0 = none (clamp), 1 = ACES (Hill fit), 2 = Reinhard
  frame: u32,
  bloomKeep: f32,     // fraction of the image kept (1 - bloom strength)
  bloomWeight: f32,   // weight of the bloom texture (sum of all levels)
  rayWeight: f32,     // god-ray strength
  flareWeight: f32,   // lens-flare strength
  vignette: f32,      // 0 = none, 1 = natural (cos^4) lens falloff
}

@group(0) @binding(0) var<uniform> params: PresentUniforms;
@group(0) @binding(1) var<storage, read> accum: array<vec4f>;
// Post effects (render/passes/PostPass.ts), already exposed.
@group(0) @binding(2) var bloomTex: texture_2d<f32>;
@group(0) @binding(3) var raysTex: texture_2d<f32>;
@group(0) @binding(4) var postSampler: sampler;
@group(0) @binding(5) var flareTex: texture_2d<f32>;

struct VSOut {
  @builtin(position) pos: vec4f,
}

@vertex
fn vs(@builtin(vertex_index) i: u32) -> VSOut {
  let uv = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
  var o: VSOut;
  o.pos = vec4f(uv * 2.0 - 1.0, 0.0, 1.0);
  return o;
}

fn fetch(p: vec2i) -> vec3f {
  let res = vec2i(params.renderRes);
  let c = clamp(p, vec2i(0), res - 1);
  let v = accum[u32(c.y) * params.renderRes.x + u32(c.x)];
  return v.rgb / max(v.a, 1.0);
}

// ACES filmic approximation (Stephen Hill), operates in linear sRGB.
fn acesFitted(color: vec3f) -> vec3f {
  let ACESInput = mat3x3f(
    vec3f(0.59719, 0.07600, 0.02840),
    vec3f(0.35458, 0.90834, 0.13383),
    vec3f(0.04823, 0.01566, 0.83777));
  let ACESOutput = mat3x3f(
    vec3f(1.60475, -0.10208, -0.00327),
    vec3f(-0.53108, 1.10813, -0.07276),
    vec3f(-0.07367, -0.00605, 1.07602));
  var v = ACESInput * color;
  let a = v * (v + 0.0245786) - 0.000090537;
  let b = v * (0.983729 * v + 0.4329510) + 0.238081;
  v = a / b;
  return clamp(ACESOutput * v, vec3f(0.0), vec3f(1.0));
}

fn linearToSrgb(c: vec3f) -> vec3f {
  let lo = c * 12.92;
  let hi = 1.055 * pow(c, vec3f(1.0 / 2.4)) - 0.055;
  return select(hi, lo, c <= vec3f(0.0031308));
}

fn hash(p: vec2u) -> f32 {
  var h = p.x * 1664525u + p.y * 1013904223u;
  h = (h ^ (h >> 16u)) * 2246822519u;
  h = h ^ (h >> 13u);
  return f32(h & 0xffffu) / 65535.0;
}

@fragment
fn fs(@builtin(position) fragPos: vec4f) -> @location(0) vec4f {
  let uv = fragPos.xy / vec2f(params.outputRes);
  let p = uv * vec2f(params.renderRes) - 0.5;
  let base = vec2i(floor(p));
  let f = fract(p);
  let c00 = fetch(base);
  let c10 = fetch(base + vec2i(1, 0));
  let c01 = fetch(base + vec2i(0, 1));
  let c11 = fetch(base + vec2i(1, 1));
  var color = mix(mix(c00, c10, f.x), mix(c01, c11, f.x), f.y);

  color = max(color * params.exposure, vec3f(0.0));
  // Sampled unconditionally (uniform control flow); weights are 0 when off.
  let bloom = textureSampleLevel(bloomTex, postSampler, uv, 0.0).rgb;
  let rays = textureSampleLevel(raysTex, postSampler, uv, 0.0).rgb;
  let flare = textureSampleLevel(flareTex, postSampler, uv, 0.0).rgb;
  color = color * params.bloomKeep + bloom * params.bloomWeight + rays * params.rayWeight + flare * params.flareWeight;
  // Vignette: the cos^4 falloff of a lens, with the corners ~40° off axis
  // (tan = 0.84), blended in by strength. In linear light, before tonemapping.
  let aspect = f32(params.outputRes.x) / f32(params.outputRes.y);
  let d = (uv - 0.5) * vec2f(aspect, 1.0) * (2.0 * 0.84 / length(vec2f(aspect, 1.0)));
  let falloff = 1.0 / ((1.0 + dot(d, d)) * (1.0 + dot(d, d)));
  color *= mix(1.0, falloff, params.vignette);
  switch (params.tonemap) {
    case 1u: { color = acesFitted(color); }
    case 2u: { color = color / (1.0 + color); }
    default: { color = clamp(color, vec3f(0.0), vec3f(1.0)); }
  }
  color = linearToSrgb(color);
  // Triangular-ish dither to hide 8-bit banding.
  let n = hash(vec2u(fragPos.xy)) - hash(vec2u(fragPos.yx) + 7u);
  color += n / 255.0;
  return vec4f(color, 1.0);
}
`;
