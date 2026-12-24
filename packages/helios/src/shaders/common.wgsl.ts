/**
 * Shared WGSL: constants, data structures, RNG and sampling helpers.
 * Struct layouts here MUST match the TypeScript writers:
 *   - FrameUniforms  -> render/passes/PathTracePass.ts (writeUniforms)
 *   - Triangle       -> scene/Scene.ts (TRIANGLE_FLOATS)
 *   - BVHNode        -> accel/BVH.ts
 *   - Material       -> scene/Material.ts (writeGPU)
 *   - Light          -> scene/Scene.ts (LIGHT_FLOATS)
 *   - Atmosphere     -> scene/Atmosphere.ts (writeGPU); defined in shaders/atmosphere.wgsl.ts
 *   - ProbeGrid      -> render/ProbeVolume.ts (beginFrame; PROBE_UNIFORM_SIZE bytes)
 *   - ShadowCascades -> render/passes/ShadowPass.ts (fit; SHADOW_UNIFORM_SIZE bytes)
 *   - VisibilityUniforms -> render/passes/VisibilityPass.ts (encode); defined in shaders/visibility.wgsl.ts
 */
/**
 * vec4s per pixel in the G-buffer: (position, view depth), (normal, material
 * id), (albedo, filter scale), (previous-frame position, 1 if it moved).
 */
export const GBUFFER_VEC4S = 4;

export const commonWGSL = /* wgsl */ `
const GBUFFER_STRIDE: u32 = ${GBUFFER_VEC4S}u;
const PI: f32 = 3.14159265358979;
const TWO_PI: f32 = 6.28318530717959;
const INV_PI: f32 = 0.318309886183791;
const FAR: f32 = 1e30;
const NO_HIT: u32 = 0xffffffffu;

struct FrameUniforms {
  camPos: vec3f,       frameIndex: u32,
  camRight: vec3f,     spp: u32,
  camUp: vec3f,        maxBounces: u32,
  camForward: vec3f,   tanHalfFov: f32,
  resolution: vec2u,   numLights: u32, numTris: u32,
  sunDir: vec3f,       sunCosAngle: f32,
  sunRadiance: vec3f,  aperture: f32,
  skyZenith: vec3f,    focusDist: f32,
  skyHorizon: vec3f,   seed: u32,
  groundColor: vec3f,  envIntensity: f32,
  fireflyClamp: f32,   rrDepth: u32, photonCount: u32, numCasters: u32,
  sunPhotonProb: f32,  lightPower: f32, pixelArea: f32, filterRadius: f32,
  nightSky: vec3f,     skyModel: u32,   // skyModel: 0 = gradient, 1 = atmosphere LUT
  blueNoiseDims: u32,  // leading dimensions of each camera sample drawn from blue noise
  rasterPrimary: u32,  // 1 = camera rays start at the raster visibility buffer's hits
  jitter: vec2f,       // anti-aliasing sample position of the raster view, in pixels (0.5 = centre)
  numInstances: u32,   // dynamic meshes (records in the BVH buffer from instanceBase)
  instanceBase: u32,
  numStaticTris: u32,  // triangles of the static BVH (the first block of the triangle buffer)
  pad3: u32,
}

// v0.w = material index, n0.w = light selection pdf / area (0 if not emissive)
// Texture coordinates: uv.xy = vertex 0, uv.zw = vertex 1, (v1.w, v2.w) = vertex 2.
struct Triangle {
  v0: vec4f, v1: vec4f, v2: vec4f,
  n0: vec4f, n1: vec4f, n2: vec4f,
  uv: vec4f,
}

struct BVHNode {
  bmin: vec3f, leftFirst: u32,
  bmax: vec3f, count: u32,
}

struct Material {
  baseColor: vec4f,
  emission: vec4f,    // rgb = emitted radiance, w = dispersion (20 / Abbe number)
  // x = metallic, y = roughness, z = transmission, w = ior
  params: vec4f,
  // Texture maps (base colour, metallic-roughness, normal, occlusion), packed:
  // bits 0-15 texture-array layer (0xffff = none), 16-17 wrap u, 18-19 wrap v
  // (0 repeat, 1 clamp, 2 mirror), 20 sRGB.
  maps: vec4u,
  // x = emission map (bitcast, packed like maps), y = normal scale, z = occlusion strength
  maps2: vec4f,
  // Texture transform: uv' = (dot(uvRow0.xy, uv) + uvRow0.z, dot(uvRow1.xy, uv) + uvRow1.z)
  uvRow0: vec4f,
  uvRow1: vec4f,
}

// Irradiance probe grid (render/ProbeVolume.ts).
struct ProbeGrid {
  origin: vec3f,  rays: u32,
  spacing: vec3f, hysteresis: f32,
  counts: vec3u,  enabled: u32,
  rot0: vec4f, rot1: vec4f, rot2: vec4f,   // this frame's random rotation of the ray set (columns)
  maxDistance: f32, tileCols: u32, reset: u32, pad0: u32,
}

// Sun shadow map cascades (render/passes/ShadowPass.ts). For cascade c, rows
// 3c..3c+2 map a world point (p, 1) to shadow-map u, v and depth in [0, 1]
// (0 = towards the sun).
struct ShadowCascades {
  rows: array<vec4f, 12>,
  splits: vec4f,       // far view depth of each cascade
  texelWorld: vec4f,   // world size of one texel per cascade
  count: u32, enabled: u32, size: u32, pad0: u32,
}

struct Light {
  tri: u32,
  area: f32,
  cdf: f32,
  pmf: f32,
}

// ---------------------------------------------------------------- RNG (PCG)
var<private> rngState: u32;

fn pcgHash(v: u32) -> u32 {
  let state = v * 747796405u + 2891336453u;
  let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
  return (word >> 22u) ^ word;
}

/** White-noise uniform in [0, 1). The path tracer's rand() adds blue noise on top. */
fn randWhite() -> f32 {
  rngState = rngState * 747796405u + 2891336453u;
  var w = ((rngState >> ((rngState >> 28u) + 4u)) ^ rngState) * 277803737u;
  w = (w >> 22u) ^ w;
  return f32(w >> 8u) * (1.0 / 16777216.0);
}

// ---------------------------------------------------------------- helpers
fn luminance(c: vec3f) -> f32 {
  return dot(c, vec3f(0.2126, 0.7152, 0.0722));
}

fn maxComponent(c: vec3f) -> f32 {
  return max(c.x, max(c.y, c.z));
}

fn powerHeuristic(a: f32, b: f32) -> f32 {
  let a2 = a * a;
  let b2 = b * b;
  return select(a2 / (a2 + b2), 0.0, a2 + b2 <= 0.0);
}

/** Orthonormal basis with n as the third column (Duff et al. 2017). */
fn basisFromNormal(n: vec3f) -> mat3x3f {
  let s = select(-1.0, 1.0, n.z >= 0.0);
  let a = -1.0 / (s + n.z);
  let b = n.x * n.y * a;
  let t = vec3f(1.0 + s * n.x * n.x * a, s * b, -s * n.x);
  let bt = vec3f(b, s + n.y * n.y * a, -n.y);
  return mat3x3f(t, bt, n);
}

fn sampleCosineHemisphere(u: vec2f) -> vec3f {
  let r = sqrt(u.x);
  let phi = TWO_PI * u.y;
  return vec3f(r * cos(phi), r * sin(phi), sqrt(max(0.0, 1.0 - u.x)));
}

fn sampleConcentricDisk(u: vec2f) -> vec2f {
  let o = 2.0 * u - 1.0;
  if (o.x == 0.0 && o.y == 0.0) { return vec2f(0.0); }
  var r: f32;
  var theta: f32;
  if (abs(o.x) > abs(o.y)) {
    r = o.x;
    theta = (PI / 4.0) * (o.y / o.x);
  } else {
    r = o.y;
    theta = (PI / 2.0) - (PI / 4.0) * (o.x / o.y);
  }
  return r * vec2f(cos(theta), sin(theta));
}

/** Uniform direction inside a cone around +Z. */
fn sampleCone(u: vec2f, cosMax: f32) -> vec3f {
  let cosT = 1.0 - u.x * (1.0 - cosMax);
  let sinT = sqrt(max(0.0, 1.0 - cosT * cosT));
  let phi = TWO_PI * u.y;
  return vec3f(sinT * cos(phi), sinT * sin(phi), cosT);
}

/** Offset a ray origin off a surface along the geometric normal to avoid self-intersection. */
fn offsetRay(p: vec3f, n: vec3f) -> vec3f {
  let scale = max(1.0, maxComponent(abs(p)));
  return p + n * (1e-4 * scale);
}
`;
