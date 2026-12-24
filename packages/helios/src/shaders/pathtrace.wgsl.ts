import { commonWGSL } from './common.wgsl.ts';
import { bvhWGSL } from './bvh.wgsl.ts';
import { bsdfWGSL } from './bsdf.wgsl.ts';
import { spectralWGSL } from './spectral.wgsl.ts';
import { skyLookupWGSL } from './atmosphere.wgsl.ts';
import { BLUE_NOISE_SIZE } from '../render/blueNoise.ts';
import { volumesStructWGSL, cloudsWGSL, fogWGSL } from './volumes.wgsl.ts';

export const PATHTRACE_WORKGROUP = 8;
/** Probe atlas tiles: interior texels per side (irradiance, distance moments), plus a 1-texel border. */
export const PROBE_IRRADIANCE_TEXELS = 8;
export const PROBE_DISTANCE_TEXELS = 16;
/** Most rays a probe traces per frame (one workgroup caches them all). */
export const PROBE_MAX_RAYS = 256;
/** Bytes of the ProbeGrid uniform (render/ProbeVolume.ts writes it). */
export const PROBE_UNIFORM_SIZE = 112;
/** Mip levels of the opaque image that rough glass blurs (raster lighting). */
export const GLASS_MIP_LEVELS = 6;
export const LIGHTTRACE_WORKGROUP = 64;
/** Fixed-point scale of the caustic splat buffer (atomic u32, stochastic rounding). */
export const CAUSTIC_SCALE = 4096;

/**
 * Unidirectional path tracer with next-event estimation (emissive triangles +
 * sun disk) and multiple importance sampling.
 *
 * Outputs per frame (accumulation happens in the temporal pass):
 *   current[pixel]           = (mean radiance of this frame's samples, spp)
 *   gbuffer[pixel * 4 + 0]   = (world position, view depth; depth < 0 = sky)
 *   gbuffer[pixel * 4 + 1]   = (shading normal facing the camera, material index; -1 = sky)
 *   gbuffer[pixel * 4 + 2]   = (demodulation albedo, denoise filter scale 0..1; negative = seen
 *                               through refracting glass, see writeGBuffer)
 *   gbuffer[pixel * 4 + 3]   = (previous-frame world position, 1) on moving meshes, else 0;
 *                               w = 2 on moving mirrors and smooth glass: where their surface
 *                               point was (the G-buffer position is what they show)
 * Behind smooth glass and mirrors the G-buffer describes the surface seen
 * through them (primary surface replacement), not the glass itself.
 * The G-buffer comes from an un-jittered ray through the pixel centre so that
 * reprojection and edge-stopping are stable from frame to frame.
 *
 * Caustics (light -> glass... -> diffuse surface seen by the camera) are nearly
 * impossible to find from the camera when lights are small, as with the sun.
 * The 'lightTrace' entry point traces photons from the lights instead and
 * splats every glass-then-diffuse hit straight onto the image (the t=1
 * strategy of bidirectional path tracing). The camera paths drop exactly that
 * path family (camera -> diffuse primary hit -> glass+ -> light) so that
 * nothing is counted twice.
 *
 * Volumes (shaders/volumes.wgsl.ts): height fog is path traced with exact
 * free-flight sampling, next-event estimation and a Henyey-Greenstein phase
 * function. Clouds are ray marched where a ray escapes to the sky: per pixel
 * for camera rays and their mirror/glass chains, from a panorama for all
 * other rays. Sunlight is shadowed by the clouds and attenuated by the fog.
 */
export const pathtraceWGSL = /* wgsl */ `
${commonWGSL}

@group(0) @binding(0) var<uniform> frame: FrameUniforms;
@group(0) @binding(1) var<storage, read> triangles: array<Triangle>;
@group(0) @binding(2) var<storage, read> bvh: array<BVHNode>;
@group(0) @binding(3) var<storage, read> materials: array<Material>;
@group(0) @binding(4) var<storage, read> lights: array<Light>;
@group(0) @binding(5) var<storage, read_write> current: array<vec4f>;
@group(0) @binding(6) var<storage, read_write> gbuffer: array<vec4f>;
// casters[0] = (scene centre, scene radius); casters[1..] = (centre, radius) of transmissive meshes
@group(0) @binding(7) var<storage, read> casters: array<vec4f>;
// Light-traced caustics for this frame: 3 x fixed-point u32 per pixel.
@group(0) @binding(8) var<storage, read_write> caustic: array<atomic<u32>>;
// Physically based sky radiance per direction (shaders/atmosphere.wgsl.ts).
@group(0) @binding(9) var<storage, read> skyView: array<vec4f>;
// Clouds and fog (render/volumeUniforms.ts), and the cloud noise texture.
@group(0) @binding(10) var<uniform> volumes: Volumes;
@group(0) @binding(11) var cloudNoise: texture_3d<f32>;
@group(0) @binding(12) var cloudSampler: sampler;
// Material textures, one per layer, all the same size (render/TextureArray.ts).
@group(0) @binding(13) var materialTextures: texture_2d_array<f32>;
@group(0) @binding(14) var materialSampler: sampler;
// Tileable blue noise, four independent masks (render/blueNoise.ts).
@group(0) @binding(15) var blueNoise: texture_2d<f32>;
// Raster visibility (render/passes/VisibilityPass.ts): triangle index + 1 per
// pixel, at pixel centres and at this frame's anti-aliasing offset.
@group(0) @binding(16) var visibilityCentre: texture_2d<u32>;
@group(0) @binding(17) var visibilityJittered: texture_2d<u32>;

// Irradiance probe volume (ProbeGrid in common.wgsl.ts; "probe volume" below).
@group(0) @binding(18) var<uniform> probes: ProbeGrid;
// Atlases read here: this frame's in the camera pass, last frame's while updating.
@group(0) @binding(19) var probeIrradianceTex: texture_2d<f32>;
@group(0) @binding(20) var probeDistanceTex: texture_2d<f32>;
@group(0) @binding(21) var probeSampler: sampler;
@group(0) @binding(22) var<storage, read_write> probeRays: array<vec4f>;
@group(0) @binding(23) var probeIrradianceOut: texture_storage_2d<rgba16float, write>;
@group(0) @binding(24) var probeDistanceOut: texture_storage_2d<rgba16float, write>;
// Light the camera sees straight from a source this frame: the sky, the sun
// and emitters hit by the camera ray itself, not by reflection or refraction
// (pre-exposure). The lens flare is made from this alone, so glints in mirrors
// and glass do not flare. rgba32float: the sun is brighter than f16 allows.
@group(0) @binding(25) var directLightOut: texture_storage_2d<rgba32float, write>;
var<private> directSeen: vec3f;

// Raster lighting (see "raster lighting" below; render/passes/ShadowPass.ts).
@group(0) @binding(26) var shadowMap: texture_depth_2d_array;
@group(0) @binding(27) var shadowSampler: sampler_comparison;
@group(0) @binding(28) var<uniform> cascades: ShadowCascades;
@group(0) @binding(29) var visibilityGlass: texture_2d<u32>;
// Opaque surface per pixel (jittered view): world position + view depth (w <= 0: sky).
@group(0) @binding(30) var surfacePosTex: texture_2d<f32>;
@group(0) @binding(32) var aoTex: texture_2d<f32>;
@group(0) @binding(33) var surfacePosOut: texture_storage_2d<rgba32float, write>;
@group(0) @binding(35) var aoOut: texture_storage_2d<r32float, write>;
@group(0) @binding(36) var opaqueColorOut: texture_storage_2d<rgba16float, write>;
@group(0) @binding(37) var opaqueColorTex: texture_2d<f32>;
/** Next-event estimation leaves the sun out (raster lighting takes it from the shadow map). */
var<private> skipSunNEE: bool = false;
/** Next-event estimation takes all the direct light (no MIS share left for BSDF sampling): set where a path ends. */
var<private> nextEventOnly: bool = false;

// ------------------------------------------------------------- random numbers
// The first frame.blueNoiseDims random numbers of each camera sample come from
// blue noise: dimension d reads mask d % 4 at the pixel plus an offset hashed
// from (sample, d). Neighbouring pixels thus get evenly spread values for the
// same decision (pixel jitter, light choice, BSDF direction...), so the error
// of a frame is high-frequency noise that the denoiser removes far better than
// white noise. Each sample uses a fresh random offset, so every pixel still
// sees uniformly distributed, independent values over time (unbiased).
// Later dimensions, and the light tracer, use white noise.
const BLUE_NOISE_MASK: u32 = ${BLUE_NOISE_SIZE - 1}u;
var<private> sampleDim: u32 = 0u;
var<private> blueDims: u32 = 0u;
var<private> bluePixel: vec2u;
var<private> blueSeed: u32;

/** Start a new camera sample: its first dimensions use blue noise. */
fn beginBlueNoiseSample(pixel: vec2u, sampleIndex: u32) {
  sampleDim = 0u;
  blueDims = frame.blueNoiseDims;
  bluePixel = pixel;
  blueSeed = pcgHash(sampleIndex * 0x9e3779b9u + frame.seed * 0x632be5abu);
}

fn rand() -> f32 {
  let d = sampleDim;
  sampleDim++;
  if (d >= blueDims) { return randWhite(); }
  let h = pcgHash(blueSeed ^ (d * 0x85ebca6bu));
  let p = (bluePixel + vec2u(h, h >> 8u)) & vec2u(BLUE_NOISE_MASK);
  let v = textureLoad(blueNoise, p, 0)[d & 3u];
  // Spread each of the mask's levels over its whole interval.
  return fract(v + (randWhite() - 0.5) * ${(1 / (BLUE_NOISE_SIZE * BLUE_NOISE_SIZE)).toExponential(6)});
}

/**
 * 2D sample. Within the blue-noise dimensions it uses ONE blue-noise value,
 * mapped onto the unit square along a Hilbert curve (64×64 cells, one per mask
 * level, jittered within the cell). The curve keeps nearby values in nearby
 * cells, so pixels whose values are evenly spread get points evenly spread in
 * 2D. Two independent masks, one per axis, would spread each coordinate on its
 * own but not the points.
 */
fn rand2() -> vec2f {
  if (sampleDim >= blueDims) {
    sampleDim++;
    let a = randWhite();
    let b = randWhite();
    return vec2f(a, b);
  }
  let cell = hilbertCell(min(u32(rand() * ${BLUE_NOISE_SIZE * BLUE_NOISE_SIZE}.0), ${BLUE_NOISE_SIZE * BLUE_NOISE_SIZE - 1}u));
  let j = vec2f(randWhite(), randWhite());
  return (vec2f(cell) + j) * ${(1 / BLUE_NOISE_SIZE).toFixed(8)};
}

/** Cell of the ${BLUE_NOISE_SIZE}×${BLUE_NOISE_SIZE} Hilbert curve at distance d along it. */
fn hilbertCell(d: u32) -> vec2u {
  var t = d;
  var p = vec2u(0u);
  for (var s = 1u; s < ${BLUE_NOISE_SIZE}u; s *= 2u) {
    let rx = 1u & (t / 2u);
    let ry = 1u & (t ^ rx);
    if (ry == 0u) {
      if (rx == 1u) { p = vec2u(s - 1u) - p; }
      p = p.yx;
    }
    p += vec2u(s * rx, s * ry);
    t /= 4u;
  }
  return p;
}

const CAUSTIC_SCALE: f32 = ${CAUSTIC_SCALE}.0;

${bvhWGSL}

/** No raster hit given: trace the ray. */
const TRACE_PRIMARY: u32 = 0xffffffffu;

/**
 * Camera-ray hit from the raster visibility buffer (vis = triangle index + 1,
 * 0 = sky): the ray is intersected with that one triangle instead of the
 * whole BVH. Its barycentrics are clamped to the triangle, since rasterisation
 * and ray tests can disagree by rounding at edges. Falls back to tracing if
 * the ray is (numerically) parallel to the triangle or hits behind the camera.
 */
fn primaryHit(vis: u32, ro: vec3f, rd: vec3f) -> Hit {
  if (vis == TRACE_PRIMARY) { return traceClosest(ro, rd, FAR); }
  var hit: Hit;
  hit.t = FAR;
  hit.tri = NO_HIT;
  if (vis == 0u) { return hit; }
  let tri = triangles[vis - 1u];
  let e1 = tri.v1.xyz - tri.v0.xyz;
  let e2 = tri.v2.xyz - tri.v0.xyz;
  let p = cross(rd, e2);
  let det = dot(e1, p);
  if (abs(det) < 1e-20) { return traceClosest(ro, rd, FAR); }
  let invDet = 1.0 / det;
  let s = ro - tri.v0.xyz;
  let q = cross(s, e1);
  let t = dot(e2, q) * invDet;
  if (!(t > 0.0)) { return traceClosest(ro, rd, FAR); }
  var u = max(dot(s, p) * invDet, 0.0);
  var v = max(dot(rd, q) * invDet, 0.0);
  let uv = u + v;
  if (uv > 1.0) { u /= uv; v /= uv; }
  hit.t = t;
  hit.u = u;
  hit.v = v;
  hit.tri = vis - 1u;
  return hit;
}
${bsdfWGSL}
${spectralWGSL}
${skyLookupWGSL}
${volumesStructWGSL}
${cloudsWGSL}
${fogWGSL}

struct Surface {
  p: vec3f,
  ng: vec3f,        // geometric normal, facing the incoming ray
  ns: vec3f,        // shading normal (normal mapped), facing the incoming ray
  frontFace: bool,  // ray hit the side the normals point to
  mat: u32,
  lightPdfArea: f32,
  m: Material,      // the material with its textures applied at this point
  ao: f32,          // occlusion map: scales light arriving indirectly
}

const NO_MAP: u32 = 0xffffu;

fn hasMap(packed: u32) -> bool { return (packed & 0xffffu) != NO_MAP; }

fn wrapCoord(x: f32, mode: u32) -> f32 {
  if (mode == 1u) { return clamp(x, 0.0, 1.0); }
  if (mode == 2u) { return 1.0 - abs(fract(x * 0.5) * 2.0 - 1.0); }
  return x;
}

fn srgbDecode(c: vec3f) -> vec3f {
  return select(pow((c + 0.055) / 1.055, vec3f(2.4)), c / 12.92, c <= vec3f(0.04045));
}

/** A texel of a packed map (see Material.maps), linear colour. */
fn sampleMap(packed: u32, uv: vec2f, lod: f32) -> vec4f {
  let wuv = vec2f(wrapCoord(uv.x, (packed >> 16u) & 3u), wrapCoord(uv.y, (packed >> 18u) & 3u));
  let c = textureSampleLevel(materialTextures, materialSampler, wuv, packed & 0xffffu, lod);
  return select(c, vec4f(srgbDecode(c.rgb), c.a), (packed & (1u << 20u)) != 0u);
}

fn materialUV(mat: Material, uv: vec2f) -> vec2f {
  return vec2f(dot(mat.uvRow0.xy, uv) + mat.uvRow0.z, dot(mat.uvRow1.xy, uv) + mat.uvRow1.z);
}

/** Emitted radiance of a triangle at barycentrics (u, v), including its emission map. */
fn triangleEmission(tri: Triangle, u: f32, v: f32) -> vec3f {
  let mat = materials[u32(tri.v0.w)];
  let packed = bitcast<u32>(mat.maps2.x);
  if (!hasMap(packed)) { return mat.emission.rgb; }
  let uv = tri.uv.xy * (1.0 - u - v) + tri.uv.zw * u + vec2f(tri.v1.w, tri.v2.w) * v;
  return mat.emission.rgb * sampleMap(packed, materialUV(mat, uv), 0.0).rgb;
}

/** Pixel footprint angle of the camera (radians per pixel), for texture filtering. */
fn pixelSpread() -> f32 {
  return 2.0 * frame.tanHalfFov / f32(frame.resolution.y);
}

/**
 * Surface at a hit. 'cone' is the width of the ray's footprint where it
 * meets the surface (ray cones, Akenine-Möller et al. 2019): it picks the
 * texture mip level, so distant and indirectly seen textures do not alias.
 */
fn surfaceAt(hit: Hit, rd: vec3f, cone: f32) -> Surface {
  let tri = triangles[hit.tri];
  let e1 = tri.v1.xyz - tri.v0.xyz;
  let e2 = tri.v2.xyz - tri.v0.xyz;
  let w = 1.0 - hit.u - hit.v;
  var ns = normalize(tri.n0.xyz * w + tri.n1.xyz * hit.u + tri.n2.xyz * hit.v);
  let crossE = cross(e1, e2);
  var ng = normalize(crossE);
  // Orient the geometric normal with the authored vertex normals so that
  // triangle winding order does not matter.
  if (dot(ng, ns) < 0.0) { ng = -ng; }
  var s: Surface;
  s.p = tri.v0.xyz + e1 * hit.u + e2 * hit.v;
  s.frontFace = dot(rd, ng) < 0.0;
  if (!s.frontFace) {
    ng = -ng;
    ns = -ns;
  }
  s.mat = u32(tri.v0.w);
  s.lightPdfArea = tri.n0.w;
  var m = materials[s.mat];
  s.ao = 1.0;
  let emissionMap = bitcast<u32>(m.maps2.x);
  if (any((m.maps & vec4u(NO_MAP)) != vec4u(NO_MAP)) || hasMap(emissionMap)) {
    let uv2 = vec2f(tri.v1.w, tri.v2.w);
    let uv = materialUV(m, tri.uv.xy * w + tri.uv.zw * hit.u + uv2 * hit.v);
    // UV edges after the texture transform (its linear part).
    let A = mat2x2f(vec2f(m.uvRow0.x, m.uvRow1.x), vec2f(m.uvRow0.y, m.uvRow1.y));
    let d1 = A * (tri.uv.zw - tri.uv.xy);
    let d2 = A * (uv2 - tri.uv.xy);
    let uvDet = d1.x * d2.y - d1.y * d2.x;
    // Mip level: texels under the footprint, stretched by the viewing angle.
    let texels = f32(textureDimensions(materialTextures).x);
    let density = sqrt(abs(uvDet) / max(length(crossE), 1e-20)) * texels;
    let lod = max(0.0, log2(max(cone, 1e-12) * density / max(abs(dot(rd, ng)), 0.1)));
    if (hasMap(m.maps.x)) {
      let c = sampleMap(m.maps.x, uv, lod);
      m.baseColor = vec4f(m.baseColor.rgb * c.rgb, m.baseColor.a * c.a);
    }
    if (hasMap(m.maps.y)) {
      let c = sampleMap(m.maps.y, uv, lod);
      m.params.x *= c.b;
      m.params.y *= c.g;
    }
    if (hasMap(m.maps.w)) {
      s.ao = 1.0 + m.maps2.z * (sampleMap(m.maps.w, uv, lod).r - 1.0);
    }
    if (hasMap(emissionMap)) {
      m.emission = vec4f(m.emission.rgb * sampleMap(emissionMap, uv, lod).rgb, m.emission.w);
    }
    if (hasMap(m.maps.z) && abs(uvDet) > 1e-20) {
      // Tangent frame from the triangle's UV mapping (dp/du, dp/dv), made
      // orthogonal to the smooth normal. glTF normal maps use +Y = up in the
      // image, which is towards -v.
      let r = 1.0 / uvDet;
      let dpdu = (e1 * d2.y - e2 * d1.y) * r;
      let dpdv = (e2 * d1.x - e1 * d2.x) * r;
      let t = dpdu - ns * dot(ns, dpdu);
      if (dot(t, t) > 1e-20) {
        let T = normalize(t);
        var B = cross(ns, T);
        if (dot(B, dpdv) > 0.0) { B = -B; }
        let tn = sampleMap(m.maps.z, uv, lod).xyz * 2.0 - 1.0;
        let n = T * (tn.x * m.maps2.y) + B * (tn.y * m.maps2.y) + ns * max(tn.z, 1e-3);
        if (dot(n, n) > 1e-12) { ns = normalize(n); }
      }
    }
  }
  s.m = m;
  // Avoid shading normals that point away from the viewer.
  if (dot(ns, -rd) <= 0.0) { ns = ng; }
  s.ng = ng;
  s.ns = ns;
  return s;
}

fn skyRadiance(d: vec3f) -> vec3f {
  if (frame.skyModel == 1u) {
    return sampleSkyView(d) + frame.nightSky;
  }
  var c: vec3f;
  if (d.y >= 0.0) {
    c = mix(frame.skyHorizon, frame.skyZenith, sqrt(d.y));
  } else {
    c = mix(frame.skyHorizon, frame.groundColor, pow(min(1.0, -d.y * 4.0), 0.5));
  }
  return c * frame.envIntensity;
}

fn sunEnabled() -> bool {
  return frame.sunCosAngle < 1.0 && maxComponent(frame.sunRadiance) > 0.0;
}

fn sunPdf() -> f32 {
  return 1.0 / (TWO_PI * (1.0 - frame.sunCosAngle));
}

fn cloudsActive() -> bool {
  return volumes.cloudsOn != 0u && frame.skyModel == 1u;
}

/** Scene position (scene units) to cloud space (km, planet centred, scene origin at the viewer). */
fn toPlanet(p: vec3f) -> vec3f {
  let k = volumes.kmPerUnit;
  return vec3f(p.x * k, volumes.viewRadius + p.y * k, p.z * k);
}

/** Sunlight surviving the clouds and the fog on its way to p (occlusion by geometry not included). */
fn sunVolumeTransmittance(p: vec3f, wi: vec3f) -> f32 {
  var t = fogTransmittance(p, wi, FAR);
  if (cloudsActive() && t > 0.0) { t *= cloudShadowAt(toPlanet(p), rand()); }
  return t;
}

/** Sky + clouds seen along an escaping ray. w = sun disk visibility through the clouds. */
fn skyWithClouds(ro: vec3f, rd: vec3f, primary: bool) -> vec4f {
  var sky = skyRadiance(rd);
  if (!cloudsActive()) { return vec4f(sky, 1.0); }
  if (primary) {
    // The steps are shared between the pixel's samples: each sample's march is
    // jittered, so their average is as good as one march with all the steps.
    let c = marchClouds(toPlanet(ro), rd, max(16u, volumes.steps / frame.spp), rand());
    return vec4f(sky * c.alpha + c.L, c.transmittance);
  }
  let c = sampleCloudView(rd);
  return vec4f(sky * c.a + c.rgb, c.a);
}

/** Pick an emissive triangle proportionally to power (binary search on the CDF). */
fn pickLight(u: f32) -> u32 {
  var lo = 0u;
  var hi = frame.numLights - 1u;
  while (lo < hi) {
    let mid = (lo + hi) / 2u;
    if (lights[mid].cdf < u) { lo = mid + 1u; } else { hi = mid; }
  }
  return lo;
}

/** BSDF of the lobe chosen at this vertex: opaque (diffuse + specular) or rough dielectric. */
fn evalLobe(mat: Material, V: vec3f, L: vec3f, dielectric: bool, entering: bool, ior: f32) -> BsdfEval {
  if (dielectric) { return evalDielectric(mat, V, L, entering, ior); }
  return evalOpaque(mat, V, L);
}

/**
 * Next-event estimation towards emissive geometry and the sun, MIS-weighted.
 * For a rough dielectric lobe the light may also be behind the surface
 * (transmission); the shadow ray then starts on that side.
 */
fn sampleDirect(s: Surface, mat: Material, V: vec3f, toLocal: mat3x3f, dielectric: bool, ior: f32) -> vec3f {
  var L = vec3f(0.0);

  if (frame.numLights > 0u) {
    // One 2D sample picks the light and the point on it: the part of u.x within
    // the chosen light's CDF interval is reused, so blue noise spreads the
    // sampled points evenly over all lights together.
    var uv = rand2();
    let li = pickLight(uv.x);
    let light = lights[li];
    let tri = triangles[light.tri];
    uv.x = clamp((uv.x - (light.cdf - light.pmf)) / max(light.pmf, 1e-30), 0.0, 0.99999994);
    let su = sqrt(uv.x);
    let b0 = 1.0 - su;
    let b1 = uv.y * su;
    let e1 = tri.v1.xyz - tri.v0.xyz;
    let e2 = tri.v2.xyz - tri.v0.xyz;
    let lp = tri.v0.xyz + e1 * b1 + e2 * (su - b1);
    var ln = normalize(cross(e1, e2));
    let lns = tri.n0.xyz * b0 + tri.n1.xyz * b1 + tri.n2.xyz * (su - b1);
    if (dot(ln, lns) < 0.0) { ln = -ln; }
    let front = dot(lp - s.p, s.ng) > 0.0;
    let origin = offsetRay(s.p, select(-s.ng, s.ng, front));
    let toLight = lp - origin;
    let dist2 = dot(toLight, toLight);
    let dist = sqrt(dist2);
    let wi = toLight / dist;
    let cosL = dot(-wi, ln);
    let Lloc = toLocal * wi;
    // Geometric and shading side must agree; opaque lobes only see the front.
    if (cosL > 1e-6 && (front || dielectric) && (Lloc.z > 0.0) == front) {
      let e = evalLobe(mat, V, Lloc, dielectric, s.frontFace, ior);
      if (e.pdf > 0.0) {
        let pdfLight = light.pmf * dist2 / (light.area * cosL);
        if (!traceOccluded(origin, wi, dist * (1.0 - 1e-4))) {
          let Le = triangleEmission(tri, b1, su - b1);
          let w = select(powerHeuristic(pdfLight, e.pdf), 1.0, nextEventOnly);
          L += Le * e.f * (abs(Lloc.z) * w * fogTransmittance(origin, wi, dist) / pdfLight);
        }
      }
    }
  }

  if (sunEnabled() && !skipSunNEE) {
    let frameSun = basisFromNormal(frame.sunDir);
    let wi = frameSun * sampleCone(rand2(), frame.sunCosAngle);
    let Lloc = toLocal * wi;
    let front = dot(wi, s.ng) > 0.0;
    if ((front || dielectric) && (Lloc.z > 0.0) == front && Lloc.z != 0.0) {
      let e = evalLobe(mat, V, Lloc, dielectric, s.frontFace, ior);
      let origin = offsetRay(s.p, select(-s.ng, s.ng, front));
      if (e.pdf > 0.0 && !traceOccluded(origin, wi, FAR)) {
        let pdfSun = sunPdf();
        let w = select(powerHeuristic(pdfSun, e.pdf), 1.0, nextEventOnly);
        L += frame.sunRadiance * e.f * (abs(Lloc.z) * w * sunVolumeTransmittance(origin, wi) / pdfSun);
      }
    }
  }
  return L;
}

/** Sunlight scattered towards -rd at the fog point p (per unit scattering coefficient), MIS against phase sampling. */
fn fogSunAt(p: vec3f, rd: vec3f) -> vec3f {
  if (!sunEnabled()) { return vec3f(0.0); }
  let wi = basisFromNormal(frame.sunDir) * sampleCone(rand2(), frame.sunCosAngle);
  if (traceOccluded(p, wi, FAR)) { return vec3f(0.0); }
  let ph = hgPhase(dot(rd, wi), volumes.fogG);
  let pdfSun = sunPdf();
  return frame.sunRadiance * (ph * powerHeuristic(pdfSun, ph) * sunVolumeTransmittance(p, wi) / pdfSun);
}

/**
 * Light from the emissive triangles scattered once by the fog along the ray
 * segment [0, tSurface]. The scattering point is picked by equiangular
 * sampling towards a point on a light (Kulla & Fajardo 2012), which cancels
 * the 1/distance² peak next to a lamp that makes uniform sampling so noisy.
 * Includes sigma * transmittance to the point; the caller multiplies by the albedo.
 */
fn fogLightsSegment(ro: vec3f, rd: vec3f, tSurface: f32) -> vec3f {
  if (frame.numLights == 0u) { return vec3f(0.0); }
  let iv = fogInterval(ro, rd, tSurface);
  if (iv.y <= iv.x) { return vec3f(0.0); }
  let light = lights[pickLight(rand())];
  let tri = triangles[light.tri];
  let uv = rand2();
  let su = sqrt(uv.x);
  let b1 = uv.y * su;
  let e1 = tri.v1.xyz - tri.v0.xyz;
  let e2 = tri.v2.xyz - tri.v0.xyz;
  let lp = tri.v0.xyz + e1 * b1 + e2 * (su - b1);
  var ln = normalize(cross(e1, e2));
  let lns = tri.n0.xyz * (1.0 - su) + tri.n1.xyz * b1 + tri.n2.xyz * (su - b1);
  if (dot(ln, lns) < 0.0) { ln = -ln; }

  let delta = dot(lp - ro, rd);
  let D = max(length(ro + rd * delta - lp), 1e-4);
  let thA = atan2(iv.x - delta, D);
  let thB = atan2(min(iv.y, 1e8) - delta, D);
  if (thB - thA < 1e-7) { return vec3f(0.0); }
  let t = delta + D * tan(mix(thA, thB, rand()));
  let pdfT = D / ((thB - thA) * (D * D + (t - delta) * (t - delta)));
  let x = ro + rd * t;
  let sigma = fogSigmaAt(x);
  if (sigma <= 0.0) { return vec3f(0.0); }

  let toLight = lp - x;
  let dist2 = dot(toLight, toLight);
  let dist = sqrt(dist2);
  let wi = toLight / dist;
  let cosL = dot(-wi, ln);
  if (cosL <= 1e-6 || traceOccluded(x, wi, dist * (1.0 - 1e-4))) { return vec3f(0.0); }
  let ph = hgPhase(dot(rd, wi), volumes.fogG);
  let pdfLight = light.pmf * dist2 / (light.area * cosL);
  let Le = triangleEmission(tri, b1, su - b1);
  let toPoint = sigma * fogTransmittance(ro, rd, t) / pdfT;
  return Le * (ph * powerHeuristic(pdfLight, ph) * fogTransmittance(x, wi, dist) * toPoint / pdfLight);
}

/**
 * Random number for this camera sample's wavelength (used only if the path
 * meets dispersive glass). A per-pixel golden-ratio (R1) sequence over frames
 * and samples, so each pixel sweeps the spectrum evenly and dispersion's colour
 * noise averages out much faster than with independent random wavelengths.
 */
var<private> wavelengthU: f32;

/**
 * Firefly clamp for one contribution. Only light that has already bounced off
 * a rough surface (or scattered in fog) is clamped: that is where fireflies
 * come from (a rare path finding a small, bright light). Light seen directly,
 * through mirrors and glass, or lighting the first rough surface keeps its
 * real brightness, so the sun, its glints and its bloom are not dimmed.
 */
fn clampIndirect(c: vec3f, indirect: bool) -> vec3f {
  if (!indirect || frame.fireflyClamp <= 0.0) { return c; }
  let m = maxComponent(c);
  return select(c, c * (frame.fireflyClamp / m), m > frame.fireflyClamp);
}

/** firstVis: raster visibility of the camera ray (see primaryHit), or TRACE_PRIMARY. */
fn tracePath(roIn: vec3f, rdIn: vec3f, firstVis: u32) -> vec3f {
  var ro = roIn;
  var rd = rdIn;
  var radiance = vec3f(0.0);
  var throughput = vec3f(1.0);
  var lastPdf = 1.0;
  var lastDelta = true; // camera rays count emission fully
  // Rough (non-specular) scattering vertices so far, fog included: decides what clampIndirect clamps.
  var roughVertices = 0u;
  var lambda = 0.0;     // 0 = not yet spectral
  // Primary vertex was diffuse/glossy and every vertex since was glass: the
  // light tracer covers these paths once at least one glass vertex follows.
  var causticPath = false;
  var lastGlass = false;
  let lightTraced = frame.photonCount > 0u;

  // Camera ray, possibly continued through mirrors and smooth glass: sees sharp, per-pixel clouds.
  var primary = true;
  // Ray cone for texture filtering: footprint width at the ray origin and its spread angle.
  var coneWidth = 0.0;
  var coneSpread = pixelSpread();

  // With probes, smooth mirrors and glass do not use up bounces (up to 4 of them).
  var extra = 0u;
  for (var bounce = 0u; bounce < frame.maxBounces + extra; bounce++) {
    var hit: Hit;
    if (bounce == 0u) { hit = primaryHit(firstVis, ro, rd); } else { hit = traceClosest(ro, rd, FAR); }

    if (volumes.fogOn != 0u) {
      let tSurface = select(hit.t, FAR, hit.tri == NO_HIT);
      // Light scattered once by the fog along this segment, estimated on every
      // ray (not only those that happen to scatter). Sun: a point sampled in
      // proportion to sigma * transmittance, weighted by the chance of
      // scattering at all. Far less noisy than collision-only estimates.
      // Lamps use equiangular sampling instead (see fogLightsSegment).
      let tFar = fogTransmittance(ro, rd, tSurface);
      if (tFar < 1.0) {
        var inscatter = fogLightsSegment(ro, rd, tSurface);
        let tn = fogSampleDistance(ro, rd, rand() * (1.0 - tFar), tSurface);
        if (tn < tSurface) { inscatter += (1.0 - tFar) * fogSunAt(ro + rd * tn, rd); }
        radiance += clampIndirect(throughput * volumes.fogAlbedo * inscatter, roughVertices > 0u);
      }
      // Multiple scattering: the path scatters before reaching the surface (or
      // the sky) with probability 1 - transmittance. Direct light at that
      // vertex is already covered by the estimate above.
      let ts = fogSampleDistance(ro, rd, rand(), tSurface);
      if (ts < tSurface) {
        let p = ro + rd * ts;
        throughput *= volumes.fogAlbedo;
        roughVertices++;
        // Sampling the phase function exactly: weight 1, pdf = phase value.
        let next = sampleHG(rd, volumes.fogG, rand2());
        lastPdf = hgPhase(dot(rd, next), volumes.fogG);
        lastDelta = false;
        primary = false;
        causticPath = false;
        lastGlass = false;
        ro = p;
        rd = next;
        if (bounce + 1u >= frame.rrDepth) {
          let q = clamp(maxComponent(throughput), 0.05, 0.95);
          if (rand() > q) { break; }
          throughput /= q;
        }
        continue;
      }
    }

    if (hit.tri == NO_HIT) {
      let sky = skyWithClouds(ro, rd, primary);
      var env = sky.rgb;
      let skipSun = lightTraced && causticPath && lastGlass;
      if (sunEnabled() && !skipSun && dot(rd, frame.sunDir) >= frame.sunCosAngle) {
        let w = select(powerHeuristic(lastPdf, sunPdf()), 1.0, lastDelta);
        env += frame.sunRadiance * (w * sky.w);
      }
      // Rough vertices before the one this ray left from.
      radiance += clampIndirect(throughput * env, roughVertices > select(1u, 0u, lastDelta));
      if (bounce == 0u) { directSeen = env; }
      break;
    }

    coneWidth += coneSpread * hit.t;
    let s = surfaceAt(hit, rd, coneWidth);
    let mat = s.m;

    // Emission (one-sided).
    if (s.frontFace && maxComponent(mat.emission.rgb) > 0.0 && !(lightTraced && causticPath && lastGlass)) {
      var w = 1.0;
      if (!lastDelta && s.lightPdfArea > 0.0) {
        let cosL = max(dot(-rd, s.ng), 1e-6);
        let pdfLight = s.lightPdfArea * hit.t * hit.t / cosL;
        w = powerHeuristic(lastPdf, pdfLight);
      }
      radiance += clampIndirect(throughput * mat.emission.rgb * w, roughVertices > select(1u, 0u, lastDelta));
      if (bounce == 0u) { directSeen = mat.emission.rgb; }
    }

    let basis = basisFromNormal(s.ns);
    let toLocal = transpose(basis);
    let V = toLocal * (-rd);

    let transmissionProb = mat.params.z * (1.0 - mat.params.x);
    if (probes.enabled != 0u && extra < 4u && smoothVertex(mat)) { extra++; }
    var bs: BsdfSample;
    if (probes.enabled != 0u && bounce + 1u >= frame.maxBounces + extra && transmissionProb < 0.5) {
      // Last bounce: direct light in full, then the probes' bounce light, instead of
      // continuing a path that would end in black.
      nextEventOnly = true;
      radiance += clampIndirect(throughput * sampleDirect(s, mat, V, toLocal, false, 0.0), roughVertices > 0u);
      nextEventOnly = false;
      radiance += clampIndirect(throughput * probeTerm(s, mat, -rd), true);
      break;
    } else if (transmissionProb > 0.0 && rand() < transmissionProb) {
      var ior = mat.params.w;
      if (mat.emission.w > 0.0) {
        if (lambda == 0.0) {
          let spec = sampleSpectrum(wavelengthU);
          lambda = spec.w;
          throughput *= spec.xyz;
        }
        ior = dispersedIor(ior, mat.emission.w, lambda);
      }
      if (bounce == 0u) { causticPath = false; }
      // Rough glass samples lights directly, except where the light tracer
      // already covers the path (diffuse primary hit, then only glass).
      if (!dielectricIsDelta(mat) && !(lightTraced && causticPath)) {
        radiance += clampIndirect(throughput * sampleDirect(s, mat, V, toLocal, true, ior), roughVertices > 0u);
      }
      bs = sampleDielectric(mat, V, s.frontFace, ior);
      lastGlass = bounce > 0u;
    } else {
      radiance += clampIndirect(throughput * sampleDirect(s, mat, V, toLocal, false, 0.0), roughVertices > 0u);
      bs = sampleOpaque(mat, V);
      causticPath = bounce == 0u;
      lastGlass = false;
    }
    if (!bs.ok) { break; }

    throughput *= bs.weight;
    // Occlusion maps stand for small-scale shadowing the geometry lacks: they
    // dim light arriving indirectly (not the direct light sampled above).
    if (bs.dir.z > 0.0) { throughput *= s.ao; }
    if (!bs.delta) { coneSpread += clamp(mat.params.y * mat.params.y, 0.02, 1.0); }
    lastPdf = bs.pdf;
    lastDelta = bs.delta;
    if (!bs.delta) { roughVertices++; }
    primary = primary && bs.delta;
    rd = fixTerminator(normalize(basis * bs.dir), s.ng, bs.dir.z < 0.0);
    // Offset to the side of the surface the new ray travels into.
    ro = offsetRay(s.p, select(-s.ng, s.ng, dot(rd, s.ng) > 0.0));

    // Russian roulette.
    if (bounce + 1u >= frame.rrDepth) {
      let q = clamp(maxComponent(throughput), 0.05, 0.95);
      if (rand() > q) { break; }
      throughput /= q;
    }
  }
  return radiance;
}

/** Smooth enough that the surface shows a sharp image of what lies behind or in front of it. */
const PSR_MAX_ROUGHNESS: f32 = 0.15;
const PSR_MAX_DEPTH: u32 = 6u;
/** Material ids of see-through pixels: PSR_ID_BASE * (first mirror/glass material + 1) + seen material. */
const PSR_ID_BASE: f32 = 4096.0;
const PSR_SKY: f32 = 4095.0;
/**
 * Glass and mirrors whose image moves with no surface (id
 * PSR_ID_BASE·(material + 1) + PSR_SCREEN_GLASS): raster lighting's glass
 * (a screen-space image of what is behind it) and glass or mirrors that move.
 * The temporal pass keeps only a few frames of history there while anything
 * moves (see temporal.wgsl.ts).
 */
const PSR_SCREEN_GLASS: f32 = 4094.0;
/** Set by rasterMain: the G-buffer describes glass by its own surface. */
var<private> screenSpaceGlass: bool = false;

/**
 * Focal length of a convex mirror at a hit, from how fast the vertex normals
 * turn across the triangle (curvature ≈ 1 / radius). 0 for flat or concave.
 */
fn mirrorFocalLength(tri: Triangle, frontFace: bool) -> f32 {
  let e1 = tri.v1.xyz - tri.v0.xyz;
  let e2 = tri.v2.xyz - tri.v0.xyz;
  let k1 = dot(tri.n1.xyz - tri.n0.xyz, e1) / max(dot(e1, e1), 1e-12);
  let k2 = dot(tri.n2.xyz - tri.n0.xyz, e2) / max(dot(e2, e2), 1e-12);
  // Positive when the normals spread apart: convex seen from the front.
  let k = 0.5 * (k1 + k2) * select(-1.0, 1.0, frontFace);
  return select(0.0, 0.5 / k, k > 1e-3);
}

/**
 * Distance from the mirror to the virtual image of something 'objectDist'
 * beyond it (mirror equation). A flat mirror (f = 0) gives the object
 * distance; a convex one pulls the image in towards its focal point.
 */
fn mirrorImageDistance(objectDist: f32, f: f32) -> f32 {
  if (f <= 0.0) { return objectDist; }
  return objectDist * f / (objectDist + f);
}

/**
 * Image distance behind a mirror, for reprojection. The mirror equation is
 * paraxial, so it is trusted fully where the view meets the mirror head-on and
 * faded out towards grazing rims (cosI → 0), where it is not. The blend is in
 * 1 / distance (on-screen motion is proportional to it), which keeps it smooth:
 * blending distances linearly let reflected sky jump from the focal point to
 * "far" within a few pixels and left a star-shaped pattern in the middle of
 * mirror spheres while moving. objectDist may be infinite (sky).
 */
fn mirrorReprojectDistance(objectDist: f32, f: f32, cosI: f32) -> f32 {
  if (f <= 0.0) { return objectDist; }
  let w = clamp(cosI, 0.0, 1.0);
  let invFlat = 1.0 / max(objectDist, 1e-6);
  let invCurved = 1.0 / f + invFlat; // = 1 / mirrorImageDistance
  return 1.0 / max(mix(invFlat, invCurved, w), 1e-6);
}

/** Householder reflection matrix for a mirror with unit normal m. */
fn mirrorMatrix(m: vec3f) -> mat3x3f {
  return mat3x3f(
    vec3f(1.0, 0.0, 0.0) - 2.0 * m.x * m,
    vec3f(0.0, 1.0, 0.0) - 2.0 * m.y * m,
    vec3f(0.0, 0.0, 1.0) - 2.0 * m.z * m);
}

/**
 * Primary-surface G-buffer. For smooth glass and mirrors it follows the
 * dominant specular path (refraction, or reflection under total internal
 * reflection / strong Fresnel, or the mirror reflection) to the first surface
 * that is not a smooth glass or mirror ("primary surface replacement"). The
 * G-buffer then describes what is *seen through* the glass, placed at its
 * virtual position along the unfolded camera ray. That way temporal
 * reprojection moves the refracted/reflected image as it really moves instead
 * of gluing it to the glass, and the denoiser finds the edges of that image.
 *
 * Mirror chains are exact for flat mirrors (normals are mirrored too). Chains
 * that refract are approximate; they are flagged with a negative filter scale
 * so the temporal pass keeps their history short and tests it more loosely.
 */
/**
 * Shading normals are interpolated, so at grazing angles a reflection (or
 * refraction) computed from them can point to the wrong side of the actual
 * triangle and get trapped inside the mesh, which shows up as black speckles
 * on the rims of smooth spheres. Mirror such directions across the triangle's
 * plane. 'ng' faces the incoming ray; 'transmit' says which side is wanted.
 */
fn fixTerminator(dir: vec3f, ng: vec3f, transmit: bool) -> vec3f {
  let gd = dot(dir, ng);
  let wrongSide = select(gd <= 0.0, gd >= 0.0, transmit);
  if (!wrongSide) { return dir; }
  let side = select(1.0, -1.0, transmit);
  return normalize(dir - (gd - side * 1e-3) * ng - gd * ng);
}

fn writeGBuffer(pixel: u32, rd0: vec3f, firstVis: u32) {
  let o = pixel * GBUFFER_STRIDE;
  // Motion: only a surface seen directly that moves gets a previous position (w = 1).
  gbuffer[o + 3u] = vec4f(0.0);
  // The first surface belongs to a moving mesh (a moving mirror or glass, if
  // the chain continues), and where that surface point was last frame.
  var firstMoving = false;
  var firstPrevious = vec3f(0.0);
  var ro = frame.camPos;
  var rd = rd0;
  var dist = 0.0;
  var tint = vec3f(1.0);
  var unfold = mat3x3f(vec3f(1.0, 0.0, 0.0), vec3f(0.0, 1.0, 0.0), vec3f(0.0, 0.0, 1.0));
  var firstMat = -1.0;
  var refracted = false;
  // Distance to the last mirror reflection and its focal length (0 = flat).
  var mirrorDist = 0.0;
  var mirrorFocal = 0.0;
  var mirrorCos = 1.0;
  // First glass hit, for views via glass (see the end of this function): its
  // position as the camera sees it (mirrored by any mirror before it), its
  // normal in the same mirrored frame, and its material.
  var glassPos = vec3f(0.0);
  var glassNormal = vec3f(0.0);
  var glassDepth = 0.0;
  var glassMat = 0.0;

  for (var depth = 0u; depth <= PSR_MAX_DEPTH; depth++) {
    var hit: Hit;
    if (depth == 0u) { hit = primaryHit(firstVis, ro, rd); } else { hit = traceClosest(ro, rd, FAR); }
    if (hit.tri == NO_HIT) {
      if (firstMat < 0.0) {
        gbuffer[o] = vec4f(frame.camPos + rd0 * 1e4, -1.0);
        gbuffer[o + 1u] = vec4f(-rd0, -1.0);
        gbuffer[o + 2u] = vec4f(1.0, 1.0, 1.0, 0.0);
      } else {
        // Sky seen through glass/mirror: far away, so it reprojects like the sky,
        // but it still accumulates (the glass surface itself adds noisy reflections).
        // In a convex mirror the sky's image sits at the focal point instead.
        var far = dist + 1e4;
        if (mirrorFocal > 0.0) { far = mirrorDist + min(mirrorReprojectDistance(1e30, mirrorFocal, mirrorCos), 1e4); }
        gbuffer[o] = vec4f(frame.camPos + rd0 * far, far * dot(rd0, frame.camForward));
        gbuffer[o + 1u] = vec4f(-rd0, PSR_ID_BASE * (firstMat + 1.0) + PSR_SKY);
        if (refracted) {
          gbuffer[o] = vec4f(glassPos, glassDepth);
          gbuffer[o + 1u] = vec4f(glassNormal, PSR_ID_BASE * (glassMat + 1.0) + PSR_SKY);
        }
        gbuffer[o + 2u] = vec4f(max(tint, vec3f(0.02)), select(1.0, -1.0, refracted));
        if (firstMoving) {
          // Sky in a moving mirror or glass: as below.
          gbuffer[o + 1u].w = PSR_ID_BASE * (select(firstMat, glassMat, refracted) + 1.0) + PSR_SCREEN_GLASS;
          gbuffer[o + 3u] = vec4f(firstPrevious, 2.0);
        }
      }
      return;
    }
    let s = surfaceAt(hit, rd, (dist + hit.t) * pixelSpread());
    let mat = s.m;
    let metallic = mat.params.x;
    let roughness = mat.params.y;
    let transmissive = mat.params.z * (1.0 - metallic) > 0.5;
    let emissive = maxComponent(mat.emission.rgb) > 0.0;
    // Glossy (rougher) metal is deliberately left out: tracking a blurry
    // reflection by the exact surface it shows splits it into hard-edged
    // patches. Its history is kept honest by variance clipping instead.
    // Glass that shows an image moving with no surface: raster lighting's
    // screen-space glass, and rough glass on a moving mesh. Describe it by its
    // own surface with the short-history code (see PSR_SCREEN_GLASS). Smooth
    // mirrors and glass that move go through the chain below instead (the
    // denoiser then filters the reflected surface) and get the code at the end.
    let movingFirst = firstMat < 0.0 && hit.tri >= frame.numStaticTris;
    if (firstMat < 0.0 && depth == 0u) {
      firstMoving = movingFirst;
      if (movingFirst) { firstPrevious = previousPosition(hit.tri, s.p); }
    }
    if (firstMat < 0.0 && ((screenSpaceGlass && transmissive) || (movingFirst && transmissive && roughness > PSR_MAX_ROUGHNESS))) {
      // On a moving mesh: reproject by its surface's motion (w = 1), with the
      // short, tightly clipped history its id's remainder asks for.
      if (movingFirst) { gbuffer[o + 3u] = vec4f(firstPrevious, 1.0); }
      gbuffer[o] = vec4f(s.p, hit.t * dot(rd, frame.camForward));
      gbuffer[o + 1u] = vec4f(s.ns, PSR_ID_BASE * (f32(s.mat) + 1.0) + PSR_SCREEN_GLASS);
      gbuffer[o + 2u] = vec4f(select(max(mat.baseColor.rgb, vec3f(0.02)), vec3f(1.0), transmissive), clamp(roughness * 2.0, 0.1, 1.0));
      return;
    }
    let mirrorLike = metallic > 0.9 && !transmissive && roughness <= PSR_MAX_ROUGHNESS;
    let sharpGlass = transmissive && roughness <= PSR_MAX_ROUGHNESS;
    dist += hit.t;

    if (!emissive && depth < PSR_MAX_DEPTH && (sharpGlass || mirrorLike)) {
      if (firstMat < 0.0) { firstMat = f32(s.mat); }
      // Anything seen via glass (refracted, or reflected off its surface) only
      // has an approximate virtual position: flag it like a refraction.
      if (transmissive && !refracted) {
        refracted = true;
        // Where the glass appears: straight ahead, or its image in the mirror(s) before it.
        let gd = select(dist, mirrorDist + mirrorReprojectDistance(dist - mirrorDist, mirrorFocal, mirrorCos), mirrorFocal > 0.0);
        glassPos = frame.camPos + rd0 * gd;
        glassNormal = normalize(unfold * s.ns);
        glassDepth = gd * dot(rd0, frame.camForward);
        glassMat = f32(s.mat);
      }
      var next: vec3f;
      if (transmissive) {
        let eta = select(mat.params.w, 1.0 / mat.params.w, s.frontFace);
        let cosI = dot(-rd, s.ns);
        let T = refract(rd, s.ns, eta);
        if (dot(T, T) == 0.0 || fresnelDielectric(cosI, eta) > 0.5) {
          next = reflect(rd, s.ns);
          unfold = unfold * mirrorMatrix(s.ns);
          mirrorDist = dist;
          mirrorFocal = mirrorFocalLength(triangles[hit.tri], s.frontFace);
          mirrorCos = cosI;
        } else {
          next = T;
          refracted = true;
          tint *= mat.baseColor.rgb;
          mirrorFocal = 0.0; // a lens after the mirror: no simple image distance
        }
      } else {
        next = reflect(rd, s.ns);
        unfold = unfold * mirrorMatrix(s.ns);
        tint *= mat.baseColor.rgb;
        mirrorDist = dist;
        mirrorFocal = mirrorFocalLength(triangles[hit.tri], s.frontFace);
        mirrorCos = max(dot(-rd, s.ns), 0.0);
      }
      let fixed = fixTerminator(normalize(next), s.ng, dot(next, s.ns) < 0.0);
      ro = offsetRay(s.p, select(-s.ng, s.ng, dot(fixed, s.ng) > 0.0));
      rd = fixed;
      continue;
    }

    var albedo = max(mat.baseColor.rgb, vec3f(0.02));
    // How far the spatial denoiser may blur: full for diffuse/rough surfaces,
    // little for mirror-like metal and glass (their detail is in the reflection).
    var filterScale = mix(1.0, clamp(roughness * 2.5, 0.1, 1.0), metallic);
    if (transmissive) {
      albedo = vec3f(1.0);
      filterScale = clamp(roughness * 2.0, 0.15, 1.0);
    }
    if (emissive) {
      albedo = vec3f(1.0);
      filterScale = 0.0;
    }
    if (firstMat < 0.0) {
      gbuffer[o] = vec4f(s.p, hit.t * dot(rd, frame.camForward));
      gbuffer[o + 1u] = vec4f(s.ns, f32(s.mat));
      gbuffer[o + 2u] = vec4f(albedo, filterScale);
      if (hit.tri >= frame.numStaticTris) { gbuffer[o + 3u] = vec4f(previousPosition(hit.tri, s.p), 1.0); }
    } else {
      // Seen through glass/mirrors: virtual position and normal in the unfolded world.
      // Curved mirrors form their image much closer (mirror equation).
      let vdist = select(dist, mirrorDist + mirrorReprojectDistance(dist - mirrorDist, mirrorFocal, mirrorCos), mirrorFocal > 0.0);
      gbuffer[o] = vec4f(frame.camPos + rd0 * vdist, vdist * dot(rd0, frame.camForward));
      gbuffer[o + 1u] = vec4f(normalize(unfold * s.ns), PSR_ID_BASE * (firstMat + 1.0) + f32(s.mat));
      if (refracted) {
        // Views via glass, directly or in a mirror: no simple motion is right
        // (a glass ball flips the image), so reproject and denoise with the
        // glass surface as the camera sees it, and let the temporal colour clip
        // replace whatever the view has changed to. The id groups by that glass
        // object (not by a mirror in front of it, which would let the denoiser
        // blend it with the whole mirror) and names the surface seen through it,
        // which keeps image edges.
        gbuffer[o] = vec4f(glassPos, glassDepth);
        gbuffer[o + 1u] = vec4f(glassNormal, PSR_ID_BASE * (glassMat + 1.0) + f32(s.mat));
      }
      if (firstMoving) {
        // A moving mirror or glass: found through the reflected point (as if
        // the mirror stood still) its history would land in the wrong place.
        // Reproject it with the mirror surface's own motion instead (w = 2:
        // its outline, and what a point on it reflects, move with it), keep
        // only a short, tightly clipped history (the id's remainder, see
        // PSR_SCREEN_GLASS); the reflected surface still guides the denoiser.
        let group = select(firstMat, glassMat, refracted);
        gbuffer[o + 1u].w = PSR_ID_BASE * (group + 1.0) + PSR_SCREEN_GLASS;
        gbuffer[o + 3u] = vec4f(firstPrevious, 2.0);
      }
      let fs = max(filterScale, 1e-3);
      gbuffer[o + 2u] = vec4f(max(albedo * tint, vec3f(0.02)), select(fs, -fs, refracted));
    }
    return;
  }
}

/** Sample of the tent filter on [-1, 1] (density 1 - |x|). */
fn tentSample(u: f32) -> f32 {
  let t = 2.0 * u;
  return select(1.0 - sqrt(max(0.0, 2.0 - t)), sqrt(t) - 1.0, t < 1.0);
}

@compute @workgroup_size(${PATHTRACE_WORKGROUP}, ${PATHTRACE_WORKGROUP})
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let res = frame.resolution;
  if (gid.x >= res.x || gid.y >= res.y) { return; }
  let pixel = gid.y * res.x + gid.x;
  rngState = pcgHash(pixel ^ pcgHash(frame.frameIndex * 9781u + frame.seed * 6271u));

  let aspect = f32(res.x) / f32(res.y);
  let centre = (vec2f(gid.xy) + 0.5) / vec2f(res) * 2.0 - 1.0;
  writeGBuffer(pixel, normalize(
    frame.camForward
    + frame.camRight * (centre.x * frame.tanHalfFov * aspect)
    - frame.camUp * (centre.y * frame.tanHalfFov)),
    select(TRACE_PRIMARY, textureLoad(visibilityCentre, gid.xy, 0).x, frame.rasterPrimary != 0u));

  var sum = vec3f(0.0);
  var direct = vec3f(0.0);
  let wavelengthSeed = pcgHash(pixel * 0x2c9277b5u + 17u);
  for (var sIdx = 0u; sIdx < frame.spp; sIdx++) {
    let n = frame.frameIndex * frame.spp + sIdx;
    beginBlueNoiseSample(gid.xy, sIdx);
    wavelengthU = f32((n * 0x9e3779b9u + wavelengthSeed) >> 8u) * (1.0 / 16777216.0);
    // Anti-aliasing: each sample goes through a random point of a tent (triangle)
    // filter centred on the pixel. Accumulation over frames then averages the
    // edges; radius 0 traces through the pixel centre (aliased).
    let aa = rand2();
    var jitter = 0.5 + vec2f(tentSample(aa.x), tentSample(aa.y)) * frame.filterRadius;
    // The first sample can start at the raster view, which was drawn through
    // this frame's sub-pixel point (the same for every pixel, a tent-filtered
    // Halton sequence over frames, as in TAA). Not with depth of field: the
    // lens moves the ray origin, which a raster view cannot follow.
    var firstVis = TRACE_PRIMARY;
    if (sIdx == 0u && frame.rasterPrimary != 0u && frame.aperture <= 0.0) {
      jitter = frame.jitter;
      firstVis = textureLoad(visibilityJittered, gid.xy, 0).x;
    }
    let ndc = (vec2f(gid.xy) + jitter) / vec2f(res) * 2.0 - 1.0;
    var rd = normalize(
      frame.camForward
      + frame.camRight * (ndc.x * frame.tanHalfFov * aspect)
      - frame.camUp * (ndc.y * frame.tanHalfFov));
    var ro = frame.camPos;
    if (frame.aperture > 0.0) {
      let focusPoint = ro + rd * (frame.focusDist / dot(rd, frame.camForward));
      let lens = sampleConcentricDisk(rand2()) * frame.aperture;
      ro = ro + frame.camRight * lens.x + frame.camUp * lens.y;
      rd = normalize(focusPoint - ro);
    }
    directSeen = vec3f(0.0);
    var c = tracePath(ro, rd, firstVis);
    if (all(directSeen == directSeen)) { direct += directSeen; }
    // Guard against NaN/Inf from degenerate geometry.
    if (!(c.x == c.x && c.y == c.y && c.z == c.z) || maxComponent(c) > 1e20) { c = vec3f(0.0); }
    sum += c;
  }

  textureStore(directLightOut, gid.xy, vec4f(direct / f32(frame.spp), 1.0));
  var radiance = sum / f32(frame.spp);
  if (frame.photonCount > 0u) {
    let c = vec3f(
      f32(atomicLoad(&caustic[pixel * 3u])),
      f32(atomicLoad(&caustic[pixel * 3u + 1u])),
      f32(atomicLoad(&caustic[pixel * 3u + 2u])));
    radiance += c / CAUSTIC_SCALE;
  }
  current[pixel] = vec4f(radiance, f32(frame.spp));
}

// ------------------------------------------------------------- probe volume
// Irradiance probes on a regular grid over the scene (DDGI, Majercik et al.
// 2019). Each frame every probe traces probes.rays rays (spherical Fibonacci,
// randomly rotated per frame); probeIrradianceUpdate / probeDistanceUpdate
// blend them into two octahedral atlases (irradiance, and the mean and mean
// square of hit distance for visibility). Paths that reach the bounce limit
// end in the probes instead of going dark (see tracePath), which lets the
// cheaper presets trace one or two bounces and still light interiors.
//
// The probes hold indirect light only: rays that miss see the sky without
// the sun disk, and a ray's own hit emission is left out, because the
// surface that reads the probes samples the sun and the emitters directly.
// Bounce light at a probe ray's hit comes from last frame's probes, so the
// probes converge to all bounces over time.

/** Interior texels per probe tile (each tile has a 1-texel border for bilinear filtering). */
const PROBE_IRR_N: u32 = ${PROBE_IRRADIANCE_TEXELS}u;
const PROBE_DIST_N: u32 = ${PROBE_DISTANCE_TEXELS}u;

fn probeCount() -> u32 { return probes.counts.x * probes.counts.y * probes.counts.z; }

fn probeCoord(i: u32) -> vec3u {
  let c = probes.counts;
  return vec3u(i % c.x, (i / c.x) % c.y, i / (c.x * c.y));
}

fn probeIndex(c: vec3u) -> u32 {
  return c.x + probes.counts.x * (c.y + probes.counts.y * c.z);
}

fn probePosition(c: vec3u) -> vec3f {
  return probes.origin + vec3f(c) * probes.spacing;
}

fn signNotZero(v: vec2f) -> vec2f {
  return select(vec2f(-1.0), vec2f(1.0), v >= vec2f(0.0));
}

/** Unit vector to the octahedral square [-1, 1]². */
fn octEncode(n: vec3f) -> vec2f {
  let p = n.xy / (abs(n.x) + abs(n.y) + abs(n.z));
  return select(p, (1.0 - abs(p.yx)) * signNotZero(p), n.z < 0.0);
}

fn octDecode(e: vec2f) -> vec3f {
  var v = vec3f(e, 1.0 - abs(e.x) - abs(e.y));
  if (v.z < 0.0) { v = vec3f((1.0 - abs(v.yx)) * signNotZero(v.xy), v.z); }
  return normalize(v);
}

/** Top-left texel of probe i's tile in an atlas of n×n-texel interiors. */
fn probeTile(i: u32, n: u32) -> vec2u {
  return vec2u(i % probes.tileCols, i / probes.tileCols) * (n + 2u);
}

fn probeUV(i: u32, d: vec3f, n: u32, atlas: vec2u) -> vec2f {
  let e = octEncode(d) * 0.5 + 0.5;
  return (vec2f(probeTile(i, n)) + 1.0 + e * f32(n)) / vec2f(atlas);
}

/** Direction of ray r of a probe this frame. */
fn probeRayDir(r: u32) -> vec3f {
  let n = f32(probes.rays);
  let i = f32(r);
  let phi = TWO_PI * fract(i * 0.618033988749895);
  let cosT = 1.0 - (2.0 * i + 1.0) / n;
  let sinT = sqrt(max(0.0, 1.0 - cosT * cosT));
  let d = vec3f(cos(phi) * sinT, sin(phi) * sinT, cosT);
  return mat3x3f(probes.rot0.xyz, probes.rot1.xyz, probes.rot2.xyz) * d;
}

/**
 * Irradiance / π (the cosine-weighted mean radiance) arriving at p around
 * direction dir, from the 8 probes around p. n is the surface normal and wo
 * the direction to the viewer: the lookup point is pushed off the surface
 * along them, and each probe is weighted by whether it is on the lit side
 * (wrap shading) and whether it can see the point (Chebyshev test on its
 * distance moments), so light does not leak through walls.
 */
fn probeIrradiance(p: vec3f, n: vec3f, wo: vec3f, dir: vec3f) -> vec3f {
  let sp = probes.spacing;
  let biased = p + (n * 0.2 + wo * 0.8) * (0.3 * min(sp.x, min(sp.y, sp.z)));
  let g = (biased - probes.origin) / sp;
  let base = vec3u(clamp(vec3i(floor(g)), vec3i(0), vec3i(probes.counts) - 2));
  let alpha = clamp(g - vec3f(base), vec3f(0.0), vec3f(1.0));
  let irrSize = textureDimensions(probeIrradianceTex);
  let distSize = textureDimensions(probeDistanceTex);
  var sum = vec3f(0.0);
  var wsum = 0.0;
  for (var k = 0u; k < 8u; k++) {
    let off = vec3u(k & 1u, (k >> 1u) & 1u, (k >> 2u) & 1u);
    let c = base + off;
    let i = probeIndex(c);
    let irr = textureSampleLevel(probeIrradianceTex, probeSampler, probeUV(i, dir, PROBE_IRR_N, irrSize), 0.0);
    // Alpha: 1 = live probe, 0.5 = stuck inside geometry, 0 = not traced yet.
    if (irr.a < 0.75) { continue; }
    let pp = probePosition(c);
    let tri = mix(1.0 - alpha, alpha, vec3f(off));
    let toProbe = normalize(pp - p);
    var w = (dot(toProbe, n) + 1.0) * 0.5;
    w = w * w + 0.2;
    let fromProbe = biased - pp;
    let dist = max(length(fromProbe), 1e-4);
    let m = textureSampleLevel(probeDistanceTex, probeSampler, probeUV(i, fromProbe / dist, PROBE_DIST_N, distSize), 0.0).xy;
    if (dist > m.x) {
      let variance = abs(m.y - m.x * m.x);
      let d = dist - m.x;
      let cheb = variance / (variance + d * d);
      w *= max(0.05, cheb * cheb * cheb);
    }
    w = max(1e-6, w);
    // Crush tiny weights further so that probes that cannot see the point fade out.
    if (w < 0.2) { w *= w * w / 0.04; }
    w *= tri.x * tri.y * tri.z;
    sum += irr.rgb * w;
    wsum += w;
  }
  if (wsum > 1e-8) { return sum / wsum; }
  // No live probe can see p (past the grid's edge, where the edge probes sit
  // inside walls or under the ground): the open sky around dir, unshadowed,
  // beats black.
  return skyIrradianceAround(dir);
}

/** Cosine-weighted mean sky radiance around n (5 fixed directions): a crude, unshadowed ambient. */
fn skyIrradianceAround(n: vec3f) -> vec3f {
  let b = basisFromNormal(n);
  var sum = skyRadiance(n);
  var w = 1.0;
  for (var k = 0u; k < 4u; k++) {
    let a = f32(k) * (PI * 0.5);
    // 60° off the normal: cos = 0.5.
    let d = b * vec3f(cos(a) * 0.866, sin(a) * 0.866, 0.5);
    sum += skyRadiance(normalize(d)) * 0.5;
    w += 0.5;
  }
  return sum / w;
}

/**
 * Light the probes estimate leaving a surface towards wo, for a path that
 * ends here: diffuse from the irradiance around the normal, and (roughly)
 * glossy from the irradiance around the mirror direction.
 */
fn probeTerm(s: Surface, mat: Material, wo: vec3f) -> vec3f {
  let metal = mat.params.x;
  let trans = mat.params.z * (1.0 - metal);
  let base = mat.baseColor.rgb;
  let diffuse = base * ((1.0 - metal) * (1.0 - trans) * 0.96);
  let f0 = mix(vec3f(0.04), base, metal);
  var L = diffuse * probeIrradiance(s.p, s.ns, wo, s.ns);
  L += f0 * probeIrradiance(s.p, s.ns, wo, reflect(-wo, s.ns));
  return L * s.ao;
}

/**
 * Glass (smooth or rough) or a smooth mirror: with probes on, paths go
 * through such vertices without using up a bounce. Light behind glass has to
 * be reached by tracing (the probes cannot see through it), and a mirror's
 * sharp image is cheap to trace and impossible to fake with probes.
 */
fn smoothVertex(mat: Material) -> bool {
  let metal = mat.params.x;
  let transmissive = mat.params.z * (1.0 - metal) > 0.5;
  return transmissive || (metal > 0.9 && mat.params.y <= PSR_MAX_ROUGHNESS);
}

@compute @workgroup_size(64)
fn probeTrace(@builtin(global_invocation_id) gid: vec3u) {
  let total = probeCount() * probes.rays;
  if (gid.x >= total) { return; }
  rngState = pcgHash(gid.x ^ pcgHash(frame.seed * 0x27d4eb2du + 0x165667b1u));
  let probe = gid.x / probes.rays;
  let ro = probePosition(probeCoord(probe));
  let rd = probeRayDir(gid.x % probes.rays);
  let hit = traceClosest(ro, rd, FAR);
  if (hit.tri == NO_HIT) {
    probeRays[gid.x] = vec4f(skyWithClouds(ro, rd, false).rgb, 1e27);
    return;
  }
  let s = surfaceAt(hit, rd, hit.t * 0.02);
  let mat = s.m;
  // A back face: the probe is inside geometry (or behind a one-sided wall).
  // Its short negative distance makes the visibility test distrust this probe.
  if (!s.frontFace && mat.params.z * (1.0 - mat.params.x) <= 0.5) {
    probeRays[gid.x] = vec4f(0.0, 0.0, 0.0, -0.2 * hit.t);
    return;
  }
  let basis = basisFromNormal(s.ns);
  let toLocal = transpose(basis);
  nextEventOnly = true;
  var L = sampleDirect(s, mat, toLocal * (-rd), toLocal, false, 0.0);
  nextEventOnly = false;
  L += probeTerm(s, mat, -rd);
  probeRays[gid.x] = vec4f(clampIndirect(L, true), hit.t);
}

var<workgroup> probeRayCache: array<vec4f, ${PROBE_MAX_RAYS}>;
var<workgroup> probeTexels: array<vec4f, 256>;

/** Interior texel (1-based) that a tile texel (0 .. n+1) shows; the border repeats the octahedral neighbours. */
fn probeBorderSource(b: vec2u, n: u32) -> vec2u {
  let e = n + 1u;
  let cx = b.x == 0u || b.x == e;
  let cy = b.y == 0u || b.y == e;
  if (cx && cy) { return vec2u(select(n, 1u, b.x == e), select(n, 1u, b.y == e)); }
  if (cy) { return vec2u(e - b.x, select(n, 1u, b.y == 0u)); }
  if (cx) { return vec2u(select(n, 1u, b.x == 0u), e - b.y); }
  return b;
}

fn loadProbeRays(probe: u32, li: u32) {
  for (var r = li; r < probes.rays; r += 256u) { probeRayCache[r] = probeRays[probe * probes.rays + r]; }
  workgroupBarrier();
}

/** Hysteresis for one texel: none for a fresh probe, less after a large change (lights switched, sun moved fast). */
fn probeHysteresis(prev: f32, next: f32, fresh: bool) -> f32 {
  if (fresh) { return 0.0; }
  let change = abs(next - prev) / max(max(next, prev), 1e-4);
  return select(probes.hysteresis, min(probes.hysteresis, 0.85), change > 0.5);
}

@compute @workgroup_size(256)
fn probeIrradianceUpdate(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) li: u32) {
  let probe = wid.x;
  loadProbeRays(probe, li);
  let n = PROBE_IRR_N;
  let tile = probeTile(probe, n);
  if (li < n * n) {
    let t = vec2u(li % n, li / n);
    let dir = octDecode((vec2f(t) + 0.5) / f32(n) * 2.0 - 1.0);
    var sum = vec3f(0.0);
    var wsum = 0.0;
    var backfaces = 0u;
    for (var r = 0u; r < probes.rays; r++) {
      let ray = probeRayCache[r];
      if (ray.w < 0.0) { backfaces++; }
      let w = max(0.0, dot(dir, probeRayDir(r)));
      sum += ray.rgb * w;
      wsum += w;
    }
    let value = sum / max(wsum, 1e-4);
    let prev = textureLoad(probeIrradianceTex, tile + t + 1u, 0);
    let h = probeHysteresis(luminance(prev.rgb), luminance(value), prev.a == 0.0 || probes.reset != 0u);
    // More than a quarter of the rays hit back faces: the probe is inside geometry.
    let live = f32(backfaces) < 0.25 * f32(probes.rays);
    probeTexels[li] = vec4f(mix(value, prev.rgb, h), select(0.5, 1.0, live));
  }
  workgroupBarrier();
  let size = n + 2u;
  for (var k = li; k < size * size; k += 256u) {
    let b = vec2u(k % size, k / size);
    let src = probeBorderSource(b, n) - 1u;
    textureStore(probeIrradianceOut, tile + b, probeTexels[src.y * n + src.x]);
  }
}

@compute @workgroup_size(256)
fn probeDistanceUpdate(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) li: u32) {
  let probe = wid.x;
  loadProbeRays(probe, li);
  let n = PROBE_DIST_N;
  let tile = probeTile(probe, n);
  if (li < n * n) {
    let t = vec2u(li % n, li / n);
    let dir = octDecode((vec2f(t) + 0.5) / f32(n) * 2.0 - 1.0);
    let prev = textureLoad(probeDistanceTex, tile + t + 1u, 0);
    // A sharp lobe (cos^50) keeps visibility edges crisp; with few rays a
    // texel may catch none in a frame, so a broad lobe backs it up.
    var sum = vec2f(0.0);
    var wsum = 0.0;
    var broad = vec2f(0.0);
    var bsum = 0.0;
    for (var r = 0u; r < probes.rays; r++) {
      let c = max(0.0, dot(dir, probeRayDir(r)));
      let w = pow(c, 50.0);
      let d = min(abs(probeRayCache[r].w), probes.maxDistance);
      sum += vec2f(d, d * d) * w;
      wsum += w;
      broad += vec2f(d, d * d) * c;
      bsum += c;
    }
    let fresh = prev.w == 0.0 || probes.reset != 0u;
    if (wsum <= 1e-6 && fresh) { sum = broad; wsum = bsum; }
    var value = prev.xy;
    if (wsum > 1e-6) {
      let next = sum / wsum;
      let h = select(probes.hysteresis, 0.0, fresh);
      value = mix(next, prev.xy, h);
    }
    probeTexels[li] = vec4f(value, 0.0, 1.0);
  }
  workgroupBarrier();
  let size = n + 2u;
  for (var k = li; k < size * size; k += 256u) {
    let b = vec2u(k % size, k / size);
    let src = probeBorderSource(b, n) - 1u;
    textureStore(probeDistanceOut, tile + b, probeTexels[src.y * n + src.x]);
  }
}

// ------------------------------------------------------------- raster lighting
// RenderSettings.shading = 'raster': surfaces are found by rasterisation
// (opaque and glass layers), lit by the sun through cascaded shadow maps, by
// emitters with one traced shadow ray, and by the probes (the traced part)
// darkened by screen-space ambient occlusion. Smooth mirrors trace their
// reflection. Glass shows the opaque image behind it, displaced along the
// refracted ray and blurred for rough glass (screen-space refraction).
// Entry points, in order: rasterPrepass, rasterAO, rasterMain, (mip chain),
// rasterGlass.

/** Camera ray through this frame's anti-aliasing point of a pixel. */
fn jitteredRay(px: vec2u) -> vec3f {
  let res = frame.resolution;
  let aspect = f32(res.x) / f32(res.y);
  let ndc = (vec2f(px) + frame.jitter) / vec2f(res) * 2.0 - 1.0;
  return normalize(frame.camForward + frame.camRight * (ndc.x * frame.tanHalfFov * aspect) - frame.camUp * (ndc.y * frame.tanHalfFov));
}

/** Where a world point appears in the image, in [0, 1]² (outside = off screen; z <= 0 = behind). */
fn projectToScreen(p: vec3f) -> vec3f {
  let d = p - frame.camPos;
  let z = dot(d, frame.camForward);
  let aspect = f32(frame.resolution.x) / f32(frame.resolution.y);
  let x = dot(d, frame.camRight) / (max(z, 1e-6) * frame.tanHalfFov * aspect);
  let y = dot(d, frame.camUp) / (max(z, 1e-6) * frame.tanHalfFov);
  return vec3f((x + 1.0) * 0.5, (1.0 - y) * 0.5, z);
}

fn sunSolidAngle() -> f32 {
  return TWO_PI * (1.0 - frame.sunCosAngle);
}

const SHADOW_TAPS: u32 = 12u;

/**
 * Fraction of the sun visible from p (1 = lit), from the shadow-map cascade
 * covering p's view depth: 12 rotated Vogel-disk taps, each a 2×2 hardware
 * PCF, about 5 texels wide (soft enough to hide texel steps when a low sun
 * stretches texels across the ground). Points beyond the last cascade are lit.
 */
fn sunShadow(p: vec3f, ng: vec3f) -> f32 {
  if (cascades.enabled == 0u) { return 1.0; }
  let depth = dot(p - frame.camPos, frame.camForward);
  var c = 0u;
  while (c + 1u < cascades.count && depth > cascades.splits[c]) { c++; }
  if (depth > cascades.splits[cascades.count - 1u]) { return 1.0; }
  // Push the lookup off the surface towards the sun (normal offset), so a
  // surface does not shadow itself. The more the sun grazes the surface, the
  // more depth changes across the filter's footprint, so the further it goes
  // (a low sun on flat ground otherwise darkens whole cascades: shadow acne).
  let n = select(-ng, ng, dot(ng, frame.sunDir) >= 0.0);
  let cosL = clamp(dot(n, frame.sunDir), 0.05, 1.0);
  let slope = sqrt(1.0 - cosL * cosL) / cosL;
  let q = vec4f(p + n * (cascades.texelWorld[c] * (1.5 + min(2.0 * slope, 12.0))), 1.0);
  let uv = vec2f(dot(cascades.rows[c * 3u], q), dot(cascades.rows[c * 3u + 1u], q));
  let z = dot(cascades.rows[c * 3u + 2u], q);
  if (any(uv < vec2f(0.0)) || any(uv > vec2f(1.0)) || z > 1.0) { return 1.0; }
  let a = rand() * TWO_PI;
  let rot = mat2x2f(cos(a), sin(a), -sin(a), cos(a));
  let texel = 1.0 / f32(cascades.size);
  var lit = 0.0;
  for (var k = 0u; k < SHADOW_TAPS; k++) {
    // Vogel disk: evenly spread taps.
    let r = sqrt((f32(k) + 0.5) / f32(SHADOW_TAPS)) * 2.5;
    let th = f32(k) * 2.39996323;
    let o = rot * vec2f(cos(th), sin(th)) * r * texel;
    lit += textureSampleCompareLevel(shadowMap, shadowSampler, uv + o, i32(c), z);
  }
  return lit / f32(SHADOW_TAPS);
}

/** Lit surface: sun (shadow map), emitters (one traced shadow ray), bounce light (probes × ambient occlusion). */
fn shadeRaster(s: Surface, mat: Material, rd: vec3f, ao: f32, includeIndirect: bool) -> vec3f {
  let basis = basisFromNormal(s.ns);
  let toLocal = transpose(basis);
  let V = toLocal * (-rd);
  var L = vec3f(0.0);
  if (s.frontFace) { L += mat.emission.rgb; }
  if (sunEnabled()) {
    let wi = frame.sunDir;
    let Lloc = toLocal * wi;
    if (Lloc.z > 0.0 && dot(wi, s.ng) > 0.0) {
      let e = evalOpaque(mat, V, Lloc);
      let vis = sunShadow(s.p, s.ng);
      if (vis > 0.0) {
        L += frame.sunRadiance * e.f * (sunSolidAngle() * Lloc.z * vis * sunVolumeTransmittance(offsetRay(s.p, s.ng), wi));
      }
    }
  }
  if (frame.numLights > 0u) {
    nextEventOnly = true;
    skipSunNEE = true;
    L += sampleDirect(s, mat, V, toLocal, false, 0.0);
    skipSunNEE = false;
    nextEventOnly = false;
  }
  if (includeIndirect) { L += probeTerm(s, mat, -rd) * ao; }
  return L;
}

fn isMirror(mat: Material) -> bool {
  return mat.params.x > 0.9 && mat.params.y <= PSR_MAX_ROUGHNESS && mat.params.z * (1.0 - mat.params.x) <= 0.5;
}

fn isGlass(mat: Material) -> bool {
  return mat.params.z * (1.0 - mat.params.x) > 0.5;
}

/** Sky (and clouds) seen along rd, plus the sun disk when 'withSun'. */
fn rasterSky(ro: vec3f, rd: vec3f, primary: bool, withSun: bool) -> vec3f {
  let sky = skyWithClouds(ro, rd, primary);
  var c = sky.rgb;
  if (withSun && sunEnabled() && dot(rd, frame.sunDir) >= frame.sunCosAngle) { c += frame.sunRadiance * sky.w; }
  return c;
}

/**
 * Radiance along a camera ray that hit 'first': lit raster-style, following
 * smooth mirrors (traced, up to 3) and passing straight through glass seen in
 * them. The mirror's own sun glint comes from its BSDF, so the reflected sky
 * leaves the sun disk out.
 */
fn rasterRadiance(first: Hit, rdIn: vec3f, ao: f32) -> vec3f {
  var hit = first;
  var rd = rdIn;
  var throughput = vec3f(1.0);
  var out = vec3f(0.0);
  for (var depth = 0u; depth < 4u; depth++) {
    if (hit.tri == NO_HIT) {
      out += throughput * rasterSky(frame.camPos, rd, depth == 0u, depth == 0u);
      if (depth == 0u) { directSeen = out; }
      break;
    }
    let s = surfaceAt(hit, rd, hit.t * pixelSpread());
    let mat = s.m;
    if (depth == 0u && s.frontFace) { directSeen = mat.emission.rgb; }
    if (depth < 3u && isMirror(mat)) {
      out += throughput * shadeRaster(s, mat, rd, 1.0, false);
      let cosI = max(dot(-rd, s.ns), 0.0);
      throughput *= fresnelSchlick(mix(vec3f(0.04), mat.baseColor.rgb, mat.params.x), cosI);
      rd = reflect(rd, s.ns);
      hit = traceClosest(offsetRay(s.p, s.ng), rd, FAR);
      continue;
    }
    if (depth > 0u && depth < 3u && isGlass(mat)) {
      throughput *= mat.baseColor.rgb;
      hit = traceClosest(offsetRay(s.p, -s.ng), rd, FAR);
      continue;
    }
    out += throughput * shadeRaster(s, mat, rd, select(1.0, ao, depth == 0u), true);
    break;
  }
  return out;
}

@compute @workgroup_size(${PATHTRACE_WORKGROUP}, ${PATHTRACE_WORKGROUP})
fn rasterPrepass(@builtin(global_invocation_id) gid: vec3u) {
  if (any(gid.xy >= frame.resolution)) { return; }
  let rd = jitteredRay(gid.xy);
  let hit = primaryHit(textureLoad(visibilityJittered, gid.xy, 0).x, frame.camPos, rd);
  if (hit.tri == NO_HIT) {
    textureStore(surfacePosOut, gid.xy, vec4f(0.0, 0.0, 0.0, -1.0));
    return;
  }
  textureStore(surfacePosOut, gid.xy, vec4f(frame.camPos + rd * hit.t, hit.t * dot(rd, frame.camForward)));
}

/** World radius of the ambient occlusion: small-scale shadowing finer than the probes resolve. */
fn aoRadius() -> f32 {
  let sp = probes.spacing;
  return clamp(0.35 * min(sp.x, min(sp.y, sp.z)), 0.05, 2.0);
}

const AO_DIRECTIONS: u32 = 4u;
const AO_STEPS: u32 = 4u;

/**
 * Screen-space ambient occlusion: how much of the hemisphere above a pixel
 * nearby geometry (other pixels within aoRadius) blocks, cosine weighted.
 * 4 directions × 4 steps, rotated per pixel and frame; temporal accumulation
 * averages the noise.
 */
@compute @workgroup_size(${PATHTRACE_WORKGROUP}, ${PATHTRACE_WORKGROUP})
fn rasterAO(@builtin(global_invocation_id) gid: vec3u) {
  let res = frame.resolution;
  if (any(gid.xy >= res)) { return; }
  rngState = pcgHash((gid.y * res.x + gid.x) ^ pcgHash(frame.seed * 0x68e31da4u + 7u));
  let P = textureLoad(surfacePosTex, gid.xy, 0);
  if (P.w <= 0.0) { textureStore(aoOut, gid.xy, vec4f(1.0)); return; }
  // The pixel's own normal: interpolated from its triangle, facing the camera.
  let rd = jitteredRay(gid.xy);
  let hit = primaryHit(textureLoad(visibilityJittered, gid.xy, 0).x, frame.camPos, rd);
  if (hit.tri == NO_HIT) { textureStore(aoOut, gid.xy, vec4f(1.0)); return; }
  let tri = triangles[hit.tri];
  var n = normalize(tri.n0.xyz * (1.0 - hit.u - hit.v) + tri.n1.xyz * hit.u + tri.n2.xyz * hit.v);
  if (dot(n, rd) > 0.0) { n = -n; }
  let R = aoRadius();
  let screenR = min(R / (P.w * pixelSpread()), 48.0);
  if (screenR < 1.0) { textureStore(aoOut, gid.xy, vec4f(1.0)); return; }
  let a0 = randWhite() * TWO_PI;
  var occlusion = 0.0;
  for (var d = 0u; d < AO_DIRECTIONS; d++) {
    let a = a0 + f32(d) * (TWO_PI / f32(AO_DIRECTIONS));
    let dir = vec2f(cos(a), sin(a));
    for (var k = 0u; k < AO_STEPS; k++) {
      let r = screenR * (f32(k) + randWhite()) / f32(AO_STEPS);
      let q = vec2i(vec2f(gid.xy) + 0.5 + dir * max(r, 1.0));
      if (any(q < vec2i(0)) || any(q >= vec2i(res))) { continue; }
      let Q = textureLoad(surfacePosTex, vec2u(q), 0);
      if (Q.w <= 0.0) { continue; }
      let v = Q.xyz - P.xyz;
      let dist = length(v);
      if (dist < 1e-4) { continue; }
      let c = max(0.0, dot(n, v) / dist - 0.1);
      let fall = max(0.0, 1.0 - dist * dist / (R * R));
      occlusion += c * fall;
    }
  }
  let ao = clamp(1.0 - 1.5 * occlusion / f32(AO_DIRECTIONS * AO_STEPS), 0.0, 1.0);
  textureStore(aoOut, gid.xy, vec4f(ao));
}

@compute @workgroup_size(${PATHTRACE_WORKGROUP}, ${PATHTRACE_WORKGROUP})
fn rasterMain(@builtin(global_invocation_id) gid: vec3u) {
  let res = frame.resolution;
  if (any(gid.xy >= res)) { return; }
  let pixel = gid.y * res.x + gid.x;
  rngState = pcgHash(pixel ^ pcgHash(frame.frameIndex * 9781u + frame.seed * 6271u));
  let aspect = f32(res.x) / f32(res.y);
  let centre = (vec2f(gid.xy) + 0.5) / vec2f(res) * 2.0 - 1.0;
  screenSpaceGlass = true;
  writeGBuffer(pixel, normalize(
    frame.camForward
    + frame.camRight * (centre.x * frame.tanHalfFov * aspect)
    - frame.camUp * (centre.y * frame.tanHalfFov)),
    textureLoad(visibilityCentre, gid.xy, 0).x);

  beginBlueNoiseSample(gid.xy, 0u);
  let rd = jitteredRay(gid.xy);
  let hit = primaryHit(textureLoad(visibilityJittered, gid.xy, 0).x, frame.camPos, rd);
  directSeen = vec3f(0.0);
  var L = rasterRadiance(hit, rd, textureLoad(aoTex, gid.xy, 0).x);

  if (volumes.fogOn != 0u) {
    // Fog: transmittance to the surface plus light scattered once on the way,
    // the sun's visibility from the shadow map, lamps by the path tracer's
    // segment estimate.
    let ro = frame.camPos;
    let tSurface = select(hit.t, FAR, hit.tri == NO_HIT);
    let tFar = fogTransmittance(ro, rd, tSurface);
    if (tFar < 1.0) {
      var inscatter = fogLightsSegment(ro, rd, tSurface);
      let tn = fogSampleDistance(ro, rd, rand() * (1.0 - tFar), tSurface);
      if (tn < tSurface && sunEnabled()) {
        let ps = ro + rd * tn;
        let vis = sunShadow(ps, frame.sunDir) * sunVolumeTransmittance(ps, frame.sunDir);
        inscatter += (1.0 - tFar) * frame.sunRadiance * (sunSolidAngle() * hgPhase(dot(rd, frame.sunDir), volumes.fogG) * vis);
      }
      L = L * tFar + volumes.fogAlbedo * inscatter;
      directSeen *= tFar;
    }
  }
  if (!(L.x == L.x && L.y == L.y && L.z == L.z) || maxComponent(L) > 1e20) { L = vec3f(0.0); }
  if (frame.photonCount > 0u) {
    L += vec3f(
      f32(atomicLoad(&caustic[pixel * 3u])),
      f32(atomicLoad(&caustic[pixel * 3u + 1u])),
      f32(atomicLoad(&caustic[pixel * 3u + 2u]))) / CAUSTIC_SCALE;
  }
  textureStore(directLightOut, gid.xy, vec4f(directSeen, 1.0));
  textureStore(opaqueColorOut, gid.xy, vec4f(min(L, vec3f(60000.0)), 1.0));
  current[pixel] = vec4f(L, 1.0);
}

/** Mip levels of the opaque image available to rough glass. */
const GLASS_MIPS: f32 = ${GLASS_MIP_LEVELS - 1}.0;

/**
 * Glass over the opaque image: the light behind, read where the refracted
 * ray lands (the opaque surface's distance along it), from a blurrier mip
 * the rougher the glass; plus the reflection (traced on smooth glass, probes
 * on rough) and the sun's highlight, weighted by Fresnel.
 */
@compute @workgroup_size(${PATHTRACE_WORKGROUP}, ${PATHTRACE_WORKGROUP})
fn rasterGlass(@builtin(global_invocation_id) gid: vec3u) {
  let res = frame.resolution;
  if (any(gid.xy >= res)) { return; }
  let vis = textureLoad(visibilityGlass, gid.xy, 0).x;
  if (vis == 0u) { return; }
  let pixel = gid.y * res.x + gid.x;
  rngState = pcgHash(pixel ^ pcgHash(frame.frameIndex * 0x2c1b3c6du + frame.seed));
  let rd = jitteredRay(gid.xy);
  let hit = primaryHit(vis, frame.camPos, rd);
  if (hit.tri == NO_HIT) { return; }
  let s = surfaceAt(hit, rd, hit.t * pixelSpread());
  let mat = s.m;
  let rough = mat.params.y;
  let eta = select(mat.params.w, 1.0 / mat.params.w, s.frontFace);
  let cosI = max(dot(-rd, s.ns), 1e-4);
  var F = fresnelDielectric(cosI, eta);
  let T = refract(rd, s.ns, eta);
  if (dot(T, T) == 0.0) { F = 1.0; }

  var transmitted = vec3f(0.0);
  if (F < 1.0) {
    let lod = clamp(rough * 10.0, 0.0, GLASS_MIPS);
    // Follow the refracted ray through the glass: bent at the front, bent
    // again at the back face (so a sphere flips the image like a lens), then
    // traced to the surface it really reaches. A pane with no back face (a
    // single sheet) is bent once.
    var dir = normalize(T);
    var ro = offsetRay(s.p, -s.ng);
    var far = traceClosest(ro, dir, FAR);
    var depthSoFar = hit.t;
    if (far.tri != NO_HIT) {
      let bs = surfaceAt(far, dir, (depthSoFar + far.t) * pixelSpread());
      if (isGlass(bs.m)) {
        let out = refract(dir, bs.ns, select(bs.m.params.w, 1.0 / bs.m.params.w, bs.frontFace));
        dir = select(reflect(dir, bs.ns), normalize(out), dot(out, out) > 0.0);
        ro = offsetRay(bs.p, select(-bs.ng, bs.ng, dot(dir, bs.ng) > 0.0));
        depthSoFar += far.t;
        far = traceClosest(ro, dir, FAR);
      }
    }
    if (far.tri == NO_HIT) {
      transmitted = rasterSky(ro, dir, false, false);
    } else {
      // Read the surface from the opaque image where it appears on screen
      // (blurred for rough glass), if it is the surface shown there; hidden
      // or off screen, light it directly.
      let hp = ro + dir * far.t;
      let landing = projectToScreen(hp);
      var found = false;
      if (landing.z > 0.0 && all(landing.xy >= vec2f(0.0)) && all(landing.xy < vec2f(1.0))) {
        let seen = textureLoad(surfacePosTex, vec2u(landing.xy * vec2f(res)), 0);
        let tol = landing.z * (4.0 * pixelSpread() + 0.005);
        if (seen.w > 0.0 && distance(seen.xyz, hp) < tol) {
          transmitted = textureSampleLevel(opaqueColorTex, probeSampler, landing.xy, lod).rgb;
          found = true;
        }
      }
      if (!found) {
        let hs = surfaceAt(far, dir, (depthSoFar + far.t) * pixelSpread());
        transmitted = shadeRaster(hs, hs.m, dir, 1.0, true);
      }
    }
  }

  var reflected: vec3f;
  let R = reflect(rd, s.ns);
  if (rough <= PSR_MAX_ROUGHNESS) {
    let h = traceClosest(offsetRay(s.p, s.ng), R, FAR);
    if (h.tri == NO_HIT) {
      reflected = rasterSky(s.p, R, false, false);
    } else {
      let hs = surfaceAt(h, R, (hit.t + h.t) * pixelSpread());
      reflected = shadeRaster(hs, hs.m, R, 1.0, true);
    }
  } else {
    reflected = probeIrradiance(s.p, s.ns, -rd, R);
  }

  // The sun's highlight on the glass: a dielectric specular lobe.
  var glint = vec3f(0.0);
  if (sunEnabled()) {
    var spec = mat;
    spec.params.x = 1.0;
    spec.baseColor = vec4f(vec3f(dielectricF0(mat.params.w)), 1.0);
    let toLocal = transpose(basisFromNormal(s.ns));
    let Lloc = toLocal * frame.sunDir;
    if (Lloc.z > 0.0) {
      let e = evalOpaque(spec, toLocal * (-rd), Lloc);
      glint = frame.sunRadiance * e.f * (sunSolidAngle() * Lloc.z * sunShadow(s.p, s.ng) * sunVolumeTransmittance(offsetRay(s.p, s.ng), frame.sunDir));
    }
  }

  let L = transmitted * mat.baseColor.rgb * (1.0 - F) + reflected * F + glint;
  current[pixel] = vec4f(select(vec3f(0.0), L, L == L), 1.0);
  // Light seen through or in glass is not a direct source: no lens flare from it.
  textureStore(directLightOut, gid.xy, vec4f(0.0, 0.0, 0.0, 1.0));
}

// ------------------------------------------------------------- light tracing

fn splat(pixel: u32, value: vec3f) {
  let v = clamp(value, vec3f(0.0), vec3f(1e5)) * CAUSTIC_SCALE;
  // Stochastic rounding keeps tiny contributions unbiased.
  for (var k = 0u; k < 3u; k++) {
    let q = u32(v[k] + rand());
    if (q > 0u) { atomicAdd(&caustic[pixel * 3u + k], q); }
  }
}

/** Connect a photon hitting a diffuse/glossy surface to the (pinhole) camera. */
fn connectToCamera(s: Surface, mat: Material, toLight: vec3f, power: vec3f) {
  let toCam = frame.camPos - s.p;
  let d2 = dot(toCam, toCam);
  let d = sqrt(d2);
  let wc = toCam / d;
  // Opaque surface: the camera must be on the side the photon arrived from.
  if (dot(wc, s.ng) <= 0.0) { return; }
  let dir = -wc;
  let cosCam = dot(dir, frame.camForward);
  if (cosCam <= 1e-4) { return; }
  let res = frame.resolution;
  let aspect = f32(res.x) / f32(res.y);
  let ndc = vec2f(
    dot(dir, frame.camRight) / (cosCam * frame.tanHalfFov * aspect),
    -dot(dir, frame.camUp) / (cosCam * frame.tanHalfFov));
  let px = (ndc + 1.0) * 0.5 * vec2f(res);
  if (any(px < vec2f(0.0)) || px.x >= f32(res.x) || px.y >= f32(res.y)) { return; }

  let toLocal = transpose(basisFromNormal(s.ns));
  let e = evalOpaque(mat, toLocal * wc, toLocal * toLight);
  if (maxComponent(e.f) <= 0.0) { return; }
  if (traceOccluded(offsetRay(s.p, s.ng), wc, d * (1.0 - 1e-4))) { return; }

  let opaqueWeight = 1.0 - mat.params.z * (1.0 - mat.params.x);
  let cosX = abs(dot(s.ns, wc));
  // Pixel importance of a pinhole camera: 1 / (pixel area on the unit image plane * cos^3).
  let value = power * e.f * (opaqueWeight * cosX * fogTransmittance(s.p, wc, d) / (frame.pixelArea * d2 * cosCam * cosCam * cosCam));
  splat(u32(px.y) * res.x + u32(px.x), value);
}

/**
 * Sun photons start on a plane perpendicular to the sun, just in front of the
 * caster nearest the sun. Returns that plane's distance along sunDir.
 */
fn photonPlane() -> f32 {
  var d = -FAR;
  for (var j = 1u; j <= frame.numCasters; j++) {
    d = max(d, dot(casters[j].xyz, frame.sunDir) + 1.5 * casters[j].w);
  }
  return d;
}

/** Caster disk radius, enlarged so the sun cone cannot miss the object between the plane and its far side. */
fn casterRadius(c: vec4f, plane: f32) -> f32 {
  let sinMax = sqrt(max(0.0, 1.0 - frame.sunCosAngle * frame.sunCosAngle));
  return c.w + (plane - dot(c.xyz, frame.sunDir) + c.w) * sinMax;
}

@compute @workgroup_size(${LIGHTTRACE_WORKGROUP})
fn lightTrace(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x >= frame.photonCount) { return; }
  rngState = pcgHash(gid.x ^ pcgHash(frame.seed * 7919u + 0x9e3779b9u));
  let n = f32(frame.photonCount);
  var ro: vec3f;
  var rd: vec3f;
  var power: vec3f;

  if (rand() < frame.sunPhotonProb) {
    // Sun photons, aimed only at transmissive objects (anything else cannot form a caustic).
    // Sampling picks a caster ∝ its projected disk area, then a point on that disk; the
    // density accounts for overlapping disks so nothing is double counted.
    let plane = photonPlane();
    var total = 0.0;
    for (var j = 1u; j <= frame.numCasters; j++) {
      let r = casterRadius(casters[j], plane);
      total += r * r;
    }
    let u = rand() * total;
    var pick = 1u;
    var acc = 0.0;
    for (var j = 1u; j <= frame.numCasters; j++) {
      let r = casterRadius(casters[j], plane);
      acc += r * r;
      if (u <= acc) { pick = j; break; }
    }
    let sunBasis = basisFromNormal(frame.sunDir);
    let disk = sampleConcentricDisk(rand2()) * casterRadius(casters[pick], plane);
    let c = casters[pick].xyz;
    let p = c + frame.sunDir * (plane - dot(c, frame.sunDir)) + sunBasis[0] * disk.x + sunBasis[1] * disk.y;
    var covering = 0.0;
    for (var j = 1u; j <= frame.numCasters; j++) {
      let cj = casters[j].xyz;
      let off = p - cj;
      let perp = off - frame.sunDir * dot(off, frame.sunDir);
      let r = casterRadius(casters[j], plane);
      if (dot(perp, perp) <= r * r) { covering += 1.0; }
    }
    let irradiance = frame.sunRadiance * (TWO_PI * (1.0 - frame.sunCosAngle));
    power = irradiance * (PI * total / (max(covering, 1.0) * n * frame.sunPhotonProb));
    ro = p;
    rd = -(sunBasis * sampleCone(rand2(), frame.sunCosAngle));
    // The plane sits inside the scene: anything between it and the sun casts a shadow.
    if (traceOccluded(ro, -rd, FAR)) { return; }
    power *= sunVolumeTransmittance(ro, -rd);
  } else {
    // Area light photons: power-proportional light, uniform point, cosine direction.
    if (frame.numLights == 0u) { return; }
    let light = lights[pickLight(rand())];
    let tri = triangles[light.tri];
    let uv = rand2();
    let su = sqrt(uv.x);
    let b1 = uv.y * su;
    let e1 = tri.v1.xyz - tri.v0.xyz;
    let e2 = tri.v2.xyz - tri.v0.xyz;
    let lp = tri.v0.xyz + e1 * b1 + e2 * (su - b1);
    var ln = normalize(cross(e1, e2));
    let lns = tri.n0.xyz * (1.0 - su) + tri.n1.xyz * b1 + tri.n2.xyz * (su - b1);
    if (dot(ln, lns) < 0.0) { ln = -ln; }
    let Le = triangleEmission(tri, b1, su - b1);
    power = Le * (light.area * PI / (light.pmf * n * (1.0 - frame.sunPhotonProb)));
    ro = offsetRay(lp, ln);
    rd = basisFromNormal(ln) * sampleCosineHemisphere(rand2());
  }

  var lambda = 0.0;
  var bounces = 0u;
  // Photons only follow glass and mirror chains to the first diffuse surface,
  // so they get a few vertices even when camera paths are kept short.
  for (var b = 0u; b < max(frame.maxBounces, 6u); b++) {
    let hit = traceClosest(ro, rd, FAR);
    if (hit.tri == NO_HIT) { break; }
    // Fog: light scattered out of the beam is lost to the caustic (camera paths do not pick it up either).
    power *= fogTransmittance(ro, rd, hit.t);
    let s = surfaceAt(hit, rd, 0.0);
    let mat = s.m;
    let pT = mat.params.z * (1.0 - mat.params.x);
    if (bounces > 0u && pT < 1.0) {
      connectToCamera(s, mat, -rd, power);
    }
    // Continue only through glass: other paths are the camera paths' job.
    if (pT <= 0.0 || rand() >= pT) { break; }
    let basis = basisFromNormal(s.ns);
    let V = transpose(basis) * (-rd);
    var ior = mat.params.w;
    if (mat.emission.w > 0.0) {
      if (lambda == 0.0) {
        let spec = sampleSpectrum(rand());
        lambda = spec.w;
        power *= spec.xyz;
      }
      ior = dispersedIor(ior, mat.emission.w, lambda);
    }
    let bs = sampleDielectric(mat, V, s.frontFace, ior);
    if (!bs.ok) { break; }
    power *= bs.weight;
    rd = fixTerminator(normalize(basis * bs.dir), s.ng, bs.dir.z < 0.0);
    ro = offsetRay(s.p, select(-s.ng, s.ng, dot(rd, s.ng) > 0.0));
    bounces++;
  }
}
`;
