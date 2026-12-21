/**
 * Physically based sky (Hillaire 2020, "A Scalable and Production Ready Sky
 * and Atmosphere Rendering Technique"), as lookup tables in storage buffers:
 *
 *   transmittance  TRANSMITTANCE_W x TRANSMITTANCE_H  light surviving from a
 *                  point to space (Bruneton's r/mu parameterisation)
 *   multiScatter   MS_SIZE x MS_SIZE                  isotropic multiple-scattering
 *                  contribution by height and sun zenith angle
 *   skyView        SKY_LUT_W x SKY_LUT_H              sky radiance seen from the scene
 *                  for every world direction (latitude/longitude, with rows
 *                  packed towards the horizon where the colour changes fastest)
 *
 * The first two depend only on the atmosphere and are rebuilt when it changes.
 * The sky view is rebuilt whenever the sun moves; the path tracer reads it for
 * every ray that escapes the scene. `skyIrradiance` integrates it over the
 * upper hemisphere for auto exposure.
 *
 * Units: km and 1/km. The sun disk itself is not in the sky view; the path
 * tracer samples it explicitly.
 */
export const TRANSMITTANCE_W = 256;
export const TRANSMITTANCE_H = 64;
export const MS_SIZE = 32;
export const SKY_LUT_W = 256;
export const SKY_LUT_H = 128;
export const ATMOSPHERE_WORKGROUP = 8;

/** Sky-view LUT lookup, shared with the path tracer. Expects \`skyView: array<vec4f>\` in scope. */
export const skyLookupWGSL = /* wgsl */ `
const SKY_LUT_W: u32 = ${SKY_LUT_W}u;
const SKY_LUT_H: u32 = ${SKY_LUT_H}u;

/** Row coordinate (0 = zenith, H-1 = nadir) for a direction's elevation. */
fn skyLutRow(dy: f32) -> f32 {
  let el = asin(clamp(dy, -1.0, 1.0));
  let c = sign(el) * sqrt(abs(el) / (0.5 * PI));
  return (1.0 - c) * 0.5 * f32(SKY_LUT_H - 1u);
}

fn sampleSkyView(d: vec3f) -> vec3f {
  let fy = skyLutRow(d.y);
  let az = atan2(d.x, d.z);
  let fx = fract(az / TWO_PI + 1.0) * f32(SKY_LUT_W);
  let x0 = u32(floor(fx)) % SKY_LUT_W;
  let x1 = (x0 + 1u) % SKY_LUT_W;
  let y0 = min(u32(floor(fy)), SKY_LUT_H - 1u);
  let y1 = min(y0 + 1u, SKY_LUT_H - 1u);
  let f = vec2f(fract(fx), fy - floor(fy));
  let a = mix(skyView[y0 * SKY_LUT_W + x0].rgb, skyView[y0 * SKY_LUT_W + x1].rgb, f.x);
  let b = mix(skyView[y1 * SKY_LUT_W + x0].rgb, skyView[y1 * SKY_LUT_W + x1].rgb, f.x);
  return mix(a, b, f.y);
}
`;

export const atmosphereWGSL = /* wgsl */ `
const PI: f32 = 3.14159265358979;
const TWO_PI: f32 = 6.28318530717959;
const TRANSMITTANCE_W: u32 = ${TRANSMITTANCE_W}u;
const TRANSMITTANCE_H: u32 = ${TRANSMITTANCE_H}u;
const MS_SIZE: u32 = ${MS_SIZE}u;

// Keep in sync with scene/Atmosphere.ts (writeGPU).
struct Atmosphere {
  rayleighScattering: vec3f, bottomRadius: f32,
  mieScattering: vec3f,      topRadius: f32,
  mieAbsorption: vec3f,      mieG: f32,
  ozoneAbsorption: vec3f,    rayleighScaleHeight: f32,
  groundAlbedo: vec3f,       mieScaleHeight: f32,
  sunDir: vec3f,             viewRadius: f32,
  sunIlluminance: vec3f,     ozoneCenter: f32,
  ozoneWidth: f32,           sunCosAngle: f32, pad0: f32, pad1: f32,
  pad2: vec4f,
}

@group(0) @binding(0) var<uniform> atmo: Atmosphere;
@group(0) @binding(1) var<storage, read_write> transmittanceLut: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> multiScatterLut: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> skyView: array<vec4f>;
@group(0) @binding(4) var<storage, read_write> irradianceOut: array<vec4f>;

${skyLookupWGSL}

struct Medium {
  rayleigh: vec3f,
  mie: vec3f,
  scattering: vec3f,
  extinction: vec3f,
}

fn mediumAt(r: f32) -> Medium {
  let h = max(0.0, r - atmo.bottomRadius);
  let dr = exp(-h / atmo.rayleighScaleHeight);
  let dm = exp(-h / atmo.mieScaleHeight);
  let doz = max(0.0, 1.0 - abs(h - atmo.ozoneCenter) / (atmo.ozoneWidth * 0.5));
  var m: Medium;
  m.rayleigh = atmo.rayleighScattering * dr;
  m.mie = atmo.mieScattering * dm;
  m.scattering = m.rayleigh + m.mie;
  m.extinction = m.scattering + atmo.mieAbsorption * dm + atmo.ozoneAbsorption * doz;
  return m;
}

/** Nearest non-negative hit of a ray with a sphere at the origin, or -1. */
fn raySphere(ro: vec3f, rd: vec3f, radius: f32) -> f32 {
  let b = dot(ro, rd);
  let c = dot(ro, ro) - radius * radius;
  let disc = b * b - c;
  if (disc < 0.0) { return -1.0; }
  let s = sqrt(disc);
  if (-b - s >= 0.0) { return -b - s; }
  if (-b + s >= 0.0) { return -b + s; }
  return -1.0;
}

// ------------------------------------------------- transmittance parameterisation
fn transmittanceUvToRMu(uv: vec2f) -> vec2f {
  let H = sqrt(atmo.topRadius * atmo.topRadius - atmo.bottomRadius * atmo.bottomRadius);
  let rho = H * uv.y;
  let r = sqrt(rho * rho + atmo.bottomRadius * atmo.bottomRadius);
  let dMin = atmo.topRadius - r;
  let dMax = rho + H;
  let d = dMin + uv.x * (dMax - dMin);
  var mu = 1.0;
  if (d > 0.0) { mu = (H * H - rho * rho - d * d) / (2.0 * r * d); }
  return vec2f(r, clamp(mu, -1.0, 1.0));
}

fn rMuToTransmittanceUv(r: f32, mu: f32) -> vec2f {
  let H = sqrt(atmo.topRadius * atmo.topRadius - atmo.bottomRadius * atmo.bottomRadius);
  let rho = sqrt(max(0.0, r * r - atmo.bottomRadius * atmo.bottomRadius));
  let disc = r * r * (mu * mu - 1.0) + atmo.topRadius * atmo.topRadius;
  let d = max(0.0, -r * mu + sqrt(max(0.0, disc)));
  let dMin = atmo.topRadius - r;
  let dMax = rho + H;
  return vec2f((d - dMin) / max(dMax - dMin, 1e-6), rho / H);
}

fn sampleTransmittance(r: f32, mu: f32) -> vec3f {
  let uv = clamp(rMuToTransmittanceUv(r, mu), vec2f(0.0), vec2f(1.0));
  let p = uv * vec2f(f32(TRANSMITTANCE_W - 1u), f32(TRANSMITTANCE_H - 1u));
  let x0 = min(u32(p.x), TRANSMITTANCE_W - 2u);
  let y0 = min(u32(p.y), TRANSMITTANCE_H - 2u);
  let f = p - vec2f(f32(x0), f32(y0));
  let i = y0 * TRANSMITTANCE_W + x0;
  let a = mix(transmittanceLut[i].rgb, transmittanceLut[i + 1u].rgb, f.x);
  let b = mix(transmittanceLut[i + TRANSMITTANCE_W].rgb, transmittanceLut[i + TRANSMITTANCE_W + 1u].rgb, f.x);
  return mix(a, b, f.y);
}

fn sampleMultiScatter(r: f32, sunCosZenith: f32) -> vec3f {
  let uv = clamp(vec2f(sunCosZenith * 0.5 + 0.5, (r - atmo.bottomRadius) / (atmo.topRadius - atmo.bottomRadius)), vec2f(0.0), vec2f(1.0));
  let p = uv * f32(MS_SIZE - 1u);
  let x0 = min(u32(p.x), MS_SIZE - 2u);
  let y0 = min(u32(p.y), MS_SIZE - 2u);
  let f = p - vec2f(f32(x0), f32(y0));
  let i = y0 * MS_SIZE + x0;
  let a = mix(multiScatterLut[i].rgb, multiScatterLut[i + 1u].rgb, f.x);
  let b = mix(multiScatterLut[i + MS_SIZE].rgb, multiScatterLut[i + MS_SIZE + 1u].rgb, f.x);
  return mix(a, b, f.y);
}

/** Transmittance towards the sun from a point at position p (planet centred at the origin). */
fn sunTransmittance(p: vec3f, sunDir: vec3f) -> vec3f {
  if (raySphere(p, sunDir, atmo.bottomRadius) >= 0.0) { return vec3f(0.0); } // planet shadow
  let r = length(p);
  return sampleTransmittance(r, dot(p / r, sunDir));
}

fn rayleighPhase(c: f32) -> f32 {
  return 3.0 / (16.0 * PI) * (1.0 + c * c);
}

/** Cornette-Shanks phase function (an improved Henyey-Greenstein for Mie). */
fn miePhase(c: f32, g: f32) -> f32 {
  let g2 = g * g;
  let k = 3.0 / (8.0 * PI) * (1.0 - g2) / (2.0 + g2);
  return k * (1.0 + c * c) / pow(max(1.0 + g2 - 2.0 * g * c, 1e-4), 1.5);
}

// ------------------------------------------------------------------ passes

@compute @workgroup_size(${ATMOSPHERE_WORKGROUP}, ${ATMOSPHERE_WORKGROUP})
fn transmittance(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x >= TRANSMITTANCE_W || gid.y >= TRANSMITTANCE_H) { return; }
  let uv = vec2f(gid.xy) / vec2f(f32(TRANSMITTANCE_W - 1u), f32(TRANSMITTANCE_H - 1u));
  let rm = transmittanceUvToRMu(uv);
  let ro = vec3f(0.0, rm.x, 0.0);
  let rd = vec3f(sqrt(max(0.0, 1.0 - rm.y * rm.y)), rm.y, 0.0);
  let tMax = max(0.0, raySphere(ro, rd, atmo.topRadius));
  let N = 40.0;
  var od = vec3f(0.0);
  for (var i = 0.0; i < N; i += 1.0) {
    let t = tMax * (i + 0.5) / N;
    od += mediumAt(length(ro + rd * t)).extinction * (tMax / N);
  }
  transmittanceLut[gid.y * TRANSMITTANCE_W + gid.x] = vec4f(exp(-od), 1.0);
}

@compute @workgroup_size(${ATMOSPHERE_WORKGROUP}, ${ATMOSPHERE_WORKGROUP})
fn multiScatter(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x >= MS_SIZE || gid.y >= MS_SIZE) { return; }
  let uv = vec2f(gid.xy) / f32(MS_SIZE - 1u);
  let cosSun = uv.x * 2.0 - 1.0;
  let r = mix(atmo.bottomRadius + 0.01, atmo.topRadius - 0.01, uv.y);
  let sunDir = vec3f(0.0, cosSun, sqrt(max(0.0, 1.0 - cosSun * cosSun)));
  let ro = vec3f(0.0, r, 0.0);
  let isotropic = 1.0 / (4.0 * PI);
  let SQ = 8u;
  var L2 = vec3f(0.0);
  var fms = vec3f(0.0);
  for (var i = 0u; i < SQ; i++) {
    for (var j = 0u; j < SQ; j++) {
      // Uniform directions over the sphere (equal-area in cos theta).
      let ct = 1.0 - 2.0 * (f32(i) + 0.5) / f32(SQ);
      let st = sqrt(max(0.0, 1.0 - ct * ct));
      let phi = TWO_PI * (f32(j) + 0.5) / f32(SQ);
      let rd = vec3f(st * cos(phi), ct, st * sin(phi));
      let tGround = raySphere(ro, rd, atmo.bottomRadius);
      let tTop = raySphere(ro, rd, atmo.topRadius);
      let hitsGround = tGround > 0.0;
      let tMax = select(tTop, tGround, hitsGround);
      if (tMax <= 0.0) { continue; }
      let N = 20.0;
      let dt = tMax / N;
      var thr = vec3f(1.0);
      var L = vec3f(0.0);
      var f = vec3f(0.0);
      for (var s = 0.0; s < N; s += 1.0) {
        let p = ro + rd * ((s + 0.5) * dt);
        let m = mediumAt(length(p));
        let segT = exp(-m.extinction * dt);
        let ext = max(m.extinction, vec3f(1e-7));
        let S = sunTransmittance(p, sunDir) * m.scattering * isotropic;
        L += thr * (S - S * segT) / ext;
        f += thr * (m.scattering - m.scattering * segT) / ext;
        thr *= segT;
      }
      if (hitsGround) {
        let pg = ro + rd * tGround;
        let n = normalize(pg);
        L += thr * sunTransmittance(pg + n * 1e-3, sunDir) * max(dot(n, sunDir), 0.0) * atmo.groundAlbedo / PI;
      }
      L2 += L;
      fms += f;
    }
  }
  let inv = 1.0 / f32(SQ * SQ);
  L2 *= inv;
  fms *= inv;
  // Infinite series of isotropic scattering orders: L2 * (1 + f + f^2 + ...).
  multiScatterLut[gid.y * MS_SIZE + gid.x] = vec4f(L2 / max(vec3f(1.0) - fms, vec3f(1e-4)), 1.0);
}

/** Radiance arriving at the viewer from direction rd (the sun disk excluded). */
fn skyRadianceAlong(rd: vec3f) -> vec3f {
  let ro = vec3f(0.0, atmo.viewRadius, 0.0);
  let sunDir = atmo.sunDir;
  let tGround = raySphere(ro, rd, atmo.bottomRadius);
  let tTop = raySphere(ro, rd, atmo.topRadius);
  let hitsGround = tGround > 0.0;
  let tMax = select(tTop, tGround, hitsGround);
  if (tMax <= 0.0) { return vec3f(0.0); }
  let c = dot(rd, sunDir);
  let pR = rayleighPhase(c);
  let pM = miePhase(c, atmo.mieG);
  let N = 40.0;
  var thr = vec3f(1.0);
  var L = vec3f(0.0);
  var tPrev = 0.0;
  for (var s = 0.0; s < N; s += 1.0) {
    // Quadratic spacing: dense near the viewer, where the air is thickest.
    let tNext = tMax * ((s + 1.0) / N) * ((s + 1.0) / N);
    let dt = tNext - tPrev;
    let p = ro + rd * (0.5 * (tPrev + tNext));
    tPrev = tNext;
    let r = length(p);
    let up = p / r;
    let m = mediumAt(r);
    let segT = exp(-m.extinction * dt);
    let ext = max(m.extinction, vec3f(1e-7));
    let single = sunTransmittance(p, sunDir) * (m.rayleigh * pR + m.mie * pM);
    let multi = sampleMultiScatter(r, dot(up, sunDir)) * m.scattering;
    let S = single + multi;
    L += thr * (S - S * segT) / ext;
    thr *= segT;
  }
  if (hitsGround) {
    let pg = ro + rd * tGround;
    let n = normalize(pg);
    let mu = dot(n, sunDir);
    let direct = sunTransmittance(pg + n * 1e-3, sunDir) * max(mu, 0.0);
    // Ambient from the sky above the ground, approximated by the multiple-scattering term.
    let ambient = sampleMultiScatter(atmo.bottomRadius, mu) * PI;
    L += thr * (direct + ambient) * atmo.groundAlbedo / PI;
  }
  return L * atmo.sunIlluminance;
}

@compute @workgroup_size(${ATMOSPHERE_WORKGROUP}, ${ATMOSPHERE_WORKGROUP})
fn skyViewLut(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x >= SKY_LUT_W || gid.y >= SKY_LUT_H) { return; }
  let v = f32(gid.y) / f32(SKY_LUT_H - 1u);
  let cc = 1.0 - 2.0 * v;
  let el = sign(cc) * cc * cc * 0.5 * PI;
  let az = f32(gid.x) / f32(SKY_LUT_W) * TWO_PI;
  let rd = vec3f(cos(el) * sin(az), sin(el), cos(el) * cos(az));
  skyView[gid.y * SKY_LUT_W + gid.x] = vec4f(skyRadianceAlong(rd), 1.0);
}

var<workgroup> partial: array<vec3f, 64>;

/** Irradiance on an upward-facing surface from the sky alone (no sun disk, no occluders). */
@compute @workgroup_size(64)
fn skyIrradiance(@builtin(local_invocation_index) li: u32) {
  var e = vec3f(0.0);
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
      e += skyView[y * SKY_LUT_W + x].rgb * w;
    }
  }
  partial[li] = e;
  workgroupBarrier();
  if (li == 0u) {
    var sum = vec3f(0.0);
    for (var i = 0u; i < 64u; i++) { sum += partial[i]; }
    irradianceOut[0] = vec4f(sum, 1.0);
  }
}
`;
