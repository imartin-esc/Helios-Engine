/**
 * Physically based BSDF: Lambert diffuse + GGX specular (metallic/roughness),
 * plus a rough dielectric lobe for transmission. All functions work in a local
 * shading frame where the normal is +Z.
 *
 * References: Heitz 2018 (VNDF sampling), Walter et al. 2007 (microfacet BTDF),
 * glTF 2.0 PBR + KHR_materials_transmission.
 */
export const bsdfWGSL = /* wgsl */ `
const MIN_ALPHA: f32 = 0.0025;

struct BsdfEval {
  f: vec3f,
  pdf: f32,
}

struct BsdfSample {
  dir: vec3f,      // local space
  weight: vec3f,   // f * cos / pdf
  pdf: f32,
  delta: bool,     // true for lobes that next-event estimation cannot evaluate
  ok: bool,
}

fn roughnessToAlpha(r: f32) -> f32 {
  return max(MIN_ALPHA, r * r);
}

fn ggxD(nh: f32, a2: f32) -> f32 {
  let d = nh * nh * (a2 - 1.0) + 1.0;
  return a2 / (PI * d * d);
}

fn smithG1(c: f32, a2: f32) -> f32 {
  return 2.0 * c / (c + sqrt(a2 + (1.0 - a2) * c * c));
}

/** Height-correlated Smith masking-shadowing. */
fn smithG2(nl: f32, nv: f32, a2: f32) -> f32 {
  let gv = nl * sqrt(a2 + (1.0 - a2) * nv * nv);
  let gl = nv * sqrt(a2 + (1.0 - a2) * nl * nl);
  return 2.0 * nl * nv / (gv + gl);
}

fn fresnelSchlick(f0: vec3f, c: f32) -> vec3f {
  let m = clamp(1.0 - c, 0.0, 1.0);
  let m2 = m * m;
  return f0 + (vec3f(1.0) - f0) * (m2 * m2 * m);
}

/** Exact unpolarised Fresnel reflectance. eta = n_incident / n_transmitted. */
fn fresnelDielectric(cosI: f32, eta: f32) -> f32 {
  let sinT2 = eta * eta * (1.0 - cosI * cosI);
  if (sinT2 >= 1.0) { return 1.0; }
  let cosT = sqrt(1.0 - sinT2);
  let rs = (eta * cosI - cosT) / (eta * cosI + cosT);
  let rp = (cosI - eta * cosT) / (cosI + eta * cosT);
  return 0.5 * (rs * rs + rp * rp);
}

/** Sample a visible microfacet normal (Heitz 2018). V in local space, V.z > 0. */
fn sampleVNDF(V: vec3f, alpha: f32, u: vec2f) -> vec3f {
  let Vh = normalize(vec3f(alpha * V.x, alpha * V.y, V.z));
  let lensq = Vh.x * Vh.x + Vh.y * Vh.y;
  let T1 = select(vec3f(1.0, 0.0, 0.0), vec3f(-Vh.y, Vh.x, 0.0) * inverseSqrt(max(lensq, 1e-20)), lensq > 0.0);
  let T2 = cross(Vh, T1);
  let r = sqrt(u.x);
  let phi = TWO_PI * u.y;
  let t1 = r * cos(phi);
  let s = 0.5 * (1.0 + Vh.z);
  let t2 = (1.0 - s) * sqrt(max(0.0, 1.0 - t1 * t1)) + s * r * sin(phi);
  let Nh = t1 * T1 + t2 * T2 + sqrt(max(0.0, 1.0 - t1 * t1 - t2 * t2)) * Vh;
  return normalize(vec3f(alpha * Nh.x, alpha * Nh.y, max(1e-6, Nh.z)));
}

fn dielectricF0(ior: f32) -> f32 {
  let r = (ior - 1.0) / (ior + 1.0);
  return r * r;
}

/** Probability of picking the specular lobe for the opaque BRDF. */
fn specularProbability(mat: Material, nv: f32) -> f32 {
  let metallic = mat.params.x;
  let f0 = mix(vec3f(dielectricF0(mat.params.w)), mat.baseColor.rgb, metallic);
  let s = luminance(fresnelSchlick(f0, nv));
  let d = luminance(mat.baseColor.rgb) * (1.0 - metallic);
  if (d <= 0.0) { return 1.0; }
  return clamp(s / (s + d), 0.1, 0.9);
}

/** Opaque (diffuse + GGX specular) BRDF value and sampling pdf (solid angle). */
fn evalOpaque(mat: Material, V: vec3f, L: vec3f) -> BsdfEval {
  var r: BsdfEval;
  r.f = vec3f(0.0);
  r.pdf = 0.0;
  let nv = V.z;
  let nl = L.z;
  if (nv <= 0.0 || nl <= 0.0) { return r; }

  let metallic = mat.params.x;
  let alpha = roughnessToAlpha(mat.params.y);
  let a2 = alpha * alpha;
  let base = mat.baseColor.rgb;
  let H = normalize(V + L);
  let nh = H.z;
  let vh = max(dot(V, H), 0.0);

  let f0 = mix(vec3f(dielectricF0(mat.params.w)), base, metallic);
  let F = fresnelSchlick(f0, vh);
  let D = ggxD(nh, a2);
  let spec = F * (D * smithG2(nl, nv, a2) / (4.0 * nl * nv));
  let diffuse = (vec3f(1.0) - F) * base * ((1.0 - metallic) * INV_PI);
  r.f = spec + diffuse;

  let pSpec = specularProbability(mat, nv);
  let pdfSpec = D * smithG1(nv, a2) / (4.0 * nv);
  let pdfDiff = nl * INV_PI;
  r.pdf = pSpec * pdfSpec + (1.0 - pSpec) * pdfDiff;
  return r;
}

fn sampleOpaque(mat: Material, V: vec3f) -> BsdfSample {
  var s: BsdfSample;
  s.ok = false;
  s.delta = false;
  let alpha = roughnessToAlpha(mat.params.y);
  let pSpec = specularProbability(mat, V.z);
  var L: vec3f;
  if (rand() < pSpec) {
    let H = sampleVNDF(V, alpha, rand2());
    L = reflect(-V, H);
  } else {
    L = sampleCosineHemisphere(rand2());
  }
  if (L.z <= 0.0) { return s; }
  let e = evalOpaque(mat, V, L);
  if (e.pdf <= 1e-8) { return s; }
  s.dir = L;
  s.pdf = e.pdf;
  s.weight = e.f * (L.z / e.pdf);
  s.ok = true;
  return s;
}

/**
 * Below this roughness glass is treated as perfectly smooth (a delta lobe):
 * its microfacet distribution is too sharp for light sampling to help.
 */
const DIELECTRIC_DELTA_ROUGHNESS: f32 = 0.08;

fn dielectricIsDelta(mat: Material) -> bool {
  return mat.params.y < DIELECTRIC_DELTA_ROUGHNESS;
}

/**
 * Rough dielectric BSDF value and sampling pdf (Walter et al. 2007), for
 * light sampling. V.z > 0 on the side the ray arrives from; L.z < 0 means
 * transmission. Uses the same conventions as sampleDielectric: eta = n_i / n_t
 * and no 1/eta^2 radiance scaling.
 */
fn evalDielectric(mat: Material, V: vec3f, L: vec3f, entering: bool, ior: f32) -> BsdfEval {
  var r: BsdfEval;
  r.f = vec3f(0.0);
  r.pdf = 0.0;
  if (V.z <= 0.0 || L.z == 0.0) { return r; }
  let alpha = roughnessToAlpha(mat.params.y);
  let a2 = alpha * alpha;
  let eta = select(ior, 1.0 / ior, entering);
  let g1v = smithG1(V.z, a2);
  if (L.z > 0.0) {
    let H = normalize(V + L);
    let vh = dot(V, H);
    if (vh <= 0.0) { return r; }
    let F = fresnelDielectric(vh, eta);
    let D = ggxD(H.z, a2);
    r.f = vec3f(F * D * smithG2(L.z, V.z, a2) / (4.0 * V.z * L.z));
    r.pdf = F * D * g1v / (4.0 * V.z);
  } else {
    // Generalised half vector of refraction, on the side of the normal.
    var H = normalize(eta * V + L);
    if (H.z < 0.0) { H = -H; }
    let vh = dot(V, H);
    let lh = dot(L, H);
    if (vh <= 0.0 || lh >= 0.0) { return r; }
    let F = fresnelDielectric(vh, eta);
    if (F >= 1.0) { return r; }
    let D = ggxD(H.z, a2);
    let denom = eta * vh + lh;
    let d2 = denom * denom;
    if (d2 < 1e-12) { return r; }
    let nl = -L.z;
    r.f = mat.baseColor.rgb * ((1.0 - F) * D * smithG2(nl, V.z, a2) * vh * (-lh) / (V.z * nl * d2));
    r.pdf = (1.0 - F) * D * g1v * vh * (-lh) / (V.z * d2);
  }
  return r;
}

/**
 * Rough dielectric (glass/water). V.z > 0 relative to the normal facing the ray.
 * 'entering' tells whether the ray arrives from outside the medium. 'ior' is
 * passed separately so that dispersion can make it wavelength dependent.
 * Smooth glass (dielectricIsDelta) is a delta lobe; rougher glass returns the
 * solid-angle pdf so that light sampling can be MIS weighted against it.
 */
fn sampleDielectric(mat: Material, V: vec3f, entering: bool, ior: f32) -> BsdfSample {
  var s: BsdfSample;
  s.ok = false;
  s.delta = dielectricIsDelta(mat);
  s.pdf = 1.0;
  let alpha = roughnessToAlpha(mat.params.y);
  let a2 = alpha * alpha;
  let eta = select(ior, 1.0 / ior, entering);
  let H = sampleVNDF(V, alpha, rand2());
  let vh = dot(V, H);
  let F = fresnelDielectric(vh, eta);
  let g1v = smithG1(V.z, a2);
  if (rand() < F) {
    let L = reflect(-V, H);
    if (L.z <= 0.0) { return s; }
    s.dir = L;
    s.weight = vec3f(smithG2(L.z, V.z, a2) / g1v);
  } else {
    let L = refract(-V, H, eta);
    if (L.z >= 0.0 || dot(L, L) == 0.0) { return s; }
    s.dir = L;
    s.weight = mat.baseColor.rgb * (smithG2(-L.z, V.z, a2) / g1v);
  }
  if (!s.delta) {
    s.pdf = evalDielectric(mat, V, s.dir, entering, ior).pdf;
    if (s.pdf <= 0.0) { return s; }
  }
  s.ok = true;
  return s;
}
`;
