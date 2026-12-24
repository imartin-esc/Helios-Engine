import { commonWGSL } from './common.wgsl.ts';

export const ATROUS_WORKGROUP = 8;

/**
 * Edge-avoiding à-trous wavelet filter (one iteration per dispatch, step
 * 1, 2, 4, 8, 16). It works on albedo-demodulated radiance so that it blurs
 * lighting and not surface colour. Weights:
 *   - same material index
 *   - normal similarity          pow(dot(n, nq), sigmaN)
 *   - distance to the tangent plane, relative to the pixel footprint
 *   - colour difference (luminance and per-channel) relative to the estimated
 *     std-dev (variance of the mean)
 * Because the variance of the mean shrinks as samples accumulate, the filter
 * fades out on its own and the converged image stays unbiased and sharp.
 */
export const atrousWGSL = /* wgsl */ `
${commonWGSL}

struct AtrousUniforms {
  resolution: vec2u,
  stepSize: u32,
  isLast: u32,
  pixelAngle: f32,
  sigmaL: f32,
  sigmaN: f32,
  pad: f32,
}

@group(0) @binding(0) var<uniform> params: AtrousUniforms;

/** Pixels seen via a glass/mirror object (id >= 4096) grouped by that object. */
fn matGroup(m: f32) -> f32 {
  return select(m, floor(m / 4096.0) * 4096.0, m >= 4096.0);
}


@group(0) @binding(1) var<storage, read> gbuffer: array<vec4f>;
@group(0) @binding(2) var<storage, read> src: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> dst: array<vec4f>;
@group(0) @binding(4) var<storage, read_write> outputColor: array<vec4f>;

fn kernelWeight(d: i32) -> f32 {
  switch (abs(d)) {
    case 0: { return 0.375; }
    case 1: { return 0.25; }
    default: { return 0.0625; }
  }
}

@compute @workgroup_size(${ATROUS_WORKGROUP}, ${ATROUS_WORKGROUP})
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let res = params.resolution;
  if (gid.x >= res.x || gid.y >= res.y) { return; }
  let p = vec2i(gid.xy);
  let i = gid.y * res.x + gid.x;
  let g0 = gbuffer[i * GBUFFER_STRIDE];
  let g1 = gbuffer[i * GBUFFER_STRIDE + 1u];
  let g2 = gbuffer[i * GBUFFER_STRIDE + 2u];
  let c = src[i];
  var result = c;
  let stride = i32(params.stepSize);

  // Negative filter scale: seen through refracting glass (virtual positions are
  // only approximately planar, so the plane test is relaxed).
  let refracted = g2.w < 0.0;
  // Sky seen directly: smoothed only against other sky pixels and by luminance
  // (fog and the cloud ray march are noisy there; cloud edges stay sharp).
  let sky = g0.w < 0.0 && g1.w < 0.0;
  if (sky || (g0.w > 0.0 && abs(g2.w) * 16.0 >= f32(params.stepSize))) {
    // 3x3 blurred variance for a more stable luminance weight.
    var v = 0.0;
    var vw = 0.0;
    for (var dy = -1; dy <= 1; dy++) {
      for (var dx = -1; dx <= 1; dx++) {
        let q = clamp(p + vec2i(dx, dy), vec2i(0), vec2i(res) - 1);
        let k = select(0.5, 0.25, dx != 0) * select(0.5, 0.25, dy != 0);
        v += src[u32(q.y) * res.x + u32(q.x)].a * k;
        vw += k;
      }
    }
    let lumTol = params.sigmaL * sqrt(max(v / vw, 0.0)) + 1e-4;
    let lc = luminance(c.rgb);
    let pos = g0.xyz;
    let n = g1.xyz;
    // Virtual positions seen in curved mirrors (squeezed towards the surface by
    // the mirror equation) or through glass are not exactly planar: relax the
    // plane test there, or those pixels would hardly be filtered at all.
    let planeTol = (g0.w * params.pixelAngle * f32(stride) * 2.0 + g0.w * 0.002) * select(1.0, 8.0, refracted || g1.w >= 4096.0);

    var sumC = vec3f(0.0);
    var sumV = 0.0;
    var sumW = 0.0;
    for (var dy = -2; dy <= 2; dy++) {
      for (var dx = -2; dx <= 2; dx++) {
        let q = p + vec2i(dx, dy) * stride;
        if (any(q < vec2i(0)) || any(q >= vec2i(res))) { continue; }
        let j = u32(q.y) * res.x + u32(q.x);
        let q0 = gbuffer[j * GBUFFER_STRIDE];
        let q1 = gbuffer[j * GBUFFER_STRIDE + 1u];
        // Exact material match (also of the surface seen in a mirror), so
        // reflections keep their edges. Views via glass are only approximate
        // and every pixel shows a different, flipped piece of the scene: match
        // those by glass object (else they split into unfiltered, flickering
        // islands), with a softer normal test; luminance still stops at edges.
        let sameSurface = select(q1.w == g1.w, matGroup(q1.w) == matGroup(g1.w), refracted);
        if (sky) {
          if (q0.w >= 0.0 || q1.w >= 0.0) { continue; }
        } else if (q0.w < 0.0 || !sameSurface) { continue; }
        let cq = src[j];
        let wn = select(pow(max(0.0, dot(n, q1.xyz)), select(params.sigmaN, 8.0, refracted)), 1.0, sky);
        let wz = select(exp(-abs(dot(n, q0.xyz - pos)) / planeTol), 1.0, sky);
        // Per-channel difference (not just luminance) so hue edges such as
        // dispersion fringes survive while same-coloured noise is smoothed.
        // Behind refracting glass the colour noise comes from dispersion (one
        // wavelength per path), so compare luminance only there; the fringes
        // come back as the filter fades out on a still image.
        let dc = select(abs(cq.rgb - c.rgb), vec3f(0.0), refracted);
        let wl = exp(-max(abs(luminance(cq.rgb) - lc), maxComponent(dc) * 0.5) / lumTol);
        let w = kernelWeight(dx) * kernelWeight(dy) * wn * wz * wl;
        sumC += cq.rgb * w;
        sumV += cq.a * w * w;
        sumW += w;
      }
    }
    if (sumW > 1e-8) {
      result = vec4f(sumC / sumW, sumV / (sumW * sumW));
    }
  }

  dst[i] = result;
  if (params.isLast != 0u) {
    outputColor[i] = vec4f(result.rgb * g2.rgb, 1.0);
  }
}
`;
