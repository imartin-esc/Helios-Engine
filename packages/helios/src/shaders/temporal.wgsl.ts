import { commonWGSL } from './common.wgsl.ts';

export const TEMPORAL_WORKGROUP = 8;

/**
 * Temporal accumulation with reprojection.
 *
 * - Static camera: history is read from the same pixel and averaged exactly
 *   (alpha = spp / totalSamples), so the image converges to the same result
 *   as plain progressive accumulation.
 * - Moving camera: each pixel's primary hit is projected into the previous
 *   view. History is resampled bilinearly from the taps whose previous G-buffer
 *   matches (same material, similar normal, same plane), and its length is
 *   capped so lighting stays responsive. Disoccluded pixels start fresh.
 * - Lighting changed (e.g. the sun moving): history is kept but capped the
 *   same way, so animated lighting stays smooth instead of restarting.
 * - Moving objects: the G-buffer holds where each surface point was last
 *   frame, so their pixels reproject along their own motion (even with the
 *   camera still), and the scene counts as changed lighting (their shadows
 *   and reflections move).
 *
 * It also tracks luminance moments to estimate per-pixel variance, which
 * drives the edge-stopping of the spatial denoiser (SVGF, Schied et al. 2017).
 *
 * history[pixel * 2 + 0] = (mean radiance, accumulated samples)
 * history[pixel * 2 + 1] = (mean luminance, mean luminance², accumulated frames, 0)
 * filterOut[pixel]       = (demodulated radiance, variance of the mean)
 */
export const temporalWGSL = /* wgsl */ `
${commonWGSL}

struct TemporalUniforms {
  prevPos: vec3f,     cameraMoved: u32,
  prevRight: vec3f,   reset: u32,
  prevUp: vec3f,      maxHistory: f32,
  prevForward: vec3f, prevTanHalf: f32,
  resolution: vec2u,  lightingChanged: u32, sceneMoved: u32,
  pixelAngle: f32,    prevAspect: f32, pad2: f32, pad3: f32,
}

@group(0) @binding(0) var<uniform> params: TemporalUniforms;
@group(0) @binding(1) var<storage, read> current: array<vec4f>;
@group(0) @binding(2) var<storage, read> gbuffer: array<vec4f>;
@group(0) @binding(3) var<storage, read> gbufferPrev: array<vec4f>;
@group(0) @binding(4) var<storage, read> historyPrev: array<vec4f>;
@group(0) @binding(5) var<storage, read_write> historyOut: array<vec4f>;
@group(0) @binding(6) var<storage, read_write> filterOut: array<vec4f>;
@group(0) @binding(7) var<storage, read_write> outputColor: array<vec4f>;

/**
 * Material id used for matching pixels. Pixels seen through glass or mirrors
 * (id >= 4096, see writeGBuffer) match by the glass/mirror object only: the
 * surface seen in it changes from frame to frame at rims, and treating that as
 * a disocclusion made rims flicker with fresh, noisy samples.
 */
fn matGroup(m: f32) -> f32 {
  return select(m, floor(m / 4096.0) * 4096.0, m >= 4096.0);
}

fn toYCoCg(c: vec3f) -> vec3f {
  return vec3f(0.25 * c.r + 0.5 * c.g + 0.25 * c.b, 0.5 * c.r - 0.5 * c.b, -0.25 * c.r + 0.5 * c.g - 0.25 * c.b);
}

fn fromYCoCg(c: vec3f) -> vec3f {
  return vec3f(c.x + c.y - c.z, c.x + c.z, c.x - c.y - c.z);
}

/** Frames of history raster-lit glass keeps while anything moves. */
const SCREEN_GLASS_HISTORY: f32 = 3.0;

/** Extra denoiser tolerance for pixels with short history (see filterOut below). */
const SHORT_HISTORY_BOOST: f32 = 16.0;

fn planeTolerance(depth: f32, refracted: bool) -> f32 {
  return (depth * params.pixelAngle * 4.0 + depth * 0.01) * select(1.0, 8.0, refracted);
}

/** Spatial variance over the 3x3 sky neighbours, for sky pixels with short history. */
fn skyVariance(p: vec2i) -> f32 {
  let res = vec2i(params.resolution);
  var m1 = 0.0;
  var m2 = 0.0;
  var w = 0.0;
  for (var dy = -1; dy <= 1; dy++) {
    for (var dx = -1; dx <= 1; dx++) {
      let q = p + vec2i(dx, dy);
      if (any(q < vec2i(0)) || any(q >= res)) { continue; }
      let j = u32(q.y) * params.resolution.x + u32(q.x);
      if (gbuffer[j * GBUFFER_STRIDE].w >= 0.0) { continue; }
      let l = luminance(current[j].rgb);
      m1 += l;
      m2 += l * l;
      w += 1.0;
    }
  }
  m1 /= w;
  m2 /= w;
  return max(0.0, m2 - m1 * m1);
}

/** Spatial estimate of per-frame luminance variance, for pixels with short history. */
fn spatialVariance(p: vec2i, pos: vec3f, n: vec3f, mat: f32, depth: f32, refracted: bool) -> f32 {
  let res = vec2i(params.resolution);
  var m1 = 0.0;
  var m2 = 0.0;
  var w = 0.0;
  let tol = planeTolerance(depth, refracted) * 2.0;
  for (var dy = -2; dy <= 2; dy++) {
    for (var dx = -2; dx <= 2; dx++) {
      let q = p + vec2i(dx, dy);
      if (any(q < vec2i(0)) || any(q >= res)) { continue; }
      let j = u32(q.y) * params.resolution.x + u32(q.x);
      let g0 = gbuffer[j * GBUFFER_STRIDE];
      let g1 = gbuffer[j * GBUFFER_STRIDE + 1u];
      if (matGroup(g1.w) != matGroup(mat) || dot(g1.xyz, n) < 0.8 || abs(dot(n, g0.xyz - pos)) > tol) { continue; }
      let l = luminance(current[j].rgb / gbuffer[j * GBUFFER_STRIDE + 2u].rgb);
      m1 += l;
      m2 += l * l;
      w += 1.0;
    }
  }
  m1 /= w;
  m2 /= w;
  return max(0.0, m2 - m1 * m1);
}

@compute @workgroup_size(${TEMPORAL_WORKGROUP}, ${TEMPORAL_WORKGROUP})
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let res = params.resolution;
  if (gid.x >= res.x || gid.y >= res.y) { return; }
  let i = gid.y * res.x + gid.x;

  let cur = current[i];
  let spp = cur.a;
  let g0 = gbuffer[i * GBUFFER_STRIDE];
  let g1 = gbuffer[i * GBUFFER_STRIDE + 1u];
  let albedo = gbuffer[i * GBUFFER_STRIDE + 2u].rgb;
  // Seen through refracting glass: reprojection is only approximate there.
  let refracted = gbuffer[i * GBUFFER_STRIDE + 2u].w < 0.0;
  let pos = g0.xyz;
  let depth = g0.w;
  let n = g1.xyz;
  let mat = g1.w;
  let sky = depth < 0.0;
  // Where this surface point was last frame (moving objects); itself if it stayed.
  let g3 = gbuffer[i * GBUFFER_STRIDE + 3u];
  // w = 2: a moving mirror or glass. g3 is where its surface point was, while
  // pos is what it shows (a reflected or refracted point): reproject by the
  // surface, which carries its outline and, near enough, its reflection.
  let moving = g3.w > 0.5 && any(g3.xyz != pos);
  let prevWorld = select(pos, g3.xyz, moving);

  var h0 = vec4f(0.0); // radiance, samples
  var h1 = vec4f(0.0); // moments, frames
  if (params.reset == 0u && sky) {
    // Sky pixels accumulate too, so edges against the sky get anti-aliased.
    // The sky is at infinity: reproject by direction, from sky pixels only.
    var q = vec2i(gid.xy);
    var ok = true;
    if (params.cameraMoved != 0u) {
      let d = -n; // sky G-buffer normal = -ray direction
      let z = dot(d, params.prevForward);
      ok = z > 1e-4;
      let ndc = vec2f(
        dot(d, params.prevRight) / (z * params.prevTanHalf * params.prevAspect),
        dot(d, params.prevUp) / (z * params.prevTanHalf));
      q = vec2i(floor(vec2f((ndc.x + 1.0) * 0.5, (1.0 - ndc.y) * 0.5) * vec2f(res)));
      ok = ok && all(q >= vec2i(0)) && all(q < vec2i(res));
    }
    if (ok) {
      let j = u32(q.y) * res.x + u32(q.x);
      if (gbufferPrev[j * GBUFFER_STRIDE].w < 0.0) {
        h0 = historyPrev[j * 2u];
        h1 = historyPrev[j * 2u + 1u];
        if (params.cameraMoved != 0u || params.lightingChanged != 0u) {
          h0.a = min(h0.a, params.maxHistory);
          h1.z = min(h1.z, max(1.0, params.maxHistory / max(spp, 1.0)));
        }
      }
    }
  }
  if (params.reset == 0u && !sky) {
    // A still camera reads each pixel's own history, unchecked, unless objects
    // moved: then a pixel they just left would keep their colour (a trail), so
    // every pixel goes through the checked reprojection below.
    if (params.cameraMoved == 0u && params.sceneMoved == 0u && !moving) {
      h0 = historyPrev[i * 2u];
      h1 = historyPrev[i * 2u + 1u];
      if (params.lightingChanged != 0u) {
        h0.a = min(h0.a, params.maxHistory);
        h1.z = min(h1.z, max(1.0, params.maxHistory / max(spp, 1.0)));
      }
    } else {
      let d = prevWorld - params.prevPos;
      let z = dot(d, params.prevForward);
      if (z > 1e-4) {
        let ndc = vec2f(
          dot(d, params.prevRight) / (z * params.prevTanHalf * params.prevAspect),
          dot(d, params.prevUp) / (z * params.prevTanHalf));
        let pp = vec2f((ndc.x + 1.0) * 0.5, (1.0 - ndc.y) * 0.5) * vec2f(res) - 0.5;
        let base = vec2i(floor(pp));
        let f = pp - vec2f(base);
        let tol = planeTolerance(depth, refracted);
        var wsum = 0.0;
        for (var k = 0; k < 4; k++) {
          let off = vec2i(k & 1, k >> 1);
          let q = base + off;
          if (any(q < vec2i(0)) || any(q >= vec2i(res))) { continue; }
          let j = u32(q.y) * res.x + u32(q.x);
          let pg0 = gbufferPrev[j * GBUFFER_STRIDE];
          let pg1 = gbufferPrev[j * GBUFFER_STRIDE + 1u];
          if (pg0.w < 0.0 || matGroup(pg1.w) != matGroup(mat)) { continue; }
          // Through glass/mirrors the seen surface may differ: rely on clipping below.
          if (mat < 4096.0 && (dot(pg1.xyz, n) < 0.9 || abs(dot(n, pg0.xyz - prevWorld)) > tol)) { continue; }
          let bw = select(1.0 - f.x, f.x, off.x == 1) * select(1.0 - f.y, f.y, off.y == 1);
          h0 += historyPrev[j * 2u] * bw;
          h1 += historyPrev[j * 2u + 1u] * bw;
          wsum += bw;
        }
        if (wsum > 0.01) {
          h0 /= wsum;
          h1 /= wsum;
          // Cap history while moving so lighting/reflections stay responsive;
          // shorter through refracting glass, whose motion is only approximated.
          let cap = params.maxHistory * select(1.0, 0.5, refracted);
          let len = min(h0.a, cap);
          h1.z = min(h1.z, max(1.0, cap / max(spp, 1.0)));
          h0.a = len;
        } else {
          h0 = vec4f(0.0);
          h1 = vec4f(0.0);
        }
      }
    }
  }

  // Raster lighting's glass, and glass or mirrors that move, show an image
  // that moves with no surface (id remainder 4094, see PSR_SCREEN_GLASS in
  // pathtrace.wgsl.ts), so long reprojected history is a second, offset copy
  // of it. While anything moves keep only a few frames (enough
  // to calm the noise), clipped tightly below.
  let screenGlass = mat >= 4096.0 && mat - floor(mat / 4096.0) * 4096.0 == 4094.0;
  if (screenGlass && (params.cameraMoved != 0u || params.lightingChanged != 0u)) {
    h0.a = min(h0.a, SCREEN_GLASS_HISTORY);
    h1.z = min(h1.z, SCREEN_GLASS_HISTORY);
  }


  // While the camera or lighting moves, clip the history's colour to the
  // range of this frame's neighbourhood (variance clipping, as in TAA): mean ±
  // 1.5 std-dev in YCoCg of the same-material pixels in 3x3. Colour matters:
  // a red reflection replaced by blue sky can have the same luminance.
  // This stops bright history
  // (an area light's edge, the sun disk, a highlight) from trailing behind,
  // stops view-dependent shading from lagging, and stops a stale image from
  // sticking to curved glass, whose reprojection is only approximate.
  // A still image is unaffected, so it still converges to the exact result.
  if (h0.a > 0.0 && (params.cameraMoved != 0u || params.lightingChanged != 0u)) {
    // Neighbourhood statistics of this frame in YCoCg (luma + two chroma axes),
    // over same-material pixels, or all 3x3 when too few match.
    var m1c = vec3f(0.0);
    var m2c = vec3f(0.0);
    var cnt = 0.0;
    for (var sweep = 0; sweep < 2; sweep++) {
      if (sweep == 1) {
        if (cnt >= 4.0) { break; }
        m1c = vec3f(0.0);
        m2c = vec3f(0.0);
        cnt = 0.0;
      }
      for (var dy = -1; dy <= 1; dy++) {
        for (var dx = -1; dx <= 1; dx++) {
          let q = clamp(vec2i(gid.xy) + vec2i(dx, dy), vec2i(0), vec2i(res) - 1);
          let j = u32(q.y) * res.x + u32(q.x);
          if (sweep == 0 && matGroup(gbuffer[j * GBUFFER_STRIDE + 1u].w) != matGroup(mat)) { continue; }
          let c = toYCoCg(current[j].rgb);
          m1c += c;
          m2c += c * c;
          cnt += 1.0;
        }
      }
    }
    m1c /= cnt;
    var sigma = sqrt(max(m2c / cnt - m1c * m1c, vec3f(0.0)));
    // Nine noisy samples underestimate the spread of heavy-tailed light (most
    // indirect samples are dim, a few very bright): the box would sit too low
    // and drag correct history down, so the image dimmed while moving and took
    // many frames to recover. The pixel's own luminance moments, gathered over
    // its whole history, see the rare bright samples: widen the luma range
    // towards them. Only partly (0.3): at a moving shadow edge those moments
    // also hold the change itself, and fully trusting them let shadows trail.
    // Capped at four times the neighbourhood mean (so the box reaches about
    // seven times the mean): a pixel at the edge of the sun gets a few
    // anti-aliasing samples of the sun disk itself, thousands of times
    // brighter than the surface. Uncapped, those samples held the box open
    // after the sun went behind the edge, and the stale sunlight then faded
    // over hundreds of frames, glowing through the bloom.
    if (h1.z >= 4.0) {
      let wide = 0.3 * sqrt(max(h1.y - h1.x * h1.x, 0.0)) * luminance(albedo);
      sigma.x = max(sigma.x, min(wide, 4.0 * max(m1c.x, 0.0)));
    }
    // Views via glass are noisy (one wavelength per sample with dispersion):
    // a wider box there, or the clip would chase the noise.
    let gamma = select(select(1.5, 2.5, refracted), 1.0, screenGlass);
    let h = toYCoCg(h0.rgb);
    var cl = clamp(h, m1c - gamma * sigma, m1c + gamma * sigma);
    if (refracted) {
      // Behind dispersive glass single samples carry one wavelength, so their
      // colour is noisy and skewed: clip luma only, keep the history's hue.
      cl = vec3f(cl.x, h.y * (cl.x / max(h.x, 1e-6)), h.z * (cl.x / max(h.x, 1e-6)));
    }
    h0 = vec4f(max(fromYCoCg(cl), vec3f(0.0)), h0.a);
    // History that had to be corrected is stale: shorten it in proportion, so
    // pixels whose content changed catch up within a frame or two, while
    // stable pixels keep their full history (and stay smooth).
    let d = abs(cl - h);
    var change = clamp(max(d.x, max(d.y, d.z)) / max(max(h.x, cl.x), 1e-4), 0.0, 1.0);
    // Behind glass small corrections are mostly noise: only large ones
    // (a genuinely different image) shorten the history. Otherwise those
    // pixels never average and the refracted image "boils".
    if (refracted) { change = clamp((change - 0.25) / 0.75, 0.0, 1.0); }
    h0.a *= 1.0 - change;
    h1.z = max(1.0, h1.z * (1.0 - change));
  }

  let samples = h0.a + spp;
  let color = mix(h0.rgb, cur.rgb, spp / samples);
  let frames = h1.z + 1.0;
  let l = luminance(cur.rgb / albedo);
  let m1 = mix(h1.x, l, 1.0 / frames);
  let m2 = mix(h1.y, l * l, 1.0 / frames);
  var variance: f32;
  if (sky) {
    // From the moments once there are a few frames (fog and the cloud march
    // make the sky noisy); the denoiser only smooths sky against sky.
    variance = select(skyVariance(vec2i(gid.xy)), max(0.0, m2 - m1 * m1), frames >= 4.0);
  } else if (frames < 4.0) {
    variance = spatialVariance(vec2i(gid.xy), pos, n, mat, depth, refracted);
  } else if (frames < 16.0) {
    // A few frames' moments rarely include the rare bright samples of
    // indirect light: take the 5x5 neighbourhood's estimate when it is larger.
    variance = max(max(0.0, m2 - m1 * m1), spatialVariance(vec2i(gid.xy), pos, n, mat, depth, refracted));
  } else {
    variance = max(0.0, m2 - m1 * m1);
  }

  historyOut[i * 2u] = vec4f(color, samples);
  historyOut[i * 2u + 1u] = vec4f(m1, m2, frames, 0.0);
  // Variance of the mean for the denoiser's edge-stopping. With few frames it
  // is inflated: indirect light is heavy tailed (most samples dim, a few very
  // bright), so a short-history estimate rarely includes the bright ones and
  // the denoiser would reject them as edges, darkening the image until enough
  // samples pile up. The boost fades as frames accumulate.
  filterOut[i] = vec4f(color / albedo, variance / frames * (1.0 + SHORT_HISTORY_BOOST / frames));
  outputColor[i] = vec4f(color, 1.0);
}
`;
