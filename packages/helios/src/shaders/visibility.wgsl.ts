import { commonWGSL } from './common.wgsl.ts';

/**
 * Raster visibility buffer: which triangle the camera sees in each pixel
 * (index + 1; 0 = nothing, the sky). Vertices are pulled straight from the
 * path tracer's triangle buffer, so there are no vertex buffers and the
 * raster and ray-traced views of the scene can never disagree.
 *
 * The projection reproduces the path tracer's pinhole camera exactly: a world
 * point p maps to the pixel whose ray (see pathtrace main) passes through p,
 * shifted by a sub-pixel offset for anti-aliasing. Depth is reversed and
 * infinite (z = near / w, cleared to 0, 'greater' test), so precision stays
 * high at any distance and nothing is clipped far away.
 *
 * Layers: the path tracer draws everything; raster lighting draws the opaque
 * scene and the nearest glass in front of it separately, so glass can show
 * the opaque image behind it (screen-space refraction).
 *
 * Both faces are drawn (the path tracer hits back faces too). The compute
 * shaders re-intersect the camera ray with the stored triangle to get an
 * exact hit point, so only the triangle index is stored.
 */
export const visibilityWGSL = /* wgsl */ `
${commonWGSL}

struct VisibilityUniforms {
  camPos: vec3f,  near: f32,
  right: vec3f,   invTanX: f32,
  up: vec3f,      invTanY: f32,
  forward: vec3f, layers: u32,  // 1 = opaque, 2 = glass (transmissive), 3 = both
  offset: vec2f,  pad1: vec2f,   // sub-pixel shift in clip space (per unit w)
}

@group(0) @binding(0) var<uniform> u: VisibilityUniforms;
@group(0) @binding(1) var<storage, read> triangles: array<Triangle>;
@group(0) @binding(2) var<storage, read> materials: array<Material>;

struct VOut {
  @builtin(position) pos: vec4f,
  @location(0) @interpolate(flat) id: u32,
}

@vertex
fn vs(@builtin(vertex_index) vi: u32) -> VOut {
  let tri = triangles[vi / 3u];
  let corner = vi % 3u;
  let p = select(select(tri.v2.xyz, tri.v1.xyz, corner == 1u), tri.v0.xyz, corner == 0u);
  let d = p - u.camPos;
  let w = dot(d, u.forward);
  var o: VOut;
  let mat = materials[u32(tri.v0.w)];
  let glass = mat.params.z * (1.0 - mat.params.x) > 0.5;
  if ((u.layers & select(1u, 2u, glass)) == 0u) {
    o.pos = vec4f(0.0, 0.0, -1.0, 1.0);   // not in this layer: clipped away
    o.id = 0u;
    return o;
  }
  o.pos = vec4f(dot(d, u.right) * u.invTanX + u.offset.x * w, dot(d, u.up) * u.invTanY + u.offset.y * w, u.near, w);
  o.id = vi / 3u + 1u;
  return o;
}

@fragment
fn fs(in: VOut) -> @location(0) u32 {
  return in.id;
}
`;
