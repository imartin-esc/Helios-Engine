/**
 * BVH traversal (closest hit + any hit). Expects these bindings to exist:
 *   triangles: array<Triangle>, bvh: array<BVHNode>, frame: FrameUniforms
 */
export const bvhWGSL = /* wgsl */ `
const STACK_SIZE: u32 = 64u;

struct Hit {
  t: f32,
  u: f32,
  v: f32,
  tri: u32,
}

fn safeInverse(d: vec3f) -> vec3f {
  let tiny = vec3f(1e-12);
  let s = select(vec3f(-1.0), vec3f(1.0), d >= vec3f(0.0));
  return 1.0 / select(d, tiny * s, abs(d) < tiny);
}

fn intersectAABB(ro: vec3f, invD: vec3f, bmin: vec3f, bmax: vec3f, tMax: f32) -> f32 {
  let t0 = (bmin - ro) * invD;
  let t1 = (bmax - ro) * invD;
  let lo = min(t0, t1);
  let hi = max(t0, t1);
  let tNear = max(max(lo.x, lo.y), max(lo.z, 0.0));
  let tFar = min(min(hi.x, hi.y), min(hi.z, tMax));
  return select(FAR, tNear, tNear <= tFar);
}

/** Möller–Trumbore. Returns (t, u, v); t = FAR on miss. */
fn intersectTriangle(ro: vec3f, rd: vec3f, tri: Triangle, tMax: f32) -> vec3f {
  let e1 = tri.v1.xyz - tri.v0.xyz;
  let e2 = tri.v2.xyz - tri.v0.xyz;
  let p = cross(rd, e2);
  let det = dot(e1, p);
  if (abs(det) < 1e-12) { return vec3f(FAR, 0.0, 0.0); }
  let invDet = 1.0 / det;
  let s = ro - tri.v0.xyz;
  let u = dot(s, p) * invDet;
  if (u < 0.0 || u > 1.0) { return vec3f(FAR, 0.0, 0.0); }
  let q = cross(s, e1);
  let v = dot(rd, q) * invDet;
  if (v < 0.0 || u + v > 1.0) { return vec3f(FAR, 0.0, 0.0); }
  let t = dot(e2, q) * invDet;
  if (t <= 0.0 || t >= tMax) { return vec3f(FAR, 0.0, 0.0); }
  return vec3f(t, u, v);
}

fn traceClosest(ro: vec3f, rd: vec3f, tMax: f32) -> Hit {
  var hit: Hit;
  hit.t = tMax;
  hit.tri = NO_HIT;
  if (frame.numTris == 0u) { return hit; }

  let invD = safeInverse(rd);
  var stack: array<u32, STACK_SIZE>;
  var sp = 0u;
  var nodeIndex = 0u;
  loop {
    let node = bvh[nodeIndex];
    if (node.count > 0u) {
      for (var i = node.leftFirst; i < node.leftFirst + node.count; i++) {
        let r = intersectTriangle(ro, rd, triangles[i], hit.t);
        if (r.x < hit.t) {
          hit.t = r.x;
          hit.u = r.y;
          hit.v = r.z;
          hit.tri = i;
        }
      }
      if (sp == 0u) { break; }
      sp--;
      nodeIndex = stack[sp];
      continue;
    }
    var c1 = node.leftFirst;
    var c2 = c1 + 1u;
    let n1 = bvh[c1];
    let n2 = bvh[c2];
    var d1 = intersectAABB(ro, invD, n1.bmin, n1.bmax, hit.t);
    var d2 = intersectAABB(ro, invD, n2.bmin, n2.bmax, hit.t);
    if (d1 > d2) {
      let td = d1; d1 = d2; d2 = td;
      let tc = c1; c1 = c2; c2 = tc;
    }
    if (d1 == FAR) {
      if (sp == 0u) { break; }
      sp--;
      nodeIndex = stack[sp];
      continue;
    }
    nodeIndex = c1;
    if (d2 != FAR && sp < STACK_SIZE) {
      stack[sp] = c2;
      sp++;
    }
  }
  return hit;
}

/** True if anything blocks the segment [ro, ro + rd * tMax). */
fn traceOccluded(ro: vec3f, rd: vec3f, tMax: f32) -> bool {
  if (frame.numTris == 0u) { return false; }
  let invD = safeInverse(rd);
  var stack: array<u32, STACK_SIZE>;
  var sp = 0u;
  var nodeIndex = 0u;
  loop {
    let node = bvh[nodeIndex];
    if (node.count > 0u) {
      for (var i = node.leftFirst; i < node.leftFirst + node.count; i++) {
        if (intersectTriangle(ro, rd, triangles[i], tMax).x < tMax) { return true; }
      }
      if (sp == 0u) { break; }
      sp--;
      nodeIndex = stack[sp];
      continue;
    }
    let c1 = node.leftFirst;
    let c2 = c1 + 1u;
    let n1 = bvh[c1];
    let n2 = bvh[c2];
    let d1 = intersectAABB(ro, invD, n1.bmin, n1.bmax, tMax);
    let d2 = intersectAABB(ro, invD, n2.bmin, n2.bmax, tMax);
    if (d1 == FAR && d2 == FAR) {
      if (sp == 0u) { break; }
      sp--;
      nodeIndex = stack[sp];
      continue;
    }
    if (d1 == FAR) {
      nodeIndex = c2;
    } else {
      nodeIndex = c1;
      if (d2 != FAR && sp < STACK_SIZE) {
        stack[sp] = c2;
        sp++;
      }
    }
  }
  return false;
}
`;
