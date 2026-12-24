import { INSTANCE_NODES } from '../scene/Scene.ts';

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

/**
 * Dynamic instance (scene/Scene.ts INSTANCE_NODES): world box, where its
 * object-space BVH and its world-space triangles start, world→object rows,
 * and current→previous-frame world rows (motion vectors).
 */
struct Instance {
  bmin: vec3f, nodeBase: u32,
  bmax: vec3f, triBase: u32,
  w2o0: vec4f, w2o1: vec4f, w2o2: vec4f,
  c2p0: vec4f, c2p1: vec4f, c2p2: vec4f,
  triCount: u32,
}

fn nodeRow0(n: BVHNode) -> vec4f { return vec4f(n.bmin, bitcast<f32>(n.leftFirst)); }
fn nodeRow1(n: BVHNode) -> vec4f { return vec4f(n.bmax, bitcast<f32>(n.count)); }

fn loadInstance(i: u32) -> Instance {
  let b = frame.instanceBase + i * ${INSTANCE_NODES}u;
  let n0 = bvh[b];
  let n1 = bvh[b + 1u];
  let n2 = bvh[b + 2u];
  let n3 = bvh[b + 3u];
  var inst: Instance;
  inst.bmin = n0.bmin; inst.nodeBase = n0.leftFirst;
  inst.bmax = n0.bmax; inst.triBase = n0.count;
  inst.w2o0 = nodeRow0(n1); inst.w2o1 = nodeRow1(n1);
  inst.w2o2 = nodeRow0(n2); inst.c2p0 = nodeRow1(n2);
  inst.c2p1 = nodeRow0(n3); inst.c2p2 = nodeRow1(n3);
  inst.triCount = bvh[b + 4u].leftFirst;
  return inst;
}

fn rowsPoint(r0: vec4f, r1: vec4f, r2: vec4f, p: vec3f) -> vec3f {
  return vec3f(dot(r0.xyz, p) + r0.w, dot(r1.xyz, p) + r1.w, dot(r2.xyz, p) + r2.w);
}

fn rowsVector(r0: vec4f, r1: vec4f, r2: vec4f, v: vec3f) -> vec3f {
  return vec3f(dot(r0.xyz, v), dot(r1.xyz, v), dot(r2.xyz, v));
}

/**
 * Where world point p (on triangle 'tri') was last frame: moved by its
 * dynamic instance's motion, unchanged on static geometry.
 */
fn previousPosition(tri: u32, p: vec3f) -> vec3f {
  if (tri < frame.numStaticTris) { return p; }
  for (var i = 0u; i < frame.numInstances; i++) {
    let inst = loadInstance(i);
    if (tri >= inst.triBase && tri < inst.triBase + inst.triCount) {
      return rowsPoint(inst.c2p0, inst.c2p1, inst.c2p2, p);
    }
  }
  return p;
}

/**
 * Closest hit in one BVH. Boxes are tested with (bro, brd), the ray in the
 * BVH's own space (world for the static BVH, object space for an instance;
 * the direction is not renormalised, so t means the same in both), and
 * triangles with the world ray against the world-space triangle buffer.
 * Child indices are relative to nodeBase, leaf triangles to triBase.
 */
fn traverseClosest(nodeBase: u32, triBase: u32, bro: vec3f, brd: vec3f, ro: vec3f, rd: vec3f, hit: ptr<function, Hit>) {
  let invD = safeInverse(brd);
  var stack: array<u32, STACK_SIZE>;
  var sp = 0u;
  var nodeIndex = nodeBase;
  loop {
    let node = bvh[nodeIndex];
    if (node.count > 0u) {
      for (var i = triBase + node.leftFirst; i < triBase + node.leftFirst + node.count; i++) {
        let r = intersectTriangle(ro, rd, triangles[i], (*hit).t);
        if (r.x < (*hit).t) {
          (*hit).t = r.x;
          (*hit).u = r.y;
          (*hit).v = r.z;
          (*hit).tri = i;
        }
      }
      if (sp == 0u) { break; }
      sp--;
      nodeIndex = stack[sp];
      continue;
    }
    var c1 = nodeBase + node.leftFirst;
    var c2 = c1 + 1u;
    let n1 = bvh[c1];
    let n2 = bvh[c2];
    var d1 = intersectAABB(bro, invD, n1.bmin, n1.bmax, (*hit).t);
    var d2 = intersectAABB(bro, invD, n2.bmin, n2.bmax, (*hit).t);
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
}

/** True if anything in one BVH blocks [ro, ro + rd * tMax) (spaces as in traverseClosest). */
fn traverseOccluded(nodeBase: u32, triBase: u32, bro: vec3f, brd: vec3f, ro: vec3f, rd: vec3f, tMax: f32) -> bool {
  let invD = safeInverse(brd);
  var stack: array<u32, STACK_SIZE>;
  var sp = 0u;
  var nodeIndex = nodeBase;
  loop {
    let node = bvh[nodeIndex];
    if (node.count > 0u) {
      for (var i = triBase + node.leftFirst; i < triBase + node.leftFirst + node.count; i++) {
        if (intersectTriangle(ro, rd, triangles[i], tMax).x < tMax) { return true; }
      }
      if (sp == 0u) { break; }
      sp--;
      nodeIndex = stack[sp];
      continue;
    }
    let c1 = nodeBase + node.leftFirst;
    let c2 = c1 + 1u;
    let n1 = bvh[c1];
    let n2 = bvh[c2];
    let d1 = intersectAABB(bro, invD, n1.bmin, n1.bmax, tMax);
    let d2 = intersectAABB(bro, invD, n2.bmin, n2.bmax, tMax);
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

fn traceClosest(ro: vec3f, rd: vec3f, tMax: f32) -> Hit {
  var hit: Hit;
  hit.t = tMax;
  hit.tri = NO_HIT;
  if (frame.numStaticTris > 0u) { traverseClosest(0u, 0u, ro, rd, ro, rd, &hit); }
  if (frame.numInstances > 0u) {
    // Dynamic meshes, one by one (fine for tens of them; many would want a top-level BVH).
    let invD = safeInverse(rd);
    for (var i = 0u; i < frame.numInstances; i++) {
      let inst = loadInstance(i);
      if (intersectAABB(ro, invD, inst.bmin, inst.bmax, hit.t) == FAR) { continue; }
      let oro = rowsPoint(inst.w2o0, inst.w2o1, inst.w2o2, ro);
      let ord = rowsVector(inst.w2o0, inst.w2o1, inst.w2o2, rd);
      traverseClosest(inst.nodeBase, inst.triBase, oro, ord, ro, rd, &hit);
    }
  }
  return hit;
}

/** True if anything blocks the segment [ro, ro + rd * tMax). */
fn traceOccluded(ro: vec3f, rd: vec3f, tMax: f32) -> bool {
  if (frame.numStaticTris > 0u && traverseOccluded(0u, 0u, ro, rd, ro, rd, tMax)) { return true; }
  if (frame.numInstances > 0u) {
    let invD = safeInverse(rd);
    for (var i = 0u; i < frame.numInstances; i++) {
      let inst = loadInstance(i);
      if (intersectAABB(ro, invD, inst.bmin, inst.bmax, tMax) == FAR) { continue; }
      let oro = rowsPoint(inst.w2o0, inst.w2o1, inst.w2o2, ro);
      let ord = rowsVector(inst.w2o0, inst.w2o1, inst.w2o2, rd);
      if (traverseOccluded(inst.nodeBase, inst.triBase, oro, ord, ro, rd, tMax)) { return true; }
    }
  }
  return false;
}
`;
