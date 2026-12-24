import { Environment } from './Environment.ts';
import { Material } from './Material.ts';
import type { Texture } from './Texture.ts';
import type { Mesh } from './Mesh.ts';
import type { Geometry } from './Geometry.ts';
import { mat4, type Mat4 } from '../math/mat4.ts';
import { buildBVH, BVH_NODE_FLOATS } from '../accel/BVH.ts';

/** Floats per triangle in the GPU triangle buffer (7 x vec4f). */
export const TRIANGLE_FLOATS = 28;
/** Floats per entry in the GPU light buffer (u32 tri, f32 area, f32 cdf, f32 pmf). */
export const LIGHT_FLOATS = 4;
/**
 * BVH-node slots (8 floats each) per dynamic instance record, stored after
 * the nodes in the BVH buffer (see shaders/bvh.wgsl.ts):
 *   0: world bounds min, node base (u32) | world bounds max, triangle base (u32)
 *   1: world→object rows 0, 1    2: world→object row 2, current→previous world row 0
 *   3: current→previous rows 1, 2    4: triangle count (u32), unused
 */
export const INSTANCE_NODES = 5;

/** A dynamic mesh in a compiled scene: its triangles and BVH sit in their own blocks. */
export interface DynamicInstance {
  mesh: Mesh;
  /** First triangle (in the triangle buffer) and how many. */
  triBase: number;
  triCount: number;
  /** First node of its geometry's BVH (object space) in the BVH buffer. */
  nodeBase: number;
  /** Object-to-world matrix its triangles were last baked with. */
  matrix: Mat4;
  /** Index of its bounding sphere in `casters` (glass), or -1. */
  caster: number;
}

/** Flattened, BVH-ordered scene data ready to upload to the GPU. */
export interface CompiledScene {
  triangles: Float32Array<ArrayBuffer>;
  triangleCount: number;
  bvhNodes: Float32Array<ArrayBuffer>;
  bvhNodeCount: number;
  bvhDepth: number;
  materials: Float32Array<ArrayBuffer>;
  materialList: Material[];
  /** Textures used by the materials; a texture's index here is its texture-array layer. */
  textures: Texture[];
  textureLayers: Map<Texture, number>;
  lights: Float32Array<ArrayBuffer>;
  lightCount: number;
  /** Σ luminance(Le) · area · π over emissive triangles (total emitted power, luminance units). */
  lightPower: number;
  /** vec4 per entry: [0] = (scene centre, scene radius), [1..] = bounding spheres of transmissive meshes. */
  casters: Float32Array<ArrayBuffer>;
  casterCount: number;
  buildTimeMs: number;
  /** Triangles of static meshes (the first block; the static BVH indexes them). */
  staticTriangleCount: number;
  /** Dynamic meshes, and where their records start in `bvhNodes` (in nodes). */
  instances: DynamicInstance[];
  instanceBase: number;
  /** Box around everything (static and dynamic, as last baked): min xyz, max xyz. */
  bounds: Float32Array;
}

/** What {@link Scene.update} changed, for uploading just that. */
export interface SceneUpdate {
  /** Some dynamic mesh moved since the last update or compile. */
  moved: boolean;
  /** Triangle ranges [first, count] rewritten. */
  triangleRanges: [number, number][];
}

/** Max transmissive meshes the caustic light tracer aims sun photons at. */
export const MAX_CASTERS = 64;

export class Scene {
  readonly meshes: Mesh[] = [];
  environment: Environment = new Environment();

  add(...meshes: Mesh[]): this {
    this.meshes.push(...meshes);
    return this;
  }

  remove(mesh: Mesh): this {
    const i = this.meshes.indexOf(mesh);
    if (i >= 0) this.meshes.splice(i, 1);
    return this;
  }

  clear(): this {
    this.meshes.length = 0;
    return this;
  }

  /** Unique materials in first-use order. */
  collectMaterials(): Material[] {
    const list: Material[] = [];
    const seen = new Set<Material>();
    for (const m of this.meshes) {
      if (!m.visible || seen.has(m.material)) continue;
      seen.add(m.material);
      list.push(m.material);
    }
    if (list.length === 0) list.push(new Material());
    return list;
  }

  /**
   * Changes whenever the scene must be rebuilt: geometry, visibility,
   * material assignment, which meshes are dynamic, or a static mesh's
   * transform. A static mesh whose transform changes after its first
   * signature becomes dynamic (one rebuild, then it moves cheaply).
   */
  geometrySignature(): string {
    const ids = geometryIds;
    const parts: string[] = [];
    for (const m of this.meshes) {
      let id = ids.get(m.geometry);
      if (id === undefined) ids.set(m.geometry, (id = nextGeometryId++));
      let mid = materialIds.get(m.material);
      if (mid === undefined) materialIds.set(m.material, (mid = nextMaterialId++));
      const placement = `${m.position}:${m.rotation}:${m.scale}:${m.transform ? m.transform.join(',') : ''}`;
      if (!m.dynamic) {
        const before = lastPlacement.get(m);
        if (before !== undefined && before !== placement) m.dynamic = true;
        lastPlacement.set(m, placement);
      }
      parts.push(`${id}:${mid}:${m.visible ? 1 : 0}:${m.dynamic ? 'd' : placement}`);
    }
    return parts.join('|');
  }

  /**
   * Move the dynamic meshes of a compiled scene to their current transforms:
   * rebake their triangles, instance records and glass bounding spheres in
   * place. Cheap (no BVH build). Returns what changed.
   */
  update(compiled: CompiledScene): SceneUpdate {
    const result: SceneUpdate = { moved: false, triangleRanges: [] };
    const nodes = compiled.bvhNodes;
    const bounds = compiled.bounds;
    bounds.set(compiled.bvhNodes.subarray(0, 3), 0);
    bounds.set(compiled.bvhNodes.subarray(4, 7), 3);
    if (compiled.staticTriangleCount === 0) bounds.set([Infinity, Infinity, Infinity, -Infinity, -Infinity, -Infinity]);
    compiled.instances.forEach((inst, i) => {
      const M = inst.mesh.matrix;
      const moved = !arraysEqual(M, inst.matrix);
      // Current world -> where that point was when last rendered (identity if it stayed).
      const toPrevious = moved ? mat4.multiply(inst.matrix, mat4.invertAffine(M)) : mat4.identity();
      if (moved) {
        const box = bakeInstance(compiled.triangles, inst, M);
        if (inst.caster >= 0) compiled.casters.set(box.sphere, inst.caster * 4);
        inst.matrix = M;
        result.moved = true;
        result.triangleRanges.push([inst.triBase, inst.triCount]);
      }
      writeInstanceRecord(nodes, compiled.instanceBase + i * INSTANCE_NODES, inst, compiled.triangles, toPrevious);
      const o = (compiled.instanceBase + i * INSTANCE_NODES) * BVH_NODE_FLOATS;
      for (let a = 0; a < 3; a++) {
        bounds[a] = Math.min(bounds[a], nodes[o + a]);
        bounds[3 + a] = Math.max(bounds[3 + a], nodes[o + 4 + a]);
      }
    });
    return result;
  }

  /** Bake all meshes to world space, build the BVH and light list. */
  compile(): CompiledScene {
    const t0 = performance.now();
    const materialList = this.collectMaterials();
    const materialIndex = new Map(materialList.map((m, i) => [m, i]));
    const textures = [...new Set(materialList.flatMap((m) => m.textures))];
    const textureLayers = new Map(textures.map((t, i) => [t, i]));

    const visible = this.meshes.filter((m) => m.visible && m.geometry.triangleCount > 0);
    const staticMeshes = visible.filter((m) => !m.dynamic);
    const dynamicMeshes = visible.filter((m) => m.dynamic);
    let triCount = 0;
    for (const m of staticMeshes) triCount += m.geometry.triangleCount;
    const staticCount = triCount;

    // World-space triangles (unordered) + per-triangle bounds/centroids for the BVH.
    const raw = new Float32Array(triCount * TRIANGLE_FLOATS);
    const bounds = new Float32Array(triCount * 6);
    const centroids = new Float32Array(triCount * 3);
    let t = 0;
    const casterList: number[] = [];
    const sceneMin = [Infinity, Infinity, Infinity], sceneMax = [-Infinity, -Infinity, -Infinity];
    for (const mesh of staticMeshes) {
      const g = mesh.geometry;
      const M = mesh.matrix;
      const N = mat4.normalMatrix(M);
      const mi = materialIndex.get(mesh.material)!;
      const P = g.positions, Nn = g.normals, I = g.indices, UV = g.uvs;
      // Pre-transform vertices once per mesh.
      const wp = new Float32Array(P.length);
      const wn = new Float32Array(P.length);
      for (let v = 0; v < P.length; v += 3) {
        wp.set(mat4.transformPoint(M, [P[v], P[v + 1], P[v + 2]]), v);
        wn.set(mat4.transformNormal(N, [Nn[v], Nn[v + 1], Nn[v + 2]]), v);
      }
      const mn = [Infinity, Infinity, Infinity], mx = [-Infinity, -Infinity, -Infinity];
      for (let v = 0; v < wp.length; v += 3) {
        for (let a = 0; a < 3; a++) {
          mn[a] = Math.min(mn[a], wp[v + a]);
          mx[a] = Math.max(mx[a], wp[v + a]);
        }
      }
      for (let a = 0; a < 3; a++) {
        sceneMin[a] = Math.min(sceneMin[a], mn[a]);
        sceneMax[a] = Math.max(sceneMax[a], mx[a]);
      }
      const mt = mesh.material;
      if (mt.transmission * (1 - mt.metallic) > 0 && casterList.length / 4 < MAX_CASTERS && wp.length) {
        const c = [(mn[0] + mx[0]) / 2, (mn[1] + mx[1]) / 2, (mn[2] + mx[2]) / 2];
        let r2 = 0;
        for (let v = 0; v < wp.length; v += 3) {
          r2 = Math.max(r2, (wp[v] - c[0]) ** 2 + (wp[v + 1] - c[1]) ** 2 + (wp[v + 2] - c[2]) ** 2);
        }
        casterList.push(c[0], c[1], c[2], Math.sqrt(r2) * 1.001);
      }
      for (let k = 0; k < I.length; k += 3, t++) {
        const o = t * TRIANGLE_FLOATS;
        for (let c = 0; c < 3; c++) {
          const vi = I[k + c] * 3;
          raw[o + c * 4] = wp[vi];
          raw[o + c * 4 + 1] = wp[vi + 1];
          raw[o + c * 4 + 2] = wp[vi + 2];
          raw[o + 12 + c * 4] = wn[vi];
          raw[o + 12 + c * 4 + 1] = wn[vi + 1];
          raw[o + 12 + c * 4 + 2] = wn[vi + 2];
        }
        raw[o + 3] = mi; // material index lives in v0.w
        if (UV) {
          // uv0, uv1 in the last vec4; uv2 in v1.w / v2.w.
          const a = I[k] * 2, b = I[k + 1] * 2, c = I[k + 2] * 2;
          raw[o + 24] = UV[a]; raw[o + 25] = UV[a + 1];
          raw[o + 26] = UV[b]; raw[o + 27] = UV[b + 1];
          raw[o + 7] = UV[c]; raw[o + 11] = UV[c + 1];
        }
        const b = t * 6;
        for (let a = 0; a < 3; a++) {
          const x0 = raw[o + a], x1 = raw[o + 4 + a], x2 = raw[o + 8 + a];
          bounds[b + a] = Math.min(x0, x1, x2);
          bounds[b + 3 + a] = Math.max(x0, x1, x2);
          centroids[t * 3 + a] = (x0 + x1 + x2) / 3;
        }
      }
    }

    const bvh = buildBVH(bounds, centroids, staticCount);
    const staticNodes = staticCount > 0 ? bvh.nodeCount : 1;

    // Dynamic meshes: one object-space BVH per geometry (built once, cached),
    // triangles in its leaf order after the static ones, and an instance record each.
    const blasBase = new Map<Geometry, number>();
    let nodeTotal = staticNodes;
    for (const m of dynamicMeshes) {
      if (blasBase.has(m.geometry)) continue;
      blasBase.set(m.geometry, nodeTotal);
      nodeTotal += objectBVH(m.geometry).nodeCount;
    }
    for (const m of dynamicMeshes) triCount += m.geometry.triangleCount;
    const instanceBase = nodeTotal;
    nodeTotal += dynamicMeshes.length * INSTANCE_NODES;
    const nodes = new Float32Array(Math.max(1, nodeTotal) * BVH_NODE_FLOATS);
    if (staticCount > 0) nodes.set(bvh.nodes.subarray(0, bvh.nodeCount * BVH_NODE_FLOATS));
    for (const [g, base] of blasBase) {
      const b = objectBVH(g);
      nodes.set(b.nodes.subarray(0, b.nodeCount * BVH_NODE_FLOATS), base * BVH_NODE_FLOATS);
    }

    // Reorder triangles to match BVH leaf order.
    const triangles = new Float32Array(Math.max(1, triCount) * TRIANGLE_FLOATS);
    for (let i = 0; i < staticCount; i++) {
      const src = bvh.order[i] * TRIANGLE_FLOATS;
      triangles.set(raw.subarray(src, src + TRIANGLE_FLOATS), i * TRIANGLE_FLOATS);
    }
    const instances: DynamicInstance[] = [];
    let next = staticCount;
    for (const mesh of dynamicMeshes) {
      const inst: DynamicInstance = {
        mesh, triBase: next, triCount: mesh.geometry.triangleCount, nodeBase: blasBase.get(mesh.geometry)!,
        matrix: mesh.matrix, caster: -1,
      };
      next += inst.triCount;
      const box = bakeInstance(triangles, inst, inst.matrix, materialIndex.get(mesh.material)!);
      for (let a = 0; a < 3; a++) {
        sceneMin[a] = Math.min(sceneMin[a], box.min[a]);
        sceneMax[a] = Math.max(sceneMax[a], box.max[a]);
      }
      const mt = mesh.material;
      if (mt.transmission * (1 - mt.metallic) > 0 && casterList.length / 4 < MAX_CASTERS) {
        inst.caster = casterList.length / 4 + 1;
        casterList.push(...box.sphere);
      }
      writeInstanceRecord(nodes, instanceBase + instances.length * INSTANCE_NODES, inst, triangles, mat4.identity());
      instances.push(inst);
    }

    // Emissive triangles, sampled proportionally to power (area * luminance).
    const lightTris: number[] = [];
    const lightArea: number[] = [];
    const lightPower: number[] = [];
    for (let i = 0; i < triCount; i++) {
      const o = i * TRIANGLE_FLOATS;
      const mat = materialList[triangles[o + 3]];
      if (!mat.isEmissive) continue;
      const e1 = [triangles[o + 4] - triangles[o], triangles[o + 5] - triangles[o + 1], triangles[o + 6] - triangles[o + 2]];
      const e2 = [triangles[o + 8] - triangles[o], triangles[o + 9] - triangles[o + 1], triangles[o + 10] - triangles[o + 2]];
      const cx = e1[1] * e2[2] - e1[2] * e2[1], cy = e1[2] * e2[0] - e1[0] * e2[2], cz = e1[0] * e2[1] - e1[1] * e2[0];
      const a = 0.5 * Math.hypot(cx, cy, cz);
      if (a <= 0) continue;
      const e = mat.averageEmission;
      const lum = 0.2126 * e[0] + 0.7152 * e[1] + 0.0722 * e[2];
      if (lum <= 0) continue;
      lightTris.push(i);
      lightArea.push(a);
      lightPower.push(a * lum);
    }
    const lightCount = lightTris.length;
    const lights = new Float32Array(Math.max(1, lightCount) * LIGHT_FLOATS);
    const lightsU = new Uint32Array(lights.buffer);
    const total = lightPower.reduce((s, p) => s + p, 0) || 1;
    let cdf = 0;
    for (let i = 0; i < lightCount; i++) {
      const pmf = lightPower[i] / total;
      cdf += pmf;
      lightsU[i * LIGHT_FLOATS] = lightTris[i];
      lights[i * LIGHT_FLOATS + 1] = lightArea[i];
      lights[i * LIGHT_FLOATS + 2] = i === lightCount - 1 ? 1 : cdf;
      lights[i * LIGHT_FLOATS + 3] = pmf;
      // Light-selection pdf per unit area, stored in n0.w for MIS on BSDF-sampled hits.
      triangles[lightTris[i] * TRIANGLE_FLOATS + 15] = pmf / lightArea[i];
    }

    const hasGeometry = sceneMin[0] <= sceneMax[0];
    const centre = hasGeometry ? sceneMin.map((m, a) => (m + sceneMax[a]) / 2) : [0, 0, 0];
    const radius = hasGeometry ? Math.hypot(sceneMax[0] - sceneMin[0], sceneMax[1] - sceneMin[1], sceneMax[2] - sceneMin[2]) / 2 : 1;
    const casters = new Float32Array(4 + casterList.length);
    casters.set([centre[0], centre[1], centre[2], Math.max(radius, 1e-3)], 0);
    casters.set(casterList, 4);

    const materials = new Float32Array(materialList.length * Material.GPU_FLOATS);
    const layerOf = (t: Texture) => textureLayers.get(t) ?? -1;
    materialList.forEach((m, i) => m.writeGPU(materials, i * Material.GPU_FLOATS, layerOf));

    return {
      triangles,
      triangleCount: triCount,
      bvhNodes: nodes,
      bvhNodeCount: nodeTotal,
      bvhDepth: bvh.depth,
      materials,
      materialList,
      textures,
      textureLayers,
      lights,
      lightCount,
      lightPower: lightPower.reduce((a, p) => a + p, 0) * Math.PI,
      casters,
      casterCount: casterList.length / 4,
      buildTimeMs: performance.now() - t0,
      staticTriangleCount: staticCount,
      instances,
      instanceBase,
      bounds: new Float32Array(hasGeometry ? [...sceneMin, ...sceneMax] : [0, 0, 0, 0, 0, 0]),
    };
  }
}

const geometryIds = new WeakMap<object, number>();
/** Last transform seen for each static mesh (to notice one starting to move). */
const lastPlacement = new WeakMap<Mesh, string>();

function arraysEqual(a: ArrayLike<number>, b: ArrayLike<number>): boolean {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return false;
  return true;
}

interface ObjectBVH { nodes: Float32Array; nodeCount: number; order: Uint32Array }
const objectBVHs = new WeakMap<Geometry, ObjectBVH>();

/** BVH over a geometry's own (object-space) triangles, built once per geometry. */
function objectBVH(g: Geometry): ObjectBVH {
  let b = objectBVHs.get(g);
  if (b) return b;
  const n = g.triangleCount, P = g.positions, I = g.indices;
  const bounds = new Float32Array(n * 6), centroids = new Float32Array(n * 3);
  for (let t = 0; t < n; t++) {
    for (let a = 0; a < 3; a++) {
      const x0 = P[I[t * 3] * 3 + a], x1 = P[I[t * 3 + 1] * 3 + a], x2 = P[I[t * 3 + 2] * 3 + a];
      bounds[t * 6 + a] = Math.min(x0, x1, x2);
      bounds[t * 6 + 3 + a] = Math.max(x0, x1, x2);
      centroids[t * 3 + a] = (x0 + x1 + x2) / 3;
    }
  }
  const bvh = buildBVH(bounds, centroids, n);
  b = { nodes: bvh.nodes, nodeCount: bvh.nodeCount, order: bvh.order };
  objectBVHs.set(g, b);
  return b;
}

/**
 * Write a dynamic mesh's triangles in world space (object BVH leaf order),
 * keeping each triangle's light pdf (n0.w). `material` is given on the first
 * bake. Returns its world box and bounding sphere.
 */
function bakeInstance(dst: Float32Array, inst: DynamicInstance, M: Mat4, material?: number): { min: number[]; max: number[]; sphere: number[] } {
  const g = inst.mesh.geometry;
  const N = mat4.normalMatrix(M);
  const P = g.positions, Nn = g.normals, I = g.indices, UV = g.uvs;
  const order = objectBVH(g).order;
  const wp = new Float32Array(P.length), wn = new Float32Array(P.length);
  const mn = [Infinity, Infinity, Infinity], mx = [-Infinity, -Infinity, -Infinity];
  for (let v = 0; v < P.length; v += 3) {
    const p = mat4.transformPoint(M, [P[v], P[v + 1], P[v + 2]]);
    wp.set(p, v);
    wn.set(mat4.transformNormal(N, [Nn[v], Nn[v + 1], Nn[v + 2]]), v);
    for (let a = 0; a < 3; a++) { mn[a] = Math.min(mn[a], p[a]); mx[a] = Math.max(mx[a], p[a]); }
  }
  for (let i = 0; i < inst.triCount; i++) {
    const k = order[i] * 3;
    const o = (inst.triBase + i) * TRIANGLE_FLOATS;
    for (let c = 0; c < 3; c++) {
      const vi = I[k + c] * 3;
      dst[o + c * 4] = wp[vi]; dst[o + c * 4 + 1] = wp[vi + 1]; dst[o + c * 4 + 2] = wp[vi + 2];
      dst[o + 12 + c * 4] = wn[vi]; dst[o + 12 + c * 4 + 1] = wn[vi + 1]; dst[o + 12 + c * 4 + 2] = wn[vi + 2];
    }
    if (material !== undefined) {
      dst[o + 3] = material;
      dst[o + 15] = 0;
      if (UV) {
        const a = I[k] * 2, b = I[k + 1] * 2, c = I[k + 2] * 2;
        dst[o + 24] = UV[a]; dst[o + 25] = UV[a + 1];
        dst[o + 26] = UV[b]; dst[o + 27] = UV[b + 1];
        dst[o + 7] = UV[c]; dst[o + 11] = UV[c + 1];
      }
    }
  }
  const c = [(mn[0] + mx[0]) / 2, (mn[1] + mx[1]) / 2, (mn[2] + mx[2]) / 2];
  let r2 = 0;
  for (let v = 0; v < wp.length; v += 3) r2 = Math.max(r2, (wp[v] - c[0]) ** 2 + (wp[v + 1] - c[1]) ** 2 + (wp[v + 2] - c[2]) ** 2);
  return { min: mn, max: mx, sphere: [c[0], c[1], c[2], Math.sqrt(r2) * 1.001] };
}

/** Instance record (see INSTANCE_NODES) at node index `at`. */
function writeInstanceRecord(nodes: Float32Array, at: number, inst: DynamicInstance, triangles: Float32Array, toPrevious: Mat4): void {
  const o = at * BVH_NODE_FLOATS;
  const u = new Uint32Array(nodes.buffer, nodes.byteOffset, nodes.length);
  // World box from the baked triangles.
  const mn = [Infinity, Infinity, Infinity], mx = [-Infinity, -Infinity, -Infinity];
  for (let i = 0; i < inst.triCount; i++) {
    const t = (inst.triBase + i) * TRIANGLE_FLOATS;
    for (let c = 0; c < 3; c++) for (let a = 0; a < 3; a++) {
      const x = triangles[t + c * 4 + a];
      if (x < mn[a]) mn[a] = x;
      if (x > mx[a]) mx[a] = x;
    }
  }
  nodes[o] = mn[0]; nodes[o + 1] = mn[1]; nodes[o + 2] = mn[2]; u[o + 3] = inst.nodeBase;
  nodes[o + 4] = mx[0]; nodes[o + 5] = mx[1]; nodes[o + 6] = mx[2]; u[o + 7] = inst.triBase;
  const rows = (m: Mat4) => [0, 1, 2].map((r) => [m[r], m[4 + r], m[8 + r], m[12 + r]]);
  const w2o = rows(mat4.invertAffine(inst.matrix)), c2p = rows(toPrevious);
  nodes.set([...w2o[0], ...w2o[1]], o + 8);
  nodes.set([...w2o[2], ...c2p[0]], o + 16);
  nodes.set([...c2p[1], ...c2p[2]], o + 24);
  u[o + 35] = inst.triCount; // slot 4 leftFirst
}
const materialIds = new WeakMap<object, number>();
let nextGeometryId = 1;
let nextMaterialId = 1;
