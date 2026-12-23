import { Environment } from './Environment.ts';
import { Material } from './Material.ts';
import type { Texture } from './Texture.ts';
import type { Mesh } from './Mesh.ts';
import { mat4 } from '../math/mat4.ts';
import { buildBVH, BVH_NODE_FLOATS } from '../accel/BVH.ts';

/** Floats per triangle in the GPU triangle buffer (7 x vec4f). */
export const TRIANGLE_FLOATS = 28;
/** Floats per entry in the GPU light buffer (u32 tri, f32 area, f32 cdf, f32 pmf). */
export const LIGHT_FLOATS = 4;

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

  /** Changes whenever geometry, transforms, visibility or material assignment change. */
  geometrySignature(): string {
    const ids = geometryIds;
    const parts: string[] = [];
    for (const m of this.meshes) {
      let id = ids.get(m.geometry);
      if (id === undefined) ids.set(m.geometry, (id = nextGeometryId++));
      let mid = materialIds.get(m.material);
      if (mid === undefined) materialIds.set(m.material, (mid = nextMaterialId++));
      parts.push(`${id}:${mid}:${m.visible ? 1 : 0}:${m.position}:${m.rotation}:${m.scale}:${m.transform ? m.transform.join(',') : ''}`);
    }
    return parts.join('|');
  }

  /** Bake all meshes to world space, build the BVH and light list. */
  compile(): CompiledScene {
    const t0 = performance.now();
    const materialList = this.collectMaterials();
    const materialIndex = new Map(materialList.map((m, i) => [m, i]));
    const textures = [...new Set(materialList.flatMap((m) => m.textures))];
    const textureLayers = new Map(textures.map((t, i) => [t, i]));

    let triCount = 0;
    for (const m of this.meshes) if (m.visible) triCount += m.geometry.triangleCount;

    // World-space triangles (unordered) + per-triangle bounds/centroids for the BVH.
    const raw = new Float32Array(triCount * TRIANGLE_FLOATS);
    const bounds = new Float32Array(triCount * 6);
    const centroids = new Float32Array(triCount * 3);
    let t = 0;
    const casterList: number[] = [];
    const sceneMin = [Infinity, Infinity, Infinity], sceneMax = [-Infinity, -Infinity, -Infinity];
    for (const mesh of this.meshes) {
      if (!mesh.visible) continue;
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

    const bvh = buildBVH(bounds, centroids, triCount);

    // Reorder triangles to match BVH leaf order.
    const triangles = new Float32Array(Math.max(1, triCount) * TRIANGLE_FLOATS);
    for (let i = 0; i < triCount; i++) {
      const src = bvh.order[i] * TRIANGLE_FLOATS;
      triangles.set(raw.subarray(src, src + TRIANGLE_FLOATS), i * TRIANGLE_FLOATS);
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
      bvhNodes: bvh.nodes.length ? bvh.nodes : new Float32Array(BVH_NODE_FLOATS),
      bvhNodeCount: bvh.nodeCount,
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
    };
  }
}

const geometryIds = new WeakMap<object, number>();
const materialIds = new WeakMap<object, number>();
let nextGeometryId = 1;
let nextMaterialId = 1;
