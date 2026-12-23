import { Geometry } from '../scene/Geometry.ts';
import { Material, type UVTransform } from '../scene/Material.ts';
import { Texture, srgbToLinear, type TextureWrap, type TextureColorSpace } from '../scene/Texture.ts';
import { Mesh } from '../scene/Mesh.ts';
import { Camera } from '../scene/Camera.ts';
import { mat4, type Mat4 } from '../math/mat4.ts';
import type { Vec3 } from '../math/vec3.ts';

/**
 * glTF 2.0 loader (.gltf with external or embedded buffers, and binary .glb).
 *
 * Supported: the scene's node hierarchy (TRS or matrix), mesh instancing,
 * triangle lists/strips/fans, any accessor layout (strides, normalised
 * integers, sparse; so KHR_mesh_quantization too), flat normals when a mesh
 * has none, perspective cameras, and the PBR metallic-roughness material with
 * KHR_materials_emissive_strength, _transmission, _ior and _dispersion.
 * Textures (browsers only): base colour, metallic-roughness, normal,
 * occlusion and emissive maps with their samplers' wrap modes, and
 * KHR_texture_transform (one transform per material). A transmission texture
 * is folded into the transmission factor as its average.
 *
 * Not yet: alpha blending/masking, a second UV set, punctual lights,
 * animation, skins, morph targets, and Draco/meshopt compression (files that
 * require them are rejected).
 */

/** Where to find files a .gltf refers to (buffers, images). */
export type GLTFResolver = (uri: string) => Promise<ArrayBuffer>;

export interface GLTFOptions {
  /**
   * Base URL for relative URIs in a .gltf. Defaults to the URL the file was
   * loaded from (with {@link loadGLTF}).
   */
  baseUrl?: string;
  /** Custom file lookup, e.g. for files dropped onto the page. Overrides `baseUrl`. */
  resolve?: GLTFResolver;
  /** Which scene to load (index). Default: the file's default scene, else the first. */
  scene?: number;
  /**
   * Load the materials' textures. Needs `createImageBitmap` and
   * `OffscreenCanvas` (browsers); elsewhere textures are skipped with a
   * warning. Default true.
   */
  textures?: boolean;
}

export interface GLTFCamera {
  name: string;
  /** Positioned and aimed like the glTF camera node; `target` is 1 unit ahead. */
  camera: Camera;
}

export interface GLTFResult {
  /** One Mesh per primitive per node instance, ready for `scene.add(...result.meshes)`. */
  meshes: Mesh[];
  /** Materials by glTF index (plus a default material at the end if a primitive had none). */
  materials: Material[];
  cameras: GLTFCamera[];
  /** World-space bounding box of all meshes. Empty files give min > max. */
  bounds: { min: Vec3; max: Vec3 };
  /** Things in the file that were skipped or approximated. */
  warnings: string[];
}

/** Extensions this loader understands. A file *requiring* anything else is rejected. */
const SUPPORTED_EXTENSIONS = new Set([
  'KHR_materials_emissive_strength',
  'KHR_materials_transmission',
  'KHR_materials_ior',
  'KHR_materials_dispersion',
  'KHR_mesh_quantization',
  'KHR_texture_transform',
]);

const GLB_MAGIC = 0x46546c67; // 'glTF'
const CHUNK_JSON = 0x4e4f534a;
const CHUNK_BIN = 0x004e4942;

const COMPONENTS: Record<string, number> = { SCALAR: 1, VEC2: 2, VEC3: 3, VEC4: 4, MAT2: 4, MAT3: 9, MAT4: 16 };
const COMPONENT_BYTES: Record<number, number> = { 5120: 1, 5121: 1, 5122: 2, 5123: 2, 5125: 4, 5126: 4 };

/** Fetch and parse a .gltf or .glb file. */
export async function loadGLTF(url: string, options: GLTFOptions = {}): Promise<GLTFResult> {
  const base = typeof location !== 'undefined' ? location.href : undefined;
  const absolute = new URL(url, base).href;
  const res = await fetch(absolute);
  if (!res.ok) throw new Error(`glTF: could not load ${url} (HTTP ${res.status})`);
  return parseGLTF(await res.arrayBuffer(), { baseUrl: absolute, ...options });
}

/**
 * Parse glTF data already in memory: the bytes of a .glb or .gltf, or the
 * parsed JSON of a .gltf.
 */
export async function parseGLTF(data: ArrayBuffer | object, options: GLTFOptions = {}): Promise<GLTFResult> {
  let json: GLTF;
  let bin: ArrayBuffer | null = null;
  // Not `instanceof`: buffers from another realm (an iframe, a test harness) fail that check.
  if (Object.prototype.toString.call(data) === '[object ArrayBuffer]') {
    const bytes = data as ArrayBuffer;
    const view = new DataView(bytes);
    if (bytes.byteLength >= 12 && view.getUint32(0, true) === GLB_MAGIC) {
      ({ json, bin } = splitGLB(bytes));
    } else {
      json = JSON.parse(new TextDecoder().decode(bytes));
    }
  } else {
    json = data as GLTF;
  }
  if (!json || typeof json !== 'object' || !json.asset) throw new Error('glTF: not a glTF file (no "asset" header)');
  return new GLTFParser(json, bin, options).parse();
}

function splitGLB(data: ArrayBuffer): { json: GLTF; bin: ArrayBuffer | null } {
  const view = new DataView(data);
  const version = view.getUint32(4, true);
  if (version !== 2) throw new Error(`glTF: unsupported GLB version ${version}`);
  const length = Math.min(view.getUint32(8, true), data.byteLength);
  let json: GLTF | null = null;
  let bin: ArrayBuffer | null = null;
  for (let o = 12; o + 8 <= length; ) {
    const size = view.getUint32(o, true);
    const type = view.getUint32(o + 4, true);
    const start = o + 8;
    if (type === CHUNK_JSON) json = JSON.parse(new TextDecoder().decode(new Uint8Array(data, start, size)));
    else if (type === CHUNK_BIN && !bin) bin = data.slice(start, start + size);
    o = start + size + ((4 - (size % 4)) % 4);
  }
  if (!json) throw new Error('glTF: GLB has no JSON chunk');
  return { json, bin };
}

class GLTFParser {
  private readonly json: GLTF;
  private readonly bin: ArrayBuffer | null;
  private readonly options: GLTFOptions;
  private readonly warnings: string[] = [];
  private readonly warned = new Set<string>();
  private readonly buffers = new Map<number, Promise<ArrayBuffer>>();
  private readonly images = new Map<number, Promise<ImageBitmap | null>>();
  private readonly textures = new Map<string, Promise<Texture | null>>();
  private readonly geometries = new Map<string, Geometry | null>();
  private materials: Material[] = [];
  private defaultMaterial: Material | null = null;

  constructor(json: GLTF, bin: ArrayBuffer | null, options: GLTFOptions) {
    this.json = json;
    this.bin = bin;
    this.options = options;
  }

  async parse(): Promise<GLTFResult> {
    const j = this.json;
    const major = parseInt(String(j.asset?.version ?? '2'), 10);
    if (major !== 2) throw new Error(`glTF: only version 2.x is supported (file is ${j.asset?.version})`);
    const unsupported = (j.extensionsRequired ?? []).filter((e) => !SUPPORTED_EXTENSIONS.has(e));
    if (unsupported.length) throw new Error(`glTF: file requires unsupported extensions: ${unsupported.join(', ')}`);
    for (const e of j.extensionsUsed ?? []) {
      if (!SUPPORTED_EXTENSIONS.has(e)) this.warn(`Extension ${e} is ignored`);
    }

    this.materials = await Promise.all((j.materials ?? []).map((m, i) => this.material(m, i)));

    // Nodes to visit: the chosen scene's roots, or every root node if the file has no scenes.
    const sceneIndex = this.options.scene ?? j.scene ?? 0;
    let roots: number[];
    if (j.scenes?.length) {
      const scene = j.scenes[sceneIndex];
      if (!scene) throw new Error(`glTF: scene ${sceneIndex} does not exist`);
      roots = scene.nodes ?? [];
    } else {
      const children = new Set((j.nodes ?? []).flatMap((n) => n.children ?? []));
      roots = (j.nodes ?? []).map((_, i) => i).filter((i) => !children.has(i));
    }

    const meshes: Mesh[] = [];
    const cameras: GLTFCamera[] = [];
    const visiting = new Set<number>();
    const visit = async (index: number, parent: Mat4) => {
      const node = j.nodes?.[index];
      if (!node) return this.warn(`Node ${index} does not exist`);
      if (visiting.has(index)) return this.warn(`Node ${index} is part of a cycle`);
      visiting.add(index);
      const world = mat4.multiply(parent, nodeMatrix(node));
      if (node.mesh !== undefined) meshes.push(...(await this.meshInstances(node.mesh, world, node.name)));
      if (node.camera !== undefined) {
        const cam = this.camera(node.camera, world, node.name);
        if (cam) cameras.push(cam);
      }
      if (node.skin !== undefined) this.warn('Skins are not supported: skinned meshes are shown in their bind pose');
      if (node.extensions?.KHR_lights_punctual) this.warn('Punctual lights (KHR_lights_punctual) are not supported yet');
      for (const c of node.children ?? []) await visit(c, world);
      visiting.delete(index);
    };
    for (const r of roots) await visit(r, mat4.identity());
    if (j.animations?.length) this.warn('Animations are not supported');

    const min: Vec3 = [Infinity, Infinity, Infinity];
    const max: Vec3 = [-Infinity, -Infinity, -Infinity];
    for (const m of meshes) {
      const M = m.matrix;
      const P = m.geometry.positions;
      for (let v = 0; v < P.length; v += 3) {
        const p = mat4.transformPoint(M, [P[v], P[v + 1], P[v + 2]]);
        for (let a = 0; a < 3; a++) {
          if (p[a] < min[a]) min[a] = p[a];
          if (p[a] > max[a]) max[a] = p[a];
        }
      }
    }
    const materials = this.defaultMaterial ? [...this.materials, this.defaultMaterial] : this.materials;
    return { meshes, materials, cameras, bounds: { min, max }, warnings: this.warnings };
  }

  private warn(message: string): void {
    if (this.warned.has(message)) return;
    this.warned.add(message);
    this.warnings.push(message);
  }

  // ---------------------------------------------------------------- meshes

  private async meshInstances(index: number, world: Mat4, nodeName?: string): Promise<Mesh[]> {
    const mesh = this.json.meshes?.[index];
    if (!mesh) {
      this.warn(`Mesh ${index} does not exist`);
      return [];
    }
    const out: Mesh[] = [];
    for (let p = 0; p < mesh.primitives.length; p++) {
      const prim = mesh.primitives[p];
      const geometry = await this.geometry(index, p, prim);
      if (!geometry) continue;
      const name = nodeName ?? mesh.name ?? `mesh ${index}`;
      const m = new Mesh(geometry, this.primitiveMaterial(prim), mesh.primitives.length > 1 ? `${name} [${p}]` : name);
      m.transform = world;
      out.push(m);
    }
    if (mesh.weights?.length || mesh.primitives.some((q) => q.targets?.length)) this.warn('Morph targets are not supported: meshes use their base shape');
    return out;
  }

  private primitiveMaterial(prim: GLTFPrimitive): Material {
    if (prim.material !== undefined && this.materials[prim.material]) return this.materials[prim.material];
    // The spec's default material: white, fully metallic, fully rough.
    return (this.defaultMaterial ??= new Material({ name: 'glTF default', baseColor: [1, 1, 1], metallic: 1, roughness: 1 }));
  }

  /** Geometry for one primitive, shared between all nodes that instance its mesh. */
  private async geometry(meshIndex: number, primIndex: number, prim: GLTFPrimitive): Promise<Geometry | null> {
    const key = `${meshIndex}/${primIndex}`;
    if (this.geometries.has(key)) return this.geometries.get(key)!;
    const g = await this.buildGeometry(prim);
    this.geometries.set(key, g);
    return g;
  }

  private async buildGeometry(prim: GLTFPrimitive): Promise<Geometry | null> {
    const mode = prim.mode ?? 4;
    if (mode < 4 || mode > 6) {
      this.warn('Points and lines are not rendered (only triangle primitives)');
      return null;
    }
    if (prim.extensions?.KHR_draco_mesh_compression) {
      this.warn('Draco-compressed primitives are skipped');
      return null;
    }
    if (prim.attributes.POSITION === undefined) return null;
    const positions = await this.accessor(prim.attributes.POSITION);
    const vertexCount = positions.length / 3;
    let indices: Uint32Array;
    if (prim.indices !== undefined) {
      const raw = await this.accessor(prim.indices, true);
      indices = raw instanceof Uint32Array ? raw : Uint32Array.from(raw);
    } else {
      indices = new Uint32Array(vertexCount);
      for (let i = 0; i < vertexCount; i++) indices[i] = i;
    }
    indices = triangulate(indices, mode);
    // Drop triangles that reference missing vertices rather than failing the whole file.
    let bad = false;
    for (let i = 0; i < indices.length; i++) if (indices[i] >= vertexCount) { bad = true; break; }
    if (bad) {
      this.warn('Some triangles reference vertices that do not exist and were dropped');
      const keep: number[] = [];
      for (let t = 0; t < indices.length; t += 3) {
        if (indices[t] < vertexCount && indices[t + 1] < vertexCount && indices[t + 2] < vertexCount) keep.push(indices[t], indices[t + 1], indices[t + 2]);
      }
      indices = Uint32Array.from(keep);
    }
    if (indices.length === 0) return null;
    const uvs = prim.attributes.TEXCOORD_0 !== undefined ? f32(await this.accessor(prim.attributes.TEXCOORD_0)) : null;
    if (uvs && uvs.length !== vertexCount * 2) throw new Error('glTF: TEXCOORD_0 and POSITION counts differ');

    if (prim.attributes.NORMAL !== undefined) {
      const normals = await this.accessor(prim.attributes.NORMAL);
      return new Geometry(f32(positions), indices, f32(normals), uvs);
    }
    // No normals: the spec asks for flat shading, so every triangle gets its own vertices.
    const flatPos = new Float32Array(indices.length * 3);
    for (let i = 0; i < indices.length; i++) flatPos.set(positions.subarray(indices[i] * 3, indices[i] * 3 + 3), i * 3);
    let flatUV: Float32Array | null = null;
    if (uvs) {
      flatUV = new Float32Array(indices.length * 2);
      for (let i = 0; i < indices.length; i++) flatUV.set(uvs.subarray(indices[i] * 2, indices[i] * 2 + 2), i * 2);
    }
    const flatIdx = new Uint32Array(indices.length);
    for (let i = 0; i < flatIdx.length; i++) flatIdx[i] = i;
    return new Geometry(flatPos, flatIdx, undefined, flatUV);
  }

  /**
   * Read an accessor into a flat array: Float32Array (normalised integers
   * become 0–1 / -1–1), or Uint32Array when `asIndices` is set.
   */
  private async accessor(index: number, asIndices = false): Promise<Float32Array | Uint32Array> {
    const acc = this.json.accessors?.[index];
    if (!acc) throw new Error(`glTF: accessor ${index} does not exist`);
    const n = COMPONENTS[acc.type];
    const bytes = COMPONENT_BYTES[acc.componentType];
    if (!n || !bytes) throw new Error(`glTF: accessor ${index} has an unknown type`);
    const out = asIndices ? new Uint32Array(acc.count * n) : new Float32Array(acc.count * n);
    const normalize = !asIndices && !!acc.normalized;

    if (acc.bufferView !== undefined) {
      const { view, stride } = await this.bufferView(acc.bufferView);
      readElements(view, acc.byteOffset ?? 0, stride || n * bytes, acc.count, n, acc.componentType, normalize, out, null);
    }
    if (acc.sparse) {
      const s = acc.sparse;
      const iv = await this.bufferView(s.indices.bufferView);
      const where = new Uint32Array(s.count);
      readElements(iv.view, s.indices.byteOffset ?? 0, COMPONENT_BYTES[s.indices.componentType], s.count, 1, s.indices.componentType, false, where, null);
      const vv = await this.bufferView(s.values.bufferView);
      readElements(vv.view, s.values.byteOffset ?? 0, n * bytes, s.count, n, acc.componentType, normalize, out, where);
    }
    return out;
  }

  private async bufferView(index: number): Promise<{ view: DataView; stride: number }> {
    const bv = this.json.bufferViews?.[index];
    if (!bv) throw new Error(`glTF: bufferView ${index} does not exist`);
    if (bv.extensions?.EXT_meshopt_compression) throw new Error('glTF: meshopt-compressed buffers are not supported');
    const buffer = await this.buffer(bv.buffer);
    const offset = bv.byteOffset ?? 0;
    if (offset + bv.byteLength > buffer.byteLength) throw new Error(`glTF: bufferView ${index} runs past the end of its buffer`);
    return { view: new DataView(buffer, offset, bv.byteLength), stride: bv.byteStride ?? 0 };
  }

  private buffer(index: number): Promise<ArrayBuffer> {
    let p = this.buffers.get(index);
    if (!p) {
      const b = this.json.buffers?.[index];
      if (!b) throw new Error(`glTF: buffer ${index} does not exist`);
      if (b.uri === undefined) {
        if (index !== 0 || !this.bin) throw new Error(`glTF: buffer ${index} has no data`);
        p = Promise.resolve(this.bin);
      } else {
        p = this.fetchUri(b.uri);
      }
      this.buffers.set(index, p);
    }
    return p;
  }

  private async fetchUri(uri: string): Promise<ArrayBuffer> {
    if (uri.startsWith('data:')) return decodeDataUri(uri);
    if (this.options.resolve) return this.options.resolve(decodeURIComponent(uri));
    if (!this.options.baseUrl) throw new Error(`glTF: cannot load "${uri}" without a baseUrl or resolve option`);
    const res = await fetch(new URL(uri, this.options.baseUrl).href);
    if (!res.ok) throw new Error(`glTF: could not load ${uri} (HTTP ${res.status})`);
    return res.arrayBuffer();
  }

  // ------------------------------------------------------------- materials

  private async material(m: GLTFMaterial, index: number): Promise<Material> {
    const pbr = m.pbrMetallicRoughness ?? {};
    const ext = m.extensions ?? {};
    const bc = pbr.baseColorFactor ?? [1, 1, 1, 1];
    const emissive = m.emissiveFactor ?? [0, 0, 0];
    let transmission = ext.KHR_materials_transmission?.transmissionFactor ?? 0;

    const infos = {
      baseColor: pbr.baseColorTexture, metallicRoughness: pbr.metallicRoughnessTexture,
      normal: m.normalTexture, occlusion: m.occlusionTexture, emission: m.emissiveTexture,
    };
    const tex = (info: GLTFTextureInfo | undefined, space: TextureColorSpace) => (info ? this.texture(info, space) : Promise.resolve(null));
    const trInfo = ext.KHR_materials_transmission?.transmissionTexture;
    const [baseColorMap, metallicRoughnessMap, normalMap, occlusionMap, emissionMap, transmissionMap] = await Promise.all([
      tex(infos.baseColor, 'srgb'), tex(infos.metallicRoughness, 'linear'), tex(infos.normal, 'linear'),
      tex(infos.occlusion, 'linear'), tex(infos.emission, 'srgb'), tex(trInfo, 'linear'),
    ]);
    // Transmission is not textured per pixel: use the texture's average.
    if (transmissionMap) transmission *= transmissionMap.average[0];

    // One texture transform per material: the first map's.
    const used = Object.values(infos).filter((i): i is GLTFTextureInfo => i !== undefined);
    const transforms = used.map((i) => JSON.stringify(i.extensions?.KHR_texture_transform ?? null));
    if (new Set(transforms).size > 1) this.warn('Textures of one material with different KHR_texture_transforms: the first is used for all');
    const tt = used[0]?.extensions?.KHR_texture_transform;
    const uvTransform: UVTransform | null = tt ? { offset: tt.offset as [number, number], rotation: tt.rotation, scale: tt.scale as [number, number] } : null;
    if (used.some((i) => (i.extensions?.KHR_texture_transform?.texCoord ?? i.texCoord ?? 0) !== 0)) {
      this.warn('Second UV sets (TEXCOORD_1) are not supported: TEXCOORD_0 is used');
    }

    const alphaMode = m.alphaMode ?? 'OPAQUE';
    if (alphaMode !== 'OPAQUE' && (bc[3] < 1 || baseColorMap)) this.warn(`Alpha ${alphaMode.toLowerCase()} is not supported: such materials render opaque`);

    return new Material({
      name: m.name ?? `material ${index}`,
      baseColor: [bc[0], bc[1], bc[2]],
      metallic: pbr.metallicFactor ?? 1,
      roughness: pbr.roughnessFactor ?? 1,
      transmission,
      ior: ext.KHR_materials_ior?.ior ?? 1.5,
      dispersion: ext.KHR_materials_dispersion?.dispersion ?? 0,
      emission: [emissive[0], emissive[1], emissive[2]],
      emissionStrength: ext.KHR_materials_emissive_strength?.emissiveStrength ?? 1,
      baseColorMap,
      metallicRoughnessMap,
      normalMap,
      normalScale: m.normalTexture?.scale ?? 1,
      occlusionMap,
      occlusionStrength: m.occlusionTexture?.strength ?? 1,
      emissionMap,
      uvTransform,
    });
  }

  /** A glTF texture as a Texture (shared between materials), or null if it cannot be loaded here. */
  private texture(info: GLTFTextureInfo, colorSpace: TextureColorSpace): Promise<Texture | null> {
    if (this.options.textures === false) return Promise.resolve(null);
    const key = `${info.index}:${colorSpace}`;
    let p = this.textures.get(key);
    if (!p) {
      p = (async () => {
        const def = this.json.textures?.[info.index];
        if (def?.source === undefined) return null;
        const bitmap = await this.image(def.source);
        if (!bitmap) return null;
        const sampler = def.sampler !== undefined ? this.json.samplers?.[def.sampler] : undefined;
        const img = this.json.images?.[def.source];
        return new Texture(bitmap, {
          name: img?.name ?? img?.uri ?? `texture ${info.index}`,
          colorSpace,
          wrapS: WRAP_MODES[sampler?.wrapS ?? 10497] ?? 'repeat',
          wrapT: WRAP_MODES[sampler?.wrapT ?? 10497] ?? 'repeat',
          average: averageBitmap(bitmap, colorSpace),
        });
      })();
      this.textures.set(key, p);
    }
    return p;
  }

  /** Decoded image (shared by all textures that use it), or null if it cannot be decoded here. */
  private image(imageIndex: number): Promise<ImageBitmap | null> {
    let p = this.images.get(imageIndex);
    if (!p) {
      p = this.decodeImage(imageIndex).catch(() => {
        this.warn('Some textures could not be decoded');
        return null;
      });
      this.images.set(imageIndex, p);
    }
    return p;
  }

  private async decodeImage(imageIndex: number): Promise<ImageBitmap | null> {
    if (typeof createImageBitmap === 'undefined' || typeof OffscreenCanvas === 'undefined') {
      this.warn('Textures are ignored outside the browser');
      return null;
    }
    const img = this.json.images?.[imageIndex];
    if (!img) return null;
    let bytes: ArrayBuffer;
    if (img.bufferView !== undefined) {
      const { view } = await this.bufferView(img.bufferView);
      bytes = view.buffer.slice(view.byteOffset, view.byteOffset + view.byteLength) as ArrayBuffer;
    } else if (img.uri !== undefined) {
      bytes = await this.fetchUri(img.uri);
    } else {
      return null;
    }
    // No colour management or premultiplication: normal and roughness maps are data.
    return createImageBitmap(new Blob([bytes], img.mimeType ? { type: img.mimeType } : {}), {
      colorSpaceConversion: 'none', premultiplyAlpha: 'none',
    });
  }

  // --------------------------------------------------------------- cameras

  private camera(index: number, world: Mat4, nodeName?: string): GLTFCamera | null {
    const c = this.json.cameras?.[index];
    if (!c) return null;
    if (c.type !== 'perspective' || !c.perspective) {
      this.warn('Orthographic cameras are not supported');
      return null;
    }
    // glTF cameras look down their local -Z with +Y up.
    const position = mat4.transformPoint(world, [0, 0, 0]);
    const ahead = mat4.transformPoint(world, [0, 0, -1]);
    const upPoint = mat4.transformPoint(world, [0, 1, 0]);
    const forward = normalize([ahead[0] - position[0], ahead[1] - position[1], ahead[2] - position[2]]);
    const up = normalize([upPoint[0] - position[0], upPoint[1] - position[1], upPoint[2] - position[2]]);
    const camera = new Camera({
      position,
      target: [position[0] + forward[0], position[1] + forward[1], position[2] + forward[2]],
      up,
      fov: (c.perspective.yfov * 180) / Math.PI,
    });
    return { name: c.name ?? nodeName ?? `camera ${index}`, camera };
  }
}

// ------------------------------------------------------------------ helpers

const WRAP_MODES: Record<number, TextureWrap> = { 10497: 'repeat', 33071: 'clamp', 33648: 'mirror' };

/** Mean colour of an image (linear light for sRGB images), from a 32×32 downsample. */
function averageBitmap(bitmap: ImageBitmap, space: TextureColorSpace): Vec3 {
  const W = Math.max(1, Math.min(32, bitmap.width)), H = Math.max(1, Math.min(32, bitmap.height));
  const canvas = new OffscreenCanvas(W, H);
  const ctx = canvas.getContext('2d', { willReadFrequently: true }) as OffscreenCanvasRenderingContext2D | null;
  if (!ctx) return [1, 1, 1];
  ctx.drawImage(bitmap, 0, 0, W, H);
  const d = ctx.getImageData(0, 0, W, H).data;
  const sum = [0, 0, 0];
  for (let i = 0; i < d.length; i += 4) {
    for (let c = 0; c < 3; c++) sum[c] += space === 'srgb' ? srgbToLinear(d[i + c] / 255) : d[i + c] / 255;
  }
  const k = 1 / (W * H);
  return [sum[0] * k, sum[1] * k, sum[2] * k];
}

function readElements(
  view: DataView, offset: number, stride: number, count: number, n: number,
  componentType: number, normalize: boolean, out: Float32Array | Uint32Array, where: Uint32Array | null,
): void {
  const bytes = COMPONENT_BYTES[componentType];
  const last = offset + (count - 1) * stride + n * bytes;
  if (count > 0 && last > view.byteLength) throw new Error('glTF: accessor runs past the end of its bufferView');
  for (let i = 0; i < count; i++) {
    const base = offset + i * stride;
    const dst = (where ? where[i] : i) * n;
    if (dst + n > out.length) continue;
    for (let c = 0; c < n; c++) {
      const o = base + c * bytes;
      let v: number;
      switch (componentType) {
        case 5126: v = view.getFloat32(o, true); break;
        case 5125: v = view.getUint32(o, true); break;
        case 5123: v = view.getUint16(o, true); if (normalize) v /= 65535; break;
        case 5122: v = view.getInt16(o, true); if (normalize) v = Math.max(v / 32767, -1); break;
        case 5121: v = view.getUint8(o); if (normalize) v /= 255; break;
        default: v = view.getInt8(o); if (normalize) v = Math.max(v / 127, -1); break;
      }
      out[dst + c] = v;
    }
  }
}

/** Triangle strips and fans to a plain triangle list. */
function triangulate(idx: Uint32Array, mode: number): Uint32Array {
  if (mode === 4) return idx.length % 3 ? idx.slice(0, idx.length - (idx.length % 3)) : idx;
  const out: number[] = [];
  for (let i = 2; i < idx.length; i++) {
    if (mode === 5) {
      // Keep a consistent winding: every other triangle is flipped.
      if (i % 2 === 0) out.push(idx[i - 2], idx[i - 1], idx[i]);
      else out.push(idx[i - 1], idx[i - 2], idx[i]);
    } else {
      out.push(idx[0], idx[i - 1], idx[i]);
    }
  }
  return Uint32Array.from(out);
}

/** A node's local matrix: `matrix`, else T * R * S. */
function nodeMatrix(node: GLTFNode): Mat4 {
  if (node.matrix) return Float32Array.from(node.matrix);
  const [tx, ty, tz] = node.translation ?? [0, 0, 0];
  const [x, y, z, w] = node.rotation ?? [0, 0, 0, 1];
  const [sx, sy, sz] = node.scale ?? [1, 1, 1];
  const m = new Float32Array(16);
  m[0] = (1 - 2 * (y * y + z * z)) * sx;
  m[1] = 2 * (x * y + z * w) * sx;
  m[2] = 2 * (x * z - y * w) * sx;
  m[4] = 2 * (x * y - z * w) * sy;
  m[5] = (1 - 2 * (x * x + z * z)) * sy;
  m[6] = 2 * (y * z + x * w) * sy;
  m[8] = 2 * (x * z + y * w) * sz;
  m[9] = 2 * (y * z - x * w) * sz;
  m[10] = (1 - 2 * (x * x + y * y)) * sz;
  m[12] = tx; m[13] = ty; m[14] = tz; m[15] = 1;
  return m;
}

function decodeDataUri(uri: string): ArrayBuffer {
  const comma = uri.indexOf(',');
  const meta = uri.slice(5, comma);
  const payload = uri.slice(comma + 1);
  if (meta.endsWith(';base64')) {
    const s = atob(payload);
    const b = new Uint8Array(s.length);
    for (let i = 0; i < s.length; i++) b[i] = s.charCodeAt(i);
    return b.buffer;
  }
  return new TextEncoder().encode(decodeURIComponent(payload)).buffer as ArrayBuffer;
}

function f32(a: Float32Array | Uint32Array): Float32Array {
  return a instanceof Float32Array ? a : Float32Array.from(a);
}


function normalize(v: Vec3): Vec3 {
  const l = Math.hypot(v[0], v[1], v[2]) || 1;
  return [v[0] / l, v[1] / l, v[2] / l];
}

// ------------------------------------------------- glTF JSON (the parts used)

interface GLTF {
  asset?: { version?: string };
  extensionsUsed?: string[];
  extensionsRequired?: string[];
  scene?: number;
  scenes?: { nodes?: number[]; name?: string }[];
  nodes?: GLTFNode[];
  meshes?: { name?: string; primitives: GLTFPrimitive[]; weights?: number[] }[];
  accessors?: GLTFAccessor[];
  bufferViews?: { buffer: number; byteOffset?: number; byteLength: number; byteStride?: number; extensions?: Record<string, unknown> }[];
  buffers?: { uri?: string; byteLength: number }[];
  materials?: GLTFMaterial[];
  textures?: { source?: number; sampler?: number }[];
  samplers?: { wrapS?: number; wrapT?: number }[];
  images?: { uri?: string; bufferView?: number; mimeType?: string; name?: string }[];
  cameras?: { type: string; name?: string; perspective?: { yfov: number; aspectRatio?: number; znear?: number; zfar?: number } }[];
  animations?: unknown[];
}

interface GLTFNode {
  name?: string;
  children?: number[];
  mesh?: number;
  camera?: number;
  skin?: number;
  matrix?: number[];
  translation?: number[];
  rotation?: number[];
  scale?: number[];
  extensions?: Record<string, unknown>;
}

interface GLTFPrimitive {
  attributes: Record<string, number>;
  indices?: number;
  material?: number;
  mode?: number;
  targets?: unknown[];
  extensions?: Record<string, unknown>;
}

interface GLTFAccessor {
  bufferView?: number;
  byteOffset?: number;
  componentType: number;
  normalized?: boolean;
  count: number;
  type: string;
  sparse?: {
    count: number;
    indices: { bufferView: number; byteOffset?: number; componentType: number };
    values: { bufferView: number; byteOffset?: number };
  };
}

interface GLTFTextureInfo {
  index: number;
  texCoord?: number;
  scale?: number;
  strength?: number;
  extensions?: { KHR_texture_transform?: { offset?: number[]; rotation?: number; scale?: number[]; texCoord?: number } };
}

interface GLTFMaterial {
  name?: string;
  pbrMetallicRoughness?: {
    baseColorFactor?: number[];
    baseColorTexture?: GLTFTextureInfo;
    metallicFactor?: number;
    roughnessFactor?: number;
    metallicRoughnessTexture?: GLTFTextureInfo;
  };
  normalTexture?: GLTFTextureInfo;
  occlusionTexture?: GLTFTextureInfo;
  emissiveTexture?: GLTFTextureInfo;
  emissiveFactor?: number[];
  alphaMode?: string;
  extensions?: {
    KHR_materials_emissive_strength?: { emissiveStrength?: number };
    KHR_materials_transmission?: { transmissionFactor?: number; transmissionTexture?: GLTFTextureInfo };
    KHR_materials_ior?: { ior?: number };
    KHR_materials_dispersion?: { dispersion?: number };
  };
}
