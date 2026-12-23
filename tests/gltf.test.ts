// glTF loader tests: files are built in memory, so no assets are needed.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { parseGLTF, mat4, Scene } from '../packages/helios/src/index.ts';

/** Minimal glTF writer: one binary buffer, output as .glb or as .gltf JSON with a data: URI. */
class Builder {
  json: any = { asset: { version: '2.0' }, buffers: [{ byteLength: 0 }], bufferViews: [], accessors: [] };
  private parts: Uint8Array[] = [];
  private length = 0;

  view(bytes: Uint8Array, byteStride?: number): number {
    const pad = (4 - (this.length % 4)) % 4;
    if (pad) this.push(new Uint8Array(pad));
    this.json.bufferViews.push({ buffer: 0, byteOffset: this.length, byteLength: bytes.byteLength, ...(byteStride ? { byteStride } : {}) });
    this.push(bytes);
    return this.json.bufferViews.length - 1;
  }

  accessor(data: ArrayBufferView & { length: number }, type: string, componentType: number, extra: object = {}): number {
    const bytes = new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
    const n = { SCALAR: 1, VEC2: 2, VEC3: 3, VEC4: 4 }[type]!;
    this.json.accessors.push({ bufferView: this.view(bytes.slice()), componentType, count: data.length / n, type, ...extra });
    return this.json.accessors.length - 1;
  }

  private push(b: Uint8Array): void {
    this.parts.push(b);
    this.length += b.byteLength;
  }

  private bin(): Uint8Array {
    const out = new Uint8Array(Math.ceil(this.length / 4) * 4);
    let o = 0;
    for (const p of this.parts) { out.set(p, o); o += p.byteLength; }
    this.json.buffers[0].byteLength = this.length;
    return out;
  }

  glb(): ArrayBuffer {
    const bin = this.bin();
    let text = JSON.stringify(this.json);
    while (text.length % 4) text += ' ';
    const js = new TextEncoder().encode(text);
    const total = 12 + 8 + js.byteLength + 8 + bin.byteLength;
    const out = new ArrayBuffer(total);
    const v = new DataView(out);
    v.setUint32(0, 0x46546c67, true); v.setUint32(4, 2, true); v.setUint32(8, total, true);
    v.setUint32(12, js.byteLength, true); v.setUint32(16, 0x4e4f534a, true);
    new Uint8Array(out, 20, js.byteLength).set(js);
    const b = 20 + js.byteLength;
    v.setUint32(b, bin.byteLength, true); v.setUint32(b + 4, 0x004e4942, true);
    new Uint8Array(out, b + 8).set(bin);
    return out;
  }

  gltfWithDataUri(): object {
    const bin = this.bin();
    this.json.buffers[0].uri = 'data:application/octet-stream;base64,' + Buffer.from(bin).toString('base64');
    return this.json;
  }
}

const FLOAT = 5126, U16 = 5123, U8 = 5121, I16 = 5122;
const near = (a: ArrayLike<number>, b: ArrayLike<number>, eps = 1e-5) =>
  assert.ok(a.length === b.length && Array.from(a).every((x, i) => Math.abs(x - b[i]) < eps), `${Array.from(a)} ≈ ${Array.from(b)}`);

/** A unit quad in the XY plane (two triangles), with normals. */
function quad(b: Builder, material?: number): number {
  const pos = b.accessor(new Float32Array([0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0]), 'VEC3', FLOAT, { min: [0, 0, 0], max: [1, 1, 0] });
  const nrm = b.accessor(new Float32Array([0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1]), 'VEC3', FLOAT);
  const idx = b.accessor(new Uint16Array([0, 1, 2, 0, 2, 3]), 'SCALAR', U16);
  b.json.meshes ??= [];
  b.json.meshes.push({ name: 'quad', primitives: [{ attributes: { POSITION: pos, NORMAL: nrm }, indices: idx, ...(material !== undefined ? { material } : {}) }] });
  return b.json.meshes.length - 1;
}

test('glTF: node hierarchy with TRS, quaternions and matrices places instanced meshes', async () => {
  const b = new Builder();
  const m = quad(b);
  const s = Math.SQRT1_2;
  b.json.nodes = [
    { name: 'parent', translation: [10, 0, 0], rotation: [0, s, 0, s], children: [1, 2] }, // 90° about +Y
    { name: 'a', mesh: m, translation: [1, 0, 0] },
    { name: 'b', mesh: m, matrix: [2, 0, 0, 0, 0, 2, 0, 0, 0, 0, 2, 0, 0, 5, 0, 1] },
  ];
  b.json.scenes = [{ nodes: [0] }];
  b.json.scene = 0;
  const r = await parseGLTF(b.glb());
  assert.equal(r.meshes.length, 2);
  assert.equal(r.meshes[0].geometry, r.meshes[1].geometry, 'instances share geometry');
  // a: rotate (1,0,0) by 90° about Y -> (0,0,-1), then +10 in X.
  near(mat4.transformPoint(r.meshes[0].matrix, [0, 0, 0]), [10, 0, -1]);
  // b: scale 2, +5 in Y, rotated, +10 X: local (1,0,0) -> (2,5,0) -> (0,5,-2) -> (10,5,-2).
  near(mat4.transformPoint(r.meshes[1].matrix, [1, 0, 0]), [10, 5, -2]);
  // The mesh's own position still moves it on top of the file's transform.
  r.meshes[0].position = [0, 3, 0];
  near(mat4.transformPoint(r.meshes[0].matrix, [0, 0, 0]), [10, 3, -1]);
  assert.ok(r.bounds.min[0] <= 10 && r.bounds.max[1] >= 7, 'bounds cover all instances');
  // It compiles into a scene.
  const scene = new Scene().add(...r.meshes);
  assert.equal(scene.compile().triangleCount, 4);
});

test('glTF: .gltf JSON with a data: URI buffer, default material and flat normals', async () => {
  const b = new Builder();
  const pos = b.accessor(new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1]), 'VEC3', FLOAT);
  const idx = b.accessor(new Uint8Array([0, 1, 2, 0, 3, 1]), 'SCALAR', U8);
  b.json.meshes = [{ primitives: [{ attributes: { POSITION: pos }, indices: idx }] }];
  b.json.nodes = [{ mesh: 0 }];
  const r = await parseGLTF(b.gltfWithDataUri());
  const g = r.meshes[0].geometry;
  assert.equal(g.triangleCount, 2);
  assert.equal(g.vertexCount, 6, 'no NORMAL: un-indexed for flat shading');
  near(g.normals.subarray(0, 9), [0, 0, 1, 0, 0, 1, 0, 0, 1]);
  near(g.normals.subarray(9, 18), [0, 1, 0, 0, 1, 0, 0, 1, 0]); // (0,3,1) winds counter-clockwise seen from +Y
  const mat = r.meshes[0].material;
  assert.deepEqual([mat.baseColor, mat.metallic, mat.roughness], [[1, 1, 1], 1, 1], 'spec default material');
});

test('glTF: strided, normalised and sparse accessors; strips and fans', async () => {
  const b = new Builder();
  // Strided POSITION: normalised int16 xyz plus 2 bytes of padding per vertex (stride 8).
  const stride = 8;
  const buf = new ArrayBuffer(4 * stride);
  const dv = new DataView(buf);
  [[0, 0, 0], [32767, 0, 0], [0, 32767, 0], [32767, 32767, 0]].forEach((p, i) => p.forEach((c, k) => dv.setInt16(i * stride + k * 2, c, true)));
  const view = b.view(new Uint8Array(buf), stride);
  b.json.accessors.push({ bufferView: view, byteOffset: 0, componentType: I16, normalized: true, count: 4, type: 'VEC3' });
  const pos = b.json.accessors.length - 1;
  // Sparse: replace vertex 3 with (2, 2, 0) on top of the normalised data.
  const sIdx = b.view(new Uint8Array(new Uint16Array([3]).buffer));
  const sVal = b.view(new Uint8Array(new Float32Array([2, 2, 0]).buffer));
  b.json.accessors.push({
    bufferView: b.view(new Uint8Array(new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0, 1, 1, 0]).buffer)),
    componentType: FLOAT, count: 4, type: 'VEC3',
    sparse: { count: 1, indices: { bufferView: sIdx, componentType: U16 }, values: { bufferView: sVal } },
  });
  const sparsePos = b.json.accessors.length - 1;
  b.json.meshes = [
    { primitives: [{ attributes: { POSITION: pos }, mode: 5 }] },       // strip of 4 = 2 triangles
    { primitives: [{ attributes: { POSITION: sparsePos }, mode: 6 }] }, // fan of 4 = 2 triangles
  ];
  b.json.nodes = [{ mesh: 0 }, { mesh: 1 }];
  const r = await parseGLTF(b.glb());
  const strip = r.meshes[0].geometry;
  assert.equal(strip.triangleCount, 2);
  // Normalised int16: 32767 -> 1. Flat normals of both strip triangles face +Z (consistent winding).
  near(strip.positions.subarray(3, 6), [1, 0, 0], 1e-4);
  for (let v = 0; v < strip.vertexCount; v++) assert.ok(strip.normals[v * 3 + 2] > 0.99, 'strip winding is consistent');
  const fan = r.meshes[1].geometry;
  assert.equal(fan.triangleCount, 2);
  assert.ok(Array.from(fan.positions).includes(2), 'sparse value applied');
});

test('glTF: PBR materials and extensions map onto Material', async () => {
  const b = new Builder();
  b.json.materials = [
    { name: 'glass', pbrMetallicRoughness: { baseColorFactor: [0.9, 1, 0.9, 1], metallicFactor: 0, roughnessFactor: 0.05 },
      extensions: { KHR_materials_transmission: { transmissionFactor: 1 }, KHR_materials_ior: { ior: 1.7 }, KHR_materials_dispersion: { dispersion: 0.4 } } },
    { name: 'lamp', emissiveFactor: [1, 0.5, 0.25], extensions: { KHR_materials_emissive_strength: { emissiveStrength: 20 } } },
  ];
  b.json.extensionsUsed = ['KHR_materials_transmission', 'KHR_materials_ior', 'KHR_materials_dispersion', 'KHR_materials_emissive_strength', 'EXT_unknown_thing'];
  const m0 = quad(b, 0), m1 = quad(b, 1);
  b.json.nodes = [{ mesh: m0 }, { mesh: m1 }];
  const r = await parseGLTF(b.glb());
  const [glass, lamp] = [r.meshes[0].material, r.meshes[1].material];
  assert.equal(glass.name, 'glass');
  assert.deepEqual([glass.metallic, glass.roughness, glass.transmission, glass.ior, glass.dispersion], [0, 0.05, 1, 1.7, 0.4]);
  near(glass.baseColor, [0.9, 1, 0.9]);
  assert.ok(lamp.isEmissive);
  assert.equal(lamp.emissionStrength, 20);
  assert.ok(r.warnings.some((w) => w.includes('EXT_unknown_thing')), 'unknown optional extensions are reported');
  assert.equal(r.materials.length, 2);
});

test('glTF: cameras, required extensions and bad input', async () => {
  const b = new Builder();
  b.json.cameras = [{ type: 'perspective', perspective: { yfov: Math.PI / 4, znear: 0.1 } }];
  const s = Math.SQRT1_2;
  b.json.nodes = [{ camera: 0, translation: [0, 1, 5], rotation: [0, s, 0, s] }]; // turned to look down -X
  const r = await parseGLTF(b.glb());
  const cam = r.cameras[0].camera;
  near(cam.position, [0, 1, 5]);
  near(cam.target, [-1, 1, 5]);
  assert.ok(Math.abs(cam.fov - 45) < 1e-9);

  const d = new Builder();
  d.json.extensionsRequired = ['KHR_draco_mesh_compression'];
  await assert.rejects(parseGLTF(d.glb()), /KHR_draco_mesh_compression/);
  await assert.rejects(parseGLTF({ asset: { version: '1.0' } }), /version 2/);
  await assert.rejects(parseGLTF({ scenes: [] }), /not a glTF file/);
  await assert.rejects(parseGLTF(new TextEncoder().encode('{}').buffer), /not a glTF file/);
  const e = new Builder();
  e.json.accessors.push({ bufferView: e.view(new Uint8Array(8)), componentType: FLOAT, count: 4, type: 'VEC3' });
  e.json.meshes = [{ primitives: [{ attributes: { POSITION: 0 } }] }];
  e.json.nodes = [{ mesh: 0 }];
  await assert.rejects(parseGLTF(e.glb()), /past the end/);
});
