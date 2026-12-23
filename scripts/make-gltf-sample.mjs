// Writes examples/gltf/sample.glb: a small scene that exercises the glTF
// loader (node hierarchy, quaternions, instancing, PBR + transmission,
// dispersion and emissive-strength extensions, a camera, and a procedural
// brick floor with base colour, normal and occlusion/roughness textures).
// Run with
//   node scripts/make-gltf-sample.mjs
import { writeFileSync, mkdirSync } from 'node:fs';
import { deflateSync } from 'node:zlib';
import { dirname } from 'node:path';
import { fileURLToPath } from 'node:url';

const parts = [];
let length = 0;
const json = {
  asset: { version: '2.0', generator: 'Helios make-gltf-sample' },
  extensionsUsed: ['KHR_materials_transmission', 'KHR_materials_ior', 'KHR_materials_dispersion', 'KHR_materials_emissive_strength'],
  buffers: [{ byteLength: 0 }], bufferViews: [], accessors: [], meshes: [], materials: [], nodes: [], cameras: [],
  images: [], textures: [], samplers: [{ wrapS: 10497, wrapT: 10497 }],
  scenes: [{ name: 'Sample', nodes: [] }], scene: 0,
};

function view(typed, target) {
  const pad = (4 - (length % 4)) % 4;
  if (pad) { parts.push(new Uint8Array(pad)); length += pad; }
  const bytes = new Uint8Array(typed.buffer, typed.byteOffset, typed.byteLength);
  json.bufferViews.push({ buffer: 0, byteOffset: length, byteLength: bytes.byteLength, target });
  parts.push(bytes.slice()); length += bytes.byteLength;
  return json.bufferViews.length - 1;
}

function accessor(typed, type, componentType, target, minmax = false) {
  const n = { SCALAR: 1, VEC2: 2, VEC3: 3 }[type];
  const a = { bufferView: view(typed, target), componentType, count: typed.length / n, type };
  if (minmax) {
    a.min = [Infinity, Infinity, Infinity]; a.max = [-Infinity, -Infinity, -Infinity];
    for (let i = 0; i < typed.length; i += 3) for (let k = 0; k < 3; k++) {
      a.min[k] = Math.min(a.min[k], typed[i + k]); a.max[k] = Math.max(a.max[k], typed[i + k]);
    }
  }
  json.accessors.push(a);
  return json.accessors.length - 1;
}

function mesh(name, { positions, normals, indices, uvs }, material) {
  const attributes = {
    POSITION: accessor(new Float32Array(positions), 'VEC3', 5126, 34962, true),
    NORMAL: accessor(new Float32Array(normals), 'VEC3', 5126, 34962),
  };
  if (uvs) attributes.TEXCOORD_0 = accessor(new Float32Array(uvs), 'VEC2', 5126, 34962);
  const big = positions.length / 3 > 65535;
  const idx = accessor(big ? new Uint32Array(indices) : new Uint16Array(indices), 'SCALAR', big ? 5125 : 5123, 34963);
  json.meshes.push({ name, primitives: [{ attributes, indices: idx, material }] });
  return json.meshes.length - 1;
}

// ---- PNG textures ----

const CRC = new Int32Array(256).map((_, n) => {
  let c = n;
  for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
  return c;
});
function crc32(bytes) {
  let c = -1;
  for (const b of bytes) c = CRC[(c ^ b) & 255] ^ (c >>> 8);
  return (c ^ -1) >>> 0;
}
/** RGB8 pixels (rows top to bottom) as a PNG file. */
function png(w, h, rgb) {
  const raw = new Uint8Array((w * 3 + 1) * h);
  for (let y = 0; y < h; y++) raw.set(rgb.subarray(y * w * 3, (y + 1) * w * 3), y * (w * 3 + 1) + 1);
  const chunk = (type, data) => {
    const out = new Uint8Array(12 + data.length), dv = new DataView(out.buffer);
    dv.setUint32(0, data.length);
    out.set(new TextEncoder().encode(type), 4);
    out.set(data, 8);
    dv.setUint32(8 + data.length, crc32(out.subarray(4, 8 + data.length)));
    return out;
  };
  const ihdr = new Uint8Array(13), dv = new DataView(ihdr.buffer);
  dv.setUint32(0, w); dv.setUint32(4, h); ihdr.set([8, 2, 0, 0, 0], 8);
  const parts = [new Uint8Array([137, 80, 78, 71, 13, 10, 26, 10]), chunk('IHDR', ihdr), chunk('IDAT', deflateSync(raw, { level: 9 })), chunk('IEND', new Uint8Array(0))];
  const out = new Uint8Array(parts.reduce((n, p) => n + p.length, 0));
  let o = 0;
  for (const p of parts) { out.set(p, o); o += p.length; }
  return out;
}
function texture(name, pngBytes) {
  json.images.push({ name, mimeType: 'image/png', bufferView: view(pngBytes) });
  json.textures.push({ source: json.images.length - 1, sampler: 0 });
  return json.textures.length - 1;
}

/** Running-bond bricks, 4 courses per texture: base colour, normal and ORM (occlusion, roughness, metal) maps. */
function bricks(S) {
  let seed = 7;
  const rnd = () => ((seed = (seed * 1103515245 + 12345) & 0x7fffffff) / 0x7fffffff);
  const noise = new Float32Array(S * S).map(() => rnd());
  // Smooth the noise a little (a few box blurs, wrapping).
  for (let pass = 0; pass < 2; pass++) {
    const src = noise.slice();
    for (let y = 0; y < S; y++) for (let x = 0; x < S; x++) {
      let s = 0;
      for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) s += src[((y + dy + S) % S) * S + (x + dx + S) % S];
      noise[y * S + x] = s / 9;
    }
  }
  const rows = 4, cols = 2, mortar = 0.035, bevel = 0.05;
  const tint = Array.from({ length: rows * cols * 2 }, () => 0.75 + 0.5 * rnd());
  const height = new Float32Array(S * S), base = new Uint8Array(S * S * 3), orm = new Uint8Array(S * S * 3);
  for (let y = 0; y < S; y++) for (let x = 0; x < S; x++) {
    const v = y / S * rows, row = Math.floor(v);
    const u = (x / S * cols + (row % 2) * 0.5) % cols, col = Math.floor(u);
    // Distance to the brick's edge, in brick heights.
    const edge = Math.min(v - row, row + 1 - v, (u - col) * (rows / cols), (col + 1 - u) * (rows / cols));
    const n = noise[y * S + x];
    const inBrick = edge > mortar;
    const h = inBrick ? Math.min(1, (edge - mortar) / bevel) * 0.8 + 0.2 * n : 0.1 * n;
    height[y * S + x] = h;
    const i = (y * S + x) * 3;
    const t = tint[(row * cols + col) % tint.length] * (0.85 + 0.3 * n);
    const srgb = (c) => Math.round(255 * Math.pow(Math.min(1, c), 1 / 2.2));
    if (inBrick) { base[i] = srgb(0.42 * t); base[i + 1] = srgb(0.16 * t); base[i + 2] = srgb(0.09 * t); }
    else { base[i] = srgb(0.5 * (0.8 + 0.3 * n)); base[i + 1] = srgb(0.48 * (0.8 + 0.3 * n)); base[i + 2] = srgb(0.44 * (0.8 + 0.3 * n)); }
    orm[i] = Math.round(255 * (inBrick ? 0.85 + 0.15 * Math.min(1, edge / 0.15) : 0.45)); // occlusion
    orm[i + 1] = Math.round(255 * (inBrick ? 0.55 + 0.35 * n : 0.95)); // roughness
    orm[i + 2] = 0; // metal
  }
  // Tangent-space normals from the height field: +X = right, +Y = up in the image (glTF).
  const normal = new Uint8Array(S * S * 3), k = 6;
  const H = (x, y) => height[((y + S) % S) * S + (x + S) % S];
  for (let y = 0; y < S; y++) for (let x = 0; x < S; x++) {
    const dx = (H(x + 1, y) - H(x - 1, y)) / 2, dyUp = (H(x, y - 1) - H(x, y + 1)) / 2;
    const n = norm([-dx * k, -dyUp * k, 1]), i = (y * S + x) * 3;
    for (let c = 0; c < 3; c++) normal[i + c] = Math.round((n[c] * 0.5 + 0.5) * 255);
  }
  return { base: png(S, S, base), normal: png(S, S, normal), orm: png(S, S, orm) };
}

function material(m) { json.materials.push(m); return json.materials.length - 1; }
function node(n) { json.nodes.push(n); return json.nodes.length - 1; }

// ---- shapes (smooth normals) ----

function sub(a, b) { return [a[0] - b[0], a[1] - b[1], a[2] - b[2]]; }
function cross(a, b) { return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]; }
function norm(a) { const l = Math.hypot(...a) || 1; return [a[0] / l, a[1] / l, a[2] / l]; }

/** Tube around a closed curve f(t), t in [0, 1). */
function tube(f, radius, segs, sides) {
  const positions = [], normals = [], indices = [];
  for (let i = 0; i < segs; i++) {
    const t = i / segs;
    const p = f(t), q = f(t + 1e-4);
    const T = norm(sub(q, p));
    let N = norm(cross(T, [0, 1, 0]));
    if (Math.hypot(...N) < 0.5) N = [1, 0, 0];
    const B = cross(T, N);
    for (let j = 0; j < sides; j++) {
      const a = (j / sides) * Math.PI * 2;
      const n = [N[0] * Math.cos(a) + B[0] * Math.sin(a), N[1] * Math.cos(a) + B[1] * Math.sin(a), N[2] * Math.cos(a) + B[2] * Math.sin(a)];
      positions.push(p[0] + n[0] * radius, p[1] + n[1] * radius, p[2] + n[2] * radius);
      normals.push(...n);
    }
  }
  for (let i = 0; i < segs; i++) for (let j = 0; j < sides; j++) {
    const a = i * sides + j, b = ((i + 1) % segs) * sides + j, c = ((i + 1) % segs) * sides + (j + 1) % sides, d = i * sides + (j + 1) % sides;
    indices.push(a, b, c, a, c, d);
  }
  return { positions, normals, indices };
}

function sphere(r, seg = 64, rings = 32) {
  const positions = [], normals = [], indices = [];
  for (let y = 0; y <= rings; y++) for (let x = 0; x <= seg; x++) {
    const u = (x / seg) * Math.PI * 2, v = (y / rings) * Math.PI;
    const n = [Math.sin(v) * Math.cos(u), Math.cos(v), Math.sin(v) * Math.sin(u)];
    positions.push(n[0] * r, n[1] * r, n[2] * r); normals.push(...n);
  }
  for (let y = 0; y < rings; y++) for (let x = 0; x < seg; x++) {
    const a = y * (seg + 1) + x, b = a + seg + 1;
    indices.push(a, a + 1, b, b, a + 1, b + 1);
  }
  return { positions, normals, indices };
}

/** Axis-aligned box with per-face normals; UVs in units of `uvSize` metres. */
function box(sx, sy, sz, uvSize = 1) {
  const positions = [], normals = [], indices = [], uvs = [];
  const faces = [[0, 1], [0, -1], [1, 1], [1, -1], [2, 1], [2, -1]];
  for (const [axis, sign] of faces) {
    const u = (axis + 1) % 3, v = (axis + 2) % 3;
    const base = positions.length / 3;
    for (const [a, b] of [[-1, -1], [1, -1], [1, 1], [-1, 1]]) {
      const p = [0, 0, 0];
      p[axis] = sign; p[u] = a * sign; p[v] = b;
      const q = [p[0] * sx / 2, p[1] * sy / 2, p[2] * sz / 2];
      positions.push(...q);
      const n = [0, 0, 0]; n[axis] = sign; normals.push(...n);
      uvs.push(q[u] / uvSize, -q[v] / uvSize);
    }
    indices.push(base, base + 1, base + 2, base, base + 2, base + 3);
  }
  return { positions, normals, indices, uvs };
}

function quatY(a) { return [0, Math.sin(a / 2), 0, Math.cos(a / 2)]; }
function quatAxis(axis, a) { const s = Math.sin(a / 2), n = norm(axis); return [n[0] * s, n[1] * s, n[2] * s, Math.cos(a / 2)]; }

// ---- materials ----
const brick = bricks(256);
const brickBase = texture('bricks', brick.base), brickNormal = texture('bricks normal', brick.normal), brickORM = texture('bricks orm', brick.orm);
const floorMat = material({
  name: 'brick floor',
  pbrMetallicRoughness: { baseColorTexture: { index: brickBase }, metallicFactor: 1, roughnessFactor: 1, metallicRoughnessTexture: { index: brickORM } },
  normalTexture: { index: brickNormal, scale: 1 },
  occlusionTexture: { index: brickORM, strength: 1 },
});
const goldMat = material({ name: 'gold', pbrMetallicRoughness: { baseColorFactor: [1.0, 0.71, 0.29, 1], metallicFactor: 1, roughnessFactor: 0.25 } });
const glassMat = material({
  name: 'flint glass', pbrMetallicRoughness: { baseColorFactor: [1, 1, 1, 1], metallicFactor: 0, roughnessFactor: 0 },
  extensions: { KHR_materials_transmission: { transmissionFactor: 1 }, KHR_materials_ior: { ior: 1.6 }, KHR_materials_dispersion: { dispersion: 0.6 } },
});
const tileMat = material({ name: 'ceramic', pbrMetallicRoughness: { baseColorFactor: [0.08, 0.25, 0.6, 1], metallicFactor: 0, roughnessFactor: 0.15 } });
const lampMat = material({ name: 'lamp', emissiveFactor: [1, 0.85, 0.7], extensions: { KHR_materials_emissive_strength: { emissiveStrength: 12 } } });

// ---- meshes ----
const knot = mesh('torus knot', tube((t) => {
  const a = t * Math.PI * 2, p = 2, q = 3, r = 0.55 + 0.25 * Math.cos(q * a);
  return [r * Math.cos(p * a), 0.25 * Math.sin(q * a), r * Math.sin(p * a)];
}, 0.12, 400, 32), goldMat);
const ball = mesh('glass sphere', sphere(0.45), glassMat);
const cube = mesh('cube', box(0.35, 0.35, 0.35), tileMat);
const floor = mesh('floor', box(8, 0.1, 8, 1.6), floorMat);
const lamp = mesh('lamp', box(1.2, 0.02, 1.2), lampMat);

// ---- nodes ----
const roots = json.scenes[0].nodes;
roots.push(node({ name: 'floor', mesh: floor, translation: [0, -0.05, 0] }));
roots.push(node({ name: 'knot', mesh: knot, translation: [0, 0.9, 0], rotation: quatAxis([1, 0, 0.4], 0.5) }));
roots.push(node({ name: 'glass sphere', mesh: ball, translation: [1.3, 0.45, 0.9] }));
// A ring of 8 instances of the same cube, children of a rotated parent.
const ring = [];
for (let i = 0; i < 8; i++) {
  const a = (i / 8) * Math.PI * 2;
  ring.push(node({ name: `cube ${i}`, mesh: cube, translation: [Math.cos(a) * 2.2, 0.175, Math.sin(a) * 2.2], rotation: quatY(-a + 0.3) }));
}
roots.push(node({ name: 'cube ring', rotation: quatY(0.2), children: ring }));
roots.push(node({ name: 'lamp', mesh: lamp, translation: [-1.2, 2.6, -0.6] }));
json.cameras.push({ name: 'Overview', type: 'perspective', perspective: { yfov: 0.75, znear: 0.05 } });
// Look from (3.6, 2.4, 4.2) towards (0, 0.6, 0): yaw about Y, then pitch down.
const eye = [3.6, 2.4, 4.2], at = [0, 0.6, 0], d = norm(sub(at, eye));
const yaw = Math.atan2(-d[0], -d[2]), pitch = Math.asin(d[1]);
const qy = quatY(yaw), qx = quatAxis([1, 0, 0], pitch);
const q = [ // qy * qx
  qy[3] * qx[0] + qy[0] * qx[3] + qy[1] * qx[2] - qy[2] * qx[1],
  qy[3] * qx[1] - qy[0] * qx[2] + qy[1] * qx[3] + qy[2] * qx[0],
  qy[3] * qx[2] + qy[0] * qx[1] - qy[1] * qx[0] + qy[2] * qx[3],
  qy[3] * qx[3] - qy[0] * qx[0] - qy[1] * qx[1] - qy[2] * qx[2],
];
roots.push(node({ name: 'camera', camera: 0, translation: eye, rotation: q }));

// ---- write GLB ----
const bin = new Uint8Array(Math.ceil(length / 4) * 4);
let o = 0;
for (const p of parts) { bin.set(p, o); o += p.byteLength; }
json.buffers[0].byteLength = length;
let text = JSON.stringify(json);
while (text.length % 4) text += ' ';
const js = new TextEncoder().encode(text);
const total = 28 + js.byteLength + bin.byteLength;
const out = new Uint8Array(total);
const dv = new DataView(out.buffer);
dv.setUint32(0, 0x46546c67, true); dv.setUint32(4, 2, true); dv.setUint32(8, total, true);
dv.setUint32(12, js.byteLength, true); dv.setUint32(16, 0x4e4f534a, true); out.set(js, 20);
dv.setUint32(20 + js.byteLength, bin.byteLength, true); dv.setUint32(24 + js.byteLength, 0x004e4942, true); out.set(bin, 28 + js.byteLength);
const file = fileURLToPath(new URL('../examples/gltf/sample.glb', import.meta.url));
mkdirSync(dirname(file), { recursive: true });
writeFileSync(file, out);
console.log(`wrote ${file} (${(total / 1024).toFixed(0)} KiB, ${json.nodes.length} nodes)`);
