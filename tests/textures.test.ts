// Textures: GPU layouts, material packing, UVs through Scene.compile and the glTF loader.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { Material, Texture, Scene, Mesh, Geometry, createPlane, parseGLTF } from '../packages/helios/src/index.ts';
import { TRIANGLE_FLOATS } from '../packages/helios/src/scene/Scene.ts';
import { commonWGSL } from '../packages/helios/src/shaders/common.wgsl.ts';

const pixels = (rgba: number[]) => Texture.fromPixels(1, 1, new Uint8Array(rgba));

/** Size in floats of a WGSL struct made only of 4-component vectors. */
function vec4Floats(struct: string): number {
  const start = commonWGSL.indexOf(`struct ${struct} {`);
  const body = commonWGSL.slice(start, commonWGSL.indexOf('}', start));
  const fields = [...body.replace(/\/\/.*$/gm, '').matchAll(/\w+:\s*(vec\d[fu])/g)].map((m) => m[1]);
  assert.ok(fields.every((f) => f.startsWith('vec4')), `${struct} holds only vec4s`);
  return fields.length * 4;
}

test('textures: Triangle and Material WGSL structs match the TS writers', () => {
  assert.equal(vec4Floats('Triangle'), TRIANGLE_FLOATS);
  assert.equal(vec4Floats('Material'), Material.GPU_FLOATS);
});

test('textures: Material.writeGPU packs map layers, wrap modes, sRGB and the UV transform', () => {
  const base = pixels([255, 255, 255, 255]);
  const nrm = pixels([128, 128, 255, 255]);
  nrm.colorSpace = 'linear';
  nrm.wrapS = 'mirror';
  nrm.wrapT = 'clamp';
  const m = new Material({ baseColorMap: base, normalMap: nrm, normalScale: 0.5, occlusionStrength: 0.25, uvTransform: { offset: [0.1, 0.2], scale: [2, 3], rotation: Math.PI / 2 } });
  const out = new Float32Array(Material.GPU_FLOATS);
  const u = new Uint32Array(out.buffer);
  m.writeGPU(out, 0, (t) => (t === base ? 3 : t === nrm ? 7 : -1));
  assert.equal(u[12], 3 | (1 << 20), 'base colour: layer 3, repeat, sRGB');
  assert.equal(u[13], 0xffffffff, 'no metallic-roughness map');
  assert.equal(u[14], 7 | (2 << 16) | (1 << 18), 'normal: layer 7, mirror u, clamp v, linear');
  assert.equal(u[16], 0xffffffff, 'no emission map');
  assert.equal(out[17], 0.5);
  assert.equal(out[18], 0.25);
  // uv' = T R S uv (glTF KHR_texture_transform): (1, 0) scales to (2, 0), rotates to (0, -2), then offsets.
  const apply = (x: number, y: number) => [out[20] * x + out[21] * y + out[22], out[24] * x + out[25] * y + out[26]];
  const [x, y] = apply(1, 0);
  assert.ok(Math.abs(x - 0.1) < 1e-6 && Math.abs(y - (0.2 - 2)) < 1e-6, `${x}, ${y}`);
  // A texture the renderer has not uploaded is left out rather than pointing at a wrong layer.
  m.writeGPU(out, 0, () => -1);
  assert.equal(u[12], 0xffffffff);
});

test('textures: Scene.compile stores UVs per triangle and lists each texture once', () => {
  const t1 = pixels([255, 0, 0, 255]), t2 = pixels([0, 255, 0, 255]);
  const a = new Material({ baseColorMap: t1, metallicRoughnessMap: t2, occlusionMap: t2 });
  const b = new Material({ baseColorMap: t1 });
  const plane = createPlane(2, 2);
  const c = new Scene().add(new Mesh(plane, a), new Mesh(plane, b).setPosition(5, 0, 0)).compile();
  assert.deepEqual(c.textures, [t1, t2]);
  assert.equal(c.textureLayers.get(t2), 1);
  for (let i = 0; i < c.triangleCount; i++) {
    const o = i * TRIANGLE_FLOATS;
    // Each vertex's UV matches its position on the plane (u along +x, v along +z), whatever the BVH order.
    const verts: [number, number, number][] = [[o, o + 24, o + 25], [o + 4, o + 26, o + 27], [o + 8, o + 7, o + 11]];
    for (const [p, iu, iv] of verts) {
      const px = c.triangles[p] - (c.triangles[p] > 2.5 ? 5 : 0), pz = c.triangles[p + 2];
      assert.equal(c.triangles[iu], px > 0 ? 1 : 0);
      assert.equal(c.triangles[iv], pz > 0 ? 1 : 0);
    }
  }
  // Geometry without UVs gets zeros.
  const tri = new Geometry(new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0]), new Uint32Array([0, 1, 2]));
  const bare = new Scene().add(new Mesh(tri, a)).compile();
  assert.deepEqual([...bare.triangles.subarray(24, 28)], [0, 0, 0, 0]);
  assert.throws(() => new Geometry(new Float32Array(9), new Uint32Array([0, 1, 2]), undefined, new Float32Array(4)));
});

test('textures: averages are linear, and an emission map weights light sampling', () => {
  const grey = Texture.fromPixels(2, 1, new Uint8Array([188, 188, 188, 255, 188, 188, 188, 255]));
  assert.ok(Math.abs(grey.average[0] - 0.5) < 0.01, 'sRGB 188 is linear 0.5');
  const lin = Texture.fromPixels(1, 1, new Uint8Array([128, 0, 0, 255]), { colorSpace: 'linear' });
  assert.ok(Math.abs(lin.average[0] - 128 / 255) < 1e-6);
  assert.throws(() => Texture.fromPixels(2, 2, new Uint8Array(4)));

  const tri = new Geometry(new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0]), new Uint32Array([0, 1, 2]));
  const compile = (map: Texture | null) => new Scene().add(new Mesh(tri, new Material({ emission: [1, 1, 1], emissionMap: map }))).compile();
  const half = Texture.fromPixels(1, 1, new Uint8Array([128, 128, 128, 255]), { colorSpace: 'linear' });
  assert.ok(Math.abs(compile(half).lightPower / compile(null).lightPower - 128 / 255) < 1e-6);
  assert.equal(compile(pixels([0, 0, 0, 255])).lightCount, 0, 'a black emission map emits nothing');
});

test('textures: glTF TEXCOORD_0 becomes Geometry.uvs; textures need a browser', async () => {
  const f32 = (a: number[]) => new Uint8Array(new Float32Array(a).buffer);
  const pos = f32([0, 0, 0, 1, 0, 0, 1, 1, 0]), uv = f32([0, 1, 1, 1, 1, 0]);
  const json = {
    asset: { version: '2.0' },
    buffers: [{ byteLength: 60, uri: 'data:application/octet-stream;base64,' + Buffer.concat([pos, uv]).toString('base64') }],
    bufferViews: [{ buffer: 0, byteLength: 36 }, { buffer: 0, byteOffset: 36, byteLength: 24 }],
    accessors: [
      { bufferView: 0, componentType: 5126, count: 3, type: 'VEC3', min: [0, 0, 0], max: [1, 1, 0] },
      { bufferView: 1, componentType: 5126, count: 3, type: 'VEC2' },
    ],
    images: [{ uri: 'albedo.png' }],
    textures: [{ source: 0 }],
    materials: [{ pbrMetallicRoughness: { baseColorTexture: { index: 0 } } }],
    meshes: [{ primitives: [{ attributes: { POSITION: 0, TEXCOORD_0: 1 }, material: 0 }] }],
    nodes: [{ mesh: 0 }],
    scenes: [{ nodes: [0] }],
  };
  const r = await parseGLTF(json, { resolve: async () => new ArrayBuffer(0) });
  // No NORMAL: flat shading duplicates vertices, and the UVs follow them.
  assert.deepEqual([...r.meshes[0].geometry.uvs!], [0, 1, 1, 1, 1, 0]);
  assert.equal(r.materials[0].baseColorMap, null);
  assert.ok(r.warnings.some((w) => /outside the browser/.test(w)), r.warnings.join('; '));
});

test('auto exposure: the meter averages log luminance between percentiles', async () => {
  const { meterHistogram, EXPOSURE_BINS, EXPOSURE_LOG_MIN, EXPOSURE_LOG_MAX } = await import('../packages/helios/src/render/passes/ExposurePass.ts');
  const width = (EXPOSURE_LOG_MAX - EXPOSURE_LOG_MIN) / EXPOSURE_BINS;
  const bin = (log2: number) => Math.floor((log2 - EXPOSURE_LOG_MIN) / width);
  const centre = (b: number) => EXPOSURE_LOG_MIN + (b + 0.5) * width;
  const h = new Uint32Array(EXPOSURE_BINS);
  assert.equal(meterHistogram(h), null, 'empty image');
  // A uniform image meters at its own brightness.
  h[bin(-2)] = 1000;
  assert.equal(meterHistogram(h), centre(bin(-2)));
  // Deep shadows (below the 40th percentile) and a small blown-out sun (top 5%) are ignored.
  h.fill(0);
  h[bin(-10)] = 300; h[bin(-2)] = 670; h[bin(15)] = 30;
  assert.ok(Math.abs(meterHistogram(h)! - centre(bin(-2))) < 1e-9);
});

test('blue noise: void-and-cluster ranks every level once and spreads them evenly', async () => {
  const { voidAndCluster, blueNoiseTexels, BLUE_NOISE_SIZE, BLUE_NOISE_CHANNELS } = await import('../packages/helios/src/render/blueNoise.ts');
  const size = 32, n = size * size;
  const mask = voidAndCluster(size, 7);
  assert.equal(new Set(mask).size, n, 'a permutation of the levels');
  assert.ok(mask.every((v) => v > 0 && v < 1));
  assert.deepEqual(voidAndCluster(size, 7), mask, 'deterministic');
  // Blue noise: 4×4 block averages vary far less than for white noise (std ≈ 0.072).
  const blockStd = (a: ArrayLike<number>) => {
    const means: number[] = [];
    for (let by = 0; by < size; by += 4) for (let bx = 0; bx < size; bx += 4) {
      let s = 0;
      for (let y = 0; y < 4; y++) for (let x = 0; x < 4; x++) s += a[(by + y) * size + bx + x];
      means.push(s / 16);
    }
    const mu = means.reduce((x, y) => x + y) / means.length;
    return Math.sqrt(means.reduce((x, y) => x + (y - mu) ** 2, 0) / means.length);
  };
  assert.ok(blockStd(mask) < 0.045, `block std ${blockStd(mask)}`);
  assert.equal(blueNoiseTexels().length, BLUE_NOISE_SIZE * BLUE_NOISE_SIZE * BLUE_NOISE_CHANNELS);
});

test('raster primary: the anti-aliasing points follow the tent filter', async () => {
  const { antialiasingPoint } = await import('../packages/helios/src/render/passes/PathTracePass.ts');
  assert.deepEqual(antialiasingPoint(5, 0), [0.5, 0.5], 'radius 0: pixel centre');
  // Tent on [-1, 1]: mean 0, variance 1/6, every point within the radius.
  let m = 0, v = 0;
  const n = 1024;
  for (let i = 0; i < n; i++) {
    const [x, y] = antialiasingPoint(i, 1);
    assert.ok(Math.abs(x - 0.5) <= 1 && Math.abs(y - 0.5) <= 1);
    m += x - 0.5 + (y - 0.5);
    v += (x - 0.5) ** 2 + (y - 0.5) ** 2;
  }
  assert.ok(Math.abs(m / (2 * n)) < 0.01, `mean ${m / (2 * n)}`);
  assert.ok(Math.abs(v / (2 * n) - 1 / 6) < 0.01, `variance ${v / (2 * n)}`);
});

test('probes: the grid fits the budget and covers the box', async () => {
  const { fitProbeGrid } = await import('../packages/helios/src/render/ProbeVolume.ts');
  const g = fitProbeGrid([-15, 0, -7], [15, 13, 7], 4096);
  const n = g.counts[0] * g.counts[1] * g.counts[2];
  assert.ok(n <= 4096 && n > 2000, `${n} probes`);
  for (let a = 0; a < 3; a++) {
    assert.ok(g.counts[a] >= 2);
    assert.ok(g.origin[a] <= [-15, 0, -7][a] + 1e-6 && g.origin[a] + g.spacing[a] * (g.counts[a] - 1) >= [15, 13, 7][a] - 1e-6);
  }
  // Roughly cubic cells.
  assert.ok(Math.max(...g.spacing) / Math.min(...g.spacing) < 1.5, g.spacing.join(','));
  // A flat box still gets two layers, centred on it.
  const flat = fitProbeGrid([0, 2, 0], [10, 2, 10], 512);
  assert.equal(flat.counts[1], 2);
  assert.ok(Math.abs(flat.origin[1] + flat.spacing[1] / 2 - 2) < 1e-6);
});

test('probes: a huge ground plane does not stretch the probe box', async () => {
  const { probeBounds } = await import('../packages/helios/src/render/ProbeVolume.ts');
  const STRIDE = 28;
  const tris: number[][] = [];
  // 1000 small triangles in a 2×2×2 model...
  for (let i = 0; i < 1000; i++) {
    const x = (i % 10) / 5 - 1, y = Math.floor(i / 100) / 5, z = (Math.floor(i / 10) % 10) / 5 - 1;
    tris.push([x, y, z, x + 0.1, y, z, x, y + 0.1, z]);
  }
  // ...on a 400 m ground plane (2 triangles).
  tris.push([-200, 0, -200, 200, 0, -200, 200, 0, 200], [-200, 0, -200, 200, 0, 200, -200, 0, 200]);
  const data = new Float32Array(tris.length * STRIDE);
  tris.forEach((t, i) => { for (let v = 0; v < 3; v++) data.set(t.slice(v * 3, v * 3 + 3), i * STRIDE + v * 4); });
  const b = probeBounds(data, tris.length, STRIDE);
  for (const a of [0, 2]) {
    assert.ok(b[a] > -3 && b[a + 3] < 3, `axis ${a}: ${b[a]} .. ${b[a + 3]}`);
    assert.ok(b[a] <= -1 && b[a + 3] >= 0.8, `covers the model: ${b[a]} .. ${b[a + 3]}`);
  }
});

test('raster lighting: shadow cascades cover the view and move in whole texels', async () => {
  const { fitCascades, SHADOW_CASCADES, SHADOW_UNIFORM_SIZE } = await import('../packages/helios/src/render/passes/ShadowPass.ts');
  assert.equal(SHADOW_UNIFORM_SIZE, (12 + 3) * 16, 'ShadowCascades: 12 rows, splits, texelWorld, 4 u32');
  const cam = { position: [0, 2, 0] as [number, number, number], right: [1, 0, 0] as [number, number, number], up: [0, 1, 0] as [number, number, number], forward: [0, 0, -1] as [number, number, number], tanHalfFov: Math.tan(Math.PI / 6), aspect: 16 / 9 };
  const sun: [number, number, number] = [0.3, 0.8, 0.2];
  const size = 1024;
  const fit = fitCascades(cam, sun, [-200, -1, -200], [200, 20, 200], 60, size);
  assert.equal(fit.splits.length, SHADOW_CASCADES);
  assert.ok(Math.abs(fit.splits[SHADOW_CASCADES - 1] - 60) < 1e-6);
  const map = (c: number, p: number[]) => [0, 1, 2].map((r) => {
    const o = c * 12 + r * 4;
    return fit.rows[o] * p[0] + fit.rows[o + 1] * p[1] + fit.rows[o + 2] * p[2] + fit.rows[o + 3];
  });
  // Corners of each cascade's slice land inside its map, with depth in [0, 1].
  let near = 0.05;
  for (let c = 0; c < SHADOW_CASCADES; c++) {
    for (const z of [near, fit.splits[c]]) for (const sx of [-1, 1]) for (const sy of [-1, 1]) {
      const p = [sx * z * cam.tanHalfFov * cam.aspect, 2 + sy * z * cam.tanHalfFov, -z];
      const [u, v, d] = map(c, p);
      assert.ok(u >= 0 && u <= 1 && v >= 0 && v <= 1 && d >= 0 && d <= 1, `cascade ${c}: ${u}, ${v}, ${d}`);
    }
    near = fit.splits[c];
  }
  // A small camera move shifts the maps by whole texels only (no shimmering).
  const moved = fitCascades({ ...cam, position: [0.0137, 2, -0.021] }, sun, [-200, -1, -200], [200, 20, 200], 60, size);
  for (let c = 0; c < SHADOW_CASCADES; c++) {
    for (const r of [0, 1]) {
      const shift = (moved.rows[c * 12 + r * 4 + 3] - fit.rows[c * 12 + r * 4 + 3]) * size;
      assert.ok(Math.abs(shift - Math.round(shift)) < 1e-3, `cascade ${c} row ${r}: ${shift} texels`);
    }
  }
});
