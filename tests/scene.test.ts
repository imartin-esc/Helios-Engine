// CPU-side tests. Run with `npm test` (Node >= 22.13 strips TypeScript natively).
import { test } from 'node:test';
import assert from 'node:assert/strict';
import {
  Scene, Mesh, Material, createBox, createPlane, createSphere, mat4, vec3, VERSION,
} from '../packages/helios/src/index.ts';
import { readFileSync } from 'node:fs';

function cornell(): Scene {
  const s = new Scene();
  const light = new Material({ emission: [1, 1, 1], emissionStrength: 5 });
  s.add(
    new Mesh(createPlane(2, 2), new Material()),
    new Mesh(createBox(), new Material({ metallic: 1 })).setPosition(0, 0.5, 0).setRotation(0, 0.4, 0),
    new Mesh(createSphere(0.3), new Material()).setPosition(0.6, 0.3, 0.2),
    new Mesh(createPlane(0.5, 0.5), light).setPosition(0, 1.9, 0).setRotation(Math.PI, 0, 0),
  );
  return s;
}

test('BVH leaves cover every triangle exactly once and bounds contain them', () => {
  const c = cornell().compile();
  const U = new Uint32Array(c.bvhNodes.buffer, c.bvhNodes.byteOffset, c.bvhNodes.length);
  const covered = new Uint8Array(c.triangleCount);
  let violations = 0;
  const visit = (n: number): void => {
    const o = n * 8;
    if (U[o + 7] > 0) {
      for (let i = U[o + 3]; i < U[o + 3] + U[o + 7]; i++) {
        covered[i]++;
        for (let v = 0; v < 3; v++) {
          for (let a = 0; a < 3; a++) {
            const x = c.triangles[i * 24 + v * 4 + a];
            if (x < c.bvhNodes[o + a] - 1e-5 || x > c.bvhNodes[o + 4 + a] + 1e-5) violations++;
          }
        }
      }
    } else {
      visit(U[o + 3]);
      visit(U[o + 3] + 1);
    }
  };
  visit(0);
  assert.ok(covered.every((x) => x === 1));
  assert.equal(violations, 0);
  assert.ok(c.bvhDepth < 64, 'depth must fit the shader traversal stack');
});

test('emissive triangles form a normalised light distribution', () => {
  const c = cornell().compile();
  assert.equal(c.lightCount, 2);
  let pmfSum = 0;
  for (let i = 0; i < c.lightCount; i++) pmfSum += c.lights[i * 4 + 3];
  assert.ok(Math.abs(pmfSum - 1) < 1e-5);
  assert.equal(c.lights[(c.lightCount - 1) * 4 + 2], 1, 'last CDF entry is exactly 1');
  let tagged = 0;
  for (let i = 0; i < c.triangleCount; i++) if (c.triangles[i * 24 + 15] > 0) tagged++;
  assert.equal(tagged, c.lightCount, 'light pdf stored in n0.w for each emissive triangle');
});

test('normal matrix keeps normals perpendicular under non-uniform scale', () => {
  const m = mat4.compose([1, 2, 3], [0.3, 0.7, 0.1], [2, 0.5, 1]);
  const n = mat4.transformNormal(mat4.normalMatrix(m), [0, 1, 0]);
  const o = mat4.transformPoint(m, [0, 0, 0]);
  for (const t of [[1, 0, 0], [0, 0, 1]] as const) {
    const d = vec3.normalize(vec3.sub(mat4.transformPoint(m, [...t]), o));
    assert.ok(Math.abs(vec3.dot(n, d)) < 1e-5);
  }
});

test('primitives have outward-facing winding', () => {
  for (const g of [createBox(1, 2, 3), createSphere(1, 16, 12), createPlane()]) {
    for (let t = 0; t < g.indices.length; t += 3) {
      const p = (k: number) => [0, 1, 2].map((a) => g.positions[g.indices[t + k] * 3 + a]) as [number, number, number];
      const n = vec3.cross(vec3.sub(p(1), p(0)), vec3.sub(p(2), p(0)));
      const vn = [0, 1, 2].map((a) => g.normals[g.indices[t] * 3 + a]) as [number, number, number];
      assert.ok(vec3.dot(n, vn) >= 0, 'face normal agrees with vertex normal');
    }
  }
});

test('VERSION matches package.json', () => {
  const pkg = JSON.parse(readFileSync(new URL('../packages/helios/package.json', import.meta.url), 'utf8'));
  assert.equal(VERSION, pkg.version);
});

test('quality presets have valid temporal/denoise settings', async () => {
  const { QUALITY_PRESETS } = await import('../packages/helios/src/index.ts');
  for (const [name, p] of Object.entries(QUALITY_PRESETS)) {
    assert.ok(p.denoiseIterations >= 0 && p.denoiseIterations <= 5, `${name}: denoiseIterations in 0..5`);
    assert.ok(p.denoiseStrength > 0, `${name}: denoiseStrength > 0`);
    assert.ok(p.temporalMaxHistory >= 1, `${name}: temporalMaxHistory >= 1`);
    assert.equal(typeof p.temporalReprojection, 'boolean');
  }
});

test('spectral weights average to white and dispersion matches glTF at the d-line', async () => {
  const { wavelengthToRGB, SPECTRAL_MEAN, dispersedIor, LAMBDA_MIN, LAMBDA_MAX } = await import('../packages/helios/src/shaders/spectral.wgsl.ts');
  const n = 2000;
  const avg = [0, 0, 0];
  for (let i = 0; i < n; i++) {
    const rgb = wavelengthToRGB(LAMBDA_MIN + ((i + 0.5) / n) * (LAMBDA_MAX - LAMBDA_MIN));
    for (let k = 0; k < 3; k++) avg[k] += rgb[k] / SPECTRAL_MEAN[k] / n;
  }
  for (const a of avg) assert.ok(Math.abs(a - 1) < 1e-3, `channel average ${a} ≈ 1`);
  // glTF KHR_materials_dispersion: the IOR is the value at 587.56 nm.
  assert.ok(Math.abs(dispersedIor(1.5, 1, 587.56) - 1.5) < 1e-4);
  assert.ok(dispersedIor(1.5, 1, 400) > dispersedIor(1.5, 1, 700), 'blue bends more than red');
  assert.equal(dispersedIor(1.5, 0, 400), 1.5);
});

test('transmissive meshes become caustic casters with enclosing spheres', () => {
  const s = new Scene();
  const glass = new Material({ transmission: 1 });
  s.add(new Mesh(createPlane(10, 10), new Material()), new Mesh(createSphere(0.5), glass).setPosition(1, 2, 3));
  const c = s.compile();
  assert.equal(c.casterCount, 1);
  assert.deepEqual([...c.casters.slice(4, 7)].map((v) => Math.round(v * 1000) / 1000), [1, 2, 3]);
  assert.ok(c.casters[7] >= 0.5 && c.casters[7] < 0.51);
  assert.ok(c.casters[3] > 5, 'entry 0 holds the scene bounding radius');
});

test('sun path: noon is due south and highest; sunrise is in the east', async () => {
  const { sunPosition } = await import('../packages/helios/src/index.ts');
  const deg = Math.PI / 180;
  const noon = sunPosition(12, { latitude: 40, dayOfYear: 172 });
  assert.ok(Math.abs(noon.elevation - 73.44 * deg) < 0.01, `noon elevation ${noon.elevation / deg}`);
  // northAzimuth 0: north = +Z, so south = -Z (azimuth ±π) and east = -X.
  const south = vec3.fromSpherical(noon.azimuth, 0);
  assert.ok(south[2] < -0.999);
  const morning = sunPosition(7, { latitude: 40, dayOfYear: 172 });
  assert.ok(vec3.fromSpherical(morning.azimuth, 0)[0] < -0.5, 'morning sun is in the east (-X)');
  assert.ok(sunPosition(0, { latitude: 40, dayOfYear: 172 }).elevation < 0, 'midnight is dark');
});

test('atmosphere: the sun dims and reddens towards the horizon and sets', async () => {
  const { Environment } = await import('../packages/helios/src/index.ts');
  const env = Environment.daylight();
  env.sunElevation = 1.2;
  const high = env.sunIrradiance;
  env.sunElevation = 0.02;
  const low = env.sunIrradiance;
  assert.ok(high[2] / high[0] > 0.7 && high[0] < env.sunIntensity, `noon sun ${high}`);
  assert.ok(low[0] < high[0] && low[2] / low[0] < 0.25, `sunset sun is dim and red ${low}`);
  env.sunElevation = -0.1;
  assert.deepEqual(env.sunRadiance, [0, 0, 0]);
});

test('luminance-importance-sampled wavelengths average to white with constant luminance', async () => {
  const { sampleSpectrum } = await import('../packages/helios/src/shaders/spectral.wgsl.ts');
  const n = 20000;
  const avg = [0, 0, 0];
  let lumVar = 0;
  for (let i = 0; i < n; i++) {
    const w = sampleSpectrum((i + 0.5) / n).weight;
    for (let k = 0; k < 3; k++) avg[k] += w[k] / n;
    lumVar += (0.2126 * w[0] + 0.7152 * w[1] + 0.0722 * w[2] - 1) ** 2 / n;
  }
  for (const a of avg) assert.ok(Math.abs(a - 1) < 2e-3, `channel average ${a} ≈ 1`);
  // Uniform wavelength sampling has a luminance std-dev of ~1.06.
  assert.ok(Math.sqrt(lumVar) < 0.15, `luminance std-dev ${Math.sqrt(lumVar)} is small`);
});

test('fly controls: WASD/QE move camera and target together, arrows turn in place', async () => {
  const { FlyControls, Camera } = await import('../packages/helios/src/index.ts');
  const cam = new Camera({ position: [0, 1, 5], target: [0, 1, 0] });
  const keys = new EventTarget();
  const fly = new FlyControls(cam, { target: keys, moveSpeed: 2, lookSpeed: 1 });
  const press = (code: string, down: boolean) => {
    const e = new Event(down ? 'keydown' : 'keyup') as Event & { code: string };
    e.code = code;
    keys.dispatchEvent(e);
  };
  const close = (a: number[], b: number[]) => a.every((v, i) => Math.abs(v - b[i]) < 1e-6);

  press('KeyW', true); fly.update(0.5); press('KeyW', false);
  assert.ok(close(cam.position, [0, 1, 4]) && close(cam.target, [0, 1, -1]), `forward ${cam.position}`);
  press('KeyE', true); press('KeyD', true); fly.update(0.25); press('KeyE', false); press('KeyD', false);
  assert.ok(close(cam.position, [0.5, 1.5, 4]), `up + strafe right ${cam.position}`);
  press('ArrowLeft', true); fly.update(Math.PI / 2); press('ArrowLeft', false);
  const f = cam.basis().forward;
  assert.ok(close(cam.position, [0.5, 1.5, 4]), 'turning does not move the camera');
  assert.ok(Math.abs(f[0] + 1) < 1e-6, `turned 90° left to face -X, got ${f}`);
  press('ArrowUp', true); fly.update(10); press('ArrowUp', false);
  assert.ok(cam.basis().forward[1] < 1 && cam.basis().forward[1] > 0.99, 'pitch is clamped short of vertical');
  fly.dispose();
});
