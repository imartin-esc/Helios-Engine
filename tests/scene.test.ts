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
            const x = c.triangles[i * 28 + v * 4 + a];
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
  for (let i = 0; i < c.triangleCount; i++) if (c.triangles[i * 28 + 15] > 0) tagged++;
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

test('volume uniforms: TS writer matches the WGSL Volumes struct layout', async () => {
  const { volumesStructWGSL } = await import('../packages/helios/src/shaders/volumes.wgsl.ts');
  const { VOLUME_FLOATS } = await import('../packages/helios/src/render/volumeUniforms.ts');
  // WGSL host-shareable layout for the member types used here.
  const types: Record<string, { size: number; align: number }> = {
    f32: { size: 4, align: 4 }, u32: { size: 4, align: 4 }, vec2f: { size: 8, align: 8 }, vec3f: { size: 12, align: 16 },
  };
  const body = volumesStructWGSL.slice(volumesStructWGSL.indexOf('{') + 1, volumesStructWGSL.lastIndexOf('}'));
  const offsets: Record<string, number> = {};
  let offset = 0;
  for (const m of body.matchAll(/(\w+)\s*:\s*(\w+)/g)) {
    const t = types[m[2]];
    assert.ok(t, `unexpected member type ${m[2]}`);
    offset = Math.ceil(offset / t.align) * t.align;
    offsets[m[1]] = offset / 4;
    offset += t.size;
  }
  assert.equal(Math.ceil(offset / 16) * 16, VOLUME_FLOATS * 4);
  // Spot-check the indices documented in writeVolumeUniforms.
  assert.deepEqual(
    [offsets.cloudsOn, offsets.planetRadius, offsets.windOffset, offsets.sunIrradiance, offsets.ambientTop, offsets.steps,
      offsets.ambientBottom, offsets.airExtinction, offsets.sunDir, offsets.fogOn, offsets.fogAlbedo, offsets.fogMin, offsets.fogMax],
    [0, 4, 8, 12, 16, 19, 20, 24, 28, 32, 36, 40, 44],
  );
});

test('volume uniforms: clouds need an atmosphere; fog falloff and bounds encode correctly', async () => {
  const { Environment, Clouds, Fog } = await import('../packages/helios/src/index.ts');
  const { writeVolumeUniforms, cloudsEnabled, fogEnabled, VOLUME_FLOATS } = await import('../packages/helios/src/render/volumeUniforms.ts');
  const buf = new ArrayBuffer(VOLUME_FLOATS * 4);
  const F = new Float32Array(buf);
  const U = new Uint32Array(buf);
  const inputs = { clearSkyIrradiance: [Math.PI, Math.PI, Math.PI] as [number, number, number], cloudSteps: 64 };

  const gradient = Environment.gradient();
  gradient.clouds = new Clouds();
  assert.equal(cloudsEnabled(gradient), false, 'no atmosphere, no clouds');

  const env = Environment.daylight();
  env.clouds = new Clouds();
  env.clouds.altitude = 2;
  env.clouds.thickness = 3;
  env.fog = new Fog();
  env.fog.heightFalloff = Infinity;
  writeVolumeUniforms(buf, env, inputs);
  assert.equal(U[0], 1);
  assert.ok(Math.abs(F[5] - (F[4] + 2)) < 1e-3 && Math.abs(F[6] - (F[4] + 5)) < 1e-3, 'cloud layer radii in km above the planet');
  assert.ok(Math.abs(F[16] - 1) < 1e-6 + env.nightSky[0], 'sky light above = irradiance / pi');
  assert.equal(U[19], 64);
  assert.equal(U[32], 1);
  assert.equal(F[34], 0, 'infinite falloff height = uniform fog');
  assert.equal(F[40], Math.fround(-1e20));
  assert.ok(F[44] > 1e19);

  env.fog.bounds = { min: [-1, 0, -2], max: [1, 3, 2] };
  env.fog.density = 0;
  env.clouds.coverage = 0;
  writeVolumeUniforms(buf, env, inputs);
  assert.equal(fogEnabled(env), false);
  assert.equal(U[0], 0);
  assert.equal(U[32], 0);
  assert.deepEqual(Array.from(F.slice(40, 43)), [-1, 0, -2]);
  assert.deepEqual(Array.from(F.slice(44, 47)), [1, 3, 2]);
});

test('clouds drift with the wind', async () => {
  const { Clouds } = await import('../packages/helios/src/index.ts');
  const c = new Clouds();
  c.wind = [10, -5];
  c.advance(100).advance(100);
  assert.ok(Math.abs(c.offset[0] - 2) < 1e-9 && Math.abs(c.offset[1] + 1) < 1e-9, 'm/s × s → km');
});

test('post effects: bloom, god rays, lens flare and vignette do not restart accumulation; present uniforms match WGSL', async () => {
  const { Camera } = await import('../packages/helios/src/index.ts');
  const { presentWGSL } = await import('../packages/helios/src/shaders/present.wgsl.ts');
  const c = new Camera();
  const sig = c.signature();
  c.bloom = 0.2; c.godRays = 1; c.godRayLength = 0.3;
  assert.equal(c.signature(), sig, 'post effects only change presentation');
  c.lensFlare = 1; c.vignette = 0.5;
  assert.equal(c.signature(), sig, 'lens flare and vignette only change presentation');
  // PresentPass writes floats 7..11 as bloomKeep, bloomWeight, rayWeight, flareWeight, vignette.
  const body = presentWGSL.slice(presentWGSL.indexOf('struct PresentUniforms'), presentWGSL.indexOf('}'));
  const names = [...body.matchAll(/(\w+):\s*(vec2u|f32|u32)/g)].flatMap(([, n, t]) => (t === 'vec2u' ? [n, n] : [n]));
  assert.deepEqual(names.slice(7, 12), ['bloomKeep', 'bloomWeight', 'rayWeight', 'flareWeight', 'vignette']);
  assert.equal(names.length, 12, '48-byte uniform buffer');
});

test('dynamic meshes: own BVH block, instance records, cheap updates with motion', async () => {
  const { Scene, Mesh, Material, createBox, createSphere } = await import('../packages/helios/src/index.ts');
  const { TRIANGLE_FLOATS, INSTANCE_NODES } = await import('../packages/helios/src/scene/Scene.ts');
  const { BVH_NODE_FLOATS } = await import('../packages/helios/src/accel/BVH.ts');
  const scene = new Scene();
  const floor = new Mesh(createBox(10, 0.2, 10), new Material(), 'floor');
  const ball = new Mesh(createSphere(0.5, 12, 8), new Material(), 'ball').setPosition(1, 1, 0);
  ball.dynamic = true;
  scene.add(floor, ball);
  const c = scene.compile();
  assert.equal(c.staticTriangleCount, floor.geometry.triangleCount);
  assert.equal(c.instances.length, 1);
  const inst = c.instances[0];
  assert.equal(inst.triBase, c.staticTriangleCount);
  assert.equal(inst.triCount, ball.geometry.triangleCount);
  // The record, read the way the shader reads it (shaders/bvh.wgsl.ts loadInstance).
  const u = new Uint32Array(c.bvhNodes.buffer);
  const o = c.instanceBase * BVH_NODE_FLOATS;
  assert.equal(u[o + 3], inst.nodeBase, 'node base in slot 0 leftFirst');
  assert.equal(u[o + 7], inst.triBase, 'triangle base in slot 0 count');
  assert.equal(u[o + 4 * BVH_NODE_FLOATS + 3], inst.triCount, 'triangle count in slot 4 leftFirst');
  assert.ok(Math.abs(c.bvhNodes[o] - 0.5) < 1e-5 && Math.abs(c.bvhNodes[o + 4] - 1.5) < 1e-5, 'world box x');
  const rows = (k: number) => [0, 1, 2].map((r) => Array.from(c.bvhNodes.subarray(o + k + r * 4, o + k + r * 4 + 4)));
  const apply = (m: number[][], p: number[]) => m.map((r) => r[0] * p[0] + r[1] * p[1] + r[2] * p[2] + r[3]);
  assert.deepEqual(apply(rows(8), [1, 1, 0]).map((x) => +x.toFixed(5)), [0, 0, 0], 'world→object');
  // Move the ball: triangles follow, no rebuild, and current→previous maps back.
  const before = c.triangles[inst.triBase * TRIANGLE_FLOATS];
  const sig = scene.geometrySignature();
  ball.setPosition(1.25, 1, 0);
  assert.equal(scene.geometrySignature(), sig, 'moving a dynamic mesh needs no rebuild');
  const update = scene.update(c);
  assert.ok(update.moved);
  assert.deepEqual(update.triangleRanges, [[inst.triBase, inst.triCount]]);
  assert.ok(Math.abs(c.triangles[inst.triBase * TRIANGLE_FLOATS] - before - 0.25) < 1e-5);
  const c2p = [0, 1, 2].map((r) => {
    const k = o + 20 + r * 4; // rows start at slot 2's second half
    return Array.from(c.bvhNodes.subarray(k, k + 4));
  });
  assert.deepEqual(apply(c2p, [1.25, 1, 0]).map((x) => +x.toFixed(5)), [1, 1, 0], 'current→previous');
  // Standing still again: motion back to identity.
  scene.update(c);
  assert.deepEqual(apply([0, 1, 2].map((r) => Array.from(c.bvhNodes.subarray(o + 20 + r * 4, o + 24 + r * 4))), [3, 2, 1]).map((x) => +x.toFixed(5)), [3, 2, 1]);
  // A static mesh that moves becomes dynamic (one rebuild).
  floor.setPosition(0, 0.1, 0);
  assert.notEqual(scene.geometrySignature(), sig);
  assert.ok(floor.dynamic);
});
