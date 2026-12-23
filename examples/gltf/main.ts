// glTF viewer: loads examples/gltf/sample.glb (or ?url=...), and any .glb or
// .gltf (with its .bin and image files) dropped onto the page.
import { Scene, Mesh, Material, Camera, Environment, createPlane, loadGLTF, parseGLTF, type GLTFResult } from '../shared/helios.ts';
import { runExample } from '../shared/ui.ts';

const scene = new Scene();
scene.environment = Environment.daylight();
const camera = new Camera({ position: [3.6, 2.4, 4.2], target: [0, 0.6, 0], fov: 43, autoExposure: true });
const ground = new Material({ name: 'ground', baseColor: [0.4, 0.39, 0.37], roughness: 0.9 });

// Status line: file name, size and anything the loader skipped.
const status = document.createElement('div');
status.style.cssText = 'position:fixed;left:12px;bottom:12px;max-width:min(560px,60vw);padding:8px 12px;border-radius:8px;background:rgba(12,14,20,0.78);color:#c9ccd6;font:13px/1.45 system-ui,sans-serif;white-space:pre-line;pointer-events:none';
document.body.append(status);

function show(name: string, r: GLTFResult): void {
  scene.clear();
  scene.add(...r.meshes);
  const { min, max } = r.bounds;
  const empty = !(min[0] <= max[0]);
  const centre = empty ? [0, 0, 0] : min.map((v, i) => (v + max[i]) / 2);
  const radius = empty ? 1 : Math.max(0.01, Math.hypot(max[0] - min[0], max[1] - min[1], max[2] - min[2]) / 2);
  // A ground plane just under the model, so it casts a shadow and sits somewhere.
  if (!empty) scene.add(new Mesh(createPlane(radius * 40, radius * 40), ground, 'ground').setPosition(centre[0], min[1] - radius * 1e-3, centre[2]));
  // Use the file's first camera, else frame the model.
  const cam = r.cameras[0]?.camera;
  if (cam) {
    camera.position = cam.position; camera.up = cam.up; camera.fov = cam.fov;
    // Aim at the model's centre depth along the view, so orbiting circles the model.
    const f = [cam.target[0] - cam.position[0], cam.target[1] - cam.position[1], cam.target[2] - cam.position[2]];
    const d = Math.max(radius * 0.25, (centre[0] - cam.position[0]) * f[0] + (centre[1] - cam.position[1]) * f[1] + (centre[2] - cam.position[2]) * f[2]);
    camera.target = [cam.position[0] + f[0] * d, cam.position[1] + f[1] * d, cam.position[2] + f[2] * d];
  } else {
    camera.up = [0, 1, 0];
    camera.target = [centre[0], centre[1], centre[2]];
    camera.position = [centre[0] + radius * 1.6, centre[1] + radius * 0.9, centre[2] + radius * 2.0];
  }
  const tris = r.meshes.reduce((n, m) => n + m.geometry.triangleCount, 0);
  status.textContent = `${name}: ${r.meshes.length} meshes, ${tris.toLocaleString()} triangles, ${r.materials.length} materials` +
    (r.warnings.length ? '\n' + r.warnings.map((w) => '• ' + w).join('\n') : '') +
    '\nDrop a .glb or .gltf (with its .bin and textures) anywhere to view it.';
}

function fail(name: string, err: unknown): void {
  status.textContent = `Could not load ${name}: ${err instanceof Error ? err.message : String(err)}\nDrop a .glb or .gltf to try another file.`;
  console.error(err);
}

// new URL(..., import.meta.url) lets the Vite build copy the sample next to the page.
const url = new URLSearchParams(location.search).get('url') ?? new URL('./sample.glb', import.meta.url).href;
const fileName = url.split('/').pop()!;
loadGLTF(url).then((r) => show(fileName, r), (e) => fail(fileName, e));

// Drag and drop: the .glb/.gltf plus any files it refers to.
addEventListener('dragover', (e) => e.preventDefault());
addEventListener('drop', async (e) => {
  e.preventDefault();
  const files = [...(e.dataTransfer?.files ?? [])];
  const main = files.find((f) => /\.(glb|gltf)$/i.test(f.name));
  if (!main) return fail(files[0]?.name ?? 'file', new Error('not a .glb or .gltf'));
  status.textContent = `Loading ${main.name}…`;
  const byName = new Map(files.map((f) => [f.name.toLowerCase(), f]));
  try {
    const r = await parseGLTF(await main.arrayBuffer(), {
      resolve: async (uri) => {
        const f = byName.get(uri.split('/').pop()!.toLowerCase());
        if (!f) throw new Error(`${uri} was not among the dropped files`);
        return f.arrayBuffer();
      },
    });
    show(main.name, r);
  } catch (err) {
    fail(main.name, err);
  }
});

runExample({
  title: 'glTF viewer',
  description: 'Loads glTF 2.0 models (.glb or .gltf). The sample shows a node hierarchy, instancing, glass, metal and an emissive lamp. Drop your own file onto the page.',
  scene,
  camera,
  dayCycle: { startHours: 15.5, secondsPerDay: 300, paused: true, sun: { latitude: 40, dayOfYear: 172, northAzimuth: 2.59 } },
});
