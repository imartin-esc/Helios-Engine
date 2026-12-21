import { Scene, Mesh, Material, Camera, Environment, createPlane, createBox, createSphere } from '../shared/helios.ts';
import { runExample } from '../shared/ui.ts';

const scene = new Scene();
scene.environment = Environment.black();

const white = new Material({ name: 'white', baseColor: [0.73, 0.73, 0.73], roughness: 1 });
const red = new Material({ name: 'red', baseColor: [0.65, 0.05, 0.05], roughness: 1 });
const green = new Material({ name: 'green', baseColor: [0.12, 0.45, 0.15], roughness: 1 });
const light = new Material({ name: 'light', baseColor: [0.78, 0.78, 0.78], emission: [1, 0.85, 0.6], emissionStrength: 28 });
const glass = new Material({ name: 'glass', baseColor: [1, 1, 1], roughness: 0, transmission: 1, ior: 1.5, dispersion: 1 });
const gold = new Material({ name: 'gold', baseColor: [1.0, 0.78, 0.34], metallic: 1, roughness: 0.25 });

const wall = createPlane(2, 2);
scene.add(
  new Mesh(wall, white, 'floor'),
  new Mesh(wall, white, 'ceiling').setPosition(0, 2, 0).setRotation(Math.PI, 0, 0),
  new Mesh(wall, white, 'back').setPosition(0, 1, -1).setRotation(Math.PI / 2, 0, 0),
  new Mesh(wall, red, 'left').setPosition(-1, 1, 0).setRotation(0, 0, -Math.PI / 2),
  new Mesh(wall, green, 'right').setPosition(1, 1, 0).setRotation(0, 0, Math.PI / 2),
  new Mesh(createPlane(0.5, 0.4), light, 'light').setPosition(0, 1.995, 0).setRotation(Math.PI, 0, 0),
  new Mesh(createBox(0.6, 1.2, 0.6), white, 'tall box').setPosition(-0.35, 0.6, -0.3).setRotation(0, 0.35, 0),
  new Mesh(createSphere(0.32), glass, 'glass sphere').setPosition(0.4, 0.32, 0.25),
  new Mesh(createSphere(0.22), gold, 'gold sphere').setPosition(-0.3, 1.42, -0.3),
);

const camera = new Camera({ position: [0, 1, 3.9], target: [0, 1, 0], fov: 38 });

runExample({
  title: 'Cornell box',
  description: 'Area light, dispersive glass, rough gold. Closed scene with a black environment.',
  scene,
  camera,
  controls: [
    { label: 'Glass dispersion', info: 'How strongly the glass splits white light into colours (20 / Abbe number, as in glTF). Real glass is 0.3–0.7. Higher values exaggerate the rainbow fringes. 0 = no dispersion.', min: 0, max: 3, step: 0.05, get: () => glass.dispersion, set: (v) => (glass.dispersion = v), fmt: (v) => v.toFixed(2) },
    { label: 'Glass IOR', info: 'Index of refraction: how strongly the glass bends light. Water 1.33, glass 1.5, diamond 2.42.', min: 1, max: 2.5, step: 0.01, get: () => glass.ior, set: (v) => (glass.ior = v), fmt: (v) => v.toFixed(2) },
  ],
});
