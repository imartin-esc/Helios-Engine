import { Scene, Mesh, Material, Camera, Environment, createPlane, createSphere, createBox } from '../shared/helios.ts';
import { runExample } from '../shared/ui.ts';

// Moving objects: dynamic meshes move every frame without rebuilding the
// scene's acceleration structure, and the denoiser follows each one's motion.

const scene = new Scene();
scene.environment = Environment.daylight();

// Static set: ground, a low stage and two walls that catch shadows and light.
const stone = new Material({ name: 'stone', baseColor: [0.6, 0.58, 0.54], roughness: 0.6 });
scene.add(new Mesh(createPlane(40, 40), new Material({ name: 'ground', baseColor: [0.4, 0.39, 0.37], roughness: 0.9 }), 'ground'));
scene.add(new Mesh(createBox(8, 0.2, 8), stone, 'stage').setPosition(0, 0.1, 0));
scene.add(new Mesh(createBox(8, 2.4, 0.25), new Material({ name: 'back wall', baseColor: [0.75, 0.72, 0.66], roughness: 0.8 }), 'back wall').setPosition(0, 1.4, -3.9));
scene.add(new Mesh(createBox(0.25, 2.4, 8), new Material({ name: 'side wall', baseColor: [0.35, 0.5, 0.65], roughness: 0.8 }), 'side wall').setPosition(-3.9, 1.4, 0));

// Moving objects. `dynamic = true` says up front that they move (otherwise
// the first move turns them dynamic by itself, after one rebuild).
const dynamic = (m: Mesh) => ((m.dynamic = true), m);
const ball = createSphere(0.45, 48, 32);
const orbiters = [
  dynamic(new Mesh(ball, new Material({ name: 'red plastic', baseColor: [0.8, 0.12, 0.08], roughness: 0.35 }), 'red ball')),
  dynamic(new Mesh(ball, new Material({ name: 'gold', baseColor: [1, 0.78, 0.34], metallic: 1, roughness: 0.15 }), 'gold ball')),
  dynamic(new Mesh(ball, new Material({ name: 'glass', baseColor: [0.97, 1, 0.98], transmission: 1, ior: 1.5 }), 'glass ball')),
];
const spinner = dynamic(new Mesh(createBox(1.1, 1.1, 1.1), new Material({ name: 'mirror', baseColor: [0.95, 0.95, 0.95], metallic: 1, roughness: 0.04 }), 'spinning mirror cube'));
const lamp = dynamic(new Mesh(createSphere(0.16, 24, 16), new Material({ name: 'lamp', baseColor: [1, 1, 1], emission: [60, 38, 16] }), 'lamp'));
scene.add(...orbiters, spinner, lamp);

const state = { speed: 1, time: 0 };
function place(t: number): void {
  orbiters.forEach((m, i) => {
    const a = t * (0.5 + i * 0.12) + (i * Math.PI * 2) / 3;
    const r = 2.3;
    m.setPosition(Math.cos(a) * r, 0.65 + 0.35 * Math.abs(Math.sin(t * 1.6 + i)), Math.sin(a) * r);
  });
  spinner.setPosition(0, 1.05 + 0.15 * Math.sin(t * 0.9), 0).setRotation(0.35 * Math.sin(t * 0.7), t * 0.8, 0);
  // The lamp swings low along the walls, so its light and shadows sweep across them.
  lamp.setPosition(-1.2 + 2.4 * Math.sin(t * 0.45), 0.5 + 0.25 * Math.sin(t * 1.3), -3.2 + 0.8 * Math.cos(t * 0.45));
}
place(0);

const camera = new Camera({ position: [5.4, 3.6, 6.8], target: [0, 0.8, 0], fov: 42, autoExposure: true });

const engine = await runExample({
  title: 'Moving objects',
  description: 'Balls orbiting, a spinning mirror cube and a swinging lamp: dynamic meshes move without rebuilding the scene, and the denoiser follows their motion.',
  scene,
  camera,
  dayCycle: { startHours: 17.6, secondsPerDay: 600, paused: true, sun: { latitude: 40, dayOfYear: 172, northAzimuth: 2.2 } },
  controls: [
    {
      label: 'Animation speed',
      info: 'How fast the objects move (0 = still). Still objects converge like the rest of the scene; moving ones keep a short, motion-compensated history.',
      min: 0, max: 3, step: 0.05,
      get: () => state.speed,
      set: (v) => (state.speed = v),
      fmt: (v) => (v ? `${v.toFixed(2)}×` : 'paused'),
    },
  ],
});

engine?.onFrame((dt) => {
  if (state.speed === 0) return;
  state.time += dt * state.speed;
  place(state.time);
});
