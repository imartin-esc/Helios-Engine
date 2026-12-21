import { Scene, Mesh, Material, Camera, Environment, createPlane, createSphere, createBox } from '../shared/helios.ts';
import { runExample } from '../shared/ui.ts';

// Physically based atmosphere + a sun that follows its real path through a
// summer day at 40° N. The camera looks west-north-west, towards the sunset.
const scene = new Scene();
const env = Environment.daylight();
scene.environment = env;
const SUN = { latitude: 40, dayOfYear: 172, northAzimuth: 2.43 };

const ground = new Material({ name: 'grass-ish ground', baseColor: [0.22, 0.24, 0.17], roughness: 0.95 });
const stone = new Material({ name: 'stone', baseColor: [0.6, 0.57, 0.52], roughness: 0.7 });
const white = new Material({ name: 'white plaster', baseColor: [0.8, 0.8, 0.78], roughness: 0.6 });
const chrome = new Material({ name: 'chrome', baseColor: [0.95, 0.95, 0.95], metallic: 1, roughness: 0.04 });
const gold = new Material({ name: 'gold', baseColor: [1.0, 0.78, 0.34], metallic: 1, roughness: 0.25 });
const red = new Material({ name: 'red plastic', baseColor: [0.7, 0.08, 0.06], roughness: 0.3 });
const glass = new Material({ name: 'glass', baseColor: [1, 1, 1], transmission: 1, ior: 1.5, dispersion: 0.6, roughness: 0 });

scene.add(new Mesh(createPlane(400, 400), ground, 'ground'));
scene.add(new Mesh(createBox(7, 0.2, 5), stone, 'terrace').setPosition(0, 0.1, 0));

// A colonnade: long shadows at sunrise and sunset.
for (let i = 0; i < 5; i++) {
  scene.add(new Mesh(createBox(0.35, 3, 0.35), white, `column ${i}`).setPosition(-3 + i * 1.5, 1.7, -2.1));
}
scene.add(new Mesh(createBox(7.4, 0.3, 0.7), white, 'lintel').setPosition(0, 3.35, -2.1));

const sphere = createSphere(0.5, 48, 32);
scene.add(new Mesh(sphere, glass, 'glass sphere').setPosition(-1.4, 0.7, 0.6));
scene.add(new Mesh(sphere, chrome, 'chrome sphere').setPosition(0, 0.7, 0.2));
scene.add(new Mesh(sphere, red, 'red sphere').setPosition(1.4, 0.7, 0.6));
scene.add(new Mesh(createBox(0.7, 0.7, 0.7), gold, 'gold cube').setPosition(2.6, 0.55, -0.6).setRotation(0, 0.6, 0));

const camera = new Camera({ position: [0.6, 1.5, 6.5], target: [0, 1.3, 0], fov: 50, autoExposure: true });

const atmo = env.atmosphere!;
runExample({
  title: 'Sky & time of day',
  description: 'Physically based atmosphere with a sun that moves through a summer day. Watch the sky and light warm up at sunrise and sunset.',
  scene,
  camera,
  quality: 'high',
  dayCycle: { startHours: 17.2, secondsPerDay: 300, sun: SUN },
  controls: [
    {
      label: 'Haze (turbidity)',
      info: 'Amount of haze, dust and pollution in the air (Mie scattering). 1 is a very clear day. Higher values give a whiter sky, a bright glow around the sun and deeper orange-red sunsets.',
      min: 0, max: 10, step: 0.1,
      get: () => atmo.turbidity,
      set: (v) => (atmo.turbidity = v),
      fmt: (v) => v.toFixed(1),
    },
    {
      label: 'Sun size',
      info: 'Angular radius of the sun disk. The real sun is about 0.27°. A larger sun gives softer shadow edges and a bigger disk in the sky.',
      min: 0.27, max: 3, step: 0.01,
      get: () => (env.sunAngularRadius * 180) / Math.PI,
      set: (v) => (env.sunAngularRadius = (v * Math.PI) / 180),
      fmt: (v) => `${v.toFixed(2)}°`,
    },
  ],
});
