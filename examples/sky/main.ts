import { Scene, Mesh, Material, Camera, Environment, Clouds, Fog, createPlane, createSphere, createBox } from '../shared/helios.ts';
import { runExample } from '../shared/ui.ts';

// Physically based atmosphere + a sun that follows its real path through a
// summer day at 40° N. The camera looks west-north-west, towards the sunset.
const scene = new Scene();
const env = Environment.daylight();
scene.environment = env;
const SUN = { latitude: 40, dayOfYear: 172, northAzimuth: 2.43 };

// Volumetric cumulus drifting on the wind, and (off until you raise it) ground fog.
const clouds = new Clouds();
clouds.coverage = 0.4;
clouds.wind = [8, 3];
clouds.offset = [2.1, 0.9]; // start with the terrace in sunshine, between cloud shadows
env.clouds = clouds;
const fog = new Fog();
fog.density = 0;
fog.heightFalloff = 12;
env.fog = fog;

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

const camera = new Camera({ position: [0.6, 1.5, 6.5], target: [0, 1.3, 0], fov: 50, autoExposure: true, godRays: 0.8, lensFlare: 0.4, vignette: 0.4 });

const atmo = env.atmosphere!;
let windSpeed = Math.hypot(...clouds.wind);
const windDir = clouds.wind.map((v) => v / windSpeed) as [number, number];
runExample({
  title: 'Sky, clouds & time of day',
  description: 'Physically based atmosphere and volumetric clouds, with a sun that moves through a summer day. God rays, bloom and lens flare around the sun; raise the fog for path-traced light shafts through the colonnade.',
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
    {
      label: 'Cloud cover',
      info: 'Fraction of the sky covered by clouds, from clear (0) to overcast (1). Clouds shade the ground and dim the sky light; thick ones block the sun.',
      min: 0, max: 1, step: 0.01,
      get: () => clouds.coverage,
      set: (v) => (clouds.coverage = v),
      fmt: (v) => `${Math.round(v * 100)}%`,
    },
    {
      label: 'Cloud density',
      info: 'How much light the cloud interiors block (extinction per metre). Low values give thin, wispy, see-through clouds; high values dense cumulus with dark undersides.',
      min: 0.002, max: 0.1, step: 0.001,
      get: () => clouds.density,
      set: (v) => (clouds.density = v),
      fmt: (v) => v.toFixed(3),
    },
    {
      label: 'Cloud base',
      info: 'Altitude of the bottom of the cloud layer above the ground. Fair-weather cumulus sit at about 1–2 km.',
      min: 0.3, max: 6, step: 0.1,
      get: () => clouds.altitude,
      set: (v) => (clouds.altitude = v),
      fmt: (v) => `${v.toFixed(1)} km`,
    },
    {
      label: 'Wind',
      info: 'Wind speed carrying the clouds. Moving clouds keep the image from fully converging; set 0 for a still, noise-free picture.',
      min: 0, max: 60, step: 1,
      get: () => windSpeed,
      set: (v) => { windSpeed = v; clouds.wind = [windDir[0] * v, windDir[1] * v]; },
      fmt: (v) => `${v} m/s`,
    },
    {
      label: 'Fog density',
      info: 'Ground fog. Sunlight scattered in it makes light shafts (god rays) behind the columns, and the distance fades into haze. Visibility is about 3 / density metres.',
      min: 0, max: 0.1, step: 0.001,
      get: () => fog.density,
      set: (v) => (fog.density = v),
      fmt: (v) => (v ? v.toFixed(3) : 'off'),
    },
    {
      label: 'Fog height',
      info: 'How high the fog reaches: its density falls by a factor of e (≈ 2.7) over this height.',
      min: 1, max: 100, step: 1,
      get: () => fog.heightFalloff,
      set: (v) => (fog.heightFalloff = v),
      fmt: (v) => `${v} m`,
    },
    {
      label: 'God rays',
      info: 'Streaks of sunlight fanning out from the sun through gaps in the clouds and between the columns. A screen-space effect: it shows when the sun is on or near the screen. Cheap, unlike fog.',
      min: 0, max: 2, step: 0.05,
      get: () => camera.godRays,
      set: (v) => (camera.godRays = v),
      fmt: (v) => (v ? v.toFixed(2) : 'off'),
    },
    {
      label: 'Bloom',
      info: 'The glow a camera lens spreads around very bright light, such as the sun and its glints on the chrome and gold.',
      min: 0, max: 0.2, step: 0.005,
      get: () => camera.bloom,
      set: (v) => (camera.bloom = v),
      fmt: (v) => (v ? v.toFixed(3) : 'off'),
    },
    {
      label: 'Lens flare',
      info: 'Ghosts and a halo: reflections of the sun between the lens elements, mirrored through the centre of the image. Turn the camera so the sun is on screen.',
      min: 0, max: 1.5, step: 0.05,
      get: () => camera.lensFlare,
      set: (v) => (camera.lensFlare = v),
      fmt: (v) => (v ? v.toFixed(2) : 'off'),
    },
    {
      label: 'Vignette',
      info: 'The natural darkening of a lens towards the corners of the image. 1 is the cos⁴ falloff of a wide-angle lens.',
      min: 0, max: 1, step: 0.05,
      get: () => camera.vignette,
      set: (v) => (camera.vignette = v),
      fmt: (v) => (v ? v.toFixed(2) : 'off'),
    },
  ],
}).then((engine) => engine?.onFrame((dt) => clouds.advance(dt)));
