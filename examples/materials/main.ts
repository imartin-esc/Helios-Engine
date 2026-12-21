import { Scene, Mesh, Material, Camera, Environment, createPlane, createSphere, createBox } from '../shared/helios.ts';
import { runExample } from '../shared/ui.ts';

const scene = new Scene();
scene.environment = Environment.daylight();

scene.add(new Mesh(createPlane(40, 40), new Material({ name: 'ground', baseColor: [0.42, 0.4, 0.38], roughness: 0.9 }), 'ground'));
scene.add(
  new Mesh(createBox(9, 0.12, 4.2), new Material({ name: 'plinth', baseColor: [0.62, 0.6, 0.56], roughness: 0.45 }), 'plinth').setPosition(0, 0.06, 0),
);

const sphere = createSphere(0.38, 40, 28);
const COLS = 6;
const rows: { label: string; make: (t: number) => Material }[] = [
  { label: 'dielectric', make: (t) => new Material({ baseColor: [0.75, 0.12, 0.1], roughness: t }) },
  { label: 'metal', make: (t) => new Material({ baseColor: [0.95, 0.93, 0.88], metallic: 1, roughness: t }) },
  { label: 'glass', make: (t) => new Material({ baseColor: [0.95, 1, 0.97], transmission: 1, ior: 1.5, dispersion: 1, roughness: t * 0.6 }) },
];
const glass: Material[] = [];

rows.forEach((row, r) => {
  for (let c = 0; c < COLS; c++) {
    const t = c / (COLS - 1);
    const x = (c - (COLS - 1) / 2) * 1.0;
    const z = (r - 1) * 1.1;
    const material = row.make(t);
    if (row.label === 'glass') glass.push(material);
    scene.add(new Mesh(sphere, material, `${row.label} r=${t.toFixed(2)}`).setPosition(x, 0.12 + 0.38, z));
  }
});

const camera = new Camera({ position: [3.2, 3.4, 6.4], target: [0, 0.4, 0], fov: 40, autoExposure: true });

runExample({
  title: 'Materials',
  description: 'Roughness sweep (left → right) for plastic, metal and dispersive glass under sun + sky.',
  scene,
  camera,
  dayCycle: { startHours: 15, secondsPerDay: 300, sun: { latitude: 40, dayOfYear: 172, northAzimuth: 2.59 } },
  controls: [
    {
      label: 'Glass dispersion',
      info: 'How strongly the glass splits white light into colours (20 / Abbe number, as in glTF). Real glass is 0.3–0.7. Higher values exaggerate the rainbow fringes on caustics and edges. 0 = no dispersion.',
      min: 0, max: 3, step: 0.05,
      get: () => glass[0].dispersion,
      set: (v) => glass.forEach((m) => (m.dispersion = v)),
      fmt: (v) => v.toFixed(2),
    },
  ],
});
