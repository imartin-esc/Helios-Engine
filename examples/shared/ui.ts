import { Engine, OrbitControls, FlyControls, VERSION, type QualityPreset, type Scene, type Camera, type SunPositionOptions } from './helios.ts';

export interface SliderDef {
  label: string;
  /** Explanation shown by the ⓘ button. */
  info?: string;
  min: number;
  max: number;
  step: number;
  get: () => number;
  set: (v: number) => void;
  fmt?: (v: number) => string;
  /** Value changes by itself (animation): refresh the slider continuously. */
  live?: boolean;
}

export interface ExampleOptions {
  title: string;
  description: string;
  scene: Scene;
  camera: Camera;
  /** Default 'auto': the engine picks a preset from measured frame times. */
  quality?: QualityPreset | 'auto';
  /** Example-specific sliders shown above the renderer settings. */
  controls?: SliderDef[];
  /** Animate the sun through the day (needs scene.environment with a sun). */
  dayCycle?: DayCycleOptions;
}

export interface DayCycleOptions {
  /** Local solar time to start at, in hours. */
  startHours: number;
  /** Real seconds per simulated 24 h day. */
  secondsPerDay: number;
  /** Start with the sun stopped. Default false. */
  paused?: boolean;
  /** Latitude, day of year and which way is north. */
  sun?: SunPositionOptions;
}

/** Boots an example: engine, orbit controls, a settings panel and live stats. */
export async function runExample(opts: ExampleOptions): Promise<Engine | null> {
  const canvas = document.querySelector<HTMLCanvasElement>('canvas#view')!;
  let engine: Engine;
  try {
    engine = await Engine.create(canvas, { scene: opts.scene, camera: opts.camera, quality: opts.quality ?? 'auto' });
  } catch (err) {
    showError(err);
    return null;
  }
  new OrbitControls(opts.camera, canvas);
  const fly = new FlyControls(opts.camera);
  engine.onFrame((dt) => fly.update(dt));
  // Clicking the view takes keyboard focus away from the panel, so WASD and the
  // arrow keys fly the camera instead of nudging the last-used slider.
  canvas.addEventListener('pointerdown', () => (document.activeElement as HTMLElement | null)?.blur?.());
  const cycle = opts.dayCycle ? dayCycleControls(engine, opts.dayCycle) : null;
  buildPanel(engine, { ...opts, controls: [...(cycle?.sliders ?? []), ...(opts.controls ?? [])] }, cycle?.rows ?? []);
  engine.start();
  (window as unknown as { helios: Engine }).helios = engine; // handy for console tinkering
  return engine;
}

function showError(err: unknown): void {
  const div = document.createElement('div');
  div.className = 'error';
  const msg = err instanceof Error ? err.message : String(err);
  div.innerHTML = `<div><h2>Helios could not start</h2><p></p><p>WebGPU is required: Chrome/Edge 113+, Safari 26+, or Firefox 141+.
  On Linux Chrome you may need <code>chrome://flags/#enable-unsafe-webgpu</code> and <code>#enable-vulkan</code>.</p></div>`;
  div.querySelector('p')!.textContent = msg;
  document.body.append(div);
  console.error(err);
}

/**
 * One control row: name, an ⓘ toggle that reveals an explanation (also shown as
 * a hover tooltip), the current value, and the input itself.
 */
function controlRow(name: string, info: string | undefined, input: HTMLElement, value?: HTMLElement): HTMLDivElement {
  const row = document.createElement('div');
  row.className = 'control';
  const head = document.createElement('div');
  head.className = 'control-head';
  const title = document.createElement('span');
  title.className = 'control-name';
  title.textContent = name;
  head.append(title);
  if (info) {
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'info';
    btn.textContent = 'i';
    btn.title = info;
    btn.setAttribute('aria-label', `What does “${name}” do?`);
    btn.setAttribute('aria-expanded', 'false');
    const text = document.createElement('div');
    text.className = 'info-text';
    text.textContent = info;
    text.hidden = true;
    btn.addEventListener('click', () => {
      text.hidden = !text.hidden;
      btn.setAttribute('aria-expanded', String(!text.hidden));
      btn.classList.toggle('open', !text.hidden);
    });
    head.append(btn);
    row.append(head, text);
  } else {
    row.append(head);
  }
  if (value) {
    value.className = 'value';
    head.append(value);
  }
  if (input instanceof HTMLInputElement && input.type === 'range') row.append(input);
  else head.append(input);
  return row;
}

const INFO = {
  timeOfDay:
    'Local solar time (12:00 = noon). The sun follows its real path for the chosen latitude and date. The physically based atmosphere turns the sky orange near sunrise and sunset because the light then travels through much more air, which scatters the blue away.',
  dayLength: 'Real seconds for one simulated 24-hour day, i.e. how fast the sun moves while it is running.',
  pauseSun:
    'Stop or restart the sun (keyboard: P). While it is stopped the image keeps refining towards a clean, converged result, and you can still set the time with the Time of day slider.',
  autoExposure:
    'Meter what is in view and adjust exposure automatically, like your eyes or a camera: shaded interiors brighten, though they still look darker than daylight. Off keeps a fixed exposure, so dusk and night go properly dark. The Exposure slider still applies on top.',
  quality:
    'Loads a preset for all renderer settings below. Auto (the default) measures how long your GPU takes per frame and picks the highest preset that holds 60 fps, stepping down if a heavier view needs it. Low suits integrated GPUs and laptops, High an RTX 4070-class GPU, Ultra is for reference-quality stills. You can still adjust any setting afterwards (pick a preset first, or Auto may change it).',
  blueNoise:
    'Spread the random numbers of neighbouring pixels evenly (blue noise) instead of independently (white noise). Each frame has the same amount of noise, but finer grained, so it looks smoother and the denoiser cleans it up better, especially while moving. Turn it off to compare.',
  giProbes:
    'Irradiance probes: a grid of points around the scene that keep tracing rays and remember the light bouncing around them. Paths that reach Max bounces take the rest of their light from the probes instead of going dark, so Low and Medium trace only 1–2 bounces and rooms are still lit. Glass and mirrors do not use up bounces when probes are on. Off = pure path tracing (Ultra).',
  rasterLighting:
    'Light the scene like a game engine instead of path tracing it (on in Low): sun shadows from shadow maps, bounce light from the probes with screen-space ambient occlusion, and glass that shows the image behind it bent and blurred. Only the probes, clouds, fog, mirrors and lamp shadows trace rays. Much cheaper on slow GPUs, less exact.',
  rasterPrimary:
    'Find the surface each pixel sees first with the GPU rasteriser instead of a traced ray, then trace the light from there (the first step towards the hybrid renderer). Same image, slightly faster; the GPU line below shows the time per pass. Turn it off to compare.',
  reproject:
    'When the camera moves, reuse the image accumulated so far by reprojecting it into the new view instead of starting from black. Only newly revealed areas start from scratch. Turn it off to compare.',
  resolutionScale:
    'Internal render resolution relative to the window. The image is upscaled for display. The biggest performance lever: 50% traces 4× fewer pixels.',
  spp: 'Light paths traced per pixel every frame. More means less noise per frame but lower frame rate. The image keeps refining over time either way.',
  bounces:
    'How many times light may bounce. More bounces give brighter, more accurate indirect light and let light pass through glass (each glass surface costs a bounce). 4–6 is usually enough.',
  denoiseIterations:
    'Passes of the edge-aware denoiser. Each pass doubles the blur radius (up to 31×31 pixels). It blurs within surfaces but stops at edges and fades out as the image converges. 0 shows the raw path-traced image.',
  denoiseStrength:
    'How much brightness or colour difference the denoiser may smooth across, measured in units of estimated noise. Higher is smoother but can wash out fine lighting detail. Lower is sharper but noisier.',
  history:
    'How much past image (in samples) is kept while the camera moves. Higher is smoother, but changes in reflections and lighting lag behind slightly. Doesn’t matter while the camera is still.',
  caustics:
    'Photons shot from the lights each frame to render caustics: light focused through glass onto surfaces, including rainbow dispersion. Without them, caustics from small lights like the sun are almost impossible to find. More photons give cleaner caustics sooner, at some frame-time cost. 0 = off.',
  antialiasing:
    'Smooths jagged edges. Every sample goes through a slightly different point around the pixel and the results are averaged over frames. This is the filter radius in pixels: 0 = off (jagged), 1 = smooth (default), higher = softer. Free: it costs no extra rays.',
  firefly:
    'Caps the brightness of any single light path to remove isolated bright speckles ("fireflies"). Speeds up convergence a lot, but slightly darkens very bright indirect effects. 0 = off (fully physically accurate).',
  exposure: 'Camera exposure in stops: +1 doubles the brightness, −1 halves it. Applied before tonemapping and does not restart rendering.',
  aperture:
    'Lens radius for depth of field. 0 is a pinhole (everything sharp). Larger values blur things that are nearer or farther than the focus distance (the orbit target).',
  fov: 'Vertical field of view. Small values zoom in (telephoto), large values give a wide-angle look.',
};

/** Pause button, sliders and per-frame clock that move the sun through the day. */
function dayCycleControls(engine: Engine, cycle: DayCycleOptions): { sliders: SliderDef[]; rows: HTMLElement[] } {
  const env = () => engine.scene.environment;
  let hours = cycle.startHours;
  let secondsPerDay = Math.max(10, cycle.secondsPerDay);
  let paused = cycle.paused ?? false;
  const apply = () => env().setTimeOfDay(hours, cycle.sun);
  apply();
  engine.onFrame((dt) => {
    if (paused) return;
    hours = (hours + (dt * 24) / secondsPerDay) % 24;
    apply();
  });

  const button = document.createElement('button');
  button.type = 'button';
  button.className = 'toggle';
  const sync = () => {
    button.textContent = paused ? '▶ Resume' : '⏸ Pause';
    button.setAttribute('aria-pressed', String(paused));
  };
  const toggle = () => {
    paused = !paused;
    sync();
  };
  button.addEventListener('click', toggle);
  sync();
  // P toggles too, unless the user is typing in or adjusting a form control.
  window.addEventListener('keydown', (e) => {
    if (e.code !== 'KeyP' || e.repeat || e.ctrlKey || e.metaKey || e.altKey) return;
    const t = e.target;
    if (t instanceof HTMLInputElement || t instanceof HTMLSelectElement || t instanceof HTMLTextAreaElement) return;
    toggle();
  });
  const rows = [controlRow('Sun', INFO.pauseSun, button)];
  const clock = (h: number) => {
    const m = Math.floor(((h % 24) + 24) % 24 * 60);
    return `${String(Math.floor(m / 60)).padStart(2, '0')}:${String(m % 60).padStart(2, '0')}`;
  };
  const sliders: SliderDef[] = [
    {
      label: 'Time of day', info: INFO.timeOfDay, min: 0, max: 24, step: 0.05, live: true,
      get: () => hours,
      set: (v) => { hours = v; apply(); },
      fmt: clock,
    },
    {
      label: 'Day length', info: INFO.dayLength, min: 10, max: 1200, step: 10,
      get: () => secondsPerDay,
      set: (v) => (secondsPerDay = v),
      fmt: (v) => (v >= 60 ? `${+(v / 60).toFixed(1)} min` : `${v} s`),
    },
  ];
  return { sliders, rows };
}

const HUD_HIDDEN_KEY = 'helios-examples-hud-hidden';

/**
 * The panel's Hide button (and the H key) collapse it to a small Settings
 * button, for an unobstructed view. The choice is remembered across pages.
 */
function setupHudToggle(hud: HTMLElement): void {
  const button = hud.querySelector<HTMLButtonElement>('.hud-toggle')!;
  const apply = (hidden: boolean) => {
    hud.classList.toggle('collapsed', hidden);
    button.textContent = hidden ? 'Settings' : 'Hide';
    button.title = hidden ? 'Show the panel (H)' : 'Hide the panel (H)';
    button.setAttribute('aria-expanded', String(!hidden));
  };
  const set = (hidden: boolean) => {
    apply(hidden);
    try { localStorage.setItem(HUD_HIDDEN_KEY, hidden ? '1' : '0'); } catch { /* storage unavailable */ }
  };
  let stored = false;
  try { stored = localStorage.getItem(HUD_HIDDEN_KEY) === '1'; } catch { /* storage unavailable */ }
  apply(stored);
  button.addEventListener('click', () => set(!hud.classList.contains('collapsed')));
  window.addEventListener('keydown', (e) => {
    if (e.code !== 'KeyH' || e.repeat || e.ctrlKey || e.metaKey || e.altKey) return;
    const t = e.target;
    if (t instanceof HTMLInputElement || t instanceof HTMLSelectElement || t instanceof HTMLTextAreaElement) return;
    set(!hud.classList.contains('collapsed'));
  });
}

function buildPanel(engine: Engine, opts: ExampleOptions, extraRows: HTMLElement[] = []): void {
  const hud = document.createElement('div');
  hud.className = 'hud';
  hud.innerHTML = `
    <button type="button" class="hud-toggle" aria-expanded="true" title="Hide the panel (H)">Hide</button>
    <h1></h1>
    <div class="sub"></div>
    <div class="stats"></div>
    <div data-top></div>
    <hr>
    <div data-sliders></div>
    <div class="hint">Drag to orbit · right-drag / shift-drag to pan · wheel to zoom<br>WASD fly · Q/E down/up · arrow keys look · Shift faster${opts.dayCycle ? ' · P pause sun' : ''} · H hide panel<br><a href="../">← all examples</a> · Helios v${VERSION}</div>
  `;
  hud.querySelector('h1')!.textContent = opts.title;
  hud.querySelector('.sub')!.textContent = opts.description;
  document.body.append(hud);
  setupHudToggle(hud);
  const refreshers: (() => void)[] = [];

  // Quality preset + reprojection toggle
  const top = hud.querySelector<HTMLDivElement>('[data-top]')!;
  const quality = document.createElement('select');
  const title = (q: string) => q[0].toUpperCase() + q.slice(1);
  for (const q of ['auto', 'low', 'medium', 'high', 'ultra']) {
    const o = document.createElement('option');
    o.value = q;
    o.textContent = title(q);
    quality.append(o);
  }
  const autoOption = quality.options[0];
  quality.value = engine.quality ?? 'auto';
  quality.addEventListener('change', () => {
    engine.setQuality(quality.value as QualityPreset | 'auto');
    refreshers.forEach((r) => r());
  });
  // Auto shows the preset it chose; the sliders follow every change it makes.
  const showAuto = () => (autoOption.textContent = engine.activePreset ? `Auto (${title(engine.activePreset)})` : 'Auto');
  showAuto();
  engine.onQualityChange(() => {
    showAuto();
    if (engine.quality === 'auto') refreshers.forEach((r) => r());
  });
  const reproject = document.createElement('input');
  reproject.type = 'checkbox';
  reproject.checked = engine.settings.temporalReprojection;
  reproject.addEventListener('change', () => (engine.settings.temporalReprojection = reproject.checked));
  refreshers.push(() => (reproject.checked = engine.settings.temporalReprojection));
  const blue = document.createElement('input');
  blue.type = 'checkbox';
  blue.checked = engine.settings.blueNoise;
  blue.addEventListener('change', () => (engine.settings.blueNoise = blue.checked));
  refreshers.push(() => (blue.checked = engine.settings.blueNoise));
  const raster = document.createElement('input');
  raster.type = 'checkbox';
  raster.checked = engine.settings.primaryVisibility === 'raster';
  raster.addEventListener('change', () => (engine.settings.primaryVisibility = raster.checked ? 'raster' : 'traced'));
  refreshers.push(() => (raster.checked = engine.settings.primaryVisibility === 'raster'));
  const rasterLit = document.createElement('input');
  rasterLit.type = 'checkbox';
  rasterLit.checked = engine.settings.shading === 'raster';
  rasterLit.addEventListener('change', () => (engine.settings.shading = rasterLit.checked ? 'raster' : 'path'));
  refreshers.push(() => (rasterLit.checked = engine.settings.shading === 'raster'));
  top.append(
    controlRow('Quality', INFO.quality, quality),
    controlRow('Temporal reprojection', INFO.reproject, reproject),
    controlRow('Blue noise', INFO.blueNoise, blue),
    controlRow('Raster primary', INFO.rasterPrimary, raster),
    controlRow('Raster lighting', INFO.rasterLighting, rasterLit),
  );
  if (opts.dayCycle) {
    const auto = document.createElement('input');
    auto.type = 'checkbox';
    auto.checked = engine.camera.autoExposure;
    auto.addEventListener('change', () => (engine.camera.autoExposure = auto.checked));
    top.append(controlRow('Auto exposure', INFO.autoExposure, auto));
  }
  top.append(...extraRows);
  const liveRefreshers: (() => void)[] = [];

  const sliders = hud.querySelector<HTMLDivElement>('[data-sliders]')!;
  const defs: SliderDef[] = [
    ...(opts.controls ?? []),
    { label: 'Resolution scale', info: INFO.resolutionScale, min: 0.25, max: 2, step: 0.05, get: () => engine.settings.resolutionScale, set: (v) => (engine.settings.resolutionScale = v), fmt: (v) => `${Math.round(v * 100)}%` },
    { label: 'Samples / frame', info: INFO.spp, min: 1, max: 16, step: 1, get: () => engine.settings.samplesPerPixel, set: (v) => (engine.settings.samplesPerPixel = v) },
    { label: 'Max bounces', info: INFO.bounces, min: 1, max: 16, step: 1, get: () => engine.settings.maxBounces, set: (v) => (engine.settings.maxBounces = v) },
    { label: 'GI probes', info: INFO.giProbes, min: 0, max: 8192, step: 1024, get: () => engine.settings.giProbes, set: (v) => (engine.settings.giProbes = v), fmt: (v) => (v ? String(v) : 'off') },
    { label: 'Denoiser iterations', info: INFO.denoiseIterations, min: 0, max: 5, step: 1, get: () => engine.settings.denoiseIterations, set: (v) => (engine.settings.denoiseIterations = v), fmt: (v) => (v ? String(v) : 'off') },
    { label: 'Denoiser strength', info: INFO.denoiseStrength, min: 0.5, max: 12, step: 0.5, get: () => engine.settings.denoiseStrength, set: (v) => (engine.settings.denoiseStrength = v) },
    { label: 'History while moving', info: INFO.history, min: 1, max: 256, step: 1, get: () => engine.settings.temporalMaxHistory, set: (v) => (engine.settings.temporalMaxHistory = v), fmt: (v) => `${v} spp` },
    { label: 'Caustic photons / frame', info: INFO.caustics, min: 0, max: 2048, step: 16, get: () => Math.round(engine.settings.causticPhotons / 1024), set: (v) => (engine.settings.causticPhotons = v * 1024), fmt: (v) => (v ? `${v}k` : 'off') },
    { label: 'Anti-aliasing', info: INFO.antialiasing, min: 0, max: 2, step: 0.05, get: () => engine.settings.antialiasing, set: (v) => (engine.settings.antialiasing = v), fmt: (v) => (v ? `${v.toFixed(2)} px` : 'off') },
    { label: 'Firefly clamp', info: INFO.firefly, min: 0, max: 100, step: 1, get: () => engine.settings.fireflyClamp, set: (v) => (engine.settings.fireflyClamp = v), fmt: (v) => (v ? String(v) : 'off') },
    { label: 'Exposure (EV)', info: INFO.exposure, min: -4, max: 4, step: 0.1, get: () => engine.camera.exposure, set: (v) => (engine.camera.exposure = v), fmt: (v) => v.toFixed(1) },
    { label: 'Aperture', info: INFO.aperture, min: 0, max: 0.3, step: 0.005, get: () => engine.camera.aperture, set: (v) => (engine.camera.aperture = v), fmt: (v) => v.toFixed(3) },
    { label: 'Field of view', info: INFO.fov, min: 15, max: 100, step: 1, get: () => engine.camera.fov, set: (v) => (engine.camera.fov = v), fmt: (v) => `${v}°` },
  ];
  for (const d of defs) {
    const input = document.createElement('input');
    input.type = 'range';
    Object.assign(input, { min: d.min, max: d.max, step: d.step });
    const out = document.createElement('span');
    const refresh = () => {
      input.value = String(d.get());
      out.textContent = d.fmt ? d.fmt(d.get()) : String(d.get());
    };
    let dragging = false;
    input.addEventListener('pointerdown', () => (dragging = true));
    input.addEventListener('pointerup', () => (dragging = false));
    input.addEventListener('input', () => {
      d.set(Number(input.value));
      refresh();
    });
    refreshers.push(refresh);
    if (d.live) liveRefreshers.push(() => !dragging && refresh());
    refresh();
    sliders.append(controlRow(d.label, d.info, input, out));
  }

  const stats = hud.querySelector<HTMLDivElement>('.stats')!;
  const gpuName = engine.gpu.description;
  let acc = 0;
  engine.onFrame((dt) => {
    liveRefreshers.forEach((r) => r());
    acc += dt;
    if (acc < 0.25) return;
    acc = 0;
    const s = engine.renderer.stats;
    stats.innerHTML =
      `<b>${engine.fps.toFixed(0)}</b> fps  ${engine.frameTime.toFixed(1)} ms\n` +
      `samples <b>${s.samples}</b>${s.converged ? ' (converged)' : ''}\n` +
      `render ${s.renderWidth}×${s.renderHeight}${engine.camera.autoExposure ? ` · auto EV ${s.autoExposureEV >= 0 ? '+' : ''}${s.autoExposureEV.toFixed(1)}` : ''}\n` +
      (s.gpuFrameMs > 0 ? `GPU ${s.gpuFrameMs.toFixed(1)} ms · ${gpuBreakdown(s.gpuPassMs)}\n` : '') +
      `tris ${s.triangles.toLocaleString()} · lights ${s.emissiveTriangles}\n` +
      `bvh ${s.bvhNodes.toLocaleString()} nodes, depth ${s.bvhDepth} (${s.lastBuildMs.toFixed(1)} ms)\n` +
      `${escapeHtml(gpuName)}`;
  });
}

/** The costliest GPU passes, e.g. "trace 11.2 · denoise 2.1 · temporal 1.4". Passes sharing a stem (atrous-0..4) are summed. */
function gpuBreakdown(ms: Record<string, number>): string {
  const names: Record<string, string> = { pathtrace: 'trace', atrous: 'denoise', lighttrace: 'caustics', visibility: 'raster' };
  const sums = new Map<string, number>();
  for (const [label, t] of Object.entries(ms)) {
    const stem = label.replace(/-\d+$/, '');
    const name = names[stem] ?? stem;
    sums.set(name, (sums.get(name) ?? 0) + t);
  }
  return [...sums].sort((a, b) => b[1] - a[1]).slice(0, 3).map(([n, t]) => `${n} ${t.toFixed(1)}`).join(' · ');
}

function escapeHtml(s: string): string {
  return s.replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[c]!);
}
