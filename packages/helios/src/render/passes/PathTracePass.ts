import { pathtraceWGSL, PATHTRACE_WORKGROUP, LIGHTTRACE_WORKGROUP } from '../../shaders/pathtrace.wgsl.ts';
import type { CompiledScene } from '../../scene/Scene.ts';
import type { Camera } from '../../scene/Camera.ts';
import type { Environment } from '../../scene/Environment.ts';
import type { RenderSettings } from '../RenderSettings.ts';
import type { FrameBuffers } from '../FrameBuffers.ts';
import { createComputePipeline, bufferKey } from '../gpuUtil.ts';
import { TextureArrayBuilder, type TextureArray } from '../TextureArray.ts';
import type { Texture } from '../../scene/Texture.ts';
import { VisibilityPass } from './VisibilityPass.ts';
import { ShadowPass } from './ShadowPass.ts';
import { RasterLighting } from './RasterLighting.ts';
import { ProbeVolume, probeBounds } from '../ProbeVolume.ts';
import { TRIANGLE_FLOATS, INSTANCE_NODES } from '../../scene/Scene.ts';
import { BVH_NODE_FLOATS } from '../../accel/BVH.ts';
import { blueNoiseTexels, BLUE_NOISE_SIZE, BLUE_NOISE_CHANNELS } from '../blueNoise.ts';

const UNIFORM_SIZE = 240;
/** Leading random numbers of each camera sample drawn from blue noise (pixel jitter, lens and the first bounces). */
export const BLUE_NOISE_DIMS = 16;
const MAX_PHOTONS = 65535 * LIGHTTRACE_WORKGROUP;

export interface PathTraceFrame {
  camera: Camera;
  environment: Environment;
  settings: RenderSettings;
  /** Frames traced since the renderer started (decorrelates random numbers). */
  frameIndex: number;
  seed: number;
  /** Sky radiance LUT and cloud panorama from the atmosphere pass (bound even when the gradient sky is used). */
  skyView: GPUBuffer;
  /** Cloud and fog uniforms, cloud noise and its sampler (from the atmosphere pass). */
  volumes: { uniforms: GPUBuffer; noise: GPUTextureView; sampler: GPUSampler };
}

/** Scenes up to this size (all buffers) upload in one go. */
const SYNC_UPLOAD_BYTES = 64 << 20;
/** Larger scenes upload in pieces of this size, one at a time. */
const UPLOAD_CHUNK_BYTES = 32 << 20;

/**
 * Compute pass that traces full paths from the camera, writing this frame's
 * radiance and a primary-hit G-buffer. In the hybrid pipeline this becomes the
 * "secondary rays" pass fed by a rasterised G-buffer.
 */
export class PathTracePass {
  readonly device: GPUDevice;
  private pipeline: GPUComputePipeline | null = null;
  private lightPipeline: GPUComputePipeline | null = null;
  private probeTracePipeline: GPUComputePipeline | null = null;
  private probeIrradiancePipeline: GPUComputePipeline | null = null;
  private probeDistancePipeline: GPUComputePipeline | null = null;
  private readonly probes: ProbeVolume;
  private readonly shadows: ShadowPass;
  private readonly rasterLighting: RasterLighting;
  /** Whole scene box (BVH root): everything that can cast a shadow. */
  private fullBounds: Float32Array | null = null;
  private volumeEntries: GPUBindGroupEntry[] = [];
  /** Scene bounds (min xyz, max xyz) from the BVH root, for fitting the probe grid. */
  private sceneBounds: Float32Array | null = null;
  private readonly uniformBuffer: GPUBuffer;
  private readonly uniformData = new ArrayBuffer(UNIFORM_SIZE);
  private readonly f32 = new Float32Array(this.uniformData);
  private readonly u32 = new Uint32Array(this.uniformData);

  private triangleBuffer: GPUBuffer | null = null;
  private bvhBuffer: GPUBuffer | null = null;
  private materialBuffer: GPUBuffer | null = null;
  private lightBuffer: GPUBuffer | null = null;
  private casterBuffer: GPUBuffer | null = null;
  private casterData = new Float32Array(4);
  private lightPower = 0;
  private readonly bindGroups = new Map<string, GPUBindGroup>();
  private destroyed = false;
  private readonly textureBuilder: TextureArrayBuilder;
  private textures: TextureArray;
  /** Identity of the uploaded texture set: texture ids + max size. */
  private textureKey = '';
  private readonly textureSampler: GPUSampler;
  private readonly blueNoise: GPUTexture;
  private readonly blueNoiseView: GPUTextureView;
  private readonly visibility: VisibilityPass;
  private direct: GPUTexture | null = null;
  private directView: GPUTextureView | null = null;
  /** Light the camera saw straight from a source last frame (pre-exposure, rgba32float, render size): the lens flare's input. */
  get directLight(): GPUTexture | null {
    return this.direct;
  }
  /** This frame's anti-aliasing point for the raster view (pixels, 0.5 = centre). */
  private jitter: [number, number] = [0.5, 0.5];

  triangleCount = 0;
  lightCount = 0;
  private staticTriangles = 0;
  private instanceCount = 0;
  private instanceBase = 0;

  constructor(device: GPUDevice) {
    this.device = device;
    this.uniformBuffer = device.createBuffer({
      label: 'pathtrace-uniforms',
      size: UNIFORM_SIZE,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this.textureBuilder = new TextureArrayBuilder(device);
    this.textures = this.textureBuilder.empty();
    // Wrapping is done in the shader (per texture); 'repeat' keeps bilinear taps seamless for the common case.
    this.textureSampler = device.createSampler({
      label: 'material-textures', magFilter: 'linear', minFilter: 'linear', mipmapFilter: 'linear',
      addressModeU: 'repeat', addressModeV: 'repeat',
    });
    this.blueNoise = device.createTexture({
      label: 'blue-noise', size: [BLUE_NOISE_SIZE, BLUE_NOISE_SIZE], format: 'rgba32float',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
    device.queue.writeTexture(
      { texture: this.blueNoise }, blueNoiseTexels(),
      { bytesPerRow: BLUE_NOISE_SIZE * BLUE_NOISE_CHANNELS * 4 }, [BLUE_NOISE_SIZE, BLUE_NOISE_SIZE],
    );
    this.blueNoiseView = this.blueNoise.createView();
    this.visibility = new VisibilityPass(device);
    this.probes = new ProbeVolume(device);
    this.shadows = new ShadowPass(device);
    this.rasterLighting = new RasterLighting(device);
  }

  async init(): Promise<void> {
    [this.pipeline, this.lightPipeline, this.probeTracePipeline, this.probeIrradiancePipeline, this.probeDistancePipeline] = await Promise.all([
      createComputePipeline(this.device, 'pathtrace', pathtraceWGSL, 'main'),
      createComputePipeline(this.device, 'lighttrace', pathtraceWGSL, 'lightTrace'),
      createComputePipeline(this.device, 'probe-trace', pathtraceWGSL, 'probeTrace'),
      createComputePipeline(this.device, 'probe-irradiance', pathtraceWGSL, 'probeIrradianceUpdate'),
      createComputePipeline(this.device, 'probe-distance', pathtraceWGSL, 'probeDistanceUpdate'),
      this.textureBuilder.init(),
      this.visibility.init(),
      this.shadows.init(),
      this.rasterLighting.init(),
    ]);
  }

  /**
   * Upload a freshly compiled scene (geometry, BVH, materials, lights).
   * Scenes up to {@link SYNC_UPLOAD_BYTES} are installed immediately (returns
   * undefined). Larger ones upload in pieces, each awaited, and are installed
   * when complete (returns a promise); the previous scene stays in use until
   * then. Firefox loses the device ("Out of memory") when a few hundred MB
   * are in flight to the GPU at once. A changed set of textures always
   * uploads in the background (images are resampled and mipmapped first).
   */
  uploadScene(scene: CompiledScene, maxTextureSize: number): Promise<void> | undefined {
    const textureKey = textureSetKey(scene.textures, maxTextureSize);
    const newTextures = textureKey !== this.textureKey;
    const parts = { triangles: scene.triangles, casters: scene.casters, bvh: scene.bvhNodes, lights: scene.lights };
    const total = Object.values(parts).reduce((n, d) => n + d.byteLength, 0);
    const buffers = Object.fromEntries(Object.entries(parts).map(([label, d]) => [label, this.device.createBuffer({
      label, size: Math.max(16, Math.ceil(d.byteLength / 4) * 4), usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    })])) as Record<keyof typeof parts, GPUBuffer>;
    if (total <= SYNC_UPLOAD_BYTES && !newTextures) {
      for (const k of Object.keys(parts) as (keyof typeof parts)[]) this.device.queue.writeBuffer(buffers[k], 0, parts[k]);
      this.installScene(scene, buffers);
      return undefined;
    }
    return (async () => {
      let textures: TextureArray | null = null;
      if (newTextures) {
        textures = await this.textureBuilder.build(scene.textures, maxTextureSize, () => this.destroyed);
      }
      for (const k of Object.keys(parts) as (keyof typeof parts)[]) {
        const d = parts[k];
        for (let o = 0; o < d.byteLength; o += UPLOAD_CHUNK_BYTES) {
          if (this.destroyed) break;
          this.device.queue.writeBuffer(buffers[k], o, d.buffer, d.byteOffset + o, Math.min(UPLOAD_CHUNK_BYTES, d.byteLength - o));
          await this.device.queue.onSubmittedWorkDone();
        }
      }
      if (this.destroyed) {
        for (const b of Object.values(buffers)) b.destroy();
        textures?.texture.destroy();
        return;
      }
      if (textures) {
        this.textures.texture.destroy();
        this.textures = textures;
        this.textureKey = textureKey;
      }
      this.installScene(scene, buffers);
    })();
  }

  private installScene(scene: CompiledScene, b: { triangles: GPUBuffer; casters: GPUBuffer; bvh: GPUBuffer; lights: GPUBuffer }): void {
    // Work already submitted keeps the old buffers alive until it finishes.
    this.triangleBuffer?.destroy();
    this.bvhBuffer?.destroy();
    this.lightBuffer?.destroy();
    this.casterBuffer?.destroy();
    this.triangleBuffer = b.triangles;
    this.bvhBuffer = b.bvh;
    this.lightBuffer = b.lights;
    this.casterBuffer = b.casters;
    this.casterData = scene.casters;
    this.staticTriangles = scene.staticTriangleCount;
    this.instanceCount = scene.instances.length;
    this.instanceBase = scene.instanceBase;
    this.sceneBounds = scene.triangleCount > 0 ? probeBounds(scene.triangles, scene.triangleCount, TRIANGLE_FLOATS) : null;
    this.fullBounds = scene.triangleCount > 0 ? scene.bounds.slice() : null;
    this.lightPower = scene.lightPower;
    this.uploadMaterials(scene.materials);
    this.triangleCount = scene.triangleCount;
    this.lightCount = scene.lightCount;
    this.bindGroups.clear();
  }

  /**
   * After Scene.update: upload the moved dynamic meshes' triangles, every
   * instance record (motion resets to none once a mesh stops), and the glass
   * bounding spheres the caustic photons aim at.
   */
  updateDynamic(scene: CompiledScene, ranges: [number, number][]): void {
    if (!this.triangleBuffer || !this.bvhBuffer || this.instanceCount === 0) return;
    const T = TRIANGLE_FLOATS * 4;
    for (const [first, count] of ranges) {
      this.device.queue.writeBuffer(this.triangleBuffer, first * T, scene.triangles.buffer, scene.triangles.byteOffset + first * T, count * T);
    }
    const N = BVH_NODE_FLOATS * 4;
    this.device.queue.writeBuffer(this.bvhBuffer, this.instanceBase * N, scene.bvhNodes.buffer, scene.bvhNodes.byteOffset + this.instanceBase * N, this.instanceCount * INSTANCE_NODES * N);
    if (this.casterBuffer && scene.casters.byteLength <= this.casterBuffer.size) this.device.queue.writeBuffer(this.casterBuffer, 0, scene.casters);
    this.casterData = scene.casters;
    this.fullBounds = scene.bounds.slice();
  }

  uploadMaterials(data: Float32Array<ArrayBuffer>): void {
    if (this.materialBuffer && this.materialBuffer.size === data.byteLength) {
      this.device.queue.writeBuffer(this.materialBuffer, 0, data);
      return;
    }
    this.materialBuffer?.destroy();
    this.materialBuffer = this.createStorage('materials', data);
    this.bindGroups.clear();
  }

  encode(encoder: GPUCommandEncoder, fb: FrameBuffers, f: PathTraceFrame): void {
    if (!this.pipeline || !this.lightPipeline || !this.triangleBuffer) return;
    const raster = f.settings.primaryVisibility === 'raster';
    this.jitter = antialiasingPoint(f.frameIndex, Math.max(0, f.settings.antialiasing));
    // Primary visibility by rasterisation (both views drawn even when unused, so the bindings stay valid).
    const rasterLit = f.settings.shading === 'raster';
    this.visibility.encode(encoder, this.triangleBuffer, this.materialBuffer!, raster || rasterLit ? this.triangleCount : 0, f.camera, fb.width, fb.height, this.jitter, rasterLit);
    const photons = this.writeUniforms(f, fb.width, fb.height);
    if (rasterLit && this.fullBounds && this.sceneBounds) {
      const env = f.environment;
      const sunOn = env.sunRadiance[0] + env.sunRadiance[1] + env.sunRadiance[2] > 0;
      // Shadows reach the far corner of the detailed part of the scene (at most 400 m).
      const b = this.sceneBounds, p = f.camera.position;
      let far = 1;
      for (let k = 0; k < 8; k++) {
        far = Math.max(far, Math.hypot((k & 1 ? b[3] : b[0]) - p[0], (k & 2 ? b[4] : b[1]) - p[1], (k & 4 ? b[5] : b[2]) - p[2]));
      }
      this.shadows.encode(
        encoder, sunOn, this.triangleBuffer, this.materialBuffer!, this.triangleCount, f.camera, fb.width / fb.height,
        env.sunDirection, this.fullBounds, Math.min(far, 400), Math.max(256, f.settings.shadowMapSize | 0),
      );
    }
    const shared = [
      { binding: 0, resource: { buffer: this.uniformBuffer } },
      { binding: 1, resource: { buffer: this.triangleBuffer } },
      { binding: 2, resource: { buffer: this.bvhBuffer! } },
      { binding: 3, resource: { buffer: this.materialBuffer! } },
      { binding: 4, resource: { buffer: this.lightBuffer! } },
    ];
    const volumeEntries: GPUBindGroupEntry[] = this.volumeEntries = [
      { binding: 10, resource: { buffer: f.volumes.uniforms } },
      { binding: 11, resource: f.volumes.noise },
      { binding: 12, resource: f.volumes.sampler },
      { binding: 13, resource: this.textures.view },
      { binding: 14, resource: this.textureSampler },
      { binding: 15, resource: this.blueNoiseView },
    ];
    if (this.bindGroups.size > 16) this.bindGroups.clear();

    // 0. Probe volume: trace and update the irradiance probes (read by the camera pass).
    this.encodeProbes(encoder, f, shared);

    // 1. Light tracing: splat caustics into fb.caustic.
    encoder.clearBuffer(fb.caustic);
    if (photons > 0) {
      const lkey = 'light|' + bufferKey(fb.caustic);
      let lbg = this.bindGroups.get(lkey);
      if (!lbg) {
        lbg = this.device.createBindGroup({
          label: 'lighttrace-bg',
          layout: this.lightPipeline.getBindGroupLayout(0),
          entries: [...shared, ...volumeEntries, { binding: 7, resource: { buffer: this.casterBuffer! } }, { binding: 8, resource: { buffer: fb.caustic } }],
        });
        this.bindGroups.set(lkey, lbg);
      }
      const lp = encoder.beginComputePass({ label: 'lighttrace' });
      lp.setPipeline(this.lightPipeline);
      lp.setBindGroup(0, lbg);
      lp.dispatchWorkgroups(Math.ceil(photons / LIGHTTRACE_WORKGROUP));
      lp.end();
    }

    // 2. Camera paths (+ G-buffer); adds the caustic splats into 'current'.
    if (!this.direct || this.direct.width !== fb.width || this.direct.height !== fb.height) {
      this.direct?.destroy();
      this.direct = this.device.createTexture({
        label: `direct-light-${fb.width}x${fb.height}`, size: [fb.width, fb.height], format: 'rgba32float',
        usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING,
      });
      this.directView = this.direct.createView();
    }
    const pr = this.probes;
    const key = 'camera|' + bufferKey(fb.current, fb.gbufferCurrent, fb.caustic, f.skyView) + `|${this.visibility.generation}|${pr.generation}|${pr.parity}|${this.direct.label}`;
    let bg = this.bindGroups.get(key);
    if (!bg) {
      bg = this.device.createBindGroup({
        label: 'pathtrace-bg',
        layout: this.pipeline.getBindGroupLayout(0),
        entries: [
          ...shared,
          { binding: 5, resource: { buffer: fb.current } },
          { binding: 6, resource: { buffer: fb.gbufferCurrent } },
          { binding: 8, resource: { buffer: fb.caustic } },
          { binding: 9, resource: { buffer: f.skyView } },
          ...volumeEntries,
          { binding: 16, resource: this.visibility.centre!.view },
          { binding: 17, resource: this.visibility.jittered!.view },
          ...this.probeEntries(pr.parity),
          { binding: 25, resource: this.directView! },
        ],
      });
      this.bindGroups.set(key, bg);
    }
    if (rasterLit && this.rasterLighting.ready) {
      const entries: GPUBindGroupEntry[] = [
        ...shared,
        { binding: 5, resource: { buffer: fb.current } },
        { binding: 6, resource: { buffer: fb.gbufferCurrent } },
        { binding: 8, resource: { buffer: fb.caustic } },
        { binding: 9, resource: { buffer: f.skyView } },
        ...volumeEntries,
        { binding: 16, resource: this.visibility.centre!.view },
        { binding: 17, resource: this.visibility.jittered!.view },
        ...this.probeEntries(pr.parity),
        { binding: 25, resource: this.directView! },
        { binding: 26, resource: this.shadows.view! },
        { binding: 27, resource: this.shadows.sampler },
        { binding: 28, resource: { buffer: this.shadows.uniforms } },
        { binding: 29, resource: this.visibility.glass!.view },
      ];
      this.rasterLighting.encode(encoder, fb.width, fb.height, entries, `${key}|${this.shadows.generation}|${bufferKey(f.volumes.uniforms)}|${this.textureKey}`);
      return;
    }
    const pass = encoder.beginComputePass({ label: 'pathtrace' });
    pass.setPipeline(this.pipeline);
    pass.setBindGroup(0, bg);
    pass.dispatchWorkgroups(Math.ceil(fb.width / PATHTRACE_WORKGROUP), Math.ceil(fb.height / PATHTRACE_WORKGROUP));
    pass.end();
  }

  /** Probe uniforms, atlas (this frame's or last frame's) and sampler. */
  private probeEntries(atlas: number): GPUBindGroupEntry[] {
    const pr = this.probes;
    return [
      { binding: 18, resource: { buffer: pr.uniforms } },
      { binding: 19, resource: pr.irradianceViews[atlas] },
      { binding: 20, resource: pr.distanceViews[atlas] },
      { binding: 21, resource: pr.sampler },
    ];
  }

  private encodeProbes(encoder: GPUCommandEncoder, f: PathTraceFrame, shared: GPUBindGroupEntry[]): void {
    const pr = this.probes;
    const s = f.settings;
    // Raster lighting takes all its bounce light from the probes: always on there.
    const budget = s.shading === 'raster' ? Math.max(1024, s.giProbes | 0) : Math.max(0, s.giProbes | 0);
    pr.configure(this.sceneBounds, budget, s.probeRays);
    pr.beginFrame();
    if (!pr.enabled) return;
    const cur = pr.parity, prev = cur ^ 1;
    const key = `probes|${bufferKey(f.skyView)}|${pr.generation}|${cur}`;
    let groups = this.bindGroups.get(key) as unknown as GPUBindGroup[] | undefined;
    if (!groups) {
      groups = [
        this.device.createBindGroup({
          label: 'probe-trace-bg', layout: this.probeTracePipeline!.getBindGroupLayout(0),
          entries: [...shared, { binding: 9, resource: { buffer: f.skyView } }, ...this.volumeEntries, ...this.probeEntries(prev), { binding: 22, resource: { buffer: pr.rays! } }],
        }),
        this.device.createBindGroup({
          label: 'probe-irradiance-bg', layout: this.probeIrradiancePipeline!.getBindGroupLayout(0),
          entries: [
            { binding: 18, resource: { buffer: pr.uniforms } }, { binding: 19, resource: pr.irradianceViews[prev] },
            { binding: 22, resource: { buffer: pr.rays! } }, { binding: 23, resource: pr.irradianceViews[cur] },
          ],
        }),
        this.device.createBindGroup({
          label: 'probe-distance-bg', layout: this.probeDistancePipeline!.getBindGroupLayout(0),
          entries: [
            { binding: 18, resource: { buffer: pr.uniforms } }, { binding: 20, resource: pr.distanceViews[prev] },
            { binding: 22, resource: { buffer: pr.rays! } }, { binding: 24, resource: pr.distanceViews[cur] },
          ],
        }),
      ];
      this.bindGroups.set(key, groups as unknown as GPUBindGroup);
    }
    const pass = encoder.beginComputePass({ label: 'probes' });
    pass.setPipeline(this.probeTracePipeline!);
    pass.setBindGroup(0, groups[0]);
    pass.dispatchWorkgroups(Math.ceil((pr.count * pr.rayCount) / 64));
    pass.setPipeline(this.probeIrradiancePipeline!);
    pass.setBindGroup(0, groups[1]);
    pass.dispatchWorkgroups(pr.count);
    pass.setPipeline(this.probeDistancePipeline!);
    pass.setBindGroup(0, groups[2]);
    pass.dispatchWorkgroups(pr.count);
    pass.end();
  }

  /**
   * Probability of emitting a caustic photon from the sun rather than from
   * emissive triangles, ∝ sun power through the caster disks (mirrors
   * photonPlane / casterRadius in the shader).
   */
  private sunPhotonProbability(env: Environment, sunRadiance: number[]): number {
    const casters = this.casterData;
    const count = casters.length / 4 - 1;
    if (env.sunIntensity <= 0 || count <= 0) return 0;
    const d = env.sunDirection;
    const proj = (j: number) => casters[j * 4] * d[0] + casters[j * 4 + 1] * d[1] + casters[j * 4 + 2] * d[2];
    let plane = -Infinity;
    for (let j = 1; j <= count; j++) plane = Math.max(plane, proj(j) + 1.5 * casters[j * 4 + 3]);
    const sinMax = Math.sin(env.sunAngularRadius);
    let total = 0;
    for (let j = 1; j <= count; j++) {
      const rj = casters[j * 4 + 3];
      const r = rj + (plane - proj(j) + rj) * sinMax;
      total += r * r;
    }
    const solidAngle = 2 * Math.PI * (1 - Math.cos(env.sunAngularRadius));
    const c = sunRadiance;
    const sunPower = (0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]) * solidAngle * Math.PI * total;
    if (sunPower <= 0) return 0;
    return sunPower / (sunPower + this.lightPower);
  }

  /** Writes the frame uniforms; returns the number of caustic photons to trace. */
  private writeUniforms(f: PathTraceFrame, width: number, height: number): number {
    const { camera, environment: env, settings } = f;
    const { right, up, forward } = camera.basis();
    const F = this.f32, U = this.u32;
    F.set(camera.position, 0); U[3] = f.frameIndex;
    F.set(right, 4); U[7] = Math.max(1, settings.samplesPerPixel | 0);
    F.set(up, 8); U[11] = Math.max(1, settings.maxBounces | 0);
    F.set(forward, 12); F[15] = Math.tan((camera.fov * Math.PI) / 360);
    U[16] = width; U[17] = height; U[18] = this.lightCount; U[19] = this.triangleCount;
    const sunRadiance = env.sunRadiance;
    const sunOn = sunRadiance[0] + sunRadiance[1] + sunRadiance[2] > 0;
    F.set(env.sunDirection, 20);
    F[23] = sunOn ? Math.cos(env.sunAngularRadius) : 1;
    F.set(sunRadiance, 24); F[27] = camera.aperture;
    F.set(env.skyZenith, 28); F[31] = camera.effectiveFocusDistance;
    F.set(env.skyHorizon, 32); U[35] = f.seed;
    F.set(env.groundColor, 36); F[39] = env.intensity;
    const sunProb = sunOn ? this.sunPhotonProbability(env, sunRadiance) : 0;
    const hasEmitters = sunProb > 0 || (this.lightCount > 0 && this.lightPower > 0);
    const hasCasters = this.casterData.length > 4;
    const photons = hasEmitters && hasCasters ? Math.min(MAX_PHOTONS, Math.max(0, settings.causticPhotons | 0)) : 0;
    const tanHalf = F[15];
    F[40] = settings.fireflyClamp; U[41] = Math.max(1, settings.russianRouletteDepth | 0);
    U[42] = photons; U[43] = this.casterData.length / 4 - 1;
    F[44] = sunProb; F[45] = this.lightPower;
    F[46] = ((2 * tanHalf * (width / height)) / width) * ((2 * tanHalf) / height);
    F[47] = Math.max(0, settings.antialiasing);
    F.set(env.atmosphere ? env.nightSky : [0, 0, 0], 48); U[51] = env.atmosphere ? 1 : 0;
    U[52] = settings.blueNoise ? BLUE_NOISE_DIMS : 0;
    U[53] = settings.primaryVisibility === 'raster' ? 1 : 0;
    U[56] = this.instanceCount; U[57] = this.instanceBase; U[58] = this.staticTriangles;
    F[54] = this.jitter[0]; F[55] = this.jitter[1];
    this.device.queue.writeBuffer(this.uniformBuffer, 0, this.uniformData);
    return photons;
  }

  private createStorage(label: string, data: Float32Array<ArrayBuffer>): GPUBuffer {
    const buffer = this.device.createBuffer({
      label,
      size: Math.max(16, data.byteLength),
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    this.device.queue.writeBuffer(buffer, 0, data);
    return buffer;
  }

  destroy(): void {
    this.destroyed = true;
    for (const b of [this.uniformBuffer, this.triangleBuffer, this.bvhBuffer, this.materialBuffer, this.lightBuffer, this.casterBuffer]) {
      b?.destroy();
    }
    this.textures.texture.destroy();
    this.blueNoise.destroy();
    this.visibility.destroy();
    this.probes.destroy();
    this.direct?.destroy();
    this.shadows.destroy();
    this.rasterLighting.destroy();
  }
}

/** Halton(2, 3) point i (i ≥ 1), in [0, 1)². */
function halton(i: number): [number, number] {
  const radical = (n: number, b: number) => {
    let f = 1, r = 0;
    for (; n > 0; n = Math.floor(n / b)) { f /= b; r += f * (n % b); }
    return r;
  };
  return [radical(i, 2), radical(i, 3)];
}

/** Sample of the tent filter on [-1, 1] (as tentSample in the shader). */
function tentSample(u: number): number {
  const t = 2 * u;
  return t < 1 ? Math.sqrt(t) - 1 : 1 - Math.sqrt(Math.max(0, 2 - t));
}

/**
 * Anti-aliasing point of frame i for the raster view, in pixels from the
 * pixel's corner: a Halton sequence over frames, shaped by the same tent
 * filter as the traced samples so the converged image is the same.
 */
export function antialiasingPoint(frame: number, radius: number): [number, number] {
  const [a, b] = halton((frame % 1024) + 1);
  return [0.5 + tentSample(a) * radius, 0.5 + tentSample(b) * radius];
}

const textureIds = new WeakMap<Texture, number>();
let nextTextureId = 1;

function textureSetKey(textures: Texture[], maxSize: number): string {
  if (!textures.length) return '';
  const ids = textures.map((t) => {
    let id = textureIds.get(t);
    if (id === undefined) textureIds.set(t, (id = nextTextureId++));
    return id;
  });
  return `${TextureArrayBuilder.layerSize(textures, maxSize)}:${ids.join(',')}`;
}
