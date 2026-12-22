import { pathtraceWGSL, PATHTRACE_WORKGROUP, LIGHTTRACE_WORKGROUP } from '../../shaders/pathtrace.wgsl.ts';
import type { CompiledScene } from '../../scene/Scene.ts';
import type { Camera } from '../../scene/Camera.ts';
import type { Environment } from '../../scene/Environment.ts';
import type { RenderSettings } from '../RenderSettings.ts';
import type { FrameBuffers } from '../FrameBuffers.ts';
import { createComputePipeline, bufferKey } from '../gpuUtil.ts';

const UNIFORM_SIZE = 208;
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

/**
 * Compute pass that traces full paths from the camera, writing this frame's
 * radiance and a primary-hit G-buffer. In the hybrid pipeline this becomes the
 * "secondary rays" pass fed by a rasterised G-buffer.
 */
export class PathTracePass {
  readonly device: GPUDevice;
  private pipeline: GPUComputePipeline | null = null;
  private lightPipeline: GPUComputePipeline | null = null;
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

  triangleCount = 0;
  lightCount = 0;

  constructor(device: GPUDevice) {
    this.device = device;
    this.uniformBuffer = device.createBuffer({
      label: 'pathtrace-uniforms',
      size: UNIFORM_SIZE,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
  }

  async init(): Promise<void> {
    [this.pipeline, this.lightPipeline] = await Promise.all([
      createComputePipeline(this.device, 'pathtrace', pathtraceWGSL, 'main'),
      createComputePipeline(this.device, 'lighttrace', pathtraceWGSL, 'lightTrace'),
    ]);
  }

  /** Upload a freshly compiled scene (geometry, BVH, materials, lights). */
  uploadScene(scene: CompiledScene): void {
    this.triangleBuffer?.destroy();
    this.bvhBuffer?.destroy();
    this.lightBuffer?.destroy();
    this.casterBuffer?.destroy();
    this.triangleBuffer = this.createStorage('triangles', scene.triangles);
    this.casterBuffer = this.createStorage('casters', scene.casters);
    this.casterData = scene.casters;
    this.lightPower = scene.lightPower;
    this.bvhBuffer = this.createStorage('bvh', scene.bvhNodes);
    this.lightBuffer = this.createStorage('lights', scene.lights);
    this.uploadMaterials(scene.materials);
    this.triangleCount = scene.triangleCount;
    this.lightCount = scene.lightCount;
    this.bindGroups.clear();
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
    const photons = this.writeUniforms(f, fb.width, fb.height);
    const shared = [
      { binding: 0, resource: { buffer: this.uniformBuffer } },
      { binding: 1, resource: { buffer: this.triangleBuffer } },
      { binding: 2, resource: { buffer: this.bvhBuffer! } },
      { binding: 3, resource: { buffer: this.materialBuffer! } },
      { binding: 4, resource: { buffer: this.lightBuffer! } },
    ];
    const volumeEntries: GPUBindGroupEntry[] = [
      { binding: 10, resource: { buffer: f.volumes.uniforms } },
      { binding: 11, resource: f.volumes.noise },
      { binding: 12, resource: f.volumes.sampler },
    ];
    if (this.bindGroups.size > 16) this.bindGroups.clear();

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
    const key = 'camera|' + bufferKey(fb.current, fb.gbufferCurrent, fb.caustic, f.skyView);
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
        ],
      });
      this.bindGroups.set(key, bg);
    }
    const pass = encoder.beginComputePass({ label: 'pathtrace' });
    pass.setPipeline(this.pipeline);
    pass.setBindGroup(0, bg);
    pass.dispatchWorkgroups(Math.ceil(fb.width / PATHTRACE_WORKGROUP), Math.ceil(fb.height / PATHTRACE_WORKGROUP));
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
    for (const b of [this.uniformBuffer, this.triangleBuffer, this.bvhBuffer, this.materialBuffer, this.lightBuffer, this.casterBuffer]) {
      b?.destroy();
    }
  }
}
