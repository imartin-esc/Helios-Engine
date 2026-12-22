import {
  atmosphereWGSL, ATMOSPHERE_WORKGROUP, TRANSMITTANCE_W, TRANSMITTANCE_H, MS_SIZE, SKY_LUT_W, SKY_LUT_H,
} from '../../shaders/atmosphere.wgsl.ts';
import {
  volumesWGSL, CLOUD_NOISE_SIZE, CLOUD_VIEW_W, CLOUD_VIEW_H, SKY_BUFFER_TEXELS, VOLUMES_WORKGROUP,
} from '../../shaders/volumes.wgsl.ts';
import { Atmosphere } from '../../scene/Atmosphere.ts';
import type { Environment } from '../../scene/Environment.ts';
import type { Vec3 } from '../../math/vec3.ts';
import { createComputePipeline } from '../gpuUtil.ts';
import { VOLUME_FLOATS, cloudsEnabled, writeVolumeUniforms } from '../volumeUniforms.ts';

type Stage = 'transmittance' | 'multiScatter' | 'skyViewLut' | 'cloudNoise' | 'cloudView' | 'skyIrradiance';

/**
 * Builds the sky: the physically based atmosphere's lookup tables
 * (shaders/atmosphere.wgsl.ts) and the cloud panorama (shaders/volumes.wgsl.ts),
 * and owns the uniforms and noise texture the path tracer needs for clouds
 * and fog. Transmittance and multiple scattering are rebuilt only when the
 * atmosphere changes; the sky view (~0.1 ms) whenever the sun moves; the
 * cloud panorama whenever the clouds, sun or sky light change.
 */
export class AtmospherePass {
  private readonly device: GPUDevice;
  private readonly uniforms: GPUBuffer;
  private readonly data = new Float32Array(Atmosphere.GPU_FLOATS);
  readonly transmittance: GPUBuffer;
  readonly multiScatter: GPUBuffer;
  /** Sky radiance per direction, followed by the cloud panorama; read by the path tracer. */
  readonly skyView: GPUBuffer;
  /** `Volumes` uniform block (clouds and fog), shared with the path tracer. */
  readonly volumes: GPUBuffer;
  /** Tileable cloud noise, generated once. */
  readonly cloudNoise: GPUTexture;
  readonly cloudNoiseView: GPUTextureView;
  readonly cloudSampler: GPUSampler;
  private readonly volumeData = new ArrayBuffer(VOLUME_FLOATS * 4);
  private readonly lastVolumeData = new Uint8Array(VOLUME_FLOATS * 4);
  private readonly irradiance: GPUBuffer;
  private readonly readback: GPUBuffer;
  private pipelines: Record<Stage, GPUComputePipeline> | null = null;
  private bindGroups = new Map<string, GPUBindGroup>();
  private noiseReady = false;
  private paramsSig = '';
  private skySig = '';
  private cloudSig = '';
  private readbackPending = false;
  private readbackQueued = false;
  /** The irradiance buffer holds results newer than the last readback. */
  private irradianceStale = false;

  /** Horizontal irradiance from the sky (without the sun disk), clouds included; read back a frame or two late. */
  skyIrradiance: Vec3 = [0, 0, 0];
  /** The same without clouds (lights the clouds themselves). */
  clearSkyIrradiance: Vec3 = [0, 0, 0];
  /** Fraction of sunlight that gets through the clouds at the scene origin. */
  sunCloudTransmittance = 1;
  /** False until the first irradiance readback has arrived. */
  irradianceValid = false;

  constructor(device: GPUDevice) {
    this.device = device;
    const storage = (label: string, texels: number, extra = 0) =>
      device.createBuffer({ label, size: texels * 16, usage: GPUBufferUsage.STORAGE | extra });
    this.uniforms = device.createBuffer({ label: 'atmosphere-uniforms', size: Atmosphere.GPU_FLOATS * 4, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.volumes = device.createBuffer({ label: 'volume-uniforms', size: VOLUME_FLOATS * 4, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });
    this.transmittance = storage('atmosphere-transmittance', TRANSMITTANCE_W * TRANSMITTANCE_H);
    this.multiScatter = storage('atmosphere-multiscatter', MS_SIZE * MS_SIZE);
    this.skyView = storage('atmosphere-skyview', SKY_BUFFER_TEXELS);
    this.irradiance = storage('atmosphere-irradiance', 3, GPUBufferUsage.COPY_SRC);
    this.readback = device.createBuffer({ label: 'atmosphere-readback', size: 48, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    this.cloudNoise = device.createTexture({
      label: 'cloud-noise',
      size: [CLOUD_NOISE_SIZE, CLOUD_NOISE_SIZE, CLOUD_NOISE_SIZE],
      dimension: '3d',
      format: 'rgba8unorm',
      usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_SRC,
    });
    this.cloudNoiseView = this.cloudNoise.createView();
    this.cloudSampler = device.createSampler({
      label: 'cloud-sampler',
      addressModeU: 'repeat', addressModeV: 'repeat', addressModeW: 'repeat',
      magFilter: 'linear', minFilter: 'linear',
    });
  }

  async init(): Promise<void> {
    const atmo = (entry: string) => createComputePipeline(this.device, `atmosphere-${entry}`, atmosphereWGSL, entry);
    const vol = (entry: string) => createComputePipeline(this.device, `volumes-${entry}`, volumesWGSL, entry);
    const [transmittance, multiScatter, skyViewLut, cloudNoise, cloudView, skyIrradiance] = await Promise.all([
      atmo('transmittance'), atmo('multiScatter'), atmo('skyViewLut'),
      vol('generateCloudNoise'), vol('cloudView'), vol('skyIrradiance'),
    ]);
    this.pipelines = { transmittance, multiScatter, skyViewLut, cloudNoise, cloudView, skyIrradiance };
  }

  /**
   * Encodes whatever is out of date and uploads the volume uniforms.
   * Returns true if the sky changed.
   */
  encode(encoder: GPUCommandEncoder, env: Environment, cloudSteps: number): boolean {
    if (!this.pipelines) return false;
    writeVolumeUniforms(this.volumeData, env, { clearSkyIrradiance: this.clearSkyIrradiance, cloudSteps });
    const bytes = new Uint8Array(this.volumeData);
    let volumesChanged = false;
    for (let i = 0; i < bytes.length; i++) {
      if (bytes[i] !== this.lastVolumeData[i]) { volumesChanged = true; break; }
    }
    if (volumesChanged) {
      this.device.queue.writeBuffer(this.volumes, 0, this.volumeData);
      this.lastVolumeData.set(bytes);
    }

    const pass = encoder.beginComputePass({ label: 'sky' });
    const dispatch = (name: Stage, x: number, y: number, z = 1) => {
      const pipeline = this.pipelines![name];
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, this.bindGroup(name, pipeline));
      pass.dispatchWorkgroups(x, y, z);
    };
    if (!this.noiseReady) {
      const n = Math.ceil(CLOUD_NOISE_SIZE / 4);
      dispatch('cloudNoise', n, n, n);
      this.noiseReady = true;
    }

    const a = env.atmosphere;
    let skyChanged = false;
    if (a) {
      const paramsSig = a.signature();
      const sun = env.sunIntensity > 0 ? env.sunDirection : ([0, -1, 0] as Vec3);
      const illum: Vec3 = [env.sunColor[0] * env.sunIntensity, env.sunColor[1] * env.sunIntensity, env.sunColor[2] * env.sunIntensity];
      const skySig = paramsSig + '|' + sun.join(',') + '|' + illum.join(',');
      if (paramsSig !== this.paramsSig || skySig !== this.skySig) {
        a.writeGPU(this.data, sun, illum, Math.cos(env.sunAngularRadius));
        this.device.queue.writeBuffer(this.uniforms, 0, this.data);
        const wg = ATMOSPHERE_WORKGROUP;
        if (paramsSig !== this.paramsSig) {
          dispatch('transmittance', Math.ceil(TRANSMITTANCE_W / wg), Math.ceil(TRANSMITTANCE_H / wg));
          dispatch('multiScatter', Math.ceil(MS_SIZE / wg), Math.ceil(MS_SIZE / wg));
        }
        dispatch('skyViewLut', Math.ceil(SKY_LUT_W / wg), Math.ceil(SKY_LUT_H / wg));
        this.paramsSig = paramsSig;
        this.skySig = skySig;
        skyChanged = true;
      }
    }

    // The panorama depends on everything in the volume uniforms that concerns clouds.
    const cloudSig = cloudsEnabled(env) ? Array.from(new Float32Array(this.volumeData, 0, 32)).join(',') : 'off';
    let cloudsChanged = false;
    if (cloudSig !== this.cloudSig) {
      const wg = VOLUMES_WORKGROUP;
      dispatch('cloudView', Math.ceil(CLOUD_VIEW_W / wg), Math.ceil(CLOUD_VIEW_H / wg));
      this.cloudSig = cloudSig;
      cloudsChanged = true;
    }
    if (a && (skyChanged || cloudsChanged)) {
      dispatch('skyIrradiance', 1, 1);
      this.irradianceStale = true;
    }
    pass.end();

    // One readback in flight at a time; a change made meanwhile is fetched once
    // it lands (otherwise a single jump, e.g. to night, would keep the old value).
    if (this.irradianceStale && !this.readbackPending) {
      encoder.copyBufferToBuffer(this.irradiance, 0, this.readback, 0, 48);
      this.readbackQueued = true;
      this.irradianceStale = false;
    }
    return skyChanged || cloudsChanged;
  }

  /** Call after submitting the frame's commands: starts the irradiance readback if one was encoded. */
  afterSubmit(): void {
    if (!this.readbackQueued) return;
    this.readbackQueued = false;
    this.readbackPending = true;
    this.readback.mapAsync(GPUMapMode.READ).then(
      () => {
        const v = new Float32Array(this.readback.getMappedRange());
        this.clearSkyIrradiance = [v[0], v[1], v[2]];
        this.skyIrradiance = [v[4], v[5], v[6]];
        this.sunCloudTransmittance = v[8];
        this.irradianceValid = true;
        this.readback.unmap();
        this.readbackPending = false;
      },
      () => {
        this.readbackPending = false;
      },
    );
  }

  private bindGroup(name: Stage, pipeline: GPUComputePipeline): GPUBindGroup {
    let bg = this.bindGroups.get(name);
    if (!bg) {
      const buf = (binding: number, buffer: GPUBuffer): GPUBindGroupEntry => ({ binding, resource: { buffer } });
      const volumeShared = [buf(0, this.volumes), { binding: 1, resource: this.cloudNoiseView }, { binding: 2, resource: this.cloudSampler }, buf(3, this.skyView)];
      const all: Record<Stage, GPUBindGroupEntry[]> = {
        transmittance: [buf(0, this.uniforms), buf(1, this.transmittance)],
        multiScatter: [buf(0, this.uniforms), buf(1, this.transmittance), buf(2, this.multiScatter)],
        skyViewLut: [buf(0, this.uniforms), buf(1, this.transmittance), buf(2, this.multiScatter), buf(3, this.skyView)],
        cloudNoise: [{ binding: 5, resource: this.cloudNoiseView }],
        cloudView: volumeShared,
        skyIrradiance: [...volumeShared, buf(4, this.irradiance)],
      };
      bg = this.device.createBindGroup({ label: `sky-${name}`, layout: pipeline.getBindGroupLayout(0), entries: all[name] });
      this.bindGroups.set(name, bg);
    }
    return bg;
  }

  destroy(): void {
    for (const b of [this.uniforms, this.volumes, this.transmittance, this.multiScatter, this.skyView, this.irradiance, this.readback]) b.destroy();
    this.cloudNoise.destroy();
  }
}
