import {
  atmosphereWGSL, ATMOSPHERE_WORKGROUP, TRANSMITTANCE_W, TRANSMITTANCE_H, MS_SIZE, SKY_LUT_W, SKY_LUT_H,
} from '../../shaders/atmosphere.wgsl.ts';
import { Atmosphere } from '../../scene/Atmosphere.ts';
import type { Environment } from '../../scene/Environment.ts';
import type { Vec3 } from '../../math/vec3.ts';
import { createComputePipeline } from '../gpuUtil.ts';

type Stage = 'transmittance' | 'multiScatter' | 'skyViewLut' | 'skyIrradiance';

/**
 * Builds the physically based sky lookup tables (see shaders/atmosphere.wgsl.ts).
 * Transmittance and multiple scattering are rebuilt only when the atmosphere
 * changes; the sky view (~0.1 ms on a desktop GPU) whenever the sun moves.
 */
export class AtmospherePass {
  private readonly device: GPUDevice;
  private readonly uniforms: GPUBuffer;
  private readonly data = new Float32Array(Atmosphere.GPU_FLOATS);
  readonly transmittance: GPUBuffer;
  readonly multiScatter: GPUBuffer;
  /** Sky radiance per direction, read by the path tracer. */
  readonly skyView: GPUBuffer;
  private readonly irradiance: GPUBuffer;
  private readonly readback: GPUBuffer;
  private pipelines: Record<Stage, GPUComputePipeline> | null = null;
  private bindGroups = new Map<string, GPUBindGroup>();
  private paramsSig = '';
  private skySig = '';
  private readbackPending = false;
  private readbackQueued = false;

  /** Horizontal irradiance from the sky (without the sun disk), read back a frame or two late. */
  skyIrradiance: Vec3 = [0, 0, 0];
  /** False until the first irradiance readback has arrived. */
  irradianceValid = false;

  constructor(device: GPUDevice) {
    this.device = device;
    const storage = (label: string, texels: number, extra = 0) =>
      device.createBuffer({ label, size: texels * 16, usage: GPUBufferUsage.STORAGE | extra });
    this.uniforms = device.createBuffer({ label: 'atmosphere-uniforms', size: Atmosphere.GPU_FLOATS * 4, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.transmittance = storage('atmosphere-transmittance', TRANSMITTANCE_W * TRANSMITTANCE_H);
    this.multiScatter = storage('atmosphere-multiscatter', MS_SIZE * MS_SIZE);
    this.skyView = storage('atmosphere-skyview', SKY_LUT_W * SKY_LUT_H);
    this.irradiance = storage('atmosphere-irradiance', 1, GPUBufferUsage.COPY_SRC);
    this.readback = device.createBuffer({ label: 'atmosphere-readback', size: 16, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  }

  async init(): Promise<void> {
    const make = (entry: string) => createComputePipeline(this.device, `atmosphere-${entry}`, atmosphereWGSL, entry);
    const [transmittance, multiScatter, skyViewLut, skyIrradiance] = await Promise.all(
      ['transmittance', 'multiScatter', 'skyViewLut', 'skyIrradiance'].map(make),
    );
    this.pipelines = { transmittance, multiScatter, skyViewLut, skyIrradiance };
  }

  /** Encodes whatever tables are out of date. Returns true if the sky changed. */
  encode(encoder: GPUCommandEncoder, env: Environment): boolean {
    const a = env.atmosphere;
    if (!a || !this.pipelines) return false;
    const paramsSig = a.signature();
    const sun = env.sunIntensity > 0 ? env.sunDirection : ([0, -1, 0] as Vec3);
    const illum: Vec3 = [env.sunColor[0] * env.sunIntensity, env.sunColor[1] * env.sunIntensity, env.sunColor[2] * env.sunIntensity];
    const skySig = paramsSig + '|' + sun.join(',') + '|' + illum.join(',');
    if (paramsSig === this.paramsSig && skySig === this.skySig) return false;

    a.writeGPU(this.data, sun, illum, Math.cos(env.sunAngularRadius));
    this.device.queue.writeBuffer(this.uniforms, 0, this.data);
    const pass = encoder.beginComputePass({ label: 'atmosphere' });
    const dispatch = (name: Stage, x: number, y: number) => {
      const pipeline = this.pipelines![name];
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, this.bindGroup(name, pipeline));
      pass.dispatchWorkgroups(x, y);
    };
    const wg = ATMOSPHERE_WORKGROUP;
    if (paramsSig !== this.paramsSig) {
      dispatch('transmittance', Math.ceil(TRANSMITTANCE_W / wg), Math.ceil(TRANSMITTANCE_H / wg));
      dispatch('multiScatter', Math.ceil(MS_SIZE / wg), Math.ceil(MS_SIZE / wg));
    }
    dispatch('skyViewLut', Math.ceil(SKY_LUT_W / wg), Math.ceil(SKY_LUT_H / wg));
    dispatch('skyIrradiance', 1, 1);
    pass.end();
    if (!this.readbackPending) {
      encoder.copyBufferToBuffer(this.irradiance, 0, this.readback, 0, 16);
      this.readbackQueued = true;
    }
    this.paramsSig = paramsSig;
    this.skySig = skySig;
    return true;
  }

  /** Call after submitting the frame's commands: starts the irradiance readback if one was encoded. */
  afterSubmit(): void {
    if (!this.readbackQueued) return;
    this.readbackQueued = false;
    this.readbackPending = true;
    this.readback.mapAsync(GPUMapMode.READ).then(
      () => {
        const v = new Float32Array(this.readback.getMappedRange());
        this.skyIrradiance = [v[0], v[1], v[2]];
        this.irradianceValid = true;
        this.readback.unmap();
        this.readbackPending = false;
      },
      () => {
        this.readbackPending = false;
      },
    );
  }

  private bindGroup(name: string, pipeline: GPUComputePipeline): GPUBindGroup {
    let bg = this.bindGroups.get(name);
    if (!bg) {
      const all: Record<string, GPUBuffer[]> = {
        transmittance: [this.transmittance],
        multiScatter: [this.transmittance, this.multiScatter],
        skyViewLut: [this.transmittance, this.multiScatter, this.skyView],
        skyIrradiance: [],
      };
      const entries: GPUBindGroupEntry[] = [];
      if (name !== 'skyIrradiance') entries.push({ binding: 0, resource: { buffer: this.uniforms } });
      all[name].forEach((buffer, i) => entries.push({ binding: i + 1, resource: { buffer } }));
      if (name === 'skyIrradiance') {
        entries.push({ binding: 3, resource: { buffer: this.skyView } }, { binding: 4, resource: { buffer: this.irradiance } });
      }
      bg = this.device.createBindGroup({ label: `atmosphere-${name}`, layout: pipeline.getBindGroupLayout(0), entries });
      this.bindGroups.set(name, bg);
    }
    return bg;
  }

  destroy(): void {
    for (const b of [this.uniforms, this.transmittance, this.multiScatter, this.skyView, this.irradiance, this.readback]) b.destroy();
  }
}
