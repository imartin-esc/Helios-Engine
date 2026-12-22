import type { Environment } from '../scene/Environment.ts';
import type { Vec3 } from '../math/vec3.ts';

/** Floats in the `Volumes` uniform struct (shaders/volumes.wgsl.ts). */
export const VOLUME_FLOATS = 48;

/** Size of one tile of the cloud shape noise (km) at Clouds.scale = 1. */
const CLOUD_TILE_KM = 7;
/** Size of one tile of the coverage map (km) at Clouds.scale = 1. */
const WEATHER_TILE_KM = 20;
/** Size of one tile of the edge-erosion noise (km). */
const DETAIL_TILE_KM = 1.4;

export interface VolumeInputs {
  /** Irradiance from the clear sky (no clouds, no sun disk), for lighting the clouds. */
  clearSkyIrradiance: Vec3;
  /** Ray-march steps through the cloud layer for camera rays. */
  cloudSteps: number;
}

/** True when the environment has a cloud layer that can be drawn. */
export function cloudsEnabled(env: Environment): boolean {
  return !!(env.atmosphere && env.clouds && env.clouds.coverage > 0 && env.clouds.density > 0 && env.clouds.thickness > 0);
}

/** True when the environment has fog that can be drawn. */
export function fogEnabled(env: Environment): boolean {
  return !!(env.fog && env.fog.density > 0);
}

/**
 * Fills the `Volumes` uniform block. Layout (keep in sync with volumesStructWGSL):
 *
 *   0 cloudsOn u32, coverage, cloudDensity (1/km), detail
 *   4 planetRadius, cloudBottom, cloudTop, viewRadius        (km from the planet centre)
 *   8 windOffset.xy (km), noiseScale (1/km), cloudG
 *  12 sunIrradiance.rgb, kmPerUnit
 *  16 ambientTop.rgb, steps u32
 *  20 ambientBottom.rgb, shadowSteps u32
 *  24 airExtinction.rgb (1/km), weatherScale (1/km)
 *  28 sunDir.xyz, detailScale (1/km)
 *  32 fogOn u32, fogDensity, fogFalloff, fogBase              (scene units)
 *  36 fogAlbedo.rgb, fogG
 *  40 fogMin.xyz, pad
 *  44 fogMax.xyz, pad                                         (bounding box; ±1e20 = unbounded)
 */
export function writeVolumeUniforms(out: ArrayBuffer, env: Environment, inputs: VolumeInputs): void {
  const F = new Float32Array(out, 0, VOLUME_FLOATS);
  const U = new Uint32Array(out, 0, VOLUME_FLOATS);
  F.fill(0);
  const a = env.atmosphere;
  const c = env.clouds;
  const sunDir = env.sunDirection;
  const sunE = env.sunIrradiance;
  const sky = inputs.clearSkyIrradiance;
  const scale = c ? Math.max(0.05, c.scale) : 1;

  U[0] = cloudsEnabled(env) ? 1 : 0;
  if (a) {
    F[4] = a.bottomRadius;
    F[7] = a.viewRadius;
    F.set(a.extinction(a.viewRadius), 24);
  }
  if (c) {
    F[1] = Math.min(1, Math.max(0, c.coverage));
    F[2] = Math.max(0, c.density) * 1000;
    F[3] = Math.min(1, Math.max(0, c.detail));
    F[5] = F[4] + Math.max(0, c.altitude);
    F[6] = F[5] + Math.max(0.01, c.thickness);
    F[8] = c.offset[0];
    F[9] = c.offset[1];
    F[10] = 1 / (CLOUD_TILE_KM * scale);
    F[11] = Math.min(0.95, Math.max(0, c.forwardScattering));
  }
  F.set(sunE, 12);
  F[15] = env.metersPerUnit / 1000;
  // Sky light on the clouds: average sky radiance from above; from below,
  // light bounced off the ground (lit by the sun and sky).
  const night = a ? env.nightSky : [0, 0, 0];
  const albedo = a ? a.groundAlbedo : [0.3, 0.3, 0.3];
  const sunUp = Math.max(0, sunDir[1]);
  for (let i = 0; i < 3; i++) {
    F[16 + i] = sky[i] / Math.PI + night[i];
    F[20 + i] = (albedo[i] * (sunE[i] * sunUp + sky[i])) / Math.PI + night[i];
  }
  const steps = Math.max(8, Math.round(inputs.cloudSteps));
  U[19] = steps;
  U[23] = Math.min(16, Math.max(4, Math.round(steps / 6)));
  F[27] = 1 / (WEATHER_TILE_KM * scale);
  F.set(sunDir, 28);
  F[31] = 1 / (DETAIL_TILE_KM * scale);

  const fog = env.fog;
  if (fog) {
    U[32] = fogEnabled(env) ? 1 : 0;
    F[33] = Math.max(0, fog.density);
    F[34] = Number.isFinite(fog.heightFalloff) && fog.heightFalloff > 0 ? 1 / fog.heightFalloff : 0;
    F[35] = fog.baseHeight;
    F.set(fog.color.map((v) => Math.min(1, Math.max(0, v))), 36);
    F[39] = Math.min(0.95, Math.max(-0.95, fog.anisotropy));
  }
  const b = fog?.bounds;
  F.set(b ? b.min : [-1e20, -1e20, -1e20], 40);
  F.set(b ? b.max : [1e20, 1e20, 1e20], 44);
}
