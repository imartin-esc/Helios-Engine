import { vec3, type Vec3 } from '../math/vec3.ts';
import { Atmosphere, sunPosition, type SunPositionOptions } from './Atmosphere.ts';
import type { Clouds, Fog } from './Clouds.ts';

/**
 * Sky + sun. The sun is importance sampled (next-event estimation); the sky is
 * picked up by BSDF-sampled rays that escape the scene.
 *
 * Two sky models:
 *   - `atmosphere` set: a physically based atmosphere (Rayleigh/Mie/ozone).
 *     The sky colour follows the sun, and the sun itself dims and reddens near
 *     the horizon. `sunIntensity` is then the irradiance above the atmosphere.
 *   - `atmosphere` null: a simple zenith/horizon/ground gradient.
 *
 * Volumes: `clouds` adds a ray-marched cloud layer (needs the atmosphere),
 * `fog` fills the scene with path-traced height fog.
 *
 * Planned: HDR environment maps with importance sampling.
 */
export class Environment {
  /** Sun elevation above the horizon in radians. */
  sunElevation = 0.6;
  /** Sun azimuth in radians, 0 = +Z. */
  sunAzimuth = 0.8;
  sunColor: Vec3 = [1.0, 0.95, 0.88];
  /** Sun irradiance multiplier (above the atmosphere if there is one). 0 disables the sun. */
  sunIntensity = 0;
  /**
   * Angular radius of the sun disk in radians. Default: the real sun (0.267°).
   * Larger values give softer shadows and a bigger, dimmer disk (the same
   * total light spread over more sky).
   */
  sunAngularRadius = 0.004654;
  /** Physically based sky. When null the gradient below is used. */
  atmosphere: Atmosphere | null = null;
  /** Volumetric cloud layer, lit by the sun and sky; shades the scene. Needs `atmosphere`. */
  clouds: Clouds | null = null;
  /** Height fog filling the scene (path traced: light shafts, glow around lights). */
  fog: Fog | null = null;
  /** Size of one scene unit in metres. Places the scene under the clouds at the right scale. */
  metersPerUnit = 1;
  /** Constant radiance added to the atmosphere's sky (starlight and airglow), so nights are not pitch black. */
  nightSky: Vec3 = [0, 0, 0];
  skyZenith: Vec3 = [0.25, 0.45, 0.85];
  skyHorizon: Vec3 = [0.75, 0.85, 1.0];
  groundColor: Vec3 = [0.25, 0.22, 0.2];
  /** Multiplier for the sky/ground gradient (gradient sky only). */
  intensity = 1;

  get sunDirection(): Vec3 {
    return vec3.fromSpherical(this.sunAzimuth, this.sunElevation);
  }

  /**
   * Radiance of the sun disk as seen from the scene. Without an atmosphere,
   * irradiance at normal incidence ≈ sunIntensity * sunColor. With one, that
   * is attenuated by the air along the sun's path, and the disk fades out as
   * it sinks below the horizon.
   */
  get sunRadiance(): Vec3 {
    const solidAngle = 2 * Math.PI * (1 - Math.cos(this.sunAngularRadius));
    let c = vec3.scale(this.sunColor, this.sunIntensity / Math.max(solidAngle, 1e-8));
    const a = this.atmosphere;
    if (a && this.sunIntensity > 0) {
      const r = this.sunAngularRadius;
      const horizonEl = Math.asin(a.horizonCos);
      const aboveHorizon = smoothstep(-r, r, this.sunElevation - horizonEl);
      if (aboveHorizon <= 0) return [0, 0, 0];
      // Evaluate along the visible part of the disk so a setting sun stays finite.
      const el = Math.max(this.sunElevation, horizonEl + 1e-4);
      const t = a.transmittance(vec3.fromSpherical(this.sunAzimuth, el));
      c = [c[0] * t[0] * aboveHorizon, c[1] * t[1] * aboveHorizon, c[2] * t[2] * aboveHorizon];
    }
    return c;
  }

  /** Irradiance from the sun disk at normal incidence (sunRadiance × solid angle). */
  get sunIrradiance(): Vec3 {
    const solidAngle = 2 * Math.PI * (1 - Math.cos(this.sunAngularRadius));
    return vec3.scale(this.sunRadiance, solidAngle);
  }

  /** Place the sun for a local solar time in hours (12 = noon). See {@link sunPosition}. */
  setTimeOfDay(hours: number, options?: SunPositionOptions): this {
    const p = sunPosition(hours, options);
    this.sunElevation = p.elevation;
    this.sunAzimuth = p.azimuth;
    return this;
  }

  /** A black environment (useful for closed scenes like a Cornell box). */
  static black(): Environment {
    const e = new Environment();
    e.intensity = 0;
    e.sunIntensity = 0;
    return e;
  }

  /** Daylight preset: physically based atmosphere with the sun above it. */
  static daylight(): Environment {
    const e = new Environment();
    e.atmosphere = new Atmosphere();
    e.sunColor = [1, 1, 1];
    e.sunIntensity = 8;
    e.nightSky = [0.0006, 0.0009, 0.0016];
    return e;
  }

  /** The simple gradient sky used before the atmosphere existed (cheap, never changes colour). */
  static gradient(): Environment {
    const e = new Environment();
    e.sunIntensity = 7;
    e.intensity = 0.8;
    return e;
  }
}

function smoothstep(a: number, b: number, x: number): number {
  const t = Math.min(1, Math.max(0, (x - a) / (b - a)));
  return t * t * (3 - 2 * t);
}
