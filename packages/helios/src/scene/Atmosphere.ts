import type { Vec3 } from '../math/vec3.ts';

/**
 * Physically based planetary atmosphere (Rayleigh + Mie scattering, ozone
 * absorption), following Hillaire 2020, "A Scalable and Production Ready Sky
 * and Atmosphere Rendering Technique". Lengths are in kilometres, coefficients
 * in 1/km. Defaults describe Earth.
 *
 * The renderer turns this into a sky radiance lookup table every time the sun
 * moves, and dims and reddens the sun by the light lost on its way through
 * the air, which is what gives sunrises and sunsets their colour.
 */
export class Atmosphere {
  /** Planet radius (km). */
  bottomRadius = 6360;
  /** Radius of the top of the atmosphere (km). */
  topRadius = 6460;
  /** Altitude of the scene origin above the ground (km). Raises the horizon dip and thins the air. */
  altitude = 0.1;
  rayleighScattering: Vec3 = [5.802e-3, 13.558e-3, 33.1e-3];
  rayleighScaleHeight = 8;
  mieScattering: Vec3 = [3.996e-3, 3.996e-3, 3.996e-3];
  mieAbsorption: Vec3 = [0.444e-3, 0.444e-3, 0.444e-3];
  mieScaleHeight = 1.2;
  /** Mie phase asymmetry: how strongly haze scatters forward (glow around the sun). */
  mieG = 0.8;
  ozoneAbsorption: Vec3 = [0.65e-3, 1.881e-3, 0.085e-3];
  /** Ozone layer centre and width (km); density is a tent function. */
  ozoneCenter = 25;
  ozoneWidth = 30;
  /** Albedo of the planet surface seen below the horizon. */
  groundAlbedo: Vec3 = [0.3, 0.3, 0.3];

  /** Multiplies the haze (Mie) density. 1 = clear day, 3–10 = hazy or polluted. */
  set turbidity(t: number) {
    const s = Math.max(0, t);
    this.mieScattering = [3.996e-3 * s, 3.996e-3 * s, 3.996e-3 * s];
    this.mieAbsorption = [0.444e-3 * s, 0.444e-3 * s, 0.444e-3 * s];
  }
  get turbidity(): number {
    return this.mieScattering[0] / 3.996e-3;
  }

  /** Radius of the viewer (scene origin) from the planet centre (km). */
  get viewRadius(): number {
    return this.bottomRadius + Math.max(0.001, this.altitude);
  }

  /** Cosine of the angle between straight up and the geometric horizon, as seen from the viewer (negative). */
  get horizonCos(): number {
    const r = this.viewRadius;
    return -Math.sqrt(Math.max(0, 1 - (this.bottomRadius / r) ** 2));
  }

  /** Extinction coefficient (1/km) at radius r. */
  extinction(r: number): Vec3 {
    const h = Math.max(0, r - this.bottomRadius);
    const dr = Math.exp(-h / this.rayleighScaleHeight);
    const dm = Math.exp(-h / this.mieScaleHeight);
    const doz = Math.max(0, 1 - Math.abs(h - this.ozoneCenter) / (this.ozoneWidth * 0.5));
    const out: Vec3 = [0, 0, 0];
    for (let i = 0; i < 3; i++) {
      out[i] = this.rayleighScattering[i] * dr + (this.mieScattering[i] + this.mieAbsorption[i]) * dm + this.ozoneAbsorption[i] * doz;
    }
    return out;
  }

  /**
   * Fraction of light that survives the trip from space to the viewer along
   * `dir` (unit vector, y = up). Zero if the ray is blocked by the planet.
   */
  transmittance(dir: Vec3): Vec3 {
    const r = this.viewRadius;
    const mu = dir[1];
    if (mu < this.horizonCos) return [0, 0, 0];
    // Distance to the top of the atmosphere from (0, r, 0) along dir.
    const b = r * mu;
    const tMax = -b + Math.sqrt(Math.max(0, b * b - (r * r - this.topRadius ** 2)));
    const N = 128;
    const od: Vec3 = [0, 0, 0];
    for (let i = 0; i < N; i++) {
      // Quadratic spacing: more samples near the dense ground.
      const t0 = tMax * (i / N) ** 2;
      const t1 = tMax * ((i + 1) / N) ** 2;
      const t = 0.5 * (t0 + t1);
      const y = r + t * mu;
      const x = t * Math.sqrt(Math.max(0, 1 - mu * mu));
      const e = this.extinction(Math.hypot(x, y));
      for (let k = 0; k < 3; k++) od[k] += e[k] * (t1 - t0);
    }
    return [Math.exp(-od[0]), Math.exp(-od[1]), Math.exp(-od[2])];
  }

  /** GPU layout: 9 x vec4f = 144 bytes. Keep in sync with `Atmosphere` in shaders/atmosphere.wgsl.ts. */
  static readonly GPU_FLOATS = 36;

  /** Writes the parameters plus the sun direction and its top-of-atmosphere irradiance. */
  writeGPU(out: Float32Array, sunDir: Vec3, sunIlluminance: Vec3, sunCosAngle: number): void {
    out.set(this.rayleighScattering, 0); out[3] = this.bottomRadius;
    out.set(this.mieScattering, 4); out[7] = this.topRadius;
    out.set(this.mieAbsorption, 8); out[11] = this.mieG;
    out.set(this.ozoneAbsorption, 12); out[15] = this.rayleighScaleHeight;
    out.set(this.groundAlbedo, 16); out[19] = this.mieScaleHeight;
    out.set(sunDir, 20); out[23] = this.viewRadius;
    out.set(sunIlluminance, 24); out[27] = this.ozoneCenter;
    out[28] = this.ozoneWidth; out[29] = sunCosAngle; out[30] = 0; out[31] = 0;
    out[32] = out[33] = out[34] = out[35] = 0;
  }

  /** Parameters that the transmittance and multiple-scattering tables depend on (not the sun). */
  signature(): string {
    return JSON.stringify(this);
  }
}

export interface SunPositionOptions {
  /** Latitude in degrees (+ north). Default 40. */
  latitude?: number;
  /** Day of the year, 1–365. Default 172 (northern summer solstice). */
  dayOfYear?: number;
  /** Scene azimuth (radians, as in Environment.sunAzimuth) that points north. Default 0 (+Z). */
  northAzimuth?: number;
}

/**
 * Sun elevation and azimuth for a local solar time in hours (12 = noon),
 * using the standard declination / hour-angle approximation.
 * The returned azimuth follows Environment.sunAzimuth's convention.
 */
export function sunPosition(hours: number, options: SunPositionOptions = {}): { elevation: number; azimuth: number } {
  const lat = ((options.latitude ?? 40) * Math.PI) / 180;
  const day = options.dayOfYear ?? 172;
  const north = options.northAzimuth ?? 0;
  const decl = ((-23.44 * Math.PI) / 180) * Math.cos(((2 * Math.PI) / 365) * (day + 10));
  const H = ((hours - 12) / 24) * 2 * Math.PI;
  const sinEl = Math.sin(lat) * Math.sin(decl) + Math.cos(lat) * Math.cos(decl) * Math.cos(H);
  const elevation = Math.asin(Math.max(-1, Math.min(1, sinEl)));
  // Compass azimuth, clockwise from north (east = +90°).
  const compass = Math.atan2(Math.sin(H), Math.cos(H) * Math.sin(lat) - Math.tan(decl) * Math.cos(lat)) + Math.PI;
  // Facing north (+Z when north = 0), east is to the right, which is -X in this right-handed y-up frame.
  return { elevation, azimuth: north - compass };
}
