import type { Vec3 } from '../math/vec3.ts';

export interface MaterialOptions {
  /** Linear-space albedo (diffuse) / F0 tint for metals. Default [0.8, 0.8, 0.8]. */
  baseColor?: Vec3;
  /** 0 = dielectric, 1 = metal. Default 0. */
  metallic?: number;
  /** Perceptual roughness in [0, 1]. Default 0.5. */
  roughness?: number;
  /** Fraction of light transmitted through the surface (glass, water). Default 0. */
  transmission?: number;
  /** Index of refraction for dielectrics (at 587.6 nm). Default 1.5. */
  ior?: number;
  /**
   * Chromatic dispersion as in glTF KHR_materials_dispersion: 20 / Abbe number.
   * 0 = none, ~0.33 crown glass, ~0.6 flint glass, ~0.45 diamond, >1 stylised. Default 0.
   */
  dispersion?: number;
  /** Linear emitted colour. Default black. */
  emission?: Vec3;
  /** Multiplier for `emission`, in arbitrary radiance units. Default 1. */
  emissionStrength?: number;
  name?: string;
}

/**
 * Physically based material (metallic/roughness workflow + transmission),
 * modelled after glTF 2.0 PBR + KHR_materials_transmission/ior/dispersion so that glTF
 * import maps onto it directly.
 */
export class Material {
  name: string;
  baseColor: Vec3;
  metallic: number;
  roughness: number;
  transmission: number;
  ior: number;
  dispersion: number;
  emission: Vec3;
  emissionStrength: number;

  constructor(options: MaterialOptions = {}) {
    this.name = options.name ?? 'Material';
    this.baseColor = options.baseColor ?? [0.8, 0.8, 0.8];
    this.metallic = options.metallic ?? 0;
    this.roughness = options.roughness ?? 0.5;
    this.transmission = options.transmission ?? 0;
    this.ior = options.ior ?? 1.5;
    this.dispersion = options.dispersion ?? 0;
    this.emission = options.emission ?? [0, 0, 0];
    this.emissionStrength = options.emissionStrength ?? 1;
  }

  get isEmissive(): boolean {
    return this.emissionStrength > 0 && (this.emission[0] > 0 || this.emission[1] > 0 || this.emission[2] > 0);
  }

  /** GPU layout: 3 x vec4f = 48 bytes. Keep in sync with `Material` in shaders/common.wgsl.ts. */
  static readonly GPU_FLOATS = 12;

  writeGPU(out: Float32Array, offset: number): void {
    const e = this.emissionStrength;
    out.set(this.baseColor, offset);
    out[offset + 3] = 1;
    out[offset + 4] = this.emission[0] * e;
    out[offset + 5] = this.emission[1] * e;
    out[offset + 6] = this.emission[2] * e;
    out[offset + 7] = Math.max(0, this.dispersion);
    out[offset + 8] = clamp01(this.metallic);
    out[offset + 9] = clamp01(this.roughness);
    out[offset + 10] = clamp01(this.transmission);
    out[offset + 11] = Math.max(1.0001, this.ior);
  }
}

function clamp01(x: number): number {
  return Math.min(1, Math.max(0, x));
}
