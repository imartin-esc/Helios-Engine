import type { Vec3 } from '../math/vec3.ts';
import type { Texture, TextureWrap } from './Texture.ts';

/** Placement of the textures on the surface: uv' = T * R * S * uv (glTF KHR_texture_transform). */
export interface UVTransform {
  offset?: [number, number];
  /** Radians, counter-clockwise. */
  rotation?: number;
  scale?: [number, number];
}

export interface MaterialOptions {
  /** Linear-space albedo (diffuse) / F0 tint for metals. Default [0.8, 0.8, 0.8]. Multiplies `baseColorMap`. */
  baseColor?: Vec3;
  /** 0 = dielectric, 1 = metal. Default 0. Multiplies the blue channel of `metallicRoughnessMap`. */
  metallic?: number;
  /** Perceptual roughness in [0, 1]. Default 0.5. Multiplies the green channel of `metallicRoughnessMap`. */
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
  /** Linear emitted colour. Default black. Multiplies `emissionMap`. */
  emission?: Vec3;
  /** Multiplier for `emission`, in arbitrary radiance units. Default 1. */
  emissionStrength?: number;
  /** Colour texture (sRGB), multiplied with `baseColor`. */
  baseColorMap?: Texture | null;
  /** Green = roughness, blue = metallic (glTF layout), multiplied with `roughness` / `metallic`. */
  metallicRoughnessMap?: Texture | null;
  /** Tangent-space normal map (OpenGL convention, +Y up, as in glTF). */
  normalMap?: Texture | null;
  /** Strength of the normal map's X/Y. Default 1. */
  normalScale?: number;
  /** Ambient occlusion in the red channel: darkens light arriving indirectly. */
  occlusionMap?: Texture | null;
  /** 0 = ignore the occlusion map, 1 = full. Default 1. */
  occlusionStrength?: number;
  /** Emission texture (sRGB), multiplied with `emission`. */
  emissionMap?: Texture | null;
  /** Shared placement of all the material's textures. */
  uvTransform?: UVTransform | null;
  name?: string;
}

/** Packed "no texture" (layer 0xffff). */
const NO_MAP = 0xffffffff;
const WRAP_BITS: Record<TextureWrap, number> = { repeat: 0, clamp: 1, mirror: 2 };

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
  baseColorMap: Texture | null;
  metallicRoughnessMap: Texture | null;
  normalMap: Texture | null;
  normalScale: number;
  occlusionMap: Texture | null;
  occlusionStrength: number;
  emissionMap: Texture | null;
  uvTransform: UVTransform | null;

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
    this.baseColorMap = options.baseColorMap ?? null;
    this.metallicRoughnessMap = options.metallicRoughnessMap ?? null;
    this.normalMap = options.normalMap ?? null;
    this.normalScale = options.normalScale ?? 1;
    this.occlusionMap = options.occlusionMap ?? null;
    this.occlusionStrength = options.occlusionStrength ?? 1;
    this.emissionMap = options.emissionMap ?? null;
    this.uvTransform = options.uvTransform ?? null;
  }

  get isEmissive(): boolean {
    return this.emissionStrength > 0 && (this.emission[0] > 0 || this.emission[1] > 0 || this.emission[2] > 0);
  }

  /** The textures this material uses (no duplicates). */
  get textures(): Texture[] {
    const all = [this.baseColorMap, this.metallicRoughnessMap, this.normalMap, this.occlusionMap, this.emissionMap];
    return [...new Set(all.filter((t): t is Texture => t !== null))];
  }

  /** Average emitted radiance (emission × strength × the emission map's average), for light sampling. */
  get averageEmission(): Vec3 {
    const a = this.emissionMap?.average ?? [1, 1, 1];
    const s = this.emissionStrength;
    return [this.emission[0] * s * a[0], this.emission[1] * s * a[1], this.emission[2] * s * a[2]];
  }

  /** GPU layout: 7 x vec4f = 112 bytes. Keep in sync with `Material` in shaders/common.wgsl.ts. */
  static readonly GPU_FLOATS = 28;

  /**
   * Serialise for the GPU. `layerOf` gives a texture's layer in the texture
   * array; a texture it does not know (-1) is left out.
   */
  writeGPU(out: Float32Array, offset: number, layerOf: (t: Texture) => number = () => -1): void {
    const u = new Uint32Array(out.buffer, out.byteOffset, out.length);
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
    const pack = (t: Texture | null): number => {
      const layer = t ? layerOf(t) : -1;
      if (!t || layer < 0) return NO_MAP;
      return (layer & 0xffff) | (WRAP_BITS[t.wrapS] << 16) | (WRAP_BITS[t.wrapT] << 18) | ((t.colorSpace === 'srgb' ? 1 : 0) << 20);
    };
    u[offset + 12] = pack(this.baseColorMap);
    u[offset + 13] = pack(this.metallicRoughnessMap);
    u[offset + 14] = pack(this.normalMap);
    u[offset + 15] = pack(this.occlusionMap);
    u[offset + 16] = pack(this.emissionMap);
    out[offset + 17] = this.normalScale;
    out[offset + 18] = clamp01(this.occlusionStrength);
    out[offset + 19] = 0;
    // uv' = T * R * S * uv as two rows of a 2x3 matrix.
    const t = this.uvTransform;
    const [ox, oy] = t?.offset ?? [0, 0];
    const [sx, sy] = t?.scale ?? [1, 1];
    const c = Math.cos(t?.rotation ?? 0), s = Math.sin(t?.rotation ?? 0);
    out.set([c * sx, s * sy, ox, 0, -s * sx, c * sy, oy, 0], offset + 20);
  }
}

function clamp01(x: number): number {
  return Math.min(1, Math.max(0, x));
}
