import type { Vec3 } from '../math/vec3.ts';

/** How texture coordinates outside [0, 1] are handled. */
export type TextureWrap = 'repeat' | 'clamp' | 'mirror';
/** 'srgb' for colours (base colour, emission), 'linear' for data (normals, roughness, occlusion). */
export type TextureColorSpace = 'srgb' | 'linear';

/** Raw 8-bit RGBA pixels, rows top to bottom. */
export interface TexturePixels {
  width: number;
  height: number;
  data: Uint8Array | Uint8ClampedArray;
}

/** A decoded image (ImageBitmap) or raw RGBA8 pixels. */
export type TextureSource = ImageBitmap | TexturePixels;

export interface TextureOptions {
  name?: string;
  /** Default 'srgb'. */
  colorSpace?: TextureColorSpace;
  /** Wrap along u. Default 'repeat'. */
  wrapS?: TextureWrap;
  /** Wrap along v. Default 'repeat'. */
  wrapT?: TextureWrap;
  /**
   * Linear average colour of the image, if known. Used to weight emissive
   * surfaces for light sampling; computed automatically for raw pixels.
   */
  average?: Vec3;
}

/**
 * An image used by a {@link Material}. Texture coordinate (0, 0) is the
 * top-left corner of the image, as in glTF. The renderer resamples every
 * texture to a common square size (RenderSettings.maxTextureSize) and builds
 * mipmaps on the GPU.
 */
export class Texture {
  readonly source: TextureSource;
  name: string;
  colorSpace: TextureColorSpace;
  wrapS: TextureWrap;
  wrapT: TextureWrap;
  /** Linear average colour (see {@link TextureOptions.average}); [1, 1, 1] when unknown. */
  average: Vec3;

  constructor(source: TextureSource, options: TextureOptions = {}) {
    this.source = source;
    this.name = options.name ?? 'Texture';
    this.colorSpace = options.colorSpace ?? 'srgb';
    this.wrapS = options.wrapS ?? 'repeat';
    this.wrapT = options.wrapT ?? 'repeat';
    this.average = options.average ?? (isPixels(source) ? averagePixels(source, this.colorSpace) : [1, 1, 1]);
  }

  get width(): number {
    return this.source.width;
  }

  get height(): number {
    return this.source.height;
  }

  /** Texture from raw RGBA8 pixels (4 bytes per pixel, rows top to bottom). */
  static fromPixels(width: number, height: number, data: Uint8Array | Uint8ClampedArray, options: TextureOptions = {}): Texture {
    if (data.length < width * height * 4) throw new Error('Texture.fromPixels: data must hold width * height * 4 bytes');
    return new Texture({ width, height, data }, options);
  }

  /** Decode an image file (PNG, JPEG, WebP...) in the browser. */
  static async fromBlob(blob: Blob, options: TextureOptions = {}): Promise<Texture> {
    // No colour management or premultiplication: normal and roughness maps are data.
    const bitmap = await createImageBitmap(blob, { colorSpaceConversion: 'none', premultiplyAlpha: 'none' });
    return new Texture(bitmap, options);
  }

  /** Fetch and decode an image. */
  static async load(url: string | URL, options: TextureOptions = {}): Promise<Texture> {
    const res = await fetch(url);
    if (!res.ok) throw new Error(`Texture: ${res.status} ${res.statusText} for ${url}`);
    const name = options.name ?? String(url).split(/[/?#]/).filter(Boolean).pop();
    return Texture.fromBlob(await res.blob(), { ...options, name });
  }
}

export function isPixels(s: TextureSource): s is TexturePixels {
  return (s as TexturePixels).data !== undefined;
}

export function srgbToLinear(c: number): number {
  return c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4);
}

function averagePixels(p: TexturePixels, space: TextureColorSpace): Vec3 {
  const lut = new Float32Array(256);
  for (let i = 0; i < 256; i++) lut[i] = space === 'srgb' ? srgbToLinear(i / 255) : i / 255;
  const n = p.width * p.height;
  const step = Math.max(1, Math.floor(n / 65536));
  const sum = [0, 0, 0];
  let count = 0;
  for (let i = 0; i < n; i += step, count++) {
    for (let k = 0; k < 3; k++) sum[k] += lut[p.data[i * 4 + k]];
  }
  return count ? [sum[0] / count, sum[1] / count, sum[2] / count] : [1, 1, 1];
}
