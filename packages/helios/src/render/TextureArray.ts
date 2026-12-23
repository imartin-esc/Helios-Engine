import type { Texture, TexturePixels } from '../scene/Texture.ts';
import { isPixels } from '../scene/Texture.ts';
import { createComputePipeline } from './gpuUtil.ts';

/** Bytes copied to the GPU between waits (see PathTracePass.uploadScene). */
const UPLOAD_CHUNK_BYTES = 32 << 20;

/** Halves one mip level into the next, averaging sRGB layers in linear light. */
const mipWGSL = /* wgsl */ `
@group(0) @binding(0) var src: texture_2d_array<f32>;
@group(0) @binding(1) var dst: texture_storage_2d_array<rgba8unorm, write>;
@group(0) @binding(2) var<storage, read> srgb: array<u32>;

fn toLinear(c: vec3f) -> vec3f {
  return select(pow((c + 0.055) / 1.055, vec3f(2.4)), c / 12.92, c <= vec3f(0.04045));
}
fn toSrgb(c: vec3f) -> vec3f {
  return select(1.055 * pow(c, vec3f(1.0 / 2.4)) - 0.055, c * 12.92, c <= vec3f(0.0031308));
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let size = textureDimensions(dst);
  if (any(id.xy >= size)) { return; }
  let isSrgb = srgb[id.z] != 0u;
  var c = vec4f(0.0);
  for (var k = 0u; k < 4u; k++) {
    let t = textureLoad(src, id.xy * 2u + vec2u(k & 1u, k >> 1u), id.z, 0);
    c += vec4f(select(t.rgb, toLinear(t.rgb), isSrgb), t.a);
  }
  c *= 0.25;
  textureStore(dst, id.xy, id.z, vec4f(select(c.rgb, toSrgb(c.rgb), isSrgb), c.a));
}
`;

export interface TextureArray {
  texture: GPUTexture;
  view: GPUTextureView;
  /** Width and height of every layer. */
  size: number;
}

/**
 * Packs a scene's textures into one mipmapped rgba8unorm texture_2d_array,
 * every layer resampled to the same power-of-two size (the largest texture,
 * capped at maxSize). Shaders decode sRGB themselves (per-map flag), because
 * rgba8unorm-srgb cannot be written by the mipmap compute shader.
 */
export class TextureArrayBuilder {
  private readonly device: GPUDevice;
  private pipeline: GPUComputePipeline | null = null;

  constructor(device: GPUDevice) {
    this.device = device;
  }

  async init(): Promise<void> {
    this.pipeline = await createComputePipeline(this.device, 'texture-mips', mipWGSL, 'main');
  }

  /** A 1×1 placeholder for scenes without textures. */
  empty(): TextureArray {
    const texture = this.device.createTexture({
      label: 'textures-empty', size: [1, 1, 1], format: 'rgba8unorm',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
    this.device.queue.writeTexture({ texture }, new Uint8Array([255, 255, 255, 255]), { bytesPerRow: 4 }, [1, 1, 1]);
    return { texture, view: texture.createView({ dimension: '2d-array' }), size: 1 };
  }

  /** Layer size for these textures. */
  static layerSize(textures: Texture[], maxSize: number): number {
    const largest = Math.max(1, ...textures.map((t) => Math.max(t.width, t.height)));
    let size = 1;
    while (size < largest && size * 2 <= maxSize) size *= 2;
    return size;
  }

  /** Upload (a few layers at a time, awaiting the GPU in between) and build mipmaps. */
  async build(textures: Texture[], maxSize: number, cancelled: () => boolean): Promise<TextureArray | null> {
    if (!textures.length || !this.pipeline) return this.empty();
    const layers = Math.min(textures.length, this.device.limits.maxTextureArrayLayers);
    if (layers < textures.length) console.warn(`Helios: only ${layers} of ${textures.length} textures fit in a texture array`);
    const size = TextureArrayBuilder.layerSize(textures, Math.min(maxSize, this.device.limits.maxTextureDimension2D));
    const mips = Math.log2(size) + 1;
    const texture = this.device.createTexture({
      label: 'textures', size: [size, size, layers], format: 'rgba8unorm', mipLevelCount: mips,
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT,
    });

    let pending = 0;
    for (let layer = 0; layer < layers; layer++) {
      if (cancelled()) { texture.destroy(); return null; }
      const src = textures[layer].source;
      if (isPixels(src)) {
        const data = resample(src, size);
        this.device.queue.writeTexture({ texture, origin: [0, 0, layer] }, data, { bytesPerRow: size * 4, rowsPerImage: size }, [size, size, 1]);
      } else {
        const bitmap = src.width === size && src.height === size ? src : await createImageBitmap(src, {
          resizeWidth: size, resizeHeight: size, resizeQuality: 'high', colorSpaceConversion: 'none', premultiplyAlpha: 'none',
        });
        this.device.queue.copyExternalImageToTexture({ source: bitmap }, { texture, origin: [0, 0, layer], premultipliedAlpha: false }, [size, size, 1]);
        if (bitmap !== src) bitmap.close();
      }
      pending += size * size * 4;
      if (pending >= UPLOAD_CHUNK_BYTES) {
        await this.device.queue.onSubmittedWorkDone();
        pending = 0;
      }
    }

    // Mipmaps: one dispatch per level over all layers.
    const flags = new Uint32Array(Math.max(4, layers));
    for (let i = 0; i < layers; i++) flags[i] = textures[i].colorSpace === 'srgb' ? 1 : 0;
    const flagBuffer = this.device.createBuffer({ label: 'texture-srgb-flags', size: flags.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    this.device.queue.writeBuffer(flagBuffer, 0, flags);
    const encoder = this.device.createCommandEncoder({ label: 'texture-mips' });
    const pass = encoder.beginComputePass({ label: 'texture-mips' });
    pass.setPipeline(this.pipeline);
    for (let level = 1; level < mips; level++) {
      const s = size >> level;
      const view = (mip: number) => texture.createView({ dimension: '2d-array', baseMipLevel: mip, mipLevelCount: 1 });
      pass.setBindGroup(0, this.device.createBindGroup({
        layout: this.pipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: view(level - 1) },
          { binding: 1, resource: view(level) },
          { binding: 2, resource: { buffer: flagBuffer } },
        ],
      }));
      pass.dispatchWorkgroups(Math.ceil(s / 8), Math.ceil(s / 8), layers);
    }
    pass.end();
    this.device.queue.submit([encoder.finish()]);
    await this.device.queue.onSubmittedWorkDone();
    flagBuffer.destroy();
    if (cancelled()) { texture.destroy(); return null; }
    return { texture, view: texture.createView({ dimension: '2d-array' }), size };
  }
}

/** Box-filter (or nearest-neighbour when enlarging) raw RGBA8 pixels to size × size. */
function resample(p: TexturePixels, size: number): Uint8Array<ArrayBuffer> {
  const out = new Uint8Array(size * size * 4);
  if (p.width === size && p.height === size) {
    out.set(p.data.subarray(0, out.length));
    return out;
  }
  const fx = p.width / size, fy = p.height / size;
  for (let y = 0; y < size; y++) {
    const y0 = Math.floor(y * fy), y1 = Math.max(y0 + 1, Math.floor((y + 1) * fy));
    for (let x = 0; x < size; x++) {
      const x0 = Math.floor(x * fx), x1 = Math.max(x0 + 1, Math.floor((x + 1) * fx));
      const sum = [0, 0, 0, 0];
      for (let sy = y0; sy < y1; sy++) for (let sx = x0; sx < x1; sx++) {
        const i = (sy * p.width + sx) * 4;
        for (let k = 0; k < 4; k++) sum[k] += p.data[i + k];
      }
      const n = (y1 - y0) * (x1 - x0), o = (y * size + x) * 4;
      for (let k = 0; k < 4; k++) out[o + k] = Math.round(sum[k] / n);
    }
  }
  return out;
}
