/**
 * Helios — a WebGPU hybrid renderer (rasterisation + ray tracing + ray marching).
 * Public API entry point. Anything not exported here is internal.
 */
export { VERSION } from './version.ts';

export { Engine, type EngineOptions, type FrameCallback, type QualityCallback } from './core/Engine.ts';
export { type AutoQualityOptions } from './core/AutoQuality.ts';
export { GPUContext, WebGPUUnsupportedError, type GPUContextOptions } from './core/GPUContext.ts';

export { Renderer, type RenderStats } from './render/Renderer.ts';
export {
  QUALITY_PRESETS,
  presetSettings,
  type QualityPreset,
  type PrimaryVisibility,
  type Shading,
  type RenderSettings,
  type Tonemap,
} from './render/RenderSettings.ts';

export { Scene, type CompiledScene } from './scene/Scene.ts';
export { Mesh } from './scene/Mesh.ts';
export { Geometry } from './scene/Geometry.ts';
export { Material, type MaterialOptions, type UVTransform } from './scene/Material.ts';
export {
  Texture,
  type TextureOptions,
  type TextureSource,
  type TexturePixels,
  type TextureWrap,
  type TextureColorSpace,
} from './scene/Texture.ts';
export { Camera } from './scene/Camera.ts';
export { Environment } from './scene/Environment.ts';
export { Atmosphere, sunPosition, type SunPositionOptions } from './scene/Atmosphere.ts';
export { Clouds, Fog } from './scene/Clouds.ts';
export { createBox, createPlane, createSphere } from './scene/primitives.ts';
export { loadGLTF, parseGLTF, type GLTFOptions, type GLTFResult, type GLTFCamera, type GLTFResolver } from './loaders/GLTFLoader.ts';

export { OrbitControls } from './controls/OrbitControls.ts';
export { FlyControls, type FlyControlsOptions } from './controls/FlyControls.ts';

export { vec3, type Vec3 } from './math/vec3.ts';
export { mat4, type Mat4 } from './math/mat4.ts';
export { buildBVH, type BVH } from './accel/BVH.ts';
