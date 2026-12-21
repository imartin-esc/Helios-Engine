/** Thrown when WebGPU is unavailable or the device cannot be created. */
export class WebGPUUnsupportedError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'WebGPUUnsupportedError';
  }
}

export interface GPUContextOptions {
  powerPreference?: GPUPowerPreference;
}

/**
 * Owns the adapter/device and exposes capability information. One GPUContext
 * can drive several canvases/renderers.
 */
export class GPUContext {
  readonly adapter: GPUAdapter;
  readonly device: GPUDevice;
  readonly format: GPUTextureFormat;
  readonly adapterInfo: GPUAdapterInfo | undefined;
  readonly hasTimestampQuery: boolean;
  lost: Promise<GPUDeviceLostInfo>;

  private constructor(adapter: GPUAdapter, device: GPUDevice) {
    this.adapter = adapter;
    this.device = device;
    this.format = navigator.gpu.getPreferredCanvasFormat();
    this.adapterInfo = adapter.info;
    this.hasTimestampQuery = device.features.has('timestamp-query');
    this.lost = device.lost;
  }

  static isSupported(): boolean {
    return typeof navigator !== 'undefined' && 'gpu' in navigator;
  }

  static async create(options: GPUContextOptions = {}): Promise<GPUContext> {
    if (!GPUContext.isSupported()) {
      throw new WebGPUUnsupportedError('WebGPU is not available in this browser. Try a recent Chrome, Edge, Safari or Firefox.');
    }
    const adapter = await navigator.gpu.requestAdapter({ powerPreference: options.powerPreference ?? 'high-performance' });
    if (!adapter) {
      throw new WebGPUUnsupportedError('No suitable GPU adapter found. WebGPU may be disabled (check browser flags / blocklist).');
    }
    // Ask for the adapter's maximum buffer sizes so large scenes fit.
    const requiredLimits: Record<string, number> = {
      maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize,
      maxBufferSize: adapter.limits.maxBufferSize,
    };
    const requiredFeatures: GPUFeatureName[] = [];
    if (adapter.features.has('timestamp-query')) requiredFeatures.push('timestamp-query');

    const device = await adapter.requestDevice({ requiredLimits, requiredFeatures, label: 'helios-device' });
    device.addEventListener('uncapturederror', (e) => {
      console.error('[helios] WebGPU error:', (e as GPUUncapturedErrorEvent).error.message);
    });
    return new GPUContext(adapter, device);
  }

  get description(): string {
    const i = this.adapterInfo;
    if (!i) return 'Unknown GPU';
    return [i.vendor, i.architecture, i.description].filter(Boolean).join(' ') || 'Unknown GPU';
  }

  destroy(): void {
    this.device.destroy();
  }
}
