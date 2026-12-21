/** Compile a WGSL compute shader, surfacing compiler errors with line numbers. */
export async function createComputePipeline(device: GPUDevice, label: string, code: string, entryPoint = 'main'): Promise<GPUComputePipeline> {
  const module = device.createShaderModule({ label: `${label}.wgsl`, code });
  const info = await module.getCompilationInfo();
  const errors = info.messages.filter((m) => m.type === 'error');
  if (errors.length) {
    throw new Error(`${label} shader failed to compile:\n` + errors.map((m) => `${m.lineNum}:${m.linePos} ${m.message}`).join('\n'));
  }
  return device.createComputePipelineAsync({ label, layout: 'auto', compute: { module, entryPoint } });
}

const ids = new WeakMap<GPUBuffer, number>();
let nextId = 1;

/** Stable key for a set of buffers, for caching bind groups. */
export function bufferKey(...buffers: GPUBuffer[]): string {
  return buffers
    .map((b) => {
      let id = ids.get(b);
      if (id === undefined) ids.set(b, (id = nextId++));
      return id;
    })
    .join(':');
}
