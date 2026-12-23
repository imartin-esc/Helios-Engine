import { commonWGSL } from './common.wgsl.ts';

/**
 * Sun shadow map: depth of the opaque scene seen from the sun, one cascade
 * per draw (render/passes/ShadowPass.ts). Vertices come from the path
 * tracer's triangle buffer like the visibility pass. Glass casts a full
 * shadow here; the light it focuses comes back as caustic photons (light
 * tracing), which gives the dark rim and bright centre of a real glass
 * shadow. Sunlight through large windows is lost (a coloured transmission
 * map would fix that).
 */
export const shadowWGSL = /* wgsl */ `
${commonWGSL}

struct CascadeRows { x: vec4f, y: vec4f, z: vec4f, pad: vec4f }

@group(0) @binding(0) var<uniform> c: CascadeRows;
@group(0) @binding(1) var<storage, read> triangles: array<Triangle>;

@vertex
fn vs(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4f {
  let tri = triangles[vi / 3u];
  let corner = vi % 3u;
  let p = vec4f(select(select(tri.v2.xyz, tri.v1.xyz, corner == 1u), tri.v0.xyz, corner == 0u), 1.0);
  return vec4f(dot(c.x, p) * 2.0 - 1.0, 1.0 - dot(c.y, p) * 2.0, dot(c.z, p), 1.0);
}
`;
