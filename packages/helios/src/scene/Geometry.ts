/**
 * Indexed triangle geometry in object space.
 * Normals are per-vertex; if omitted they are generated (flat-ish, area weighted).
 * Texture coordinates are optional.
 */
export class Geometry {
  readonly positions: Float32Array;
  readonly normals: Float32Array;
  readonly indices: Uint32Array;
  /** Texture coordinates (2 per vertex; (0, 0) = top-left of the image), or null. */
  readonly uvs: Float32Array | null;

  constructor(positions: Float32Array, indices: Uint32Array, normals?: Float32Array, uvs?: Float32Array | null) {
    if (positions.length % 3 !== 0) throw new Error('Geometry: positions length must be a multiple of 3');
    if (indices.length % 3 !== 0) throw new Error('Geometry: indices length must be a multiple of 3');
    this.positions = positions;
    this.indices = indices;
    this.normals = normals ?? Geometry.computeNormals(positions, indices);
    if (uvs && uvs.length !== (positions.length / 3) * 2) throw new Error('Geometry: uvs must hold 2 values per vertex');
    this.uvs = uvs ?? null;
  }

  get vertexCount(): number {
    return this.positions.length / 3;
  }

  get triangleCount(): number {
    return this.indices.length / 3;
  }

  /** Area-weighted smooth vertex normals. */
  static computeNormals(positions: Float32Array, indices: Uint32Array): Float32Array {
    const n = new Float32Array(positions.length);
    for (let t = 0; t < indices.length; t += 3) {
      const i0 = indices[t] * 3, i1 = indices[t + 1] * 3, i2 = indices[t + 2] * 3;
      const e1x = positions[i1] - positions[i0], e1y = positions[i1 + 1] - positions[i0 + 1], e1z = positions[i1 + 2] - positions[i0 + 2];
      const e2x = positions[i2] - positions[i0], e2y = positions[i2 + 1] - positions[i0 + 1], e2z = positions[i2 + 2] - positions[i0 + 2];
      const cx = e1y * e2z - e1z * e2y, cy = e1z * e2x - e1x * e2z, cz = e1x * e2y - e1y * e2x;
      for (const i of [i0, i1, i2]) {
        n[i] += cx;
        n[i + 1] += cy;
        n[i + 2] += cz;
      }
    }
    for (let i = 0; i < n.length; i += 3) {
      const l = Math.hypot(n[i], n[i + 1], n[i + 2]) || 1;
      n[i] /= l;
      n[i + 1] /= l;
      n[i + 2] /= l;
    }
    return n;
  }
}
