import { Geometry } from './Geometry.ts';

/** Axis-aligned box centred at the origin. Each face has its own vertices for hard edges. */
export function createBox(width = 1, height = 1, depth = 1): Geometry {
  const x = width / 2, y = height / 2, z = depth / 2;
  // [normal, u-axis, v-axis] per face
  const faces: [number[], number[], number[]][] = [
    [[1, 0, 0], [0, 0, -1], [0, 1, 0]],
    [[-1, 0, 0], [0, 0, 1], [0, 1, 0]],
    [[0, 1, 0], [1, 0, 0], [0, 0, -1]],
    [[0, -1, 0], [1, 0, 0], [0, 0, 1]],
    [[0, 0, 1], [1, 0, 0], [0, 1, 0]],
    [[0, 0, -1], [-1, 0, 0], [0, 1, 0]],
  ];
  const ext = [x, y, z];
  const pos: number[] = [], nrm: number[] = [], idx: number[] = [], uv: number[] = [];
  for (const [n, u, v] of faces) {
    const base = pos.length / 3;
    for (const [su, sv] of [[-1, -1], [1, -1], [1, 1], [-1, 1]]) {
      for (let k = 0; k < 3; k++) {
        pos.push((n[k] + u[k] * su + v[k] * sv) * ext[k]);
        nrm.push(n[k]);
      }
      uv.push((su + 1) / 2, (1 - sv) / 2);
    }
    idx.push(base, base + 1, base + 2, base, base + 2, base + 3);
  }
  return new Geometry(new Float32Array(pos), new Uint32Array(idx), new Float32Array(nrm), new Float32Array(uv));
}

/** Plane in XZ facing +Y, centred at the origin. UVs span [0, 1] (u along +X, v along +Z). */
export function createPlane(width = 1, depth = 1): Geometry {
  const x = width / 2, z = depth / 2;
  return new Geometry(
    new Float32Array([-x, 0, z, x, 0, z, x, 0, -z, -x, 0, -z]),
    new Uint32Array([0, 1, 2, 0, 2, 3]),
    new Float32Array([0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0]),
    new Float32Array([0, 1, 1, 1, 1, 0, 0, 0]),
  );
}

/** UV sphere with smooth normals. */
export function createSphere(radius = 1, widthSegments = 48, heightSegments = 32): Geometry {
  const pos: number[] = [], nrm: number[] = [], idx: number[] = [], uv: number[] = [];
  for (let y = 0; y <= heightSegments; y++) {
    const v = y / heightSegments;
    const theta = v * Math.PI;
    for (let x = 0; x <= widthSegments; x++) {
      const u = x / widthSegments;
      const phi = u * Math.PI * 2;
      const nx = -Math.cos(phi) * Math.sin(theta);
      const ny = Math.cos(theta);
      const nz = Math.sin(phi) * Math.sin(theta);
      pos.push(nx * radius, ny * radius, nz * radius);
      nrm.push(nx, ny, nz);
      uv.push(u, v);
    }
  }
  const row = widthSegments + 1;
  for (let y = 0; y < heightSegments; y++) {
    for (let x = 0; x < widthSegments; x++) {
      const a = y * row + x, b = a + row, c = b + 1, d = a + 1;
      if (y !== 0) idx.push(a, b, d);
      if (y !== heightSegments - 1) idx.push(b, c, d);
    }
  }
  return new Geometry(new Float32Array(pos), new Uint32Array(idx), new Float32Array(nrm), new Float32Array(uv));
}
