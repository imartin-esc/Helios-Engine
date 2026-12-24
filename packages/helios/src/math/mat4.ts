import type { Vec3 } from './vec3.ts';

/** Column-major 4x4 matrix (same layout as WGSL `mat4x4f`). */
export type Mat4 = Float32Array;

export const mat4 = {
  identity(): Mat4 {
    const m = new Float32Array(16);
    m[0] = m[5] = m[10] = m[15] = 1;
    return m;
  },

  multiply(a: Mat4, b: Mat4): Mat4 {
    const out = new Float32Array(16);
    for (let c = 0; c < 4; c++) {
      for (let r = 0; r < 4; r++) {
        let s = 0;
        for (let k = 0; k < 4; k++) s += a[k * 4 + r] * b[c * 4 + k];
        out[c * 4 + r] = s;
      }
    }
    return out;
  },

  translation(t: Vec3): Mat4 {
    const m = mat4.identity();
    m[12] = t[0];
    m[13] = t[1];
    m[14] = t[2];
    return m;
  },

  scaling(s: Vec3 | number): Mat4 {
    const v = typeof s === 'number' ? [s, s, s] : s;
    const m = mat4.identity();
    m[0] = v[0];
    m[5] = v[1];
    m[10] = v[2];
    return m;
  },

  /** Rotation from Euler angles in radians, applied in X, then Y, then Z order. */
  rotationEuler(r: Vec3): Mat4 {
    const [cx, sx] = [Math.cos(r[0]), Math.sin(r[0])];
    const [cy, sy] = [Math.cos(r[1]), Math.sin(r[1])];
    const [cz, sz] = [Math.cos(r[2]), Math.sin(r[2])];
    const rx = mat4.identity();
    rx[5] = cx; rx[6] = sx; rx[9] = -sx; rx[10] = cx;
    const ry = mat4.identity();
    ry[0] = cy; ry[2] = -sy; ry[8] = sy; ry[10] = cy;
    const rz = mat4.identity();
    rz[0] = cz; rz[1] = sz; rz[4] = -sz; rz[5] = cz;
    return mat4.multiply(rz, mat4.multiply(ry, rx));
  },

  /** T * R * S */
  compose(translation: Vec3, rotation: Vec3, scale: Vec3 | number): Mat4 {
    return mat4.multiply(mat4.translation(translation), mat4.multiply(mat4.rotationEuler(rotation), mat4.scaling(scale)));
  },

  transformPoint(m: Mat4, p: Vec3): Vec3 {
    const [x, y, z] = p;
    const w = m[3] * x + m[7] * y + m[11] * z + m[15] || 1;
    return [
      (m[0] * x + m[4] * y + m[8] * z + m[12]) / w,
      (m[1] * x + m[5] * y + m[9] * z + m[13]) / w,
      (m[2] * x + m[6] * y + m[10] * z + m[14]) / w,
    ];
  },

  /**
   * Inverse-transpose of the upper 3x3, returned as a 9-element column-major array.
   * Use with {@link mat4.transformNormal} so non-uniform scale keeps normals correct.
   */
  normalMatrix(m: Mat4): Float32Array {
    const a = m[0], b = m[4], c = m[8];
    const d = m[1], e = m[5], f = m[9];
    const g = m[2], h = m[6], i = m[10];
    const A = e * i - f * h, B = -(d * i - f * g), C = d * h - e * g;
    const det = a * A + b * B + c * C;
    const inv = det !== 0 ? 1 / det : 0;
    // inverse-transpose == cofactor matrix / det
    const out = new Float32Array(9);
    out[0] = A * inv; out[3] = B * inv; out[6] = C * inv;
    out[1] = -(b * i - c * h) * inv; out[4] = (a * i - c * g) * inv; out[7] = -(a * h - b * g) * inv;
    out[2] = (b * f - c * e) * inv; out[5] = -(a * f - c * d) * inv; out[8] = (a * e - b * d) * inv;
    // The above is laid out so that out[col*3+row] = cofactor(row, col) / det,
    // i.e. the inverse transpose in column-major order.
    return out;
  },

  /** Inverse of an affine matrix (rotation/scale/shear + translation). */
  invertAffine(m: Mat4): Mat4 {
    const n = mat4.normalMatrix(m); // inverse-transpose of the 3x3
    const out = mat4.identity();
    for (let c = 0; c < 3; c++) for (let r = 0; r < 3; r++) out[c * 4 + r] = n[r * 3 + c];
    for (let r = 0; r < 3; r++) out[12 + r] = -(out[r] * m[12] + out[4 + r] * m[13] + out[8 + r] * m[14]);
    return out;
  },

  transformNormal(n3: Float32Array, n: Vec3): Vec3 {
    const x = n3[0] * n[0] + n3[3] * n[1] + n3[6] * n[2];
    const y = n3[1] * n[0] + n3[4] * n[1] + n3[7] * n[2];
    const z = n3[2] * n[0] + n3[5] * n[1] + n3[8] * n[2];
    const l = Math.hypot(x, y, z) || 1;
    return [x / l, y / l, z / l];
  },
};
