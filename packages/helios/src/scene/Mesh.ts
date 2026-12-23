import type { Geometry } from './Geometry.ts';
import type { Material } from './Material.ts';
import { mat4, type Mat4 } from '../math/mat4.ts';
import type { Vec3 } from '../math/vec3.ts';

/** A geometry + material instance placed in the world. */
export class Mesh {
  geometry: Geometry;
  material: Material;
  position: Vec3 = [0, 0, 0];
  /** Euler rotation in radians (XYZ order). */
  rotation: Vec3 = [0, 0, 0];
  scale: Vec3 = [1, 1, 1];
  visible = true;
  name: string;
  /**
   * Extra object-to-world matrix applied before position/rotation/scale.
   * Loaders put a node's place in its file's hierarchy here (glTF), so the
   * mesh can still be moved with position/rotation/scale. null = identity.
   */
  transform: Mat4 | null = null;

  constructor(geometry: Geometry, material: Material, name = 'Mesh') {
    this.geometry = geometry;
    this.material = material;
    this.name = name;
  }

  get matrix(): Mat4 {
    const m = mat4.compose(this.position, this.rotation, this.scale);
    return this.transform ? mat4.multiply(m, this.transform) : m;
  }

  setPosition(x: number, y: number, z: number): this {
    this.position = [x, y, z];
    return this;
  }

  setRotation(x: number, y: number, z: number): this {
    this.rotation = [x, y, z];
    return this;
  }

  setScale(x: number, y = x, z = x): this {
    this.scale = [x, y, z];
    return this;
  }
}
