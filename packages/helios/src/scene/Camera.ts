import { vec3, type Vec3 } from '../math/vec3.ts';

/** Physically-inspired thin-lens perspective camera. */
export class Camera {
  position: Vec3 = [0, 1, 5];
  target: Vec3 = [0, 1, 0];
  up: Vec3 = [0, 1, 0];
  /** Vertical field of view in degrees. */
  fov = 45;
  /** Lens radius in world units. 0 = pinhole (everything in focus). */
  aperture = 0;
  /** Distance to the focal plane. If <= 0 the distance to `target` is used. */
  focusDistance = 0;
  /** Exposure in stops (EV offset). 0 = neutral. */
  exposure = 0;
  /**
   * Meter the sun and sky and expose for them automatically (for day/night
   * cycles). `exposure` is then added on top as compensation.
   */
  autoExposure = false;

  constructor(init?: Partial<Pick<Camera, 'position' | 'target' | 'up' | 'fov' | 'aperture' | 'focusDistance' | 'exposure' | 'autoExposure'>>) {
    Object.assign(this, init);
  }

  lookAt(target: Vec3): this {
    this.target = target;
    return this;
  }

  /** Orthonormal basis: right, up, forward (forward points towards the target). */
  basis(): { right: Vec3; up: Vec3; forward: Vec3 } {
    const forward = vec3.normalize(vec3.sub(this.target, this.position));
    let right = vec3.cross(forward, this.up);
    if (vec3.length(right) < 1e-6) right = vec3.cross(forward, [0, 0, 1]);
    right = vec3.normalize(right);
    const up = vec3.cross(right, forward);
    return { right, up, forward };
  }

  get effectiveFocusDistance(): number {
    return this.focusDistance > 0 ? this.focusDistance : vec3.length(vec3.sub(this.target, this.position));
  }

  /**
   * A value that changes whenever anything affecting the rendered image changes.
   * The renderer uses it to know when to restart progressive accumulation.
   */
  signature(): string {
    return [...this.position, ...this.target, ...this.up, this.fov, this.aperture, this.focusDistance].join(',');
  }
}
