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
   * Expose automatically, like the eye or a camera's meter: the image is
   * metered (centre weighted, ignoring deep shadows and the sun or sky) and
   * exposure adapts over a fraction of a second. Shaded interiors are
   * brightened most of the way, so they still read as darker than daylight;
   * night stays dark. `exposure` is then added on top as compensation.
   */
  autoExposure = false;
  /**
   * Bloom: the glow a real lens spreads around bright light, 0 (off) – 1.
   * This fraction of the image is replaced by a wide blur of itself, so only
   * light far brighter than its surroundings (the sun, lamps, glints) shows a
   * visible halo. Around 0.02–0.06 looks natural.
   */
  bloom = 0.04;
  /**
   * God rays: streaks of sunlight fanning out from the sun through gaps in
   * clouds, trees or buildings (a screen-space effect, so the sun must be on
   * or near the screen). 0 = off, 1 = strong. For physically traced light
   * shafts that also work with lamps and off-screen suns, use `Environment.fog`.
   */
  godRays = 0;
  /** How far god rays reach from the sun, 0–1. 1 = right across the screen; lower = shorter rays. */
  godRayLength = 1;
  /**
   * Lens flare: ghosts (tinted reflections between lens elements, mirrored
   * through the image centre) and a halo around very bright light such as
   * the sun or a lamp seen directly. 0 = off, 1 = strong; 0.3–0.6 is typical.
   */
  lensFlare = 0;
  /**
   * Vignette: the darkening towards the image corners that every lens has
   * (cos⁴ falloff). 0 = off, 1 = natural for a ~80° diagonal field of view
   * (corners about 1.6 stops darker); 0.3–0.5 is subtle.
   */
  vignette = 0;

  constructor(init?: Partial<Pick<Camera, 'position' | 'target' | 'up' | 'fov' | 'aperture' | 'focusDistance' | 'exposure' | 'autoExposure' | 'bloom' | 'godRays' | 'godRayLength' | 'lensFlare' | 'vignette'>>) {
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
