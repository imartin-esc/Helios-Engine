import type { Camera } from '../scene/Camera.ts';
import { vec3, type Vec3 } from '../math/vec3.ts';

export interface FlyControlsOptions {
  /** Element that receives key events. Default `window`. */
  target?: EventTarget;
  /**
   * Movement speed in world units per second. Default: half the current
   * camera-to-target distance, so it suits the scene's scale.
   */
  moveSpeed?: number;
  /** Look speed in radians per second for the arrow keys. Default 1.5 (~86°/s). */
  lookSpeed?: number;
}

/**
 * Keyboard fly camera. Call {@link update} every frame (e.g. from
 * `engine.onFrame`).
 *
 *   W / S        forward / back (along the view direction)
 *   A / D        strafe left / right
 *   Q / E        down / up (world vertical)
 *   ← → ↑ ↓      turn left / right, tilt up / down
 *   Shift        3× faster
 *
 * Moves the camera's target along with its position, so it combines with
 * {@link OrbitControls}: orbiting continues around the point in front of you.
 * Keys are ignored while a form control (slider, text field, select) has focus.
 */
export class FlyControls {
  readonly camera: Camera;
  moveSpeed: number;
  lookSpeed: number;
  enabled = true;

  private readonly target: EventTarget;
  private readonly keys = new Set<string>();
  private readonly onKeyDown: (e: Event) => void;
  private readonly onKeyUp: (e: Event) => void;
  private readonly onBlur: () => void;

  constructor(camera: Camera, options: FlyControlsOptions = {}) {
    this.camera = camera;
    this.target = options.target ?? window;
    const hasWindow = typeof window !== 'undefined';
    this.moveSpeed = options.moveSpeed ?? Math.max(0.1, 0.5 * vec3.length(vec3.sub(camera.target, camera.position)));
    this.lookSpeed = options.lookSpeed ?? 1.5;

    this.onKeyDown = (ev) => {
      const e = ev as KeyboardEvent;
      if (!this.enabled || e.ctrlKey || e.metaKey || e.altKey || isFormControl(e.target)) return;
      const code = e.code;
      if (!HANDLED.has(code)) return;
      this.keys.add(code);
      if (!code.startsWith('Shift')) e.preventDefault(); // no page scrolling on arrow keys
    };
    this.onKeyUp = (ev) => this.keys.delete((ev as KeyboardEvent).code);
    this.onBlur = () => this.keys.clear();
    this.target.addEventListener('keydown', this.onKeyDown);
    this.target.addEventListener('keyup', this.onKeyUp);
    if (hasWindow) window.addEventListener('blur', this.onBlur);
  }

  /** True while any movement key is held. */
  get active(): boolean {
    return this.keys.size > 0;
  }

  /** Apply held keys for a frame of `dt` seconds. */
  update(dt: number): void {
    if (!this.enabled || this.keys.size === 0 || dt <= 0) return;
    const k = this.keys;
    const axis = (pos: string, neg: string) => (k.has(pos) ? 1 : 0) - (k.has(neg) ? 1 : 0);
    const fast = k.has('ShiftLeft') || k.has('ShiftRight') ? 3 : 1;

    const yaw = axis('ArrowLeft', 'ArrowRight') * this.lookSpeed * dt;
    const pitch = axis('ArrowUp', 'ArrowDown') * this.lookSpeed * dt;
    if (yaw || pitch) this.look(yaw, pitch);

    const forward = axis('KeyW', 'KeyS');
    const strafe = axis('KeyD', 'KeyA');
    const lift = axis('KeyE', 'KeyQ');
    if (forward || strafe || lift) {
      const { right, forward: fwd } = this.camera.basis();
      const step = this.moveSpeed * fast * dt;
      let move: Vec3 = vec3.scale(fwd, forward * step);
      move = vec3.add(move, vec3.scale(right, strafe * step));
      move = vec3.add(move, [0, lift * step, 0]);
      this.camera.position = vec3.add(this.camera.position, move);
      this.camera.target = vec3.add(this.camera.target, move);
    }
  }

  /** Turn the view around the camera position (yaw about world up, pitch clamped short of vertical). */
  look(dYaw: number, dPitch: number): void {
    const c = this.camera;
    const offset = vec3.sub(c.target, c.position);
    const r = Math.max(1e-6, vec3.length(offset));
    let az = Math.atan2(offset[0], offset[2]);
    let el = Math.asin(Math.max(-1, Math.min(1, offset[1] / r)));
    az += dYaw;
    el = Math.max(-1.55, Math.min(1.55, el + dPitch));
    c.target = vec3.add(c.position, vec3.scale(vec3.fromSpherical(az, el), r));
  }

  dispose(): void {
    this.target.removeEventListener('keydown', this.onKeyDown);
    this.target.removeEventListener('keyup', this.onKeyUp);
    if (typeof window !== 'undefined') window.removeEventListener('blur', this.onBlur);
    this.keys.clear();
  }
}

const HANDLED = new Set([
  'KeyW', 'KeyA', 'KeyS', 'KeyD', 'KeyQ', 'KeyE',
  'ArrowLeft', 'ArrowRight', 'ArrowUp', 'ArrowDown',
  'ShiftLeft', 'ShiftRight',
]);

function isFormControl(t: EventTarget | null): boolean {
  if (typeof HTMLElement === 'undefined' || !t || !(t instanceof HTMLElement)) return false;
  return t.isContentEditable || t instanceof HTMLInputElement || t instanceof HTMLSelectElement || t instanceof HTMLTextAreaElement;
}
