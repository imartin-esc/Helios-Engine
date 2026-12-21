import type { Camera } from '../scene/Camera.ts';
import { vec3, type Vec3 } from '../math/vec3.ts';

/**
 * Orbit / pan / dolly camera controls.
 *   left drag: orbit · right drag or shift+drag: pan · wheel: dolly
 */
export class OrbitControls {
  readonly camera: Camera;
  readonly element: HTMLElement;
  rotateSpeed = 0.005;
  panSpeed = 1;
  zoomSpeed = 0.0015;
  minDistance = 0.05;
  maxDistance = 1000;
  enabled = true;

  private dragging: 'orbit' | 'pan' | null = null;
  private lastX = 0;
  private lastY = 0;
  private readonly onDown: (e: PointerEvent) => void;
  private readonly onMove: (e: PointerEvent) => void;
  private readonly onUp: (e: PointerEvent) => void;
  private readonly onWheel: (e: WheelEvent) => void;
  private readonly onContext: (e: Event) => void;

  constructor(camera: Camera, element: HTMLElement) {
    this.camera = camera;
    this.element = element;
    element.style.touchAction = 'none';

    this.onDown = (e) => {
      if (!this.enabled) return;
      this.dragging = e.button === 2 || e.shiftKey ? 'pan' : 'orbit';
      this.lastX = e.clientX;
      this.lastY = e.clientY;
      element.setPointerCapture(e.pointerId);
    };
    this.onMove = (e) => {
      if (!this.dragging) return;
      const dx = e.clientX - this.lastX, dy = e.clientY - this.lastY;
      this.lastX = e.clientX;
      this.lastY = e.clientY;
      if (this.dragging === 'orbit') this.orbit(-dx * this.rotateSpeed, dy * this.rotateSpeed);
      else this.pan(dx, dy);
    };
    this.onUp = (e) => {
      this.dragging = null;
      if (element.hasPointerCapture(e.pointerId)) element.releasePointerCapture(e.pointerId);
    };
    this.onWheel = (e) => {
      if (!this.enabled) return;
      e.preventDefault();
      this.dolly(Math.exp(e.deltaY * this.zoomSpeed));
    };
    this.onContext = (e) => e.preventDefault();

    element.addEventListener('pointerdown', this.onDown);
    element.addEventListener('pointermove', this.onMove);
    element.addEventListener('pointerup', this.onUp);
    element.addEventListener('pointercancel', this.onUp);
    element.addEventListener('wheel', this.onWheel, { passive: false });
    element.addEventListener('contextmenu', this.onContext);
  }

  orbit(dAzimuth: number, dElevation: number): void {
    const c = this.camera;
    const offset = vec3.sub(c.position, c.target);
    const r = vec3.length(offset);
    let az = Math.atan2(offset[0], offset[2]);
    let el = Math.asin(Math.max(-1, Math.min(1, offset[1] / r)));
    az += dAzimuth;
    el = Math.max(-1.55, Math.min(1.55, el + dElevation));
    c.position = vec3.add(c.target, vec3.scale(vec3.fromSpherical(az, el), r));
  }

  pan(dxPixels: number, dyPixels: number): void {
    const c = this.camera;
    const { right, up } = c.basis();
    const dist = vec3.length(vec3.sub(c.position, c.target));
    const worldPerPixel = (2 * dist * Math.tan((c.fov * Math.PI) / 360)) / Math.max(1, this.element.clientHeight);
    const move: Vec3 = vec3.add(vec3.scale(right, -dxPixels * worldPerPixel * this.panSpeed), vec3.scale(up, dyPixels * worldPerPixel * this.panSpeed));
    c.position = vec3.add(c.position, move);
    c.target = vec3.add(c.target, move);
  }

  dolly(factor: number): void {
    const c = this.camera;
    const offset = vec3.sub(c.position, c.target);
    const r = Math.max(this.minDistance, Math.min(this.maxDistance, vec3.length(offset) * factor));
    c.position = vec3.add(c.target, vec3.scale(vec3.normalize(offset), r));
  }

  dispose(): void {
    const el = this.element;
    el.removeEventListener('pointerdown', this.onDown);
    el.removeEventListener('pointermove', this.onMove);
    el.removeEventListener('pointerup', this.onUp);
    el.removeEventListener('pointercancel', this.onUp);
    el.removeEventListener('wheel', this.onWheel);
    el.removeEventListener('contextmenu', this.onContext);
  }
}
