/**
 * A layer of volumetric cumulus clouds, ray marched through a 3D noise
 * texture (in the style of Schneider's "Nubis" clouds) and lit by the same
 * sun and sky as the atmosphere. Clouds shade the scene below them and
 * darken the sky light reaching it.
 *
 * Needs `Environment.atmosphere`: the layer sits on the same planet, and
 * the air between you and distant clouds fades them into the sky.
 * Altitudes are in kilometres above the ground.
 */
export class Clouds {
  /** Fraction of the sky covered, 0 (clear) – 1 (overcast). */
  coverage = 0.45;
  /** Extinction per metre in the densest parts. Real cumulus are around 0.02–0.1; lower = wispier, more see-through. */
  density = 0.03;
  /** Altitude of the cloud base (km). */
  altitude = 1.5;
  /** Thickness of the cloud layer (km). */
  thickness = 2.5;
  /** Size of the cloud shapes. 1 = typical fair-weather cumulus (puffs about 1–2 km across). */
  scale = 1;
  /** How much small-scale detail erodes the edges, 0 (soft blobs) – 1 (wispy, billowy). */
  detail = 0.5;
  /** Forward scattering (Henyey-Greenstein g, 0–0.95): the bright silver lining around clouds in front of the sun. */
  forwardScattering = 0.6;
  /** Wind in metres per second along world +X and +Z. Moving clouds restart convergence every frame. */
  wind: [number, number] = [0, 0];
  /** How far the wind has carried the clouds so far (km along X and Z). Changed by {@link advance}. */
  offset: [number, number] = [0, 0];

  /** Move the clouds with the wind for `seconds` of time. */
  advance(seconds: number): this {
    this.offset = [this.offset[0] + (this.wind[0] * seconds) / 1000, this.offset[1] + (this.wind[1] * seconds) / 1000];
    return this;
  }
}

/**
 * Exponential height fog: a participating medium filling the scene, densest
 * at `baseHeight` and thinning out above it. Path traced, so sunlight and
 * lamps cast visible shafts (god rays) through it and it glows around lights.
 * Lengths are in scene units.
 */
export class Fog {
  /** Extinction per scene unit at `baseHeight`. Visibility is about 3 / density. */
  density = 0.01;
  /** Height over which the density falls by a factor e (scene units). Infinity = the same density everywhere. */
  heightFalloff = 20;
  /** Height where the fog has its `density` (it is denser below). */
  baseHeight = 0;
  /** Single-scattering albedo: the colour of the fog (1 = white, scatters everything, absorbs nothing). */
  color: [number, number, number] = [1, 1, 1];
  /** Henyey-Greenstein g: 0 scatters evenly, towards 0.9 glows strongly around lights you look towards. */
  anisotropy = 0.4;
  /** Limit the fog to an axis-aligned box (scene units), e.g. a room. null = everywhere. */
  bounds: { min: [number, number, number]; max: [number, number, number] } | null = null;
}
