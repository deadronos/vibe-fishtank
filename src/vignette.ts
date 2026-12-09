/**
 * Aspect-aware circular vignette math for the composite pass.
 *
 * Scaling `uv - 0.5` by `vignetteScale(width, height)` converts UV offsets into
 * isotropic screen-space coordinates normalized so the four screen corners sit
 * at squared radius `0.5` (`dot(q, q) == 0.5`). That keeps the falloff circular
 * in pixels at every aspect ratio without stretching or over-darkening ultrawide edges.
 */

export const VIGNETTE_STRENGTH = 0.5;

/** Returns `[scaleX, scaleY]` multiplying `uv - 0.5` before `dot(q, q)`. */
export function vignetteScale(width: number, height: number): readonly [number, number] {
  if (!(width > 0 && height > 0) || !Number.isFinite(width) || !Number.isFinite(height)) {
    return [1, 1];
  }
  const aspect = width / height;
  const norm = Math.SQRT2 / Math.hypot(aspect, 1);
  return [aspect * norm, norm];
}

/** Returns the linear HDR vignette multiplier in `[0, 1]` at normalized UV `(u, v)`. */
export function vignetteGain(u: number, v: number, width: number, height: number): number {
  const [sx, sy] = vignetteScale(width, height);
  const qx = (u - 0.5) * sx;
  const qy = (v - 0.5) * sy;
  return Math.max(0, 1 - (qx * qx + qy * qy) * VIGNETTE_STRENGTH);
}
