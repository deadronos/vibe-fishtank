/**
 * Slow, spatially coherent 3D water current field shared across the aquarium.
 *
 * Plants (GLSL/WGSL vertex shaders), suspended dust, and sinking food all sample
 * this same noise-based field so currents read as one continuous medium.
 */

import { mix, type Vec3 } from "./math";

/** Constants mirrored into the plant vertex shaders so CPU and GPU sample the identical field. */
export const FLOW_CONFIG = {
  /** Spatial frequency of current eddies in world units^-1. */
  scale: 1.15,
  /** Slow drift velocity through the noise volume over time. */
  timeDrift: [0.055, -0.025, 0.042] as Vec3,
  /** Decorrelated lattice offsets for X, Y, Z velocity components. */
  offsetX: [11.3, 27.1, 41.7] as Vec3,
  offsetY: [53.9, 13.7, 7.1] as Vec3,
  offsetZ: [23.5, 67.3, 19.9] as Vec3,
  /** Peak velocity scale in world units/sec (noise - 0.5 spans [-0.5, 0.5]). */
  strength: [0.09, 0.036, 0.072] as Vec3,
} as const;

const fract = (x: number): number => x - Math.floor(x);

/** Mirrors NOISE_GLSL / NOISE_WGSL `hash13` so CPU and GPU evaluate the same lattice hash. */
export function hash13(px: number, py: number, pz: number): number {
  let x = fract(px * 0.1031);
  let y = fract(py * 0.1031);
  let z = fract(pz * 0.1031);
  const d = x * (z + 31.32) + y * (y + 31.32) + z * (x + 31.32);
  x += d;
  y += d;
  z += d;
  return fract((x + y) * z);
}

/** Smooth trilinear value noise in [0, 1], identical to NOISE_GLSL / NOISE_WGSL `vnoise`. */
export function flowNoise(x: number, y: number, z: number): number {
  const ix = Math.floor(x);
  const iy = Math.floor(y);
  const iz = Math.floor(z);
  let qx = x - ix;
  let qy = y - iy;
  let qz = z - iz;
  qx = qx * qx * (3 - 2 * qx);
  qy = qy * qy * (3 - 2 * qy);
  qz = qz * qz * (3 - 2 * qz);
  return mix(
    mix(
      mix(hash13(ix, iy, iz), hash13(ix + 1, iy, iz), qx),
      mix(hash13(ix, iy + 1, iz), hash13(ix + 1, iy + 1, iz), qx),
      qy,
    ),
    mix(
      mix(hash13(ix, iy, iz + 1), hash13(ix + 1, iy, iz + 1), qx),
      mix(hash13(ix, iy + 1, iz + 1), hash13(ix + 1, iy + 1, iz + 1), qx),
      qy,
    ),
    qz,
  );
}

/**
 * Samples the shared underwater current velocity (world units/sec) at `(x, y, z)` and `time`.
 * Bounded within `[-strength[i] * 0.5, +strength[i] * 0.5]` per axis.
 */
export function waterFlow(x: number, y: number, z: number, time: number): Vec3 {
  const { scale, timeDrift, offsetX, offsetY, offsetZ, strength } = FLOW_CONFIG;
  const px = x * scale + time * timeDrift[0];
  const py = y * scale + time * timeDrift[1];
  const pz = z * scale + time * timeDrift[2];
  return [
    (flowNoise(px + offsetX[0], py + offsetX[1], pz + offsetX[2]) - 0.5) * strength[0],
    (flowNoise(px + offsetY[0], py + offsetY[1], pz + offsetY[2]) - 0.5) * strength[1],
    (flowNoise(px + offsetZ[0], py + offsetZ[1], pz + offsetZ[2]) - 0.5) * strength[2],
  ];
}
