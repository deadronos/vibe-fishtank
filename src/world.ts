/**
 * The shared world: the tank's dimensions, the volume of water in it, and the aquascape — where
 * the sand rises and where the stones, driftwood and plant thickets sit. The simulation and the
 * scene both read this, so neither depends on the other.
 */

import { fbm3 } from "./lib/noise";
import { clamp, mix, smoothstep, type Vec3 } from "./lib/math";

export const TANK = {
  halfX: 1.5,
  halfZ: 0.65,
  height: 1.4,
  water: 1.28,
} as const;

export const WATER_MIN: Vec3 = [-TANK.halfX, 0, -TANK.halfZ];
export const WATER_MAX: Vec3 = [TANK.halfX, TANK.water, TANK.halfZ];

export interface Stone {
  x: number;
  z: number;
  radius: number;
  height: number;
  seed: number;
}

/** A rising left group and a low right group, leaving open swimming room in the middle. */
export const STONES: readonly Stone[] = [
  { x: -0.82, z: -0.18, radius: 0.3, height: 0.5, seed: 1 },
  { x: -1.14, z: -0.3, radius: 0.22, height: 0.34, seed: 2 },
  { x: -0.5, z: -0.32, radius: 0.19, height: 0.27, seed: 3 },
  { x: -0.58, z: 0.08, radius: 0.13, height: 0.13, seed: 4 },
  { x: -1.1, z: 0.1, radius: 0.12, height: 0.11, seed: 5 },
  { x: 1.12, z: -0.34, radius: 0.2, height: 0.24, seed: 6 },
  { x: 0.88, z: -0.08, radius: 0.12, height: 0.11, seed: 7 },
  { x: 0.28, z: 0.26, radius: 0.08, height: 0.06, seed: 8 },
];

export const DRIFTWOOD: readonly (readonly Vec3[])[] = [
  [
    [-0.05, 0.16, -0.4],
    [0.14, 0.32, -0.34],
    [0.3, 0.52, -0.26],
    [0.5, 0.72, -0.24],
    [0.72, 0.86, -0.3],
    [0.98, 0.96, -0.34],
  ],
  [
    [0.3, 0.52, -0.26],
    [0.36, 0.72, -0.14],
    [0.32, 0.9, -0.08],
    [0.4, 1.04, -0.02],
  ],
  [
    [0.5, 0.72, -0.24],
    [0.62, 0.74, -0.08],
    [0.8, 0.72, 0.02],
  ],
  [
    [0.14, 0.32, -0.34],
    [-0.08, 0.44, -0.28],
    [-0.2, 0.62, -0.32],
  ],
];

/** Height of the substrate. It slopes up towards the back, as in a real planted tank. */
export function sandHeight(x: number, z: number): number {
  const back = smoothstep(TANK.halfZ, -TANK.halfZ, z);
  let h = 0.1 + back * 0.15 + fbm3(x * 1.3 + 7, 3, z * 1.9, 3) * 0.06 - 0.02;
  for (const stone of STONES) {
    const d = Math.hypot(x - stone.x, z - stone.z) / (stone.radius * 1.5);
    h += stone.radius * 0.1 * (1 - smoothstep(0.4, 1, d));
  }
  return h;
}

export interface Rosette {
  x: number;
  z: number;
  leaves: number;
  size: number;
  hue: number;
}

/** Specimen rosettes placed by hand in the midground and foreground. */
export const ROSETTES: readonly Rosette[] = [
  { x: -0.18, z: -0.42, leaves: 22, size: 0.62, hue: 0.5 },
  { x: 1.3, z: 0.0, leaves: 16, size: 0.5, hue: 0.3 },
  { x: -1.32, z: 0.3, leaves: 14, size: 0.42, hue: 0.94 },
  { x: 0.62, z: -0.46, leaves: 14, size: 0.46, hue: 0.94 },
  { x: -0.34, z: 0.26, leaves: 10, size: 0.2, hue: 0.8 },
  { x: 0.72, z: 0.34, leaves: 11, size: 0.2, hue: 0.8 },
];

export const VALLEY_THRESHOLD = 0.62;
export const VALLEY_STONE_CLEARANCE = 0.25;
export const VALLEY_Z_MAX = 0.05;

const valleyBackness = (z: number): number => 1 - clamp((z + TANK.halfZ) / 0.7, 0, 1);

/** Clump field shared between ribbon-grass placement and coarse thicket obstacles. */
export function valleyDensity(x: number, z: number): number {
  const clump = fbm3(x * 3.5, 1, z * 3.5, 2);
  const corner = Math.abs(x) / TANK.halfX;
  return clump + valleyBackness(z) * 0.3 + corner * 0.15;
}

/** Height multiplier for ribbon grass, taller near the back glass. */
export function valleyHeightScale(z: number): number {
  return 0.72 + 0.3 * valleyBackness(z);
}

export interface Obstacle {
  center: Vec3;
  /** Optional capsule end point; omitted for spherical obstacles. */
  end?: Vec3;
  radius: number;
}

const VALLEY_ROWS = [
  { z: -0.6, radius: 0.17, minDensity: 0.68 },
  { z: -0.42, radius: 0.14, minDensity: 0.74 },
  { z: -0.24, radius: 0.11, minDensity: 0.8 },
] as const;

const VALLEY_COLS = 13;

/** Coarse vertical capsule obstacles matching dense valley-grass clumps and rosettes. */
export function createPlantObstacles(): Obstacle[] {
  const obstacles: Obstacle[] = [];
  for (const row of VALLEY_ROWS) {
    const h = 0.72 * valleyHeightScale(row.z);
    for (let c = 0; c < VALLEY_COLS; c++) {
      const x = mix(-TANK.halfX + 0.1, TANK.halfX - 0.1, c / (VALLEY_COLS - 1));
      let hits = 0;
      let sum = 0;
      for (let dz = -0.06; dz <= 0.06; dz += 0.06) {
        for (let dx = -0.07; dx <= 0.07; dx += 0.07) {
          const sx = clamp(x + dx, -TANK.halfX + 0.03, TANK.halfX - 0.03);
          const sz = clamp(row.z + dz, -TANK.halfZ + 0.03, VALLEY_Z_MAX);
          const density = valleyDensity(sx, sz);
          if (density >= VALLEY_THRESHOLD && stoneClearance(sx, sz) >= VALLEY_STONE_CLEARANCE) {
            hits++;
          }
          sum += density;
        }
      }
      if (hits >= 6 && sum / 9 >= row.minDensity) {
        const yBase = sandHeight(x, row.z);
        obstacles.push({
          center: [x, yBase, row.z],
          end: [x, Math.min(TANK.water - 0.04, yBase + h), row.z],
          radius: row.radius,
        });
      }
    }
  }
  for (const rosette of ROSETTES) {
    const yBase = sandHeight(rosette.x, rosette.z);
    obstacles.push({
      center: [rosette.x, yBase, rosette.z],
      end: [rosette.x, Math.min(TANK.water - 0.04, yBase + rosette.size * 0.78), rosette.z],
      radius: rosette.size * 0.26,
    });
  }
  return obstacles;
}

export function createObstacles(): Obstacle[] {
  const obstacles: Obstacle[] = STONES.map((stone) => ({
    center: [stone.x, sandHeight(stone.x, stone.z) + stone.height * 0.45, stone.z],
    radius: Math.max(stone.radius, stone.height * 0.75) + 0.04,
  }));
  for (const branch of DRIFTWOOD) {
    for (const point of branch) obstacles.push({ center: point, radius: 0.09 });
  }
  obstacles.push(...createPlantObstacles());
  return obstacles;
}

/** 0 right next to a stone, 1 far away. Used for baked contact shadows and plant placement. */
export function stoneClearance(x: number, z: number): number {
  let clearance = 1;
  for (const stone of STONES) {
    const d = Math.hypot(x - stone.x, z - stone.z) / stone.radius;
    clearance = Math.min(clearance, clamp(d - 0.75, 0, 1));
  }
  return clearance;
}
