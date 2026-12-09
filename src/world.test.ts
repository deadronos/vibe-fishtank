import { describe, expect, it } from "vitest";
import {
  createObstacles,
  createPlantObstacles,
  DRIFTWOOD,
  ROSETTES,
  sandHeight,
  STONES,
  stoneClearance,
  TANK,
  VALLEY_STONE_CLEARANCE,
  VALLEY_THRESHOLD,
  VALLEY_Z_MAX,
  valleyDensity,
  valleyHeightScale,
} from "./world";

const grid = (n: number): [number, number][] => {
  const points: [number, number][] = [];
  for (let i = 0; i <= n; i++) {
    for (let j = 0; j <= n; j++) {
      points.push([(i / n - 0.5) * 2 * TANK.halfX, (j / n - 0.5) * 2 * TANK.halfZ]);
    }
  }
  return points;
};

/** Summed sand height along a line across the tank at depth `z`. */
const row = (z: number) => {
  let sum = 0;
  for (let x = -1.4; x <= 1.4; x += 0.1) sum += sandHeight(x, z);
  return sum;
};

describe("sandHeight", () => {
  it("stays well below the water across the whole tank", () => {
    for (const [x, z] of grid(30)) {
      const h = sandHeight(x, z);
      expect(h).toBeGreaterThan(0.05);
      expect(h).toBeLessThan(0.4);
    }
  });

  it("slopes up towards the back", () => {
    expect(row(-TANK.halfZ + 0.05)).toBeGreaterThan(row(TANK.halfZ - 0.05));
  });

  it("mounds up around the stones", () => {
    const stone = STONES[0];
    expect(sandHeight(stone.x, stone.z)).toBeGreaterThan(sandHeight(stone.x, stone.z + 0.6));
  });
});

describe("stoneClearance", () => {
  it("is 0 at a stone and 1 in open sand", () => {
    for (const stone of STONES) expect(stoneClearance(stone.x, stone.z)).toBe(0);
    expect(stoneClearance(0, 0.6)).toBe(1);
  });

  it("stays within 0..1", () => {
    for (const [x, z] of grid(20)) {
      const c = stoneClearance(x, z);
      expect(c).toBeGreaterThanOrEqual(0);
      expect(c).toBeLessThanOrEqual(1);
    }
  });
});

describe("valleyDensity and valleyHeightScale", () => {
  it("increases toward the back wall and corners", () => {
    expect(valleyDensity(0, -TANK.halfZ + 0.05)).toBeGreaterThan(valleyDensity(0, 0.2));
    expect(valleyDensity(TANK.halfX - 0.05, -0.3)).toBeGreaterThan(valleyDensity(0, -0.3) - 0.5);
    expect(valleyHeightScale(-TANK.halfZ)).toBeGreaterThan(valleyHeightScale(VALLEY_Z_MAX));
    expect(valleyHeightScale(VALLEY_Z_MAX)).toBeCloseTo(0.72, 5);
  });
});

describe("createPlantObstacles", () => {
  it("generates deterministic capsule obstacles bounded inside the tank", () => {
    const first = createPlantObstacles();
    const second = createPlantObstacles();
    expect(first).toEqual(second);
    expect(first.length).toBeGreaterThan(ROSETTES.length);
    for (const obs of first) {
      expect(obs.end).toBeDefined();
      const [x, yBase, z] = obs.center;
      const [ex, yTop, ez] = obs.end!;
      expect(ex).toBe(x);
      expect(ez).toBe(z);
      expect(Math.abs(x)).toBeLessThan(TANK.halfX);
      expect(Math.abs(z)).toBeLessThan(TANK.halfZ);
      expect(yBase).toBeCloseTo(sandHeight(x, z), 6);
      expect(yTop).toBeGreaterThan(yBase);
      expect(yTop).toBeLessThan(TANK.water);
      expect(obs.radius).toBeGreaterThan(0);
    }
  });

  it("matches rosette placements and valley clump regions", () => {
    const obstacles = createPlantObstacles();
    const valleyObstacles = obstacles.slice(0, obstacles.length - ROSETTES.length);
    const rosetteObstacles = obstacles.slice(obstacles.length - ROSETTES.length);

    expect(rosetteObstacles).toHaveLength(ROSETTES.length);
    rosetteObstacles.forEach((obs, i) => {
      const rosette = ROSETTES[i];
      expect(obs.center[0]).toBe(rosette.x);
      expect(obs.center[2]).toBe(rosette.z);
      expect(obs.radius).toBeCloseTo(rosette.size * 0.26, 6);
    });

    for (const obs of valleyObstacles) {
      const [x, , z] = obs.center;
      expect(z).toBeLessThanOrEqual(VALLEY_Z_MAX);
      expect(valleyDensity(x, z)).toBeGreaterThanOrEqual(VALLEY_THRESHOLD - 0.08);
      expect(stoneClearance(x, z)).toBeGreaterThanOrEqual(VALLEY_STONE_CLEARANCE - 0.15);
    }
  });
});

describe("createObstacles", () => {
  it("has one obstacle per stone, driftwood point, and plant thicket", () => {
    const points = DRIFTWOOD.reduce((sum, branch) => sum + branch.length, 0);
    const plants = createPlantObstacles().length;
    expect(createObstacles()).toHaveLength(STONES.length + points + plants);
  });

  it("sits stone obstacles on the sand", () => {
    createObstacles()
      .slice(0, STONES.length)
      .forEach((obstacle, i) => {
        const stone = STONES[i];
        expect(obstacle.center[1]).toBeGreaterThan(sandHeight(stone.x, stone.z));
        expect(obstacle.radius).toBeGreaterThanOrEqual(stone.radius);
      });
  });
});
