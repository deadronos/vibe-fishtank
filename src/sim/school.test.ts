import { describe, expect, it } from "vitest";
import { waterFlow } from "../lib/flow";
import { clamp, type Vec3 } from "../lib/math";
import {
  createPlantObstacles,
  sandHeight,
  stoneClearance,
  TANK,
  VALLEY_STONE_CLEARANCE,
  valleyDensity,
  valleyHeightScale,
  type Obstacle,
} from "../world";
import { School, SPECIES, type Fish, type Food } from "./school";

const DT = 1 / 60;

function run(school: School, seconds: number, each?: () => void, night = 0): void {
  for (let t = 0; t < seconds; t += DT) {
    school.update(DT, night);
    each?.();
  }
}

const distance = (f: Fish, p: Vec3) => Math.hypot(f.x - p[0], f.y - p[1], f.z - p[2]);
const mean = (values: number[]) => values.reduce((a, b) => a + b, 0) / values.length;

function capsuleDistance(f: Fish, o: Obstacle): number {
  const [ax, ay, az] = o.center;
  const [bx, by, bz] = o.end ?? o.center;
  const ex = bx - ax;
  const ey = by - ay;
  const ez = bz - az;
  const len2 = ex * ex + ey * ey + ez * ez;
  const t = clamp(((f.x - ax) * ex + (f.y - ay) * ey + (f.z - az) * ez) / (len2 || 1), 0, 1);
  return Math.hypot(f.x - (ax + ex * t), f.y - (ay + ey * t), f.z - (az + ez * t));
}

describe("School", () => {
  it("starts with every species at its configured count", () => {
    const school = new School();
    expect(school.fish).toHaveLength(SPECIES.reduce((sum, s) => sum + s.count, 0));
    SPECIES.forEach((def, i) => {
      expect(school.fish.filter((f) => f.species === i)).toHaveLength(def.count);
    });
  });

  it("is deterministic", () => {
    const a = new School();
    const b = new School();
    run(a, 2);
    run(b, 2);
    expect(a.fish).toEqual(b.fish);
  });

  it("stays deterministic with food in the water and over a long run", () => {
    const a = new School();
    const b = new School();
    a.dropFood(0.2, 0.1, 5);
    b.dropFood(0.2, 0.1, 5);
    run(a, 10);
    run(b, 10);
    expect(a.fish).toEqual(b.fish);
    expect(a.food).toEqual(b.food);
  });

  it("keeps every fish strictly inside the glass through a minute of taps", () => {
    const school = new School();
    let step = 0;
    run(school, 60, () => {
      // A tap every five seconds keeps bursting fish into the walls.
      if (step++ % Math.round(5 / DT) === 0) school.startle([0, 0.7, TANK.halfZ]);
      for (const f of school.fish) {
        expect(Math.abs(f.x)).toBeLessThan(TANK.halfX);
        expect(Math.abs(f.z)).toBeLessThan(TANK.halfZ);
        expect(f.y).toBeGreaterThan(sandHeight(f.x, f.z));
        expect(f.y).toBeLessThan(TANK.water);
      }
    });
  }, 15_000);

  it("keeps every fish inside the water, at a sane speed, with a valid orientation", () => {
    const school = new School();
    school.dropFood(0.4, 0);
    school.startle([TANK.halfX, 0.6, 0]);
    run(school, 20, () => {
      for (const f of school.fish) {
        expect(Math.abs(f.x)).toBeLessThanOrEqual(TANK.halfX);
        expect(Math.abs(f.z)).toBeLessThanOrEqual(TANK.halfZ);
        expect(f.y).toBeGreaterThanOrEqual(sandHeight(f.x, f.z));
        expect(f.y).toBeLessThanOrEqual(TANK.water);
        expect(Math.hypot(f.vx, f.vy, f.vz)).toBeLessThanOrEqual(f.def.maxSpeed + 1e-9);
      }
    });
    for (const f of school.fish) {
      expect(Math.hypot(f.fx, f.fy, f.fz)).toBeCloseTo(1);
      expect(Math.hypot(f.ux, f.uy, f.uz)).toBeCloseTo(1);
      // The up vector is kept perpendicular to the heading.
      expect(f.ux * f.fx + f.uy * f.fy + f.uz * f.fz).toBeCloseTo(0);
      expect(f.turn).toBeGreaterThanOrEqual(-1);
      expect(f.turn).toBeLessThanOrEqual(1);
      expect(Number.isFinite(f.phase)).toBe(true);
    }
  }, 15_000);

  it("keeps bottom dwellers near the sand", () => {
    const school = new School();
    run(school, 10);
    const bottom = school.fish.filter((f) => f.def.bottom);
    expect(bottom.length).toBeGreaterThan(0);
    for (const f of bottom) expect(f.y - sandHeight(f.x, f.z)).toBeLessThan(0.15);
  });

  it("keeps schooling fish close to their own kind", () => {
    const school = new School();
    run(school, 15);
    const tetras = school.fish.filter((f) => f.species === 0);
    const cx = mean(tetras.map((f) => f.x));
    const cy = mean(tetras.map((f) => f.y));
    const cz = mean(tetras.map((f) => f.z));
    // The tank is 3 units wide; a school that has fallen apart would spread across most of it.
    expect(mean(tetras.map((f) => distance(f, [cx, cy, cz])))).toBeLessThan(0.6);
  });

  describe("food", () => {
    it("drops the requested amount at the surface, inside the tank", () => {
      const school = new School();
      school.dropFood(5, -5, 10);
      expect(school.food).toHaveLength(10);
      for (const f of school.food) {
        expect(Math.abs(f.x)).toBeLessThan(TANK.halfX);
        expect(Math.abs(f.z)).toBeLessThan(TANK.halfZ);
        expect(f.y).toBeCloseTo(TANK.water, 2);
      }
    });

    it("caps how much food can be in the water", () => {
      const school = new School();
      for (let i = 0; i < 20; i++) school.dropFood(0, 0, 10);
      expect(school.food).toHaveLength(80);
    });

    it("gets eaten", () => {
      const school = new School();
      school.dropFood(0, 0, 7);
      let fed = false;
      run(school, 15, () => {
        fed ||= school.fish.some((f) => f.fed > 0);
      });
      expect(fed).toBe(true);
      expect(school.food.length).toBeLessThan(7);
    });

    it("sinks to the sand, and is gone within a minute", () => {
      const school = new School();
      // Far corner, out of reach of most fish, so it has a chance to sink.
      school.dropFood(-1.4, 0.6, 3);
      run(school, 12);
      for (const f of school.food) expect(f.y).toBeLessThan(TANK.water - 0.5);
      run(school, 40);
      expect(school.food).toHaveLength(0);
    }, 15_000);

    it("only ever sinks, and never below the substrate or out of the tank", () => {
      const school = new School();
      run(school, 1);
      school.dropFood(0.5, 0.1, 80);
      const lastY = new Map<Food, number>();
      run(school, 8, () => {
        for (const flake of school.food) {
          const previous = lastY.get(flake);
          if (previous !== undefined) expect(flake.y).toBeLessThanOrEqual(previous + 1e-12);
          lastY.set(flake, flake.y);
          expect(flake.y).toBeGreaterThanOrEqual(sandHeight(flake.x, flake.z) + 0.006 - 1e-9);
          expect(Math.abs(flake.x)).toBeLessThan(TANK.halfX);
          expect(Math.abs(flake.z)).toBeLessThan(TANK.halfZ);
        }
      });
    });

    it("spreads hunters across a drop, at most two per flake", () => {
      const school = new School();
      run(school, 1);
      school.dropFood(0, 0, 20);
      let widest = 0;
      run(school, 3, () => {
        let claimed = 0;
        for (const flake of school.food) {
          expect(flake.claims).toBeLessThanOrEqual(2);
          if (flake.claims > 0) claimed++;
        }
        widest = Math.max(widest, claimed);
      });
      // Not one crowd on one flake: several flakes have their own hunters.
      expect(widest).toBeGreaterThanOrEqual(4);
    });

    it("stands a fish down from the food while its satiation lasts", () => {
      const school = new School();
      run(school, 1);
      school.dropFood(0, 0, 1);
      let steps = 0;
      while (school.food.length > 0 && steps++ < 900) school.update(DT);
      const eater = school.fish.find((f) => f.fed > 0);
      expect(eater).toBeDefined();
      // A fresh flake lands on the feeding spot; the fed fish leaves it alone.
      school.dropFood(eater!.x, eater!.z, 1);
      while (eater!.fed > 0) {
        school.update(DT);
        expect(eater!.target).toBeNull();
      }
    });

    it("drifts sinking flakes coherently with the shared flow field", () => {
      const school = new School();
      // Drop in a far corner so flakes sink uninterrupted for several seconds.
      school.dropFood(-1.35, 0.55, 6);
      run(school, 0.7);
      const active = school.food.filter((f) => f.age >= 0);
      expect(active.length).toBeGreaterThan(0);
      const start = active.map((f) => ({ f, x: f.x, y: f.y, z: f.z }));

      run(school, 1.0);
      let aligned = 0;
      for (const s of start) {
        if (!school.food.includes(s.f)) continue;
        const [fx, , fz] = waterFlow(s.x, s.y, s.z, 1.2);
        const dx = s.f.x - s.x;
        const dz = s.f.z - s.z;
        if (dx * fx + dz * fz > 0) aligned++;
      }
      expect(aligned).toBeGreaterThan(0);
    });

    it("keeps food inside tank bounds and monotonic along sloping sand under drift", () => {
      const school = new School();
      school.dropFood(TANK.halfX - 0.01, TANK.halfZ - 0.01, 15);
      school.dropFood(-TANK.halfX + 0.01, -TANK.halfZ + 0.01, 15);
      const lastY = new Map<Food, number>();
      run(school, 18, () => {
        for (const flake of school.food) {
          const previous = lastY.get(flake);
          if (previous !== undefined) expect(flake.y).toBeLessThanOrEqual(previous + 1e-12);
          lastY.set(flake, flake.y);
          expect(flake.y).toBeGreaterThanOrEqual(sandHeight(flake.x, flake.z) + 0.006 - 1e-9);
          expect(Math.abs(flake.x)).toBeLessThan(TANK.halfX);
          expect(Math.abs(flake.z)).toBeLessThan(TANK.halfZ);
        }
      });
    });
  });

  it("slows the fish and gathers the school in moonlight", () => {
    const day = new School();
    const nightSchool = new School();
    run(day, 15);
    run(nightSchool, 15, undefined, 1);
    const meanSpeed = (school: School): number =>
      mean(school.fish.map((f) => Math.hypot(f.vx, f.vy, f.vz)));
    expect(meanSpeed(nightSchool)).toBeLessThan(meanSpeed(day));
    // Tetras cluster tighter around their school's centre at night.
    const spread = (school: School): number => {
      const tetras = school.fish.filter((f) => f.species === 0);
      const centre = [
        mean(tetras.map((f) => f.x)),
        mean(tetras.map((f) => f.y)),
        mean(tetras.map((f) => f.z)),
      ];
      return mean(tetras.map((f) => Math.hypot(f.x - centre[0], f.y - centre[1], f.z - centre[2])));
    };
    expect(spread(nightSchool)).toBeLessThan(spread(day));
  });

  it("scatters fish away from a startle", () => {
    const point: Vec3 = [0, 0.7, 0];
    const calm = new School();
    const startled = new School();
    startled.startle(point);
    run(calm, 0.6);
    run(startled, 0.6);
    const near = (school: School) => mean(school.fish.map((f) => distance(f, point)));
    expect(near(startled)).toBeGreaterThan(near(calm) + 0.05);
  });

  it("avoids plant thicket cores during calm swimming and under startles", () => {
    const plants = createPlantObstacles();
    const measure = (withStartles: boolean) => {
      const school = new School();
      let total = 0;
      let coreHits = 0;
      let deepHits = 0;
      let backWallHits = 0;
      let step = 0;

      run(school, 25, () => {
        if (withStartles && step++ % Math.round(8 / DT) === 0) {
          school.startle([0, 0.7, TANK.halfZ]);
          school.dropFood(0, 0.1, 4);
        }
        for (const f of school.fish) {
          total++;
          for (const o of plants) {
            const d = capsuleDistance(f, o);
            if (d < o.radius * 0.8) {
              coreHits++;
              if (d < o.radius * 0.5) deepHits++;
              break;
            }
          }
          if (
            f.z <= -0.35 &&
            valleyDensity(f.x, f.z) >= 0.7 &&
            stoneClearance(f.x, f.z) >= VALLEY_STONE_CLEARANCE &&
            f.y < sandHeight(f.x, f.z) + 0.72 * valleyHeightScale(f.z)
          ) {
            backWallHits++;
          }
        }
      });

      return {
        coreRate: coreHits / total,
        deepRate: deepHits / total,
        backWallRate: backWallHits / total,
      };
    };

    const calm = measure(false);
    expect(calm.backWallRate).toBe(0);
    expect(calm.coreRate).toBeLessThan(0.001);
    expect(calm.deepRate).toBeLessThan(0.0002);

    const startled = measure(true);
    expect(startled.coreRate).toBeLessThan(0.005);
    expect(startled.deepRate).toBeLessThan(0.001);
    expect(startled.backWallRate).toBeLessThan(0.01);
  }, 15_000);

  it("steers fish away from near-wall thickets without pinning them against glass", () => {
    const school = new School();
    // Place two mid-water fish behind a side rosette (x=1.3) and a back-wall thicket (z=-0.6).
    const sideFish = school.fish[0];
    const backFish = school.fish[1];
    sideFish.x = 1.38;
    sideFish.y = 0.45;
    sideFish.z = 0;
    sideFish.vx = 0;
    sideFish.vy = 0;
    sideFish.vz = 0;
    backFish.x = -0.12;
    backFish.y = 0.55;
    backFish.z = -0.605;
    backFish.vx = 0;
    backFish.vy = 0;
    backFish.vz = 0;

    run(school, 1.5);
    expect(sideFish.x).toBeLessThan(1.3);
    expect(backFish.z).toBeGreaterThan(-0.55);
    expect(Math.abs(sideFish.x)).toBeLessThan(TANK.halfX);
    expect(Math.abs(backFish.z)).toBeLessThan(TANK.halfZ);
  });
});
