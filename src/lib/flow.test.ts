import { describe, expect, it } from "vitest";
import { FLOW_CONFIG, flowNoise, hash13, waterFlow } from "./flow";
import { dot, length, sub, type Vec3 } from "./math";
import { createRng } from "./noise";

const sampleCoords = (seed: number, count: number): Vec3[] => {
  const rng = createRng(seed);
  return Array.from({ length: count }, () => [
    (rng() - 0.5) * 3.0,
    rng() * 1.28,
    (rng() - 0.5) * 1.3,
  ]);
};

describe("hash13", () => {
  it("stays within [0, 1] across positive, zero, and negative coordinates", () => {
    for (let x = -5; x <= 5; x++) {
      for (let y = -3; y <= 3; y++) {
        for (let z = -3; z <= 3; z++) {
          const h = hash13(x + 0.3, y - 0.7, z + 0.1);
          expect(h).toBeGreaterThanOrEqual(0);
          expect(h).toBeLessThanOrEqual(1);
        }
      }
    }
  });

  it("is deterministic and varies across coordinates", () => {
    expect(hash13(11.3, 27.1, 41.7)).toBe(hash13(11.3, 27.1, 41.7));
    const distinct = new Set<string>();
    for (let i = 0; i < 100; i++) {
      distinct.add(hash13(i + 11.3, i * 2 + 27.1, i * 3 + 41.7).toFixed(4));
    }
    expect(distinct.size).toBeGreaterThan(80);
  });
});

describe("flowNoise", () => {
  const points = sampleCoords(17, 200);

  it("stays within [0, 1] and is deterministic", () => {
    for (const [x, y, z] of points) {
      const n = flowNoise(x, y, z);
      expect(n).toBeGreaterThanOrEqual(0);
      expect(n).toBeLessThanOrEqual(1);
      expect(flowNoise(x, y, z)).toBe(n);
    }
  });

  it("is continuous everywhere, including across lattice boundaries", () => {
    const boundaryPoints: Vec3[] = [...points.slice(0, 40), [0, 0, 0], [1, 2, -1], [-2, 1, 3]];
    for (const [x, y, z] of boundaryPoints) {
      expect(Math.abs(flowNoise(x + 1e-4, y, z) - flowNoise(x - 1e-4, y, z))).toBeLessThan(1e-3);
      expect(Math.abs(flowNoise(x, y + 1e-4, z) - flowNoise(x, y - 1e-4, z))).toBeLessThan(1e-3);
      expect(Math.abs(flowNoise(x, y, z + 1e-4) - flowNoise(x, y, z - 1e-4))).toBeLessThan(1e-3);
    }
  });
});

describe("waterFlow", () => {
  const points = sampleCoords(2026, 250);

  it("is deterministic for a given position and time", () => {
    for (const [x, y, z] of points.slice(0, 30)) {
      expect(waterFlow(x, y, z, 12.5)).toEqual(waterFlow(x, y, z, 12.5));
    }
  });

  it("is bounded within the configured axis strengths", () => {
    const [sx, sy, sz] = FLOW_CONFIG.strength;
    for (const time of [0, 4.5, 25, 120]) {
      for (const [x, y, z] of points) {
        const [vx, vy, vz] = waterFlow(x, y, z, time);
        expect(Number.isFinite(vx)).toBe(true);
        expect(Number.isFinite(vy)).toBe(true);
        expect(Number.isFinite(vz)).toBe(true);
        expect(Math.abs(vx)).toBeLessThanOrEqual(sx * 0.5 + 1e-12);
        expect(Math.abs(vy)).toBeLessThanOrEqual(sy * 0.5 + 1e-12);
        expect(Math.abs(vz)).toBeLessThanOrEqual(sz * 0.5 + 1e-12);
      }
    }
  });

  it("is spatially smooth and coherent for nearby points", () => {
    const alignments: number[] = [];
    for (const [x, y, z] of points.slice(0, 80)) {
      const v0 = waterFlow(x, y, z, 5);
      const vNear = waterFlow(x + 0.04, y + 0.02, z - 0.03, 5);
      const vTiny = waterFlow(x + 1e-4, y, z, 5);
      expect(length(sub(vTiny, v0))).toBeLessThan(1e-4);
      const mag = length(v0) * length(vNear);
      if (mag > 1e-6) alignments.push(dot(v0, vNear) / mag);
    }
    const meanAlignment = alignments.reduce((a, b) => a + b, 0) / alignments.length;
    expect(meanAlignment).toBeGreaterThan(0.97);
  });

  it("varies smoothly across the tank rather than staying uniform", () => {
    const velocities = points.map(([x, y, z]) => waterFlow(x, y, z, 3.2));
    const xs = velocities.map((v) => v[0]);
    const zs = velocities.map((v) => v[2]);
    expect(Math.max(...xs) - Math.min(...xs)).toBeGreaterThan(0.02);
    expect(Math.max(...zs) - Math.min(...zs)).toBeGreaterThan(0.015);
  });

  it("evolves continuously in time at a slow pace", () => {
    const dt = 1 / 60;
    let totalLongDiff = 0;
    for (const [x, y, z] of points.slice(0, 60)) {
      const v0 = waterFlow(x, y, z, 10);
      const vStep = waterFlow(x, y, z, 10 + dt);
      const vLater = waterFlow(x, y, z, 30);
      expect(length(sub(vStep, v0))).toBeLessThan(1e-4);
      totalLongDiff += length(sub(vLater, v0));
    }
    expect(totalLongDiff / 60).toBeGreaterThan(0.004);
  });
});
