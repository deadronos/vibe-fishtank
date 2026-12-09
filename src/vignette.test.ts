import { describe, expect, it } from "vitest";
import { VIGNETTE_STRENGTH, vignetteGain, vignetteScale } from "./vignette";

const ASPECTS: readonly { name: string; width: number; height: number }[] = [
  { name: "16:10", width: 1600, height: 1000 },
  { name: "16:9", width: 1920, height: 1080 },
  { name: "21:9", width: 2520, height: 1080 },
  { name: "32:9", width: 3840, height: 1080 },
  { name: "9:16 portrait", width: 1080, height: 1920 },
];

describe("vignetteScale", () => {
  it("returns [1, 1] for square and invalid dimensions", () => {
    expect(vignetteScale(1000, 1000)).toEqual([1, 1]);
    expect(vignetteScale(0, 1080)).toEqual([1, 1]);
    expect(vignetteScale(1920, 0)).toEqual([1, 1]);
    expect(vignetteScale(-10, 100)).toEqual([1, 1]);
    expect(vignetteScale(Number.NaN, 1080)).toEqual([1, 1]);
    expect(vignetteScale(1920, Number.POSITIVE_INFINITY)).toEqual([1, 1]);
  });

  it("preserves pixel aspect ratio and normalizes corner radius across aspect ratios", () => {
    for (const { width, height } of ASPECTS) {
      const [sx, sy] = vignetteScale(width, height);
      expect(sx / sy).toBeCloseTo(width / height, 6);
      const cornerRadiusSq = (0.5 * sx) ** 2 + (0.5 * sy) ** 2;
      expect(cornerRadiusSq).toBeCloseTo(0.5, 6);
    }
  });
});

describe("vignetteGain", () => {
  it("keeps the screen center unattenuated and corners bounded across wide aspects", () => {
    const expectedCorner = 1 - 0.5 * VIGNETTE_STRENGTH;
    for (const { width, height } of ASPECTS) {
      expect(vignetteGain(0.5, 0.5, width, height)).toBe(1);
      for (const [u, v] of [
        [0, 0],
        [1, 0],
        [0, 1],
        [1, 1],
      ]) {
        expect(vignetteGain(u, v, width, height)).toBeCloseTo(expectedCorner, 6);
      }
    }
  });

  it("produces circular falloff in pixel space", () => {
    for (const { width, height } of ASPECTS) {
      const rPx = Math.min(width, height) * 0.35;
      const dx = rPx / width;
      const dy = rPx / height;
      const right = vignetteGain(0.5 + dx, 0.5, width, height);
      const top = vignetteGain(0.5, 0.5 + dy, width, height);
      expect(right).toBeCloseTo(top, 6);
    }
  });

  it("keeps wide-screen tank edges lightly attenuated and clamps extreme UVs to 0", () => {
    // At 32:9 the tank fills roughly the middle 40% of width (u in [0.3, 0.7]).
    const tankEdgeGain = vignetteGain(0.3, 0.5, 3840, 1080);
    expect(tankEdgeGain).toBeGreaterThan(0.95);
    expect(vignetteGain(10, 10, 1920, 1080)).toBe(0);
  });
});
