import { describe, expect, it } from "vitest"
import {
  DEPTH_SHADE_FLOOR,
  DEPTH_SHADE_MIN_STEP,
  DEPTH_SHADE_STRENGTH,
  depthShade,
  surfaceLight,
  SURFACE_LIGHT,
  SURFACE_LIGHT_GLSL,
} from "./depth-shading"

describe("depthShade", () => {
  it("leaves a flat surface and the background alone", () => {
    expect(depthShade(1.5, Array(8).fill(1.5))).toBe(1)
    expect(depthShade(1.5, Array(8).fill(0))).toBe(1)
    // Neighbours behind the pixel never darken it.
    expect(depthShade(1.5, Array(8).fill(2))).toBe(1)
  })

  it("ignores steps between splats of one surface", () => {
    // A 2 cm cell at 1.5 m is under the minimum step.
    expect(depthShade(1.5, [1.48, 1.48, 1.48, 1.5, 1.5, 1.5, 1.5, 1.5])).toBe(1)
    expect(0.02 / 1.5).toBeLessThan(DEPTH_SHADE_MIN_STEP)
  })

  it("darkens behind an edge by its step, relative to the distance", () => {
    const edge = (z: number, step: number) =>
      depthShade(z, [z - step, z - step, z - step, z, z, z, z, z])
    expect(edge(1, 0.1)).toBeLessThan(edge(1, 0.05))
    expect(edge(1, 0.05)).toBeLessThan(1)
    // The same step relative to the distance shades the same.
    expect(edge(2, 0.2)).toBeCloseTo(edge(1, 0.1), 6)
    expect(edge(1, 0.1)).toBeCloseTo(
      Math.exp((-DEPTH_SHADE_STRENGTH * 3 * (0.1 - DEPTH_SHADE_MIN_STEP)) / 8),
      6
    )
    // Never darker than the floor.
    expect(edge(1, 0.9)).toBe(DEPTH_SHADE_FLOOR)
  })
})

describe("surfaceLight", () => {
  it("lights a surface by how it faces the light, either side", () => {
    const l = [-0.3, 0.55, 0.78]
    const len = Math.hypot(...l)
    const toward = l.map((v) => v / len)
    expect(surfaceLight(toward)).toBeCloseTo(1, 6)
    expect(surfaceLight(toward.map((v) => -v))).toBeCloseTo(1, 6)
    // Edge-on to the light: the darkest it gets.
    expect(
      surfaceLight([0.78 / Math.hypot(0.3, 0.78), 0, 0.3 / Math.hypot(0.3, 0.78)])
    ).toBeCloseTo(1 - SURFACE_LIGHT, 6)
    // No normal: lit as if it faced the eye.
    expect(surfaceLight([0, 0, 0])).toBeCloseTo(surfaceLight([0, 0, 1]), 6)
    expect(SURFACE_LIGHT_GLSL).toContain("float surfaceLight(vec3 n)")
  })
})
