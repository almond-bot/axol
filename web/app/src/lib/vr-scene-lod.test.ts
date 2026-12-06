import * as THREE from "three"
import { describe, expect, it } from "vitest"

import {
  anchorMatrix,
  baseRef,
  cameraRef,
  chooseServerLod,
  MAX_STRIDE,
  MotionGate,
  permutationStep,
  planBlockDraws,
  pointCaps,
  PointBudgetGovernor,
  pose12ToMatrix,
  QUEST_MAP_POINTS,
  QUEST_SCENE_POINTS,
  strideForDistance,
  targetFrameMs,
  userYawOf,
  viewChanged,
} from "./vr-scene-lod"

describe("point caps", () => {
  it("holds the Quest budget and halves it on Low", () => {
    expect(pointCaps("normal")).toEqual({ scene: QUEST_SCENE_POINTS, map: QUEST_MAP_POINTS })
    expect(pointCaps("high")).toEqual(pointCaps("normal"))
    expect(pointCaps("low")).toEqual({ scene: QUEST_SCENE_POINTS / 2, map: QUEST_MAP_POINTS / 2 })
  })

  it("aims for the session frame rate, 72 Hz when unknown", () => {
    expect(targetFrameMs(90)).toBeCloseTo(11.11, 2)
    expect(targetFrameMs(undefined)).toBeCloseTo(13.89, 2)
    expect(targetFrameMs(0)).toBeCloseTo(13.89, 2)
  })
})

describe("PointBudgetGovernor", () => {
  const target = 1000 / 72

  it("keeps the cap while frames are on time", () => {
    const g = new PointBudgetGovernor(300_000)
    for (let i = 0; i < 600; i++) g.update(target, target)
    expect(g.budget).toBe(300_000)
  })

  it("cuts the budget while frames run long, but not below the floor", () => {
    const g = new PointBudgetGovernor(300_000)
    for (let i = 0; i < 100; i++) g.update(target * 2, target)
    expect(g.budget).toBeLessThan(300_000)
    const after = g.budget
    for (let i = 0; i < 5000; i++) g.update(target * 2, target)
    expect(g.budget).toBeLessThan(after)
    expect(g.budget).toBe(g.floor)
    expect(g.floor).toBe(37_500)
  })

  it("waits between cuts so the average sees the smaller scene", () => {
    const g = new PointBudgetGovernor(300_000)
    // 20 slow frames at 28 ms is ~0.55 s: at most two cuts.
    for (let i = 0; i < 20; i++) g.update(target * 2, target)
    expect(g.budget).toBeGreaterThanOrEqual(Math.round(300_000 * 0.8 * 0.8))
  })

  it("raises the budget slowly once frames are back on time, up to the cap", () => {
    const g = new PointBudgetGovernor(300_000)
    for (let i = 0; i < 2000; i++) g.update(target * 2, target)
    const low = g.budget
    // One second on time: not yet.
    for (let i = 0; i < 72; i++) g.update(target * 0.9, target)
    expect(g.budget).toBe(low)
    for (let i = 0; i < 72 * 60; i++) g.update(target * 0.9, target)
    expect(g.budget).toBe(300_000)
  })

  it("ignores one huge frame", () => {
    const g = new PointBudgetGovernor(300_000)
    for (let i = 0; i < 100; i++) g.update(target, target)
    g.update(5000, target)
    expect(g.budget).toBe(300_000)
  })

  it("follows a cap change from the detail setting", () => {
    const g = new PointBudgetGovernor(300_000)
    g.setCap(150_000)
    expect(g.budget).toBe(150_000)
    g.setCap(300_000)
    for (let i = 0; i < 72 * 30; i++) g.update(target * 0.9, target)
    expect(g.budget).toBe(300_000)
  })
})

describe("LOD", () => {
  it("asks for LOD 0 only on High with budget headroom", () => {
    expect(chooseServerLod("high", 300_000, 300_000)).toBe(0)
    expect(chooseServerLod("high", 200_000, 300_000)).toBe(1)
    expect(chooseServerLod("normal", 300_000, 300_000)).toBe(1)
    expect(chooseServerLod("low", 150_000, 150_000)).toBe(1)
  })

  it("thins blocks with distance", () => {
    expect(strideForDistance(1)).toBe(1)
    expect(strideForDistance(3)).toBe(2)
    expect(strideForDistance(7)).toBe(4)
    expect(strideForDistance(30)).toBe(8)
  })

  it("draws near blocks fully and far blocks thinned within a large budget", () => {
    const plan = planBlockDraws(
      [
        { key: "far", count: 8000, distance: 12 },
        { key: "near", count: 8000, distance: 1 },
        { key: "mid", count: 8000, distance: 4 },
      ],
      1_000_000
    )
    expect(plan.get("near")).toEqual({ count: 8000, stride: 1 })
    expect(plan.get("mid")).toEqual({ count: 4000, stride: 2 })
    expect(plan.get("far")).toEqual({ count: 1000, stride: 8 })
  })

  it("never draws more than the budget, nearest first", () => {
    const blocks = Array.from({ length: 50 }, (_, i) => ({
      key: `b${i}`,
      count: 20_000,
      distance: i * 0.5,
    }))
    const budget = 100_000
    const plan = planBlockDraws(blocks, budget)
    let total = 0
    for (const d of plan.values()) total += d.count
    expect(total).toBeLessThanOrEqual(budget)
    expect(plan.get("b0")!.count).toBe(20_000)
    // The farthest blocks are coarsened to the limit or hidden.
    const last = plan.get("b49")!
    expect(last.count === 0 || last.stride === MAX_STRIDE).toBe(true)
  })

  it("coarsens a block to fit what's left before hiding it", () => {
    const plan = planBlockDraws(
      [
        { key: "a", count: 9000, distance: 1 },
        { key: "b", count: 8000, distance: 1.5 },
      ],
      10_000
    )
    expect(plan.get("a")).toEqual({ count: 9000, stride: 1 })
    // 1000 left: 8000 / 8 fits.
    expect(plan.get("b")).toEqual({ count: 1000, stride: 8 })
  })

  it("hides blocks when nothing is left", () => {
    const plan = planBlockDraws([{ key: "a", count: 100, distance: 1 }], 0)
    expect(plan.get("a")!.count).toBe(0)
  })

  it("visits every point once in a spread-out order", () => {
    for (const n of [1, 2, 3, 10, 64, 1000, 4096, 12345]) {
      const step = permutationStep(n)
      const seen = new Set<number>()
      let j = 0
      for (let i = 0; i < n; i++) {
        seen.add(j)
        j = (j + step) % n
      }
      expect(seen.size).toBe(n)
    }
    // The first tenth of 1000 points reaches across the whole range.
    const step = permutationStep(1000)
    const prefix: number[] = []
    for (let i = 0, j = 0; i < 100; i++, j = (j + step) % 1000) prefix.push(j)
    expect(Math.min(...prefix)).toBeLessThan(50)
    expect(Math.max(...prefix)).toBeGreaterThan(950)
  })

  it("re-sends the view only on a real change", () => {
    const v = { lod: 1 as const, budget: 100_000, focus: [0, 0, 0] as [number, number, number] }
    expect(viewChanged(null, v)).toBe(true)
    expect(viewChanged(v, { ...v, budget: 105_000 })).toBe(false)
    expect(viewChanged(v, { ...v, budget: 80_000 })).toBe(true)
    expect(viewChanged(v, { ...v, lod: 0 })).toBe(true)
    expect(viewChanged(v, { ...v, focus: [1, 0, 0] })).toBe(true)
    expect(viewChanged(v, { ...v, focus: [0.2, 0, 0] })).toBe(false)
  })
})

describe("MotionGate", () => {
  const q = new THREE.Quaternion()
  const p = (x: number) => new THREE.Vector3(x, 1.6, 0)

  it("pauses while the head moves fast and resumes after it settles", () => {
    const gate = new MotionGate()
    const dt = 1 / 72
    expect(gate.update(dt, p(0), q)).toBe(false)
    expect(gate.update(dt, p(0.001), q)).toBe(false)
    // 2 m/s.
    expect(gate.update(dt, p(0.001 + 2 * dt), q)).toBe(true)
    const x = 0.001 + 2 * dt
    // Still for 0.1 s: still paused.
    for (let i = 0; i < 7; i++) expect(gate.update(dt, p(x), q)).toBe(true)
    for (let i = 0; i < 20; i++) gate.update(dt, p(x), q)
    expect(gate.moving).toBe(false)
    // A fast head turn pauses too.
    const turned = new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0, 1, 0), 0.1)
    expect(gate.update(dt, p(x), turned)).toBe(true)
  })
})

describe("anchor", () => {
  it("puts the head camera at the operator's head, facing where they look", () => {
    // Head camera at (2, 1, 1.4) in the scene (Z up), optical axis along +Y.
    const T = new THREE.Matrix4().makeBasis(
      new THREE.Vector3(1, 0, 0),
      new THREE.Vector3(0, 0, -1),
      new THREE.Vector3(0, 1, 0)
    )
    T.setPosition(2, 1, 1.4)
    const ref = cameraRef(T)
    expect(ref.heading).toBeCloseTo(Math.PI / 2)

    // Operator at (0.5, 1.6, -0.3) looking along world -Z.
    const head = new THREE.Vector3(0.5, 1.6, -0.3)
    const yaw = userYawOf(new THREE.Quaternion())
    const M = anchorMatrix(ref, head, yaw)
    const camAt = new THREE.Vector3(2, 1, 1.4).applyMatrix4(M)
    expect(camAt.distanceTo(head)).toBeLessThan(1e-9)
    // A point 1 m ahead of the camera lands 1 m ahead of the operator.
    const ahead = new THREE.Vector3(2, 2, 1.4).applyMatrix4(M)
    expect(ahead.x).toBeCloseTo(0.5)
    expect(ahead.y).toBeCloseTo(1.6)
    expect(ahead.z).toBeCloseTo(-1.3)
    // Scene up is world up.
    const up = new THREE.Vector3(2, 1, 2.4).applyMatrix4(M)
    expect(up.y).toBeCloseTo(2.6)
  })

  it("reads a base pose's heading from its +X axis", () => {
    const yaw = 0.7
    const m = [Math.cos(yaw), -Math.sin(yaw), 0, 3, Math.sin(yaw), Math.cos(yaw), 0, -2, 0, 0, 1, 0]
    const ref = baseRef(pose12ToMatrix(m))
    expect(ref).toEqual({ x: 3, y: -2, z: 0, heading: expect.closeTo(yaw, 9) })
  })

  it("turns the robot's heading to the operator's gaze", () => {
    const ref = { x: 0, y: 0, z: 0, heading: 0 }
    // Operator looking along world +X.
    const q = new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0, 1, 0), -Math.PI / 2)
    const M = anchorMatrix(ref, { x: 0, y: 0, z: 0 }, userYawOf(q))
    const ahead = new THREE.Vector3(1, 0, 0).applyMatrix4(M)
    expect(ahead.x).toBeCloseTo(1)
    expect(ahead.z).toBeCloseTo(0)
  })
})
