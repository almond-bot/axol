import { describe, expect, it } from "vitest"

import { headNeeds, latestBoardGuide, type HeadGuide } from "./board-guide"

const GUIDE = {
  kind: "head",
  aspect: 1.6,
  grid: 4,
  eyes: 2,
  cells: [
    [2, 1, 0, 0],
    [0, 0, 0, 0],
    [0, 0, 0, 0],
    [0, 0, 0, 2],
  ],
  targets: [[1, 0]],
  board: [
    [0.25, 0.25],
    [0.5, 0.25],
    [0.5, 0.5],
  ],
  spots: [3, 14],
  tilts: [1, 4],
}

const line = (guide: unknown) => `@@live ${JSON.stringify({ guide })}`

describe("latestBoardGuide", () => {
  it("reads the newest guide", () => {
    const older = { ...GUIDE, spots: [1, 14] }
    const lines = [line(older), "Head camera: 3 of 14 spots.", line(GUIDE), "[prompt-done]"]
    expect(latestBoardGuide(lines)).toEqual(GUIDE)
  })

  it("is null once the run clears it", () => {
    expect(latestBoardGuide([line(GUIDE), "Enough head camera views.", line(null)])).toBeNull()
  })

  it("is null without one, and skips other live lines and bad JSON", () => {
    expect(latestBoardGuide(["Found the table."])).toBeNull()
    const lines = [line(GUIDE), '@@live {"samples": []}', '@@live {"guide": ']
    expect(latestBoardGuide(lines)).toEqual(GUIDE)
  })

  it("ignores a guide it can't draw", () => {
    expect(latestBoardGuide([line({ kind: "wrist" })])).toBeNull()
    expect(latestBoardGuide([line({ ...GUIDE, kind: "table" })])).toBeNull()
  })

  it("reads a wrist camera's guide, and needs its side", () => {
    const wrist = { ...GUIDE, kind: "wrist", side: "left", eyes: 1 }
    expect(latestBoardGuide([line(wrist)])).toEqual(wrist)
    expect(latestBoardGuide([line({ ...wrist, side: "up" })])).toBeNull()
  })

  it("reads the table step's guide", () => {
    const table = {
      kind: "table",
      aspect: 1.6,
      board: [
        [0.4, 0.4],
        [0.6, 0.4],
        [0.6, 0.6],
      ],
      previous: [],
      zone: null,
      checks: [{ label: "Board seen", ok: true }],
      ready: true,
    }
    expect(latestBoardGuide([line(GUIDE), line(table)])).toEqual(table)
  })

  it("reads what newer robots add", () => {
    const newer = {
      ...GUIDE,
      areas: [9, 12],
      needs: ["spots", "tilts", "areas"],
      hold: { state: "holding", progress: 0.5 },
      tilt: { angle: 18.2, direction: 180, new: true },
      tilt_min: 15,
      tilt_done: [0],
      time_left: 254,
    }
    expect(latestBoardGuide([line(newer)])).toEqual(newer)
  })
})

describe("headNeeds", () => {
  const guide = GUIDE as unknown as HeadGuide

  it("uses the robot's list when it sends one", () => {
    expect(headNeeds({ ...guide, needs: ["tilts"] })).toEqual(["tilts"])
    expect(headNeeds({ ...guide, needs: [] })).toEqual([])
  })

  it("works it out from the counts on older robots", () => {
    expect(headNeeds(guide)).toEqual(["spots", "tilts", "areas"])
    expect(
      headNeeds({ ...guide, spots: [14, 14], tilts: [4, 4], targets: [], areas: [12, 12] })
    ).toEqual([])
    expect(headNeeds({ ...guide, spots: [14, 14], tilts: [4, 4], targets: [] })).toEqual([])
  })
})
