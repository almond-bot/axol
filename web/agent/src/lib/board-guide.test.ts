import { describe, expect, it } from "vitest"

import { latestBoardGuide } from "./board-guide"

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
  })
})
