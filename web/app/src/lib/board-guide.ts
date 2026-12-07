/**
 * The board guide a camera calibration run streams while the operator holds
 * the board in front of the head camera: `@@live {"guide": {...}}` lines from
 * `almond_axol/camera_calibration/robot.py` (`head_guide`), and
 * `@@live {"guide": null}` when the step ends.
 */
export interface BoardGuide {
  kind: "head"
  /** The camera image's width over its height. */
  aspect: number
  /** Cells per side of the grid over the image. */
  grid: number
  /** How many eyes the camera records (a cell is covered when all saw it). */
  eyes: number
  /** Eyes that saw each cell: rows top to bottom, columns left to right in the image. */
  cells: number[][]
  /** Quarters still needed, as [right half, bottom half] of the image (0 or 1). */
  targets: [number, number][]
  /** Where the board is now, as image fractions (x right, y down); null when not seen. */
  board: [number, number][] | null
  spots: [number, number]
  tilts: [number, number]
}

const PREFIX = "@@live "

/**
 * The newest board guide in a run's log, or null when there is none or the
 * run cleared it. Only the latest guide line counts.
 */
export function latestBoardGuide(lines: string[]): BoardGuide | null {
  for (let i = lines.length - 1; i >= 0; i--) {
    const line = lines[i]
    if (!line.startsWith(PREFIX) || !line.includes('"guide"')) continue
    try {
      const msg = JSON.parse(line.slice(PREFIX.length)) as { guide?: unknown }
      if (!("guide" in msg)) continue
      return isGuide(msg.guide) ? msg.guide : null
    } catch {
      continue
    }
  }
  return null
}

function isGuide(value: unknown): value is BoardGuide {
  if (typeof value !== "object" || value === null) return false
  const g = value as Partial<BoardGuide>
  return (
    g.kind === "head" &&
    typeof g.aspect === "number" &&
    g.aspect > 0 &&
    typeof g.grid === "number" &&
    g.grid > 0 &&
    typeof g.eyes === "number" &&
    Array.isArray(g.cells) &&
    Array.isArray(g.targets) &&
    Array.isArray(g.spots) &&
    Array.isArray(g.tilts)
  )
}
