/**
 * The board guide a camera calibration run streams while the operator holds
 * the board for a camera: `@@live {"guide": {...}}` lines from
 * `almond_axol/camera_calibration/robot.py` (`head_guide`, `table_guide`,
 * `wrist_guide`), and
 * `@@live {"guide": null}` when the step ends. Each step's guide has its own
 * `kind`.
 */

/** A requirement of the head camera step. */
export type HeadNeed = "spots" | "tilts" | "areas"

/**
 * The spot the board is held at: not seen, moving, held still (`progress` 0
 * to 1 toward a new spot), just kept, or too close to a spot already kept.
 */
export type HoldState = "none" | "moving" | "holding" | "captured" | "same"

/** The head camera step: the operator holds the board in front of the head. */
export interface HeadGuide {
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
  // The fields below come from newer robots; older ones send only the above.
  /** Image cells the eye with the fewest has, of those each eye needs. */
  areas?: [number, number]
  /** The requirements still missing. */
  needs?: HeadNeed[]
  hold?: { state: HoldState; progress: number }
  /**
   * The board's tilt now: `angle` in degrees from facing the camera, and
   * `direction` in degrees in the image (0 the image's right, 90 its bottom)
   * of the board's edge nearest the camera. `new`: it would add a tilted side.
   */
  tilt?: { angle: number; direction: number; new: boolean } | null
  /** The tilt in degrees a side needs. */
  tilt_min?: number
  /** Image directions (as `tilt.direction`) of the tilted sides kept. */
  tilt_done?: number[]
  /** Seconds until the step goes on with the views it has (older robots). */
  time_left?: number | null
}

/** One thing a board placement on the table needs, and whether it has it. */
export interface PlaceCheck {
  label: string
  ok: boolean
}

/**
 * The table step: the operator lays the board on the table. Outlines are in
 * the head camera's image, as fractions (x right, y down).
 */
export interface TableGuide {
  kind: "table"
  /** The camera image's width over its height. */
  aspect: number
  /** Where the board is now; null when not seen. */
  board: [number, number][] | null
  /** The recording's earlier placements. */
  previous: [number, number][][]
  /** The area near the run's first placement; null before the first. */
  zone: [number, number][] | null
  checks: PlaceCheck[]
  /** Every check passes. */
  ready: boolean
}

/**
 * The operator guides a wrist camera by hand around the board on the table:
 * the head guide's fields for that camera (one eye; `spots` counts its
 * different views).
 */
export interface WristGuide extends Omit<HeadGuide, "kind"> {
  kind: "wrist"
  side: "left" | "right"
}

export type BoardGuide = HeadGuide | TableGuide | WristGuide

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

/** What the head camera step still needs, from a guide of any age. */
export function headNeeds(guide: HeadGuide | WristGuide): HeadNeed[] {
  if (Array.isArray(guide.needs)) return guide.needs
  const needs: HeadNeed[] = []
  if (guide.spots[0] < guide.spots[1]) needs.push("spots")
  if (guide.tilts[0] < guide.tilts[1]) needs.push("tilts")
  const [areas, wanted] = guide.areas ?? [0, 0]
  if (guide.targets.length > 0 || areas < wanted) needs.push("areas")
  return needs
}

function isGuide(value: unknown): value is BoardGuide {
  if (typeof value !== "object" || value === null) return false
  switch ((value as { kind?: unknown }).kind) {
    case "head":
      return isHeadGuide(value as Partial<HeadGuide>)
    case "table":
      return isTableGuide(value as Partial<TableGuide>)
    case "wrist": {
      const g = value as Partial<WristGuide>
      return (g.side === "left" || g.side === "right") && isHeadGuide(g)
    }
    default:
      return false
  }
}

function isHeadGuide(g: Partial<HeadGuide> | Partial<WristGuide>): boolean {
  return (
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

function isTableGuide(g: Partial<TableGuide>): g is TableGuide {
  return (
    typeof g.aspect === "number" &&
    g.aspect > 0 &&
    Array.isArray(g.previous) &&
    Array.isArray(g.checks) &&
    typeof g.ready === "boolean"
  )
}
