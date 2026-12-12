/** The lidar map's floor grid: where it reaches and its lines (map frame, m). */

// Line spacing (m): every line, and the brighter ones.
const GRID_STEP = 0.25
const GRID_MAJOR = 1
// Room left around the map's points (m).
const GRID_MARGIN = 1

export interface GridBounds {
  minX: number
  minY: number
  maxX: number
  maxY: number
}

/**
 * Grow ``bounds`` to take in points ``from`` to ``count`` of ``positions``
 * (x, y, z per point). Returns null while there are no points.
 */
export function growBounds(
  bounds: GridBounds | null,
  positions: Float32Array,
  from: number,
  count: number
): GridBounds | null {
  let b = bounds ? { ...bounds } : null
  for (let i = from; i < count; i++) {
    const x = positions[i * 3]
    const y = positions[i * 3 + 1]
    if (!Number.isFinite(x) || !Number.isFinite(y)) continue
    if (!b) b = { minX: x, minY: y, maxX: x, maxY: y }
    else {
      if (x < b.minX) b.minX = x
      if (x > b.maxX) b.maxX = x
      if (y < b.minY) b.minY = y
      if (y > b.maxY) b.maxY = y
    }
  }
  return b
}

/** ``bounds`` plus the margin, out to whole metres. */
export function gridExtent(bounds: GridBounds): GridBounds {
  return {
    minX: Math.floor(bounds.minX - GRID_MARGIN),
    minY: Math.floor(bounds.minY - GRID_MARGIN),
    maxX: Math.ceil(bounds.maxX + GRID_MARGIN),
    maxY: Math.ceil(bounds.maxY + GRID_MARGIN),
  }
}

/**
 * The grid's line segments over ``extent`` (whole metres): ``minor`` and
 * ``major`` hold x, y, z per end, two ends per line.
 */
export function gridSegments(extent: GridBounds): { minor: Float32Array; major: Float32Array } {
  const minor: number[] = []
  const major: number[] = []
  const lines = (from: number, to: number, add: (v: number, list: number[]) => void) => {
    const n = Math.round((to - from) / GRID_STEP)
    for (let i = 0; i <= n; i++) {
      const v = from + i * GRID_STEP
      const onMajor = Math.abs(v / GRID_MAJOR - Math.round(v / GRID_MAJOR)) < 1e-6
      add(v, onMajor ? major : minor)
    }
  }
  const { minX, minY, maxX, maxY } = extent
  lines(minX, maxX, (x, list) => list.push(x, minY, 0, x, maxY, 0))
  lines(minY, maxY, (y, list) => list.push(minX, y, 0, maxX, y, 0))
  return { minor: new Float32Array(minor), major: new Float32Array(major) }
}
