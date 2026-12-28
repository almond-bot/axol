/**
 * Placement of the floating camera panels in the Teleop page's 3D view:
 * where each one sits, how big it is, and whether it is hidden. Kept per
 * browser in localStorage.
 *
 * A panel's place is stored as fractions of the free space across and down
 * the view (`fx`, `fy`: 0 is the left or top edge, 1 the right or bottom
 * edge) and a width in pixels. So a panel parked against an edge stays
 * there when the view grows to full screen or shrinks back. The height
 * follows from the video's aspect.
 */

import { isCompact } from "@/lib/view-insets"

export interface PanelPlace {
  /** Across the free width: 0 at the left edge, 1 at the right. */
  fx: number
  /** Down the free height: 0 at the top edge, 1 at the bottom. */
  fy: number
  /** Width (px). */
  w: number
  hidden: boolean
}

export interface PanelRect {
  left: number
  top: number
  width: number
  height: number
}

export interface Bounds {
  width: number
  height: number
}

/** Gap kept between a panel and the view's edges (px). */
export const PANEL_MARGIN = 8
/** Smallest panel width (px). */
export const MIN_PANEL_W = 140
/** Smallest panel in a view too narrow for three of those: three fit side by side. */
const MIN_PANEL_SHARE = 0.3
/** Largest share of the view a panel may cover, across or down. */
const MAX_PANEL_SHARE = 0.9
/** How far down the view the first default panel starts (px), clear of the toolbar. */
const DEFAULT_TOP = 56
const DEFAULT_GAP = 8

const clamp = (v: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, v))

/** The usable area inside the margins. */
function inner(bounds: Bounds): Bounds {
  return {
    width: Math.max(0, bounds.width - 2 * PANEL_MARGIN),
    height: Math.max(0, bounds.height - 2 * PANEL_MARGIN),
  }
}

/** A width that keeps the panel inside the view at this aspect. */
export function clampWidth(w: number, bounds: Bounds, aspect: number): number {
  const area = inner(bounds)
  const most = Math.min(area.width * MAX_PANEL_SHARE, area.height * MAX_PANEL_SHARE * aspect)
  // In a view too small for the smallest panel, the panel fills what there is.
  return clamp(w, Math.min(MIN_PANEL_W, bounds.width * MIN_PANEL_SHARE, most), most)
}

/** Where a panel is drawn in a view of `bounds`, always inside it. */
export function resolvePanel(place: PanelPlace, bounds: Bounds, aspect: number): PanelRect {
  const area = inner(bounds)
  const width = clampWidth(place.w, bounds, aspect)
  const height = width / aspect
  return {
    left: PANEL_MARGIN + clamp(place.fx, 0, 1) * Math.max(0, area.width - width),
    top: PANEL_MARGIN + clamp(place.fy, 0, 1) * Math.max(0, area.height - height),
    width,
    height,
  }
}

/** The place of a panel drawn at `rect`, clamped inside the view. */
export function placeOf(rect: PanelRect, bounds: Bounds, hidden = false): PanelPlace {
  const area = inner(bounds)
  const freeX = area.width - rect.width
  const freeY = area.height - rect.height
  return {
    fx: freeX > 0 ? clamp((rect.left - PANEL_MARGIN) / freeX, 0, 1) : 0,
    fy: freeY > 0 ? clamp((rect.top - PANEL_MARGIN) / freeY, 0, 1) : 0,
    w: rect.width,
    hidden,
  }
}

/** A panel dragged by (dx, dy) from where it was when the drag started. */
export function dragPanel(start: PanelRect, dx: number, dy: number, bounds: Bounds): PanelRect {
  const area = inner(bounds)
  return {
    ...start,
    left: clamp(
      start.left + dx,
      PANEL_MARGIN,
      PANEL_MARGIN + Math.max(0, area.width - start.width)
    ),
    top: clamp(
      start.top + dy,
      PANEL_MARGIN,
      PANEL_MARGIN + Math.max(0, area.height - start.height)
    ),
  }
}

/**
 * A panel resized from its bottom-right corner by (dx, dy), keeping its
 * aspect and its top-left corner, and staying inside the view.
 */
export function resizePanel(
  start: PanelRect,
  dx: number,
  dy: number,
  bounds: Bounds,
  aspect: number
): PanelRect {
  // Follow whichever way the pointer moved more.
  const wanted =
    Math.abs(dx) >= Math.abs(dy * aspect) ? start.width + dx : start.width + dy * aspect
  const roomW = bounds.width - PANEL_MARGIN - start.left
  const roomH = (bounds.height - PANEL_MARGIN - start.top) * aspect
  const width = clampWidth(Math.min(wanted, roomW, roomH), bounds, aspect)
  return { left: start.left, top: start.top, width, height: width / aspect }
}

/** Where the first default panel starts (px). A small screen's view is already below the toolbar. */
export const panelTop = () => (isCompact() ? PANEL_MARGIN : DEFAULT_TOP)

/**
 * Where the `index`th panel starts: stacked down the left edge, under the
 * toolbar, and in more columns when they don't all fit in one.
 */
export function defaultPlace(
  index: number,
  bounds: Bounds,
  aspect: number,
  firstTop = DEFAULT_TOP
): PanelPlace {
  const room = bounds.height - PANEL_MARGIN - firstTop
  const rowsOf = (w: number) =>
    Math.max(1, Math.floor((room + DEFAULT_GAP) / (w / aspect + DEFAULT_GAP)))
  let width = clampWidth(Math.min(240, Math.max(MIN_PANEL_W, bounds.width * 0.2)), bounds, aspect)
  // With room for one row, three panels share it.
  const third = (bounds.width - 2 * PANEL_MARGIN - 2 * DEFAULT_GAP) / 3
  if (rowsOf(width) === 1) width = clampWidth(Math.min(width, third), bounds, aspect)
  const height = width / aspect
  const rows = rowsOf(width)
  const top = Math.min(
    firstTop + (index % rows) * (height + DEFAULT_GAP),
    bounds.height - PANEL_MARGIN - height
  )
  const left = Math.min(
    PANEL_MARGIN + Math.floor(index / rows) * (width + DEFAULT_GAP),
    bounds.width - PANEL_MARGIN - width
  )
  return placeOf({ left, top, width, height }, bounds)
}

/** Every panel's place, by camera name. */
export type PanelLayout = Record<string, PanelPlace>

export const PANELS_KEY = "axolTeleopCameraPanels"

function validPlace(value: unknown): PanelPlace | null {
  if (!value || typeof value !== "object") return null
  const v = value as Record<string, unknown>
  const num = (x: unknown) => (typeof x === "number" && Number.isFinite(x) ? x : null)
  const fx = num(v.fx)
  const fy = num(v.fy)
  const w = num(v.w)
  if (fx === null || fy === null || w === null || w <= 0) return null
  return { fx: clamp(fx, 0, 1), fy: clamp(fy, 0, 1), w, hidden: v.hidden === true }
}

/** The remembered layout; entries that don't parse are dropped. */
export function loadPanelLayout(): PanelLayout {
  try {
    const raw = localStorage.getItem(PANELS_KEY)
    if (!raw) return {}
    const parsed = JSON.parse(raw) as unknown
    if (!parsed || typeof parsed !== "object") return {}
    const out: PanelLayout = {}
    for (const [name, value] of Object.entries(parsed as Record<string, unknown>)) {
      const place = validPlace(value)
      if (place) out[name] = place
    }
    return out
  } catch {
    return {}
  }
}

export function savePanelLayout(layout: PanelLayout) {
  try {
    localStorage.setItem(PANELS_KEY, JSON.stringify(layout))
  } catch {
    // A remembered layout is a convenience.
  }
}

/** Whether any of `names` is shown. */
export function anyPanelShown(layout: PanelLayout, names: readonly string[]): boolean {
  return names.some((name) => !layout[name]?.hidden)
}

/**
 * Show every panel (bringing hidden ones back), or hide them all when any is
 * shown. Panels with no place yet get one when they are next drawn.
 */
export function toggleAllPanels(
  layout: PanelLayout,
  names: readonly string[],
  place: (name: string, index: number) => PanelPlace
): PanelLayout {
  const hide = anyPanelShown(layout, names)
  const next = { ...layout }
  names.forEach((name, i) => {
    next[name] = { ...(layout[name] ?? place(name, i)), hidden: hide }
  })
  return next
}
