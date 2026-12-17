/** Where the operator has dragged the agent chat in full screen Teleop. */

/** Where a dragged chat sits in its container (px), and its size. */
export type ChatPlace = { x: number; y: number; w: number; h: number }

/** Gap kept between a dragged chat and its container's edges (px). */
const EDGE = 12

/** ``place`` moved inside a ``width`` x ``height`` container: the whole
 * window stays in view, and shrinks to fit a container smaller than it. */
export function keepInside(place: ChatPlace, width: number, height: number): ChatPlace {
  const w = Math.max(0, Math.min(place.w, width - 2 * EDGE))
  const h = Math.max(0, Math.min(place.h, height - 2 * EDGE))
  return {
    w,
    h,
    x: Math.max(EDGE, Math.min(place.x, width - w - EDGE)),
    y: Math.max(EDGE, Math.min(place.y, height - h - EDGE)),
  }
}
