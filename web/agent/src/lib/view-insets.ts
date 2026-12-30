/**
 * How much of the window Teleop's floating controls cover, as CSS variables
 * the rest of the page is laid out with (see `index.css`):
 *
 * - `--bar-b`: where the toolbars end. They wrap to more lines on a narrow
 *   screen, and nothing may sit under them: they hold the stop controls.
 * - `--dock-t`: how far up from the bottom the controls sheet reaches. Only
 *   the phone layout uses it.
 * - `--view-h`: the height the on-screen keyboard leaves, while it is open.
 */
import { useEffect, useLayoutEffect, type RefObject } from "react"

/** The narrow and the low layouts, as `compact:` in `index.css`. */
export const COMPACT_QUERY = "(width < 40rem), (height < 31.25rem)"

export const isCompact = () =>
  typeof window.matchMedia === "function" && window.matchMedia(COMPACT_QUERY).matches

/** Keep `--bar-b` and `--dock-t` in step with the toolbars and the sheet. */
export function useViewInsets(
  bar: RefObject<HTMLElement | null>,
  dock: RefObject<HTMLElement | null>
) {
  useLayoutEffect(() => {
    const top = bar.current
    const sheet = dock.current
    const root = document.documentElement
    if (!top || !sheet || typeof ResizeObserver === "undefined") return
    const measure = () => {
      // As much room under the toolbars as above them, a notch aside.
      const b = top.offsetTop + top.offsetHeight + Math.min(top.offsetTop, 12)
      if (b > 0) root.style.setProperty("--bar-b", `${b}px`)
      const parent = sheet.offsetParent as HTMLElement | null
      if (parent)
        root.style.setProperty(
          "--dock-t",
          `${Math.max(0, parent.clientHeight - sheet.offsetTop)}px`
        )
    }
    measure()
    const observer = new ResizeObserver(measure)
    observer.observe(top)
    observer.observe(sheet)
    if (sheet.offsetParent) observer.observe(sheet.offsetParent)
    return () => {
      observer.disconnect()
      root.style.removeProperty("--bar-b")
      root.style.removeProperty("--dock-t")
    }
  }, [bar, dock])
}

/** The least the window shrinks by when a keyboard opens (px). Browser bars move it less. */
const KEYBOARD_MIN = 120

/**
 * The part of the window above the on-screen keyboard, or null without one.
 * A pinch zoom also shrinks the visual viewport, and is no keyboard.
 */
export function aboveKeyboard(
  windowHeight: number,
  viewport: { height: number; offsetTop: number; scale: number }
): { top: number; height: number } | null {
  if (viewport.scale > 1.01) return null
  if (windowHeight - viewport.height < KEYBOARD_MIN) return null
  return { top: Math.max(0, viewport.offsetTop), height: viewport.height }
}

function fitTo(el: HTMLElement, free: { top: number; height: number } | null) {
  const root = document.documentElement
  el.style.top = free ? `${free.top}px` : ""
  el.style.bottom = free ? "auto" : ""
  el.style.height = free ? `${free.height}px` : ""
  if (free) root.style.setProperty("--view-h", `${free.height}px`)
  else root.style.removeProperty("--view-h")
}

/**
 * Fit `layout` above the on-screen keyboard while it is open, so the chat's
 * message box and the stop controls both stay in view.
 */
export function useKeyboardFit(layout: RefObject<HTMLElement | null>) {
  useEffect(() => {
    const viewport = window.visualViewport
    const el = layout.current
    if (!viewport || !el) return
    const fit = () => fitTo(el, aboveKeyboard(window.innerHeight, viewport))
    fit()
    viewport.addEventListener("resize", fit)
    viewport.addEventListener("scroll", fit)
    return () => {
      viewport.removeEventListener("resize", fit)
      viewport.removeEventListener("scroll", fit)
      document.documentElement.style.removeProperty("--view-h")
    }
  }, [layout])
}
