import { useCallback, useEffect, useRef, useState } from "react"

/** Keeps a scroll container pinned to the bottom while new content arrives,
 *  unless the operator scrolled up to read. A new `resetKey` (another chat)
 *  pins it again. Returns a callback ref for the container. */
export function useStickToBottom(dep: unknown, resetKey: unknown) {
  const node = useRef<HTMLDivElement | null>(null)
  const [attached, setAttached] = useState(0)
  const pinned = useRef(true)
  const setRef = useCallback((el: HTMLDivElement | null) => {
    node.current = el
    setAttached((n) => n + 1)
  }, [])
  useEffect(() => {
    pinned.current = true
  }, [resetKey])
  useEffect(() => {
    const el = node.current
    if (!el) return
    // Unpin only when the view moves up (the operator scrolled to read).
    // A scroll event can land after new content has grown the page, so the
    // distance to the bottom alone would unpin by mistake.
    let lastTop = el.scrollTop
    const onScroll = () => {
      if (el.scrollHeight - el.scrollTop - el.clientHeight < 80) pinned.current = true
      else if (el.scrollTop < lastTop - 2) pinned.current = false
      lastTop = el.scrollTop
    }
    el.addEventListener("scroll", onScroll, { passive: true })
    // Pictures load after the text that holds them: follow the growth too.
    const grow = new ResizeObserver(() => {
      if (pinned.current) el.scrollTop = el.scrollHeight
    })
    const watch = () => {
      grow.disconnect()
      for (const child of el.children) grow.observe(child)
    }
    watch()
    // The content element itself changes (the welcome screen, then a chat).
    const swap = new MutationObserver(watch)
    swap.observe(el, { childList: true })
    return () => {
      el.removeEventListener("scroll", onScroll)
      grow.disconnect()
      swap.disconnect()
    }
  }, [attached])
  useEffect(() => {
    const el = node.current
    if (el && pinned.current) el.scrollTop = el.scrollHeight
  }, [dep, attached])
  return setRef
}
