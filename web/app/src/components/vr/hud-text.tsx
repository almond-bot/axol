import type { ComponentProps } from "react"
import { Text } from "@react-three/drei"
import { sanitizeHudText } from "@/lib/hud-text"

// Drop-in replacement for drei's <Text> for anything rendered in-headset: it
// strips its string children to glyphs the bundled font can actually draw, so
// the troika unicode fallback (and its CDN fetch) can never fire. Use this
// instead of <Text> for HUD content, especially anything dynamic.
export function HudText({ children, ...props }: ComponentProps<typeof Text>) {
  const safe = Array.isArray(children)
    ? children.map((c) => (typeof c === "string" ? sanitizeHudText(c) : c))
    : typeof children === "string"
      ? sanitizeHudText(children)
      : children
  return <Text {...props}>{safe}</Text>
}
