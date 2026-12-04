import { CanvasTexture, type Texture } from "three"

let disc: Texture | null = null

/** A soft-edged white disc, so points draw round instead of square. */
export function discTexture(): Texture {
  if (disc) return disc
  const size = 64
  const canvas = document.createElement("canvas")
  canvas.width = canvas.height = size
  const ctx = canvas.getContext("2d")!
  ctx.beginPath()
  ctx.arc(size / 2, size / 2, size / 2 - 1, 0, Math.PI * 2)
  ctx.fillStyle = "#ffffff"
  ctx.fill()
  disc = new CanvasTexture(canvas)
  return disc
}
