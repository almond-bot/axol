/**
 * Draws the fused scene's cells as surface splats: each point is a disc
 * lying on its cell's fitted surface (`lib/scene-surface.ts`), so a floor or
 * a wall seen at a slant reads as one flat sheet instead of a staircase of
 * squares.
 *
 * Each point is still one `gl.POINTS` sprite, sized to cover its disc. The
 * fragment shader casts the pixel's view ray onto the disc's plane and drops
 * pixels outside the disc. A cell with no normal (its neighbours aren't a
 * surface) is a round splat facing the viewer.
 *
 * The depth stays the sprite's own (its centre's), which keeps the GPU's
 * early depth test: writing each pixel's depth on the disc made the panel's
 * points draw two to three times slower. The discs of one surface lie on
 * one plane, so the nearer disc covering a farther neighbour shows the same
 * surface either way.
 *
 * A disc's radius covers the gaps between cells on a slanted plane: a plane
 * with unit normal `n` has a cell in every column along its dominant axis,
 * so the cells are at most `cell / sqrt(max |n_i|)` apart.
 *
 * The control panel (`lib/scene-points.ts`) includes these chunks in its
 * point shader. The headset keeps square points, which cost the Quest less
 * (`components/vr/scene-xr.tsx`). The helpers mirror the shader so the
 * numbers test on their own.
 */

/** Disc radius in cells for a cell on a plane facing an axis. */
export const SPLAT_RADIUS = 0.75
/**
 * Radius in cells of a round splat (a cell with no normal): stray cells and
 * edges, kept a little smaller so they don't read as blobs.
 */
export const SPLAT_ROUND = 0.4
/** The largest sprite (px) a splat asks for, under the GPU's own limit. */
export const SPLAT_MAX_POINT = 256

/**
 * Disc radius (m) of a cell of `cell` metres with normal `n` (zero: none).
 * The vertex shader mirrors it.
 */
export function splatRadius(n: readonly number[], cell: number): number {
  const len = Math.hypot(n[0], n[1], n[2])
  if (!(len > 0.5)) return cell * SPLAT_ROUND
  const dom = Math.max(Math.abs(n[0]), Math.abs(n[1]), Math.abs(n[2])) / len
  return (cell * SPLAT_RADIUS) / Math.sqrt(dom)
}

/**
 * The sprite size (px) that covers a disc of radius `r` (m) centred `depth`
 * metres in front of the eye, with `f` pixels per metre at 1 m. The vertex
 * shader mirrors it.
 */
export function splatSpritePx(r: number, depth: number, f: number, max = SPLAT_MAX_POINT): number {
  return Math.min(max, Math.max(1, (2 * r * f) / Math.max(depth - r, 0.02)))
}

/**
 * Where the view ray through a sprite pixel meets a disc, in view space, or
 * null when it misses. `center` is the disc's centre (view space, -Z ahead),
 * `normal` its unit normal, `pc` the pixel's `gl_PointCoord` (0..1, Y down),
 * `size` the sprite (px). The fragment shader mirrors it.
 */
export function splatHit(
  center: readonly number[],
  normal: readonly number[],
  r: number,
  pc: readonly [number, number],
  size: number,
  f: number
): [number, number, number] | null {
  const ox = (pc[0] - 0.5) * size
  const oy = -(pc[1] - 0.5) * size
  const ray = [center[0] / -center[2] + ox / f, center[1] / -center[2] + oy / f, -1]
  const den = ray[0] * normal[0] + ray[1] * normal[1] + ray[2] * normal[2]
  if (Math.abs(den) < 1e-5) return null
  const t = (center[0] * normal[0] + center[1] * normal[1] + center[2] * normal[2]) / den
  const p: [number, number, number] = [ray[0] * t, ray[1] * t, ray[2] * t]
  const d2 = (p[0] - center[0]) ** 2 + (p[1] - center[1]) ** 2 + (p[2] - center[2]) ** 2
  return d2 <= r * r ? p : null
}

/**
 * Vertex shader chunk. Needs the uniforms `uHalfHeight` (half the viewport's
 * height, px) and `uMaxPoint` (largest sprite, px).
 * `splatVertex(mv, normal, gradient, cell, grow)` sets the varyings for
 * {@link SPLAT_FRAGMENT_GLSL} and returns `gl_PointSize`. `normal` is zero
 * for no normal; `gradient` is the brightness change per metre along the
 * surface (0-1 color units, scene frame); `grow` scales the radius (the
 * headset draws a sparser share larger).
 */
export const SPLAT_VERTEX_GLSL = /* glsl */ `
  uniform float uHalfHeight;
  uniform float uMaxPoint;
  flat varying vec3 vSplatC;
  flat varying vec3 vSplatN;
  flat varying vec3 vSplatG;
  flat varying vec3 vSplat;
  float splatVertex(vec3 c, vec3 n, vec3 gradient, float cell, float grow) {
    float f = projectionMatrix[1][1] * uHalfHeight;
    float len = length(n);
    float r;
    if (len > 0.5) {
      vec3 a = abs(n) / len;
      r = cell * ${SPLAT_RADIUS.toFixed(4)} * inversesqrt(max(a.x, max(a.y, a.z))) * grow;
      vSplatN = normalize(normalMatrix * n);
      vSplatG = normalMatrix * gradient;
    } else {
      r = cell * ${SPLAT_ROUND.toFixed(4)} * grow;
      vSplatN = vec3(0.0);
      vSplatG = vec3(0.0);
    }
    float size = clamp(2.0 * r * f / max(-c.z - r, 0.02), 1.0, uMaxPoint);
    vSplatC = c;
    vSplat = vec3(r, size, f);
    return size;
  }
`

/**
 * Fragment shader chunk: `splatFragment()` discards pixels off the splat and
 * returns how much brighter (0-1 color units) the surface is at this pixel
 * than at the splat's centre.
 */
export const SPLAT_FRAGMENT_GLSL = /* glsl */ `
  flat varying vec3 vSplatC;
  flat varying vec3 vSplatN;
  flat varying vec3 vSplatG;
  flat varying vec3 vSplat;
  float splatFragment() {
    float r = vSplat.x;
    vec2 off = (gl_PointCoord - 0.5) * vSplat.y;
    vec3 ray = vec3(vSplatC.xy / -vSplatC.z + vec2(off.x, -off.y) / vSplat.z, -1.0);
    vec3 d;
    if (dot(vSplatN, vSplatN) > 0.5) {
      float den = dot(ray, vSplatN);
      if (abs(den) < 1.0e-5) discard;
      d = ray * (dot(vSplatC, vSplatN) / den) - vSplatC;
    } else {
      d = ray * -vSplatC.z - vSplatC;
    }
    if (dot(d, d) > r * r) discard;
    return dot(vSplatG, d);
  }
`
