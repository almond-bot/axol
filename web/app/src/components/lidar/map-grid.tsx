/**
 * A floor grid under the whole lidar map. It draws in the map frame (Z up,
 * floor at z = 0), like the map's points, and grows with the map.
 */
import { useEffect, useMemo, useRef } from "react"
import { useFrame, useThree } from "@react-three/fiber"
import { BufferAttribute, BufferGeometry } from "three"
import { type LidarMap } from "@/lib/lidar-map"
import { gridExtent, gridSegments, growBounds, type GridBounds } from "@/lib/map-grid"

export function MapGrid({ map }: { map: LidarMap }) {
  const invalidate = useThree((s) => s.invalidate)
  const minor = useMemo(() => new BufferGeometry(), [])
  const major = useMemo(() => new BufferGeometry(), [])
  const seen = useRef({ generation: -1, count: 0, bounds: null as GridBounds | null, key: "" })
  useEffect(
    () => () => {
      minor.dispose()
      major.dispose()
    },
    [minor, major]
  )

  useFrame(() => {
    const s = seen.current
    if (s.generation === map.generation && s.count === map.count) return
    // A new map (or new buffers) starts over; more points only grow it.
    const fresh = s.generation !== map.generation || map.count < s.count
    s.bounds = growBounds(fresh ? null : s.bounds, map.positions, fresh ? 0 : s.count, map.count)
    s.generation = map.generation
    s.count = map.count
    const extent = s.bounds ? gridExtent(s.bounds) : null
    const key = extent ? `${extent.minX},${extent.minY},${extent.maxX},${extent.maxY}` : ""
    if (key === s.key) return
    s.key = key
    const segs = extent
      ? gridSegments(extent)
      : { minor: new Float32Array(0), major: new Float32Array(0) }
    minor.setAttribute("position", new BufferAttribute(segs.minor, 3))
    major.setAttribute("position", new BufferAttribute(segs.major, 3))
    minor.computeBoundingSphere()
    major.computeBoundingSphere()
    invalidate()
  })

  return (
    <group>
      <lineSegments geometry={minor}>
        <lineBasicMaterial color="#24262b" />
      </lineSegments>
      <lineSegments geometry={major}>
        <lineBasicMaterial color="#3a3d44" />
      </lineSegments>
    </group>
  )
}
