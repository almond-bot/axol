/**
 * The lidar map's points, shared by the Sensors page and Teleop. They draw in
 * the map frame (Z up, floor at z = 0); the caller places that frame.
 */
import { useEffect, useMemo, useRef } from "react"
import { useFrame, useThree } from "@react-three/fiber"
import { BufferAttribute, BufferGeometry, type Plane } from "three"
import { discTexture } from "@/lib/disc-texture"
import { type LidarMap } from "@/lib/lidar-map"

const MAP_POINT_SIZE = 0.05

export function MapPoints({ map, clip }: { map: LidarMap; clip: Plane[] }) {
  const invalidate = useThree((s) => s.invalidate)
  const geometry = useMemo(() => new BufferGeometry(), [])
  const texture = useMemo(() => discTexture(), [])
  const drawn = useRef({ generation: -1, count: 0 })
  useEffect(() => map.subscribe(() => invalidate()), [map, invalidate])
  useEffect(() => () => geometry.dispose(), [geometry])

  useFrame(() => {
    const last = drawn.current
    if (last.generation === map.generation && last.count === map.count) return
    if (last.generation !== map.generation) {
      geometry.setAttribute("position", new BufferAttribute(map.positions, 3))
      geometry.setAttribute("color", new BufferAttribute(map.colors, 3))
      last.generation = map.generation
    } else if (map.count > last.count) {
      // Upload only the new points.
      for (const name of ["position", "color"]) {
        const attr = geometry.getAttribute(name) as BufferAttribute
        attr.addUpdateRange(last.count * 3, (map.count - last.count) * 3)
        attr.needsUpdate = true
      }
    }
    last.count = map.count
    geometry.setDrawRange(0, map.count)
  })

  return (
    <points geometry={geometry} frustumCulled={false}>
      {/* Dimmer than the live scan, so the scan stands out. */}
      <pointsMaterial
        vertexColors
        color="#8a939e"
        sizeAttenuation
        map={texture}
        alphaTest={0.5}
        size={MAP_POINT_SIZE}
        clippingPlanes={clip}
      />
    </points>
  )
}
