/**
 * Obstacles that aren't on the saved map, which navigation remembers and
 * plans around, drawn as flat squares on the floor. Shared by the Sensors
 * page and Teleop. They draw in the map frame (Z up, floor at z = 0).
 */
import { useCallback, useLayoutEffect, useMemo, useRef, useSyncExternalStore } from "react"
import { useThree } from "@react-three/fiber"
import { DoubleSide, Matrix4, type InstancedMesh } from "three"
import { type LidarMap } from "@/lib/lidar-map"

export const OBSTACLE_COLOR = "#e879f9"

export function ObstacleCells({ map }: { map: LidarMap }) {
  const invalidate = useThree((s) => s.invalidate)
  const subscribe = useCallback((listener: () => void) => map.subscribe(listener), [map])
  const revision = useSyncExternalStore(subscribe, () => map.obstacleRevision)
  const mesh = useRef<InstancedMesh>(null)
  const count = map.obstacles.length / 2
  // Grow in steps, so a few more cells don't rebuild the mesh.
  const capacity = useMemo(() => 64 * 2 ** Math.ceil(Math.log2(Math.max(count, 64) / 64)), [count])

  useLayoutEffect(() => {
    const m = mesh.current
    if (m) {
      const cells = map.obstacles
      const side = map.obstacleSize * 0.9
      const matrix = new Matrix4()
      for (let i = 0; i < count; i++) {
        matrix.makeScale(side, side, 1)
        matrix.setPosition(cells[2 * i], cells[2 * i + 1], 0.015)
        m.setMatrixAt(i, matrix)
      }
      m.count = count
      m.instanceMatrix.needsUpdate = true
    }
    invalidate()
  }, [map, revision, count, capacity, invalidate])

  if (count === 0) return null
  return (
    <instancedMesh
      key={capacity}
      ref={mesh}
      args={[undefined, undefined, capacity]}
      frustumCulled={false}
      renderOrder={3}
    >
      <planeGeometry args={[1, 1]} />
      <meshBasicMaterial
        color={OBSTACLE_COLOR}
        transparent
        opacity={0.7}
        depthTest={false}
        side={DoubleSide}
      />
    </instancedMesh>
  )
}
