/**
 * Three.js pieces shared by the lidar views: the live point cloud and a
 * marker for the lidar itself. Both draw in Jelly's base frame (Z up, floor
 * at z = 0, +X forward); the caller places that frame in its scene.
 */
import { useEffect, useMemo, useRef } from "react"
import { useFrame, useThree } from "@react-three/fiber"
import { BufferAttribute, BufferGeometry, MathUtils, Matrix4, type Points } from "three"
import { type LiveHide, scanHideShader } from "@/lib/cloud-points"
import { discTexture } from "@/lib/disc-texture"
import { type LidarCloud, type LidarMount, type LidarSettings } from "@/lib/lidar"

/**
 * The live scans, redrawn whenever a frame arrives or a setting changes.
 * With `mapEpoch`, they are drawn in that live map's frame (see
 * `LidarCloud.fill`). With `hide`, points on a surface a live camera cloud
 * shows are not drawn.
 */
export function LidarPoints({
  cloud,
  settings,
  mapEpoch = null,
  hide,
}: {
  cloud: LidarCloud
  settings: LidarSettings
  mapEpoch?: number | null
  hide?: LiveHide
}) {
  const points = useRef<Points>(null)
  // Where the points are in the 3D scene, for the shader.
  const toScene = useMemo(() => ({ uToScene: { value: new Matrix4() }, uHideOn: { value: 0 } }), [])
  const compile = useMemo(() => (hide ? scanHideShader(hide, toScene) : undefined), [hide, toScene])
  const invalidate = useThree((s) => s.invalidate)
  const geometry = useMemo(() => new BufferGeometry(), [])
  const texture = useMemo(() => discTexture(), [])
  const buffers = useRef<{ positions: Float32Array; colors: Float32Array }>({
    positions: new Float32Array(0),
    colors: new Float32Array(0),
  })
  const drawn = useRef({
    revision: -1,
    settings: null as LidarSettings | null,
    mapEpoch: null as number | null,
  })

  // Views that render on demand redraw when a frame arrives.
  useEffect(() => cloud.subscribe(() => invalidate()), [cloud, invalidate])

  useEffect(() => () => geometry.dispose(), [geometry])

  useFrame(() => {
    hide?.place(points.current, toScene)
    const last = drawn.current
    if (
      last.revision === cloud.revision &&
      last.settings === settings &&
      last.mapEpoch === mapEpoch
    )
      return
    last.revision = cloud.revision
    last.settings = settings
    last.mapEpoch = mapEpoch
    const prev = buffers.current
    const out = cloud.fill(settings, prev.positions, prev.colors, mapEpoch)
    if (out.positions !== prev.positions || !geometry.getAttribute("position")) {
      buffers.current = { positions: out.positions, colors: out.colors }
      geometry.setAttribute("position", new BufferAttribute(out.positions, 3))
      geometry.setAttribute("color", new BufferAttribute(out.colors, 3))
    } else {
      geometry.getAttribute("position").needsUpdate = true
      geometry.getAttribute("color").needsUpdate = true
    }
    geometry.setDrawRange(0, out.count)
  })

  return (
    <points ref={points} geometry={geometry} frustumCulled={false}>
      <pointsMaterial
        vertexColors
        sizeAttenuation
        map={texture}
        alphaTest={0.5}
        size={settings.pointSize / 100}
        onBeforeCompile={compile}
        customProgramCacheKey={hide ? () => "lidar-points-live" : undefined}
      />
    </points>
  )
}

/**
 * The lidar puck at its mount, so the operator sees where the scan comes
 * from. Just the puck: the robot model already shows which way is forward.
 */
export function LidarMarker({ mount }: { mount: LidarMount }) {
  return (
    <group
      position={[mount.x, mount.y, mount.z]}
      rotation={[
        MathUtils.degToRad(mount.roll),
        MathUtils.degToRad(mount.pitch),
        MathUtils.degToRad(mount.yaw),
        "ZYX",
      ]}
    >
      <mesh rotation={[Math.PI / 2, 0, 0]}>
        <cylinderGeometry args={[0.033, 0.033, 0.06, 24]} />
        <meshStandardMaterial color="#3a3f46" roughness={0.5} />
      </mesh>
    </group>
  )
}
