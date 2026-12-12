/**
 * The lidar map's points, shared by the Sensors page and Teleop. They draw in
 * the map frame (Z up, floor at z = 0); the caller places that frame.
 */
import { useEffect, useMemo, useRef } from "react"
import { useFrame, useThree } from "@react-three/fiber"
import {
  BufferAttribute,
  BufferGeometry,
  type Plane,
  type Points,
  type WebGLProgramParametersWithUniforms,
} from "three"
import { CLOUD_HIDE_GLSL, type LiveHide } from "@/lib/cloud-points"
import { discTexture } from "@/lib/disc-texture"
import { type LidarMap } from "@/lib/lidar-map"

const MAP_POINT_SIZE = 0.05

/**
 * The map's points. With `hide`, those a live camera cloud sees on its
 * surface or in front of it are not drawn: the camera shows what is there now.
 */
export function MapPoints({ map, clip, hide }: { map: LidarMap; clip: Plane[]; hide?: LiveHide }) {
  const invalidate = useThree((s) => s.invalidate)
  const points = useRef<Points>(null)
  const compile = useMemo(() => {
    if (!hide) return undefined
    return (shader: WebGLProgramParametersWithUniforms) => {
      Object.assign(shader.uniforms, hide.uniforms, hide.toScene)
      shader.vertexShader = shader.vertexShader
        .replace(
          "void main() {",
          `uniform mat4 uToScene;\nuniform float uHideOn;\n${CLOUD_HIDE_GLSL}\nvoid main() {`
        )
        .replace(
          "#include <fog_vertex>",
          `#include <fog_vertex>
          if (uHideOn > 0.5 && cloudHides((uToScene * vec4(transformed, 1.0)).xyz)) {
            gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
            gl_PointSize = 0.0;
          }`
        )
    }
  }, [hide])
  const geometry = useMemo(() => new BufferGeometry(), [])
  const texture = useMemo(() => discTexture(), [])
  const drawn = useRef({ generation: -1, count: 0 })
  useEffect(() => map.subscribe(() => invalidate()), [map, invalidate])
  useEffect(() => () => geometry.dispose(), [geometry])

  useFrame(() => {
    hide?.place(points.current)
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
    <points ref={points} geometry={geometry} frustumCulled={false}>
      {/* Dimmer than the live scan, so the scan stands out. */}
      <pointsMaterial
        vertexColors
        color="#8a939e"
        sizeAttenuation
        map={texture}
        alphaTest={0.5}
        size={MAP_POINT_SIZE}
        clippingPlanes={clip}
        onBeforeCompile={compile}
        customProgramCacheKey={hide ? () => "map-points-live-hide" : undefined}
      />
    </points>
  )
}
