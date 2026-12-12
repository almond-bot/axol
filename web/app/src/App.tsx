import {
  Fragment,
  Suspense,
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
  useSyncExternalStore,
  type ReactNode,
  type RefObject,
} from "react"
import { Canvas, useFrame, useThree } from "@react-three/fiber"
import { createXRStore, XR, XRLayer, useXR, useXRSessionFeatureEnabled } from "@react-three/xr"
import * as THREE from "three"
import {
  AxolConnectionStatus,
  type AxolJointSample,
  type AxolMode,
  type AxolSettingDef,
  type AxolSettings,
  type AxolPoseMode,
  type AxolPoseSourceKind,
  type AxolViewMode,
  AxolVRClient,
  AxolState,
  type ConfirmAction,
  axolHttpsOrigin,
  formatSettingValue,
  nextSettingValue,
  useAxolControlChannel,
  useAxolHaptics,
  useAxolJoints,
  useAxolPoseSocket,
  useAxolSettings,
  useAxolTracking,
  useAxolVideo,
  useAxolVRClient,
} from "@almond/axol-vr-client"
import { Headset, Loader2, ShieldCheck } from "lucide-react"
import { configureTextBuilder } from "troika-three-text"
import interFontUrl from "@fontsource/inter/files/inter-latin-700-normal.woff"
import { Button } from "@/components/ui/button"
import { Card } from "@/components/ui/card"
import { LiveRobot } from "@/components/live-robot"
import { RobotModel } from "@/components/robot-model"
import { SiteNav } from "@/components/site-nav"
import { SuggestInput } from "@/components/suggest-input"
import { HudText } from "@/components/vr/hud-text"
import { MapPanel } from "@/components/vr/map-panel"
import { SceneXR } from "@/components/vr/scene-xr"
import { authorizeCert } from "@/lib/cert-accept"
import { VR_HOST_HISTORY_STORAGE, loadHostHistory, recordHost } from "@/lib/host-history"
import { hostCertAuthorizeVisible, usbCertOrigin } from "@/lib/usb-transport"
import { cn } from "@/lib/utils"
import { stepHold, type HoldState, useVrMap } from "@/lib/vr-map"
import type { SceneDetail } from "@/lib/vr-scene-lod"
import type { HeadVideo } from "@/lib/live-mesh"
import { useSceneAnnounce, useVrSideSockets } from "@/lib/vr-side-sockets"

// Pin drei's <Text> (troika) to a locally-bundled font. By default troika
// fetches its font from a jsdelivr CDN, which hangs forever on an offline LAN
// and — because every in-headset <Text> suspends until the font loads, and the
// whole XR scene (camera feed included) sits under one <Suspense> — leaves the
// headset showing nothing. Serving the font from the same origin makes VR
// teleop work with no internet. Must run before the first <Text> renders.
// Must be .woff (or .ttf/.otf) — troika's font parser can't decode .woff2
// (brotli), so a .woff2 fails with "woff2 fonts not supported" and no HUD
// text renders.
configureTextBuilder({ defaultFontURL: interFontUrl })

// The VR teleop WebSocket server runs on this port (see useAxolVRClient default).
const VR_WS_PORT = 8000

const store = createXRStore({
  handTracking: false,
  bodyTracking: true,
  controller: { model: false },
  // Resolve controller (and hand) input profiles from our own origin instead
  // of the default jsdelivr CDN. @react-three/xr always fetches
  // profilesList.json + <profile>/profile.json to map the gamepad layout (even
  // with the 3D model disabled), which hangs forever on an offline LAN. The
  // descriptors are bundled into /webxr-profiles/ at build time (see
  // app/scripts/sync-webxr-profiles.mjs). Must be an absolute URL — the loader
  // resolves paths against it with `new URL(...)`, which rejects bare paths —
  // so anchor it to the current origin to stay same-origin on any host.
  baseAssetPath: new URL("/webxr-profiles/", window.location.href).href,
  // Desktop-only: @react-three/xr falls back to its bundled iwer emulator when
  // there's no native WebXR (i.e. on localhost in a normal browser). Its
  // synthetic "room" environment renders each frame with an older three.js API
  // (material.onBuild) that our three version removed, which throws every frame
  // ("onBuild is not a function") and blanks the scene. Disabling it keeps the
  // emulated device + controller panels working over a transparent background
  // (fine for this passthrough app). Ignored entirely on a real headset, where
  // native WebXR is used and the emulator never activates.
  emulate: { syntheticEnvironment: false },
})

const L_ELBOW_JOINT = "left-arm-lower" as XRBodyJoint
const R_ELBOW_JOINT = "right-arm-lower" as XRBodyJoint

const AXIS_LEN = 0.1
const SHAFT_R = 0.004
const TIP_R = 0.009
const TIP_LEN = 0.025
const DOT_RADIUS = 0.014

const AXES: { color: string; rotation: [number, number, number] }[] = [
  { color: "#FF0000", rotation: [0, 0, -Math.PI / 2] }, // X — red
  { color: "#00FF00", rotation: [0, 0, 0] }, // Y — green
  { color: "#0000FF", rotation: [Math.PI / 2, 0, 0] }, // Z — blue
]

function Arrow({ color, rotation }: { color: string; rotation: [number, number, number] }) {
  const shaftLen = AXIS_LEN - TIP_LEN
  return (
    <group rotation={rotation}>
      <mesh position={[0, shaftLen / 2, 0]}>
        <cylinderGeometry args={[SHAFT_R, SHAFT_R, shaftLen, 8]} />
        <meshBasicMaterial color={color} />
      </mesh>
      <mesh position={[0, shaftLen + TIP_LEN / 2, 0]}>
        <coneGeometry args={[TIP_R, TIP_LEN, 8]} />
        <meshBasicMaterial color={color} />
      </mesh>
    </group>
  )
}

function AxesMarker({ groupRef }: { groupRef: React.RefObject<THREE.Group | null> }) {
  return (
    <group ref={groupRef} visible={false}>
      {AXES.map((a) => (
        <Arrow key={a.color} color={a.color} rotation={a.rotation} />
      ))}
      <mesh>
        <sphereGeometry args={[DOT_RADIUS, 10, 10]} />
        <meshBasicMaterial color="#FFFF00" />
      </mesh>
    </group>
  )
}

function PoseVisualizer({ poseMode }: { poseMode: AxolPoseMode }) {
  const { gl } = useThree()
  const leftRef = useRef<THREE.Group>(null)
  const rightRef = useRef<THREE.Group>(null)
  const lElbowRef = useRef<THREE.Group>(null)
  const rElbowRef = useRef<THREE.Group>(null)

  useFrame(() => {
    const session = gl.xr.getSession()
    if (!session) return
    const frame = gl.xr.getFrame()
    const refSpace = gl.xr.getReferenceSpace()
    if (!frame || !refSpace) return

    function applyPose(group: THREE.Group | null, space: XRSpace | null | undefined) {
      if (!group) return
      if (!space) {
        group.visible = false
        return
      }
      const pose = frame.getPose(space, refSpace!)
      if (!pose) {
        group.visible = false
        return
      }
      const { position: p, orientation: o } = pose.transform
      group.position.set(p.x, p.y, p.z)
      group.quaternion.set(o.x, o.y, o.z, o.w)
      group.visible = true
    }

    function applyPosition(group: THREE.Group | null, space: XRSpace | null | undefined) {
      if (!group) return
      if (!space) {
        group.visible = false
        return
      }
      const pose = frame.getPose(space, refSpace!)
      if (!pose) {
        group.visible = false
        return
      }
      const { position: p } = pose.transform
      group.position.set(p.x, p.y, p.z)
      group.visible = true
    }

    const leftSource = Array.from(session.inputSources).find(
      (s: XRInputSource) => s.handedness === "left"
    )
    const rightSource = Array.from(session.inputSources).find(
      (s: XRInputSource) => s.handedness === "right"
    )

    // Match the spaces actually sent by AxolVRClient: legacy relative Axol
    // uses target rays, while absolute/Mantis uses the calibrated grip datum
    // (with target-ray fallback for runtimes that omit gripSpace).
    const leftSpace =
      poseMode === "absolute"
        ? (leftSource?.gripSpace ?? leftSource?.targetRaySpace)
        : leftSource?.targetRaySpace
    const rightSpace =
      poseMode === "absolute"
        ? (rightSource?.gripSpace ?? rightSource?.targetRaySpace)
        : rightSource?.targetRaySpace
    applyPose(leftRef.current, leftSpace ?? null)
    applyPose(rightRef.current, rightSpace ?? null)

    const body = (frame as XRFrame & { body?: XRBody }).body
    applyPosition(lElbowRef.current, body?.get(L_ELBOW_JOINT))
    applyPosition(rElbowRef.current, body?.get(R_ELBOW_JOINT))
  })

  return (
    <>
      <AxesMarker groupRef={leftRef} />
      <AxesMarker groupRef={rightRef} />
      <group ref={lElbowRef} visible={false}>
        <mesh>
          <sphereGeometry args={[DOT_RADIUS, 10, 10]} />
          <meshBasicMaterial color="#FFFF00" />
        </mesh>
      </group>
      <group ref={rElbowRef} visible={false}>
        <mesh>
          <sphereGeometry args={[DOT_RADIUS, 10, 10]} />
          <meshBasicMaterial color="#FFFF00" />
        </mesh>
      </group>
    </>
  )
}

// Cameras streamed from the robot, shown immersively over passthrough.
//
// Each feed is drawn as a WebXR *media layer* (XRMediaBinding quad, via
// @react-three/xr's <XRLayer>): the compositor samples the decoded video
// directly, so no per-frame VideoTexture upload ever crosses the WebGL
// pipeline — the main-thread render loop cost of a feed is ~zero, which is
// what keeps the headset's render (and thus the VR pose stream driving IK) at
// full rate with several cameras live. A stereo overhead arrives as a single
// side-by-side track ("overhead_sbs", packed on the robot so the headset runs
// one decoder session instead of two) and is displayed with the
// "stereo-left-right" layer layout — each lens sees its own eye. On a session
// without layer support <XRLayer> falls back to an ordinary textured plane.
//
// All three feeds are shown at once: the overhead in the centre (true stereo
// when the packed track streams) with the two wrist cams as bottom-corner
// picture-in-picture panes (left wrist → bottom-left, right wrist →
// bottom-right). A small live model of the robot stands below the overhead,
// between the wrist cams, with its back to the operator. There is no view
// picker — the operator tailors the layout directly instead:
//   - Move a screen: point a controller at it and hold the rear trigger, then
//     move the controller; release to drop. Each screen remembers its spot.
//   - Resize a screen: grab the *same* screen with both controllers' triggers
//     and move your hands apart (bigger) or together (smaller).
//   - Reset: press B (right controller) to re-anchor every screen to the
//     current gaze and clear all moves + resizes. (The thumbstick clicks are
//     reserved for box mode and the Jelly's lift. Holding B opens the map
//     instead, see ControllerShortcuts.)
//
// The screens behave like TVs: they are world-anchored where the operator was
// looking when the session started, so the head can move freely while the
// frames stay put. Because the trigger doubles as the gripper control, grabbing
// is only allowed while robot tracking is disengaged — the teleop server
// broadcasts its engage toggle over the WebSocket (`{"type": "tracking"}`),
// covering grips, X/reset, and saving.

// Which draggable screen a layer belongs to: the overhead, a wrist cam, or
// the live robot model.
type GrabSlot = "overhead" | "left" | "right" | "robot"

const FEED_DISTANCE = 1 // metres from the anchor point to the screens
// Drop the feed slightly so its centre lands on the operator's natural gaze
// rather than sitting high in view.
const FEED_Y = -0.175
// Bottom-corner picture-in-picture wrist cams flanking the overhead.
const PIP_WIDTH = 0.5 // metres (height derives from aspect)
const PIP_X = 0.72 // horizontal offset of each corner PiP
const PIP_Y = -0.52 // vertical offset (lower corners)
// Overhead plane width in metres (height derives from aspect). Kept to ~2× the
// wrist PiP width so it reads as the primary feed without dominating the view.
const OVERHEAD_WIDTH = PIP_WIDTH * 2
// The live robot model: its floor below the overhead, between the wrist cams,
// a little in front of the screens, with its top just under the overhead.
const ROBOT_Y = -0.88
const ROBOT_DISTANCE = 0.9
// Per-screen resize limits, relative to each screen's default size.
const MIN_SCALE = 0.3
const MAX_SCALE = 4

// Scratch objects for the per-frame grab raycast (avoid allocations).
const _raycaster = new THREE.Raycaster()
const _rayMatrix = new THREE.Matrix4()
const _grabTarget = new THREE.Vector3()
const _dragDelta = new THREE.Vector3()
const _yawFwd = new THREE.Vector3()
const _yAxis = new THREE.Vector3(0, 1, 0)
const _robotPos = new THREE.Vector3()
const _robotYaw = new THREE.Quaternion()
// Per-hand controller ray (origin + forward), refreshed each frame so both the
// single-hand drag and the two-hand resize can read either hand's pointing ray.
const _handRay = {
  left: { origin: new THREE.Vector3(), dir: new THREE.Vector3(), valid: false },
  right: { origin: new THREE.Vector3(), dir: new THREE.Vector3(), valid: false },
}

function ImmersiveCameraFeed({
  wsRef,
  hostname,
  jointsRef,
  reanchorSeq,
  grabBlockedRef,
  onHeadVideo,
}: {
  wsRef: RefObject<WebSocket | null>
  hostname: string
  jointsRef: RefObject<AxolJointSample | null>
  // Bumped by a short press of B (see ControllerShortcuts): re-anchor every
  // screen to the current gaze.
  reanchorSeq: number
  // True while the map is open: the trigger points at the map then, so it
  // must not grab screens.
  grabBlockedRef: RefObject<boolean>
  // Hands the head camera's <video> to the scene's live view (null: none).
  onHeadVideo?: (head: HeadVideo | null) => void
}) {
  const { gl } = useThree()
  const session = useXR((s) => s.session)
  // Only negotiate video while the headset is presenting. `available` is null
  // until known, false when the server reports no video — used to decide
  // whether to keep showing the loading spinner.
  const { streams, available } = useAxolVideo(wsRef, session != null)

  const groupRef = useRef<THREE.Group>(null)
  // The three feed screens, one <XRLayer> mesh each: the overhead (stereo SBS
  // or mono) plus the two wrist PiPs (A = left wrist, B = right wrist).
  const overheadMeshRef = useRef<THREE.Mesh>(null)
  const dualAMeshRef = useRef<THREE.Mesh>(null)
  const dualBMeshRef = useRef<THREE.Mesh>(null)
  const robotGroupRef = useRef<THREE.Group>(null)
  const robotHitRef = useRef<THREE.Mesh>(null)
  const spinnerRef = useRef<THREE.Group>(null)
  const spinnerMeshRef = useRef<THREE.Mesh>(null)
  const videosRef = useRef<Record<string, HTMLVideoElement>>({})
  // Render-side mirror of videosRef: the set of camera <video>s drives which
  // <XRLayer>s are mounted, so it must live in state; the per-frame loop reads
  // the ref. The elements themselves are stable and shared between both.
  const [videos, setVideos] = useState<Record<string, HTMLVideoElement>>({})
  // Last known good aspect ratio per screen slot. During a brief stall
  // `videoWidth` can read 0, so we reuse the cached aspect instead of falling
  // back to 16:9 — otherwise the screen resizes for a frame.
  const aspectRef = useRef<Record<string, number>>({})
  // Cameras that have decoded at least one frame this session. Re-pointing a
  // <video> at a reconnected stream resets `videoWidth` to 0 until the new
  // metadata lands, but the compositor keeps showing the last frame — so a
  // once-live feed stays "live" for the spinner instead of flashing it.
  const everLiveRef = useRef<Set<string>>(new Set())
  // Whether the screen group has been world-anchored for this XR session.
  const anchoredRef = useRef(false)
  // Per-hand active grab (trigger held while pointing at a plane), if any.
  // When both hands hold the same slot we resize it instead of dragging.
  // `lastLocal` is the group-local point along the hand's ray (at the captured
  // hit distance) as of the previous frame; dragging moves the screen by the
  // frame-to-frame delta so the grab never snaps the screen onto the controller.
  const grabsRef = useRef<{
    left: { slot: GrabSlot; distance: number; lastLocal: THREE.Vector3 } | null
    right: { slot: GrabSlot; distance: number; lastLocal: THREE.Vector3 } | null
  }>({ left: null, right: null })
  // Active two-hand resize: the slot being scaled plus the hand separation and
  // screen scale captured when the second hand grabbed on.
  const resizeRef = useRef<{ slot: GrabSlot; startSep: number; startScale: number } | null>(null)
  // User-dragged position offsets, keyed by slot (group-local).
  const dragOffsetsRef = useRef<Record<string, THREE.Vector3>>({})
  // Per-slot size multipliers (default 1), driven by the two-hand resize.
  const scalesRef = useRef<Record<string, number>>({})
  // Per-hand trigger state last frame, for rising-edge grab detection.
  const triggerPrevRef = useRef({ left: false, right: false })
  // Whether robot tracking is engaged (the server owns this toggle and pushes
  // it over the WebSocket). Screen grabbing is blocked while engaged, since the
  // trigger drives the gripper then.
  const robotEngagedRef = useAxolTracking(wsRef)
  // Last re-anchor request handled.
  const reanchorSeenRef = useRef(reanchorSeq)
  // Seconds the feed has been continuously "connecting". Used to debounce the
  // connecting spinner so a transient reconnect blip (a single-frame spike
  // after we've already gone live) doesn't flash the arc over the feed.
  const connectingHeldRef = useRef(0)

  // Wrap each incoming MediaStream in a <video> the media layers sample from.
  //
  // We deliberately do NOT tear down a camera's <video> when its stream
  // momentarily disappears from `streams`. The compositor keeps presenting the
  // video's last decoded frame, so a brief WebRTC blip (a transient
  // `failed`/`closed`, a socket swap, or a re-offer — all of which clear
  // `streams` upstream) shows the frozen last frame instead of cutting to
  // passthrough. When the stream returns we just re-point the existing <video>
  // at the new MediaStream, so the layer keeps sampling the same element with
  // no flash. Videos are released on unmount / session end (below), or when a
  // renegotiation drops their camera for good.
  useEffect(() => {
    const store = videosRef.current
    let changed = false
    // A non-empty map is the current negotiation's full track set (an empty
    // one is a transient blip that keeps the frozen frames), so cameras it no
    // longer carries are gone for good — e.g. per-eye overhead tracks replaced
    // by a packed _sbs track. Drop them, or their dead <video>s would keep a
    // stale layer up and hold the "connecting" spinner on forever.
    if (Object.keys(streams).length > 0) {
      for (const name of Object.keys(store)) {
        if (name in streams) continue
        store[name].srcObject = null
        delete store[name]
        everLiveRef.current.delete(name)
        changed = true
      }
    }
    for (const [name, stream] of Object.entries(streams)) {
      let video = store[name]
      if (!video) {
        video = document.createElement("video")
        video.muted = true
        video.autoplay = true
        video.playsInline = true
        store[name] = video
        changed = true
      }
      if (video.srcObject !== stream) {
        video.srcObject = stream
        void video.play().catch(() => {})
      }
    }
    if (changed) setVideos({ ...store })
  }, [streams])

  // The head camera's <video> colors the scene's live view: the packed
  // side-by-side track (left half), else a mono or left-eye track.
  useEffect(() => {
    if (!onHeadVideo) return
    const sbs = videos["overhead_sbs"]
    const mono = videos["overhead"] ?? videos["overhead_left"]
    onHeadVideo(
      sbs ? { video: sbs, leftHalf: true } : mono ? { video: mono, leftHalf: false } : null
    )
  }, [videos, onHeadVideo])
  useEffect(() => () => onHeadVideo?.(null), [onHeadVideo])

  // Release the video elements when the feed unmounts.
  useEffect(() => {
    const videos = videosRef.current
    const everLive = everLiveRef.current
    return () => {
      for (const video of Object.values(videos)) video.srcObject = null
      aspectRef.current = {}
      everLive.clear()
    }
  }, [])

  // Fully release the cameras when the XR session ends. This component stays
  // mounted across sessions, and we intentionally keep the last frame through
  // *in-session* dropouts (see the `[streams]` effect), but a session end is a
  // clean teardown: without this, the sticky videos would survive and a later
  // re-entry would treat last session's frozen frames as live (hiding the
  // connecting spinner) until fresh tracks arrive.
  useEffect(() => {
    if (session) return
    const store = videosRef.current
    for (const name of Object.keys(store)) {
      store[name].srcObject = null
      delete store[name]
    }
    aspectRef.current = {}
    everLiveRef.current.clear()
    // eslint-disable-next-line react-hooks/set-state-in-effect -- reset the mirrored video set on session teardown
    setVideos({})
  }, [session])

  useFrame((_state, delta, frame) => {
    const group = groupRef.current
    const spinner = spinnerRef.current
    // The screen meshes mount/unmount with their streams (<XRLayer> below);
    // any of them may be absent this frame.
    const overheadMesh = overheadMeshRef.current
    const aMesh = dualAMeshRef.current
    const bMesh = dualBMeshRef.current
    if (!group || !spinner) return

    const presenting = gl.xr.isPresenting
    const cam = gl.xr.getCamera()
    const videos = videosRef.current

    // A camera is live once its <video> knows its size (metadata + first
    // frames decoded), and *stays* live through a stall or stream reconnect
    // (everLiveRef) even though re-pointing the <video> resets `videoWidth`
    // to 0 — the media layer keeps compositing the last decoded frame, which
    // is what stops the feed from flickering to passthrough and back.
    const liveVideo = (name: string) => {
      const v = videos[name]
      if (!v) return undefined
      if (v.videoWidth) everLiveRef.current.add(name)
      return v.videoWidth || everLiveRef.current.has(name) ? v : undefined
    }

    // World-anchor the screen group once per session: place it at the head
    // with a yaw-only orientation. After that the screens stay put like TVs —
    // the operator can look around freely. The loading spinner stays
    // head-locked so it's always seen.
    if (presenting && !anchoredRef.current) {
      anchoredRef.current = true
      grabsRef.current = { left: null, right: null }
      resizeRef.current = null
      dragOffsetsRef.current = {}
      scalesRef.current = {}
      group.position.copy(cam.position)
      _yawFwd.set(0, 0, -1).applyQuaternion(cam.quaternion)
      group.quaternion.setFromAxisAngle(_yAxis, Math.atan2(-_yawFwd.x, -_yawFwd.z))
      group.updateMatrixWorld(true)
    }
    if (!presenting) anchoredRef.current = false
    if (presenting) {
      spinner.position.copy(cam.position)
      spinner.quaternion.copy(cam.quaternion)
    }

    const xrSession = gl.xr.getSession()
    const sources = xrSession ? Array.from(xrSession.inputSources) : []

    // A short press of B (see ControllerShortcuts) re-anchors the screens to
    // the current gaze and clears every move + resize.
    if (reanchorSeenRef.current !== reanchorSeq) {
      reanchorSeenRef.current = reanchorSeq
      anchoredRef.current = false
      grabsRef.current = { left: null, right: null }
      resizeRef.current = null
      dragOffsetsRef.current = {}
      scalesRef.current = {}
    }

    // "Connecting cameras…" is a global indicator: show it while video is still
    // being negotiated (available === null), or while any camera that IS being
    // streamed hasn't produced its first frame yet. Hidden once every streamed
    // camera is live, and entirely when the server reports no video
    // (available === false — nothing is streaming).
    const streamed = Object.keys(videos)
    const anyLive = streamed.some((n) => !!liveVideo(n))
    const allLive = streamed.length > 0 && streamed.every((n) => !!liveVideo(n))
    const connecting = available === null || (available === true && !allLive)
    connectingHeldRef.current = connecting ? connectingHeldRef.current + delta : 0
    // Show the spinner immediately during the initial connect (nothing live
    // yet), but once we've had a live feed require the connecting state to
    // persist briefly. That way a momentary pipeline blip — which the frozen
    // last frame already covers — never flashes the arc near the top of the
    // frame, while a genuine sustained dropout still surfaces feedback.
    const spinnerVisible = presenting && connecting && (!anyLive || connectingHeldRef.current > 0.4)
    spinner.visible = spinnerVisible
    if (spinnerVisible && spinnerMeshRef.current) {
      spinnerMeshRef.current.rotation.z -= 0.12
    }

    // Aspect ratio of a feed's video, cached per screen slot. While a stream
    // (re)connects `videoWidth`/`videoHeight` read 0; reuse the last good
    // aspect so the screen keeps its size until the video resumes. Falls back
    // to 16:9 only before the first frame. An SBS video carries both eyes in
    // one double-width frame, so the *displayed* aspect halves its width.
    const aspectOf = (slot: string, v: HTMLVideoElement | undefined, sbs: boolean) => {
      if (v && v.videoWidth && v.videoHeight) {
        const a = v.videoWidth / (sbs ? 2 : 1) / v.videoHeight
        aspectRef.current[slot] = a
        return a
      }
      return aspectRef.current[slot] ?? 16 / 9
    }
    // Place a screen sized to a target width (height from the video aspect),
    // times the slot's user resize factor. The mesh scale is what sizes the
    // compositor quad (see XRLayer): scale.x/y = full width/height in metres.
    const fitWidth = (
      m: THREE.Mesh | null,
      v: HTMLVideoElement | undefined,
      sbs: boolean,
      slot: GrabSlot,
      width: number,
      x: number,
      y: number
    ) => {
      if (!m) return
      const aspect = aspectOf(slot, v, sbs)
      const w = width * (scalesRef.current[slot] ?? 1)
      m.scale.set(w, w / aspect, 1)
      m.position.set(x, y, -FEED_DISTANCE)
    }

    // Overhead in the centre, wrist cams as bottom-corner PiPs (left →
    // bottom-left, right → bottom-right). Screens mount/unmount with their
    // streams; here we only (re)size and place whichever exist.
    const sbs = !!videos["overhead_sbs"]
    const overheadVideo = videos["overhead_sbs"] ?? videos["overhead"] ?? videos["overhead_left"]
    fitWidth(overheadMesh, overheadVideo, sbs, "overhead", OVERHEAD_WIDTH, 0, FEED_Y)
    fitWidth(aMesh, videos["left_arm"], false, "left", PIP_WIDTH, -PIP_X, PIP_Y)
    fitWidth(bMesh, videos["right_arm"], false, "right", PIP_WIDTH, PIP_X, PIP_Y)
    const robotGroup = robotGroupRef.current
    const robotHit = robotGroup?.visible ? robotHitRef.current : null
    if (robotGroup) {
      robotGroup.position.set(0, ROBOT_Y, -ROBOT_DISTANCE)
      robotGroup.scale.setScalar(scalesRef.current["robot"] ?? 1)
    }

    // Refresh each hand's pointing ray (origin + forward) in world space, so
    // both the single-hand drag and the two-hand resize can read either hand.
    const refSpace = gl.xr.getReferenceSpace()
    const computeRay = (hand: "left" | "right") => {
      const r = _handRay[hand]
      r.valid = false
      const src = sources.find((s) => s.handedness === hand)
      if (!src || !frame || !refSpace || !src.targetRaySpace) return
      const pose = frame.getPose(src.targetRaySpace, refSpace)
      if (!pose) return
      _rayMatrix.fromArray(pose.transform.matrix)
      r.origin.setFromMatrixPosition(_rayMatrix)
      const e = _rayMatrix.elements
      r.dir.set(-e[8], -e[9], -e[10]).normalize() // ray forward = -Z
      r.valid = true
    }
    computeRay("left")
    computeRay("right")

    // Grab handling. Pointing at a screen and pressing the trigger grabs it at
    // the hit distance. One hand grabbing drags the screen along its ray; both
    // hands grabbing the *same* screen resize it by their separation. Disabled
    // while robot tracking is engaged — the trigger drives the gripper then, and
    // a grab would fight the teleop.
    const grabs = grabsRef.current
    const scaleOf = (slot: GrabSlot) => scalesRef.current[slot] ?? 1
    const grabBlocked = robotEngagedRef.current || grabBlockedRef.current
    if (grabBlocked) {
      grabs.left = null
      grabs.right = null
      resizeRef.current = null
    }
    for (const hand of ["left", "right"] as const) {
      const src = sources.find((s) => s.handedness === hand)
      const pressed = src?.gamepad?.buttons?.[0]?.pressed ?? false
      const wasPressed = triggerPrevRef.current[hand]
      triggerPrevRef.current[hand] = pressed
      if (grabBlocked) continue
      if (!pressed) {
        grabs[hand] = null
        continue
      }
      if (!wasPressed && !grabs[hand] && _handRay[hand].valid) {
        const candidates: [THREE.Mesh, GrabSlot][] = []
        if (overheadMesh) candidates.push([overheadMesh, "overhead"])
        if (aMesh) candidates.push([aMesh, "left"])
        if (bMesh) candidates.push([bMesh, "right"])
        if (robotHit) candidates.push([robotHit, "robot"])
        _raycaster.set(_handRay[hand].origin, _handRay[hand].dir)
        const hits = _raycaster.intersectObjects(
          candidates.map((c) => c[0]),
          false
        )
        const hit = hits[0]
        if (hit) {
          const slot = candidates.find((c) => c[0] === hit.object)?.[1]
          if (slot) {
            // Anchor the drag at the current controller ray point (group-local)
            // so dragging tracks relative motion instead of snapping the screen
            // centre to wherever the ray happens to hit.
            _grabTarget
              .copy(_handRay[hand].origin)
              .addScaledVector(_handRay[hand].dir, hit.distance)
            group.worldToLocal(_grabTarget)
            grabs[hand] = { slot, distance: hit.distance, lastLocal: _grabTarget.clone() }
          }
        }
      }
    }

    // Current group-local point along a hand's ray at its captured grab
    // distance. Returns the shared `_grabTarget` scratch — copy before reuse.
    const localRayPoint = (hand: "left" | "right", distance: number) => {
      const ray = _handRay[hand]
      _grabTarget.copy(ray.origin).addScaledVector(ray.dir, distance)
      return group.worldToLocal(_grabTarget)
    }

    // Two hands on the same screen → resize it by how far apart they are now
    // relative to when the second hand grabbed on. Otherwise each grabbing hand
    // drags its screen by how far the controller moved since last frame.
    //
    // Either way we refresh every held hand's `lastLocal` each frame, so that
    // transitioning between one and two hands (starting or ending a resize)
    // never replays a stale delta that would snap the screen onto a controller.
    if (
      grabs.left &&
      grabs.right &&
      grabs.left.slot === grabs.right.slot &&
      _handRay.left.valid &&
      _handRay.right.valid
    ) {
      const slot = grabs.left.slot
      const sep = _handRay.left.origin.distanceTo(_handRay.right.origin)
      const rz = resizeRef.current
      if (!rz || rz.slot !== slot) {
        resizeRef.current = { slot, startSep: sep, startScale: scaleOf(slot) }
      } else if (rz.startSep > 1e-3) {
        const next = rz.startScale * (sep / rz.startSep)
        scalesRef.current[slot] = Math.min(MAX_SCALE, Math.max(MIN_SCALE, next))
      }
      // Keep drag anchors current without moving the screen while resizing.
      grabs.left.lastLocal.copy(localRayPoint("left", grabs.left.distance))
      grabs.right.lastLocal.copy(localRayPoint("right", grabs.right.distance))
    } else {
      resizeRef.current = null
      for (const hand of ["left", "right"] as const) {
        const grab = grabs[hand]
        const ray = _handRay[hand]
        if (!grab || !ray.valid) continue
        const cur = localRayPoint(hand, grab.distance) // shared scratch
        _dragDelta.copy(cur).sub(grab.lastLocal)
        grab.lastLocal.copy(cur)
        const off = dragOffsetsRef.current[grab.slot] ?? new THREE.Vector3()
        dragOffsetsRef.current[grab.slot] = off.add(_dragDelta)
      }
    }

    // Apply any remembered drag offset, then turn each screen to face the
    // operator's head (a world-anchored panel viewed edge-on is useless).
    const orient = (m: THREE.Mesh | null, slot: GrabSlot) => {
      if (!m) return
      const off = dragOffsetsRef.current[slot]
      if (off) m.position.add(off)
      m.lookAt(cam.position)
    }
    orient(overheadMesh, "overhead")
    orient(aMesh, "left")
    orient(bMesh, "right")
    if (robotGroup) {
      const off = dragOffsetsRef.current["robot"]
      if (off) robotGroup.position.add(off)
      // Turn the model's back to the operator, wherever it was dragged, so
      // its left arm stays on their left.
      robotGroup.getWorldPosition(_robotPos)
      _robotYaw.setFromAxisAngle(
        _yAxis,
        Math.atan2(-(_robotPos.x - cam.position.x), -(_robotPos.z - cam.position.z))
      )
      robotGroup.quaternion.copy(group.quaternion).invert().multiply(_robotYaw)
    }
  })

  // The screens mount/unmount with their videos: hiding a compositor media
  // layer requires destroying it (a placeholder mesh's `visible` flag has no
  // effect on compositing), so each <XRLayer> exists exactly while its camera
  // has a (sticky) <video>.
  const sbsVideo = videos["overhead_sbs"]
  // Preference order: packed SBS (true stereo) > mono > legacy per-eye left
  // (an older robot streaming separate overhead_left/right tracks — shown
  // mono, since a media layer can't split across two videos).
  const overheadVideo = sbsVideo ?? videos["overhead"] ?? videos["overhead_left"]

  // On a session without compositor layers <XRLayer> falls back to a plain
  // video-textured mesh that ignores layout="stereo-left-right", which would
  // squeeze the full side-by-side frame into the panel. Render our own
  // fallback mesh instead, with the texture cropped to the left eye — mono,
  // like the legacy per-eye case (WebGL can't split one quad across lenses).
  const layersEnabled = useXRSessionFeatureEnabled("layers")
  const sbsFallback = session != null && !layersEnabled && sbsVideo != null
  const sbsFallbackTexture = useMemo(() => {
    if (!sbsFallback) return null
    const tex = new THREE.VideoTexture(sbsVideo)
    tex.colorSpace = THREE.SRGBColorSpace
    tex.repeat.set(0.5, 1)
    return tex
  }, [sbsFallback, sbsVideo])
  useEffect(() => () => sbsFallbackTexture?.dispose(), [sbsFallbackTexture])

  return (
    <>
      <group ref={groupRef}>
        <LiveRobot
          hostname={hostname}
          jointsRef={jointsRef}
          groupRef={robotGroupRef}
          hitRef={robotHitRef}
        />
        {/* Distinct renderOrders keep the compositing order deterministic
            where the PiPs overlap the overhead (higher composites on top; the
            WebGL projection layer with the HUD is always last, i.e. above). */}
        {session && overheadVideo && !sbsFallback && (
          <XRLayer
            ref={overheadMeshRef}
            src={overheadVideo}
            shape="quad"
            layout={sbsVideo ? "stereo-left-right" : "mono"}
            renderOrder={1}
            position={[0, FEED_Y, -FEED_DISTANCE]}
          />
        )}
        {sbsFallback && (
          <mesh ref={overheadMeshRef} renderOrder={1} position={[0, FEED_Y, -FEED_DISTANCE]}>
            <planeGeometry />
            <meshBasicMaterial map={sbsFallbackTexture} toneMapped={false} />
          </mesh>
        )}
        {session && videos["left_arm"] && (
          <XRLayer
            ref={dualAMeshRef}
            src={videos["left_arm"]}
            shape="quad"
            layout="mono"
            renderOrder={2}
            position={[-PIP_X, PIP_Y, -FEED_DISTANCE]}
          />
        )}
        {session && videos["right_arm"] && (
          <XRLayer
            ref={dualBMeshRef}
            src={videos["right_arm"]}
            shape="quad"
            layout="mono"
            renderOrder={3}
            position={[PIP_X, PIP_Y, -FEED_DISTANCE]}
          />
        )}
      </group>
      <group ref={spinnerRef} visible={false}>
        {/* Spinning arc (a torus with a gap) shown while the cameras connect. */}
        <mesh ref={spinnerMeshRef} position={[0, 0, -FEED_DISTANCE]} renderOrder={2}>
          <torusGeometry args={[0.11, 0.014, 16, 48, Math.PI * 1.5]} />
          <meshBasicMaterial color="#eff483" toneMapped={false} depthTest={false} />
        </mesh>
        <HudText
          position={[0, -0.22, -FEED_DISTANCE]}
          fontSize={0.045}
          fontWeight="bold"
          color="white"
          anchorX="center"
          anchorY="top"
          renderOrder={2}
          material-depthTest={false}
          {...hudBg}
        >
          Connecting cameras…
        </HudText>
      </group>
    </>
  )
}

const hudBg = { backgroundColor: "#000000", backgroundOpacity: 0.5, padding: 0.006 } as object

/** Plays the server's haptics on the controllers (see useAxolHaptics). */
function ControllerHaptics({ wsRef }: { wsRef: RefObject<WebSocket | null> }) {
  useAxolHaptics(wsRef)
  return null
}

function XRHud({ children }: { children: ReactNode }) {
  const session = useXR((s) => s.session)
  const groupRef = useRef<THREE.Group>(null)

  useFrame(({ gl }) => {
    if (!groupRef.current) return
    groupRef.current.visible = gl.xr.isPresenting
    if (!gl.xr.isPresenting) return
    const activeCam = gl.xr.getCamera()
    groupRef.current.position.copy(activeCam.position)
    groupRef.current.quaternion.copy(activeCam.quaternion)
  })

  if (!session) return null

  return (
    <group ref={groupRef} visible={false}>
      {children}
    </group>
  )
}

function ExitButton() {
  const [hovered, setHovered] = useState(false)

  return (
    <HudText
      position={[-0.2, 0.1, -0.5]}
      fontSize={0.02}
      fontWeight="bold"
      color={hovered ? "yellow" : "white"}
      anchorX="left"
      anchorY="top"
      renderOrder={999}
      material-depthTest={false}
      {...hudBg}
      onPointerOver={() => setHovered(true)}
      onPointerOut={() => setHovered(false)}
      onClick={() => store.getState().session?.end()}
    >
      Exit
    </HudText>
  )
}

const STATUS_DISPLAY: Partial<Record<AxolState | "pending", { color: string; label: string }>> = {
  pending: { color: "yellow", label: "• Starting…" },
  [AxolState.Error]: { color: "#f87171", label: "• Error" },
  [AxolState.Recording]: { color: "red", label: "• Recording" },
  [AxolState.Saving]: { color: "orange", label: "• Saving…" },
  [AxolState.DataCollection]: { color: "blue", label: "• Data collection" },
}

function StateDisplay({
  state,
  isRecordingPending,
  viewOnly,
}: {
  state: AxolState
  isRecordingPending: boolean
  viewOnly: boolean
}) {
  const displayState: AxolState | "pending" = isRecordingPending ? "pending" : state
  const { color, label: stateLabel } = STATUS_DISPLAY[displayState] ?? {
    color: "white",
    label: "• Teleop",
  }
  const label = viewOnly ? `${stateLabel} • View only` : stateLabel

  return (
    <HudText
      position={[0.2, 0.1, -0.5]}
      fontSize={0.02}
      fontWeight="bold"
      color={color}
      anchorX="right"
      anchorY="top"
      renderOrder={999}
      material-depthTest={false}
      {...hudBg}
    >
      {label}
    </HudText>
  )
}

// Current episode number, shown top-right under the recording status and the
// tools row during data collection. Null (plain teleop, or before the server
// announces one) renders nothing.
function EpisodeDisplay({ episode }: { episode: number | null }) {
  if (episode === null) return null

  return (
    <HudText
      position={[0.2, 0.05, -0.5]}
      fontSize={0.016}
      fontWeight="bold"
      color="white"
      anchorX="right"
      anchorY="top"
      renderOrder={999}
      material-depthTest={false}
      {...hudBg}
    >
      {`Episode ${episode}`}
    </HudText>
  )
}

// Vertical position of the tools row: the second HUD line, just under the
// Exit / ? / status line (top edge 0.1) and still above the overhead feed's
// top edge (~+6° up, i.e. y ≈ 0.053 at this 0.5 m HUD distance), so the tools
// sit in the same peripheral band as the rest of the HUD and never cover the
// camera view.
const TOOLS_ROW_Y = 0.078

// One clickable entry of the tools row (see ToolsRow).
function HudButton({
  x,
  y = TOOLS_ROW_Y,
  label,
  active,
  accent,
  onClick,
}: {
  x: number
  y?: number
  label: string
  active?: boolean
  /** Attention colour (e.g. the "aligned" cue) when not hovered. */
  accent?: string
  onClick: () => void
}) {
  const [hovered, setHovered] = useState(false)
  return (
    <HudText
      position={[x, y, -0.5]}
      fontSize={0.016}
      fontWeight="bold"
      color={hovered ? "yellow" : (accent ?? (active ? "#4ade80" : "white"))}
      anchorX="center"
      anchorY="top"
      renderOrder={999}
      material-depthTest={false}
      {...hudBg}
      onPointerOver={() => setHovered(true)}
      onPointerOut={() => setHovered(false)}
      onClick={onClick}
    >
      {label}
    </HudText>
  )
}

// Mirrors the worker's pair geometry (from the ~20 Hz joints push) into React
// state — the "grippers aligned" flag, the grasp ("flush" / "straight") and
// the clamp force (whole newtons) and the squeeze trim (whole degrees) —
// changing only on edges so the HUD doesn't re-render per frame. Aligned is
// false, the grasp "" and the squeeze and trim 0 until the server reports
// the pair geometry.
function usePairStatus(jointsRef: RefObject<AxolJointSample | null>): {
  aligned: boolean
  grasp: string
  squeeze: number
  trim: number
} {
  const [aligned, setAligned] = useState(false)
  const [grasp, setGrasp] = useState("")
  const [squeeze, setSqueeze] = useState(0)
  const [trim, setTrim] = useState(0)
  useFrame(() => {
    const pair = jointsRef.current?.pair
    const nextAligned = pair?.aligned ?? false
    if (nextAligned !== aligned) setAligned(nextAligned)
    const nextGrasp = pair?.grasp ?? ""
    if (nextGrasp !== grasp) setGrasp(nextGrasp)
    const nextSqueeze = Math.round(pair?.squeeze ?? 0)
    if (nextSqueeze !== squeeze) setSqueeze(nextSqueeze)
    const nextTrim = Math.round(pair?.trim ?? 0)
    if (nextTrim !== trim) setTrim(nextTrim)
  })
  return { aligned, grasp, squeeze, trim }
}

// Tools row (second HUD line, under Exit / ? / status): the two most-used
// live settings (box mode, re-engage ramp) as one-click toggles and the
// entry to the full settings panel.
// Server-mirrored settings are hidden until the server announces them (an
// older server has no live settings).
function ToolsRow({
  settings,
  onSet,
  aligned,
  grasp,
  squeeze,
  trim,
  onOpenSettings,
  mapAvailable,
  mapOpen,
  onToggleMap,
}: {
  settings: AxolSettings | null
  onSet: (key: string, value: boolean | number | string) => void
  // The map button shows only with a lidar and a saved map.
  mapAvailable: boolean
  mapOpen: boolean
  onToggleMap: () => void
  aligned: boolean
  // Pair grasp ("flush" / "straight"); shown on the Box button while box
  // mode is on so the stick-click toggle has a readout.
  grasp: string
  // Clamp force (N per arm) the pair is pressing with; shown next to the
  // grasp while pressing so the width jog has a force readout.
  squeeze: number
  // Extra inward yaw (whole degrees) the squeeze trim has added so the blade
  // tips press as hard as the roots; shown with the force while nonzero.
  trim: number
  onOpenSettings: () => void
}) {
  // The server only offers box mode with the parcel gripper.
  const boxMode =
    settings && "box_mode" in settings.values ? settings.values.box_mode === true : null
  const reengage = settings ? String(settings.values.reengage ?? "") : null
  const boxDetail = [grasp, squeeze > 0 ? `${squeeze} N` : "", trim !== 0 ? `${trim}° in` : ""]
    .filter(Boolean)
    .join(", ")
  const boxLabel = boxMode
    ? `Box: ON${boxDetail ? ` (${boxDetail})` : ""}`
    : aligned
      ? "Box: OFF (aligned)"
      : "Box: OFF"
  return (
    <>
      {boxMode !== null && (
        <HudButton
          x={-0.16}
          label={boxLabel}
          active={boxMode}
          accent={!boxMode && aligned ? "#38bdf8" : undefined}
          // "toggle" flips server-side, so a stale local copy can't send the
          // wrong value (same as the both-sticks gesture).
          onClick={() => onSet("box_mode", "toggle")}
        />
      )}
      {reengage !== null && reengage !== "" && (
        <HudButton
          x={-0.035}
          label={reengage === "ramp" ? "Ramp: ON" : "Ramp: OFF"}
          active={reengage === "ramp"}
          onClick={() => onSet("reengage", reengage === "ramp" ? "clutch" : "ramp")}
        />
      )}
      {/* Headset settings (Scene, Controllers only) always exist, so the
          panel opens even on a server without live settings. */}
      <HudButton x={0.07} label="Settings" onClick={onOpenSettings} />
      {mapAvailable && <HudButton x={0.155} label="Map" active={mapOpen} onClick={onToggleMap} />}
    </>
  )
}

// Generic live-settings panel, rendered from the server's schema: one row per
// setting with its label, current value, and [-] / [+] steppers (a boolean
// toggles and a select cycles on either). Values are the server's — a click
// sends a `set` and the row updates when the server echoes the change.
// The headset's own settings (Scene, Controllers only) follow as more rows;
// they change at once and are not sent to the server.
type SettingsRow = {
  def: AxolSettingDef
  value: boolean | number | string | undefined
  onStep: (direction: 1 | -1) => void
}

function SettingsPanel({ rows, onDismiss }: { rows: SettingsRow[]; onDismiss: () => void }) {
  const rowH = 0.02
  const W = 0.34
  const H = 0.03 + rows.length * rowH
  const top = 0.06
  return (
    <group position={[0, top, -0.5]}>
      {/* Dismiss plane behind everything */}
      <mesh position={[0, 0, -0.002]} renderOrder={996} onClick={onDismiss}>
        <planeGeometry args={[2, 2]} />
        <meshBasicMaterial transparent opacity={0} depthTest={false} side={THREE.DoubleSide} />
      </mesh>
      <mesh position={[0, -H / 2, -0.001]} renderOrder={998} onClick={(e) => e.stopPropagation()}>
        <planeGeometry args={[W, H]} />
        <meshBasicMaterial
          color="black"
          transparent
          opacity={0.97}
          depthTest={false}
          side={THREE.DoubleSide}
        />
      </mesh>
      <HudText
        position={[0, -0.004, 0]}
        fontSize={0.013}
        color="white"
        fontWeight="bold"
        anchorX="center"
        anchorY="top"
        renderOrder={1000}
        material-depthTest={false}
      >
        SESSION SETTINGS
      </HudText>
      {rows.map(({ def, value, onStep: step }, i) => {
        const y = -0.024 - i * rowH
        const onStep = (_def: AxolSettingDef, direction: 1 | -1) => step(direction)
        const shown = formatSettingValue(def, value)
        return (
          <group key={def.key}>
            <HudText
              position={[-W / 2 + 0.012, y, 0]}
              fontSize={0.012}
              color="white"
              anchorX="left"
              anchorY="top"
              renderOrder={1000}
              material-depthTest={false}
            >
              {def.label}
            </HudText>
            <SettingsStepper
              x={0.045}
              y={y}
              label="-"
              disabled={nextSettingValue(def, value, -1) === undefined}
              onClick={() => onStep(def, -1)}
            />
            <HudText
              position={[0.095, y, 0]}
              fontSize={0.012}
              fontWeight="bold"
              color={def.type === "boolean" ? (value ? "#4ade80" : "white") : "#e5e7eb"}
              anchorX="center"
              anchorY="top"
              renderOrder={1000}
              material-depthTest={false}
              onClick={() => onStep(def, 1)}
            >
              {shown}
            </HudText>
            <SettingsStepper
              x={0.145}
              y={y}
              label="+"
              disabled={nextSettingValue(def, value, 1) === undefined}
              onClick={() => onStep(def, 1)}
            />
          </group>
        )
      })}
    </group>
  )
}

function SettingsStepper({
  x,
  y,
  label,
  disabled = false,
  onClick,
}: {
  x: number
  y: number
  label: string
  // At the end of a number's range: dimmed and inert, like the panel's.
  disabled?: boolean
  onClick: () => void
}) {
  const [hovered, setHovered] = useState(false)
  return (
    <HudText
      position={[x, y, 0]}
      fontSize={0.014}
      fontWeight="bold"
      color={disabled ? "#4b5563" : hovered ? "yellow" : "#9ca3af"}
      anchorX="center"
      anchorY="top"
      renderOrder={1000}
      material-depthTest={false}
      onPointerOver={() => setHovered(true)}
      onPointerOut={() => setHovered(false)}
      onClick={disabled ? undefined : onClick}
    >
      {`[${label}]`}
    </HudText>
  )
}

// The tools row plus the settings panel it opens; a component of its own so
// the per-frame "aligned" mirror (useFrame) lives inside the Canvas.
function HudTools({
  settings,
  onSet,
  jointsRef,
  settingsOpen,
  onOpenSettings,
  onCloseSettings,
  onStep,
  headsetRows,
  mapAvailable,
  mapOpen,
  onToggleMap,
}: {
  settings: AxolSettings | null
  onSet: (key: string, value: boolean | number | string) => void
  jointsRef: RefObject<AxolJointSample | null>
  settingsOpen: boolean
  onOpenSettings: () => void
  onCloseSettings: () => void
  onStep: (def: AxolSettingDef, direction: 1 | -1) => void
  headsetRows: SettingsRow[]
  mapAvailable: boolean
  mapOpen: boolean
  onToggleMap: () => void
}) {
  const { aligned, grasp, squeeze, trim } = usePairStatus(jointsRef)
  const rows: SettingsRow[] = [
    ...(settings?.schema ?? []).map((def) => ({
      def,
      value: settings?.values[def.key],
      onStep: (direction: 1 | -1) => onStep(def, direction),
    })),
    ...headsetRows,
  ]
  return (
    <>
      <ToolsRow
        settings={settings}
        onSet={onSet}
        aligned={aligned}
        grasp={grasp}
        squeeze={squeeze}
        trim={trim}
        onOpenSettings={onOpenSettings}
        mapAvailable={mapAvailable}
        mapOpen={mapOpen}
        onToggleMap={onToggleMap}
      />
      {settingsOpen && <SettingsPanel rows={rows} onDismiss={onCloseSettings} />}
    </>
  )
}

// Headset-only settings, shown under the server's in the settings panel.
const HEADSET_SETTING_DEFS: Record<
  "scene" | "scene_detail" | "live_view" | "controllers_only",
  AxolSettingDef
> = {
  scene: {
    key: "scene",
    label: "Scene",
    type: "boolean",
    help: "Show the map and the 3D scene around you.",
    options: [],
    min: null,
    max: null,
    step: null,
    unit: "",
  },
  scene_detail: {
    key: "scene_detail",
    label: "Scene detail",
    type: "select",
    help: "Lower detail keeps the headset smooth.",
    options: ["Low", "Normal", "High"],
    min: null,
    max: null,
    step: null,
    unit: "",
  },
  live_view: {
    key: "live_view",
    label: "Live view",
    type: "boolean",
    help: "Show what the head camera sees now, in full detail.",
    options: [],
    min: null,
    max: null,
    step: null,
    unit: "",
  },
  controllers_only: {
    key: "controllers_only",
    label: "Controllers only",
    type: "boolean",
    help: "Keep sending the controllers but hide the cameras and the scene.",
    options: [],
    min: null,
    max: null,
    step: null,
    unit: "",
  },
}

const HEADSET_SETTINGS_STORAGE = "axolVrScene"

interface HeadsetScene {
  scene: boolean
  detail: SceneDetail
  /** Draw the live view over the scene. */
  live: boolean
}

function loadHeadsetScene(): HeadsetScene {
  try {
    const raw = JSON.parse(localStorage.getItem(HEADSET_SETTINGS_STORAGE) ?? "{}") as {
      scene?: unknown
      detail?: unknown
      live?: unknown
    }
    const detail =
      raw.detail === "low" || raw.detail === "high" || raw.detail === "normal"
        ? raw.detail
        : "normal"
    return { scene: raw.scene !== false, detail, live: raw.live !== false }
  } catch {
    return { scene: true, detail: "normal", live: true }
  }
}

function saveHeadsetScene(value: HeadsetScene) {
  try {
    localStorage.setItem(HEADSET_SETTINGS_STORAGE, JSON.stringify(value))
  } catch {
    // Storage blocked: the setting lasts for this page only.
  }
}

const DETAIL_LABEL: Record<SceneDetail, string> = { low: "Low", normal: "Normal", high: "High" }

/**
 * Reads B and X for the headset's own shortcuts: a short press of B resets
 * the screens (and closes the map when it's open), holding B opens or closes
 * the map, and X stops the robot while the map is open.
 */
function ControllerShortcuts({
  onShortB,
  onLongB,
  onX,
}: {
  onShortB: () => void
  onLongB: () => void
  onX: () => void
}) {
  const { gl } = useThree()
  const holdRef = useRef<HoldState>({ downAt: null, fired: false })
  const prevXRef = useRef(false)
  useFrame(() => {
    const session = gl.xr.getSession()
    if (!session) {
      holdRef.current = { downAt: null, fired: false }
      prevXRef.current = false
      return
    }
    const sources = Array.from(session.inputSources)
    const right = sources.find((s) => s.handedness === "right")
    const left = sources.find((s) => s.handedness === "left")
    const b = right?.gamepad?.buttons?.[5]?.pressed ?? false
    const press = stepHold(holdRef.current, b, performance.now())
    if (press === "short") onShortB()
    else if (press === "long") onLongB()
    const x = left?.gamepad?.buttons?.[4]?.pressed ?? false
    if (x && !prevXRef.current) onX()
    prevXRef.current = x
  })
  return null
}

/** "Press both grips to move the arms." for a few seconds after the map closes. */
function ReengageHint({ until }: { until: number | null }) {
  const [visible, setVisible] = useState(false)
  useFrame(() => {
    const next = until !== null && Date.now() < until
    if (next !== visible) setVisible(next)
  })
  if (!visible) return null
  return (
    <HudText
      position={[0, -0.06, -0.5]}
      fontSize={0.018}
      fontWeight="bold"
      color="#eff483"
      anchorX="center"
      anchorY="middle"
      renderOrder={999}
      material-depthTest={false}
      {...hudBg}
    >
      Press both grips to move the arms.
    </HudText>
  )
}

function HelpPanel({
  onDismiss,
  mode,
  boxMode,
  boxAvailable,
  rampAvailable,
  settingsAvailable,
  poseSourceKind,
  mapAvailable,
}: {
  onDismiss: () => void
  mode: AxolMode | null
  boxMode: boolean
  boxAvailable: boolean
  // The tools-row buttons exist only once the server announces its settings.
  rampAvailable: boolean
  settingsAvailable: boolean
  poseSourceKind: AxolPoseSourceKind
  mapAvailable: boolean
}) {
  const W = 0.44
  const col = 0.11
  const viewOnly = poseSourceKind === "tracker"
  // Recording only exists in data collection; teleop drops the [A] hint.
  const rightRowList = [
    ...(mode === "teleop" || viewOnly ? [] : ["[A]  Start / stop recording"]),
    "[Trigger]  Move screen",
    "[2× Trigger]  Resize screen",
    "[B]  Reset screens",
    ...(mapAvailable ? ["[Hold B]  Open map"] : []),
    ...(viewOnly
      ? []
      : boxMode
        ? [
            "[Grip]  Lead / freeze both arms",
            "[Stick up/down]  Width",
            "[Stick tap]  Flush / straight",
            "[Stick hold]  Raise lift",
          ]
        : ["[Grip]  Engage / freeze arm", ...(boxAvailable ? ["[Both clicks]  Box mode"] : [])]),
  ]
  const leftRowList = [
    "[Y]  Exit VR",
    ...(viewOnly
      ? ["[Tracker]  Controls robot"]
      : [
          "[X]  Reset pose",
          ...(mapAvailable ? ["[X]  Stop the robot (map open)"] : []),
          ...(boxMode
            ? [
                "[Grip]  Lead / freeze both arms",
                "[Stick tap]  Flush / straight",
                "[Stick hold]  Lower lift",
                "[Both clicks]  Box mode",
              ]
            : [
                "[Grip]  Engage / freeze arm",
                ...(rampAvailable ? ["[Ramp]  Arm comes to hand"] : []),
                ...(settingsAvailable ? ["[Settings]  Session settings"] : []),
              ]),
        ]),
  ]
  const rightRows = rightRowList.join("\n")
  const leftRows = leftRowList.join("\n")
  // Sized to the longer column (rows are 1.6 x 0.013 m apart).
  const H = 0.04 + Math.max(rightRowList.length, leftRowList.length) * 0.0208

  return (
    <group position={[0, -0.038, 0]}>
      {/* Large dismiss plane behind everything */}
      <mesh position={[0, 0, -0.002]} renderOrder={996} onClick={onDismiss}>
        <planeGeometry args={[2, 2]} />
        <meshBasicMaterial transparent opacity={0} depthTest={false} side={THREE.DoubleSide} />
      </mesh>
      {/* Panel background */}
      <mesh position={[0, -H / 2, -0.001]} renderOrder={998} onClick={(e) => e.stopPropagation()}>
        <planeGeometry args={[W, H]} />
        <meshBasicMaterial
          color="black"
          transparent
          opacity={0.97}
          depthTest={false}
          side={THREE.DoubleSide}
        />
      </mesh>
      {/* Vertical divider */}
      <mesh position={[0, -H / 2, 0]} renderOrder={999}>
        <planeGeometry args={[0.002, H]} />
        <meshBasicMaterial color="white" depthTest={false} side={THREE.DoubleSide} />
      </mesh>
      {/* LEFT header */}
      <HudText
        position={[-col, -0.004, 0]}
        fontSize={0.013}
        color="white"
        fontWeight="bold"
        anchorX="center"
        anchorY="top"
        renderOrder={1000}
        material-depthTest={false}
      >
        LEFT
      </HudText>
      {/* RIGHT header */}
      <HudText
        position={[col, -0.004, 0]}
        fontSize={0.013}
        color="white"
        fontWeight="bold"
        anchorX="center"
        anchorY="top"
        renderOrder={1000}
        material-depthTest={false}
      >
        RIGHT
      </HudText>
      {/* Left buttons */}
      <HudText
        position={[-col, -0.022, 0]}
        fontSize={0.013}
        color="white"
        anchorX="center"
        anchorY="top"
        renderOrder={1000}
        material-depthTest={false}
        lineHeight={1.6}
      >
        {leftRows}
      </HudText>
      {/* Right buttons */}
      <HudText
        position={[col, -0.022, 0]}
        fontSize={0.013}
        color="white"
        anchorX="center"
        anchorY="top"
        renderOrder={1000}
        material-depthTest={false}
        lineHeight={1.6}
      >
        {rightRows}
      </HudText>
    </group>
  )
}

function HelpIcon({
  mode,
  boxMode,
  boxAvailable,
  rampAvailable,
  settingsAvailable,
  poseSourceKind,
  mapAvailable,
}: {
  mode: AxolMode | null
  boxMode: boolean
  boxAvailable: boolean
  rampAvailable: boolean
  settingsAvailable: boolean
  poseSourceKind: AxolPoseSourceKind
  mapAvailable: boolean
}) {
  const [open, setOpen] = useState(false)

  return (
    <group position={[0, 0.1, -0.5]}>
      <HudText
        fontSize={0.02}
        fontWeight="bold"
        color={open ? "yellow" : "white"}
        anchorX="center"
        anchorY="top"
        renderOrder={999}
        material-depthTest={false}
        {...hudBg}
        onClick={() => setOpen((v) => !v)}
      >
        ?
      </HudText>
      {open && (
        <HelpPanel
          onDismiss={() => setOpen(false)}
          mode={mode}
          boxMode={boxMode}
          boxAvailable={boxAvailable}
          rampAvailable={rampAvailable}
          settingsAvailable={settingsAvailable}
          poseSourceKind={poseSourceKind}
          mapAvailable={mapAvailable}
        />
      )}
    </group>
  )
}

function CountdownDisplay({ recordingPendingAt }: { recordingPendingAt: number | null }) {
  const [count, setCount] = useState(3)
  const prevCountRef = useRef(3)

  useFrame(() => {
    if (recordingPendingAt === null) return
    const remaining = Math.ceil((3000 - (Date.now() - recordingPendingAt)) / 1000)
    const clamped = Math.max(1, Math.min(3, remaining))
    if (clamped !== prevCountRef.current) {
      prevCountRef.current = clamped
      setCount(clamped)
    }
  })

  if (recordingPendingAt === null) return null

  return (
    <HudText
      position={[0, 0, -0.5]}
      fontSize={0.1}
      fontWeight="bold"
      color="white"
      anchorX="center"
      anchorY="middle"
      renderOrder={999}
      material-depthTest={false}
    >
      {String(count)}
    </HudText>
  )
}

const CONFIRM_DISPLAY: Record<
  ConfirmAction,
  { title: string; confirm: string; cancel: string; color: string }
> = {
  save: { title: "Save episode?", confirm: "[A] Save", cancel: "[X] Cancel", color: "#4ade80" },
  discard: {
    title: "Discard episode?",
    confirm: "[X] Discard",
    cancel: "[A] Cancel",
    color: "#f87171",
  },
}

// Popup shown when a recording stop is awaiting confirmation. Pressing the same
// physical button that armed it commits; the other cancels (see AxolVRClient).
function ConfirmDisplay({ action }: { action: ConfirmAction | null }) {
  if (action === null) return null
  const { title, confirm, cancel, color } = CONFIRM_DISPLAY[action]
  const W = 0.32
  const H = 0.14

  return (
    <group position={[0, -0.02, -0.5]}>
      {/* Panel background */}
      <mesh position={[0, 0, -0.001]} renderOrder={998}>
        <planeGeometry args={[W, H]} />
        <meshBasicMaterial
          color="black"
          transparent
          opacity={0.92}
          depthTest={false}
          side={THREE.DoubleSide}
        />
      </mesh>
      <HudText
        position={[0, H / 2 - 0.028, 0]}
        fontSize={0.024}
        fontWeight="bold"
        color={color}
        anchorX="center"
        anchorY="middle"
        renderOrder={1000}
        material-depthTest={false}
      >
        {title}
      </HudText>
      <HudText
        position={[0, -H / 2 + 0.032, 0]}
        fontSize={0.016}
        color="white"
        anchorX="center"
        anchorY="middle"
        renderOrder={1000}
        material-depthTest={false}
        lineHeight={1.6}
      >
        {`${confirm}\n${cancel}`}
      </HudText>
    </group>
  )
}

// One controller's button legend. The rows share a key column (so the
// labels line up whatever the longest key is) and the label column wraps —
// the card is narrow, and some keys ("Both stick clicks") are wide.
function ControlHints({ title, rows }: { title: string; rows: [string, string][] }) {
  return (
    <div className="rounded-lg border border-white/10 bg-white/[0.02] p-3">
      <div className="mb-1.5 font-mono text-[0.65rem] tracking-widest text-white/40 uppercase">
        {title}
      </div>
      <div className="grid grid-cols-[auto_minmax(0,1fr)] items-center gap-x-2.5 gap-y-1">
        {rows.map(([key, label]) => (
          <Fragment key={key}>
            <kbd className="flex h-5 min-w-5 items-center justify-center justify-self-start rounded border border-white/15 bg-white/[0.06] px-1.5 font-mono text-[0.65rem] whitespace-nowrap text-white/70">
              {key}
            </kbd>
            <span className="leading-snug text-white/60">{label}</span>
          </Fragment>
        ))}
      </div>
    </div>
  )
}

function ConnectionStatus({ status }: { status: AxolConnectionStatus }) {
  const meta =
    status === AxolConnectionStatus.Open
      ? { dot: "bg-emerald-400", ring: "bg-emerald-400/40", label: "Connected" }
      : status === AxolConnectionStatus.Connecting
        ? { dot: "bg-amber-400", ring: "bg-amber-400/40", label: "Connecting…" }
        : status === AxolConnectionStatus.Failed
          ? { dot: "bg-red-400", ring: "bg-red-400/40", label: "Connection failed" }
          : { dot: "bg-white/40", ring: "bg-white/10", label: "Not connected" }

  return (
    <div className="flex items-center justify-center gap-2 text-sm text-white/60">
      <span className="relative flex size-2.5">
        {status === AxolConnectionStatus.Connecting && (
          <span
            className={cn(
              "absolute inline-flex h-full w-full animate-ping rounded-full",
              meta.ring
            )}
          />
        )}
        <span className={cn("relative inline-flex size-2.5 rounded-full", meta.dot)} />
      </span>
      {meta.label}
    </div>
  )
}

export default function App() {
  // Zero-touch bootstrap (axol mantis.session): ?host= pre-fills the server and
  // ?autoconnect=1 connects without a click — the headset browser is launched
  // at this URL over adb, so the only remaining human steps are wearing the
  // headset and the browser-mandated trigger pull to enter AR.
  const bootParams = useMemo(
    () => (typeof window === "undefined" ? null : new URLSearchParams(window.location.search)),
    []
  )
  const [hostname, setHostname] = useState(
    () => bootParams?.get("host") ?? localStorage.getItem("wsHostname") ?? ""
  )
  const [usbPoses, setUsbPoses] = useState(() => localStorage.getItem("usbPoses") === "1")
  const [vrState, setVrState] = useState<AxolState>(AxolState.Teleop)
  const [recordingPendingAt, setRecordingPendingAt] = useState<number | null>(null)
  // Which episode action (save/discard) the in-headset confirmation popup is
  // gating; null when no confirmation is pending.
  const [pendingConfirm, setPendingConfirm] = useState<ConfirmAction | null>(null)
  // Operating mode the server locked us to (null until it announces one on
  // connect). Drives which HUD/hint controls are shown.
  const [vrMode, setVrMode] = useState<AxolMode | null>(null)
  // Controller space is independent of the HUD mode. It defaults to the
  // legacy-safe relative mapping until the host's replayable announcement.
  const [poseMode, setPoseMode] = useState<AxolPoseMode>("relative")
  const [poseSourceKind, setPoseSourceKind] = useState<AxolPoseSourceKind>(null)
  // Current 1-based episode number during data collection (null until the
  // server announces one; stays null in plain teleop).
  const [episode, setEpisode] = useState<number | null>(null)
  // In-headset live-settings panel.
  const [settingsOpen, setSettingsOpen] = useState(false)
  const { status, connect, disconnect, wsRef } = useAxolVRClient(hostname)
  const jointsRef = useAxolJoints(wsRef, status === AxolConnectionStatus.Open)
  // Live session settings (box mode, re-engage, grip force, …) mirrored from
  // the server: null until it announces them on connect. Every control here
  // sends a `set` and shows the server's echoed value.
  const {
    settings,
    setSetting,
    step: stepSetting,
  } = useAxolSettings(wsRef, status === AxolConnectionStatus.Open)
  const boxMode = settings?.values.box_mode === true
  // Offered by the server only with the parcel gripper.
  const boxAvailable = settings != null && "box_mode" in settings.values
  const reengage = settings ? String(settings.values.reengage ?? "") : null
  const [xrError, setXrError] = useState<string | null>(null)

  // Headset-only settings: the 3D scene and its detail (remembered), and
  // Controllers only (this session only), which keeps poses streaming but
  // closes the camera feeds, the scene and the map for a headset on a stand.
  const [sceneSettings, setSceneSettings] = useState(loadHeadsetScene)
  const [controllersOnly, setControllersOnly] = useState(false)
  // The head camera's <video> from the camera feeds, for the live view.
  const headVideoRef = useRef<HeadVideo | null>(null)
  const setHeadVideo = useCallback((head: HeadVideo | null) => {
    headVideoRef.current = head
  }, [])
  const viewRef = useRef<AxolViewMode>("full")
  useEffect(() => {
    viewRef.current = controllersOnly ? "controllers" : "full"
  }, [controllersOnly])
  const presenting = useSyncExternalStore(
    store.subscribe,
    () => store.getState().session != null,
    () => false
  )
  const fullView = presenting && !controllersOnly

  // Scene and lidar sockets, offered by the host's `scene` announce. A host
  // without one (older, or no lidar and no depth cameras) leaves them closed.
  const announce = useSceneAnnounce(wsRef, status === AxolConnectionStatus.Open)
  const side = useVrSideSockets({
    hostname,
    scenePath: fullView && sceneSettings.scene ? (announce?.scene ?? null) : null,
    lidarPath:
      fullView && (sceneSettings.scene || announce?.nav) ? (announce?.lidar ?? null) : null,
  })
  // The map needs a lidar on a saved map with navigation, and no recording
  // in progress (the map pauses the pose stream).
  const recordingBusy =
    recordingPendingAt !== null || vrState === AxolState.Recording || vrState === AxolState.Saving
  const mapAvailable =
    fullView &&
    announce?.nav === true &&
    side.mapStatus?.source != null &&
    side.mapStatus.nav != null &&
    poseSourceKind !== "tracker" &&
    !recordingBusy
  const vrMap = useVrMap(side.sendNav, side.navReplies, mapAvailable)
  const [reanchorSeq, setReanchorSeq] = useState(0)
  const handleShortB = useCallback(() => {
    if (vrMap.openRef.current) vrMap.setOpen(false)
    else setReanchorSeq((n) => n + 1)
  }, [vrMap])
  const handleLongB = useCallback(() => {
    if (mapAvailable || vrMap.openRef.current) vrMap.toggle()
    else setReanchorSeq((n) => n + 1)
  }, [mapAvailable, vrMap])
  const handleX = useCallback(() => {
    if (vrMap.openRef.current) vrMap.stop()
  }, [vrMap])
  const sceneAvailable = announce != null && (announce.scene != null || announce.lidar != null)
  const headsetRows: SettingsRow[] = [
    ...(sceneAvailable
      ? [
          {
            def: HEADSET_SETTING_DEFS.scene,
            value: sceneSettings.scene,
            onStep: () => {
              const next = { ...sceneSettings, scene: !sceneSettings.scene }
              setSceneSettings(next)
              saveHeadsetScene(next)
            },
          },
          {
            def: HEADSET_SETTING_DEFS.scene_detail,
            value: DETAIL_LABEL[sceneSettings.detail],
            onStep: (direction: 1 | -1) => {
              const order: SceneDetail[] = ["low", "normal", "high"]
              const i = order.indexOf(sceneSettings.detail)
              const next = { ...sceneSettings, detail: order[(i + direction + 3) % 3] }
              setSceneSettings(next)
              saveHeadsetScene(next)
            },
          },
          {
            def: HEADSET_SETTING_DEFS.live_view,
            value: sceneSettings.live,
            onStep: () => {
              const next = { ...sceneSettings, live: !sceneSettings.live }
              setSceneSettings(next)
              saveHeadsetScene(next)
            },
          },
        ]
      : []),
    {
      def: HEADSET_SETTING_DEFS.controllers_only,
      value: controllersOnly,
      onStep: () => setControllersOnly((v) => !v),
    },
  ]

  // Fire the autoconnect once the client is idle with a host set.
  const autoConnectedRef = useRef(false)
  useEffect(() => {
    if (!bootParams?.get("autoconnect")) return
    if (autoConnectedRef.current || !hostname) return
    if (status !== AxolConnectionStatus.Idle) return
    autoConnectedRef.current = true
    connect()
  }, [bootParams, hostname, status, connect])
  // Remember the host once the teleop socket actually opens, so only hosts
  // that connected show up in the recent-hosts dropdown. The dropdown is only
  // rendered outside the Open state, so re-reading storage on each status
  // change is enough to pick up the newly recorded host.
  useEffect(() => {
    if (status === AxolConnectionStatus.Open) recordHost(hostname, VR_HOST_HISTORY_STORAGE)
  }, [status, hostname])
  // eslint-disable-next-line react-hooks/exhaustive-deps -- `status` is the refresh trigger
  const hostHistory = useMemo(() => loadHostHistory(VR_HOST_HISTORY_STORAGE), [status])
  // Controller poses can ride a wired USB `adb reverse` tunnel (localhost) to
  // avoid WiFi latency; camera video keeps using the LAN host above. The tunnel
  // is independent of the WiFi connection, so the socket opens as soon as the
  // operator opts in — that is what surfaces the certificate prompt before the
  // first connect, instead of after poses have already fallen back to WiFi.
  const { poseWsRef, status: poseStatus } = useAxolPoseSocket(usbPoses)
  // Low-latency WebRTC pose data channel — negotiated once the teleop
  // connection is up (independent of cameras / presenting). AxolVRClient prefers
  // it over the main WebSocket, which stays as the fallback.
  const { poseChannelRef } = useAxolControlChannel(wsRef, status === AxolConnectionStatus.Open)

  // If the server connection is lost while the headset is presenting (the
  // socket closes and every reconnect attempt fails → Failed), end the XR
  // session — the same exit the Y button performs. Without this the operator
  // is stuck in-headset on a frozen feed or an eternal "Connecting cameras…"
  // spinner with no way to know the server is gone; ending the session drops
  // them back to the app, which shows the connection-failed card. Transient
  // blips are unaffected: the retry loop keeps the session alive unless all
  // retries are exhausted. (Y itself is no help here — its exit path still
  // works, but the user doesn't know they need to press it.)
  useEffect(() => {
    if (status !== AxolConnectionStatus.Failed) return
    const endSessionOnDeadLink = () => {
      // Re-check the live transport at call time, not React state: the store
      // subscription below fires synchronously and can land after a reconnect
      // began but before React has re-rendered `status` and cleaned up this
      // effect (any mirror of React state is equally stale in that window).
      // `useAxolVRClient` assigns `wsRef.current` synchronously the moment a
      // connect starts and guarantees it is null in the Failed state, so a
      // non-null socket means the link is recovering — don't end the session.
      if (wsRef.current !== null) return
      void store.getState().session?.end()
    }
    // End an already-presenting session now, and subscribe for one appearing
    // later: XR entry is async (permission prompt, enterAR still resolving),
    // so the session may materialise after the status already went Failed —
    // without the subscription the operator could still enter VR on a dead
    // link and be stuck exactly the way this exit is meant to prevent.
    endSessionOnDeadLink()
    return store.subscribe(endSessionOnDeadLink)
  }, [status, wsRef])

  const handleConnect = () => {
    setXrError(null)
    localStorage.setItem("wsHostname", hostname)
    connect()
  }

  const handleEnterVr = async () => {
    setXrError(null)
    try {
      await store.enterAR()
    } catch (error) {
      const detail = error instanceof Error ? error.message : String(error)
      setXrError(
        detail || "The browser did not allow VR. Check the headset's permissions and try again."
      )
    }
  }

  const handleUsbToggle = (next: boolean) => {
    setUsbPoses(next)
    localStorage.setItem("usbPoses", next ? "1" : "0")
  }

  // Controller shortcut (both thumbsticks clicked): toggle box mode. The flip
  // happens server-side ("toggle") against the value the server actually
  // holds — our mirror lags it by a round trip, so a gesture repeated before
  // the echo lands would otherwise re-send the stale state.
  const settingsRef = useRef<AxolSettings | null>(null)
  useEffect(() => {
    settingsRef.current = settings
  }, [settings])
  const handleBothStickClick = () => {
    const cur = settingsRef.current
    if (!cur || !("box_mode" in cur.values)) return
    setSetting("box_mode", "toggle")
  }

  return (
    <>
      <div className="pointer-events-none fixed inset-0 z-10 flex flex-col bg-[#121212]/70 backdrop-blur-sm">
        <div className="pointer-events-auto">
          <SiteNav current="vr" />
        </div>
        <div className="flex flex-1 items-center justify-center p-6">
          <Card className="pointer-events-auto w-full max-w-sm gap-6">
            <div className="flex flex-col items-center gap-3 text-center">
              <img src="/almond.svg" alt="Almond" className="h-12 w-12" />
              <div>
                <h1 className="font-heading text-2xl font-bold tracking-tight">Almond Axol</h1>
                <p className="text-sm text-white/40">VR teleoperation</p>
              </div>
            </div>

            <ConnectionStatus status={status} />

            {status === AxolConnectionStatus.Open ? (
              <div className="flex flex-col gap-2">
                <Button size="lg" className="w-full" onClick={handleEnterVr}>
                  <Headset />
                  Enter VR
                </Button>
                {xrError && (
                  <p className="rounded-md border border-red-400/20 bg-red-400/[0.06] p-2 text-xs leading-relaxed text-red-200/80">
                    Could not enter VR: {xrError}
                  </p>
                )}
                <Button variant="ghost" className="w-full" onClick={disconnect}>
                  Disconnect
                </Button>
              </div>
            ) : status === AxolConnectionStatus.Connecting ? (
              <Button variant="secondary" className="w-full" onClick={disconnect}>
                <Loader2 className="animate-spin" />
                Cancel
              </Button>
            ) : (
              <form
                onSubmit={(e) => {
                  e.preventDefault()
                  handleConnect()
                }}
                className="flex flex-col gap-2"
              >
                <label
                  htmlFor="vr-host"
                  className="text-xs font-medium tracking-widest text-white/40 uppercase"
                >
                  Host Computer address
                </label>
                <SuggestInput
                  id="vr-host"
                  value={hostname}
                  suggestions={hostHistory.map((h) => ({ value: h }))}
                  onChange={setHostname}
                  placeholder="axol-host.local"
                  spellCheck={false}
                  autoCapitalize="off"
                  autoCorrect="off"
                />
                <label className="flex items-center gap-2 rounded-lg border border-white/10 bg-white/5 p-3 text-sm text-white/80">
                  <input
                    type="checkbox"
                    checked={usbPoses}
                    onChange={(e) => handleUsbToggle(e.target.checked)}
                    className="size-4 shrink-0 accent-white"
                  />
                  Quest over USB
                </label>
                <Button type="submit" className="w-full" disabled={!hostname.trim()}>
                  Connect
                </Button>
              </form>
            )}

            {/* Shown in every connection state: the cable certificate is
                approved here, and approving it before connecting is what keeps
                the first session off the WiFi fallback. */}
            {usbPoses && (
              <div className="flex flex-col gap-2">
                <p className="text-center text-xs text-white/40">
                  Quest over USB:{" "}
                  <span
                    className={cn(
                      "font-medium",
                      poseStatus === AxolConnectionStatus.Open
                        ? "text-emerald-400"
                        : "text-amber-400"
                    )}
                  >
                    {poseStatus === AxolConnectionStatus.Open
                      ? "connected"
                      : poseStatus === AxolConnectionStatus.Connecting
                        ? "connecting, using Wi-Fi for now"
                        : "not connected, using Wi-Fi"}
                  </span>
                </p>
                {poseStatus !== AxolConnectionStatus.Open && (
                  <Button
                    variant="outline"
                    size="sm"
                    className="w-full"
                    onClick={() => authorizeCert(usbCertOrigin(VR_WS_PORT))}
                  >
                    <ShieldCheck />
                    Authorize USB certificate
                  </Button>
                )}
              </div>
            )}

            {status === AxolConnectionStatus.Open && (
              <div className="flex flex-col gap-3 text-left text-xs">
                <ControlHints
                  title="Left"
                  rows={
                    poseSourceKind === "tracker"
                      ? [
                          ["Y", "Exit VR"],
                          ["View only", "Tracker controls robot"],
                        ]
                      : [
                          ["Y", "Exit VR"],
                          ["X", "Reset pose"],
                          ...(boxMode
                            ? ([
                                ["Grip", "Lead both arms"],
                                ["Stick tap", "Flush / straight grasp"],
                                ["Stick hold", "Lower lift"],
                              ] as [string, string][])
                            : ([
                                ["Grip", "Engage / freeze arm"],
                                ...(reengage
                                  ? ([
                                      [
                                        "Re-engage",
                                        reengage === "ramp"
                                          ? "Ramp: arm comes to hand"
                                          : "Clutch: match hand to arm",
                                      ],
                                    ] as [string, string][])
                                  : []),
                              ] as [string, string][])),
                          ...(boxAvailable
                            ? ([["Both stick clicks", "Toggle box mode"]] as [string, string][])
                            : []),
                        ]
                  }
                />
                <ControlHints
                  title="Right"
                  rows={[
                    ...(vrMode === "teleop" || poseSourceKind === "tracker"
                      ? []
                      : ([["A", "Start / stop recording"]] as [string, string][])),
                    ["Trigger", "Move screen"],
                    ["2× Trigger", "Resize screen"],
                    ["B", "Reset screens"],
                    ...(announce?.nav ? ([["Hold B", "Open the map"]] as [string, string][]) : []),
                    ...(boxMode
                      ? ([
                          ["Grip", "Lead both arms"],
                          ["Stick", "↑ ↓ grip width"],
                          ["Stick tap", "Flush / straight grasp"],
                          ["Stick hold", "Raise lift"],
                        ] as [string, string][])
                      : ([["Grip", "Engage / freeze arm"]] as [string, string][])),
                  ]}
                />
              </div>
            )}

            {status === AxolConnectionStatus.Failed && (
              <div className="flex flex-col gap-2">
                <p className="rounded-lg border border-red-400/25 bg-red-400/10 p-3 text-xs text-red-300">
                  Could not connect to{" "}
                  <span className="font-mono">{hostname || "the Host Computer"}</span>. Check that
                  Teleop or Collect data is running on the Host Computer
                  {hostCertAuthorizeVisible(hostname)
                    ? ", then authorize its certificate below."
                    : "."}
                </p>
                {hostCertAuthorizeVisible(hostname) && (
                  <Button
                    variant="outline"
                    className="w-full"
                    onClick={() =>
                      authorizeCert(axolHttpsOrigin(hostname, VR_WS_PORT)).then(handleConnect)
                    }
                  >
                    <ShieldCheck />
                    Authorize certificate
                  </Button>
                )}
              </div>
            )}
          </Card>
        </div>
      </div>

      <Canvas>
        {/* Boundary so in-canvas suspense (drei <Text> preloading its font)
            never bubbles up to the route-level Suspense — without it, the
            whole page flashes back to the loading spinner shortly after
            first paint. The text is only visible in-headset, so an empty
            fallback is fine. */}
        <Suspense fallback={null}>
          <XR store={store}>
            <AxolVRClient
              wsRef={wsRef}
              poseWsRef={poseWsRef}
              poseChannelRef={poseChannelRef}
              onStateChange={setVrState}
              onPendingRecording={setRecordingPendingAt}
              onPendingConfirm={setPendingConfirm}
              onMode={setVrMode}
              onPoseMode={setPoseMode}
              onPoseSourceKind={setPoseSourceKind}
              onEpisode={setEpisode}
              onBothStickClick={handleBothStickClick}
              onExit={() => store.getState().session?.end()}
              pausedRef={vrMap.frozenRef}
              viewRef={viewRef}
            />
            <ControllerShortcuts onShortB={handleShortB} onLongB={handleLongB} onX={handleX} />
            {/* Controllers only unmounts the feeds (closing their video
                peer) and the scene; poses keep streaming. */}
            {!controllersOnly && (
              <ImmersiveCameraFeed
                wsRef={wsRef}
                hostname={hostname}
                jointsRef={jointsRef}
                reanchorSeq={reanchorSeq}
                grabBlockedRef={vrMap.frozenRef}
                onHeadVideo={setHeadVideo}
              />
            )}
            {fullView && sceneSettings.scene && (announce?.scene || announce?.lidar) && (
              <SceneXR
                side={side}
                detail={sceneSettings.detail}
                recenterSeq={reanchorSeq}
                live={sceneSettings.live}
                headVideo={headVideoRef}
              />
            )}
            {vrMap.open && <MapPanel side={side} vrMap={vrMap} />}
            <ControllerHaptics wsRef={wsRef} />
            <XRHud>
              <ExitButton />
              <HelpIcon
                mode={vrMode}
                boxMode={boxMode}
                boxAvailable={boxAvailable}
                rampAvailable={!!reengage}
                settingsAvailable
                poseSourceKind={poseSourceKind}
                mapAvailable={mapAvailable}
              />
              <StateDisplay
                state={vrState}
                isRecordingPending={recordingPendingAt !== null}
                viewOnly={poseSourceKind === "tracker"}
              />
              <EpisodeDisplay episode={episode} />
              <CountdownDisplay recordingPendingAt={recordingPendingAt} />
              <ConfirmDisplay action={pendingConfirm} />
              <ReengageHint until={vrMap.reengageHintUntil} />
              <HudTools
                settings={settings}
                onSet={setSetting}
                jointsRef={jointsRef}
                settingsOpen={settingsOpen}
                onOpenSettings={() => setSettingsOpen(true)}
                onCloseSettings={() => setSettingsOpen(false)}
                onStep={stepSetting}
                headsetRows={headsetRows}
                mapAvailable={mapAvailable}
                mapOpen={vrMap.open}
                onToggleMap={vrMap.toggle}
              />
            </XRHud>
            <PoseVisualizer poseMode={poseMode} />
            {/* Remount on host changes so any in-flight URDF/STL requests and
                cached overlay resources are cancelled and disposed. */}
            <RobotModel key={hostname} hostname={hostname} wsRef={wsRef} />
          </XR>
        </Suspense>
      </Canvas>
    </>
  )
}
