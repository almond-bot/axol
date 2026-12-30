import type { RefObject } from "react"
import { useRef } from "react"
import { useFrame, useThree } from "@react-three/fiber"
import {
  initialBothStickClickState,
  stepBothStickClick,
  type BothStickClickState,
} from "./bothStickClick"
import { sendPose } from "./poseBackpressure"
import type { PoseSink } from "./poseBackpressure"
import { initialPoseSequence, nextPoseSequence } from "./poseSequence"
import type { PoseSequence } from "./poseSequence"
import { webxrCanControlPose, webxrCanControlRecording } from "./sessionAuthority"
import { AxolState, parseAxolAlert } from "./types"
import type {
  AxolAlert,
  AxolHeadNeutral,
  AxolMode,
  AxolPoseMode,
  AxolPoseSourceKind,
  AxolViewMode,
  ConfirmAction,
} from "./types"

const L_ELBOW_JOINT = "left-arm-lower" as XRBodyJoint
const R_ELBOW_JOINT = "right-arm-lower" as XRBodyJoint

const POSE_SOURCE_ID_KEY = "axol.webxr.pose-source-id.v2"
// A current host replays pose_mode as soon as the signaling listener is
// attached. Hold controller frames briefly so a reconnect cannot emit one
// target-ray frame into an absolute/grip-space Mantis session. Older servers
// have no announcement and safely fall back to the legacy relative convention.
const POSE_MODE_REPLAY_WAIT_MS = 1_000

function monotonicNowMs(): number {
  return globalThis.performance?.now?.() ?? Date.now()
}

/** Keep one logical producer across a reload of this browser tab. */
function poseSourceId(): string {
  try {
    const stored = globalThis.sessionStorage?.getItem(POSE_SOURCE_ID_KEY)
    if (stored?.startsWith("webxr-") && stored.length <= 128) return stored
  } catch {
    // Storage can be blocked by browser privacy policy; an in-memory id still
    // preserves de-duplication across this component's transports.
  }
  const created = `webxr-${globalThis.crypto?.randomUUID?.() ?? Math.random().toString(36).slice(2)}`
  try {
    globalThis.sessionStorage?.setItem(POSE_SOURCE_ID_KEY, created)
  } catch {
    // Best-effort persistence only.
  }
  return created
}

/** Best open network pose transport: the low-latency WebRTC data channel when
 *  open (UDP; right path over a relayed Funnel, equal-or-better on a LAN),
 *  otherwise the main WebSocket. Null when neither is up. */
function pickNetworkSink(
  poseChannelRef: RefObject<RTCDataChannel | null> | undefined,
  wsRef: RefObject<WebSocket | null>
): PoseSink | null {
  const channel = poseChannelRef?.current
  if (channel && channel.readyState === "open") return channel
  const ws = wsRef.current
  return ws && ws.readyState === WebSocket.OPEN ? ws : null
}

/** USB pose transport (the Quest-over-USB `adb reverse` WebSocket) when open. */
function pickUsbSink(poseWsRef: RefObject<WebSocket | null> | undefined): PoseSink | null {
  const ws = poseWsRef?.current
  return ws && ws.readyState === WebSocket.OPEN ? ws : null
}

export function AxolVRClient({
  wsRef,
  poseWsRef,
  poseChannelRef,
  onStateChange,
  onPendingRecording,
  onPendingConfirm,
  onMode,
  onPoseMode,
  onPoseSourceKind,
  onEpisode,
  onDiscardSaves,
  onAlert,
  onBothStickClick,
  headNeutralRef,
  onExit,
  pausedRef,
  viewRef,
}: {
  wsRef: RefObject<WebSocket | null>
  // Dedicated pose WebSocket — the Quest-over-USB `adb reverse` tunnel. When
  // present and open, each frame is sent over BOTH this and the best network
  // transport below: the server de-dupes by seq and prefers the low-latency
  // USB stream, falling back to the network frames the instant USB goes quiet,
  // so a USB drop fails over with no reconnect.
  poseWsRef?: RefObject<WebSocket | null>
  // Low-latency WebRTC pose data channel (see useAxolControlChannel). Preferred
  // network transport when open; the main WebSocket is the network fallback.
  poseChannelRef?: RefObject<RTCDataChannel | null>
  onStateChange?: (state: AxolState) => void
  onPendingRecording?: (pendingAt: number | null) => void
  // Called when the confirmation popup for stopping a recording is armed
  // ("save"/"discard") or resolved (null). Drives the in-headset popup.
  onPendingConfirm?: (action: ConfirmAction | null) => void
  // Called when the server announces its operating mode (once per connection).
  onMode?: (mode: AxolMode) => void
  // Called when the server announces the controller-pose convention. Relative
  // is also emitted as the safe fallback while a new connection is pending.
  onPoseMode?: (mode: AxolPoseMode) => void
  // Called with the server's exclusive pose producer. Tracker means this
  // connected Quest is a camera/status viewer, not a controller.
  onPoseSourceKind?: (kind: AxolPoseSourceKind) => void
  // Called with the current 1-based episode number while collecting data (and
  // null if the server ever clears it). Drives the in-headset episode readout.
  onEpisode?: (episode: number | null) => void
  // Called with whether a discard saves the take as a failure episode
  // (collect-data's Save discarded takes). False on every new connection
  // until the server says otherwise. Drives the discard popup's wording.
  onDiscardSaves?: (saves: boolean) => void
  // Called with the server's current fault alert, or null when there is none
  // (also on every new connection, until the server replays its alert).
  // Drives the in-headset alert panel.
  onAlert?: (alert: AxolAlert | null) => void
  // Rising edge of both thumbsticks clicked together — the controller
  // shortcut for toggling box mode (the app sends the `set` message, see
  // useAxolSettings). Only fires while presenting with both controllers.
  onBothStickClick?: () => void
  // The gaze that means straight ahead for the robot's motorized head (see
  // AxolHeadNeutral). Read every frame and sent with the headset's own pose.
  headNeutralRef?: RefObject<AxolHeadNeutral | null>
  onExit?: () => void
  // While true, no pose frames are sent: the arms hold where they are and
  // the host disengages them after its stale-stream timeout, so both grips
  // are needed to drive them again. Buttons pressed meanwhile are consumed
  // (no reset, no recording), except Y, which still exits. The headset's map
  // panel sets it so pointing at the map never moves the arms.
  pausedRef?: RefObject<boolean>
  // Sent in each frame as `view` (see AxolViewMode).
  viewRef?: RefObject<AxolViewMode>
}) {
  const { gl } = useThree()

  const stateRef = useRef<AxolState>(AxolState.Teleop)
  const seqRef = useRef<PoseSequence | null>(null)
  if (seqRef.current === null) seqRef.current = initialPoseSequence()
  const poseSourceIdRef = useRef<string | null>(null)
  if (poseSourceIdRef.current === null) poseSourceIdRef.current = poseSourceId()
  const prevXRef = useRef(false)
  const prevYRef = useRef(false)
  const prevARef = useRef(false)
  const prevBRef = useRef(false)
  const recordingPendingAtRef = useRef<number | null>(null)
  // Which episode action (stop-to-save on A, discard on X) is awaiting a second
  // confirming press. Null when no confirmation popup is armed.
  const pendingConfirmRef = useRef<ConfirmAction | null>(null)
  // Server-pushed state override (e.g. "saving"). Applied at start of each frame.
  const serverStateRef = useRef<AxolState | null>(null)
  // Operating mode the server locked us to (null until announced). "teleop"
  // hides mode-toggle + recording; "data_collection" allows recording but not
  // toggling back to teleop.
  const modeRef = useRef<AxolMode | null>(null)
  // Server-pushed mode announcement, applied at the start of the next frame.
  const serverModeRef = useRef<AxolMode | null>(null)
  // Controller convention is distinct from the HUD mode: both teleop and
  // data collection can run ordinary relative Axol or absolute Mantis. Safe
  // legacy default for a server that predates the announcement is relative.
  const poseModeRef = useRef<AxolPoseMode>("relative")
  const poseModeReadyRef = useRef(false)
  const poseModeFallbackAtRef = useRef<number | null>(null)
  // A tracker-owned session accepts this Quest as a video/HUD viewer only.
  // Until the host announces its policy, null retains older-server behavior.
  const expectedPoseSourceKindRef = useRef<AxolPoseSourceKind>(null)
  const poseSourceKindReadyRef = useRef(false)
  // Server-pushed episode number, applied at the start of the next frame. -1 is
  // the "unset" sentinel (distinct from a real episode value or an explicit
  // null the server could send); replaced with the parsed value on each push.
  const serverEpisodeRef = useRef<number | null | -1>(-1)
  // Box-mode toggle gesture state (see stepBothStickClick).
  const bothClickRef = useRef<BothStickClickState>(initialBothStickClickState())
  // Track which WebSocket we have attached onmessage to avoid re-attaching.
  const wsWithHandlerRef = useRef<WebSocket | null>(null)
  // Change key of the last HUD state published to the server (see below).
  const lastHudKeyRef = useRef("")
  // HUD controls are accepted only after this exact signaling socket has
  // carried the active pose source. Keep that authorization knowledge across
  // temporary controller/elbow loss, but never across a socket replacement.
  const signalingPoseEstablishedRef = useRef(false)

  useFrame(() => {
    // Attach onmessage to the WebSocket whenever it changes so we can receive
    // server-pushed state overrides (e.g. the "saving" state after recording).
    const currentWs = wsRef.current
    if (currentWs !== wsWithHandlerRef.current) {
      if (wsWithHandlerRef.current) wsWithHandlerRef.current.onmessage = null
      wsWithHandlerRef.current = currentWs
      // Drop announcements queued by the superseded connection. Preserve the
      // already-applied mode/state through a transient reconnect until the
      // server's replay confirms their authoritative values.
      serverStateRef.current = null
      serverModeRef.current = null
      poseModeRef.current = "relative"
      poseModeReadyRef.current = false
      expectedPoseSourceKindRef.current = null
      poseSourceKindReadyRef.current = false
      poseModeFallbackAtRef.current = monotonicNowMs() + POSE_MODE_REPLAY_WAIT_MS
      onPoseMode?.("relative")
      onPoseSourceKind?.(null)
      // Publish the current HUD snapshot through the replacement signaling
      // socket even if its values did not change during the reconnect.
      lastHudKeyRef.current = ""
      signalingPoseEstablishedRef.current = false
      // A new (or dropped) connection invalidates the previous session's
      // episode number: the HUD readout only advances on a server `episode`
      // message, and plain teleop never sends one, so without this a prior
      // collect-data session's number would linger (even into a later teleop
      // session). Clear it here; a reconnecting collect-data session re-announces
      // the current episode on connect and repopulates it moments later.
      // Reset to the -1 "handled" sentinel (dropping any pending value) since we
      // notify here directly — the frame's apply block is gated behind an active
      // XR session, but a reconnect commonly happens outside one.
      serverEpisodeRef.current = -1
      onEpisode?.(null)
      // Same for Save discarded takes: only a session that has it on says so.
      onDiscardSaves?.(false)
      // And for a fault alert: a session with one up replays it on connect.
      onAlert?.(null)
      if (currentWs) {
        currentWs.onmessage = (event: MessageEvent) => {
          if (wsRef.current !== currentWs) return
          try {
            const msg = JSON.parse(event.data as string) as {
              type: string
              value: unknown
            }
            if (msg.type === "state") {
              serverStateRef.current = msg.value as AxolState
            } else if (msg.type === "mode") {
              serverModeRef.current = msg.value as AxolMode
            } else if (
              msg.type === "pose_mode" &&
              (msg.value === "relative" || msg.value === "absolute")
            ) {
              poseModeRef.current = msg.value
              poseModeReadyRef.current = true
              onPoseMode?.(msg.value)
            } else if (
              msg.type === "pose_source_kind" &&
              (msg.value === null || msg.value === "webxr" || msg.value === "tracker")
            ) {
              expectedPoseSourceKindRef.current = msg.value
              poseSourceKindReadyRef.current = true
              onPoseSourceKind?.(msg.value)
            } else if (msg.type === "episode") {
              serverEpisodeRef.current = typeof msg.value === "number" ? msg.value : null
            } else if (msg.type === "discard_saves") {
              onDiscardSaves?.(msg.value === true)
            } else if (msg.type === "alert") {
              onAlert?.(parseAxolAlert(msg.value))
            }
          } catch {
            // ignore malformed messages
          }
        }

        // The host also sends this configuration immediately after accept,
        // but that packet can beat a React frame on a fast LAN/USB socket.
        // Request an idempotent replay only after our listener is installed.
        const requestSessionConfig = () => {
          if (wsRef.current !== currentWs || currentWs.readyState !== WebSocket.OPEN) return
          currentWs.send(JSON.stringify({ type: "session-config-request" }))
        }
        if (currentWs.readyState === WebSocket.OPEN) {
          requestSessionConfig()
        } else if (currentWs.readyState === WebSocket.CONNECTING) {
          currentWs.addEventListener("open", requestSessionConfig, { once: true })
        }
      }
    }

    const session = gl.xr.getSession()
    if (!session) return

    const frame = gl.xr.getFrame()
    const refSpace = gl.xr.getReferenceSpace()
    if (!frame || !refSpace) return

    // Do not read buttons or ship a pose until this connection's datum is
    // known. In particular, deferring button-edge tracking means a held X
    // reset still sends its frame after config arrives.
    if (!poseModeReadyRef.current || !poseSourceKindReadyRef.current) {
      if (poseModeFallbackAtRef.current === null) {
        poseModeFallbackAtRef.current = monotonicNowMs() + POSE_MODE_REPLAY_WAIT_MS
      }
      if (monotonicNowMs() < poseModeFallbackAtRef.current) return
      poseModeReadyRef.current = true
      poseSourceKindReadyRef.current = true
    }

    const leftSource = Array.from(session.inputSources).find(
      (s: XRInputSource) => s.handedness === "left"
    )
    const rightSource = Array.from(session.inputSources).find(
      (s: XRInputSource) => s.handedness === "right"
    )

    const xPressed = leftSource?.gamepad?.buttons[4]?.pressed ?? false
    const yPressed = leftSource?.gamepad?.buttons[5]?.pressed ?? false
    const aPressed = rightSource?.gamepad?.buttons[4]?.pressed ?? false
    const bPressed = rightSource?.gamepad?.buttons[5]?.pressed ?? false

    const xEdge = xPressed && !prevXRef.current
    const yEdge = yPressed && !prevYRef.current
    const aEdge = aPressed && !prevARef.current
    const bEdge = bPressed && !prevBRef.current

    prevXRef.current = xPressed
    prevYRef.current = yPressed
    prevARef.current = aPressed
    prevBRef.current = bPressed

    const state0 = stateRef.current

    function setState(next: AxolState) {
      stateRef.current = next
      onStateChange?.(next)
    }

    // Apply the server's mode announcement: lock the session to it. Teleop can
    // never enter data collection / recording; data collection can't fall back
    // to plain teleop. Done before the state override + button handling below.
    if (serverModeRef.current !== null) {
      const mode = serverModeRef.current
      serverModeRef.current = null
      modeRef.current = mode
      if (mode === "teleop") {
        if (state0 !== AxolState.Teleop) setState(AxolState.Teleop)
        recordingPendingAtRef.current = null
        onPendingRecording?.(null)
      } else if (mode === "data_collection" && state0 === AxolState.Teleop) {
        setState(AxolState.DataCollection)
      }
      onMode?.(mode)
    }

    // Surface any server-pushed episode number (purely informational — it
    // doesn't feed the state machine below).
    if (serverEpisodeRef.current !== -1) {
      onEpisode?.(serverEpisodeRef.current)
      serverEpisodeRef.current = -1
    }

    // Apply server-pushed state override before processing button presses.
    if (serverStateRef.current !== null) {
      const next = serverStateRef.current
      serverStateRef.current = null
      stateRef.current = next
      // Cancel any pending countdown when entering saving state.
      if (next === AxolState.Saving) {
        recordingPendingAtRef.current = null
        onPendingRecording?.(null)
      }
      onStateChange?.(next)
    }

    if (pausedRef?.current) {
      if (yEdge) onExit?.()
      return
    }

    const state = stateRef.current
    const isSaving = state === AxolState.Saving
    // Recording (and thus the data-collection state machine) only exists in
    // data-collection mode. In teleop mode A/B do nothing. Until the server
    // announces a mode we keep the legacy behaviour (recording allowed).
    const canControlPose = webxrCanControlPose(expectedPoseSourceKindRef.current)
    const canRecord = webxrCanControlRecording(modeRef.current, expectedPoseSourceKindRef.current)

    // Tracker-owned Lighthouse sessions keep the Quest connected for
    // cameras and authoritative server HUD updates, but its A/X buttons must
    // not create a local countdown or confirmation flow.
    if (!canRecord) {
      if (recordingPendingAtRef.current !== null) {
        recordingPendingAtRef.current = null
        onPendingRecording?.(null)
      }
      if (pendingConfirmRef.current !== null) {
        pendingConfirmRef.current = null
        onPendingConfirm?.(null)
      }
    }

    const isPending = recordingPendingAtRef.current !== null

    let reset = false

    if (canRecord && state === AxolState.Recording && !isSaving) {
      // Stopping a recording — to save (A) or discard (X) — is gated by a
      // confirmation popup: the first press arms it, pressing the SAME button
      // again commits, the OTHER button cancels and keeps recording. Handled
      // before the generic A/X logic below so a stop can't slip through
      // unconfirmed.
      const pendingConfirm = pendingConfirmRef.current
      if (pendingConfirm === null) {
        if (aEdge) {
          pendingConfirmRef.current = "save"
          onPendingConfirm?.("save")
        } else if (xEdge) {
          pendingConfirmRef.current = "discard"
          onPendingConfirm?.("discard")
        }
      } else if (aEdge || xEdge) {
        const confirmed =
          (pendingConfirm === "save" && aEdge) || (pendingConfirm === "discard" && xEdge)
        if (confirmed) {
          // A discard carries the reset flag so the server drops the episode
          // and rewinds to re-record; a save stops with reset=false so it's
          // kept. Both leave the recording state.
          if (pendingConfirm === "discard") reset = true
          setState(AxolState.DataCollection)
        }
        // Same button commits, the other cancels — either way clear the popup.
        pendingConfirmRef.current = null
        onPendingConfirm?.(null)
      }
    } else {
      // Not recording: no episode to save/discard, so drop any stale armed
      // confirmation and fall back to the plain reset / start-recording logic.
      if (pendingConfirmRef.current !== null) {
        pendingConfirmRef.current = null
        onPendingConfirm?.(null)
      }

      // X — reset; also cancels a pending countdown (not allowed while saving).
      if (xEdge && !isSaving && canControlPose) {
        reset = true
        if (isPending) {
          setState(AxolState.DataCollection)
          recordingPendingAtRef.current = null
          onPendingRecording?.(null)
        }
      }

      // A — start pending (3s countdown) or cancel it; blocked while saving and
      // entirely unavailable in teleop mode (nothing records there).
      if (aEdge && !isSaving && canRecord) {
        if (state === AxolState.DataCollection && !isPending) {
          recordingPendingAtRef.current = Date.now()
          onPendingRecording?.(recordingPendingAtRef.current)
        } else if (isPending) {
          recordingPendingAtRef.current = null
          onPendingRecording?.(null)
        }
      }
    }

    // Y (left) — exit XR. Deliberately *no* reset: the arms stay where they
    // are (the server auto-disengages within disengage_timeout once the pose
    // stream stops and holds position), and re-engaging never jerks them
    // toward the controllers (clutch/ramp). Press X for a return to rest.
    // The session is ended only after this frame is sent (see below), so the
    // server sees the final button state.
    if (yEdge) {
      // Abandon any armed confirmation on the way out of the session.
      if (pendingConfirmRef.current !== null) {
        pendingConfirmRef.current = null
        onPendingConfirm?.(null)
      }
    }

    // B (right) — handled in the app layer: it re-anchors the camera screens
    // to the current gaze (see App.tsx). Nothing is sent to the server for it.
    void bEdge

    // Promote pending → recording after 3s
    if (
      recordingPendingAtRef.current !== null &&
      canRecord &&
      Date.now() - recordingPendingAtRef.current >= 3000
    ) {
      setState(AxolState.Recording)
      recordingPendingAtRef.current = null
      onPendingRecording?.(null)
    }

    // Once this signaling socket has carried the active WebXR source, HUD
    // changes no longer depend on a fresh controller pose. This keeps mirrors
    // correct when A/X or a server state update clears a countdown/confirmation
    // during temporary controller or body-tracking loss. A replacement socket
    // remains gated until the successful-pose path below re-establishes it.
    const publishHudIfEstablished = () => {
      if (!canRecord || !signalingPoseEstablishedRef.current) return
      const pendingAt = recordingPendingAtRef.current
      const confirm = pendingConfirmRef.current
      const hudKey = `${confirm ?? ""}|${pendingAt !== null}`
      if (hudKey === lastHudKeyRef.current) return
      const ws = wsRef.current
      if (!ws || ws.readyState !== WebSocket.OPEN) return
      ws.send(
        JSON.stringify({
          type: "hud",
          pose_source_id: poseSourceIdRef.current,
          pose_source_kind: "webxr",
          value: {
            confirm,
            countdownRemainingMs:
              pendingAt !== null ? Math.max(0, 3000 - (Date.now() - pendingAt)) : null,
          },
        })
      )
      lastHudKeyRef.current = hudKey
    }
    publishHudIfEstablished()

    // Send each frame over every open transport: the wired USB `adb reverse`
    // tunnel for low latency, and the best network path (the WebRTC data
    // channel when open, else the main WebSocket) as an always-live standby.
    // The server de-dupes by seq and uses whichever arrives first — USB while
    // the cable is up, the network the instant USB goes quiet — so a USB drop
    // fails over with no reconnect. Bail early if neither is up so we skip
    // reading poses.
    const usbSink = pickUsbSink(poseWsRef)
    const netSink = pickNetworkSink(poseChannelRef, wsRef)
    if (usbSink == null && netSink == null) {
      // No transport to carry the reset — just leave XR (nothing to update).
      if (yEdge) onExit?.()
      return
    }

    function getPose(space: XRSpace | null | undefined) {
      if (!space) return null
      const pose = frame.getPose(space, refSpace!)
      if (!pose) return null
      const { position: p, orientation: o } = pose.transform
      return {
        pose: {
          position: { x: p.x, y: p.y, z: p.z },
          quaternion: { x: o.x, y: o.y, z: o.z, w: o.w },
        },
        // WebXR sets emulatedPosition while the controller's position is only
        // inertially dead-reckoned (occluded / out of camera view): it drifts
        // while coasting and snaps when optical tracking re-acquires. Ship the
        // flag so the server holds the last clean pose instead of chasing the
        // glitch. `!== true` keeps runtimes that omit the field as tracked.
        tracked: pose.emulatedPosition !== true,
      }
    }

    function getPosition(space: XRSpace | null | undefined) {
      if (!space) return null
      const pose = frame.getPose(space, refSpace!)
      if (!pose) return null
      const { position: p } = pose.transform
      return { x: p.x, y: p.y, z: p.z }
    }

    const absolutePose = poseModeRef.current === "absolute"
    // Preserve Axol's established target-ray convention exactly. Only an
    // explicitly announced absolute mapping selects the physical grip datum
    // required by a controller-mounted Mantis. Older WebXR runtimes may omit
    // gripSpace, so absolute mode retains targetRaySpace as a bring-up fallback
    // whose distinct datum is surfaced to calibration/readiness checks.
    const lUsesGrip = absolutePose && leftSource?.gripSpace != null
    const rUsesGrip = absolutePose && rightSource?.gripSpace != null
    const l_pose_space = lUsesGrip ? "grip" : "target-ray"
    const r_pose_space = rUsesGrip ? "grip" : "target-ray"
    const l_hand = getPose(lUsesGrip ? leftSource?.gripSpace : leftSource?.targetRaySpace)
    const r_hand = getPose(rUsesGrip ? rightSource?.gripSpace : rightSource?.targetRaySpace)

    if (!l_hand || !r_hand) {
      // Lost controller tracking — can't ship a pose frame; leave XR anyway.
      if (yEdge) onExit?.()
      return
    }
    const l_ee = l_hand.pose
    const r_ee = r_hand.pose

    const body = (frame as XRFrame & { body?: XRBody }).body
    const trackedLeftElbow = getPosition(body?.get(L_ELBOW_JOINT))
    const trackedRightElbow = getPosition(body?.get(R_ELBOW_JOINT))
    // Relative Axol control has always required real body-elbow observations;
    // fabricating controller positions changes IK behavior and defeats that
    // safe no-pose gate. Absolute Mantis explicitly ignores elbow hints, so it
    // can carry schema-compatible placeholders when body tracking is absent.
    if (!absolutePose && (!trackedLeftElbow || !trackedRightElbow)) {
      if (yEdge) onExit?.()
      return
    }
    const l_elbow = trackedLeftElbow ?? l_ee.position
    const r_elbow = trackedRightElbow ?? r_ee.position

    // The headset's own pose turns the robot's motorized head.
    const viewer = frame.getViewerPose(refSpace)?.transform
    const head = viewer && {
      position: { x: viewer.position.x, y: viewer.position.y, z: viewer.position.z },
      quaternion: {
        x: viewer.orientation.x,
        y: viewer.orientation.y,
        z: viewer.orientation.z,
        w: viewer.orientation.w,
      },
    }

    const l_grip = 1 - (leftSource?.gamepad?.buttons[0]?.value ?? 0)
    const r_grip = 1 - (rightSource?.gamepad?.buttons[0]?.value ?? 0)
    const l_lock = (leftSource?.gamepad?.buttons[1]?.value ?? 0) >= 1.0
    const r_lock = (rightSource?.gamepad?.buttons[1]?.value ?? 0) >= 1.0

    // Thumbstick state for the Jelly and box mode's grip width (xr-standard
    // mapping: stick axes at axes[2]/[3], stick click at buttons[3]). Servers
    // without Jelly configured simply ignore these fields.
    const l_stick_x = leftSource?.gamepad?.axes[2] ?? 0
    const l_stick_y = leftSource?.gamepad?.axes[3] ?? 0
    const r_stick_x = rightSource?.gamepad?.axes[2] ?? 0
    const r_stick_y = rightSource?.gamepad?.axes[3] ?? 0
    const l_stick_click = leftSource?.gamepad?.buttons[3]?.pressed ?? false
    const r_stick_click = rightSource?.gamepad?.buttons[3]?.pressed ?? false

    // Both sticks clicked together: box-mode toggle gesture (a stick already
    // held for the lift doesn't count).
    if (stepBothStickClick(bothClickRef.current, l_stick_click, r_stick_click, performance.now())) {
      onBothStickClick?.()
    }

    // Serialise once so both transports carry the identical frame (same seq),
    // letting the server treat them as one stream and de-dupe to whichever
    // arrives first.
    const payload = JSON.stringify({
      l_ee,
      r_ee,
      l_elbow,
      r_elbow,
      l_lock,
      r_lock,
      l_grip,
      r_grip,
      // Per-hand optical-tracking state (see getPose): the server holds a
      // hand's last tracked pose while its flag is false.
      l_tracked: l_hand.tracked,
      r_tracked: r_hand.tracked,
      reset,
      state: stateRef.current,
      l_stick_x,
      l_stick_y,
      r_stick_x,
      r_stick_y,
      l_stick_click,
      r_stick_click,
      // A held: in box mode, stows the box against the chest. Data collection
      // keeps A for recording, so it is sent only in plain teleop.
      stow: aPressed && !canRecord,
      ...(viewRef ? { view: viewRef.current } : {}),
      head,
      head_neutral_yaw: headNeutralRef?.current?.yaw,
      head_neutral_pitch: headNeutralRef?.current?.pitch,
      seq: nextPoseSequence(seqRef.current!),
      // One logical identity across USB, WebRTC, and network WebSocket. The
      // server de-dupes the shared sequence globally and can keep this Quest
      // view-only when a Lighthouse bridge owns Mantis poses.
      pose_source_id: poseSourceIdRef.current,
      pose_source_kind: "webxr",
      // Mount calibration is datum-specific. The host validates both the
      // WebXR controller generation and grip-vs-aim space before accepting a
      // production Quest pose.
      l_pose_profile: leftSource?.profiles?.[0] ?? null,
      r_pose_profile: rightSource?.profiles?.[0] ?? null,
      l_pose_space,
      r_pose_space,
      // Capture timestamp (ms). The server's pose interpolator uses this to
      // reconstruct the true motion cadence when frames arrive batched over a
      // jittery/relayed link, so teleop stays smooth instead of stuttering.
      t: performance.now(),
    })
    // A transport that is still backed up skips this frame (see
    // poseBackpressure): queued poses only add latency. A reset is a one-frame
    // pulse the next frame won't repeat, so it always goes out.
    sendPose(usbSink, payload, reset)
    const netSent = sendPose(netSink, payload, reset)
    if (netSent && netSink === wsRef.current) signalingPoseEstablishedRef.current = true

    // Publish the HUD-only state (armed confirmation popup, record countdown)
    // to the server whenever it changes, so a dashboard can mirror what this
    // headset would show. The server accepts HUD controls only from a socket
    // already associated with the active WebXR pose source. Send this frame on
    // the signaling socket first when WebRTC/USB carried the ordinary copies;
    // that also makes reconnect-time HUD replay authoritative and ordered.
    if (canRecord && lastHudKeyRef.current === "") {
      const ws = wsRef.current
      if (ws && ws.readyState === WebSocket.OPEN && !signalingPoseEstablishedRef.current) {
        // USB/WebRTC carried the ordinary pose, so establish this replacement
        // signaling socket before replaying its current HUD snapshot.
        ws.send(payload)
        signalingPoseEstablishedRef.current = true
      }
    }
    publishHudIfEstablished()

    // End the XR session only now that the exit frame has been sent. It carries
    // no reset — the arms hold position where they are once the pose stream
    // stops (server-side auto-disengage) — so a dropped datagram costs nothing.
    if (yEdge) onExit?.()
  })

  return null
}
