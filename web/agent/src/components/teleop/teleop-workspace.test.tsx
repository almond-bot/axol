import type { SceneCameraStatus } from "@/lib/scene-protocol"
import { act, type ComponentProps } from "react"
import { createRoot, type Root } from "react-dom/client"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"

import type { JogHeadState, JogHold, JogPose, JogState } from "@/lib/jog"
import type { SceneSnapshot } from "@/lib/scene-stream"
import type { SessionInfo } from "@/lib/supervisor"
import type { NavLayerInput } from "@/components/nav/use-nav-controller"
import { IDLE_NAV } from "@/lib/nav-ui"

const fake = vi.hoisted(() => ({
  state: null as JogState | null,
  scene: { link: "off", status: null } as SceneSnapshot,
  sceneEnabled: [] as boolean[],
  viewer: null as Record<string, unknown> | null,
  mapStatus: null as Record<string, unknown> | null,
  cancelled: 0,
  /** What the page tells the robot to hold, as the link would send it. */
  hold: { current: null } as unknown as { current: JogHold },
  feeds: [] as { name: string; stream: MediaStream; leftHalf: boolean }[],
}))

vi.mock("@/lib/jog", async (importOriginal) => ({
  ...(await importOriginal<typeof import("@/lib/jog")>()),
  useJogLink: (_enabled: boolean, hold: { current: JogHold }) => {
    fake.hold = hold
    return {
      state: fake.state,
      connected: true,
      error: null,
      previews: {},
      requestPreview: () => {},
    }
  },
  cancelJogMove: async () => {
    fake.cancelled += 1
  },
}))
vi.mock("@/lib/scene-stream", async (importOriginal) => ({
  ...(await importOriginal<typeof import("@/lib/scene-stream")>()),
  useSceneStream: (enabled: boolean) => {
    fake.sceneEnabled.push(enabled)
    return { stream: { pause: vi.fn(), reset: vi.fn() }, cloud: {}, ...fake.scene }
  },
}))
vi.mock("@/lib/lidar-stream", () => ({
  useLidarStream: () => ({
    cloud: {},
    status: { state: "connecting", error: null, pointsPerSecond: 0, mount: null },
    map: {},
    mapStatus: fake.mapStatus,
    send: () => {},
  }),
}))
vi.mock("@/components/teleop/teleop-viewer", () => ({
  default: (props: Record<string, unknown>) => {
    fake.viewer = props
    return <div data-testid="viewer" />
  },
}))
vi.mock("@/components/camera-feeds", () => ({ CameraFeeds: () => null, FeedVideo: () => null }))
vi.mock("@/lib/camera-feeds", async (importOriginal) => ({
  ...(await importOriginal<typeof import("@/lib/camera-feeds")>()),
  useCameraFeeds: () => ({
    feeds: fake.feeds,
    wsOpen: false,
    videoOff: false,
    certHint: false,
    vrOrigin: "https://robot.local:8000",
  }),
}))
vi.mock("@/lib/vr-socket", async (importOriginal) => ({
  ...(await importOriginal<typeof import("@/lib/vr-socket")>()),
  useVrSocket: () => null,
}))
vi.mock("@/components/ui/toast", () => ({
  useToast: () => ({ success: vi.fn(), error: vi.fn(), warning: vi.fn() }),
}))

import TeleopWorkspace from "./teleop-workspace"

let container: HTMLDivElement
let root: Root

beforeEach(() => {
  ;(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true
  vi.stubGlobal(
    "fetch",
    vi.fn(async () => ({ ok: true, json: async () => ({ configured: false }) }))
  )
  container = document.createElement("div")
  document.body.appendChild(container)
  root = createRoot(container)
  fake.state = null
  fake.scene = { link: "off", status: null }
  fake.sceneEnabled = []
  fake.viewer = null
  fake.mapStatus = null
  fake.cancelled = 0
  fake.feeds = []
  localStorage.clear()
})

afterEach(() => {
  act(() => root.unmount())
  container.remove()
  vi.unstubAllGlobals()
})

const session = {
  id: "s1",
  command: "teleop",
  status: "running",
  args: {},
} as unknown as SessionInfo

function liveState(patch: Partial<JogState> = {}): JogState {
  const pose: JogPose = { position: [0.3, 0.2, 0.1], quaternion: [0, 0, 0, 1] }
  return {
    running: true,
    mode: "sim",
    ready: true,
    hasArms: true,
    arms: { left: Array(8).fill(0), right: Array(8).fill(0) },
    tips: { left: pose, right: pose },
    ...patch,
  }
}

async function render(props: Partial<ComponentProps<typeof TeleopWorkspace>> = {}) {
  await act(async () =>
    root.render(
      <TeleopWorkspace
        session={session}
        sim
        simRobot={{ model: "classic", gripper: "parallel", jelly: "v1" }}
        hostRobot={null}
        video={{ host: "robot.local", vrPort: 8000 }}
        {...props}
      />
    )
  )
  // The viewer is lazy: let it load.
  await act(async () => {
    await new Promise((r) => setTimeout(r, 0))
  })
}

const slider = (label: string) =>
  document.querySelector<HTMLInputElement>(`input[type="range"][aria-label="${label}"]`)
const button = (name: string) =>
  [...container.querySelectorAll("button")].find((b) => b.textContent?.trim().startsWith(name))
const text = (id: string) => container.querySelector(`[data-testid="${id}"]`)?.textContent
const openLayers = () => act(async () => button("Layers")!.click())

describe("TeleopWorkspace", () => {
  it("drives from the page with no scene socket", async () => {
    fake.state = liveState({ owner: "page" })
    fake.scene = { link: "unavailable", status: null }
    await render({ sceneAvailable: true })
    await openLayers()
    expect(button("Plan move")).toBeDefined()
    expect(text("scene-status")).toBe("This robot doesn't build a 3D scene.")
    expect(fake.viewer?.scene).toBeNull()
    expect(fake.viewer?.followArm).toBeNull()
    // No scene, no picking on it.
    expect(container.querySelector('select[aria-label="Pick with"]')).toBeNull()
  })

  it("shows a gizmo per arm and plans every moved target in one move", async () => {
    fake.state = liveState({ owner: "page" })
    const fetchMock = vi.fn<(url: string, init?: RequestInit) => Promise<unknown>>(async () => ({
      ok: true,
      json: async () => ({ configured: false }),
    }))
    vi.stubGlobal("fetch", fetchMock)
    await render()
    const targets = fake.viewer?.targets as Record<string, JogPose | null>
    expect(Object.keys(targets)).toEqual(["left", "right"])
    const moveTarget = fake.viewer?.onTargetChange as (arm: string, pose: JogPose) => void
    const left: JogPose = { position: [0.4, 0.2, 0.1], quaternion: [0, 0, 0, 1] }
    const right: JogPose = { position: [0.4, -0.2, 0.1], quaternion: [0, 0, 0, 1] }
    await act(async () => {
      moveTarget("left", left)
      moveTarget("right", right)
    })
    expect((fake.viewer?.targets as Record<string, JogPose>).right).toEqual(right)
    await act(async () => button("Plan move")!.click())
    const plan = fetchMock.mock.calls.find(([url]) => String(url).endsWith("/api/jog/plan"))
    expect(JSON.parse(String(plan?.[1]?.body))).toEqual({ reach: true, targets: { left, right } })
  })

  it("shows only the ball until the operator picks other handles", async () => {
    fake.state = liveState({ owner: "page" })
    await render()
    expect(fake.viewer?.handles).toBe("ball")
    const select = container.querySelector<HTMLSelectElement>('select[aria-label="Handles"]')!
    await act(async () => {
      select.value = "rings"
      select.dispatchEvent(new Event("change", { bubbles: true }))
    })
    expect(fake.viewer?.handles).toBe("rings")
    expect(localStorage.getItem("axolTeleopGizmoHandles")).toBe("rings")
  })

  it("fills gaps with the wrist cameras and shows the scan's progress", async () => {
    fake.state = liveState({ owner: "page" })
    const wrist: SceneCameraStatus = {
      slot: "left_arm",
      name: "ZED X Nano",
      depth: true,
      state: "live",
      message: null,
      fps: 10,
      skipped: { moving: 0, stale: 0 },
    }
    fake.scene = {
      link: "open",
      status: {
        type: "status",
        state: "live",
        message: null,
        frame: "base",
        epoch: 1,
        mapEpoch: null,
        voxel: 0.02,
        fineVoxel: 0.01,
        chunk: 32,
        voxels: 2500,
        memoryMB: 1,
        pose: { source: "fixed", quality: "ok" },
        cameras: [wrist],
        sessionS: 12,
      },
    }
    await render({ sceneAvailable: true })
    await openLayers()
    const fetchMock = vi.fn<(url: string, init?: RequestInit) => Promise<unknown>>(async () => ({
      ok: true,
      json: async () => ({ started: true }),
    }))
    vi.stubGlobal("fetch", fetchMock)
    await act(async () => button("Fill gaps")!.click())
    expect(fetchMock.mock.calls.some(([url]) => String(url).endsWith("/api/jog/scan"))).toBe(true)
    fake.state = liveState({
      owner: "page",
      scan: { state: "moving", view: 1, views: 3 },
    })
    await render({ sceneAvailable: true })
    expect(container.querySelector('[aria-label="Scan status"]')?.textContent).toBe(
      "Moving to view 1 of 3…"
    )
    expect(button("Fill gaps")).toBeUndefined()
    const before = fake.cancelled
    await act(async () => button("Stop scan")!.click())
    expect(fake.cancelled).toBe(before + 1)
  })

  it("shows the scene with picking once the socket is live", async () => {
    fake.state = liveState({ owner: "page" })
    fake.scene = {
      link: "open",
      status: {
        type: "status",
        state: "live",
        message: null,
        frame: "base",
        epoch: 1,
        mapEpoch: null,
        voxel: 0.02,
        fineVoxel: 0.01,
        chunk: 32,
        voxels: 2500,
        memoryMB: 1,
        pose: { source: "fixed", quality: "ok" },
        cameras: [],
        sessionS: 12,
      },
    }
    await render({ sceneAvailable: true })
    await openLayers()
    expect(fake.sceneEnabled.at(-1)).toBe(true)
    expect(text("scene-status")).toBe("Live from 0 cameras · 3 k points")
    // Picking is on with the scene: no button to press first.
    const scene = fake.viewer?.scene as { frame: string; picking: boolean; age: string }
    expect(scene).toMatchObject({ frame: "base", picking: true, age: "all" })
    const pickWith = container.querySelector<HTMLSelectElement>('select[aria-label="Pick with"]')!
    expect(pickWith.value).toBe("closest")
    // A click on the scene plans the move there at once, with the arm on
    // the point's side.
    const fetchMock = vi.fn<(url: string, init?: RequestInit) => Promise<unknown>>(async () => ({
      ok: true,
      json: async () => ({ id: 9 }),
    }))
    vi.stubGlobal("fetch", fetchMock)
    const onPick = (fake.viewer?.scene as { onPick: (hit: unknown) => void }).onPick
    await act(async () =>
      onPick({
        point: [0.5, 0.1, 0.2],
        normal: [0, 0, 1],
        T_torso_scene: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0],
        source: "server",
      })
    )
    const plan = fetchMock.mock.calls.find(([url]) => String(url).endsWith("/api/jog/plan"))
    const body = JSON.parse(String(plan?.[1]?.body))
    expect(Object.keys(body.targets)).toEqual(["left"])
    // The gripper opens all the way on the way there, 10 cm above the point.
    expect(body.grips).toEqual({ left: 1 })
    expect(body.targets.left.position[2]).toBeCloseTo(0.3, 6)
    expect(slider("Stop before the point")?.value).toBe("10")
    expect(slider("Open gripper to")?.value).toBe("100")
    // Setting an angle turns the wrist there, and plans the move again.
    fetchMock.mockClear()
    const setAngle = document.querySelector<HTMLInputElement>('input[aria-label="Set the angle"]')!
    await act(async () => setAngle.click())
    expect(slider("Angle")?.value).toBe("0")
    const again = fetchMock.mock.calls.find(([url]) => String(url).endsWith("/api/jog/plan"))
    expect(JSON.parse(String(again?.[1]?.body)).grips).toEqual({ left: 1 })
    // A point on the right goes to the right arm.
    fetchMock.mockClear()
    const pickNow = (fake.viewer?.scene as { onPick: (hit: unknown) => void }).onPick
    await act(async () =>
      pickNow({
        point: [0.5, -0.2, 0.2],
        normal: [0, 0, 1],
        T_torso_scene: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0],
        source: "server",
      })
    )
    const right = fetchMock.mock.calls.find(([url]) => String(url).endsWith("/api/jog/plan"))
    expect(JSON.parse(String(right?.[1]?.body)).grips).toEqual({ right: 1 })
    // Pick with: Left arm keeps the left arm wherever the point is.
    await act(async () => {
      pickWith.value = "left"
      pickWith.dispatchEvent(new Event("change", { bubbles: true }))
    })
    fetchMock.mockClear()
    const pickLeft = (fake.viewer?.scene as { onPick: (hit: unknown) => void }).onPick
    await act(async () =>
      pickLeft({
        point: [0.5, -0.2, 0.2],
        normal: [0, 0, 1],
        T_torso_scene: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0],
        source: "server",
      })
    )
    const left = fetchMock.mock.calls.find(([url]) => String(url).endsWith("/api/jog/plan"))
    expect(JSON.parse(String(left?.[1]?.body)).grips).toEqual({ left: 1 })
  })

  it("says when the scene blocks a plan, and plans through it with Avoid scene off", async () => {
    fake.state = liveState({ owner: "page" })
    fake.scene = {
      link: "open",
      status: {
        type: "status",
        state: "live",
        message: null,
        frame: "base",
        epoch: 1,
        mapEpoch: null,
        voxel: 0.02,
        fineVoxel: 0.01,
        chunk: 32,
        voxels: 2500,
        memoryMB: 1,
        pose: { source: "fixed", quality: "ok" },
        cameras: [],
        sessionS: 12,
      },
    }
    await render({ sceneAvailable: true })
    await openLayers()
    const pose: JogPose = { position: [0.5, 0.1, 0.2], quaternion: [0, 0, 0, 1] }
    const part = {
      target: pose,
      reached: pose,
      reachable: false,
      positionError: 0.12,
      orientationError: 0,
      joints: [0, 0, 0, 0, 0, 0, 0],
      start: [0, 0, 0, 0, 0, 0, 0],
      path: [],
      blocked: true,
    }
    const fetchMock = vi.fn<(url: string, init?: RequestInit) => Promise<unknown>>(async () => ({
      ok: true,
      json: async () => ({
        id: 9,
        arm: "left",
        ...part,
        arms: { left: part },
        duration: 2,
        avoided: true,
      }),
    }))
    vi.stubGlobal("fetch", fetchMock)
    const moveTarget = fake.viewer?.onTargetChange as (arm: string, pose: JogPose) => void
    await act(async () => moveTarget("left", pose))
    await act(async () => button("Plan move")!.click())
    const bodies = () =>
      fetchMock.mock.calls
        .filter(([url]) => String(url).endsWith("/api/jog/plan"))
        .map(([, init]) => JSON.parse(String(init?.body)))
    expect(bodies().at(-1)).not.toHaveProperty("avoidScene")
    const restBodies = () =>
      fetchMock.mock.calls
        .filter(([url]) => String(url).endsWith("/api/jog/rest"))
        .map(([, init]) => JSON.parse(String(init?.body)))
    await act(async () => button("Go to rest")!.click())
    expect(restBodies().at(-1)).not.toHaveProperty("avoidScene")
    expect(container.textContent).toContain(
      "Closest pose clear of the scene is 120 mm and 0° from the target. Move the target, or turn off Avoid scene."
    )
    const avoid = container.querySelector<HTMLButtonElement>(
      'button[role="switch"][aria-label="Avoid scene"]'
    )!
    expect(avoid.getAttribute("aria-checked")).toBe("true")
    await act(async () => avoid.click())
    expect(avoid.getAttribute("aria-checked")).toBe("false")
    expect(localStorage.getItem("axolTeleopAvoidScene")).toBe("0")
    // The old plan was made with the scene: it is gone.
    expect(container.textContent).not.toContain("Closest pose clear of the scene")
    await act(async () => button("Plan move")!.click())
    expect(bodies().at(-1)).toMatchObject({ avoidScene: false })
    await act(async () => button("Go to rest")!.click())
    expect(restBodies().at(-1)).toMatchObject({ avoidScene: false })
  })

  it("draws the live view and earlier views without any video, and remembers turning them off", async () => {
    fake.state = liveState({ owner: "page" })
    fake.scene = {
      link: "open",
      status: {
        type: "status",
        state: "live",
        message: null,
        frame: "base",
        epoch: 1,
        mapEpoch: null,
        voxel: 0.02,
        fineVoxel: 0.01,
        chunk: 32,
        voxels: 2500,
        memoryMB: 1,
        pose: { source: "fixed", quality: "ok" },
        cameras: [],
        sessionS: 12,
      },
    }
    fake.feeds = []
    await render({ sceneAvailable: true })
    const scene = () => fake.viewer?.scene as { live: boolean; views: boolean }
    expect(scene().live).toBe(true)
    expect(scene().views).toBe(true)
    await openLayers()
    const chip = button("Live view")!
    expect(chip.getAttribute("aria-pressed")).toBe("true")
    await act(async () => chip.click())
    expect(scene().live).toBe(false)
    expect(localStorage.getItem("axolTeleopShowLive")).toBe("0")
    expect(button("Snapshots")).toBeFalsy()
    const earlier = button("Earlier views")!
    expect(earlier.getAttribute("aria-pressed")).toBe("true")
    await act(async () => earlier.click())
    expect(scene().views).toBe(false)
    expect(localStorage.getItem("axolTeleopShowEarlierViews")).toBe("0")
    // The choices hold on the next visit.
    act(() => root.unmount())
    root = createRoot(container)
    await render({ sceneAvailable: true })
    expect(scene().live).toBe(false)
    expect(scene().views).toBe(false)
  })

  it("leaves the scene off on a host that doesn't build one", async () => {
    fake.state = liveState()
    await render({ sceneAvailable: false })
    expect(fake.sceneEnabled.every((on) => !on)).toBe(true)
    expect(button("Plan move")).toBeDefined()
  })

  it("moves the remembered tab over from the Jog page", async () => {
    localStorage.setItem("axolJogTab", "jog")
    fake.state = liveState()
    await render()
    const selected = container.querySelector('[role="tab"][aria-selected="true"]')
    expect(selected?.textContent).toBe("Jog")
    expect(localStorage.getItem("axolTeleopTab")).toBe("jog")
    expect(localStorage.getItem("axolJogTab")).toBeNull()
  })

  it("keeps Navigate on Axol on Jelly with a lidar, and asks for a saved map", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async () => ({ ok: true, json: async () => ({ configured: true, maps: [] }) }))
    )
    fake.mapStatus = { source: null, updating: false, points: 0, nav: null, save: null }
    fake.state = liveState()
    await render({ simRobot: { model: "mobile", gripper: "parallel", jelly: "v1" } })
    const tab = [...container.querySelectorAll<HTMLButtonElement>('[role="tab"]')].find(
      (t) => t.textContent === "Navigate"
    )
    expect(tab).toBeDefined()
    await act(async () => tab!.click())
    expect(text("nav-setup")).toContain("Choose a saved map to drive to waypoints.")
    expect(text("nav-setup")).toContain("Press Reset map")
    // Opening Navigate shows the map.
    expect(localStorage.getItem("axolTeleopShowMap")).toBe("1")
    // The map's switch lives on Navigate, not under Layers.
    const mapSwitch = () =>
      container.querySelector<HTMLButtonElement>('section[aria-label="Map"] button[aria-pressed]')
    expect(mapSwitch()?.textContent).toContain("Map")
    await act(async () => mapSwitch()!.click())
    expect(localStorage.getItem("axolTeleopShowMap")).toBe("0")
    expect(container.querySelector('[role="tabpanel"]')?.textContent).toContain(
      "Turn on the map to drive to waypoints."
    )
    await openLayers()
    const layers = container.querySelector('[role="group"][aria-label="Layers"]')
    expect(layers?.textContent).toContain("Scan")
    expect(layers?.textContent).not.toContain("Map")
  })

  it("keeps the map's Go here to the Navigate tab, and the arm targets off it", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async () => ({ ok: true, json: async () => ({ configured: true, maps: [] }) }))
    )
    localStorage.setItem("axolTeleopShowMap", "1")
    fake.mapStatus = {
      source: "office",
      updating: false,
      points: 100,
      save: null,
      nav: { ...IDLE_NAV, state: "idle", localization: { state: "ok", match: 0.9 } },
    }
    fake.state = liveState({ owner: "page" })
    await render({ simRobot: { model: "mobile", gripper: "parallel", jelly: "v1" } })
    const navOf = () => (fake.viewer?.lidar as { nav: NavLayerInput } | null)?.nav
    // Arm tab: the map shows, but a click on it doesn't place Go here.
    expect(fake.viewer?.armControls).toBe(true)
    expect(navOf()?.clickGo).toBe(false)
    const tab = (name: string) =>
      [...container.querySelectorAll<HTMLButtonElement>('[role="tab"]')].find(
        (t) => t.textContent === name
      )!
    await act(async () => tab("Navigate").click())
    expect(fake.viewer?.armControls).toBe(false)
    expect(navOf()?.clickGo).toBe(true)
    await act(async () => navOf()!.onClickGo(1, 2))
    expect(navOf()?.draft).toMatchObject({ x: 1, y: 2 })
    // Back on the Arm tab, the spot is gone.
    await act(async () => tab("Arm").click())
    expect(navOf()?.draft).toBeNull()
    expect(navOf()?.clickGo).toBe(false)
  })

  it("shows the page's toolbar items, its settings and what it says while idle", async () => {
    fake.state = liveState({ owner: "page" })
    const settings = vi.fn((live: unknown) => (
      <span data-testid="page-settings">{live ? "live" : "saved only"}</span>
    ))
    await render({
      toolbarStart: <span data-testid="run">Ready</span>,
      toolbarEnd: <span data-testid="health">Motors OK</span>,
      settings,
    })
    expect(text("run")).toBe("Ready")
    expect(text("health")).toBe("Motors OK")
    // The popover holds the page's settings, with the live ones while running.
    expect(container.querySelector('[data-testid="page-settings"]')).toBeNull()
    await act(async () => button("Settings")!.click())
    expect(text("page-settings")).toBe("live")
    expect(container.querySelector('[data-testid="idle-hint"]')).toBeNull()

    // With no run, the view says what the page tells it to.
    fake.state = null
    await render({ session: null, settings, idleHint: "Axol isn't answering. Turn on its power." })
    expect(text("idle-hint")).toBe("Axol isn't answering. Turn on its power.")
    expect(text("page-settings")).toBe("saved only")
    expect(button("Stop motion")).toBeUndefined()
  })

  it("tells the page when the IK solver is ready", async () => {
    const onSolverReady = vi.fn()
    fake.state = liveState({ ready: false })
    await render({ onSolverReady })
    expect(onSolverReady).toHaveBeenLastCalledWith(false)
    fake.state = liveState({ ready: true })
    await render({ onSolverReady })
    expect(onSolverReady).toHaveBeenLastCalledWith(true)
  })

  it("fills the window, and Esc stops motion", async () => {
    fake.state = liveState({ owner: "page", execution: { id: 1, arm: "left", progress: 0.3 } })
    await render()
    const layout = () => container.querySelector('[data-testid="teleop-layout"]')!
    expect(layout().className).toContain("fixed")
    expect(document.body.style.overflow).toBe("hidden")
    expect(button("Stop motion")).toBeDefined()
    expect(container.querySelector('[role="tablist"][aria-label="Controls"]')).not.toBeNull()

    await act(async () => {
      window.dispatchEvent(new KeyboardEvent("keydown", { key: "Escape" }))
    })
    expect(fake.cancelled).toBe(1)

    // The dock folds to its tabs and comes back.
    await act(async () =>
      container.querySelector<HTMLButtonElement>('[aria-label="Hide controls"]')!.click()
    )
    expect(button("Plan move")).toBeUndefined()
    await act(async () =>
      container.querySelector<HTMLButtonElement>('[aria-label="Show controls"]')!.click()
    )
    expect(button("Plan move")).toBeDefined()
  })

  it("looks from a camera the robot has, and falls back to Free", async () => {
    localStorage.setItem("axolTeleopViewFrom", "left_wrist")
    fake.state = liveState()
    await render()
    const select = () =>
      container.querySelector<HTMLSelectElement>('select[aria-label="View from"]')
    // Until the model has loaded, there are no cameras to look from.
    expect(select()).toBeNull()
    expect(fake.viewer?.viewCamera).toBeNull()

    // A model with a head camera only: the remembered wrist isn't offered.
    await act(async () =>
      (fake.viewer!.onCameraLinks as (links: string[]) => void)([
        "root",
        "head_camera_left_optical",
      ])
    )
    expect([...select()!.options].map((o) => o.textContent)).toEqual(["Free", "Head camera"])
    expect(select()!.value).toBe("free")
    expect(fake.viewer?.viewCamera).toBeNull()

    // With the wrist cameras, the remembered choice comes back.
    await act(async () =>
      (fake.viewer!.onCameraLinks as (links: string[]) => void)([
        "head_camera_left_optical",
        "left_wrist_camera_optical",
        "right_wrist_camera_optical",
      ])
    )
    expect(select()!.value).toBe("left_wrist")
    const camera = fake.viewer?.viewCamera as { link: string; fov: () => [number, number] }
    expect(camera.link).toBe("left_wrist_camera_optical")
    expect(camera.fov()).toEqual([100, 70])

    // Orbiting by hand goes back to Free, and that is remembered.
    await act(async () => (fake.viewer!.onViewFree as () => void)())
    expect(select()!.value).toBe("free")
    expect(fake.viewer?.viewCamera).toBeNull()
    expect(localStorage.getItem("axolTeleopViewFrom")).toBe("free")
  })

  it("offers only the cameras set up on a real robot", async () => {
    fake.state = liveState({ mode: "hardware" })
    await render({ sim: false, cameraSlots: ["overhead"] })
    await act(async () =>
      (fake.viewer!.onCameraLinks as (links: string[]) => void)([
        "head_camera_left_optical",
        "left_wrist_camera_optical",
        "right_wrist_camera_optical",
      ])
    )
    const select = container.querySelector<HTMLSelectElement>('select[aria-label="View from"]')!
    expect([...select.options].map((o) => o.textContent)).toEqual(["Free", "Head camera"])
    // No video in the test: the toolbar says the cameras are on their way.
    expect(container.textContent).toContain("Waiting for cameras")
  })
})

const headState = (part: Partial<JogHeadState> = {}): JogHeadState => ({
  pan: 0.1,
  tilt: -0.2,
  targetPan: 0.1,
  targetTilt: -0.2,
  limits: { pan: [-1.3, 1.3], tilt: [-0.96, 0.61] },
  powered: true,
  fault: null,
  ...part,
})

describe("the head", () => {
  const tabNames = () => [...container.querySelectorAll('[role="tab"]')].map((t) => t.textContent)
  const openHead = async () => {
    const tab = [...container.querySelectorAll<HTMLButtonElement>('[role="tab"]')].find(
      (t) => t.textContent === "Head"
    )!
    await act(async () => tab.click())
  }

  it("has a tab only where one is attached", async () => {
    fake.state = liveState({ owner: "page" })
    await render()
    expect(tabNames()).not.toContain("Head")
  })

  it("waits for the motors", async () => {
    fake.state = liveState({ owner: "page", head: headState({ powered: false }) })
    await render()
    await openHead()
    expect(button("Left")!.disabled).toBe(true)
    expect(button("Look straight ahead")!.disabled).toBe(true)
    expect(container.textContent).toContain("Turn on Motors to move the head.")
  })

  it("turns with the motors on", async () => {
    fake.state = liveState({ owner: "page", head: headState() })
    await render()
    await openHead()
    expect(button("Left")!.disabled).toBe(false)
    expect(button("Look straight ahead")!.disabled).toBe(false)
  })
})

describe("held controls", () => {
  const onJelly = {
    simRobot: { model: "mobile", gripper: "parallel", jelly: "v1" },
  } as const
  const moving = () =>
    fake.hold.current.lift !== 0 ||
    (fake.hold.current.head ?? []).some((v) => v !== 0) ||
    fake.hold.current.drive.some((v) => v !== 0) ||
    Object.values(fake.hold.current.arms ?? {}).some((twist) => twist.some((v) => v !== 0))
  const press = (el: Element, type: string) => {
    // The pad reads the direction from its size, which jsdom doesn't lay out.
    el.getBoundingClientRect = () => new DOMRect(0, 0, 200, 200)
    const event = new MouseEvent(type, {
      bubbles: true,
      cancelable: true,
      clientX: 40,
      clientY: 10,
    })
    Object.defineProperty(event, "pointerId", { value: 1 })
    el.dispatchEvent(event)
    return event
  }
  const tab = (name: string) =>
    [...container.querySelectorAll<HTMLButtonElement>('[role="tab"]')].find(
      (t) => t.textContent === name
    )!

  beforeEach(() => {
    Element.prototype.setPointerCapture = () => {}
    fake.state = liveState({
      owner: "page",
      base: { x: 0, y: 0, yaw: 0, velocity: [0, 0, 0] },
      lift: { raised: 0.5, velocity: 0 },
      head: headState(),
    } as Partial<JogState>)
  })

  const CONTROLS = [
    ["Lift", () => button("Raise")!],
    ["Head", () => button("Left")!],
    ["Drive", () => button("Turn left")!],
    ["Drive", () => container.querySelector('[aria-label="Drive pad"]')!],
    ["Jog", () => container.querySelector('[aria-label="Jog X plus"]')!],
  ] as const

  it("stop when a second finger switches the tab or folds the controls", async () => {
    await render(onJelly)
    for (const [name, control] of CONTROLS) {
      await act(async () => tab(name).click())
      await act(async () => void press(control(), "pointerdown"))
      expect(moving(), name).toBe(true)
      await act(async () => tab("Arm").click())
      expect(moving(), name).toBe(false)

      await act(async () => tab(name).click())
      await act(async () => void press(control(), "pointerdown"))
      expect(moving(), name).toBe(true)
      const fold = container.querySelector<HTMLButtonElement>('[aria-label="Hide controls"]')!
      await act(async () => fold.click())
      expect(moving(), name).toBe(false)
    }
  })

  it("stop on release, on cancel and when the window loses focus", async () => {
    await render(onJelly)
    for (const [name, control] of CONTROLS) {
      await act(async () => tab(name).click())
      for (const end of ["pointerup", "pointercancel"]) {
        await act(async () => void press(control(), "pointerdown"))
        expect(moving(), `${name} ${end}`).toBe(true)
        await act(async () => void press(control(), end))
        expect(moving(), `${name} ${end}`).toBe(false)
      }
      await act(async () => void press(control(), "pointerdown"))
      await act(async () => void window.dispatchEvent(new Event("blur")))
      expect(moving(), `${name} blur`).toBe(false)
      await act(async () => void press(control(), "pointerup"))
    }
  })

  it("open no menu on a long press", async () => {
    await render(onJelly)
    await act(async () => tab("Lift").click())
    let event!: Event
    await act(async () => void (event = press(button("Raise")!, "contextmenu")))
    expect(event.defaultPrevented).toBe(true)
  })
})

it("keeps Stop motion and the page's own controls on the toolbar, not in a menu", async () => {
  fake.state = liveState()
  await render({ toolbarStart: <button type="button">Motors</button> })
  const bar = button("Stop motion")!.parentElement!.parentElement!
  expect(bar.contains(button("Motors")!)).toBe(true)
  // Above the chat and the controls, which may reach under it.
  expect(bar.className).toContain("z-30")
  // On a small screen they come first.
  expect(button("Stop motion")!.className).toContain("compact:order-first")
})

describe("the toolbar on a narrow window", () => {
  const cameras = ["head_camera_left_optical"]
  /** Text a step of the toolbar hides, for the eye (`hidden`) or down to an icon (`sr-only`). */
  const givesUp = (el: Element) => /bar-\w+:(hidden|sr-only)/.test(el.className)

  it("keeps a name and a tooltip on every button that turns into an icon", async () => {
    fake.state = liveState({ mode: "hardware" })
    fake.feeds = [{ name: "overhead", stream: {} as MediaStream, leftHalf: false }]
    await render({
      sim: false,
      sceneAvailable: true,
      cameraSlots: ["overhead"],
      settings: () => null,
    })
    await act(async () => (fake.viewer!.onCameraLinks as (links: string[]) => void)(cameras))
    for (const name of ["Layers", "Hide cameras", "Settings"]) {
      const label = [...button(name)!.querySelectorAll("span")].find((s) => s.textContent === name)!
      expect(label.className, name).toContain("bar-icons:sr-only")
      expect(button(name)!.title, name).not.toBe("")
    }
    const view = container.querySelector('select[aria-label="View from"]')!
    expect(view.closest("label")!.title).not.toBe("")
  })

  it("never shortens Stop motion, and puts it first when the toolbar wraps", async () => {
    fake.state = liveState()
    await render()
    const stop = button("Stop motion")!
    expect(givesUp(stop)).toBe(false)
    expect(stop.className).toContain("bar-flow:order-first")
    // Only the key hint goes.
    expect([...stop.querySelectorAll("*")].filter(givesUp).map((e) => e.textContent)).toEqual([
      "Esc",
    ])
  })
})
