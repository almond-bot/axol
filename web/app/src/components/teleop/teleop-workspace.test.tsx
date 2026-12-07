import { act, type ComponentProps } from "react"
import { createRoot, type Root } from "react-dom/client"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"

import type { HeadsetState, JogPose, JogState } from "@/lib/jog"
import type { SceneSnapshot } from "@/lib/scene-stream"
import type { SessionInfo } from "@/lib/supervisor"

const fake = vi.hoisted(() => ({
  state: null as JogState | null,
  scene: { link: "off", status: null } as SceneSnapshot,
  sceneEnabled: [] as boolean[],
  viewer: null as Record<string, unknown> | null,
  mapStatus: null as Record<string, unknown> | null,
}))

vi.mock("@/lib/jog", async (importOriginal) => ({
  ...(await importOriginal<typeof import("@/lib/jog")>()),
  useJogLink: () => ({
    state: fake.state,
    connected: true,
    error: null,
    preview: null,
    requestPreview: () => {},
  }),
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
    status: { state: "connecting", error: null, pointsPerSecond: 0, mount: null, color: null },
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
vi.mock("@/components/camera-feeds", () => ({ CameraFeeds: () => null }))
vi.mock("@/components/ui/toast", () => ({
  useToast: () => ({ success: vi.fn(), error: vi.fn() }),
}))
vi.mock("@/lib/supervisor", async (importOriginal) => ({
  ...(await importOriginal<typeof import("@/lib/supervisor")>()),
  fetchUsbStatus: async () => ({ installed: true, serial: null, state: "none", ready: false }),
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

const headset = (patch: Partial<HeadsetState> = {}): HeadsetState => ({
  connected: true,
  engaged: { left: false, right: false },
  owner: "none",
  poseAgeMs: 30,
  view: "controllers",
  ...patch,
})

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
        simRobot={{ model: "classic", gripper: "parallel", jelly: "standard" }}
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

const button = (name: string) =>
  [...container.querySelectorAll("button")].find((b) => b.textContent?.trim().startsWith(name))
const text = (id: string) => container.querySelector(`[data-testid="${id}"]`)?.textContent

describe("TeleopWorkspace", () => {
  it("drives from the page with no headset and no scene socket", async () => {
    fake.state = liveState({ owner: "page", headset: headset({ connected: false }) })
    fake.scene = { link: "unavailable", status: null }
    await render({ sceneAvailable: true })
    expect(text("headset-status")).toBe("Not connected")
    expect(text("owner-left")).toBe("Left: This page")
    expect(button("Plan move")).toBeDefined()
    expect(text("scene-status")).toBe("This robot doesn't build a 3D scene.")
    expect(fake.viewer?.scene).toBeNull()
    expect(fake.viewer?.followArm).toBeNull()
    // No scene, no picking on it.
    expect(button("Pick on scene")).toBeUndefined()
  })

  it("hands the arms to the headset and follows the gripper it drives", async () => {
    fake.state = liveState({
      owner: "headset",
      headset: headset({ owner: "headset", engaged: { left: false, right: true } }),
    })
    await render()
    expect(text("headset-status")).toBe("Driving right arm")
    expect(text("owner-right")).toBe("Right: Headset")
    expect(text("owner-left")).toBe("Left: Held by headset")
    expect(text("headset-driving")).toBe(
      "The headset is driving the arms. Release both grips to use this page."
    )
    expect(button("Plan move")).toBeUndefined()
    expect(fake.viewer?.followArm).toBe("right")
    expect(fake.viewer?.target).toBeNull()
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
        chunk: 32,
        voxels: 2500,
        memoryMB: 1,
        pose: { source: "fixed", quality: "ok" },
        cameras: [],
        sessionS: 12,
      },
    }
    await render({ sceneAvailable: true })
    expect(fake.sceneEnabled.at(-1)).toBe(true)
    expect(text("scene-status")).toBe("Live from 0 cameras · 3 k points")
    const scene = fake.viewer?.scene as { frame: string; picking: boolean; age: string }
    expect(scene).toMatchObject({ frame: "base", picking: false, age: "all" })
    await act(async () => button("Pick on scene")!.click())
    expect((fake.viewer?.scene as { picking: boolean }).picking).toBe(true)
    expect(button("Stop picking")).toBeDefined()
  })

  it("is the plain Jog page on a host without the Teleop page", async () => {
    fake.state = liveState()
    await render({ headsetSupported: false, sceneAvailable: true })
    expect(container.querySelector('[data-testid="headset-card"]')).toBeNull()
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
    await render({ simRobot: { model: "mobile", gripper: "parallel", jelly: "standard" } })
    const tab = [...container.querySelectorAll<HTMLButtonElement>('[role="tab"]')].find(
      (t) => t.textContent === "Navigate"
    )
    expect(tab).toBeDefined()
    await act(async () => tab!.click())
    expect(text("nav-setup")).toContain("Choose a saved map to drive to waypoints.")
    expect(text("nav-setup")).toContain("Press Reset map")
    // Opening Navigate shows the map.
    expect(localStorage.getItem("axolTeleopShowMap")).toBe("1")
  })
})
