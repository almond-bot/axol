// @vitest-environment jsdom
import { act } from "react"
import { createRoot, type Root } from "react-dom/client"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"

import type { SettingsField, SettingsSnapshot, UpdateStatus } from "@/lib/supervisor"

const detect = vi.fn(async () => ({
  devices: [{ serial: 101, model: "ZED X Mini", kind: "stereo" }],
  error: null,
}))
vi.mock("@/lib/supervisor", async (importOriginal) => ({
  ...(await importOriginal<typeof import("@/lib/supervisor")>()),
  detectCameras: () => detect(),
}))

import { optionLabel, robotSettingFields, TeleopSettings } from "./teleop-settings"

const field = (patch: Partial<SettingsField> & { key: string }): SettingsField => ({
  label: patch.key,
  type: "boolean",
  help: "",
  options: null,
  default: null,
  ui: {},
  targets: {},
  ...patch,
})

const snapshot = (patch: Partial<SettingsSnapshot> = {}): SettingsSnapshot => ({
  values: { "axol.gripper": "parcel_v1" },
  cameras: { serials: { overhead: "999", left_arm: "", right_arm: "" } },
  robotModel: "owl",
  schema: [
    {
      key: "robot",
      label: "Robot",
      description: "",
      settings: [
        field({
          key: "kinematics.mount",
          label: "Mount",
          type: "select",
          options: ["classic", "standalone", "ox_cart", "owl"],
        }),
        field({
          key: "axol.gripper",
          label: "Gripper",
          type: "select",
          options: ["parallel", "parcel_v1", "parcel_v2"],
          default: "parallel",
        }),
        field({
          key: "axol.wrist_camera",
          label: "Wrist camera",
          type: "select",
          options: ["zed_x_one_s", "zed_x_nano"],
        }),
        field({
          key: "axol.left_stiffness",
          label: "Left arm stiffness",
          type: "number",
          default: 1,
          ui: { widget: "slider", min: 0.2, max: 1, step: 0.05 },
        }),
        field({ key: "teleop.park_to_zero", label: "Park to zero on stop", default: true }),
        field({ key: "gravity.kd", label: "Gravity compensation damping (kd)", type: "number" }),
      ],
    },
    {
      key: "jelly",
      label: "Jelly",
      description: "",
      settings: [
        field({ key: "jelly.design", label: "Jelly type", type: "select", options: ["v1", "v2"] }),
        field({ key: "jelly.wheels", label: "Jelly wheels", default: true }),
      ],
    },
  ],
  advancedSchema: [],
  ...patch,
})

const update = (patch: Partial<UpdateStatus> = {}): UpdateStatus => ({
  enabled: true,
  channel: "release",
  version: "0.2.55",
  remoteVersion: "0.2.56",
  updateAvailable: true,
  idle: true,
  state: "idle",
  phase: null,
  error: null,
  ...patch,
})

let container: HTMLDivElement
let root: Root

beforeEach(() => {
  ;(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true
  container = document.createElement("div")
  document.body.appendChild(container)
  root = createRoot(container)
  localStorage.clear()
  detect.mockClear()
})

afterEach(() => {
  act(() => root.unmount())
  container.remove()
  vi.useRealTimers()
})

const handlers = () => ({
  onSave: vi.fn(),
  onRestart: vi.fn(),
  onUpdate: vi.fn(),
  onSwitchChannel: vi.fn(),
  onPower: vi.fn(),
})

async function render(props: Partial<Parameters<typeof TeleopSettings>[0]> = {}) {
  const calls = handlers()
  await act(async () =>
    root.render(
      <TeleopSettings
        session={<span data-testid="live">live settings</span>}
        snapshot={snapshot()}
        running
        needsRestart={false}
        busy={false}
        info={{
          hostname: "axol",
          lanIp: "10.0.0.5",
          viewerPort: 8002,
          vrPort: 8000,
          version: "0.2.55",
        }}
        update={null}
        {...calls}
        {...props}
      />
    )
  )
  return calls
}

const tab = (name: string) =>
  [...container.querySelectorAll<HTMLButtonElement>('[role="tab"]')].find(
    (b) => b.textContent === name
  )
const open = (name: string) => act(async () => tab(name)!.click())
const button = (name: string) =>
  [...container.querySelectorAll("button")].find((b) => b.textContent?.trim().startsWith(name))
const select = (label: string) =>
  container.querySelector<HTMLSelectElement>(`select[aria-label="${label}"]`)
const choices = (label: string) => [...select(label)!.options].map((o) => o.textContent)
const choose = (label: string, value: string) =>
  act(async () => {
    const el = select(label)!
    el.value = value
    el.dispatchEvent(new Event("change", { bubbles: true }))
  })

describe("robotSettingFields", () => {
  it("offers the mount without Jelly, and Jelly's settings on Jelly", () => {
    const keys = (model: "owl" | "mobile") =>
      robotSettingFields(snapshot(), model).map((f) => f.key)
    expect(keys("owl")).toEqual([
      "kinematics.mount",
      "axol.gripper",
      "axol.wrist_camera",
      "axol.left_stiffness",
      "teleop.park_to_zero",
    ])
    expect(keys("mobile")).toEqual([
      "jelly.design",
      "jelly.wheels",
      "axol.gripper",
      "axol.wrist_camera",
      "axol.left_stiffness",
      "teleop.park_to_zero",
    ])
    expect(robotSettingFields(null, "owl")).toEqual([])
  })

  it("names options as the product does", () => {
    expect(optionLabel("zed_x_one_s")).toBe("ZED X One S")
    expect(optionLabel("ox_cart")).toBe("Axol on Ox Cart")
    expect(optionLabel("some_new_option")).toBe("Some new option")
  })
})

describe("TeleopSettings", () => {
  it("opens on the live session settings while Teleop runs", async () => {
    await render()
    expect(tab("Session")?.getAttribute("aria-selected")).toBe("true")
    expect(container.querySelector('[data-testid="live"]')).not.toBeNull()
  })

  it("leaves the Session tab out with no run", async () => {
    await render({ session: null, running: false })
    expect(tab("Session")).toBeUndefined()
    expect(tab("Robot")?.getAttribute("aria-selected")).toBe("true")
  })

  it("saves a robot setting as it changes", async () => {
    const calls = await render()
    await open("Robot")
    expect(select("Gripper")!.value).toBe("parcel_v1")
    // No mount saved yet: the menu asks for one.
    expect(select("Mount")!.value).toBe("")
    await act(async () => {
      const el = select("Mount")!
      el.value = "owl"
      el.dispatchEvent(new Event("change", { bubbles: true }))
    })
    expect(calls.onSave).toHaveBeenCalledWith({ values: { "kinematics.mount": "owl" } })
    await act(async () =>
      container.querySelector<HTMLButtonElement>('[aria-label="Park to zero on stop"]')!.click()
    )
    expect(calls.onSave).toHaveBeenLastCalledWith({ values: { "teleop.park_to_zero": false } })
    // Settings outside the short list stay out.
    expect(container.textContent).not.toContain("Gravity compensation")
  })

  it("chooses the Jelly, the gripper and the wrist camera on Axol on Jelly", async () => {
    const calls = await render({
      snapshot: snapshot({
        robotModel: "mobile",
        values: { "axol.gripper": "parallel", "jelly.design": "v1" },
      }),
    })
    await open("Robot")
    // Jelly is attached, so Axol on Jelly replaces the mount.
    expect(select("Mount")).toBeNull()
    expect(choices("Jelly type")).toEqual(["Jelly v1", "Jelly v2"])
    expect(choices("Gripper")).toEqual(["Parallel", "Parcel v1", "Parcel v2"])
    expect(choices("Wrist camera")).toEqual(["Choose…", "ZED X One S", "ZED X Nano"])
    await choose("Jelly type", "v2")
    expect(calls.onSave).toHaveBeenLastCalledWith({ values: { "jelly.design": "v2" } })
    await choose("Gripper", "parcel_v2")
    expect(calls.onSave).toHaveBeenLastCalledWith({ values: { "axol.gripper": "parcel_v2" } })
    await choose("Wrist camera", "zed_x_nano")
    expect(calls.onSave).toHaveBeenLastCalledWith({ values: { "axol.wrist_camera": "zed_x_nano" } })
  })

  it("chooses the mount when Jelly is not attached", async () => {
    await render()
    await open("Robot")
    expect(choices("Mount")).toEqual([
      "Choose…",
      "Axol Legacy",
      "Axol Standalone",
      "Axol on Ox Cart",
      "Axol on Owl Mount",
    ])
    expect(select("Jelly type")).toBeNull()
  })

  it("saves a slider once it settles", async () => {
    vi.useFakeTimers()
    const calls = await render()
    await open("Robot")
    const range = container.querySelector<HTMLInputElement>(
      'input[type="range"][aria-label="Left arm stiffness"]'
    )!
    const set = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value")!.set!
    await act(async () => {
      set.call(range, "0.5")
      range.dispatchEvent(new Event("input", { bubbles: true }))
      set.call(range, "0.6")
      range.dispatchEvent(new Event("input", { bubbles: true }))
    })
    expect(calls.onSave).not.toHaveBeenCalled()
    await act(async () => vi.advanceTimersByTime(500))
    expect(calls.onSave).toHaveBeenCalledTimes(1)
    expect(calls.onSave).toHaveBeenCalledWith({ values: { "axol.left_stiffness": 0.6 } })
  })

  it("offers to restart Teleop after a saved setting changed", async () => {
    const calls = await render({ needsRestart: true })
    // Live settings apply by themselves: no restart on that tab.
    expect(button("Restart Teleop")).toBeUndefined()
    await open("Robot")
    expect(container.textContent).toContain("Restart Teleop to use the new settings.")
    await act(async () => button("Restart Teleop")!.click())
    expect(calls.onRestart).toHaveBeenCalledTimes(1)
  })

  it("waits for Teleop to stop before it looks for cameras", async () => {
    await render()
    await open("Cameras")
    expect(detect).not.toHaveBeenCalled()
    expect(container.textContent).toContain(
      "Teleop is using the cameras. Stop Teleop in the status menu to choose a different camera."
    )
    // The saved camera stays as it is, with no claim that it is missing.
    expect(select("Head camera")!.selectedOptions[0].textContent).toBe("999")
    expect(button("Look again")).toBeUndefined()
  })

  it("assigns a found camera to a place and keeps the rest of the setup", async () => {
    const calls = await render({ session: null, running: false })
    await open("Cameras")
    expect(container.textContent).toContain("1 camera found.")
    // A saved serial that isn't plugged in stays visible.
    expect(select("Head camera")!.selectedOptions[0].textContent).toBe("999 (not found)")
    await act(async () => {
      const el = select("Left wrist camera")!
      el.value = "101"
      el.dispatchEvent(new Event("change", { bubbles: true }))
    })
    expect(calls.onSave).toHaveBeenCalledWith({
      cameras: { serials: { overhead: "999", left_arm: "101", right_arm: "" } },
    })
    await act(async () => button("Look again")!.click())
    expect(detect).toHaveBeenCalledTimes(2)
  })

  it("has a Calibration tab where the page offers calibration", async () => {
    await render()
    expect(tab("Calibration")).toBeUndefined()
    await render({ calibration: <span data-testid="calibration-list">Calibrate cameras</span> })
    await open("Calibration")
    expect(container.querySelector('[data-testid="calibration-list"]')).not.toBeNull()
  })

  it("shows the version, an update, and asks twice before powering down", async () => {
    const calls = await render({ update: update() })
    await open("System")
    expect(container.textContent).toContain("v0.2.55")
    expect(container.textContent).toContain("axol · 10.0.0.5")
    expect(container.textContent).toContain("v0.2.56 is available.")
    expect(container.querySelector('[data-testid="software-channel"]')?.textContent).toBe("Release")
    await act(async () => button("Update")!.click())
    expect(calls.onUpdate).toHaveBeenCalledTimes(1)

    await act(async () => button("Shut down")!.click())
    expect(calls.onPower).not.toHaveBeenCalled()
    await act(async () => button("Press again to shut down")!.click())
    expect(calls.onPower).toHaveBeenCalledWith("shutdown")
    await act(async () => button("Restart computer")!.click())
    await act(async () => button("Press again to restart")!.click())
    expect(calls.onPower).toHaveBeenLastCalledWith("restart")
  })

  it("warns in red when the update carries a safety fix", async () => {
    const calls = await render({
      update: update({
        safetyFixes: [
          {
            version: "0.2.59",
            title: "Jelly's lift could keep moving with the legs uneven.",
            action: "Don't use the lift until you update.",
            pr: 563,
            url: "https://github.com/almond-bot/axol/releases/tag/v0.2.59",
          },
        ],
      }),
    })
    await open("System")
    const alert = container.querySelector('[role="alert"]') as HTMLElement
    expect(alert).not.toBeNull()
    expect(alert.className).toContain("border-red-400")
    expect(alert.textContent).toContain("v0.2.56 is available.")
    expect(alert.textContent).toContain(
      "This update contains a safety fix. Update as soon as you can."
    )
    expect(alert.textContent).toContain(
      "v0.2.59: Jelly's lift could keep moving with the legs uneven. Don't use the lift until you update."
    )
    await act(async () => button("Update")!.click())
    expect(calls.onUpdate).toHaveBeenCalledTimes(1)

    await render({ update: update({ safetyFixes: [] }) })
    await open("System")
    expect(container.querySelector('[role="alert"]')).toBeNull()
    expect(container.textContent).not.toContain("safety fix")

    // On a branch, the update may not carry the fix.
    await render({
      update: update({
        channel: "branch",
        branch: "feature/x",
        commit: "1111111aaaa",
        safetyFixes: [
          {
            version: "0.2.59",
            title: "Jelly's lift could keep moving with the legs uneven.",
            action: "Don't use the lift until you update.",
            pr: 563,
            url: "https://github.com/almond-bot/axol/releases/tag/v0.2.59",
          },
        ],
      }),
    })
    await open("System")
    expect(container.textContent).toContain(
      "The installed version is missing a safety fix. The latest release has it, and a branch may not."
    )
    expect(container.textContent).not.toContain("This update contains")
  })

  it("offers the release to a branch install that is current but lacks a fix", async () => {
    const calls = await render({
      update: update({
        channel: "main",
        branch: "main",
        commit: "1111111aaaa",
        remoteCommit: "1111111aaaa",
        updateAvailable: false,
        safetyFixes: [
          {
            version: "0.2.59",
            title: "Jelly's lift could keep moving with the legs uneven.",
            action: "Don't use the lift until you update.",
            pr: 563,
            url: "https://github.com/almond-bot/axol/releases/tag/v0.2.59",
          },
        ],
      }),
    })
    await open("System")
    expect(container.textContent).toContain("v0.2.56 is the latest release.")
    expect(container.textContent).toContain(
      "This update contains a safety fix. Update as soon as you can."
    )
    expect(button("Update")).toBeUndefined()
    await act(async () => button("Switch to release")!.click())
    expect(calls.onSwitchChannel).toHaveBeenCalledWith({ channel: "release" })
    expect(calls.onUpdate).not.toHaveBeenCalled()

    // A release install that can't update itself: the warning, no button.
    await render({
      update: update({
        enabled: false,
        updateAvailable: false,
        safetyFixes: [
          {
            version: "0.2.59",
            title: "Jelly's lift could keep moving with the legs uneven.",
            action: "Don't use the lift until you update.",
            pr: 563,
            url: "https://github.com/almond-bot/axol/releases/tag/v0.2.59",
          },
        ],
      }),
    })
    await open("System")
    expect(container.textContent).toContain("This robot computer can't install updates itself.")
    expect(container.textContent).not.toContain("Switching stops Teleop")
    expect(button("Switch to release")).toBeUndefined()
    expect(button("Update")).toBeUndefined()

    // The same on a main install that can't update itself.
    await render({
      update: update({
        enabled: false,
        channel: "main",
        branch: "main",
        commit: "1111111aaaa",
        remoteCommit: "1111111aaaa",
        updateAvailable: false,
        safetyFixes: [
          {
            version: "0.2.59",
            title: "Jelly's lift could keep moving with the legs uneven.",
            action: "Don't use the lift until you update.",
            pr: 563,
            url: "https://github.com/almond-bot/axol/releases/tag/v0.2.59",
          },
        ],
      }),
    })
    await open("System")
    expect(container.textContent).toContain("This robot computer can't install updates itself.")
    expect(button("Switch to release")).toBeUndefined()
  })

  it("follows a switch or a bundle while it installs", async () => {
    const fix = (version: string) => ({
      version,
      title: `Fixed in ${version}.`,
      action: "Take care.",
      pr: null,
      url: `https://github.com/almond-bot/axol/releases/tag/v${version}`,
    })
    const fixes = [fix("0.2.52"), fix("0.2.59")]
    // A release install switching to a branch: the branch may not carry the fixes.
    await render({
      update: update({
        state: "updating",
        phase: "upgrading",
        target: "branch",
        targetBranch: "feature/x",
        safetyFixes: fixes,
      }),
    })
    await open("System")
    expect(container.textContent).toContain("Switching to feature/x. Upgrading…")
    expect(container.textContent).toContain(
      "The installed version is missing 2 safety fixes. The latest release has them, and a branch may not."
    )

    // An offline bundle at v0.2.55 carries the v0.2.52 fix only.
    await render({
      update: update({
        state: "updating",
        phase: "upgrading",
        target: "release",
        source: "bundle",
        targetVersion: "0.2.55",
        safetyFixes: fixes,
      }),
    })
    await open("System")
    expect(container.textContent).toContain("This update contains a safety fix.")
    expect(container.textContent).toContain("v0.2.52: Fixed in 0.2.52.")
    expect(container.textContent).not.toContain("v0.2.59")
  })

  it("shows an update's progress instead of the button", async () => {
    await render({ update: update({ state: "updating", phase: "provisioning" }) })
    await open("System")
    expect(container.textContent).toContain("Installing packages…")
    expect(button("Update")).toBeUndefined()
    expect(button("Shut down")!.disabled).toBe(true)
    expect(button("Change channel")!.disabled).toBe(true)
  })

  it("switches the channel from the System tab", async () => {
    const calls = await render({ update: update({ updateAvailable: false }) })
    await open("System")
    await act(async () => button("Change channel")!.click())
    await act(async () => button("Switch to main")!.click())
    expect(calls.onSwitchChannel).toHaveBeenCalledWith({ channel: "main" })
    expect(calls.onUpdate).not.toHaveBeenCalled()
  })

  it("shows the branch a robot follows, and its update", async () => {
    await render({
      update: update({ channel: "branch", branch: "feature/x", commit: "1111111aaaa" }),
    })
    await open("System")
    expect(container.querySelector('[data-testid="software-channel"]')?.textContent).toBe(
      "feature/x 1111111"
    )
    // The latest release is not what a branch's update installs.
    expect(container.textContent).toContain("An update is available on feature/x.")
    expect(container.textContent).not.toContain("v0.2.56 is available.")
  })

  it("names where a channel switch moves to while it installs", async () => {
    await render({ update: update({ state: "updating", phase: "upgrading", target: "main" }) })
    await open("System")
    expect(container.textContent).toContain("Switching to main. Upgrading…")
  })

  it("offers no channel on a robot computer that can't update itself", async () => {
    await render({ update: update({ enabled: false, updateAvailable: false }) })
    await open("System")
    expect(container.querySelector('[data-testid="software-channel"]')).toBeNull()
    expect(button("Change channel")).toBeUndefined()
  })
})
