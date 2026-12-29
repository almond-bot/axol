import { act } from "react"
import { createRoot, type Root } from "react-dom/client"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"

import type { UpdateStatus, UpdateTarget } from "@/lib/supervisor"
import { SoftwareChannel } from "./software-channel"

// Lets React's act() flush updates outside a test renderer.
;(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true

let root: Root
let container: HTMLDivElement

beforeEach(() => {
  container = document.createElement("div")
  document.body.appendChild(container)
  root = createRoot(container)
})

afterEach(() => {
  act(() => root.unmount())
  container.remove()
})

const status: UpdateStatus = {
  enabled: true,
  channel: "release",
  version: "0.2.41",
  commit: null,
  branch: null,
  remoteVersion: "0.2.41",
  remoteCommit: "abcdef0123",
  updateAvailable: false,
  idle: true,
  state: "idle",
  phase: null,
  error: null,
}

function render(
  update: UpdateStatus,
  onSwitch: (target: UpdateTarget) => void,
  {
    opRunning = false,
    updating = false,
    loadBranches = () => Promise.resolve(["main", "feature/x"]),
  }: { opRunning?: boolean; updating?: boolean; loadBranches?: () => Promise<string[]> } = {}
) {
  act(() =>
    root.render(
      <SoftwareChannel
        update={update}
        updating={updating}
        opRunning={opRunning}
        hostInstalling={false}
        onSwitch={onSwitch}
        loadBranches={loadBranches}
      />
    )
  )
}

const buttons = (label: string) =>
  [...container.querySelectorAll<HTMLButtonElement>("button")].filter(
    (b) => b.textContent === label
  )
const button = (label: string) => buttons(label).at(-1)!
const openDialog = () => act(() => button("Change channel").click())

function typeBranch(name: string) {
  const input = container.querySelector<HTMLInputElement>("#software-branch")!
  const setter = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value")!.set!
  act(() => {
    setter.call(input, name)
    input.dispatchEvent(new Event("input", { bubbles: true }))
  })
}

describe("SoftwareChannel", () => {
  it("starts on the other channel", () => {
    render(status, () => {})
    openDialog()
    expect(button("Switch to main")).toBeDefined()
    act(() => button("Cancel").click())
    render({ ...status, channel: "main", branch: "main" }, () => {})
    openDialog()
    expect(button("Switch to release")).toBeDefined()
  })

  it("offers no branches on a host that can't install one", () => {
    render({ ...status, branch: undefined }, () => {})
    openDialog()
    expect(button("Main")).toBeDefined()
    expect(button("Branch")).toBeUndefined()
  })

  it("shows what the switch installs, asks, then switches", () => {
    const onSwitch = vi.fn()
    render({ ...status, version: "0.2.44", remoteCommit: "2222222bbbb" }, onSwitch)
    openDialog()
    expect(container.textContent).toContain("v0.2.44 → main 2222222")
    const link = container.querySelector("a") as HTMLAnchorElement
    expect(link.textContent).toBe("View changes")
    expect(link.href).toBe("https://github.com/almond-bot/axol/compare/v0.2.44...main")
    expect(onSwitch).not.toHaveBeenCalled()
    act(() => button("Switch to main").click())
    expect(onSwitch).toHaveBeenCalledWith({ channel: "main" })
    expect(buttons("Cancel")).toHaveLength(0)
  })

  it("names the release it switches back to", () => {
    const onSwitch = vi.fn()
    render({ ...status, channel: "main", branch: "main", commit: "1111111aaaa" }, onSwitch)
    openDialog()
    expect(container.textContent).toContain("main 1111111 → v0.2.41")
    expect((container.querySelector("a") as HTMLAnchorElement).textContent).toBe("Release notes")
    act(() => button("Switch to release").click())
    expect(onSwitch).toHaveBeenCalledWith({ channel: "release" })
  })

  it("switches to a branch picked by name", async () => {
    const onSwitch = vi.fn()
    const loadBranches = vi.fn(() => Promise.resolve(["main", "feature/x"]))
    render({ ...status, version: "0.2.44" }, onSwitch, { loadBranches })
    openDialog()
    act(() => button("Branch").click())
    await act(async () => {})
    expect(loadBranches).toHaveBeenCalledTimes(1)
    expect(button("Switch to branch").disabled).toBe(true)
    typeBranch("feature/x")
    expect(container.textContent).toContain("v0.2.44 → feature/x")
    expect((container.querySelector("a") as HTMLAnchorElement).href).toBe(
      "https://github.com/almond-bot/axol/compare/v0.2.44...feature/x"
    )
    act(() => button("Switch to branch").click())
    expect(onSwitch).toHaveBeenCalledWith({ channel: "branch", branch: "feature/x" })
  })

  it("refuses a bad branch name and the branch already installed", () => {
    render({ ...status, channel: "branch", branch: "feature/x", commit: "1111111aaaa" }, () => {})
    openDialog()
    act(() => button("Branch").click())
    expect(container.textContent).toContain("The robot already runs this.")
    expect(button("Switch to branch").disabled).toBe(true)
    typeBranch("bad name")
    expect(container.textContent).toContain("Branch names use letters")
    expect(button("Switch to branch").disabled).toBe(true)
  })

  it("lets the operator type a branch when the list can't load", async () => {
    render(status, () => {}, { loadBranches: () => Promise.reject(new Error("offline")) })
    openDialog()
    act(() => button("Branch").click())
    await act(async () => {})
    expect(container.textContent).toContain("Could not list the branches. Type the branch name.")
    typeBranch("feature/y")
    expect(button("Switch to branch").disabled).toBe(false)
  })

  it("can't switch to release before the latest release is known", () => {
    render({ ...status, channel: "main", branch: "main", remoteVersion: null }, () => {})
    openDialog()
    expect(container.textContent).toContain("The latest release is not known yet.")
    expect(button("Switch to release").disabled).toBe(true)
  })

  it("can't switch while an operation is running", () => {
    render(status, () => {}, { opRunning: true })
    openDialog()
    expect(container.textContent).toContain("An operation is running. Stop it first.")
    expect(button("Switch to main").disabled).toBe(true)
  })

  it("can't switch while an update applies", () => {
    render(status, () => {}, { updating: true })
    expect(button("Change channel").disabled).toBe(true)
  })
})
