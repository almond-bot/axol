// @vitest-environment jsdom
import { act } from "react"
import { createRoot, type Root } from "react-dom/client"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"

import type { UpdateStatus, UpdateTarget } from "@/lib/supervisor"
import { SoftwareChannel } from "./software-channel"

let root: Root
let container: HTMLDivElement

beforeEach(() => {
  ;(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true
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
    disabled = false,
    loadBranches = () => Promise.resolve(["main", "feature/x", "fix/y"]),
  }: { disabled?: boolean; loadBranches?: () => Promise<string[]> } = {}
) {
  act(() =>
    root.render(
      <SoftwareChannel
        update={update}
        disabled={disabled}
        onSwitch={onSwitch}
        loadBranches={loadBranches}
      />
    )
  )
}

const button = (label: string) =>
  [...container.querySelectorAll<HTMLButtonElement>("button")].find(
    (b) => b.textContent?.trim() === label
  )
const press = (label: string) => act(() => button(label)!.click())
const branches = () =>
  [...container.querySelectorAll('[aria-label="Branches"] button')].map((b) => b.textContent)

function typeBranch(name: string) {
  const input = container.querySelector<HTMLInputElement>('input[aria-label="Branch name"]')!
  const setter = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value")!.set!
  act(() => {
    setter.call(input, name)
    input.dispatchEvent(new Event("input", { bubbles: true }))
  })
}

describe("SoftwareChannel", () => {
  it("opens on the channel the robot is not on, and closes again", () => {
    render(status, () => {})
    expect(button("Switch to main")).toBeUndefined()
    press("Change channel")
    expect(button("Switch to main")).toBeDefined()
    press("Cancel")
    expect(button("Change channel")).toBeDefined()
    render({ ...status, channel: "main", branch: "main" }, () => {})
    press("Change channel")
    expect(button("Switch to release")).toBeDefined()
  })

  it("shows what the switch installs, then switches", () => {
    const onSwitch = vi.fn()
    render({ ...status, version: "0.2.44", remoteCommit: "2222222bbbb" }, onSwitch)
    press("Change channel")
    expect(container.textContent).toContain("v0.2.44 → main 2222222")
    expect(container.textContent).toContain("Switching stops Teleop")
    const link = container.querySelector("a") as HTMLAnchorElement
    expect(link.textContent).toBe("View changes")
    expect(link.href).toBe("https://github.com/almond-bot/axol/compare/v0.2.44...main")
    expect(onSwitch).not.toHaveBeenCalled()
    press("Switch to main")
    expect(onSwitch).toHaveBeenCalledWith({ channel: "main" })
    expect(button("Cancel")).toBeUndefined()
  })

  it("names the release it switches back to", () => {
    const onSwitch = vi.fn()
    render({ ...status, channel: "main", branch: "main", commit: "1111111aaaa" }, onSwitch)
    press("Change channel")
    expect(container.textContent).toContain("main 1111111 → v0.2.41")
    expect((container.querySelector("a") as HTMLAnchorElement).textContent).toBe("Release notes")
    press("Switch to release")
    expect(onSwitch).toHaveBeenCalledWith({ channel: "release" })
  })

  it("switches to a branch picked from the list", async () => {
    const onSwitch = vi.fn()
    const loadBranches = vi.fn(() => Promise.resolve(["main", "feature/x", "fix/y"]))
    render({ ...status, version: "0.2.44" }, onSwitch, { loadBranches })
    press("Change channel")
    press("Branch")
    expect(container.textContent).toContain("Loading the branches…")
    await act(async () => {})
    expect(loadBranches).toHaveBeenCalledTimes(1)
    expect(branches()).toEqual(["main", "feature/x", "fix/y"])
    expect(button("Switch to branch")!.disabled).toBe(true)
    // Typing narrows the list. Picking a branch fills the name and hides it.
    typeBranch("fea")
    expect(branches()).toEqual(["feature/x"])
    press("feature/x")
    expect(branches()).toEqual([])
    expect(container.textContent).toContain("v0.2.44 → feature/x")
    expect((container.querySelector("a") as HTMLAnchorElement).href).toBe(
      "https://github.com/almond-bot/axol/compare/v0.2.44...feature/x"
    )
    press("Switch to branch")
    expect(onSwitch).toHaveBeenCalledWith({ channel: "branch", branch: "feature/x" })
  })

  it("treats the main branch as the main channel", async () => {
    const onSwitch = vi.fn()
    render(status, onSwitch)
    press("Change channel")
    press("Branch")
    await act(async () => {})
    press("main")
    press("Switch to branch")
    expect(onSwitch).toHaveBeenCalledWith({ channel: "main" })
  })

  it("refuses a bad branch name and the branch already installed", async () => {
    render({ ...status, channel: "branch", branch: "feature/x", commit: "1111111aaaa" }, () => {})
    press("Change channel")
    press("Branch")
    await act(async () => {})
    typeBranch("feature/x")
    expect(container.textContent).toContain("The robot already runs this.")
    expect(button("Switch to branch")!.disabled).toBe(true)
    typeBranch("bad name")
    expect(container.textContent).toContain("Branch names use letters")
    expect(button("Switch to branch")!.disabled).toBe(true)
  })

  it("lets the operator type a branch when the list can't load", async () => {
    const onSwitch = vi.fn()
    render(status, onSwitch, { loadBranches: () => Promise.reject(new Error("offline")) })
    press("Change channel")
    press("Branch")
    await act(async () => {})
    expect(container.textContent).toContain("Couldn't list the branches. Type the branch name.")
    typeBranch("feature/y")
    press("Switch to branch")
    expect(onSwitch).toHaveBeenCalledWith({ channel: "branch", branch: "feature/y" })
  })

  it("can't switch to release before the latest release is known", () => {
    render({ ...status, channel: "main", branch: "main", remoteVersion: null }, () => {})
    press("Change channel")
    expect(container.textContent).toContain("The latest release is not known yet.")
    expect(button("Switch to release")!.disabled).toBe(true)
  })

  it("can't switch while the robot installs packages", () => {
    render({ ...status, installing: true }, () => {})
    press("Change channel")
    expect(container.textContent).toContain("The robot is installing packages.")
    expect(button("Switch to main")!.disabled).toBe(true)
  })

  it("can't open while the page is busy or an update installs", () => {
    render(status, () => {}, { disabled: true })
    expect(button("Change channel")!.disabled).toBe(true)
  })
})
