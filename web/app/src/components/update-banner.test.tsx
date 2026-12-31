import { act } from "react"
import { createRoot, type Root } from "react-dom/client"
import { afterEach, beforeEach, describe, expect, it } from "vitest"

import type { UpdatePhase, UpdateStatus } from "@/lib/supervisor"
import { UpdateBanner } from "./update-banner"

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
  version: "0.2.10",
  remoteVersion: "0.2.11",
  updateAvailable: true,
  idle: true,
  state: "updating",
  phase: null,
  error: null,
}

const renderBanner = (updating: boolean, phase: UpdatePhase | null) =>
  act(() =>
    root.render(
      <UpdateBanner
        update={status}
        updating={updating}
        phase={phase}
        blocked={false}
        onUpdate={() => {}}
      />
    )
  )

const button = () => container.querySelector("button") as HTMLButtonElement

describe("UpdateBanner", () => {
  it("shows the version jump and an enabled Update button when idle", () => {
    renderBanner(false, null)
    expect(container.textContent).toContain("v0.2.10")
    expect(container.textContent).toContain("v0.2.11")
    expect(button().textContent).toBe("Update")
    expect(button().disabled).toBe(false)
  })

  it.each([
    ["upgrading", "Upgrading…"],
    ["provisioning", "Installing packages…"],
    ["restarting", "Restarting…"],
    ["rebooting", "Rebooting host…"],
  ] as const)("labels the %s phase while updating", (phase, label) => {
    renderBanner(true, phase)
    expect(button().textContent).toBe(label)
    expect(button().disabled).toBe(true)
  })

  it("shows an install from a file without a release link", () => {
    act(() =>
      root.render(
        <UpdateBanner
          update={{ ...status, updateAvailable: false, remoteVersion: null }}
          fromFileVersion="0.2.47"
          updating
          phase="provisioning"
          blocked={false}
          onUpdate={() => {}}
        />
      )
    )
    expect(container.textContent).toContain("Installing an update from a file")
    expect(container.textContent).toContain("v0.2.10 → v0.2.47")
    expect(container.querySelector("a")).toBeNull()
    expect(button().textContent).toBe("Installing packages…")
  })

  it("falls back to a generic label before the first phase arrives", () => {
    renderBanner(true, null)
    expect(button().textContent).toBe("Updating…")
  })

  it("names the safety fixes the installed version lacks", () => {
    act(() =>
      root.render(
        <UpdateBanner
          update={{
            ...status,
            state: "idle",
            version: "0.2.58",
            remoteVersion: "0.3.0",
            safetyFixes: [
              {
                version: "0.2.59",
                title: "Jelly's lift could keep moving with the legs uneven.",
                action: "Don't use the lift until you update.",
                pr: 563,
                url: "https://github.com/almond-bot/axol/releases/tag/v0.2.59",
              },
            ],
          }}
          updating={false}
          phase={null}
          blocked={false}
          onUpdate={() => {}}
        />
      )
    )
    const alert = container.querySelector('[role="alert"]') as HTMLElement
    expect(alert).not.toBeNull()
    expect(alert.textContent).toContain("A new release is available")
    expect(alert.textContent).toContain(
      "This update contains a safety fix. Update as soon as you can."
    )
    expect(alert.textContent).toContain(
      "v0.2.59: Jelly's lift could keep moving with the legs uneven. Don't use the lift until you update."
    )
    expect(alert.className).toContain("border-red-400")
    expect(button().textContent).toBe("Update")
    expect(button().disabled).toBe(false)
  })

  it("says a branch may not carry the fix, and keeps only the fixes a file carries", () => {
    const fix = (version: string) => ({
      version,
      title: `Fixed in ${version}.`,
      action: "Take care.",
      pr: null,
      url: `https://github.com/almond-bot/axol/releases/tag/v${version}`,
    })
    const fixes = [fix("0.2.52"), fix("0.2.59")]
    act(() =>
      root.render(
        <UpdateBanner
          update={{
            ...status,
            state: "idle",
            version: "0.2.50",
            channel: "main",
            commit: "1111111aaaa",
            remoteCommit: "2222222bbbb",
            safetyFixes: fixes,
          }}
          updating={false}
          phase={null}
          blocked={false}
          onUpdate={() => {}}
        />
      )
    )
    expect(container.textContent).toContain(
      "The installed version is missing 2 safety fixes. The latest release has them, and a branch may not."
    )
    expect(container.textContent).not.toContain("This update contains")

    // A switch from a release to a branch: the same wording.
    act(() =>
      root.render(
        <UpdateBanner
          update={{ ...status, version: "0.2.50", safetyFixes: [fix("0.2.59")] }}
          switchTo={{ channel: "branch", branch: "feature/x" }}
          updating
          phase={null}
          blocked={false}
          onUpdate={() => {}}
        />
      )
    )
    expect(container.textContent).toContain(
      "The installed version is missing a safety fix. The latest release has it, and a branch may not."
    )

    // An offline bundle at v0.2.55 carries the v0.2.52 fix only.
    act(() =>
      root.render(
        <UpdateBanner
          update={{ ...status, version: "0.2.50", updateAvailable: false, safetyFixes: fixes }}
          fromFileVersion="0.2.55"
          updating
          phase="upgrading"
          blocked={false}
          onUpdate={() => {}}
        />
      )
    )
    expect(container.textContent).toContain("This update contains a safety fix.")
    expect(container.textContent).toContain("v0.2.52: Fixed in 0.2.52.")
    expect(container.textContent).not.toContain("v0.2.59")

    // A bundle older than every fix shows no safety notice.
    act(() =>
      root.render(
        <UpdateBanner
          update={{ ...status, version: "0.2.50", updateAvailable: false, safetyFixes: fixes }}
          fromFileVersion="0.2.51"
          updating
          phase="upgrading"
          blocked={false}
          onUpdate={() => {}}
        />
      )
    )
    expect(container.querySelector('[role="alert"]')).toBeNull()
    expect(container.textContent).not.toContain("safety fix")
  })

  it("offers the release to a branch install that is current but lacks a fix", () => {
    const fix = {
      version: "0.2.59",
      title: "Jelly's lift could keep moving with the legs uneven.",
      action: "Don't use the lift until you update.",
      pr: 563,
      url: "https://github.com/almond-bot/axol/releases/tag/v0.2.59",
    }
    let switched = 0
    act(() =>
      root.render(
        <UpdateBanner
          update={{
            ...status,
            state: "idle",
            version: "0.2.58",
            remoteVersion: "0.3.0",
            updateAvailable: false,
            channel: "main",
            commit: "1111111aaaa",
            remoteCommit: "1111111aaaa",
            safetyFixes: [fix],
          }}
          updating={false}
          phase={null}
          blocked={false}
          onUpdate={() => {}}
          onSwitchToRelease={() => switched++}
        />
      )
    )
    expect(container.textContent).toContain("The latest release has a safety fix")
    expect(container.textContent).toContain("main 1111111 \u2192 v0.3.0")
    expect(container.textContent).toContain(
      "This update contains a safety fix. Update as soon as you can."
    )
    expect((container.querySelector("a") as HTMLAnchorElement).textContent).toBe("Release notes")
    expect(button().textContent).toBe("Switch to release")
    button().click()
    expect(switched).toBe(1)

    // A release install that can't update itself: the warning, no button.
    act(() =>
      root.render(
        <UpdateBanner
          update={{
            ...status,
            state: "idle",
            enabled: false,
            version: "0.2.58",
            remoteVersion: "0.3.0",
            updateAvailable: false,
            safetyFixes: [fix],
          }}
          updating={false}
          phase={null}
          blocked={false}
          onUpdate={() => {}}
        />
      )
    )
    expect(container.textContent).toContain("The latest release has a safety fix")
    expect(container.querySelector("button")).toBeNull()

    // A main install that can't update itself gets no switch either.
    act(() =>
      root.render(
        <UpdateBanner
          update={{
            ...status,
            state: "idle",
            enabled: false,
            channel: "main",
            commit: "1111111aaaa",
            remoteCommit: "1111111aaaa",
            updateAvailable: false,
            safetyFixes: [fix],
          }}
          updating={false}
          phase={null}
          blocked={false}
          onUpdate={() => {}}
          onSwitchToRelease={() => switched++}
        />
      )
    )
    expect(container.querySelector("button")).toBeNull()
    expect(switched).toBe(1)
  })

  it("counts several safety fixes and stays amber without any", () => {
    const fix = (version: string) => ({
      version,
      title: "Something could go wrong.",
      action: "Take care until you update.",
      pr: null,
      url: `https://github.com/almond-bot/axol/releases/tag/v${version}`,
    })
    act(() =>
      root.render(
        <UpdateBanner
          update={{ ...status, state: "idle", safetyFixes: [fix("0.2.52"), fix("0.2.59")] }}
          updating={false}
          phase={null}
          blocked={false}
          onUpdate={() => {}}
        />
      )
    )
    expect(container.textContent).toContain("This update contains 2 safety fixes.")
    expect(container.querySelectorAll("li")).toHaveLength(2)

    act(() =>
      root.render(
        <UpdateBanner
          update={{ ...status, state: "idle", safetyFixes: [] }}
          updating={false}
          phase={null}
          blocked={false}
          onUpdate={() => {}}
        />
      )
    )
    expect(container.querySelector('[role="alert"]')).toBeNull()
    expect(container.textContent).not.toContain("safety fix")
    expect((container.firstElementChild as HTMLElement).className).toContain("border-amber-400")
  })

  it("shows the commit jump and a compare link on main", () => {
    act(() =>
      root.render(
        <UpdateBanner
          update={{
            ...status,
            state: "idle",
            channel: "main",
            commit: "1111111aaaa",
            remoteCommit: "2222222bbbb",
          }}
          updating={false}
          phase={null}
          blocked={false}
          onUpdate={() => {}}
        />
      )
    )
    expect(container.textContent).toContain("New changes are available on main")
    expect(container.textContent).toContain("main 1111111 \u2192 2222222")
    const link = container.querySelector("a") as HTMLAnchorElement
    expect(link.textContent).toBe("View changes")
    expect(link.href).toBe("https://github.com/almond-bot/axol/compare/1111111aaaa...2222222bbbb")
  })

  it("shows a switch to main while it applies", () => {
    act(() =>
      root.render(
        <UpdateBanner
          update={{
            ...status,
            version: "0.2.44",
            updateAvailable: false,
            channel: "release",
            remoteCommit: "2222222bbbb",
          }}
          switchTo={{ channel: "main" }}
          updating
          phase="provisioning"
          blocked={false}
          onUpdate={() => {}}
        />
      )
    )
    expect(container.textContent).toContain("Switching to main")
    expect(container.textContent).toContain("v0.2.44 \u2192 main 2222222")
    expect(button().textContent).toBe("Installing packages…")
  })

  it("shows a switch back to the latest release while it applies", () => {
    act(() =>
      root.render(
        <UpdateBanner
          update={{ ...status, updateAvailable: false, channel: "main", commit: "1111111aaaa" }}
          switchTo={{ channel: "release" }}
          updating
          phase={null}
          blocked={false}
          onUpdate={() => {}}
        />
      )
    )
    expect(container.textContent).toContain("Switching to the latest release")
    expect(container.textContent).toContain("main 1111111 \u2192 v0.2.11")
    expect((container.querySelector("a") as HTMLAnchorElement).textContent).toBe("Release notes")
  })

  it("shows new changes on a branch and a switch to another branch", () => {
    act(() =>
      root.render(
        <UpdateBanner
          update={{
            ...status,
            state: "idle",
            channel: "branch",
            branch: "feature/x",
            commit: "1111111aaaa",
            remoteCommit: "2222222bbbb",
          }}
          updating={false}
          phase={null}
          blocked={false}
          onUpdate={() => {}}
        />
      )
    )
    expect(container.textContent).toContain("New changes are available on feature/x")
    expect(container.textContent).toContain("feature/x 1111111 \u2192 2222222")

    act(() =>
      root.render(
        <UpdateBanner
          update={{
            ...status,
            channel: "branch",
            branch: "feature/x",
            commit: "1111111aaaa",
          }}
          switchTo={{ channel: "branch", branch: "other" }}
          updating
          phase={null}
          blocked={false}
          onUpdate={() => {}}
        />
      )
    )
    expect(container.textContent).toContain("Switching to other")
    expect(container.textContent).toContain("feature/x 1111111 \u2192 other")
    expect((container.querySelector("a") as HTMLAnchorElement).href).toBe(
      "https://github.com/almond-bot/axol/compare/1111111aaaa...other"
    )
  })
})
