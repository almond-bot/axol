import { describe, expect, it } from "vitest"

import type { UpdateStatus } from "@/lib/supervisor"
import {
  availableText,
  describeChange,
  installedChannel,
  installedTarget,
  installingText,
  sameTarget,
} from "./update-view"

const status = (patch: Partial<UpdateStatus> = {}): UpdateStatus => ({
  enabled: true,
  channel: "release",
  version: "0.2.55",
  commit: null,
  remoteVersion: "0.2.56",
  remoteCommit: "2222222bbbb",
  updateAvailable: true,
  idle: true,
  state: "idle",
  phase: null,
  error: null,
  ...patch,
})
const onMain = status({ channel: "main", branch: "main", commit: "1111111aaaa" })
const onBranch = status({ channel: "branch", branch: "feature/x", commit: "1111111aaaa" })

describe("installedChannel", () => {
  it("names the release channel, and a branch with its commit", () => {
    expect(installedChannel(status())).toBe("Release")
    expect(installedChannel(onMain)).toBe("main 1111111")
    expect(installedChannel(onBranch)).toBe("feature/x 1111111")
    // A host that reports no channel follows releases.
    expect(installedChannel(status({ channel: undefined }))).toBe("Release")
  })
})

describe("availableText", () => {
  it("names the release, or the branch that has an update", () => {
    expect(availableText(status())).toBe("v0.2.56 is available.")
    expect(availableText(status({ remoteVersion: null }))).toBe("An update is available.")
    // On a branch, the latest release is not what the update installs.
    expect(availableText(onMain)).toBe("An update is available on main.")
    expect(availableText(onBranch)).toBe("An update is available on feature/x.")
  })
})

describe("installingText", () => {
  it("shows the step, after where a switch moves to", () => {
    const updating = { state: "updating", phase: "provisioning" } as const
    expect(installingText(status(updating))).toBe("Installing packages…")
    expect(installingText(status({ state: "updating" }))).toBe("Updating…")
    // An update within the channel reports its own channel as the target.
    expect(installingText(status({ ...updating, target: "release" }))).toBe("Installing packages…")
    expect(installingText(status({ ...updating, target: "main" }))).toBe(
      "Switching to main. Installing packages…"
    )
    expect(
      installingText(status({ ...updating, target: "branch", targetBranch: "feature/x" }))
    ).toBe("Switching to feature/x. Installing packages…")
    expect(installingText({ ...onBranch, ...updating, target: "release" })).toBe(
      "Switching to the latest release. Installing packages…"
    )
    expect(
      installingText({ ...onBranch, ...updating, target: "branch", targetBranch: "feature/x" })
    ).toBe("Installing packages…")
  })
})

describe("describeChange", () => {
  it("describes an update within the channel and a switch", () => {
    expect(describeChange(status(), installedTarget(status()))).toEqual({
      jump: "v0.2.55 → v0.2.56",
      link: "https://github.com/almond-bot/axol/releases",
      linkLabel: "Release notes",
    })
    expect(describeChange(onMain, installedTarget(onMain))).toEqual({
      jump: "main 1111111 → 2222222",
      link: "https://github.com/almond-bot/axol/compare/1111111aaaa...2222222bbbb",
      linkLabel: "View changes",
    })
    expect(describeChange(onMain, { channel: "branch", branch: "feature/x" })).toEqual({
      jump: "main 1111111 → feature/x",
      link: "https://github.com/almond-bot/axol/compare/1111111aaaa...feature/x",
      linkLabel: "View changes",
    })
  })

  it("knows when two targets install the same thing", () => {
    expect(sameTarget({ channel: "main" }, { channel: "main", branch: "main" })).toBe(true)
    expect(sameTarget({ channel: "branch", branch: "a" }, { channel: "branch", branch: "b" })).toBe(
      false
    )
  })
})
