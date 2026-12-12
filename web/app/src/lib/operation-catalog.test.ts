import { describe, expect, it } from "vitest"

import {
  LEGACY_CATALOG,
  OPERATION_CATALOG,
  canonicalOperation,
  catalogEntry,
  catalogMeta,
  hasScene,
  hasTeleopPage,
  hostFeatures,
  isHiddenCommand,
  launcherEntries,
  operationStatus,
  quickStartOperations,
} from "./operation-catalog"
import { OPERATIONS, type OperationMeta } from "./supervisor"

const host = (ids: string[]): OperationMeta[] =>
  ids.map((id) => OPERATIONS.find((o) => o.id === id) ?? { ...OPERATIONS[0], id, label: id })

const ids = (entries: { id: string }[]) => entries.map((e) => e.id)

describe("launcherEntries", () => {
  it("shows every operation before a host is connected", () => {
    const entries = launcherEntries({ hostOperations: [], connected: false, mantis: false })
    expect(ids(entries)).toEqual(ids(OPERATION_CATALOG))
  })

  it("keeps Axol's operations a host lacks, and adds ones the app doesn't know", () => {
    const entries = launcherEntries({
      hostOperations: host(["teleop", "calibrate-wrist"]),
      connected: true,
      mantis: false,
    })
    expect(ids(entries)).toEqual([...ids(OPERATION_CATALOG), "calibrate-wrist"])
    expect(entries.at(-1)?.group).toBe("more")
  })

  it("shows only what the host runs on Mantis", () => {
    const entries = launcherEntries({
      hostOperations: host(["teleop", "collect-data"]),
      connected: true,
      mantis: true,
    })
    expect(ids(entries)).toEqual(["teleop", "collect-data"])
  })
})

describe("operationStatus", () => {
  const entry = catalogEntry("collect-data")
  const meta = host(["collect-data"])[0]
  const base = {
    entry,
    hostMeta: meta,
    available: true,
    connected: true,
    running: false,
    otherRunning: false,
    needsMount: false,
    hasCameras: true,
  }

  it("lists what the operation needs when nothing is in the way", () => {
    expect(operationStatus(base)).toEqual({ tone: "ready", label: "VR headset · Cameras" })
  })

  it("puts a run ahead of everything, then the connection", () => {
    expect(operationStatus({ ...base, running: true, connected: false }).label).toBe("Running")
    expect(operationStatus({ ...base, connected: false, needsMount: true }).label).toBe(
      "Connect to start"
    )
  })

  it.each([
    [{ hostMeta: null }, "Not on this robot"],
    [{ available: false }, "Not available"],
    [{ otherRunning: true }, "Another operation is running"],
    [{ needsMount: true, hasCameras: false }, "Choose a mount"],
    [{ hasCameras: false }, "Assign cameras"],
    [{ robotProblem: "Turn on Axol", hasCameras: false }, "Turn on Axol"],
  ])("says what blocks it: %j", (patch, label) => {
    expect(operationStatus({ ...base, ...patch }).label).toBe(label)
  })
})

describe("catalogMeta", () => {
  it("describes a known operation the host didn't report, and nothing else", () => {
    expect(catalogMeta("waypoints")?.label).toBe("Waypoints")
    expect(catalogMeta("collect-data")?.requiresCameras).toBe(true)
    expect(catalogMeta("calibrate-wrist")).toBeNull()
  })
})

describe("quickStartOperations", () => {
  it("offers recent operations first, then the usual ones, once each", () => {
    const picked = quickStartOperations(OPERATION_CATALOG, ["replay-dataset", "teleop"])
    expect(ids(picked)).toEqual(["replay-dataset", "teleop", "collect-data"])
  })

  it("skips operations that aren't shown", () => {
    const shown = OPERATION_CATALOG.filter((e) => e.id !== "teleop")
    expect(ids(quickStartOperations(shown, ["teleop"]))).toEqual([
      "collect-data",
      "run-policy",
      "gravity-comp",
    ])
  })
})

describe("Teleop", () => {
  it("is one operation that works with or without a headset", () => {
    const teleop = catalogEntry("teleop")
    expect(teleop.label).toBe("Teleop")
    expect(teleop.summary).toBe("Drive Axol from this page, or connect a VR headset.")
    expect(teleop.needs).toEqual([])
    expect(ids(OPERATION_CATALOG)).not.toContain("jog")
    expect(catalogMeta("teleop")?.usesHeadset).toBe(true)
    // No headset needed, so the tile says Ready.
    const status = operationStatus({
      entry: teleop,
      hostMeta: host(["teleop"])[0],
      available: true,
      connected: true,
      running: false,
      otherRunning: false,
      needsMount: false,
      hasCameras: false,
    })
    expect(status.label).toBe("Ready")
  })

  it("keeps Teleoperation and Jog apart on a host without the Teleop page", () => {
    expect(catalogEntry("teleop", null, false).label).toBe("Teleoperation")
    expect(catalogEntry("jog", null, false).label).toBe("Jog")
    expect(ids(LEGACY_CATALOG).slice(0, 5)).toEqual([
      "teleop",
      "gravity-comp",
      "waypoints",
      "jog",
      "sensors",
    ])
    const entries = launcherEntries({
      hostOperations: host(["teleop", "jog"]),
      connected: true,
      mantis: false,
      teleopPage: false,
    })
    expect(ids(entries)).toEqual(ids(LEGACY_CATALOG))
  })

  it("never shows the old Jog as a tile of its own next to Teleop", () => {
    const entries = launcherEntries({
      hostOperations: host(["teleop", "jog"]),
      connected: true,
      mantis: false,
    })
    expect(ids(entries)).toEqual(ids(OPERATION_CATALOG))
  })

  it("opens Teleop for the old Jog name, only where Teleop has the page", () => {
    expect(canonicalOperation("jog", true)).toBe("teleop")
    expect(canonicalOperation("jog", false)).toBe("jog")
    expect(canonicalOperation("sensors", true)).toBe("sensors")
  })

  it("reads the host's features", () => {
    expect(hostFeatures({ features: ["teleop-page", 3, "scene"] })).toEqual([
      "teleop-page",
      "scene",
    ])
    expect(hostFeatures({})).toBeNull()
    expect(hasTeleopPage({}, false)).toBe(true)
    expect(hasTeleopPage({}, true)).toBe(false)
    expect(hasTeleopPage({ features: ["teleop-page"] }, true)).toBe(true)
    expect(hasScene({ features: ["teleop-page"] })).toBe(false)
    expect(hasScene({ features: ["scene"] })).toBe(true)
    expect(hasScene(null)).toBe(false)
  })

  it("hides host commands kept only as an old name", () => {
    expect(isHiddenCommand({ id: "jog", hidden: true })).toBe(true)
    expect(isHiddenCommand({ id: "jog", aliasOf: "teleop" })).toBe(true)
    expect(isHiddenCommand({ id: "teleop" })).toBe(false)
  })
})
