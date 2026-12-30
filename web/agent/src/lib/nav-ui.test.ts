import { describe, expect, it } from "vitest"

import { type NavStatus } from "./nav-protocol"
import {
  dragHeading,
  editLabel,
  formatDistance,
  formatDuration,
  IDLE_NAV,
  localizationView,
  moveItem,
  navSetupHint,
  nextWaypointName,
  pathSummary,
  progressView,
  renameInRoute,
  stopName,
  tourView,
  undoCommand,
} from "./nav-ui"

const nav = (o: Partial<NavStatus> = {}): NavStatus => ({ ...IDLE_NAV, state: "idle", ...o })

describe("nav-ui", () => {
  it("picks the next free default name", () => {
    expect(nextWaypointName([])).toBe("Waypoint 1")
    expect(nextWaypointName(["Waypoint 1", "Waypoint 3"])).toBe("Waypoint 2")
  })

  it("says distances and times plainly", () => {
    expect(formatDistance(0)).toBe("0 m")
    expect(formatDistance(Number.NaN)).toBe("0 m")
    expect(formatDistance(3.24)).toBe("3.2 m")
    expect(formatDistance(12.6)).toBe("13 m")
    expect(formatDuration(null)).toBeNull()
    expect(formatDuration(-1)).toBeNull()
    expect(formatDuration(3)).toBe("a few seconds")
    expect(formatDuration(23)).toBe("about 25 s")
    expect(formatDuration(150)).toBe("about 3 min")
    expect(pathSummary(6.3, 31)).toBe("6.3 m, about 30 s")
    expect(pathSummary(6.3, null)).toBe("6.3 m")
  })

  it("reads a heading only from a real drag", () => {
    expect(dragHeading({ x: 0, y: 0 }, { x: 0.05, y: 0 })).toBeNull()
    expect(dragHeading({ x: 0, y: 0 }, { x: 0, y: 1 })).toBeCloseTo(Math.PI / 2)
  })

  it("says where the robot is on the map", () => {
    const ok = nav({ localization: { state: "ok", match: 0.814 } })
    expect(localizationView(ok)).toEqual({
      text: "On the map, 81% match",
      tone: "ok",
      looking: false,
      detail: null,
    })
    expect(localizationView(nav({ localization: { state: "ok", match: null } })).text).toBe(
      "On the map"
    )
    expect(localizationView(nav())).toMatchObject({ tone: "wait", looking: true })
    expect(localizationView(nav({ localization: { state: "lost", match: null } }))).toMatchObject({
      looking: true,
      tone: "bad",
    })
  })

  it("says how far finding the robot got, and why it stopped", () => {
    const moving =
      "Still looking: moved 2 times, 0.8 m in all, best match 74%, needs 80%. " +
      "Moving a little to see more."
    expect(localizationView(nav({ finding: true, message: moving }))).toMatchObject({
      looking: true,
      detail: moving,
    })
    const gaveUp =
      "Couldn't find the robot on the map: moved 4 times, 1.6 m in all, best match 74%, " +
      "needs 80%. Drive the robot to a spot with walls in view, or press Find robot."
    expect(localizationView(nav({ message: gaveUp })).detail).toBe(gaveUp)
    expect(localizationView(nav({ message: "Finding the robot on the map..." })).detail).toBeNull()
    expect(
      localizationView(nav({ localization: { state: "ok", match: 0.9 }, message: gaveUp })).detail
    ).toBeNull()
  })

  it("describes the drive in progress", () => {
    expect(progressView(nav())).toBeNull()
    const queue = [
      { name: "bench", x: 1, y: 0 },
      { name: null, x: 2, y: 0 },
    ]
    expect(
      progressView(nav({ state: "driving", queue, stop: 1, loop: true, remaining: 4.2, eta: 9 }))
    ).toEqual({
      title: "Going to the picked spot",
      detail: "4.2 m left, about 10 s",
      stops: "Stop 2 of 2, repeats",
      tone: "ok",
    })
    expect(progressView(nav({ state: "driving", goal: "dock" }))!.title).toBe("Going to dock")
    const blocked = progressView(nav({ state: "blocked", queue, waited: 4.4 }))!
    expect(blocked.title).toBe("Waiting for 4 s: something is in the way")
    expect(blocked.detail).toContain("press Retry")
    expect(progressView(nav({ state: "failed", message: "Can't reach bench." }))).toMatchObject({
      title: "Can't reach bench.",
      tone: "bad",
    })
    expect(progressView(nav({ state: "arrived", message: "Arrived." }))!.tone).toBe("ok")
    expect(stopName(undefined)).toBe("the picked spot")
  })

  it("undoes each kind of edit", () => {
    const wp = { name: "bench", x: 1, y: 2, yaw: 0.5 }
    expect(editLabel({ kind: "add", name: "a" })).toBe("Added a")
    expect(undoCommand({ kind: "add", name: "a" })).toEqual({
      type: "nav-delete-waypoint",
      name: "a",
    })
    expect(editLabel({ kind: "delete", waypoint: wp })).toBe("Deleted bench")
    expect(undoCommand({ kind: "delete", waypoint: wp })).toEqual({
      type: "nav-save-waypoint",
      ...wp,
    })
    const move = { kind: "move", name: "bench", before: { x: 0, y: 0, yaw: 0 } } as const
    expect(editLabel(move)).toBe("Moved bench")
    expect(undoCommand(move)).toEqual({
      type: "nav-update-waypoint",
      name: "bench",
      x: 0,
      y: 0,
      yaw: 0,
    })
    const rename = { kind: "rename", from: "a", to: "b" } as const
    expect(editLabel(rename)).toBe("Renamed a to b")
    expect(undoCommand(rename)).toEqual({ type: "nav-update-waypoint", name: "b", newName: "a" })
  })

  it("reorders and renames route stops", () => {
    expect(moveItem(["a", "b", "c"], 0, 2)).toEqual(["b", "c", "a"])
    expect(moveItem(["a", "b"], 0, 5)).toEqual(["a", "b"])
    expect(renameInRoute(["a", "b", "a"], "a", "z")).toEqual(["z", "b", "z"])
    expect(renameInRoute(["a", "b", "a"], "a", null)).toEqual(["b"])
  })
})

describe("tourView", () => {
  const tour = {
    state: "driving" as const,
    message: "",
    total: 5,
    done: 2,
    skipped: 1,
    next: 3,
    viewpoints: [],
    notes: [],
    coverage: 0.97,
  }

  it("says how far the tour got", () => {
    const view = tourView({ ...IDLE_NAV, state: "driving", tour })
    expect(view.title).toBe("Touring the map: viewpoint 4 of 5")
    expect(view.detail).toBe("2 visited, 1 skipped")
    expect(view.progress).toBeCloseTo(0.6)
    expect(view.action).toBe("stop")
  })

  it("says what to do when the tour ends or can't start", () => {
    expect(
      tourView({ ...IDLE_NAV, tour: { ...tour, state: "done", done: 4, next: null } }).detail
    ).toBe("Press Save map to keep the changes.")
    const off = tourView({
      ...IDLE_NAV,
      tour: { ...tour, state: "unavailable", message: "The robot isn't on the map yet." },
    })
    expect(off.title).toBe("The tour didn't start. The robot isn't on the map yet.")
    expect(off.action).toBe("start")
    expect(tourView({ ...IDLE_NAV, tour: null }).action).toBe("start")
    expect(tourView({ ...IDLE_NAV, tour: { ...tour, state: "planning" } }).busy).toBe(true)
  })

  it("says when it drives back to the start, and offers it after a stop", () => {
    const back = tourView({ ...IDLE_NAV, state: "driving", tour: { ...tour, state: "returning" } })
    expect(back.title).toBe("Returning to start")
    expect(back.action).toBe("stop")
    expect(back.canReturn).toBe(false)
    const stopped = tourView({
      ...IDLE_NAV,
      tour: { ...tour, state: "stopped", message: "Tour stopped.", canReturn: true },
    })
    expect(stopped.canReturn).toBe(true)
    expect(stopped.action).toBe("start")
    expect(tourView({ ...IDLE_NAV, tour: { ...tour, state: "stopped" } }).canReturn).toBe(false)
    // Back after a tour that stopped part way.
    const home = tourView({ ...IDLE_NAV, tour: { ...tour, state: "done", next: null } })
    expect(home.title).toBe("Back at the start.")
    expect(home.action).toBe("start")
  })

  it("warns when the map has no saved route", () => {
    const view = tourView({ ...IDLE_NAV, state: "driving", tour: { ...tour, onRoute: false } })
    expect(view.warning).toContain("can drive anywhere on it")
    expect(tourView({ ...IDLE_NAV, tour: { ...tour, onRoute: true } }).warning).toBeNull()
    expect(tourView({ ...IDLE_NAV, tour }).warning).toBeNull()
  })
})

describe("navSetupHint", () => {
  it("says how to make a map, finish a new one, or finish an update", () => {
    expect(navSetupHint({ source: null, updating: false, points: 0 })).toContain("Press Reset map")
    expect(navSetupHint({ source: null, updating: false, points: 500 })).toContain(
      "To save the map you're making"
    )
    expect(navSetupHint({ source: "office", updating: true, points: 500 })).toContain(
      "drive slowly past what changed"
    )
  })
})
