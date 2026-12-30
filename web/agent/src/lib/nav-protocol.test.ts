import { describe, expect, it, vi } from "vitest"

import { navActive, NavReplies, parseNavReply, parseNavStatus } from "./nav-protocol"

describe("parseNavStatus", () => {
  it("reads every field of a status", () => {
    const nav = parseNavStatus({
      state: "blocked",
      message: "Something is in the way.",
      goal: "bench",
      remaining: 2.5,
      path: [
        [0, 0],
        [1, 1],
        [Number.NaN, 2],
      ],
      waypoints: [{ name: "bench", x: 3, y: 1, yaw: 1.5 }, { name: "no-yaw", x: 1, y: 2 }, {}],
      obstacles: 2,
      driveBlocker: null,
      error: null,
      queue: [{ name: "bench", x: 3, y: 1 }, { name: null, x: 4, y: 0 }, { name: "bad" }],
      loop: true,
      stop: 1,
      eta: 12,
      blockedAt: [1.5, 0.5],
      waited: 4,
      localization: { state: "ok", match: 0.82 },
      finding: true,
    })!
    expect(nav).toEqual({
      state: "blocked",
      message: "Something is in the way.",
      goal: "bench",
      remaining: 2.5,
      path: [0, 0, 1, 1],
      waypoints: [
        { name: "bench", x: 3, y: 1, yaw: 1.5 },
        { name: "no-yaw", x: 1, y: 2, yaw: 0 },
      ],
      obstacles: 2,
      driveBlocker: null,
      error: null,
      queue: [
        { name: "bench", x: 3, y: 1 },
        { name: null, x: 4, y: 0 },
      ],
      loop: true,
      stop: 1,
      eta: 12,
      blockedAt: [1.5, 0.5],
      waited: 4,
      localization: { state: "ok", match: 0.82 },
      finding: true,
      tour: null,
    })
    expect(navActive(nav)).toBe(true)
  })

  it("reads a tour of the map", () => {
    const nav = parseNavStatus({
      state: "driving",
      tour: {
        state: "driving",
        message: "Going to viewpoint 2.",
        total: 3,
        done: 1,
        skipped: 0,
        next: 1,
        viewpoints: [
          { x: 1, y: 2, state: "done" },
          { x: 3, y: 4, state: "odd" },
          { x: "bad", y: 0 },
          { x: 5, y: 6, state: "skipped" },
        ],
        notes: ["Skipped viewpoint 3: the robot can't reach it.", 7],
        coverage: 0.97,
      },
    })!
    expect(nav.tour).toEqual({
      state: "driving",
      message: "Going to viewpoint 2.",
      total: 3,
      done: 1,
      skipped: 0,
      next: 1,
      viewpoints: [
        { x: 1, y: 2, state: "done" },
        { x: 3, y: 4, state: "todo" },
        { x: 5, y: 6, state: "skipped" },
      ],
      notes: ["Skipped viewpoint 3: the robot can't reach it."],
      coverage: 0.97,
    })
    expect(parseNavStatus({ tour: { state: "odd" } })!.tour).toBeNull()
    const waiting = parseNavStatus({ tour: { state: "waiting", next: -1 } })!.tour!
    expect(waiting.next).toBeNull()
    expect(waiting.viewpoints).toEqual([])
  })

  it("fills in what an older host leaves out", () => {
    expect(parseNavStatus(null)).toBeNull()
    expect(parseNavStatus("x")).toBeNull()
    const lost = parseNavStatus({ state: "not localized", blockedAt: [1], stop: -2 })!
    expect(lost.localization).toEqual({ state: "lost", match: null })
    expect(lost.blockedAt).toBeNull()
    expect(lost.stop).toBe(0)
    expect(parseNavStatus({ state: "localizing" })!.localization.state).toBe("searching")
    expect(parseNavStatus({ state: "idle" })!.localization.state).toBe("ok")
    expect(parseNavStatus({})!.state).toBe("localizing")
    // A state the client doesn't know falls back to the drive's state.
    expect(
      parseNavStatus({ state: "idle", localization: { state: "odd" } })!.localization.state
    ).toBe("ok")
  })

  it("says when a drive is in progress", () => {
    const base = parseNavStatus({ state: "driving" })!
    expect(navActive(base)).toBe(true)
    expect(navActive({ ...base, state: "arrived" })).toBe(false)
    expect(navActive(null)).toBe(false)
  })
})

describe("parseNavReply", () => {
  it("reads a path preview", () => {
    expect(
      parseNavReply({
        type: "nav-preview",
        seq: 3,
        ok: true,
        path: [
          [0, 0],
          [2, 0],
        ],
        length: 2,
        eta: 4,
        message: "",
      })
    ).toEqual({
      type: "nav-preview",
      seq: 3,
      ok: true,
      path: [0, 0, 2, 0],
      length: 2,
      eta: 4,
      message: null,
    })
    const failed = parseNavReply({ type: "nav-preview", seq: {}, ok: false, message: "No way." })!
    expect(failed).toMatchObject({ seq: null, ok: false, path: [], eta: null, message: "No way." })
  })

  it("reads an error and ignores other messages", () => {
    expect(parseNavReply({ type: "nav-error", request: "nav-goto", message: "Nope." })).toEqual({
      type: "nav-error",
      request: "nav-goto",
      message: "Nope.",
    })
    expect(parseNavReply({ type: "nav-error" })).toMatchObject({ request: null })
    expect(parseNavReply({ type: "status" })).toBeNull()
    expect(parseNavReply(null)).toBeNull()
  })
})

describe("NavReplies", () => {
  it("hands each reply to every subscriber until it leaves", () => {
    const replies = new NavReplies()
    const a = vi.fn()
    const b = vi.fn()
    const leave = replies.subscribe(a)
    replies.subscribe(b)
    const reply = { type: "nav-error", request: null, message: "x" } as const
    replies.push(reply)
    leave()
    replies.push(reply)
    expect(a).toHaveBeenCalledTimes(1)
    expect(b).toHaveBeenCalledTimes(2)
  })
})
