import { describe, expect, it } from "vitest"

import {
  chatReducer,
  codeSummary,
  toolLabel,
  toolSummary,
  type ChatItem,
  type ChatState,
  type ChatView,
} from "./agent-api"

const state: ChatState = {
  id: "c1",
  title: "Pick the red block",
  mode: "sim",
  model: "claude-opus-5-5",
  effort: "high",
  approvals: "ask",
  status: "running",
  error: null,
  waitingFor: null,
  usage: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
  allowedTools: [],
  created: 1,
  updated: 1,
}

const text = (id: string, body: string): ChatItem => ({ id, kind: "text", text: body, at: 1 })

describe("chatReducer", () => {
  const empty: ChatView = { state: null, items: [] }

  it("replaces everything on a snapshot", () => {
    const view = chatReducer(
      { state: null, items: [text("old", "gone")] },
      { op: "snapshot", state, items: [text("a", "hi")] }
    )
    expect(view.state).toBe(state)
    expect(view.items.map((i) => i.id)).toEqual(["a"])
  })

  it("appends a new item and replaces one it already has", () => {
    let view = chatReducer(empty, { op: "item", item: text("a", "one") })
    view = chatReducer(view, { op: "item", item: text("b", "two") })
    view = chatReducer(view, { op: "item", item: text("a", "one, edited") })
    expect(view.items).toHaveLength(2)
    expect(view.items[0]).toMatchObject({ id: "a", text: "one, edited" })
  })

  it("streams deltas into the named field without touching other items", () => {
    const before: ChatView = { state, items: [text("a", "Hel"), text("b", "x")] }
    const after = chatReducer(before, { op: "delta", id: "a", field: "text", text: "lo" })
    expect(after.items[0]).toMatchObject({ text: "Hello" })
    expect(after.items[1]).toBe(before.items[1])
    expect(before.items[0]).toMatchObject({ text: "Hel" })
  })

  it("starts an empty field from a delta", () => {
    const tool: ChatItem = {
      id: "t",
      kind: "tool",
      name: "python_run",
      group: "code",
      effect: "code",
      input: null,
      status: "running",
      at: 1,
    }
    const view = chatReducer(
      { state, items: [tool] },
      { op: "delta", id: "t", field: "progress", text: "step 1\n" }
    )
    expect(view.items[0]).toMatchObject({ progress: "step 1\n" })
  })

  it("ignores a delta for an unknown item and an error event", () => {
    const view: ChatView = { state, items: [text("a", "x")] }
    expect(chatReducer(view, { op: "delta", id: "zz", field: "text", text: "!" })).toBe(view)
    expect(chatReducer(view, { op: "error", error: "boom" })).toBe(view)
  })

  it("updates the state", () => {
    const next = { ...state, status: "idle" as const }
    expect(chatReducer({ state, items: [] }, { op: "state", state: next }).state).toBe(next)
  })
})

describe("codeSummary", () => {
  it("uses the docstring's first line", () => {
    expect(codeSummary('"""Pick up the red block."""\nrobot.gripper("left", 1)')).toBe(
      "Pick up the red block."
    )
    expect(codeSummary('"""\nScan the table.\n\nMore.\n"""\nx = 1')).toBe("Scan the table.")
  })

  it("uses a leading comment", () => {
    expect(codeSummary("# Wave hello\nfor i in range(3):\n    pass")).toBe("Wave hello")
  })

  it("counts lines when the code starts with code", () => {
    expect(codeSummary("import math\nprint(math.pi)\n")).toBe("2 lines")
    expect(codeSummary("x = 1")).toBe("1 line")
  })
})

describe("toolSummary", () => {
  it("returns nothing without input", () => {
    expect(toolSummary("arm_move_to", null)).toBe("")
  })

  it("describes arm moves", () => {
    expect(
      toolSummary("arm_move_to", {
        arm: "left",
        position: [0.4, 0.12345, 0.1],
        orientation: "top_down",
      })
    ).toBe("left arm to (0.4, 0.123, 0.1), pointing down")
    expect(toolSummary("arm_move_by", { arm: "right", dx: 0, dz: -0.05 })).toBe(
      "right arm dz -0.05 m"
    )
    expect(toolSummary("arm_move_by", { arm: "right" })).toBe("right arm in place")
  })

  it("describes the gripper in words", () => {
    expect(toolSummary("gripper_set", { arm: "left", opening: 0 })).toBe("left gripper, close")
    expect(toolSummary("gripper_set", { arm: "left", opening: 1 })).toBe("left gripper, open")
    expect(toolSummary("gripper_set", { arm: "left", opening: 0.5 })).toBe("left gripper, 50% open")
  })

  it("describes base moves and cameras", () => {
    expect(toolSummary("base_move", { forward: 0.5, turn_deg: 90 })).toBe("0.5 m forward, turn 90°")
    expect(toolSummary("camera_capture", { camera: "left_arm" })).toBe("left arm camera")
    expect(toolSummary("camera_capture", {})).toBe("overhead camera")
  })

  it("summarizes code and skill runs", () => {
    expect(toolSummary("python_run", { code: '"""Stack the blocks."""\npass' })).toBe(
      "Stack the blocks."
    )
    expect(
      toolSummary("skill_run", { name: "pick_and_place_color", args: { item: "red", n: 2 } })
    ).toBe("pick_and_place_color(item=red, n=2)")
    expect(toolSummary("skill_run", { name: "wave" })).toBe("wave")
  })

  it("lists the settings a change touches", () => {
    expect(
      toolSummary("settings_set", { values: { "kinematics.backend": "mink", "a.b": 1 } })
    ).toBe("kinematics.backend, a.b")
  })
})

describe("toolLabel", () => {
  it("uses the known label or turns the name into words", () => {
    expect(toolLabel("camera_capture")).toBe("Take picture")
    expect(toolLabel("robot_enable")).toBe("Turn on robot")
    expect(toolLabel("scene_obstacles")).toBe("Find obstacles")
    expect(toolLabel("my_plugin_tool")).toBe("My plugin tool")
  })
})
