import { describe, expect, it } from "vitest"
import type { AxolSettingDef } from "@/lib/axol-link"
import { drivesFromPage, groupSettings } from "./session-settings"

const def = (key: string, over: Partial<AxolSettingDef> = {}): AxolSettingDef => ({
  key,
  label: key,
  type: "boolean",
  help: "",
  options: [],
  min: null,
  max: null,
  step: null,
  unit: "",
  ...over,
})

describe("groupSettings", () => {
  it("orders Arms, Haptics, Box mode, then other groups, keeping the server's order", () => {
    const schema = [
      def("box_mode", { group: "Box mode" }),
      def("extra", { group: "Other" }),
      def("haptics", { group: "Haptics" }),
      def("reengage"),
      def("arm_speed", { group: "Arms" }),
    ]
    const groups = groupSettings(schema, {})
    expect(groups.map((g) => g.name)).toEqual(["Arms", "Haptics", "Box mode", "Other"])
    expect(groups[0].defs.map((d) => d.key)).toEqual(["reengage", "arm_speed"])
  })

  it("leaves out a setting while the toggle it requires is off, and drops empty groups", () => {
    const schema = [
      def("haptics", { group: "Haptics" }),
      def("haptic_near", { group: "Haptics", requires: "haptics" }),
      def("box_grasp", { group: "Box", requires: "box_mode" }),
    ]
    expect(groupSettings(schema, { haptics: false }).map((g) => g.defs.map((d) => d.key))).toEqual([
      ["haptics"],
    ])
    expect(
      groupSettings(schema, { haptics: true, box_mode: true }).flatMap((g) =>
        g.defs.map((d) => d.key)
      )
    ).toEqual(["haptics", "haptic_near", "box_grasp"])
  })
})

describe("drivesFromPage", () => {
  it("keeps the settings the page uses and drops the controller ones", () => {
    const schema = [
      def("reengage"),
      def("hold_to_engage"),
      def("position_multiplier"),
      def("gripper_torque"),
      def("teleop_max_vel"),
      def("haptics", { group: "Haptics" }),
      def("box_mode", { group: "Box mode" }),
    ]
    expect(schema.filter(drivesFromPage).map((d) => d.key)).toEqual([
      "gripper_torque",
      "teleop_max_vel",
    ])
  })
})
