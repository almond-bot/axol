/**
 * One live session setting as published by the robot's Teleop server (see
 * `AxolSettings`). The schema is rendered generically: a boolean is a
 * toggle, a select lists its `options`, a number steps between `min` and
 * `max` by `step`.
 */
export type AxolSettingDef = {
  key: string
  label: string
  type: "boolean" | "select" | "number"
  help: string
  options: string[]
  min: number | null
  max: number | null
  step: number | null
  unit: string
  /** The section the page files it under ("Arms", "Box mode"). Absent from
   * an older server: treat it as "Arms". */
  group?: string
  /** Key of a boolean setting this one only matters under; hidden while that
   * setting is off. */
  requires?: string | null
}

/**
 * The server's live session settings, pushed as
 * `{"type":"settings","value":AxolSettings}` on connect and after every change
 * (from any client). Change one with `{"type":"set","key","value"}` (see
 * `useAxolSettings`); a boolean key also takes the value `"toggle"`, flipped
 * server-side against the value the server holds. `box_mode` (boolean) and
 * the other `box_*` keys are present only when the robot has the parcel
 * gripper.
 */
export type AxolSettings = {
  schema: AxolSettingDef[]
  values: Record<string, boolean | number | string>
}
