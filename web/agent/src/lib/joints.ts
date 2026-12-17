/** Joints in control order, one fixed slot (and colour) per joint. */
export const JOINTS = [
  "SHOULDER_1",
  "SHOULDER_2",
  "SHOULDER_3",
  "ELBOW",
  "WRIST_1",
  "WRIST_2",
  "WRIST_3",
  "GRIPPER",
] as const

export type JointName = (typeof JOINTS)[number]

/** One colour per joint, readable on the dark panels. */
export const JOINT_COLORS: Record<JointName, string> = {
  SHOULDER_1: "#3987e5",
  SHOULDER_2: "#199e70",
  SHOULDER_3: "#c98500",
  ELBOW: "#008300",
  WRIST_1: "#9085e9",
  WRIST_2: "#e66767",
  WRIST_3: "#d55181",
  GRIPPER: "#d95926",
}

/** "SHOULDER_1" as "shoulder 1". */
export function jointName(joint: string): string {
  return joint.toLowerCase().replace("_", " ")
}
