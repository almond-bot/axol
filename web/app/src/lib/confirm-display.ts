import type { ConfirmAction } from "@almond/axol-vr-client"

/** The words and colour of the headset's save/discard confirmation popup. */
export interface ConfirmDisplayText {
  title: string
  confirm: string
  cancel: string
  color: string
}

const CONFIRM_DISPLAY: Record<ConfirmAction, ConfirmDisplayText> = {
  save: { title: "Save episode?", confirm: "[A] Save", cancel: "[X] Cancel", color: "#4ade80" },
  discard: {
    title: "Discard episode?",
    confirm: "[X] Discard",
    cancel: "[A] Cancel",
    color: "#f87171",
  },
}

// The discard popup when Save discarded takes is on: X saves the take as a
// failure episode instead of deleting it. Same words as the panel's button
// (_SAVE_FAILURE_LABEL in almond_axol/cli/collect_data.py).
const SAVE_FAILURE_DISPLAY: ConfirmDisplayText = {
  title: "Save as failure?",
  confirm: "[X] Save as failure",
  cancel: "[A] Cancel",
  color: "#fbbf24",
}

/**
 * The popup for a pending save or discard. `discardSaves` is the server's
 * `discard_saves` announcement: with it on, a discard keeps the take as a
 * failure episode, so the discard popup says so.
 */
export function confirmDisplayFor(
  action: ConfirmAction,
  discardSaves: boolean
): ConfirmDisplayText {
  return action === "discard" && discardSaves ? SAVE_FAILURE_DISPLAY : CONFIRM_DISPLAY[action]
}
