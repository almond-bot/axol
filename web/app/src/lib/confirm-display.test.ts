import { describe, expect, it } from "vitest"

import { confirmDisplayFor } from "./confirm-display"

describe("headset confirmation popup", () => {
  it("asks to save an episode", () => {
    expect(confirmDisplayFor("save", false).title).toBe("Save episode?")
    expect(confirmDisplayFor("save", false).confirm).toBe("[A] Save")
  })

  it("asks to discard an episode when discarded takes are deleted", () => {
    const popup = confirmDisplayFor("discard", false)
    expect(popup.title).toBe("Discard episode?")
    expect(popup.confirm).toBe("[X] Discard")
    expect(popup.cancel).toBe("[A] Cancel")
  })

  it("asks to save as a failure when Save discarded takes is on", () => {
    const popup = confirmDisplayFor("discard", true)
    expect(popup.title).toBe("Save as failure?")
    expect(popup.confirm).toBe("[X] Save as failure")
    expect(popup.cancel).toBe("[A] Cancel")
  })

  it("leaves the save popup alone when Save discarded takes is on", () => {
    expect(confirmDisplayFor("save", true)).toEqual(confirmDisplayFor("save", false))
  })
})
