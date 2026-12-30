import { describe, expect, it } from "vitest"

import { aboveKeyboard } from "./view-insets"

describe("aboveKeyboard", () => {
  it("fits the page above an open keyboard, where the browser scrolled to", () => {
    expect(aboveKeyboard(844, { height: 508, offsetTop: 90, scale: 1 })).toEqual({
      top: 90,
      height: 508,
    })
  })

  it("leaves the page alone without a keyboard", () => {
    expect(aboveKeyboard(844, { height: 844, offsetTop: 0, scale: 1 })).toBeNull()
    // The browser's own bars coming back.
    expect(aboveKeyboard(844, { height: 780, offsetTop: 0, scale: 1 })).toBeNull()
  })

  it("doesn't take a pinch zoom for a keyboard", () => {
    expect(aboveKeyboard(844, { height: 422, offsetTop: 100, scale: 2 })).toBeNull()
  })
})
