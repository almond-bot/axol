import { describe, expect, it } from "vitest"
import { parseAxolAlert } from "./types"

describe("parseAxolAlert", () => {
  it("reads a server alert", () => {
    expect(
      parseAxolAlert({
        kind: "fault",
        title: "Arms limp: recording stopped",
        detail: "Move the arms clear by hand, then press X to return to rest.",
      })
    ).toEqual({
      kind: "fault",
      title: "Arms limp: recording stopped",
      detail: "Move the arms clear by hand, then press X to return to rest.",
    })
  })

  it("treats null as cleared", () => {
    expect(parseAxolAlert(null)).toBeNull()
  })

  it("keeps a title without a detail or kind", () => {
    expect(parseAxolAlert({ title: "Tracking stopped" })).toEqual({
      kind: "",
      title: "Tracking stopped",
      detail: "",
    })
  })

  it("ignores malformed values", () => {
    expect(parseAxolAlert("oops")).toBeNull()
    expect(parseAxolAlert({ detail: "no title" })).toBeNull()
    expect(parseAxolAlert({ title: "" })).toBeNull()
    expect(parseAxolAlert(42)).toBeNull()
  })
})
