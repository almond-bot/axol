import { describe, expect, it } from "vitest"

import { isLogRecord, isProgressLine, pendingPromptLine, PROMPT_DONE, runOutput } from "./prompt"

const STEP = "[prompt] Lift both arms. [button: Continue]"
const RT = "INFO:almond_axol.rt.link:axol-rt: can_alm_axol_l: 2396 ticks, 0 late (0.00%)"
const CAM = "WARNING:almond_axol.video.gst_zed:camera source skipped exposure(s)"
const ZED = "[2026-12-01 05:18:57 UTC][ZED][INFO] Logging level INFO"

describe("pendingPromptLine", () => {
  it("keeps a step pending through background log records", () => {
    const pending = pendingPromptLine(["Found the table.", STEP, RT, CAM, ZED, ""])
    expect(pending).toEqual({ index: 1, text: "Lift both arms. [button: Continue]" })
  })

  it("ends a step at the run's own output or the answered marker", () => {
    expect(pendingPromptLine([STEP, RT, "Recording A."])).toBeNull()
    expect(pendingPromptLine([STEP, PROMPT_DONE, RT])).toBeNull()
  })

  it("takes the latest repeat of a step", () => {
    expect(pendingPromptLine([STEP, RT, STEP, RT])?.index).toBe(2)
  })

  it("skips the panel's own lines", () => {
    expect(pendingPromptLine([STEP, "[serve] stopping...", "@@live {}"])?.index).toBe(0)
  })
})

describe("log records", () => {
  it("tells background records from the run's own output", () => {
    expect(isLogRecord(RT)).toBe(true)
    expect(isLogRecord(CAM)).toBe(true)
    expect(isLogRecord(ZED)).toBe(true)
    expect(isLogRecord("2026-12-01 04:23:05.213 +00:00 | INFO     | jaxls._problem")).toBe(true)
    expect(isLogRecord("W1201 04:23:04.972352   15788 pjrt_executable.cc:642] Assume")).toBe(true)
    expect(isLogRecord("  head camera: 3 of 24 poses")).toBe(false)
    expect(isProgressLine("  head camera: 3 of 24 poses")).toBe(true)
    expect(isProgressLine(RT)).toBe(false)
    expect(isProgressLine(PROMPT_DONE)).toBe(false)
  })
})

describe("runOutput", () => {
  it("lists the run's lines and steps without log records", () => {
    const lines = [
      "Found the table.",
      RT,
      STEP,
      PROMPT_DONE,
      CAM,
      STEP,
      "",
      "  left arm: view 3 of 11   ",
      "[serve] stopping...",
      ZED,
    ]
    expect(runOutput(lines)).toEqual([
      { text: "Found the table.", step: false },
      { text: "Lift both arms.", step: true },
      { text: "  left arm: view 3 of 11", step: false },
    ])
  })
})
