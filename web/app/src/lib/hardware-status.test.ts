import { describe, expect, it } from "vitest"

import {
  deviceErrorText,
  discoveryNeedsRecheck,
  discoveryNotice,
  jellyPresentOnCan,
  nextRecheckDelay,
  settledDiscovery,
} from "./hardware-status"

const discovery = (status: string) =>
  ({ status, candidateCount: 1, generation: 1, message: "CAN assignment not revalidated" }) as never

describe("discoveryNotice", () => {
  it("asks for power, not for a CAN retry", () => {
    const notice = discoveryNotice(discovery("unidentified"))
    expect(notice?.text).toContain("Turn on its power")
    expect(notice?.text).not.toMatch(/CAN|identif|retry/i)
  })

  it("names the leftover adapter nothing answers on", () => {
    const partial = (silentAdapters?: string[]) =>
      discoveryNotice({ ...(discovery("partial") as object), silentAdapters } as never)?.text
    expect(partial(["AB12"])).toContain("the serial number ending in AB12")
    expect(partial(["AB12"])).toContain("unplug it")
    expect(partial(["AB12", "CD34"])).toContain("ending in AB12 and CD34")
    expect(partial()).toBe("Some hardware is plugged in but not answering. Turn on its power.")
  })

  it("says nothing once the hardware is known or while it is being checked", () => {
    for (const status of ["ready", "configured", "needed", "running"]) {
      expect(discoveryNotice(discovery(status))).toBeNull()
    }
    expect(discoveryNotice(null)).toBeNull()
  })

  it("keeps checking only hardware that hasn't answered", () => {
    expect(discoveryNeedsRecheck(discovery("unidentified"))).toBe(true)
    expect(discoveryNeedsRecheck(discovery("error"))).toBe(true)
    expect(discoveryNeedsRecheck(discovery("configured"))).toBe(false)
  })
})

describe("settledDiscovery", () => {
  it("keeps the last result while silent hardware is checked again", () => {
    const silent = discovery("unidentified")
    expect(settledDiscovery(silent, discovery("running"))).toBe(silent)
    expect(settledDiscovery(discovery("error"), discovery("running"))?.status).toBe("error")
  })

  it("takes every other result as it comes", () => {
    const running = discovery("running")
    expect(settledDiscovery(null, running)).toBe(running)
    expect(settledDiscovery(discovery("needed"), running)).toBe(running)
    expect(settledDiscovery(discovery("unidentified"), discovery("configured"))?.status).toBe(
      "configured"
    )
    expect(settledDiscovery(discovery("unidentified"), null)).toBeNull()
  })
})

describe("nextRecheckDelay", () => {
  it("starts at 5 s and backs off to a minute", () => {
    const delays = [null, 5000, 10_000, 20_000, 40_000, 60_000].map(nextRecheckDelay)
    expect(delays).toEqual([5000, 10_000, 20_000, 40_000, 60_000, 60_000])
  })
})

describe("deviceErrorText", () => {
  it.each([
    ["Robot not detected", "Axol isn't plugged in. Check its USB cable."],
    ["Error: No CAN interfaces configured", "Axol isn't plugged in. Check its USB cable."],
    ["Left arm timed out on can_alm_axol_l", "Axol isn't answering. Turn on its power."],
    [
      "The saved Axol CAN assignment could not be revalidated. Power its Axol motors",
      "Axol isn't answering. Turn on its power.",
    ],
    [
      "PermissionError: [Errno 1] Operation not permitted",
      "The Host Computer can't open the USB device. Restart the Host Computer.",
    ],
    [
      "A CAN cable was moved to a different adapter.",
      "A CAN cable was moved to a different adapter.",
    ],
    ["OSError: something odd", "Couldn't connect to Axol."],
    [null, "Couldn't connect to Axol."],
  ])("%s", (raw, text) => {
    expect(deviceErrorText(raw, "Axol")).toBe(text)
  })
})

describe("jellyPresentOnCan", () => {
  const device = (present: boolean) => ({ channel: "can_alm_axol_b", present, up: present })

  it("follows the CAN interfaces, not the Wheels and Lift switches", () => {
    expect(jellyPresentOnCan({ wheels: device(true), lift: device(false) })).toBe(true)
    expect(jellyPresentOnCan({ wheels: device(false), lift: device(true) })).toBe(true)
    expect(jellyPresentOnCan({ wheels: device(false), lift: device(false) })).toBe(false)
  })

  it("is unknown before the inventory arrives", () => {
    expect(jellyPresentOnCan(null)).toBeNull()
    expect(jellyPresentOnCan(undefined)).toBeNull()
  })
})
