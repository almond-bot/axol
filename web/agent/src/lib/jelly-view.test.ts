import { describe, expect, it } from "vitest"

import {
  batteryLevel,
  batteryPackSummary,
  batteryText,
  batteryTooltip,
  findStepText,
  formatAge,
  jellyBattery,
  packLabel,
  packsBattery,
  packsRowText,
  runtimeView,
} from "./jelly-view"
import type {
  BatteryPack,
  BatteryPackReading,
  BatteryPacksStatus,
  JellyBattery,
  JellyStatus,
} from "./supervisor"

const battery = (over: Partial<JellyBattery> = {}): JellyBattery => ({
  voltage: 26.1,
  percent: 51.2,
  charging: false,
  underLoad: false,
  ageSeconds: 0.4,
  live: true,
  ...over,
})

const jelly = (state: string, b: JellyBattery | null | undefined): JellyStatus =>
  ({
    wheels: { state: "disconnected", motors: [], motorCount: 0, reachableCount: 0 },
    lift: { state, reachable: true, status: null, battery: b },
  }) as unknown as JellyStatus

describe("jellyBattery", () => {
  it("shows the reading while the lift link is up or lent to a task", () => {
    const b = battery()
    expect(jellyBattery(jelly("connected", b))).toBe(b)
    expect(jellyBattery(jelly("busy", b))).toBe(b)
  })

  it("hides it for a disconnected link, an older host, or no reading", () => {
    expect(jellyBattery(jelly("disconnected", battery()))).toBeNull()
    expect(jellyBattery(jelly("error", battery()))).toBeNull()
    expect(jellyBattery(jelly("connected", undefined))).toBeNull()
    expect(jellyBattery(jelly("connected", null))).toBeNull()
    expect(jellyBattery(null)).toBeNull()
  })
})

describe("battery display", () => {
  it("grades the level", () => {
    expect(batteryLevel(battery({ percent: 80 }))).toBe("ok")
    expect(batteryLevel(battery({ percent: 25 }))).toBe("low")
    expect(batteryLevel(battery({ percent: 10 }))).toBe("critical")
    expect(batteryLevel(battery({ percent: 100, charging: true }))).toBe("charging")
  })

  it("marks a reading taken under load as approximate", () => {
    expect(batteryText(battery())).toBe("51%")
    expect(batteryText(battery({ underLoad: true }))).toBe("~51%")
    expect(batteryText(battery({ charging: true }))).toBe("Charging")
  })

  it("explains the voltage, the reading's age, and load in the tooltip", () => {
    const live = batteryTooltip(battery())
    expect(live).toContain("Battery 51% · 26.10 V")
    expect(live).not.toContain("Last reading")
    const stale = batteryTooltip(battery({ live: false, ageSeconds: 750, underLoad: true }))
    expect(stale).toContain("Last reading 13 min ago")
    expect(stale).toContain("reads low")
  })

  it("formats ages", () => {
    expect(formatAge(12.4)).toBe("12 s")
    expect(formatAge(240)).toBe("4 min")
    expect(formatAge(3600)).toBe("1 h")
    expect(formatAge(7500)).toBe("2 h 5 min")
  })
})

const reading = (over: Partial<BatteryPackReading> = {}): BatteryPackReading => ({
  voltage: 26.502,
  terminalVoltage: 26.451,
  current: -2.333,
  power: -61.8,
  soc: 77,
  soh: 105,
  remainingAh: 40.64,
  fullCapacityAh: 52.5,
  cycles: 2,
  dischargedAhTotal: 111,
  cellTemperature: 30,
  bmsTemperature: 29,
  cellVoltages: [3.313, 3.313, 3.313, 3.313, 3.313, 3.312, 3.313, 3.312],
  cellSpread: 0.001,
  state: "discharging",
  charging: false,
  dischargeOff: false,
  protections: [],
  protectionMask: 0,
  failureMask: 0,
  balancingMask: 0,
  ...over,
})

const pack = (over: Partial<BatteryPack> = {}): BatteryPack => ({
  address: "C8:47:80:54:54:C3",
  name: "L-24050BNNA70-C01957",
  unit: "C01957",
  connected: true,
  connecting: false,
  live: true,
  ageSeconds: 0.8,
  error: null,
  status: reading(),
  ...over,
})

const packs = (over: Partial<BatteryPacksStatus> = {}): BatteryPacksStatus => ({
  available: true,
  unavailableReason: null,
  paired: true,
  packs: [pack()],
  combined: {
    soc: 77.4,
    remainingAh: 40.64,
    fullCapacityAh: 52.5,
    current: -2.333,
    power: -61.8,
    voltage: 26.502,
    charging: false,
    maxTemperature: 30,
    minTemperature: 30,
    protections: [],
    dischargeOff: false,
    hoursLeft: 17.4,
  },
  allLive: true,
  find: { state: "idle" },
  ...over,
})

describe("packsBattery", () => {
  it("uses the BMS charge when packs are paired and read", () => {
    const b = packsBattery(packs())
    expect(b).not.toBeNull()
    expect(b!.source).toBe("bms")
    expect(batteryText(b!)).toBe("77%")
    const tip = batteryTooltip(b!)
    expect(tip).toContain("Drawing 2.3 A")
    expect(tip).toContain("About 17 h left at the recent average draw")
    expect(tip).toContain("From the battery packs")
  })

  it("falls back (null) with nothing paired or nothing read yet", () => {
    expect(packsBattery(null)).toBeNull()
    expect(packsBattery(packs({ paired: false, packs: [] }))).toBeNull()
    expect(packsBattery(packs({ combined: null }))).toBeNull()
  })

  it("dims and explains a pack that stopped answering", () => {
    const b = packsBattery(
      packs({
        allLive: false,
        packs: [pack(), pack({ address: "X", live: false, ageSeconds: 30 })],
      })
    )!
    expect(b.live).toBe(false)
    expect(batteryTooltip(b)).toContain("1 pack is not answering")
  })

  it("lists protections", () => {
    const base = packs()
    const b = packsBattery({
      ...base,
      combined: { ...base.combined!, protections: ["over_discharge"] },
    })!
    expect(batteryTooltip(b)).toContain("Pack protection: over discharge")
  })
})

describe("battery pack text", () => {
  it("summarizes one pack", () => {
    expect(batteryPackSummary(reading())).toBe(
      "40.6 of 52.5 Ah · 26.50 V · −2.3 A · 30 °C · 2 cycles · health 105%"
    )
    expect(packLabel(pack())).toBe("Pack C01957")
    expect(packLabel({ address: "C8:47:80:54:54:C3", name: null, unit: null })).toBe(
      "C8:47:80:54:54:C3"
    )
  })

  it("says what the Packs row should", () => {
    expect(packsRowText(packs())).toBe("1 pack · 77% · 2.3 A draw")
    expect(packsRowText(packs({ paired: false, packs: [] }))).toBe("Not paired")
    expect(packsRowText(packs({ available: false, unavailableReason: "No Bluetooth" }))).toBe(
      "No Bluetooth"
    )
    expect(
      packsRowText(packs({ packs: [pack({ live: false, connecting: true })], allLive: false }))
    ).toBe("1 pack · connecting…")
  })

  it("shows the run time left on the packs", () => {
    const c = packs().combined!
    expect(
      runtimeView(
        packs({ combined: { ...c, hoursLeft: 6.5, averageDraw: 6.2, averageSeconds: 600 } })
      )
    ).toEqual({
      dot: "ok",
      text: "About 6.5 h left · 6.2 A average",
      title: "Based on the average power draw over the last 10 min.",
    })
    expect(runtimeView(packs({ combined: { ...c, hoursLeft: null } }))?.text).toBe(
      "Measuring the power draw…"
    )
    expect(runtimeView(packs({ combined: { ...c, charging: true, hoursLeft: null } }))?.text).toBe(
      "Charging"
    )
    expect(runtimeView(packs({ allLive: false }))?.text).toBe("Waiting for every pack to answer")
    expect(runtimeView(packs({ combined: { ...c, soc: 8, hoursLeft: 0.4 } }))).toMatchObject({
      dot: "err",
      text: "About 24 min left",
    })
    expect(runtimeView(packs({ paired: false, packs: [], combined: null }))).toBeNull()
    expect(runtimeView(null)).toBeNull()
  })

  it("counts down the measuring step", () => {
    expect(findStepText({ state: "measuring", progress: 0.5, seconds: 41 })).toBe(
      "Switching the load on and off… about 21 s left"
    )
    expect(findStepText({ state: "scanning" })).toBe("Looking for packs nearby…")
  })
})
