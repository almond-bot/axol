import { describe, expect, it } from "vitest"

import {
  SETTINGS_SCOPES,
  camerasSettingsTab,
  defaultSettingsTab,
  settingsScopeForTab,
} from "./settings-scope"

describe("SETTINGS_SCOPES", () => {
  it("lists General first, then each device", () => {
    expect(SETTINGS_SCOPES.map((s) => s.key)).toEqual(["general", "axol", "mantis", "jelly"])
  })

  it("opens every scope on a tab of that scope", () => {
    for (const { key } of SETTINGS_SCOPES) {
      expect(settingsScopeForTab(defaultSettingsTab(key))).toBe(key)
    }
  })
})

describe("camerasSettingsTab", () => {
  it("opens each device's own camera layout, in that device's scope", () => {
    expect(camerasSettingsTab("axol")).toBe("cameras")
    expect(camerasSettingsTab("mantis")).toBe("mantis-cameras")
    expect(settingsScopeForTab(camerasSettingsTab("mantis"))).toBe("mantis")
    // Mantis opens on Tracking from its tile, so the cameras prompt can't reuse it.
    expect(camerasSettingsTab("mantis")).not.toBe(defaultSettingsTab("mantis"))
  })
})
