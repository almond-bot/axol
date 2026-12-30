import { describe, expect, it } from "vitest"

import { cameraFeed } from "./vr-feeds"

describe("cameraFeed", () => {
  it("shows a stereo wrist camera's side-by-side track in stereo", () => {
    // A ZED X Nano on each wrist streaming both eyes.
    const videos = { overhead_sbs: "head", left_arm_sbs: "left", right_arm_sbs: "right" }
    expect(cameraFeed(videos, "left_arm")).toEqual({ video: "left", sbs: true })
    expect(cameraFeed(videos, "right_arm")).toEqual({ video: "right", sbs: true })
    expect(cameraFeed(videos, "overhead")).toEqual({ video: "head", sbs: true })
  })

  it("shows a mono track, else the left eye", () => {
    expect(cameraFeed({ left_arm: "mono" }, "left_arm")).toEqual({ video: "mono", sbs: false })
    expect(
      cameraFeed({ overhead_left: "left eye", overhead_right: "right eye" }, "overhead")
    ).toEqual({ video: "left eye", sbs: false })
    expect(cameraFeed({ overhead: "head" }, "right_arm")).toEqual({ video: undefined, sbs: false })
  })
})
