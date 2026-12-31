import { act } from "react"
import { createRoot, type Root } from "react-dom/client"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"

import type { DatasetEpisodes, DatasetInfo } from "@/lib/supervisor"
import { DatasetPreview } from "./dataset-preview"

const EPISODES: DatasetEpisodes = {
  repoId: "axol/pick",
  root: "/data/axol/pick",
  fps: 60,
  cameras: ["observation.images.overhead", "observation.images.left_arm"],
  tasks: ["pick"],
  episodes: [
    {
      index: 0,
      length: 120,
      durationS: 2,
      tasks: ["pick"],
      videos: {
        "observation.images.overhead": { from: 0, to: 2 },
        "observation.images.left_arm": { from: 0, to: 2 },
      },
    },
  ],
  unreadableFiles: 0,
}

const MCAP_EPISODES: DatasetEpisodes = {
  repoId: "axol/takes",
  root: "/data/axol/takes",
  format: "mcap",
  fps: 60,
  cameras: ["/head/left", "/wrist/left"],
  tasks: ["Pick the cube"],
  sizeBytes: 3 * 1024 ** 3,
  unreadableFiles: 1,
  episodes: [
    {
      index: 0,
      length: 600,
      durationS: 10,
      tasks: ["Pick the cube"],
      videos: { "/head/left": { from: 0, to: 10 }, "/wrist/left": { from: 0, to: 10 } },
      mcap: {
        file: "episode_000000.mcap",
        sizeBytes: 1536 * 1024 ** 2,
        startTime: "2024-05-01T10:00:00.000+00:00",
        uuid: "u",
        operator: "sam",
        outcome: "failure",
        robotSerial: "AX-1",
        softwareVersion: "0.3.0",
        codec: "h264",
        keyframeInterval: 1,
        cameras: {
          "/head/left": {
            topic: "/head/left/video",
            frames: 600,
            fps: 60,
            width: 1920,
            height: 1200,
          },
          "/wrist/left": {
            topic: "/wrist/left/video",
            frames: 600,
            fps: 60,
            width: 960,
            height: 600,
          },
        },
        topics: [
          { topic: "/joint_states", type: "sensor_msgs/msg/JointState", messages: 2400 },
          { topic: "/head/left/video", type: "foxglove_msgs/msg/CompressedVideo", messages: 600 },
        ],
        custom: { site: "lab-2" },
      },
    },
  ],
}

const fetchDatasets = vi.fn<() => Promise<DatasetInfo[]>>(async () => [])
const fetchDatasetEpisodes = vi.fn<(repoId: string) => Promise<DatasetEpisodes>>(
  async () => EPISODES
)

vi.mock("@/lib/supervisor", async (importOriginal) => ({
  ...(await importOriginal<typeof import("@/lib/supervisor")>()),
  fetchDatasets: (...args: []) => fetchDatasets(...args),
  fetchDatasetEpisodes: (...args: [string]) => fetchDatasetEpisodes(...args),
}))
vi.mock("@/components/ui/toast", () => ({
  useToast: () => ({ success: () => undefined, error: () => undefined }),
}))
;(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true

let root: Root
let container: HTMLDivElement

beforeEach(() => {
  localStorage.setItem("datasetPreviewOpen", "1")
  // jsdom has no media pipeline.
  vi.spyOn(HTMLMediaElement.prototype, "play").mockResolvedValue(undefined)
  vi.spyOn(HTMLMediaElement.prototype, "pause").mockImplementation(() => undefined)
  vi.spyOn(HTMLMediaElement.prototype, "load").mockImplementation(() => undefined)
  container = document.createElement("div")
  document.body.appendChild(container)
  root = createRoot(container)
})

afterEach(() => {
  act(() => root.unmount())
  container.remove()
  localStorage.clear()
  vi.restoreAllMocks()
})

async function render() {
  await act(async () => {
    root.render(<DatasetPreview connected liveDataset={null} episodesRecorded={null} />)
  })
}

function preloads(): (string | null)[] {
  return [...container.querySelectorAll("video")].map((v) => v.getAttribute("preload"))
}

describe("DatasetPreview", () => {
  beforeEach(() => {
    fetchDatasets.mockResolvedValue([
      { repoId: "axol/pick", root: "/data/axol/pick", episodes: 1, fps: 60 },
    ])
    fetchDatasetEpisodes.mockResolvedValue(EPISODES)
  })

  it("loads no episode video until Play is pressed", async () => {
    await render()
    // The selected episode's cameras are laid out, but none downloads: the
    // card selects each newly saved take during a live session.
    expect(preloads()).toEqual(["none", "none"])

    const play = container.querySelector('button[aria-label="Play"]') as HTMLButtonElement
    await act(async () => play.click())

    expect(preloads()).toEqual(["auto", "auto"])
  })

  it("shows an MCAP episode's file details instead of the task editor", async () => {
    fetchDatasets.mockResolvedValue([
      {
        repoId: "axol/takes",
        root: "/data/axol/takes",
        episodes: 2,
        fps: null,
        format: "mcap",
        sizeBytes: 3 * 1024 ** 3,
      },
    ])
    fetchDatasetEpisodes.mockResolvedValue(MCAP_EPISODES)
    await render()

    const option = container.querySelector("option[value='axol/takes']")
    expect(option?.textContent).toBe("axol/takes (MCAP)")
    const text = container.textContent ?? ""
    expect(text).toContain("MCAP recording: one file per episode, 3.0 GB in all.")
    expect(text).toContain("1 file can't be read")
    expect(text).toContain("episode_000000.mcap (1.5 GB)")
    expect(text).toContain("Saved as failure")
    expect(text).toContain("1920×1200, 60 fps, 600 frames")
    expect(text).toContain("H264, every frame a keyframe")
    expect(text).toContain("AX-1, Axol 0.3.0")
    expect(text).toContain("lab-2")
    expect(text).toContain("Topics (2)")
    // Both cameras play, named without the leading slash.
    expect(preloads()).toEqual(["none", "none"])
    expect([...container.querySelectorAll("figcaption")].map((c) => c.textContent)).toEqual([
      "head/left",
      "wrist/left",
    ])
    // The file can be downloaded; it can't be edited.
    const link = container.querySelector("a[download]") as HTMLAnchorElement
    expect(link.getAttribute("href")).toContain("/api/datasets/mcap?repo_id=axol%2Ftakes&episode=0")
    expect(container.querySelector("input[list]")).toBeNull()
    expect(text).not.toContain("Save task")
  })
})
