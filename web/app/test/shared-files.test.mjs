import assert from "node:assert/strict"
import { readFileSync } from "node:fs"
import test from "node:test"

// The control panel (web/app) and the agent page (web/agent) each keep a copy
// of these files. Change both copies together.
const SHARED = [
  "components/lidar/lidar-controls.tsx",
  "components/lidar/lidar-points.tsx",
  "components/lidar/map-grid.tsx",
  "components/lidar/map-points.tsx",
  "components/lidar/map-toolbar.tsx",
  "components/lidar/map-tour.tsx",
  "components/lidar/nav-controls.tsx",
  "components/lidar/obstacle-cells.tsx",
  "components/teleop/scene-layer.tsx",
  "lib/agent-markdown.ts",
  "lib/axol-roster.ts",
  "lib/camera-spec.ts",
  "lib/camera-view.ts",
  "lib/cert-accept.ts",
  "lib/chat-place.ts",
  "lib/cloud-points.ts",
  "lib/depth-shading.ts",
  "lib/disc-texture.ts",
  "lib/follow-base.ts",
  "lib/grasp.ts",
  "lib/hardware-status.ts",
  "lib/held-robot.ts",
  "lib/jelly-view.ts",
  "lib/jog-pose.ts",
  "lib/jog.ts",
  "lib/kept-views.ts",
  "lib/lidar-map.ts",
  "lib/lidar-stream.ts",
  "lib/lidar.ts",
  "lib/live-cover.ts",
  "lib/live-range.ts",
  "lib/map-grid.ts",
  "lib/motor-status.ts",
  "lib/nav-protocol.ts",
  "lib/nav-ui.ts",
  "lib/prompt.ts",
  "lib/safety-view.ts",
  "lib/scene-clouds.ts",
  "lib/scene-mesh.ts",
  "lib/scene-points.ts",
  "lib/scene-protocol.ts",
  "lib/scene-surface-worker.ts",
  "lib/scene-surface.ts",
  "lib/scene-surface.worker.ts",
  "lib/scene-views.ts",
  "lib/torso-fix.ts",
  "lib/utils.ts",
  "lib/version.ts",
  "lib/vr-socket.ts",
]

const read = (app, file) =>
  readFileSync(new URL(`../../${app}/src/${file}`, import.meta.url), "utf8")

for (const file of SHARED) {
  test(`${file} is the same in both apps`, () => {
    assert.equal(read("agent", file), read("app", file))
  })
}
