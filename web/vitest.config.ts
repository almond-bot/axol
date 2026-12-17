import path from "node:path"
import { fileURLToPath } from "node:url"

import { defineConfig } from "vitest/config"

const root = path.dirname(fileURLToPath(import.meta.url))

const define = {
  __AXOL_BUILD_COMMIT__: JSON.stringify("test-ui-commit"),
  __AXOL_BUILD_VERSION__: JSON.stringify("1.2.0"),
}

// Two apps, each with its own "@" alias: the control panel, VR app and
// diagnostics (app/, axol.almond.bot) and the agent page (agent/,
// agent.almond.bot).
export default defineConfig({
  define,
  test: {
    projects: [
      {
        extends: true,
        resolve: {
          alias: {
            "@": path.resolve(root, "app/src"),
            // CI runs the tests before any build, so the workspace package's
            // dist/ entry points don't exist yet.
            "@almond/axol-vr-client": path.resolve(root, "packages/axol-vr-client/src/index.ts"),
          },
        },
        test: {
          name: "app",
          environment: "jsdom",
          include: [
            "app/**/*.test.{ts,tsx}",
            "packages/**/*.test.{ts,tsx}",
            "api/**/*.test.{ts,tsx}",
          ],
          exclude: ["**/node_modules/**", "**/dist/**"],
        },
      },
      {
        extends: true,
        resolve: { alias: { "@": path.resolve(root, "agent/src") } },
        test: {
          name: "agent",
          environment: "jsdom",
          include: ["agent/**/*.test.{ts,tsx}"],
          exclude: ["**/node_modules/**", "**/dist/**"],
        },
      },
    ],
    coverage: {
      provider: "v8",
      reporter: ["text", "json-summary"],
      include: [
        "app/src/lib/{camera-spec,headset,supervisor,telemetry,utils,version}.ts",
        "packages/axol-vr-client/src/serverUrl.ts",
        "agent/src/lib/{board-guide,calibration,camera-spec,prompt,robot-health,run-view,supervisor,utils,version}.ts",
      ],
      thresholds: {
        statements: 75,
        branches: 75,
        functions: 75,
        lines: 75,
      },
    },
  },
})
