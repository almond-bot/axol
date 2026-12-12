/**
 * Browser-side decode time of the live point clouds' depth, on the payloads
 * `scripts/cloud_codec_bench.py --out DIR` writes (`LPC1`'s millimetre code
 * and `LPC2`'s). Not part of `npm test`:
 *
 *     uv run python scripts/cloud_codec_bench.py --out /tmp/cloud-bench
 *     cd web && CLOUD_BENCH_DIR=/tmp/cloud-bench npx vitest bench --run app/src/lib/scene-clouds.bench.ts
 *
 * Node's zlib stands in for the browser's `DecompressionStream`.
 */
import { readdirSync, readFileSync } from "node:fs"
import { join } from "node:path"
import { inflateSync } from "node:zlib"
import { bench, describe } from "vitest"
import { gradientDecode } from "./live-view"
import { decodeCloudDepth } from "./scene-clouds"

const dir = process.env.CLOUD_BENCH_DIR
const names = dir ? readdirSync(dir).filter((f) => f.endsWith(".json")) : []

for (const name of names) {
  const stem = name.slice(0, -5)
  const { w, h } = JSON.parse(readFileSync(join(dir!, name), "utf8")) as { w: number; h: number }
  const lpc1 = readFileSync(join(dir!, `${stem}.lpc1`))
  const lpc2 = readFileSync(join(dir!, `${stem}.lpc2`))
  describe(`${stem} (LPC1 ${(lpc1.length / 1000).toFixed(0)} KB, LPC2 ${(lpc2.length / 1000).toFixed(0)} KB)`, () => {
    bench("LPC1: inflate, gradient, mm to m", () => {
      const [mm] = gradientDecode(new Uint8Array(inflateSync(lpc1)), w, h)
      const depth = new Float32Array(w * h)
      for (let i = 0; i < depth.length; i++) depth[i] = mm[i] / 1000
    })
    bench("LPC2: inflate, planes, zigzag, gradient, steps to m", () => {
      decodeCloudDepth(new Uint8Array(inflateSync(lpc2)), w, h)
    })
  })
}

if (!names.length) bench("no payloads (set CLOUD_BENCH_DIR)", () => {})
