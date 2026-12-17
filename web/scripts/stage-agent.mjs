// Copy the agent page's build into the control panel's build at /agent/, so
// `axol serve`, the release wheel and axol.almond.bot carry both UIs.
import { cpSync, existsSync, rmSync } from "node:fs"
import { fileURLToPath } from "node:url"

const web = fileURLToPath(new URL("..", import.meta.url))
const from = `${web}agent/dist`
const to = `${web}app/dist/agent`
if (!existsSync(`${from}/index.html`)) throw new Error(`${from}/index.html is missing: build the agent app first`)
if (!existsSync(`${web}app/dist/index.html`)) throw new Error(`${web}app/dist/index.html is missing: build the app first`)
rmSync(to, { recursive: true, force: true })
cpSync(from, to, { recursive: true })
console.log(`staged ${from} -> ${to}`)
