# AGENTS.md

## Cursor Cloud specific instructions

### Overview

Almond Axol is a Python CLI + SDK for the Almond Axol dual-arm robot. Since no physical robot hardware is available in the cloud VM, all development and testing uses the **sim** mode (`--sim`), which renders the robot in a browser via viser.

### Products

Our product website, [almond.bot](https://almond.bot), is the source of truth for what we sell and what each product is called. Read the relevant page before you write about a product, or when you need to understand what hardware a code path is for. It lists specs, options, what's in the box and how the pieces fit together.

| Product | Page | What it is |
|---|---|---|
| Axol | [almond.bot/axol](https://almond.bot/axol) | The dual-arm robot: two 7-DOF arms with grippers. Every setup starts here. |
| Owl Mount | [almond.bot/owl-mount](https://almond.bot/owl-mount) | A rigid T-slot column that bolts Axol to a table or fixture. |
| Ox Cart | [almond.bot/ox-cart](https://almond.bot/ox-cart) | A height-adjustable cart with a manual crank lift and leveling casters. |
| Jelly Mobile | [almond.bot/jelly-mobile](https://almond.bot/jelly-mobile) | A powered omni-wheel base with a battery and a telescoping lift. It is a base, not a robot. |
| Mantis UMI | [almond.bot/mantis-umi](https://almond.bot/mantis-umi) | A pair of handheld grippers for collecting data without a robot, tracked by Quest controllers or Lighthouse trackers. |
| Camera Kit | [almond.bot/camera-kit](https://almond.bot/camera-kit) | Two ZED X One S wrist cameras and a ZED X Mini head camera, with mounts and GMSL2 cables. |
| Compute | [almond.bot/compute](https://almond.bot/compute) | The onboard NVIDIA Jetson: Orin NX 16GB, AGX Orin 64GB or Thor 128GB. |
| PSU | [almond.bot/psu](https://almond.bot/psu) | The 24 V power supply: Standard (desktop) or Industrial (with E-Stop and brake resistor). |

Other sites: the docs are at [docs.almond.bot](https://docs.almond.bot) (sources in `docs/`), the control panel at [axol.almond.bot](https://axol.almond.bot) (sources in `web/app`), the agent page at [agent.almond.bot](https://agent.almond.bot) (sources in `web/agent`), and drawings and CAD at `downloads.almond.bot`. Write the website as `https://almond.bot`, without `www.`. Don't copy prices into the repo, because they change.

### Writing docs and UI text

These rules cover everything a customer reads: `docs/`, the web UI under `web/`, settings help in `almond_axol/serve/settings.py`, command and diagnostic descriptions, and CLI help and log lines meant for operators. Code comments, docstrings and commit messages are not covered. Write for an operator standing next to the robot, not for the engineer who wrote the code. Read your text back before you commit it, out loud if that helps. If a sentence only makes sense to someone who saw the diff, rewrite it.

**Names.** Use the product names in the table above. Jelly Mobile (short form **Jelly**) is a base, not a robot: write "Axol on Jelly", never "the Jelly robot". Never name our own test units ("the jelly robot", "our in-house Axol"). Call a control by the label it has in the UI, in bold, and don't invent names for features.

**Describe the product as it is now.** Leave out history and tuning notes: no dates, no "used to", "older", "now", "no longer" or "new", no A/B results ("30% rougher", "−57% ripple", "over three interleaved rounds"), and no record of how a default was chosen. That belongs in the commit message. Give a number only when the reader needs it: a time to plan for, a limit, a value to type.

**Say what the reader does and what happens.** Leave out implementation detail and design rationale unless it changes what the reader does. Don't explain security boundaries or internal plumbing ("the web API deliberately accepts neither path", "the observer pairs each command with its feedback"). Put internals on an Advanced or API page, or leave them out.

**Short, plain sentences.**
- One idea per sentence and at most four sentences per paragraph. When a paragraph lists several behaviors, flags or cases, make it a list or a table.
- No em dashes. Use a period, a comma, a colon or parentheses. Use at most one parenthetical per sentence, and never nest them. Don't chain clauses with semicolons.
- Every sentence must make sense on its own. Never point at something that isn't there ("the numbers above", "the older quick profile") or at a version the reader never saw.
- Prefer common words. Avoid filler and coinages such as "deliberately", "genuinely", "exactly", "simply", "just", "at once", "its own" ("the core's own law"), "plumbing", "ad hoc", "heals itself", "that beats", "nothing to enable", "lights up". Don't use arrows (→, ↔) in prose.
- Lead with the action. Write "Run `axol tune.factory`", not "Calibration is performed by running ...".

**Page front matter.** `title` is a short noun phrase ("Calibrating Axol"). `description` is one sentence of 20 words or fewer that says what the page helps you do.

**UI text.**
- Read each screen as a customer who bought Axol and has never seen the code. A sentence that only makes sense if you know how the code works ("it sets the body IK keeps the arms clear of") fails. Say what it means for the customer ("so the arms don't hit the mount").
- Use product names, not coinages ("Axol on Ox Cart", not "Axol × Ox"), and no game-like wording ("In play", "unlock", "character").
- Say each thing once on a screen. Don't repeat the same hint on every card and in the header.
- Buttons are a verb plus an object ("Start recording"). Labels are one to three words.
- A tooltip or hint is one short sentence. It says what the control does, not how it is built.
- An error says what went wrong and what to do next ("Left arm not found on can_alm_axol_l. Check the USB cable, then press Retry.").
- Capitalize the first word only, and keep the same word for the same thing across the page and the docs.
- When you change visible text, update any test that matches on it.

### Releases and safety fixes

A release is a `vX.Y.Z` tag with hand-written GitHub release notes (sections **New features**, **Bug fixes**, **Docs**), cut by a "Bump version to X.Y.Z and sync docs" PR; the release workflow publishes it to PyPI and attaches the offline bundle. Installs see a release only through the tag, so the self-updater (`almond_axol/serve/update.py`) compares versions.

A **safety fix** is a change that prevents injury or damage to the robot (a lift that kept moving with uneven legs, arms dropped on stop, a base that drove itself). When a release carries one, mark it in the release PR:

1. Add an entry to `almond_axol/safety_fixes.json` (the release version, the PR, one sentence on what could go wrong, one on what to do until the update). The self-updater fetches the newest release's copy of this file and the control panel, the agent page, `axol serve`'s log and `axol version` warn from it, so the entry must name the release that carries the fix.
2. Add the same row to `docs/safety-fixes.mdx` (`tests/test_safety_fixes.py` checks the two agree).
3. Start the release notes with a **Safety** section naming the fix and what to do until the update.

### Running the application

- **Sim teleop** (the primary way to exercise the app without hardware): `uv run axol teleop --sim`
 - Opens a viser 3D viewer at `http://localhost:8002` and a VR WebSocket server on port 8000.
 - With no VR headset connected the arms just hold the rest pose. To actually drive them, either use the `Sim` SDK directly (`sim.motion_control(left=..., right=...)`, see the `Sim` docstring in `almond_axol/robot/sim.py`) or connect a WebSocket client to `wss://localhost:8000/ws` (self-signed cert — disable TLS verification) and stream `VRFrame` JSON with both `l_lock`/`r_lock` true to engage tracking.
 - The viser server persists engage/IK state across teleop restarts only within one process; if a WebSocket client leaves tracking engaged and reconnects, restart the `teleop` process for a clean engage.
 - **Sim scene (agent page).** A sim Teleop publishes a simulated head depth camera into `scene/feed` (`scene/sim.py`, the `teleop` world from `nav/sim.py::teleop_world`: the office plus a table with four coloured items at `TELEOP_START`). On Axol on Jelly v2 (`jelly.design v2`) it also runs a simulated Livox (`lidar_link.set_sim_lidar`), and the live map starts at the sim base's pose so the scene, map and world line up. The scene worker and the sim lidar live in the `axol serve` process, so start it through the server's API (`axol serve`, then `POST /api/op/start` with `{"op": "teleop", "args": {"sim": true}}`, and open `/agent/` to watch it). The page has no simulation control, and a bare `axol teleop --sim` only exercises the depth source. `tests/test_teleop_scene_e2e.py` runs the whole loop (scene chunks against the world, a pick, map alignment, save map, localize, nav preview, cleanup on stop) without hardware. On macOS, torch (loaded by `/api/commands`) and `small_gicp` each bundle libomp and a serve process that loads both can crash; Linux and the Jetson are unaffected, and Jelly v1 (no lidar) avoids it locally.

### Web front-end (second product)

The browser UIs live under `web/`, an npm workspace with two Vite + React apps. Node 22 is available; `web/` is **not** covered by `uv sync`. Install, build and dev commands are in `web/README.md`.

- **`web/app`: the control panel, Diagnostics dashboard and VR headset app**, for every Axol (Owl Mount, Ox Cart, Jelly v1 and v2, parcel or parallel gripper, with or without cameras or a lidar). `axol serve` serves it at `/` (`/control`, `/diagnostics`, `/vr`), and axol.almond.bot hosts it. It needs the `packages/axol-vr-client` workspace built first.
- **`web/agent`: the agent page**, the full-screen Teleop view with the chat agent, 3D scene, lidar map and navigation, made for Axol on Jelly v2. The shell is `web/agent/src/routes/TeleopPage.tsx`, and the 3D view and driving controls are `web/agent/src/components/teleop/teleop-workspace.tsx`. `npm run build` copies its build into `web/app/dist/agent/` (`web/scripts/stage-agent.mjs`), so `axol serve` serves it at `/agent/` (`AGENT_PAGE_DIR` in `serve/app.py`) and the wheel and `axol web.install` carry it. agent.almond.bot hosts it from `web/agent/vercel.json`. Its asset URLs are relative (`base: "./"`), so one build works at both paths.
- **Keep-ready.** Run as the installed service, `axol serve` can keep Teleop running by itself with the arm motors off (`almond_axol/serve/ready.py`, `teleop.start_motors=false`), so the cameras, the 3D scene and the IK solver are always up. The **Keep Teleop ready** setting (`system.keep_teleop_ready`: off, on; `serve/settings.py::keep_teleop_ready`) decides, and it is off by default: the service starts nothing by itself. The agent page starts Teleop with the arm motors off when it opens on an idle robot (`TeleopPage.tsx`, once per robot computer it connects to). `--keep-ready` / `--no-keep-ready` override it, and a hand-run server starts nothing until asked. It never turns the arm motors on: the **Motors** switch (both UIs) does that inside the running session (`POST /api/teleop/motors`, `VRTeleop.request_motors`). **Stop Teleop** stops it and keeps it stopped until **Start Teleop** (the keeper's pause). Another operation, an update or a diagnostics run stops an idle (motors off) Teleop first, and the keeper starts it again afterwards.
- Changes on this branch must keep `web/app` working for every robot. Check a change against a Jelly v1 or Owl Mount setup (no lidar), not only Axol on Jelly v2.

### Linting

- `ruff check .` and `ruff format --check .` — ruff is not a project dependency; it's pinned in `.pre-commit-config.yaml` (see the `rev:` field). Easiest: `uv tool install pre-commit && pre-commit run --all-files`, which uses the pinned version automatically. Or install ruff directly at the same version, e.g. `uv tool install ruff@0.9.7`.

### Testing

- Python unit tests live in `tests/` (mostly stdlib `unittest`, with some pytest-style modules): run the whole suite with `uv run pytest`, which also enforces the 30% branch-aware coverage floor from `pyproject.toml`. Add `-n auto --dist loadscope` (pytest-xdist, as CI does) to spread it across cores. Tests share a worker process, so restore any process-wide state a test changes (the GC, signal handlers, env vars). `uv run python -m unittest discover -s tests` still works for the `unittest` modules. They run without hardware — hardware-facing modules are exercised through mocks — but several import the `lerobot` extra at module level, so run them from `uv sync --extra sim --extra lerobot --dev` (a bare `--extra sim` sync leaves ~9 modules failing to import). Add a `tests/test_<module>.py` alongside behaviour changes. For anything the suite doesn't cover, validate by importing the package and exercising the `Sim`-based code paths.
- Run the web unit/component suite from `web/` with `npm test`; use `npm run lint`, `npm run format:check`, and `npm run build` for the remaining front-end gates. GitHub Actions (`.github/workflows/ci.yml`) runs the Python and Web gates on every PR.
- MuJoCo is pinned exactly (`mujoco==3.11.0` in `pyproject.toml`), along with `mink`, `qpsolvers` and `daqp`: the Mink IK backend's numerical reference (`tests/test_mink_ik_parity.py`) is exact, and MuJoCo changes collision rows between releases. `almond_axol/robot/gravity.py` handles both the pre-3.10 and 3.10+ `mj_fullM` APIs (`tests/test_gravity.py` covers both). `uv.lock` alone does not protect `uv tool install` / `pip install` (they re-resolve), so the pin is deliberate; move MuJoCo, the Mink stack, the reference fixture and `uv lock` together.
- Two IK backends ship in the core dependencies: `jax` (Pyroki, the default) and `mink`. One switch selects it for every operation: the **Settings → Robot → IK solver** setting (control panel or agent page) (`kinematics.backend` in `~/.almond/settings.json`), which fans out to `KinematicsConfig.backend` (teleop / collect-data's teleop) and `AxolRobotConfig.cartesian_controller` (LeRobot ops). Collection sessions refuse a mismatch between the two. See `docs/operations/mink.mdx`.
- `axol calibration.lidar` (`lidar/alignment.py`, `cli/lidar/align.py`) measures the lidar's heading and the upper body's shift on Jelly from a drive (hand-eye between the lidar's odometry and the head camera). The heading goes into `lidar.json`, the shift into `jelly_alignment.json`, which `calibrated.resolve` and `recording/mcap/scene.py::Scene.build` apply to the joint above `root`. It and `diag.sensor-align` are `CommandDef(beside_teleop=True)`: they listen to a running Teleop, so the server starts them without stopping it.
- Live Teleop solves, plans and draws with one model per session: the bundled URDF with this robot's camera calibration applied (`almond_axol/kinematics/calibrated.py`: fitted joint zero offsets, each arm's mount rotation on the shoulder bar (leveled on the wrist cameras' IMUs) and fitted joint axes baked into the joints, fitted camera mounts in place of the nominal fixed joints). `cli/teleop.py` resolves it once at start (`calibrated.start_session`) into `KinematicsConfig.model_urdf`, and the IK workers, the page's planner, the 3D scene, the agent and `/api/urdf/*` load that file. The calibration tools, data collection's IK and the sim keep the bundled model. `tests/test_calibrated_model.py` covers the sign convention (a round trip through the calibration solver), each fallback and each consumer. `policy/mink_ik/*.py` is pinned by hash (`tests/test_mink_ik_parity.py`), so the Mink backend gets its calibrated model through `kinematics/mink_backend.py::_build_ik`, without edits there.
- The Rust realtime core (`rust/axol-rt`, the required hardware control backend) has a `cargo test` suite: golden filter vectors pinned to the Python originals, wire-protocol round trips, and a damping dissipated-power comparison. `uv run python rust/axol-rt/tools/rt_proto_check.py` exercises the built binary's Unix-socket protocol without CAN. `cargo test stall_detection_live -- --ignored` needs the CAN interfaces up with motors unpowered.

- The arm hub firmware (RP2350) is developed in the circuits-py repo (`designs/axol_hub/firmware`); only the built image ships here, as `almond_axol/hub/axol_hub.uf2`, and every bring-up reflashes a hub reporting an older `bcdDevice` (`almond_axol/hub/firmware.py`). To take a new firmware, copy circuits-py's built `firmware.uf2` over `axol_hub.uf2` and set `FIRMWARE_VERSION` to the `AXOL_HUB_FW_VERSION` it was built with; `tests/test_hub_firmware.py` checks the image reports that version.

### Dependency extras

| Extra | Purpose |
|-------|---------|
| `sim` | viser (browser 3D visualizer) — needed for sim mode |
| `sam3` | The vision models (SAM 3, and SAM 2.1 when it can't load; transformers 5 + torch) for the agent's visual servoing (`almond_axol/servo`). Optional: without it the servo runs only in sim (colour segmenter) and a pick goes in as planned. The `facebook/sam3` weights are gated (accept the SAM License, then `hf auth login`). SAM 2.1 is Apache 2.0 and not gated. `agent.vision_model` chooses one. `agent/sight.py` finds and checks surveyed items with it. Tests never load one; `scripts/servo_bench.py --all` times them. On a Thor, `axol provision` also builds SAM 3's image encoder for TensorRT (`servo/trt.py`, about twice as fast). An engine fits only the JetPack, GPU and weights it was made with; without one that fits, SAM 3 runs in PyTorch |
| `lerobot` | LeRobot data collection/policy — requires hardware + ZED cameras. Not needed for teleop camera streaming: the ZED SDK cameras live in `almond_axol/video/zed_sdk.py` and `almond_axol/lerobot/camera` only wraps them in LeRobot's `Camera`/`CameraConfig` |

For cloud development: `uv sync --extra sim --extra lerobot` (the `lerobot` extra is import-time required by part of the test suite; `--extra sim` alone is enough to run sim teleop).

**On a real robot (Jetson/tegra host), never run a bare `uv sync --extra sim`.** The robot's venv also carries the `lerobot` extra plus out-of-band installs — `pyzed` (from `~/.almond/wheels/`) and PyGObject (`pygobject>=3.50,<3.52`, built against the system gobject-introspection) — and an exact sync silently removes them, which kills camera streaming (no `pyzed` for the SDK fallback — teleop logs a `zed.install` hint — and no `gi` for the gst relay) and data collection (`No module named 'lerobot'`). Restore with `uv sync --extra sim --extra lerobot` then `uv pip install ~/.almond/wheels/pyzed-*.whl "pygobject>=3.50,<3.52"`. Do **not** install the self-built `jaxlib` / `jax_cuda12_*` wheels from `~/.almond/wheels/` — they were compiled against cuDNN 9.8 while JetPack ships 9.3, so the IK worker's first solve crashes (`RET_CHECK failure ... dnn_support != nullptr`); the lock's CPU jaxlib runs IK at full teleop rate.

### Gotchas

- Python 3.13+ is required (`.python-version` pins `3.13`; the installer, **Update** and the offline bundle use it too). The VM ships with 3.12; use `uv python install 3.13` if needed. The package itself allows `>=3.12` for LeRobot users. Python 3.12's asyncio hangs at `asyncio.run` exit if it cancels a subprocess that is still starting (fixed in 3.13): tests that leave a `SelfUpdater.status()` background `git ls-remote` pending must stub `_schedule_remote_refresh`, so the suite also passes on 3.12.
- The `uv` package manager must be on PATH (`$HOME/.local/bin`).
- Hardware-dependent commands (`can.setup`, `motor.*`, `gravity-comp`, `tune.*`, `zed.*`, `collect-data`, `collect-dagger`, `run-policy`) will fail without physical robot/CAN bus — this is expected.
- Lidar and navigation: `almond_axol/lidar` is a pure-Python driver for the Livox Mid-360 (protocol in `livox.py`, streaming in `stream.py`); `almond_axol/nav` builds odometry, maps, localization, planning and driving on it with `small_gicp`. Without hardware, use the simulated office: `uv run axol nav.map demo --sim`, then `uv run axol nav.run demo --sim` (map view on port 8010). `tests/test_nav.py` runs the closed loop in that simulator. `lidar.setup` writes a NetworkManager profile (`axol-lidar`) with /32 routes so the lidar's factory `192.168.1.x` subnet never shadows the robot's LAN. The profile also keeps DHCP on (`ipv4.method auto`, `dhcp-timeout infinity`): it is the only profile for that port, so a router cable plugged in there must still get a lease and a default route. Only one process can bind the lidar's ports; it forwards packets over loopback (`tap_port`, 56601) to any other `LidarStream`, which takes the ports over when the owner exits. `axol serve` reads it on demand for the agent page and the control panel's map (`serve/lidar_link.py`, `/api/lidar/ws`); with `?map=1` it also runs a live map or localizes on a saved one (`serve/lidar_map.py`) for the page's map (`web/agent/src/components/lidar/map-toolbar.tsx` holds the controls). **Save map** saves the live map in the same format as `nav.map` (the live map feeds a `MapBuilder`), so an operator maps by driving Jelly from the page with a game controller. **Update map** opens an update of a saved map and, while Teleop runs, a tour of it: the update runs a `NavSession` fed with its own odometry poses, and `nav/tour.py` picks viewpoints that cover the map and drives them through that session (`NavApi.request_tour` / `nav-tour-start` / `nav-tour-stop`; `tests/test_nav_tour.py` and `tests/test_serve_lidar_tour.py`). The `sensors` operation only streams the cameras (`uses_can_bus=False`, so it needs no arms).

### Tuning a real robot (guiding an operator)

When asked to diagnose or tune a robot's arms (oscillation, shake, calibration, "one arm still oscillates"), follow the playbook skill `axol-robot-tuning` — `.claude/skills/axol-robot-tuning/SKILL.md` and its `reference/` files. Claude Code loads it from `.claude/skills/`, Codex from `.agents/skills/` (a symlink to the same folder — edit the `.claude` copy); any other agent should read it before acting. It sets the safety rules (no firmware position loops, guards on, the operator runs anything that moves), and the tools it drives: `scripts/robot_report.py` (read-only intake), `scripts/can_trace.py record|summary` (is the command or the controller oscillating), `scripts/creep_motions.py` (test motions), `scripts/tuning_queue.py` (guarded, interleaved A/B runs with a verdict) and `scripts/ext_imu.py` (an IMU the operator mounts on their own end-effector when the robot has no wrist cameras).
