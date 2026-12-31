# Almond Axol SDK

[![CI](https://github.com/almond-bot/axol/actions/workflows/ci.yml/badge.svg)](https://github.com/almond-bot/axol/actions/workflows/ci.yml)

<img src="assets/axol.png" width="400" alt="Axol dual-arm robot" />

Command-line interface and Python SDK for the Almond Axol dual-arm robot. CLI invoked as `axol <command> [flags]`.

The browser UIs live under [`web/`](web/), and `axol serve` serves them:

- The **control panel** runs every operation from a browser. It includes the **Diagnostics** dashboard and the VR headset app, and is also hosted at [axol.almond.bot](https://axol.almond.bot).
- The **agent page** is a full-screen Teleop view for Axol on Jelly v2, with a 3D scene, the lidar map and a chat agent. It is also hosted at [agent.almond.bot](https://agent.almond.bot).

See [`web/README.md`](web/README.md) for the front-end details.

The full documentation is hosted at [docs.almond.bot](https://docs.almond.bot). The sources live under [`docs/`](docs/), and the pages below link to them.

**New here?** See [Teleoperation](https://docs.almond.bot/operations/teleop) to go from installation to a live session, or the [control panel guide](https://docs.almond.bot/guides/control-panel) to drive Axol from a browser.

## Requirements

- **Linux**
- **Python 3.12+** (the hosted installer bundles 3.13)
- **(Optional) NVIDIA Jetson** (e.g. a ZED Box) — required for the GMSL-attached ZED cameras (data collection / policy inference).

## Installation

### One-command install (recommended)

One command installs `uv`, the `axol` CLI (from PyPI, with the `lerobot`, `sim`, and `tracker` extras), and a root systemd service that keeps `axol serve` running at boot:

```bash
curl https://axol.almond.bot/install -fsS | bash
```

Then open [axol.almond.bot](https://axol.almond.bot) and connect to the machine. The install tracks [releases](https://github.com/almond-bot/axol/releases): when a newer release exists, the control panel shows an update banner, and pressing **Update** installs the new release and restarts the server. The installed service starts no operation by itself and never turns the arm motors on.

On aarch64/Jetson, PyPI's pinned Torch 2.10 wheel is CPU-only. Local CUDA policy inference needs an explicitly managed JetPack-compatible Torch + Torchvision build; otherwise use remote inference or `--device cpu`. The hosted update paths refuse to overwrite an existing custom/CUDA build.

### Development install

Install the package from a clone using [`uv`](https://docs.astral.sh/uv/) — every dependency resolves from PyPI (kinematics comes through our published forks, `almond-pyroki` and `almond-jaxls`):

```bash
uv sync
```

Then activate the virtual environment so the `axol` CLI is on your path (or prefix every command with `uv run`):

```bash
source .venv/bin/activate
```

Install optional dependency groups as needed:

| Extra | Contents | When to use |
|---|---|---|
| `lerobot` | LeRobot (from PyPI, pinned to 0.6.1) | `collect-data`, `run-policy` |
| `sim` | viser | `teleop --sim` |
| `tracker` | Lighthouse bridge dependencies | `tracker.bridge`, Mantis tracking |
| `sam3` | Hugging Face Transformers with SAM 3 and SAM 2.1 | The agent's visual servoing |
| `realsim` | Open3D, CoACD and scikit-image | `realsim.*`, simulator twins of a scanned area |

```bash
uv sync --extra lerobot --extra sim --extra tracker   # hosted feature set
```

The ZED Python bindings (`pyzed`) are not on PyPI and must be installed separately after the ZED SDK is installed:

```bash
axol zed.install
```

Streaming the ZED cameras to the headset (`teleop --cameras`, `collect-data`) encodes on the Jetson's NVENC via GStreamer and sends over WebRTC with aiortc. The encode path needs the system GStreamer NVENC tools plus the patched ZED source plugins, so it isn't a dependency extra. Install it once:

```bash
axol gst.install
axol gst.build-zed   # build the patched ZED source plugins (needs the ZED SDK)
```

`axol provision` runs both of these and, on a Jetson (Orin NX, AGX Orin, Thor), also pins the NVENC/VIC/GPU and CPU clocks and steers the CAN interrupt for the real-time loops. It is the one command a host needs; the installer's systemd unit re-applies the per-boot part (`axol provision --boot`) at every boot.

Before using any motor or robot commands, initialize the CAN hardware:

```bash
axol can.setup
```

To drive Axol from a browser instead of the terminal, build the web UI once (it's served by `axol serve`):

```bash
cd web
npm install
npm run build   # the control panel, the VR app and the agent page, in web/app/dist
```

See the [installation guide](https://docs.almond.bot/installation) for the full walkthrough.

## Testing

The automated suite is hardware-independent: robot, CAN, ZED, and headset boundaries are exercised through protocol and API contracts, while simulation-capable code is imported with the `sim` extra. Several modules import the `lerobot` extra at import time, so install both. CI enforces aggregate coverage floors of 30% for the Python package and 75% for the tested browser libraries.

```bash
# Python unit/integration tests, coverage, lint, and package builds
uv sync --extra sim --extra lerobot --dev
uv run pytest
uvx --from ruff==0.9.7 ruff check .
uvx --from ruff==0.9.7 ruff format --check .
uv build

# React/TypeScript tests, lint, formatting, and production build
cd web
npm ci
npm test
npm run lint
npm run format:check
npm run build
```

Pull requests must pass the `Python` and `Web` GitHub Actions checks before merging to `main`.

## Sitemap

### Get Started

- [Overview](https://docs.almond.bot)
- [Hardware Overview](https://docs.almond.bot/hardware) — Axol, the Owl Mount / Ox Cart / Jelly Mobile mounts, the Camera Kit, and the Compute Kit
- [Hardware Setup](https://docs.almond.bot/hardware-setup) — step-by-step guides for each mount (standalone, Owl Mount, Ox Cart, Jelly), the cameras, the lidar and the Advantech Thor
- [Installation](https://docs.almond.bot/installation)
- [Safety fixes](https://docs.almond.bot/safety-fixes) — the releases that fix a problem that can hurt someone or damage the robot, and how Axol warns you

### Operations

Every operation runs from the control panel or the CLI:

- [Teleoperation](https://docs.almond.bot/operations/teleop) — drive the robot live (or in sim)
- [Gravity Compensation](https://docs.almond.bot/operations/gravity-comp) — hold the arms weightless for hand-guiding
- [Data Collection](https://docs.almond.bot/operations/data-collection) — record teleop episodes to a LeRobot dataset
- [Replay Dataset](https://docs.almond.bot/cli/replay-dataset) — replay a recorded dataset episode on the robot, once or on a loop
- [Run Policy](https://docs.almond.bot/operations/run-policy) — run a trained policy, local or remote inference
- [Run Your Own Policy](https://docs.almond.bot/operations/custom-policy) — drive the arms from your own (non-LeRobot) model via the `almond_axol.policy` SDK
- [DAgger Collection](https://docs.almond.bot/operations/dagger) — run a policy while correcting it from VR, recording the corrections
- [Mapping and Navigation](https://docs.almond.bot/guides/navigation) — map a space with the lidar and drive Axol on Jelly to waypoints

### Mantis

- [Mantis Hardware](https://docs.almond.bot/mantis/hardware) — handheld rigs for collecting demonstrations without moving the robot
- [Mantis Tracking](https://docs.almond.bot/mantis/tracking) — set up Quest or Lighthouse tracking as the pose source

### Remote Teleop

- [Remote Teleop](https://docs.almond.bot/guides/remote-teleop) — drive over the internet by sideloading Tailscale on a Meta Quest

### Web interfaces

- [Control panel](https://docs.almond.bot/guides/control-panel) — run every operation from a browser via `axol serve`
- [Diagnostics dashboard](https://docs.almond.bot/guides/diagnostics-dashboard) — motor telemetry, tests, calibration and tuning
- [VR interface](https://docs.almond.bot/guides/vr-interface) — the Meta Quest app
- [Agent page](https://docs.almond.bot/guides/agent-page) — the full-screen 3D view for Axol on Jelly v2
- [Agent](https://docs.almond.bot/guides/agent) — give Axol tasks in plain words

### Advanced

- [Development install](https://docs.almond.bot/advanced/development-install) — clone + `uv sync`, optional extras, building the web UI

### CLI Reference

- [Command configuration](https://docs.almond.bot/cli/configuration) — draccus config model for `teleop`, `gravity-comp`, `waypoints`, `jog`, `collect-data`, `collect-dagger`, `replay-dataset`, `run-policy`, `inference-server`
- [`serve`](https://docs.almond.bot/cli/serve) — the control panel, the agent page and the API server
- [`version`](https://docs.almond.bot/cli/version) — the installed version, the newest release and any safety fixes the install is missing
- [`can.setup`](https://docs.almond.bot/cli/can-setup)
- [`can.enable`](https://docs.almond.bot/cli/can-enable)
- [`can.driver`](https://docs.almond.bot/cli/can-driver)
- [`can.ethernet`](https://docs.almond.bot/cli/can-ethernet) — run an Almond CAN Hub rev 2 over Ethernet
- [`hub.info`](https://docs.almond.bot/cli/hub-info)
- [`hub.flash`](https://docs.almond.bot/cli/hub-flash) — Axol Hub, Mantis Hub and Almond CAN Hub rev 2 firmware (the arm hub updates automatically on bring-up)
- [`lift.home`](https://docs.almond.bot/cli/lift-home)
- [`lift.goto`](https://docs.almond.bot/cli/lift-goto)
- [`lift.update`](https://docs.almond.bot/cli/lift-update)
- [`safety.status` / `safety.stop` / `safety.start`](https://docs.almond.bot/cli/safety) — software E-Stop on a Jelly with a safety board
- [`safety.update`](https://docs.almond.bot/cli/safety-update) — update the safety board's firmware over CAN
- [`mantis.update`](https://docs.almond.bot/cli/mantis-update) — Mantis rig firmware over CAN
- [`brain.status` / `brain.set` / `brain.config` / `brain.update`](https://docs.almond.bot/cli/brain) — the Axol Brain's status lights
- [`motor.info`](https://docs.almond.bot/cli/motor-info)
- [`motor.health`](https://docs.almond.bot/cli/motor-health)
- [`diag.arm-cycle`](https://docs.almond.bot/cli/diag-arm-cycle)
- [`diag.arm-cycle-release`](https://docs.almond.bot/cli/diag-arm-cycle-release)
- [`diag.teleop-jitter`](https://docs.almond.bot/cli/diag-teleop-jitter)
- [`diag.offline`](https://docs.almond.bot/cli/diag-offline)
- [`diag.lift-cycle`](https://docs.almond.bot/cli/diag-lift-cycle)
- [`diag.base-cycle`](https://docs.almond.bot/cli/diag-base-cycle) — drive Jelly and its lift through repeated moves
- [`diag.zed-cable`](https://docs.almond.bot/cli/diag-zed-cable)
- [`diag.sensor-align`](https://docs.almond.bot/cli/diag-sensor-align) — measure how far apart the lidar and the cameras put the same surfaces
- [`motor.set-can-id`](https://docs.almond.bot/cli/motor-set-can-id)
- [`motor.set-zero-pos`](https://docs.almond.bot/cli/motor-set-zero-pos)
- [`motor.dump-config`](https://docs.almond.bot/cli/motor-dump-config)
- [`motor.set-config`](https://docs.almond.bot/cli/motor-set-config)
- [`motor.restore-config`](https://docs.almond.bot/cli/motor-restore-config)
- [`motor.flash`](https://docs.almond.bot/cli/motor-flash)
- [`motor.burn-in`](https://docs.almond.bot/cli/motor-burn-in): ID, zero and long-run test for loose motors on a test stand
- [`teleop`](https://docs.almond.bot/cli/teleop)
- [`collect-data`](https://docs.almond.bot/cli/collect-data)
- [`collect-dagger`](https://docs.almond.bot/cli/collect-dagger)
- [`migrate-dataset`](https://docs.almond.bot/cli/migrate-dataset)
- [`replay-dataset`](https://docs.almond.bot/cli/replay-dataset)
- [`run-policy`](https://docs.almond.bot/cli/run-policy)
- [`inference-server`](https://docs.almond.bot/cli/inference-server)
- [`policy.check`](https://docs.almond.bot/cli/policy-check) — exercise a custom policy endpoint without a robot
- [`provision`](https://docs.almond.bot/cli/provision)
- [`rt.install`](https://docs.almond.bot/cli/rt-install)
- [`zed.driver`](https://docs.almond.bot/cli/zed-driver)
- [`zed.sdk`](https://docs.almond.bot/cli/zed-sdk)
- [`zed.depth-model`](https://docs.almond.bot/cli/zed-depth-model)
- [`zed.install`](https://docs.almond.bot/cli/zed-install)
- [`gst.install`](https://docs.almond.bot/cli/gst-install)
- [`gst.build-zed`](https://docs.almond.bot/cli/gst-build-zed)
- [`jetson.setup`](https://docs.almond.bot/cli/jetson-setup)
- [`lidar.setup`](https://docs.almond.bot/cli/lidar-setup)
- [`lidar.info`](https://docs.almond.bot/cli/lidar-info)
- [`lidar.view`](https://docs.almond.bot/cli/lidar-view)
- [`lidar.record`](https://docs.almond.bot/cli/lidar-record)
- [`calibration.lidar`](https://docs.almond.bot/cli/calibration-lidar) — measure the lidar's heading and where the upper body sits on Jelly
- [`nav.map`](https://docs.almond.bot/cli/nav-map)
- [`nav.run` / `nav.goto`](https://docs.almond.bot/cli/nav-run)
- [`nav.waypoint`](https://docs.almond.bot/cli/nav-waypoint)
- [`nav.history`](https://docs.almond.bot/cli/nav-history)
- [`agent.script`](https://docs.almond.bot/cli/agent-script) — run an approved agent script
- [`station.marker`](https://docs.almond.bot/cli/station-marker) — print markers for the agent's taught stations
- [`realsim.*`](https://docs.almond.bot/cli/realsim) — build a simulator twin of a scanned area
- [`tracker.*`](https://docs.almond.bot/cli/tracker) — Mantis tracker setup: bridge, identify, pair, install, and base-station checks
- [`tune.pid`](https://docs.almond.bot/cli/tune-pid)
- [`tune.friction`](https://docs.almond.bot/cli/tune-friction)
- [`tune.breakaway`](https://docs.almond.bot/cli/tune-breakaway)
- [`tune.a4`](https://docs.almond.bot/cli/tune-a4)
- [`tune.gravity`](https://docs.almond.bot/cli/tune-gravity)
- [`tune.factory`](https://docs.almond.bot/cli/tune-factory)
- [`calibration.pull`](https://docs.almond.bot/cli/tune-factory#calibration-pull)
- [`calibration.push`](https://docs.almond.bot/cli/tune-factory#calibration-push)
- [`tune.motion`](https://docs.almond.bot/cli/tune-motion)
- [`tune.tf` / `motion.chirp`](https://docs.almond.bot/cli/tune-tf)
- [`tune.filter`](https://docs.almond.bot/cli/tune-filter)
- [`motion.build` / `motion.list`](https://docs.almond.bot/cli/motion-build)
- [`tune.repeatability`](https://docs.almond.bot/cli/tune-repeatability)
- [`gravity-comp`](https://docs.almond.bot/cli/gravity-comp)
- [`waypoints`](https://docs.almond.bot/cli/waypoints)
- [`jog`](https://docs.almond.bot/cli/jog)

### Python API

- [Core Concepts](https://docs.almond.bot/api/concepts)
- [`almond_axol.robot`](https://docs.almond.bot/api/robot) — `Axol`, `Sim`, configuration, gravity compensation
- [`almond_axol.kinematics`](https://docs.almond.bot/api/kinematics)
- [`almond_axol.teleop`](https://docs.almond.bot/api/teleop)
- [`almond_axol.vr`](https://docs.almond.bot/api/vr)
- [`almond_axol.zed`](https://docs.almond.bot/api/zed)
- [`almond_axol.motor`](https://docs.almond.bot/api/motor)
- [`almond_axol.lerobot`](https://docs.almond.bot/api/lerobot)
- [`almond_axol.policy`](https://docs.almond.bot/api/policy) — serve your own model to `run-policy` / `collect-dagger`: joints + camera frames in, action chunks out
- [Custom policy interface](https://docs.almond.bot/api/policy-plan) — the wire contract underneath, for endpoints outside Python
- [`almond_axol.lidar`](https://docs.almond.bot/api/lidar)
- [`almond_axol.nav`](https://docs.almond.bot/api/nav)
