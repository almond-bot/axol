# Almond Axol Web

The browser UI for the Almond Axol robot. It is one page: the full-screen Teleop view, served by `axol serve` at `https://<robot>:8001/` and hosted at [axol.almond.bot](https://axol.almond.bot).

From the page an operator:

- drives the arms by clicking a point in the 3D view, with the jog buttons, the keyboard or a game controller,
- drives Jelly and sends it to a place on a saved map,
- watches the cameras, the 3D scene and the lidar map,
- sees the state of every motor and the battery,
- changes the robot's settings, runs the calibrations, updates the software, and restarts or shuts down the robot computer.

The robot computer keeps Axol and Jelly connected by itself (`axol serve --keep-ready`, on by default as the installed service) and never turns the motors on. The page's **Motors** switch turns them on and starts Teleop. There is no headset app.

> Docs: [docs.almond.bot/guides/control-panel](https://docs.almond.bot/guides/control-panel). The FastAPI backend the page talks to lives in `almond_axol/serve/`.

## Structure

```
web/
├── app/                              # Vite + React app
│   ├── src/main.tsx                  # mounts the one page
│   ├── src/routes/TeleopPage.tsx     # host polling, start/stop, update, power
│   ├── src/components/teleop/        # the workspace, toolbar menus, settings
│   ├── src/lib/                      # API client (supervisor.ts), view logic
│   ├── src/lib/axol-link/            # camera video (WebRTC) and live settings
│   ├── public/install                # the hosted installer script
│   └── dist/                         # build output, served by `axol serve` and Vercel
└── api/                              # Vercel functions (Stripe checkout)
```

`TeleopPage` owns everything about the host: it polls `/api/op/status`, starts and stops Teleop, and passes the toolbar items and the settings to `TeleopWorkspace`, which owns the 3D view and the driving controls.

| Toolbar item | File                                                       | What it shows                                                                           |
| ------------ | ---------------------------------------------------------- | --------------------------------------------------------------------------------------- |
| Run status   | `components/teleop/run-menu.tsx`, `lib/run-view.ts`        | The **Motors** switch and the status: Ready, Starting, Waiting, Motors off.             |
| Motor health | `components/teleop/health-menu.tsx`, `lib/robot-health.ts` | Faults, every motor's temperature, Jelly's wheels and lift, the battery.                |
| Settings     | `components/teleop/teleop-settings.tsx`                    | Session, Robot, Cameras, Calibration and System tabs.                                   |
| Calibration  | `components/teleop/calibration.tsx`, `lib/calibration.ts`  | Runs the host's calibration commands. Teleop stops for a run and starts again after it. |

The camera video and the live session settings come over the Teleop run's WebSocket (`wss://<robot>:8000/ws`), not the `axol serve` API. `lib/axol-link/` holds that client.

## Develop

```bash
npm install
npm run dev --workspace=app
```

Open the printed URL. A page that `axol serve` did not serve asks for the robot computer's address. To work without a robot, run `uv run axol serve` and start a simulated Teleop through its API: `POST /api/op/start` with `{"op": "teleop", "args": {"sim": true}}`. The page has no simulation control.

## Build

```bash
npm run build --workspace=app     # → app/dist/
```

`axol serve` serves `app/dist/` from a checkout, and `axol web.install` installs a release's build on a robot.

## Check

```bash
npm test               # vitest with coverage, then the node tests in app/test/
npm run lint
npm run format:check
npm run build
```

Coverage is measured on the libraries listed in `vitest.config.ts`.

## Deployment

The app is deployed on Vercel (`vercel.json`). `npm ci` installs from the committed `package-lock.json`, so bump dependencies on purpose and commit the lockfile.

## Teleoperator checkout (`api/`)

The Vercel functions in `api/` take payment for an Almond operator through Stripe Checkout. They deploy with axol.almond.bot and keep the Stripe key off the robot. No page in this app calls them.

| Route                                               | What it does                                                                                                                                                                                                           |
| --------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `GET /api/data-collection/price?price=teleoperator` | The teleoperator's hourly price, read from Stripe. A caller shows this amount, so the price changes in Stripe, not in code.                                                                                            |
| `POST /api/data-collection/checkout`                | Validates the request (`api/_lib/data-collection.ts`) and creates a Checkout Session for hours × the hourly price. The task and example ride along as session and payment metadata, with `service: "data_collection"`. |

There is no webhook here. Beaver's Stripe webhook already receives every checkout on the account: for a paid session tagged `service: "data_collection"` it opens a request under **Sales → Data collection** at beaver.almond.bot and posts it in #sales. Keep the metadata keys (`service`, `request_type`, `collection_method`, `hours`, `task`, `example_kind`, `example`, `operation`) in step with Beaver's `lib/data-collection-math.ts`.

Set these as Vercel environment variables (the key as **sensitive**), with test values on Preview and live values on Production:

| Variable                       | Value                                                                             |
| ------------------------------ | --------------------------------------------------------------------------------- |
| `STRIPE_SECRET_KEY`            | A restricted key (`rk_…`) with **Checkout Sessions: Write** and **Prices: Read**. |
| `STRIPE_TELEOPERATOR_PRICE_ID` | The hourly Price (`price_…`) of a teleoperator for a one-off task.                |

Create the product and price once per Stripe environment, for example with the Stripe CLI:

```bash
stripe products create --name="Teleoperator" \
  --description="An Almond operator controls your Axol to finish a task, per hour"
stripe prices create --product=<prod_id> --currency=usd --unit-amount=<cents per hour> \
  --nickname="Teleoperator"
```
