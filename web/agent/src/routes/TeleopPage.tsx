/**
 * The app's one page: Teleop, full screen. It keeps the robot computer's
 * state (the run, the motors, Jelly, the battery, the saved settings) and
 * hands it to the workspace, and it owns what talks to the host: starting
 * and stopping Teleop, saving settings, updating and powering down.
 *
 * The robot computer keeps Teleop running with the arm motors off: the
 * cameras, the 3D scene and the IK solver are always up. The **Motors**
 * switch turns the arm motors on and off inside that run, and the status
 * menu stops and starts Teleop. The page works with the real Axol only.
 */
import { lazy, Suspense, useCallback, useEffect, useMemo, useRef, useState } from "react"
import { Loader2 } from "lucide-react"
import { Button } from "@/components/ui/button"
import { Card } from "@/components/ui/card"
import { Input } from "@/components/ui/input"
import { useToast } from "@/components/ui/toast"
import { BatteryIndicator } from "@/components/jelly-status"
import { SafetyControl } from "@/components/safety-control"
import { StopArmsDialog, type StopArmsChoice } from "@/components/stop-arms-dialog"
import { CalibrationTab, useCalibration } from "@/components/teleop/calibration"
import { useCalibrationUse } from "@/lib/calibration"
import { HealthMenu } from "@/components/teleop/health-menu"
import { RunMenu } from "@/components/teleop/run-menu"
import { TeleopSettings } from "@/components/teleop/teleop-settings"
import { authorizeCert } from "@/lib/cert-accept"
import { jellyBattery, packsBattery } from "@/lib/jelly-view"
import { runView, teleopSession } from "@/lib/run-view"
import { motorFaultLabels } from "@/lib/safety-view"
import {
  cameraSerials,
  clearOperationLockout,
  fetchBatteryStatus,
  fetchInfo,
  fetchJellyStatus,
  fetchOpStatus,
  fetchRobotStatus,
  fetchSettings,
  fetchUpdateStatus,
  hasScene,
  parseGripper,
  parseJellyDesign,
  parseWristCamera,
  restartHost,
  saveSettings,
  servedByBackend,
  serverHttpBase,
  setServerBase,
  shutdownHost,
  setTeleopMotors,
  startOperation,
  startsWithoutMotors,
  startUpdate,
  stopOperation,
  stopOperationOrAsk,
  type BatteryPacksStatus,
  type FormValue,
  type JellyStatus,
  type OpStatus,
  type RobotStatus,
  type ServerInfo,
  type SessionInfo,
  type SettingsPatch,
  type SettingsSnapshot,
  type UpdateStatus,
  type UpdateTarget,
} from "@/lib/supervisor"

const TeleopWorkspace = lazy(() => import("@/components/teleop/teleop-workspace"))

const HOST_KEY = "axolServerHost"
/** What a simulated run a developer started on the host is restarted with. */
const SIM_ARGS = ["sim", "kinematics.robot_model", "axol.gripper", "kinematics.jelly_design"]
/** Missed status polls in a row before the page says it is offline. */
const OFFLINE_AFTER = 3
// How long to wait before asking the host who it is again after a failed try.
const INFO_RETRY_MS = 3000

const messageOf = (reason: unknown) =>
  (reason instanceof Error ? reason.message : String(reason)).replace(/^Error:\s*/, "")

function loadText(key: string): string {
  try {
    return localStorage.getItem(key) ?? ""
  } catch {
    return ""
  }
}

function saveText(key: string, value: string) {
  try {
    if (value) localStorage.setItem(key, value)
    else localStorage.removeItem(key)
  } catch {
    // A remembered choice is a convenience.
  }
}

/** Call `poll` now and every `ms`, while `enabled`. */
function usePoll(poll: () => void, ms: number, enabled = true) {
  const latest = useRef(poll)
  useEffect(() => {
    latest.current = poll
  })
  useEffect(() => {
    if (!enabled) return
    latest.current()
    const timer = setInterval(() => latest.current(), ms)
    return () => clearInterval(timer)
  }, [ms, enabled])
}

const sleep = (ms: number) => new Promise((resolve) => setTimeout(resolve, ms))

/** Wait until the host runs nothing, up to `timeoutMs`. */
async function waitUntilIdle(timeoutMs: number): Promise<OpStatus> {
  const deadline = Date.now() + timeoutMs
  for (;;) {
    const status = await fetchOpStatus()
    if (!status.running) return status
    if (Date.now() > deadline) throw new Error("Teleop is taking too long to stop. Try again.")
    await sleep(500)
  }
}

export default function TeleopPage() {
  const toast = useToast()

  // Where the robot computer is. Served by it, the page already knows; from
  // anywhere else the operator enters its address once.
  const [host, setHost] = useState(() => {
    const saved = loadText(HOST_KEY)
    setServerBase(saved)
    return saved
  })
  const [hostDraft, setHostDraft] = useState(host)
  // The operator opened the address dialog from the status menu.
  const [changingHost, setChangingHost] = useState(false)

  const [info, setInfo] = useState<ServerInfo | null>(null)
  const [op, setOp] = useState<OpStatus | null>(null)
  const [misses, setMisses] = useState(0)
  const [robot, setRobot] = useState<RobotStatus | null>(null)
  const [jelly, setJelly] = useState<JellyStatus | null>(null)
  const [packs, setPacks] = useState<BatteryPacksStatus | null>(null)
  const [snapshot, setSnapshot] = useState<SettingsSnapshot | null>(null)
  const [update, setUpdate] = useState<UpdateStatus | null>(null)

  const online = op !== null && misses < OFFLINE_AFTER
  // A page left open through a restart of the host talks to a new process.
  const epoch = useRef(0)
  // The page's own address has answered, so the robot computer served it.
  const [ownAnswered, setOwnAnswered] = useState(false)

  usePoll(() => {
    const asked = epoch.current
    fetchOpStatus()
      .then((status) => {
        if (asked !== epoch.current) return
        setOp(status)
        setMisses(0)
        if (!host) setOwnAnswered(true)
      })
      .catch(() => {
        if (asked === epoch.current) setMisses((n) => n + 1)
      })
  }, 1000)

  // The host's identity, once per connection. A new build of the software
  // serves a new page: load it.
  const firstCommit = useRef<string | null>(null)
  useEffect(() => {
    if (!online) return
    let cancelled = false
    let retry: number | null = null
    const load = () => {
      retry = null
      fetchInfo()
        .then((next) => {
          if (cancelled) return
          setInfo(next)
          const commit = next.commit ?? null
          if (firstCommit.current === null) firstCommit.current = commit
          else if (commit && commit !== firstCommit.current && servedByBackend())
            window.location.reload()
        })
        .catch(() => {
          // The page needs it for the 3D scene and the robot's setup: ask again.
          if (!cancelled) retry = window.setTimeout(load, INFO_RETRY_MS)
        })
    }
    load()
    return () => {
      cancelled = true
      if (retry !== null) window.clearTimeout(retry)
    }
  }, [online])

  usePoll(
    () => {
      fetchRobotStatus()
        .then(setRobot)
        .catch(() => {})
      fetchJellyStatus()
        .then(setJelly)
        .catch(() => setJelly(null))
    },
    2000,
    online
  )
  usePoll(
    () => {
      fetchBatteryStatus()
        .then(setPacks)
        .catch(() => setPacks(null))
    },
    5000,
    online
  )
  const loadSettings = useCallback(() => {
    fetchSettings()
      .then(setSnapshot)
      .catch(() => {})
  }, [])
  // Again every few seconds: the robot's model follows Jelly being attached.
  usePoll(loadSettings, 10_000, online)
  const updating = update?.state === "updating"
  usePoll(
    () => {
      fetchUpdateStatus()
        .then(setUpdate)
        .catch(() => {})
    },
    updating ? 2000 : 60_000,
    online
  )

  // -- The run ---------------------------------------------------------------

  const session = op?.session ?? null
  const teleop = teleopSession(session)
  const [solverReady, setSolverReady] = useState(false)

  const [busy, setBusy] = useState(false)
  const act = async (action: () => Promise<void>) => {
    setBusy(true)
    try {
      await action()
    } catch (reason) {
      toast.error(messageOf(reason))
    } finally {
      setBusy(false)
    }
  }

  // Teleop on the robot: the host connects the hardware first. `again` is
  // the run being restarted, so a simulated one comes back as it was.
  // `motors` false starts it with the arm motors off.
  const launch = async (again: SessionInfo | null = null, motors = true) => {
    const args: Record<string, FormValue> = {}
    const inSim = String(again?.args?.sim) === "true"
    if (inSim)
      for (const key of SIM_ARGS) {
        const value = again?.args?.[key]
        if (value != null) args[key] = value as FormValue
      }
    else if (!motors) {
      if (!startsWithoutMotors(info))
        throw new Error("The robot's software is too old for this page. Update it, then try again.")
      args["teleop.start_motors"] = false
    }
    const started = await startOperation("teleop", args, undefined, !inSim)
    setOp((current) => (current ? { ...current, running: true, session: started } : current))
  }

  const [stopChoiceOpen, setStopChoiceOpen] = useState(false)
  const stop = async () => {
    const stopped = await stopOperationOrAsk()
    if ("needsChoice" in stopped) setStopChoiceOpen(true)
    else setOp((current) => (current ? { ...current, session: stopped } : current))
  }
  // The switch stays where the operator put it until the host answers.
  // While Teleop runs it turns the arm motors on and off (the arms go to
  // rest). With nothing running, on starts Teleop and off stops the run.
  const [pending, setPending] = useState<boolean | null>(null)
  const setMotors = (on: boolean) => {
    setPending(on)
    void act(async () => {
      if (view.motorsInTeleop) {
        const motors = await setTeleopMotors(on)
        setOp((current) => (current ? { ...current, motors } : current))
      } else if (on) await launch()
      else await stop()
    }).finally(() => setPending(null))
  }
  const stopTeleop = () => act(stop)
  const startTeleop = () => act(() => launch(null, false))

  // Opening the page starts Teleop with the arm motors off when the robot
  // computer runs nothing, so the cameras, the 3D scene and the map come up.
  // It looks once per robot computer: a run that ends later (an operator
  // stopped it) isn't started again. A robot computer that keeps Teleop
  // ready by itself starts it, or the operator paused it there. A host that
  // can't start with the motors off isn't started from here.
  const opened = useRef<number | null>(null)
  useEffect(() => {
    if (!op || !info || !online || opened.current === epoch.current) return
    opened.current = epoch.current
    if (op.running || op.keepReady?.enabled || !startsWithoutMotors(info)) return
    void launch(null, false).catch(() => {
      // The status line says why the robot isn't ready, and Start Teleop
      // is there to try again.
    })
  }, [op, info, online])
  // Stop the way the operator chose. Gravity comp leaves the motors holding,
  // waits for Teleop to end, then starts gravity compensation, so the arms
  // are never unpowered in between.
  const stopWith = (choice: StopArmsChoice) => {
    setStopChoiceOpen(false)
    void act(async () => {
      await stopOperation(choice === "rest" ? "rest" : "hold")
      if (choice !== "gravity") return
      await waitUntilIdle(60_000)
      await startOperation("gravity-comp", {})
    })
  }

  // A saved setting applies when Teleop next starts.
  const [changedIn, setChangedIn] = useState<string | null>(null)
  const needsRestart = teleop !== null && changedIn === teleop.id
  const save = (patch: SettingsPatch) =>
    act(async () => {
      const saved = await saveSettings(patch)
      setSnapshot((current) =>
        current ? { ...current, values: saved.values, cameras: saved.cameras } : current
      )
      loadSettings()
      if (teleop) setChangedIn(teleop.id)
    })
  // The arms hold their pose while Teleop restarts, and the motors come
  // back as they were.
  const restart = () =>
    act(async () => {
      const motors = view.motorsOn
      if (teleop) {
        await stopOperation("hold")
        await waitUntilIdle(60_000)
      }
      await launch(teleop, motors)
    })

  // Updating and powering down both need the host idle: park the arms first.
  const park = async () => {
    if (!op?.running) return
    await stopOperation("rest")
    await waitUntilIdle(120_000)
  }
  // With a target, the update moves to that channel or branch.
  const runUpdate = (target?: UpdateTarget) =>
    act(async () => {
      await park()
      await startUpdate(target)
      setUpdate(await fetchUpdateStatus())
    })
  const power = (action: "restart" | "shutdown") =>
    act(async () => {
      await park()
      await (action === "restart" ? restartHost() : shutdownHost())
      toast.info(
        action === "restart"
          ? "The robot computer is restarting. This page reconnects by itself."
          : "The robot computer is shutting down."
      )
    })

  const recheck = () =>
    act(async () => {
      await clearOperationLockout()
    })

  // A calibration needs the robot to itself: Teleop stops for it, with the
  // arms at rest, and starts again when it ends.
  const calibration = useCalibration({
    online,
    robot,
    onJelly: snapshot?.robotModel === "mobile",
    teleopOnRobot: teleop !== null && String(teleop.args?.sim) !== "true",
    disabled: busy || op?.lockout === true || updating,
    stopTeleop: park,
    startTeleop: () => launch(null, false),
    onError: toast.error,
  })

  // Whether Teleop uses the camera calibration, asked again when Teleop
  // starts or stops and when a calibration ends.
  const cameraUse = useCalibrationUse(online, `${teleop?.id ?? ""}:${calibration.running ?? ""}`)

  const view = runView({
    online,
    session,
    solverReady,
    keepReady: op?.keepReady ?? null,
    lockout: op?.lockout === true,
    motors: op?.motors ?? null,
    calibrating: calibration.running,
  })

  // -- What the workspace draws ---------------------------------------------

  const hostRobot = useMemo(
    () =>
      snapshot
        ? {
            model: snapshot.robotModel ?? "classic",
            gripper: parseGripper(snapshot.values["axol.gripper"]),
            jelly: parseJellyDesign(snapshot.values["jelly.design"]),
            camera: parseWristCamera(snapshot.values["axol.wrist_camera"]),
          }
        : null,
    [snapshot]
  )
  const cameras = snapshot?.cameras ?? null
  const cameraSlots = useMemo(
    () =>
      cameras
        ? Object.entries(cameraSerials(cameras, false))
            .filter(([, serial]) => serial.trim() !== "")
            .map(([slot]) => slot)
        : null,
    [cameras]
  )
  const video = useMemo(
    () => ({ host: host || info?.lanIp || "", vrPort: info?.vrPort ?? 8000 }),
    [host, info]
  )
  const battery = packsBattery(packs) ?? jellyBattery(jelly)

  const connect = () => {
    const next = hostDraft.trim()
    if (!next) return
    setChangingHost(false)
    saveText(HOST_KEY, next)
    setServerBase(next)
    epoch.current += 1
    setHost(next)
    setOp(null)
    setInfo(null)
    setMisses(0)
  }
  // Only a page that isn't served by the robot computer asks for its address.
  // The hosted page has no robot computer at its own address, so it asks.
  const servedHere = host ? servedByBackend() : ownAnswered
  const askHost = !online && !servedHere && (op === null ? misses >= 1 : true)
  // From the status menu, the same dialog switches to another address. The
  // robot computer's own page has a fixed address.
  const changeHost = () => {
    setHostDraft(host)
    setChangingHost(true)
  }
  const cancelHost = () => {
    setHostDraft(host)
    setChangingHost(false)
  }
  const showConnect = askHost || changingHost
  const canCancel = changingHost && !askHost

  return (
    <>
      <Suspense
        fallback={
          <div className="flex min-h-dvh items-center justify-center gap-2 text-sm text-white/45">
            <Loader2 className="size-4 animate-spin" /> Loading Teleop…
          </div>
        }
      >
        <TeleopWorkspace
          session={teleop}
          sim={teleop !== null && String(teleop.args?.sim) === "true"}
          simRobot={hostRobot ?? { model: "classic", gripper: "parallel", jelly: "v1" }}
          hostRobot={hostRobot}
          video={video}
          jellyStatus={jelly}
          sceneAvailable={hasScene(info)}
          cameraSlots={cameraSlots}
          modelId={cameraUse?.model_id ?? ""}
          idleHint={view.detail}
          onSolverReady={setSolverReady}
          toolbarStart={
            <RunMenu
              view={view}
              busy={busy}
              pending={pending}
              locked={op?.lockout === true}
              onMotors={setMotors}
              onStopTeleop={stopTeleop}
              onStartTeleop={startTeleop}
              onRecheck={recheck}
              host={servedHere ? null : host || null}
              onChangeHost={changeHost}
            />
          }
          toolbarEnd={
            <>
              <SafetyControl enabled={online} motorFaults={motorFaultLabels(robot, jelly)} />
              <HealthMenu robot={online ? robot : null} jelly={jelly} battery={battery} />
              {battery && (
                <span
                  data-testid="battery"
                  className="flex h-8 items-center rounded-md border border-white/15 bg-black/65 px-2.5 backdrop-blur pointer-coarse:min-h-11"
                >
                  <BatteryIndicator battery={battery} />
                </span>
              )}
            </>
          }
          settings={(sessionSettings) => (
            <TeleopSettings
              session={sessionSettings}
              snapshot={snapshot}
              running={teleop !== null}
              needsRestart={needsRestart}
              busy={busy}
              info={info}
              update={update}
              calibration={
                <CalibrationTab
                  calibration={calibration}
                  disabled={!online || busy || op?.lockout === true || updating}
                  cameraUse={cameraUse}
                />
              }
              onSave={save}
              onRestart={restart}
              onUpdate={() => void runUpdate()}
              onSwitchChannel={(target) => void runUpdate(target)}
              onPower={power}
            />
          )}
        />
      </Suspense>

      {showConnect && (
        <div className="fixed inset-0 z-40 flex items-center justify-center bg-black/60 p-4">
          <Card
            role="dialog"
            aria-modal="true"
            aria-labelledby="connect-title"
            className="max-h-full w-full max-w-sm gap-4 overflow-y-auto bg-[#1a1a1a] p-5"
            onKeyDown={(event) => {
              if (canCancel && event.key === "Escape") cancelHost()
            }}
          >
            <div className="flex flex-col gap-1">
              <h1 id="connect-title" className="font-heading text-base font-semibold">
                Connect to Axol
              </h1>
              <p className="text-sm leading-relaxed text-white/45">
                Enter the address of the robot computer, for example axol.local.
              </p>
            </div>
            <form
              className="flex gap-2"
              onSubmit={(event) => {
                event.preventDefault()
                connect()
              }}
            >
              <Input
                aria-label="Robot computer address"
                placeholder="axol.local"
                value={hostDraft}
                onChange={(event) => setHostDraft(event.target.value)}
                autoFocus
              />
              <Button type="submit" disabled={!hostDraft.trim()}>
                Connect
              </Button>
            </form>
            {canCancel && (
              <Button variant="outline" size="sm" className="self-end" onClick={cancelHost}>
                Cancel
              </Button>
            )}
            {askHost && host && (
              <div role="alert" className="flex flex-col gap-2 text-xs text-amber-200">
                <p>
                  Can&apos;t reach {host}. Check the address, and that the robot computer is on and
                  on this network. The first time, authorize its certificate.
                </p>
                <Button
                  variant="outline"
                  size="sm"
                  className="self-start"
                  disabled={!hostDraft.trim()}
                  onClick={() => void authorizeCert(serverHttpBase(hostDraft)).then(connect)}
                >
                  Authorize certificate
                </Button>
              </div>
            )}
          </Card>
        </div>
      )}

      {calibration.overlays}

      <StopArmsDialog
        open={stopChoiceOpen}
        busy={busy}
        onChoose={stopWith}
        onCancel={() => setStopChoiceOpen(false)}
      />
    </>
  )
}
