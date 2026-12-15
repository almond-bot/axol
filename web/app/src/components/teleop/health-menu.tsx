/**
 * The robot's health on Teleop's toolbar: one line (Motors OK, 2 faults)
 * with the hottest motor's temperature, and a popover with every arm motor,
 * Jelly's wheels and lift, and the battery.
 */
import { useState } from "react"
import { Activity, TriangleAlert } from "lucide-react"
import { OverlayPopover } from "@/components/teleop/overlay"
import { liftSummaryText, wheelName, batteryText, formatHours } from "@/lib/jelly-view"
import { statusText } from "@/lib/motor-status"
import {
  armMotors,
  healthSummary,
  jointLabel,
  motorTone,
  type HealthTone,
  type MotorReading,
} from "@/lib/robot-health"
import type { JellyBattery, JellyStatus, RobotStatus } from "@/lib/supervisor"
import { cn } from "@/lib/utils"

const TEXT: Record<HealthTone, string> = {
  ok: "text-emerald-300",
  warn: "text-amber-300",
  bad: "text-red-300",
  unknown: "text-white/45",
}

const BUTTON: Record<HealthTone, string> = {
  ok: "",
  warn: "border-amber-400/50 text-amber-200",
  bad: "border-red-400/60 bg-red-950/70 text-red-200",
  unknown: "text-white/55",
}

const temp = (c: number | null) => (c == null ? "–" : `${Math.round(c)} °C`)

/** One motor's row: name, temperature, state. */
function MotorRow({ name, motor }: { name: string; motor: MotorReading }) {
  const tone = motorTone(motor)
  const state =
    motor.reachable === false ? statusText("UNREACHABLE") : statusText(motor.status ?? null)
  return (
    <div className="contents">
      <span className="text-white/55">{name}</span>
      <span
        className={cn(
          "text-right font-mono tabular-nums",
          tone === "ok" || tone === "unknown" ? "text-white/75" : TEXT[tone]
        )}
      >
        {temp(motor.temperature)}
      </span>
      <span
        title={state.full}
        className={cn("text-right", tone === "bad" ? TEXT.bad : "text-white/55")}
      >
        {state.short}
      </span>
    </div>
  )
}

function Section({ title, children }: { title: string; children: React.ReactNode }) {
  return (
    <section className="flex flex-col gap-1.5 border-t border-white/10 pt-3 first:border-t-0 first:pt-0">
      <span className="text-[11px] font-medium tracking-wide text-white/40 uppercase">{title}</span>
      {children}
    </section>
  )
}

export function HealthMenu({
  robot,
  jelly,
  battery,
}: {
  robot: RobotStatus | null
  /** Jelly's wheels and lift, or null on a robot without Jelly. */
  jelly: JellyStatus | null
  battery: JellyBattery | null
}) {
  const [open, setOpen] = useState(false)
  const summary = healthSummary(robot, jelly)
  const arms = armMotors(robot)
  const wheels =
    jelly && (jelly.wheels.state === "connected" || jelly.wheels.state === "busy")
      ? jelly.wheels
      : null
  const lift =
    jelly && (jelly.lift.state === "connected" || jelly.lift.state === "busy") ? jelly.lift : null
  return (
    <OverlayPopover
      label={
        <span data-testid="health-label">
          {summary.label}
          {summary.hottest != null && summary.tone !== "bad" && (
            <span className="ml-1.5 font-mono text-white/45 tabular-nums">
              {Math.round(summary.hottest)} °C
            </span>
          )}
        </span>
      }
      icon={summary.tone === "bad" ? <TriangleAlert /> : <Activity />}
      align="right"
      title="Motor temperatures and faults"
      buttonClassName={BUTTON[summary.tone]}
      panelClassName="w-[min(20rem,calc(100vw-2rem))]"
      open={open}
      onOpenChange={setOpen}
    >
      {summary.problems.length > 0 && (
        <ul role="alert" className="flex flex-col gap-1 text-red-200">
          {summary.problems.map((line) => (
            <li key={line} className="flex gap-1.5">
              <TriangleAlert className="mt-0.5 size-3.5 shrink-0" />
              {line}
            </li>
          ))}
        </ul>
      )}
      {!arms.some(({ motors }) => motors.some((m) => motorTone(m) !== "unknown")) ? (
        <p data-testid="no-motor-data" className="text-white/55">
          No reading from the arm motors. They show here once Axol is connected.
        </p>
      ) : (
        arms.map(({ side, motors }) => (
          <Section key={side} title={`${jointLabel(side)} arm`}>
            <div className="grid grid-cols-[1fr_auto_auto] gap-x-4 gap-y-1">
              {motors.map((m) => (
                <MotorRow key={m.joint} name={jointLabel(m.joint)} motor={m} />
              ))}
            </div>
          </Section>
        ))
      )}
      {wheels && wheels.motors.length > 0 && (
        <Section title="Jelly wheels">
          <div className="grid grid-cols-[1fr_auto_auto] gap-x-4 gap-y-1">
            {wheels.motors.map((m) => (
              <MotorRow key={m.id} name={jointLabel(wheelName(m))} motor={m} />
            ))}
          </div>
        </Section>
      )}
      {lift && (
        <Section title="Jelly lift">
          <span className="text-white/70">{jointLabel(liftSummaryText(lift))}</span>
        </Section>
      )}
      {battery && (
        <Section title="Battery">
          <div className="grid grid-cols-[1fr_auto] gap-x-4 gap-y-1">
            <span className="text-white/55">Charge</span>
            <span className="text-right font-mono text-white/75 tabular-nums">
              {batteryText(battery)}
            </span>
            <span className="text-white/55">Voltage</span>
            <span className="text-right font-mono text-white/75 tabular-nums">
              {battery.voltage.toFixed(1)} V
            </span>
            {battery.hoursLeft != null && !battery.charging && (
              <>
                <span className="text-white/55">Time left</span>
                <span className="text-right font-mono text-white/75 tabular-nums">
                  {formatHours(battery.hoursLeft)}
                </span>
              </>
            )}
          </div>
        </Section>
      )}
    </OverlayPopover>
  )
}
