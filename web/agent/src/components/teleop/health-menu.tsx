/**
 * The robot's health on Teleop's toolbar: one line (Motors OK, 2 faults)
 * with the hottest motor's temperature, and a popover with every arm joint's
 * angle and temperature, Jelly's wheels and lift, and the battery.
 */
import { useState } from "react"
import { Activity, TriangleAlert } from "lucide-react"
import { OverlayPopover } from "@/components/teleop/overlay"
import { liftSummaryText, wheelName, batteryText, formatHours } from "@/lib/jelly-view"
import { statusText } from "@/lib/motor-status"
import {
  angleText,
  armRows,
  healthSummary,
  jointLabel,
  motorTone,
  supplyVoltage,
  type HealthTone,
  type MotorReading,
} from "@/lib/robot-health"
import type { JellyBattery, JellyStatus, MotorHealth, RobotStatus } from "@/lib/supervisor"
import { cn } from "@/lib/utils"

const TEXT: Record<HealthTone, string> = {
  ok: "text-white/75",
  warn: "text-amber-300",
  bad: "text-red-300",
  unknown: "text-white/35",
}

const BUTTON: Record<HealthTone, string> = {
  ok: "",
  warn: "border-amber-400/50 text-amber-200",
  bad: "border-red-400/60 bg-red-950/70 text-red-200",
  unknown: "text-white/55",
}

const NUMBER = "text-right font-mono tabular-nums"

const temp = (c: number | null) => (c == null ? "–" : `${Math.round(c)} °C`)

/** What is wrong with a motor in a word or two, or null when it works. */
function faultText(motor: MotorReading): { short: string; full: string } | null {
  if (motor.reachable === false) return statusText("UNREACHABLE")
  if (motor.status != null && motor.status !== "OK" && motor.status !== "DISABLED")
    return statusText(motor.status)
  return null
}

/** Sets the second arm's columns a little apart from the first arm's. */
const lead = (index: number) => (index > 0 ? "pl-4" : "")

/** One joint on one arm: its angle and temperature, or what is wrong with it. */
function JointCells({ motor, index }: { motor: MotorHealth | null; index: number }) {
  if (!motor) return <span className="col-span-2" />
  const fault = faultText(motor)
  if (fault)
    return (
      <span title={fault.full} className={cn("col-span-2 text-right", lead(index), TEXT.bad)}>
        {fault.short}
      </span>
    )
  return (
    <>
      <span className={cn(NUMBER, lead(index), "text-white/75")}>{angleText(motor.position)}</span>
      <span className={cn(NUMBER, TEXT[motorTone(motor)])}>{temp(motor.temperature)}</span>
    </>
  )
}

/** A wheel's row: name, then its temperature or what is wrong with it. */
function WheelRow({ name, motor }: { name: string; motor: MotorReading }) {
  const fault = faultText(motor)
  return (
    <div className="contents">
      <span className="text-white/55">{name}</span>
      {fault ? (
        <span title={fault.full} className={cn("text-right", TEXT.bad)}>
          {fault.short}
        </span>
      ) : (
        <span className={cn(NUMBER, TEXT[motorTone(motor)])}>{temp(motor.temperature)}</span>
      )}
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

const HEAD = "text-right text-[11px] text-white/40"

/** Every arm joint, left and right side by side. */
function ArmsTable({ robot }: { robot: RobotStatus | null }) {
  const rows = armRows(robot)
  const sides = (["left", "right"] as const).filter((side) => rows.some((row) => row[side]))
  const volts = sides.map((side) => supplyVoltage(rows.map((row) => row[side])))
  return (
    <Section title="Arms">
      <div
        data-testid="arms-table"
        className={cn(
          "grid items-baseline gap-x-3 gap-y-1",
          sides.length === 2 ? "grid-cols-[1fr_repeat(4,auto)]" : "grid-cols-[1fr_repeat(2,auto)]"
        )}
      >
        <span />
        {sides.map((side, index) => (
          <span key={side} className={cn("col-span-2 text-right text-white/55", lead(index))}>
            {jointLabel(side)}
          </span>
        ))}
        <span className="text-[11px] text-white/40">Joint</span>
        {sides.map((side, index) => (
          <span key={side} className="contents">
            <span className={cn(HEAD, lead(index))}>Angle</span>
            <span className={HEAD}>Temp</span>
          </span>
        ))}
        {rows.map((row) => (
          <div key={row.joint} className="contents">
            <span className="text-white/55">{jointLabel(row.joint)}</span>
            {sides.map((side, index) => (
              <JointCells key={side} motor={row[side]} index={index} />
            ))}
          </div>
        ))}
        {volts.some((v) => v != null) && (
          <div className="contents">
            <span className="text-white/55">Supply</span>
            {volts.map((v, index) => (
              <span
                key={sides[index]}
                className={cn(NUMBER, "col-span-2 text-white/75", lead(index))}
              >
                {v == null ? "–" : `${v.toFixed(1)} V`}
              </span>
            ))}
          </div>
        )}
      </div>
    </Section>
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
  const hasReading = (robot?.motors ?? []).some((m) => motorTone(m) !== "unknown")
  const wheels =
    jelly && (jelly.wheels.state === "connected" || jelly.wheels.state === "busy")
      ? jelly.wheels
      : null
  const lift =
    jelly && (jelly.lift.state === "connected" || jelly.lift.state === "busy") ? jelly.lift : null
  return (
    <OverlayPopover
      label={
        <span
          data-testid="health-label"
          // A healthy robot is an icon on a small screen; a fault keeps its words.
          className={cn(
            summary.tone === "ok" && "compact:sr-only",
            (summary.tone === "ok" || summary.tone === "unknown") && "bar-icons:sr-only"
          )}
        >
          {summary.label}
          {summary.hottest != null && summary.tone !== "bad" && (
            <span className="ml-1.5 font-mono text-white/45 tabular-nums bar-trim:hidden">
              {Math.round(summary.hottest)} °C
            </span>
          )}
        </span>
      }
      icon={summary.tone === "bad" ? <TriangleAlert /> : <Activity />}
      align="right"
      title="Joint angles, motor temperatures and faults"
      buttonClassName={BUTTON[summary.tone]}
      panelClassName="w-[min(23rem,calc(100vw-2rem))]"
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
      {hasReading ? (
        <ArmsTable robot={robot} />
      ) : (
        <p data-testid="no-motor-data" className="text-white/55">
          No reading from the arm motors. They show here once Axol is connected.
        </p>
      )}
      {wheels && wheels.motors.length > 0 && (
        <Section title="Jelly wheels">
          <div className="grid grid-cols-[1fr_auto] gap-x-4 gap-y-1">
            {wheels.motors.map((m) => (
              <WheelRow key={m.id} name={jointLabel(wheelName(m))} motor={m} />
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
            <span className={cn(NUMBER, "text-white/75")}>{batteryText(battery)}</span>
            <span className="text-white/55">Voltage</span>
            <span className={cn(NUMBER, "text-white/75")}>{battery.voltage.toFixed(1)} V</span>
            {battery.hoursLeft != null && !battery.charging && (
              <>
                <span className="text-white/55">Time left</span>
                <span className={cn(NUMBER, "text-white/75")}>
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
