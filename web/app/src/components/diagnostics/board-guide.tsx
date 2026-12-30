import { Check, Circle } from "lucide-react"
import type { ReactNode } from "react"

import {
  headNeeds,
  type BoardGuide,
  type HeadGuide,
  type HoldState,
  type TableGuide,
  type WristGuide,
} from "@/lib/board-guide"
import { cn } from "@/lib/utils"

/** The guide for whichever calibration step streams one. */
export function BoardGuideView({ guide }: { guide: BoardGuide }) {
  switch (guide.kind) {
    case "head":
    case "wrist":
      return <HeadGuideView guide={guide} />
    case "table":
      return <TableGuideView guide={guide} />
  }
}

const W = 160

/** What the operator reads under the map for each hold state. */
const HOLD_TEXT: Record<HoldState, string> = {
  none: "Board not seen",
  moving: "Hold the board still",
  holding: "Hold the board still",
  captured: "Spot added. Move to a new spot.",
  same: "You have this spot. Move or turn the board.",
}

/** The same, while the operator moves a wrist camera by hand. */
const WRIST_HOLD_TEXT: Record<HoldState, string> = {
  none: "Board not seen",
  moving: "Hold the arm still until it locks",
  holding: "Arm locked. You can let go.",
  captured: "View added. Point the camera from a new angle.",
  same: "You have this view. Move or turn the camera.",
}

/**
 * The head camera's view as the operator holding the board sees it: they
 * face the robot, so the image is drawn mirrored (the image's left, the
 * robot's left, is on their right). Covered cells are green, the quarters
 * the run still needs are amber, and the outline is where the board is now:
 * it fills while the board is held still, and turns green when the spot is
 * added. Under it, the tilt dial and what the step still needs.
 *
 * A wrist camera guided by hand is drawn the same way, as its image (not
 * mirrored: the operator holds the camera, not the board).
 */
function HeadGuideView({ guide }: { guide: HeadGuide | WristGuide }) {
  const wrist = guide.kind === "wrist"
  const mirror = !wrist
  const h = W / guide.aspect
  const cw = W / guide.grid
  const ch = h / guide.grid
  // Image x (0 to 1, left to right) to the drawing's x.
  const x = (u: number) => (mirror ? 1 - u : u) * W
  const half = guide.grid / 2
  const outline = guide.board?.length ? guide.board : null
  const hold: HoldState = guide.hold?.state ?? (outline ? "moving" : "none")
  const progress = guide.hold?.progress ?? 0
  const points = outline?.map(([u, v]) => `${x(u)},${v * h}`).join(" ")
  const needs = headNeeds(guide)
  const twoEyes = guide.eyes > 1

  const holdText = wrist ? WRIST_HOLD_TEXT : HOLD_TEXT

  return (
    <div className="flex flex-col gap-1.5" data-testid="board-guide" data-kind={guide.kind}>
      <span className="text-center text-[0.65rem] text-white/40">
        {wrist ? `${guide.side === "left" ? "Left" : "Right"} wrist camera` : "Higher"}
      </span>
      <div className="flex items-center gap-1.5">
        {!wrist && (
          <span className="w-8 shrink-0 text-right text-[0.65rem] leading-tight text-white/40">
            Your left
          </span>
        )}
        <svg
          viewBox={`0 0 ${W} ${h}`}
          className="min-w-0 flex-1 rounded-md border border-white/15 bg-black/40"
          role="img"
          aria-label={
            wrist
              ? `Where the board is in the ${guide.side} wrist camera's view`
              : "Where to hold the board in the head camera's view"
          }
        >
          {guide.cells.map((row, r) =>
            row.map((seen, c) => (
              <rect
                key={`${r}-${c}`}
                data-cell={seen >= guide.eyes ? "covered" : seen > 0 ? "partial" : "open"}
                // Column c of the image, mirrored for the head camera.
                x={(mirror ? guide.grid - 1 - c : c) * cw}
                y={r * ch}
                width={cw}
                height={ch}
                className={
                  seen >= guide.eyes
                    ? "fill-emerald-400/35"
                    : seen > 0
                      ? "fill-emerald-400/15"
                      : "fill-transparent"
                }
                stroke="rgb(255 255 255 / 0.1)"
                strokeWidth={0.5}
              />
            ))
          )}
          {guide.targets.map(([right, bottom]) => (
            <rect
              key={`t-${right}-${bottom}`}
              data-target=""
              // Mirrored, the image's right half is the drawing's left half.
              x={right === (mirror ? 0 : 1) ? half * cw : 0}
              y={bottom ? half * ch : 0}
              width={half * cw}
              height={half * ch}
              className="animate-pulse fill-amber-400/15 stroke-amber-300"
              strokeWidth={1}
              strokeDasharray="3 2"
            />
          ))}
          {points && (
            <polygon
              // A new key per spot replays the flash when one is added.
              key={hold === "captured" ? `added-${guide.spots[0]}` : "board"}
              data-board=""
              data-hold={hold}
              points={points}
              className={cn(
                hold === "captured" && "animate-board-flash fill-emerald-400/40 stroke-emerald-300",
                hold === "same" && "fill-amber-400/25 stroke-amber-300",
                hold === "holding" && "fill-white/15 stroke-white/50",
                (hold === "moving" || hold === "none") && "fill-white/15 stroke-white"
              )}
              strokeWidth={1}
              strokeLinejoin="round"
            />
          )}
          {points && hold === "holding" && (
            // Traces round the outline as the board is held still.
            <polygon
              data-hold-ring=""
              points={points}
              pathLength={1}
              strokeDasharray={`${progress} 1`}
              className="fill-none stroke-emerald-300 transition-[stroke-dasharray] duration-100"
              strokeWidth={2}
              strokeLinejoin="round"
            />
          )}
        </svg>
        {!wrist && (
          <span className="w-8 shrink-0 text-[0.65rem] leading-tight text-white/40">
            Your right
          </span>
        )}
      </div>
      {!wrist && <span className="text-center text-[0.65rem] text-white/40">Lower</span>}
      <div className="flex items-center gap-3 text-[0.7rem]">
        <span
          data-testid="hold-status"
          className={cn(
            hold === "captured" && "text-emerald-300",
            hold === "same" && "text-amber-200",
            hold !== "captured" && hold !== "same" && "text-white/60"
          )}
        >
          {/* Older robots send no hold state: say only when the board is lost. */}
          {guide.hold || hold === "none" ? holdText[hold] : ""}
        </span>
        {guide.time_left != null && (
          <span className="ml-auto text-white/40 tabular-nums">
            Time left {clock(guide.time_left)}
          </span>
        )}
      </div>
      <div className="flex items-center gap-3">
        <TiltDial guide={guide} mirror={mirror} />
        <ul className="flex min-w-0 flex-col gap-1 text-[0.7rem] text-white/70">
          <Need done={!needs.includes("spots")}>
            {wrist ? "Views" : "Spots"} {guide.spots[0]} of {guide.spots[1]}
          </Need>
          <Need done={!needs.includes("tilts")}>
            {wrist ? "Tilted views" : "Tilted sides"} {guide.tilts[0]} of {guide.tilts[1]}
          </Need>
          <Need done={!needs.includes("areas")}>{areasText(guide)}</Need>
        </ul>
      </div>
      {needs.includes("tilts") && guide.tilt_min != null && (
        <p className="text-[0.65rem] leading-snug text-white/45">
          {wrist
            ? "Point the camera at the board from one side until the dot crosses the ring. Green marks show the sides you have."
            : "Tip one edge of the board toward the camera until the dot crosses the ring. Green marks show the sides you have."}
        </p>
      )}
      <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-[0.65rem] text-white/45">
        <span className="flex items-center gap-1">
          <span className="size-2 rounded-sm bg-emerald-400/50" />
          {twoEyes ? "Seen by both eyes" : "Covered"}
        </span>
        {twoEyes && (
          <span className="flex items-center gap-1">
            <span className="size-2 rounded-sm bg-emerald-400/20" /> Seen by one eye
          </span>
        )}
        {guide.targets.length > 0 && (
          <span className="flex items-center gap-1">
            <span className="size-2 rounded-sm border border-dashed border-amber-300" />
            {wrist ? "Aim so the board is here" : "Move the board here"}
          </span>
        )}
      </div>
    </div>
  )
}

/**
 * The table as the operator sees it, standing in front of the robot: the
 * head camera's image turned half a turn, so the robot is at the top and the
 * operator's left is on the left. The dashed area is where the board may go
 * (near its first place), faint outlines are its earlier places, and the
 * board's outline turns green when every check passes.
 */
function TableGuideView({ guide }: { guide: TableGuide }) {
  const h = W / guide.aspect
  const pts = (outline: [number, number][]) =>
    outline.map(([u, v]) => `${(1 - u) * W},${(1 - v) * h}`).join(" ")
  const board = guide.board?.length ? guide.board : null

  return (
    <div className="flex flex-col gap-1.5" data-testid="board-guide" data-kind="table">
      <span className="text-center text-[0.65rem] text-white/40">Robot</span>
      <div className="flex items-center gap-1.5">
        <span className="w-8 shrink-0 text-right text-[0.65rem] leading-tight text-white/40">
          Your left
        </span>
        <svg
          viewBox={`0 0 ${W} ${h}`}
          className="min-w-0 flex-1 rounded-md border border-white/15 bg-black/40"
          role="img"
          aria-label="Where the board lies on the table, from the head camera"
        >
          {guide.zone && (
            <polygon
              data-zone=""
              points={pts(guide.zone)}
              className="fill-emerald-400/10 stroke-emerald-300/60"
              strokeWidth={1}
              strokeDasharray="3 2"
            />
          )}
          {guide.previous.map((outline, i) => (
            <polygon
              key={i}
              data-previous=""
              points={pts(outline)}
              className="fill-none stroke-white/35"
              strokeWidth={1}
              strokeDasharray="2 2"
            />
          ))}
          {board && (
            <polygon
              data-board=""
              data-ready={guide.ready ? "yes" : "no"}
              points={pts(board)}
              className={
                guide.ready
                  ? "fill-emerald-400/30 stroke-emerald-300"
                  : "fill-white/15 stroke-white"
              }
              strokeWidth={1}
              strokeLinejoin="round"
            />
          )}
        </svg>
        <span className="w-8 shrink-0 text-[0.65rem] leading-tight text-white/40">Your right</span>
      </div>
      <span className="text-center text-[0.65rem] text-white/40">You</span>
      <ul className="flex flex-col gap-1 text-[0.7rem] text-white/70">
        {guide.checks.map((check) => (
          <Need key={check.label} done={check.ok}>
            {check.label}
          </Need>
        ))}
      </ul>
      <p className="text-[0.65rem] leading-snug text-white/45">
        {guide.ready
          ? "The board is in a good place. Press Continue."
          : "Move the board until every item has a check."}
      </p>
      {(guide.zone || guide.previous.length > 0) && (
        <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-[0.65rem] text-white/45">
          {guide.zone && (
            <span className="flex items-center gap-1">
              <span className="size-2 rounded-sm border border-dashed border-emerald-300" /> Keep
              the board here
            </span>
          )}
          {guide.previous.length > 0 && (
            <span className="flex items-center gap-1">
              <span className="size-2 rounded-sm border border-dashed border-white/50" /> Last place
            </span>
          )}
        </div>
      )}
    </div>
  )
}

function Need({ done, children }: { done: boolean; children: ReactNode }) {
  return (
    <li className="flex items-center gap-1.5" data-need={done ? "done" : "open"}>
      {done ? (
        <Check className="size-3 shrink-0 text-emerald-300" />
      ) : (
        <Circle className="size-3 shrink-0 text-white/35" />
      )}
      <span className={cn(done && "text-white/45")}>{children}</span>
    </li>
  )
}

/** The image coverage line: cells while short of them, then the quarters. */
function areasText(guide: HeadGuide | WristGuide): string {
  if (!guide.areas) return guide.targets.length ? "Board in the amber areas" : "Every area covered"
  const [have, want] = guide.areas
  if (have < want) return `Grid squares ${have} of ${want}`
  return guide.targets.length ? "Board in the amber areas" : `Grid squares ${want} of ${want}`
}

function clock(seconds: number): string {
  const s = Math.max(0, Math.round(seconds))
  return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`
}

const DIAL = 30
// The dial's edge is twice the tilt a side needs; the ring is that tilt.
const EDGE = 27
const RING = EDGE / 2
// A new side's tilt must be this far (degrees) from every side kept.
const APART = 10

/** A point on the dial at `r` toward an image direction (degrees). */
function dialPoint(r: number, direction: number, mirror = true): [number, number] {
  const a = (direction * Math.PI) / 180
  return [(mirror ? -r : r) * Math.cos(a), r * Math.sin(a)]
}

/**
 * How far the board tilts and which edge is nearest the camera, as the
 * operator sees it (mirrored like the map): the dot is at the centre when
 * the board faces the camera and crosses the ring at the tilt a side needs.
 * Green wedges are the sides already kept.
 */
function TiltDial({ guide, mirror }: { guide: HeadGuide | WristGuide; mirror: boolean }) {
  const min = guide.tilt_min
  if (min == null) return null
  const tilt = guide.tilt
  const r = tilt ? (Math.min(tilt.angle, 2 * min) / (2 * min)) * EDGE : 0
  const [dx, dy] = tilt ? dialPoint(r, tilt.direction, mirror) : [0, 0]
  const state = !tilt ? "none" : tilt.angle < min ? "under" : tilt.new ? "new" : "have"
  return (
    <svg
      viewBox={`${-DIAL} ${-DIAL} ${2 * DIAL} ${2 * DIAL}`}
      className="size-16 shrink-0"
      role="img"
      aria-label={tilt ? `Board tilted ${Math.round(tilt.angle)} degrees of ${min}` : "Board tilt"}
      data-testid="tilt-dial"
    >
      <circle r={EDGE} className="fill-black/40 stroke-white/15" strokeWidth={1} />
      {(guide.tilt_done ?? []).map((d, i) => {
        const [x1, y1] = dialPoint(RING, d - APART, mirror)
        const [x2, y2] = dialPoint(EDGE, d - APART, mirror)
        const [x3, y3] = dialPoint(EDGE, d + APART, mirror)
        const [x4, y4] = dialPoint(RING, d + APART, mirror)
        // Mirrored, the arcs run the other way round.
        const out = mirror ? 0 : 1
        return (
          <path
            key={i}
            data-tilt-done=""
            d={`M${x1},${y1} L${x2},${y2} A${EDGE},${EDGE} 0 0 ${out} ${x3},${y3} L${x4},${y4} A${RING},${RING} 0 0 ${1 - out} ${x1},${y1} Z`}
            className="fill-emerald-400/45"
          />
        )
      })}
      <circle
        r={RING}
        className="fill-none stroke-white/45"
        strokeWidth={1}
        strokeDasharray="2 2"
      />
      {tilt && (
        <>
          <line x1={0} y1={0} x2={dx} y2={dy} className="stroke-white/30" strokeWidth={1} />
          <circle
            data-tilt-now={state}
            cx={dx}
            cy={dy}
            r={3.5}
            className={cn(
              state === "under" && "fill-white",
              state === "new" && "fill-emerald-300",
              state === "have" && "fill-amber-300"
            )}
          />
        </>
      )}
    </svg>
  )
}
