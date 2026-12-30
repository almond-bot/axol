import type { BoardGuide } from "@/lib/board-guide"

const W = 160

/**
 * The head camera's view as the operator holding the board sees it: they
 * face the robot, so the image is drawn mirrored (the image's left, the
 * robot's left, is on their right). Covered cells are green, the quarters
 * the run still needs are amber, and the outline is where the board is now.
 */
export function BoardGuideView({ guide }: { guide: BoardGuide }) {
  const h = W / guide.aspect
  const cw = W / guide.grid
  const ch = h / guide.grid
  // Image x (0 to 1, left to right) to the mirrored drawing's x.
  const x = (u: number) => (1 - u) * W
  const half = guide.grid / 2
  const [spots, spotsWanted] = guide.spots
  const [tilts, tiltsWanted] = guide.tilts
  const outline = guide.board?.length ? guide.board : null

  return (
    <div className="flex flex-col gap-1.5" data-testid="board-guide">
      <span className="text-center text-[0.65rem] text-white/40">Higher</span>
      <div className="flex items-center gap-1.5">
        <span className="w-8 shrink-0 text-right text-[0.65rem] leading-tight text-white/40">
          Your left
        </span>
        <svg
          viewBox={`0 0 ${W} ${h}`}
          className="min-w-0 flex-1 rounded-md border border-white/15 bg-black/40"
          role="img"
          aria-label="Where to hold the board in the head camera's view"
        >
          {guide.cells.map((row, r) =>
            row.map((seen, c) => (
              <rect
                key={`${r}-${c}`}
                data-cell={seen >= guide.eyes ? "covered" : seen > 0 ? "partial" : "open"}
                // Column c of the image lands mirrored.
                x={(guide.grid - 1 - c) * cw}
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
              // The image's right half is the drawing's left half.
              x={right ? 0 : half * cw}
              y={bottom ? half * ch : 0}
              width={half * cw}
              height={half * ch}
              className="animate-pulse fill-amber-400/15 stroke-amber-300"
              strokeWidth={1}
              strokeDasharray="3 2"
            />
          ))}
          {outline && (
            <polygon
              data-board=""
              points={outline.map(([u, v]) => `${x(u)},${v * h}`).join(" ")}
              className="fill-white/15 stroke-white"
              strokeWidth={1}
              strokeLinejoin="round"
            />
          )}
        </svg>
        <span className="w-8 shrink-0 text-[0.65rem] leading-tight text-white/40">Your right</span>
      </div>
      <span className="text-center text-[0.65rem] text-white/40">Lower</span>
      <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-[0.7rem] text-white/60">
        <span>
          Spots {spots} of {spotsWanted}
        </span>
        <span>
          Tilted sides {tilts} of {tiltsWanted}
        </span>
        <span className="ml-auto">{outline ? "" : "Board not seen"}</span>
      </div>
      <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-[0.65rem] text-white/45">
        <span className="flex items-center gap-1">
          <span className="size-2 rounded-sm bg-emerald-400/50" /> Covered
        </span>
        {guide.targets.length > 0 && (
          <span className="flex items-center gap-1">
            <span className="size-2 rounded-sm border border-dashed border-amber-300" /> Move the
            board here
          </span>
        )}
        <span className="flex items-center gap-1">
          <span className="size-2 rounded-sm border border-white" /> Board
        </span>
      </div>
    </div>
  )
}
