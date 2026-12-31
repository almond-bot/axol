import { Download, ExternalLink, Loader2, ShieldAlert } from "lucide-react"
import type { UpdatePhase, UpdateStatus, UpdateTarget } from "@/lib/supervisor"
import { Button, buttonVariants } from "@/components/ui/button"
import { cn } from "@/lib/utils"
import {
  PHASE_LABEL,
  describeChange,
  installedTarget,
  releaseTag,
  safetyNotice,
  sameTarget,
} from "@/lib/update-view"

/** The branch a target follows, for the banner's heading. */
function branchName(target: UpdateTarget): string {
  return target.channel === "main" ? "main" : (target.branch ?? "a branch")
}

/** The banner's heading, for an update within the installed channel or a switch to `to`. */
function title(update: UpdateStatus, to: UpdateTarget, safetyOnly: boolean): string {
  const from = installedTarget(update)
  if (safetyOnly) return "The latest release has a safety fix"
  if (!sameTarget(from, to)) {
    return to.channel === "release"
      ? "Switching to the latest release"
      : `Switching to ${branchName(to)}`
  }
  return from.channel === "release"
    ? "A new release is available"
    : `New changes are available on ${branchName(from)}`
}

/**
 * Banner shown above the page while newer code is available or being
 * installed: a release with a higher version, new commits on main, or a switch
 * between channels or branches. It shows what the host moves from and to, a link
 * to the changes and the update's progress. When the installed version lacks a
 * safety fix that the install it offers carries (a release, or an offline bundle
 * at or past the fix's release), the banner is red and names each fix and what
 * to do until then; for a branch, which may not carry it, it says the install
 * is missing the fix. The Update button is disabled
 * while an operation is running (a connected robot is fine), since applying it
 * restarts the server.
 */
export function UpdateBanner({
  update,
  switchTo = null,
  fromFileVersion = null,
  updating,
  phase,
  blocked,
  busyReason,
  onUpdate,
  onSwitchToRelease,
}: {
  update: UpdateStatus
  /** The channel or branch being switched to, while a switch applies. */
  switchTo?: UpdateTarget | null
  /** The version being installed from an uploaded offline bundle. */
  fromFileVersion?: string | null
  updating: boolean
  /** Current update step, for the button label while updating. */
  phase: UpdatePhase | null
  /** Whether a restart is currently unsafe (e.g. an operation is running). */
  blocked: boolean
  /** Why a restart is currently unsafe, e.g. "Stop the running operation" (no period). */
  busyReason?: string
  onUpdate: () => void
  /** Switch a main or branch install to the latest release, when only that carries a missing safety fix. */
  onSwitchToRelease?: () => void
}) {
  const hint = busyReason ?? "The Host Computer is busy"
  const updatingLabel = (phase && PHASE_LABEL[phase]) || "Updating…"
  // Nothing newer on the installed channel and no switch or file install, but
  // a released safety fix is missing: the banner offers the release instead.
  const safetyOnly = !updating && !update.updateAvailable && !switchTo && !fromFileVersion
  const to = switchTo ?? (safetyOnly ? { channel: "release" as const } : installedTarget(update))
  const change = describeChange(update, to)
  const { link, linkLabel } = change
  const jump = fromFileVersion
    ? `${releaseTag(update.version)} → ${releaseTag(fromFileVersion)}`
    : change.jump
  const safety = safetyNotice(update, to, fromFileVersion)
  // A host with nothing it can install (on the release already, or unable to
  // update itself) gets the warning and the link, but no button.
  const offerRelease = safetyOnly && update.enabled && installedTarget(update).channel !== "release"
  const tone = safety
    ? {
        box: "border-red-400/30 bg-red-400/[0.07] text-red-200/85",
        title: "text-red-200",
        muted: "text-red-200/65",
        link: "text-red-200/85 hover:bg-red-400/10 hover:text-red-100",
      }
    : {
        box: "border-amber-400/25 bg-amber-400/[0.05] text-amber-200/80",
        title: "text-amber-200",
        muted: "text-amber-200/60",
        link: "text-amber-200/80 hover:bg-amber-400/10 hover:text-amber-200",
      }
  return (
    <div
      role={safety ? "alert" : undefined}
      className={cn(
        "flex flex-wrap items-center justify-between gap-3 rounded-lg border p-3 text-xs",
        tone.box
      )}
    >
      <div className="flex min-w-0 flex-col gap-0.5">
        <span className={cn("font-medium", tone.title)}>
          {fromFileVersion ? "Installing an update from a file" : title(update, to, safetyOnly)}
        </span>
        <span className={cn("font-mono", tone.muted)}>{jump}</span>
        {safety && (
          <div className="mt-1 flex flex-col gap-0.5">
            <span className={cn("flex items-center gap-1.5 font-medium", tone.title)}>
              <ShieldAlert className="size-3.5 shrink-0" aria-hidden />
              {safety.heading}
            </span>
            <ul className="list-disc pl-5">
              {safety.lines.map((line) => (
                <li key={line}>{line}</li>
              ))}
            </ul>
          </div>
        )}
        {blocked && !updating && <span className={tone.muted}>{hint} to update.</span>}
      </div>
      <div className="flex items-center gap-2">
        {!fromFileVersion && (
          <a
            href={link}
            target="_blank"
            rel="noreferrer"
            className={cn(buttonVariants({ variant: "ghost", size: "sm" }), tone.link)}
          >
            {linkLabel}
            <ExternalLink />
          </a>
        )}
        {(!safetyOnly || offerRelease) && (
          <Button
            variant="outline"
            size="sm"
            onClick={safetyOnly ? (onSwitchToRelease ?? onUpdate) : onUpdate}
            disabled={blocked || updating}
            title={blocked ? `${hint} first` : undefined}
          >
            {updating ? <Loader2 className="animate-spin" /> : <Download />}
            {updating ? updatingLabel : safetyOnly ? "Switch to release" : "Update"}
          </Button>
        )}
      </div>
    </div>
  )
}
