import { ExternalLink, GitBranch, Tag } from "lucide-react"
import { useEffect, useState } from "react"
import {
  fetchUpdateBranches,
  type UpdateChannel,
  type UpdateStatus,
  type UpdateTarget,
} from "@/lib/supervisor"
import { CHANNEL_LABEL, describeChange, installedTarget, sameTarget } from "@/lib/update-view"
import { Button } from "@/components/ui/button"
import { Card } from "@/components/ui/card"
import { SuggestInput } from "@/components/suggest-input"

const CHANNELS: UpdateChannel[] = ["release", "main", "branch"]

/** Branch names the host accepts (it checks the same rule). */
const BRANCH_RE = /^(?![-./])(?!.*\.\.)(?!.*\/\/)[A-Za-z0-9._/-]{1,200}(?<![./])$/

/** What each channel installs, for the confirmation. */
const CHANNEL_BODY: Record<UpdateChannel, string> = {
  release: "Install the latest release.",
  main:
    "Install the newest code from the main branch. It has changes that are not in a " +
    "release yet and has had less testing.",
  branch:
    "Install the newest code from a branch. Branches hold work in progress that may " +
    "not be finished or tested.",
}

const RESTART_NOTE = "The Host Computer installs it and restarts, which can take several minutes."

/** The switch button's label. */
function switchLabel(channel: UpdateChannel): string {
  return `Switch to ${channel}`
}

/**
 * Switches where the robot software comes from: the latest release, the main
 * branch or another branch. Opens a dialog to pick one, with what the host
 * moves from and to, like the update banner. Once confirmed, the update banner
 * shows the switch's progress. Only shown for hosts that can update themselves.
 */
export function SoftwareChannel({
  update,
  updating,
  opRunning,
  hostInstalling,
  onSwitch,
  loadBranches = fetchUpdateBranches,
}: {
  update: UpdateStatus
  /** An update or channel switch is applying. */
  updating: boolean
  /** An operation or session is running, so the host can't restart. */
  opRunning: boolean
  /** The host is installing packages, so the host can't restart. */
  hostInstalling: boolean
  onSwitch: (target: UpdateTarget) => void
  /** Lists the branches to pick from. */
  loadBranches?: () => Promise<string[]>
}) {
  const current = installedTarget(update)
  // An older host reports no branch and can't install one.
  const channels = CHANNELS.filter((c) => c !== "branch" || update.branch !== undefined)
  const [open, setOpen] = useState(false)
  const [channel, setChannel] = useState<UpdateChannel>("release")
  const [branch, setBranch] = useState("")
  const [branches, setBranches] = useState<string[] | null>(null)
  const [branchError, setBranchError] = useState(false)

  const wantsBranches = open && channel === "branch" && branches === null && !branchError
  useEffect(() => {
    if (!wantsBranches) return
    let cancelled = false
    loadBranches()
      .then((names) => {
        if (!cancelled) setBranches(names)
      })
      .catch(() => {
        if (!cancelled) setBranchError(true)
      })
    return () => {
      cancelled = true
    }
  }, [wantsBranches, loadBranches])

  function openDialog() {
    setChannel(current.channel === "release" ? "main" : "release")
    setBranch(current.channel === "branch" ? (current.branch ?? "") : "")
    setBranches(null)
    setBranchError(false)
    setOpen(true)
  }

  const name = branch.trim()
  const target: UpdateTarget =
    channel === "branch" && name === "main"
      ? { channel: "main" }
      : channel === "branch"
        ? { channel, branch: name }
        : { channel }
  const branchMissing = channel === "branch" && name === ""
  const branchInvalid = channel === "branch" && name !== "" && !BRANCH_RE.test(name)
  const blocker = opRunning
    ? "An operation is running. Stop it first."
    : hostInstalling
      ? "The robot is installing updates. Wait for it to finish."
      : branchInvalid
        ? "Branch names use letters, numbers, dots, dashes, underscores and slashes."
        : !branchMissing && sameTarget(target, current)
          ? "The robot already runs this. Press Update in the banner when changes are available."
          : target.channel === "release" && !update.remoteVersion
            ? "The latest release is not known yet. Check the robot's internet connection."
            : null
  const ready = !branchMissing && blocker === null && !updating
  const { jump, link, linkLabel } = describeChange(update, target)
  const Icon = target.channel === "release" ? Tag : GitBranch

  return (
    <>
      <Button
        variant="ghost"
        size="sm"
        disabled={updating}
        title={updating ? "An update is installing." : undefined}
        onClick={openDialog}
        className="h-7 px-2 text-xs text-white/60"
      >
        <GitBranch />
        Change channel
      </Button>

      {open && (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center bg-black/60 p-4"
          onClick={() => setOpen(false)}
        >
          <Card
            className="w-full max-w-sm gap-4 bg-[#1a1a1a] p-5 text-left"
            onClick={(e) => e.stopPropagation()}
          >
            <h3 className="font-heading text-base font-semibold">Change channel</h3>
            <div role="radiogroup" aria-label="Channel" className="flex gap-1">
              {channels.map((c) => (
                <Button
                  key={c}
                  role="radio"
                  aria-checked={channel === c}
                  variant={channel === c ? "secondary" : "ghost"}
                  size="sm"
                  className="flex-1"
                  onClick={() => setChannel(c)}
                >
                  {CHANNEL_LABEL[c]}
                </Button>
              ))}
            </div>
            {channel === "branch" && (
              <div className="flex flex-col gap-1">
                <SuggestInput
                  id="software-branch"
                  value={branch}
                  placeholder="Branch name"
                  spellCheck={false}
                  autoCapitalize="off"
                  autoComplete="off"
                  suggestions={(branches ?? []).map((value) => ({ value }))}
                  onChange={setBranch}
                />
                {branchError && (
                  <p className="text-xs whitespace-normal text-white/45">
                    Could not list the branches. Type the branch name.
                  </p>
                )}
              </div>
            )}
            <div className="flex flex-col gap-1">
              {!branchMissing && (
                <div className="flex items-center justify-between gap-3">
                  <p className="min-w-0 truncate font-mono text-xs text-white/70">{jump}</p>
                  <a
                    href={link}
                    target="_blank"
                    rel="noreferrer"
                    className="inline-flex shrink-0 items-center gap-1 text-xs text-white/60 hover:text-white [&_svg]:size-3.5"
                  >
                    {linkLabel}
                    <ExternalLink />
                  </a>
                </div>
              )}
              <p className="text-sm leading-relaxed whitespace-normal text-white/45">
                {CHANNEL_BODY[channel]} {RESTART_NOTE}
              </p>
            </div>
            {blocker && <p className="text-xs whitespace-normal text-amber-200/70">{blocker}</p>}
            <div className="flex items-center justify-end gap-2 pt-1">
              <Button variant="ghost" size="sm" onClick={() => setOpen(false)}>
                Cancel
              </Button>
              <Button
                size="sm"
                disabled={!ready}
                onClick={() => {
                  onSwitch(target)
                  setOpen(false)
                }}
              >
                <Icon />
                {switchLabel(channel)}
              </Button>
            </div>
          </Card>
        </div>
      )}
    </>
  )
}
