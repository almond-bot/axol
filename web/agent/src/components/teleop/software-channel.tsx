/**
 * Where the robot's software comes from, on Settings' **System** tab: the
 * latest release, the main branch or another branch. **Change channel** opens
 * the choice in place, with what the robot moves from and to. The page then
 * switches the way it updates: the arms go to rest, Teleop stops and the
 * software restarts. Offered only on a robot computer that can update itself.
 */
import { useEffect, useState } from "react"
import { ExternalLink, GitBranch, Loader2, Tag } from "lucide-react"
import { Button } from "@/components/ui/button"
import { Input } from "@/components/ui/input"
import {
  fetchUpdateBranches,
  type UpdateChannel,
  type UpdateStatus,
  type UpdateTarget,
} from "@/lib/supervisor"
import { CHANNEL_LABEL, describeChange, installedTarget, sameTarget } from "@/lib/update-view"
import { cn } from "@/lib/utils"

const CHANNELS: UpdateChannel[] = ["release", "main", "branch"]

/** Branch names the robot computer accepts (it checks the same rule). */
const BRANCH_RE = /^(?![-./])(?!.*\.\.)(?!.*\/\/)[A-Za-z0-9._/-]{1,200}(?<![./])$/

/** What each channel installs. */
const CHANNEL_BODY: Record<UpdateChannel, string> = {
  release: "Installs the latest release.",
  main:
    "Installs the latest code from the main branch. It has changes that are not in a " +
    "release and has had less testing.",
  branch:
    "Installs the latest code from a branch. Branches hold work in progress that may " +
    "not be finished or tested.",
}

const RESTART_NOTE =
  "Switching stops Teleop and restarts the robot computer's software. It can take several minutes."

export function SoftwareChannel({
  update,
  disabled,
  onSwitch,
  loadBranches = fetchUpdateBranches,
}: {
  update: UpdateStatus
  /** The page is busy, or an update or switch is installing. */
  disabled: boolean
  onSwitch: (target: UpdateTarget) => void
  /** Lists the branches to pick from. */
  loadBranches?: () => Promise<string[]>
}) {
  const current = installedTarget(update)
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

  if (!open) {
    return (
      <Button
        variant="outline"
        size="sm"
        className="self-start"
        disabled={disabled}
        onClick={() => {
          // Start on the channel the robot is not on.
          setChannel(current.channel === "release" ? "main" : "release")
          setBranch("")
          setBranches(null)
          setBranchError(false)
          setOpen(true)
        }}
      >
        <GitBranch /> Change channel
      </Button>
    )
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
  const blocker = update.installing
    ? "The robot is installing packages. Wait for it to finish."
    : branchInvalid
      ? "Branch names use letters, numbers, dots, dashes, underscores and slashes."
      : !branchMissing && sameTarget(target, current)
        ? "The robot already runs this. Press Update when it has changes to install."
        : target.channel === "release" && !update.remoteVersion
          ? "The latest release is not known yet. Check the robot's internet connection."
          : null
  const ready = !branchMissing && blocker === null && !disabled
  const { jump, link, linkLabel } = describeChange(update, target)
  const Icon = target.channel === "release" ? Tag : GitBranch
  // The branches that match what is typed, until one of them is typed in full.
  const matches =
    branches && !branches.includes(name)
      ? branches.filter((b) => b.toLowerCase().includes(name.toLowerCase()))
      : []

  return (
    <div
      role="group"
      aria-label="Change channel"
      className="flex flex-col gap-3 rounded-lg border border-white/10 p-3"
    >
      <div role="radiogroup" aria-label="Channel" className="flex rounded-lg bg-white/[0.04] p-0.5">
        {CHANNELS.map((c) => (
          <button
            key={c}
            type="button"
            role="radio"
            aria-checked={channel === c}
            onClick={() => setChannel(c)}
            className={cn(
              "flex-1 rounded-md px-1.5 py-1.5 text-xs transition-colors",
              channel === c
                ? "bg-[#eff483]/10 text-[#eff483]"
                : "text-white/55 hover:bg-white/[0.05] hover:text-white/85"
            )}
          >
            {CHANNEL_LABEL[c]}
          </button>
        ))}
      </div>
      {channel === "branch" && (
        <div className="flex flex-col gap-1.5">
          <Input
            aria-label="Branch name"
            className="h-8"
            value={branch}
            placeholder="Branch name"
            spellCheck={false}
            autoCapitalize="off"
            autoComplete="off"
            onChange={(event) => setBranch(event.target.value)}
          />
          {branchError ? (
            <p className="text-white/45">Couldn&apos;t list the branches. Type the branch name.</p>
          ) : branches === null ? (
            <p className="flex items-center gap-2 text-white/45">
              <Loader2 className="size-3.5 animate-spin" /> Loading the branches…
            </p>
          ) : (
            matches.length > 0 && (
              <ul
                aria-label="Branches"
                className="max-h-32 overflow-y-auto rounded-md border border-white/10 py-1"
              >
                {matches.map((b) => (
                  <li key={b}>
                    <button
                      type="button"
                      onClick={() => setBranch(b)}
                      className="block w-full truncate px-2.5 py-1 text-left font-mono text-white/75 hover:bg-white/[0.06] hover:text-white"
                    >
                      {b}
                    </button>
                  </li>
                ))}
              </ul>
            )
          )}
        </div>
      )}
      {!branchMissing && (
        <div className="flex flex-col gap-1">
          {/* A long branch name wraps, so where the switch ends up stays in view. */}
          <p data-testid="channel-jump" className="font-mono break-words text-white/75">
            {jump}
          </p>
          <a
            href={link}
            target="_blank"
            rel="noreferrer"
            className="inline-flex items-center gap-1 self-start text-white/60 hover:text-white [&_svg]:size-3.5"
          >
            {linkLabel}
            <ExternalLink />
          </a>
        </div>
      )}
      <p className="text-white/45">
        {CHANNEL_BODY[channel]} {RESTART_NOTE}
      </p>
      {blocker && (
        <p role="status" className="text-amber-200">
          {blocker}
        </p>
      )}
      <div className="flex items-center justify-end gap-2">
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
          <Icon /> Switch to {channel}
        </Button>
      </div>
    </div>
  )
}
