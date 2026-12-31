import type { UpdateChannel, UpdatePhase, UpdateStatus, UpdateTarget } from "@/lib/supervisor"
import { olderThan } from "@/lib/version"

const REPO_URL = "https://github.com/almond-bot/axol"
const RELEASES_URL = `${REPO_URL}/releases`

/** The channel's name as the panel shows it. */
export const CHANNEL_LABEL: Record<UpdateChannel, string> = {
  release: "Release",
  main: "Main",
  branch: "Branch",
}

/** Human-readable label for the current update step (shown while updating). */
export const PHASE_LABEL: Record<UpdatePhase, string> = {
  upgrading: "Upgrading…",
  provisioning: "Installing packages…",
  restarting: "Restarting…",
  rebooting: "Rebooting host…",
}

/**
 * The safety fixes the installed version lacks, as the banner or the System
 * tab shows them: a heading and one line per fix ("v0.2.59: what could go
 * wrong. What to do."). `to` is what Update installs (the installed channel
 * by default); `fileVersion` is the release an offline bundle installs, which
 * keeps only the fixes that release carries. A release carries every fix, so
 * the heading says the update contains them; a branch may not, so the heading
 * says the installed version is missing them. Null when none apply.
 */
export function safetyNotice(
  update: UpdateStatus,
  to: UpdateTarget = installedTarget(update),
  fileVersion: string | null = null
): { heading: string; lines: string[] } | null {
  let fixes = update.safetyFixes ?? []
  if (fileVersion) fixes = fixes.filter((fix) => olderThan(fileVersion, fix.version) === false)
  if (fixes.length === 0) return null
  const one = fixes.length === 1
  const count = one ? "a safety fix" : `${fixes.length} safety fixes`
  const heading =
    fileVersion || to.channel === "release"
      ? `This update contains ${count}. Update as soon as you can.`
      : `The installed version is missing ${count}. The latest release has ${one ? "it" : "them"}, and a branch may not.`
  return {
    heading,
    lines: fixes.map((fix) => `v${fix.version}: ${fix.title} ${fix.action}`),
  }
}

/** A commit shortened to its first seven characters. */
export function shortCommit(commit: string | null | undefined): string {
  return commit ? commit.slice(0, 7) : "unknown"
}

/** Release version with the conventional "v" prefix, e.g. "v0.1.2". */
export function releaseTag(version: string | null | undefined): string {
  return version ? `v${version}` : "unknown"
}

/** The branch a target installs; null for a release. */
function targetBranch(target: UpdateTarget): string | null {
  if (target.channel === "release") return null
  return target.channel === "main" ? "main" : (target.branch ?? null)
}

/** What the host runs now, as a channel and branch. */
export function installedTarget(update: UpdateStatus): UpdateTarget {
  const channel = update.channel ?? "release"
  if (channel === "release") return { channel }
  return { channel, branch: channel === "main" ? "main" : (update.branch ?? null) }
}

/** Whether two targets install the same thing. */
export function sameTarget(a: UpdateTarget, b: UpdateTarget): boolean {
  return a.channel === b.channel && targetBranch(a) === targetBranch(b)
}

/** What the host runs now, as the start of a jump line: "v0.2.44" or "main 1111111". */
function installedLabel(update: UpdateStatus): string {
  const branch = targetBranch(installedTarget(update))
  return branch ? `${branch} ${shortCommit(update.commit)}` : releaseTag(update.version)
}

/** The installed channel as the System tab shows it: "Release" or "main 1111111". */
export function installedChannel(update: UpdateStatus): string {
  const branch = targetBranch(installedTarget(update))
  return branch ? `${branch} ${shortCommit(update.commit)}` : CHANNEL_LABEL.release
}

/** What the System tab says when the installed channel has an update. */
export function availableText(update: UpdateStatus): string {
  const branch = targetBranch(installedTarget(update))
  if (branch) return `An update is available on ${branch}.`
  return update.remoteVersion
    ? `${releaseTag(update.remoteVersion)} is available.`
    : "An update is available."
}

/**
 * What the System tab says while the host installs: the step, after where a
 * channel switch moves to.
 */
export function installingText(update: UpdateStatus): string {
  const step = (update.phase && PHASE_LABEL[update.phase]) ?? "Updating…"
  if (!update.target) return step
  const to: UpdateTarget = { channel: update.target, branch: update.targetBranch ?? null }
  if (sameTarget(to, installedTarget(update))) return step
  const branch = targetBranch(to)
  return `Switching to ${branch ?? "the latest release"}. ${step}`
}

/**
 * What moving the host to `to` installs: a "from → to" line and a link to
 * what changes. `to` is the installed channel for an update within it, or
 * another channel or branch for a switch.
 */
export function describeChange(
  update: UpdateStatus,
  to: UpdateTarget
): { jump: string; link: string; linkLabel: string } {
  const from = installedTarget(update)
  const { commit, remoteCommit, version, remoteVersion } = update
  const toBranch = targetBranch(to)
  if (toBranch === null) {
    return {
      jump: `${installedLabel(update)} → ${releaseTag(remoteVersion)}`,
      link: RELEASES_URL,
      linkLabel: "Release notes",
    }
  }
  if (sameTarget(from, to)) {
    return {
      jump: `${toBranch} ${shortCommit(commit)} → ${shortCommit(remoteCommit)}`,
      link:
        commit && remoteCommit
          ? `${REPO_URL}/compare/${commit}...${remoteCommit}`
          : `${REPO_URL}/commits/${toBranch}`,
      linkLabel: "View changes",
    }
  }
  // The head of the branch being switched to, when the host knows it.
  const head =
    toBranch === "main"
      ? (update.mainCommit ?? (from.channel === "release" ? remoteCommit : null))
      : null
  const base = from.channel === "release" ? (version ? `v${version}` : null) : commit
  return {
    jump: `${installedLabel(update)} → ${toBranch}${head ? ` ${shortCommit(head)}` : ""}`,
    link: base ? `${REPO_URL}/compare/${base}...${toBranch}` : `${REPO_URL}/commits/${toBranch}`,
    linkLabel: "View changes",
  }
}
