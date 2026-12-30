/**
 * The VR headset on the Teleop page: is it connected, which arm each source
 * drives, and what to do next. Most operators hold the controllers with
 * the headset off their head, so the card also offers **Keep awake** (the
 * headset sleeps when nobody wears it) and says how to take the arms back.
 */
import { useEffect, useState } from "react"
import { ChevronDown, EyeOff, Glasses, Loader2 } from "lucide-react"
import { Button } from "@/components/ui/button"
import { OverlayPopover } from "@/components/teleop/overlay"
import { useToast } from "@/components/ui/toast"
import { cn } from "@/lib/utils"
import {
  armOwnerLabel,
  headsetSummary,
  type ArmOwner,
  type HeadsetState,
  type HeadsetTone,
} from "@/lib/jog"
import { fetchUsbStatus, setQuestProximityDisabled, type UsbStatus } from "@/lib/supervisor"

const HEADLESS_GUIDE = "https://docs.almond.bot/guides/quest-headless"
const USB_POLL_MS = 5000

const TONE: Record<HeadsetTone | "page", string> = {
  off: "border-white/15 bg-white/[0.04] text-white/60",
  idle: "border-sky-300/30 bg-sky-300/10 text-sky-200",
  driving: "border-[#eff483]/40 bg-[#eff483]/15 text-[#eff483]",
  stale: "border-amber-400/40 bg-amber-400/10 text-amber-200",
  page: "border-emerald-300/30 bg-emerald-300/10 text-emerald-200",
}

function OwnerChip({
  arm,
  owner,
  headset,
}: {
  arm: "left" | "right"
  owner: ArmOwner
  headset: HeadsetState | null
}) {
  const label = armOwnerLabel(arm, owner, headset)
  const tone =
    owner === "headset"
      ? headset?.engaged[arm]
        ? "driving"
        : "idle"
      : owner === "page"
        ? "page"
        : "off"
  return (
    <span
      data-testid={`owner-${arm}`}
      className={cn("rounded-full border px-2 py-0.5 text-[11px] whitespace-nowrap", TONE[tone])}
    >
      {arm === "left" ? "Left" : "Right"}: {label}
    </span>
  )
}

export function HeadsetCard({
  headset,
  owner,
  running,
}: {
  /** The headset as the session reports it, or null when it reports none. */
  headset: HeadsetState | null
  owner: ArmOwner
  /** A Teleop run is live. */
  running: boolean
}) {
  const toast = useToast()
  const summary = headsetSummary(running ? headset : null)
  const [usb, setUsb] = useState<UsbStatus | null>(null)
  const [busy, setBusy] = useState(false)
  const [helpOpen, setHelpOpen] = useState(false)
  // Asleep: open the help without being asked.
  const [shownTone, setShownTone] = useState(summary.tone)
  if (shownTone !== summary.tone) {
    setShownTone(summary.tone)
    if (summary.tone === "stale") setHelpOpen(true)
  }

  // Whether adb sees the headset, for Keep awake. Only while a run is live.
  useEffect(() => {
    if (!running) return
    let cancelled = false
    const poll = () =>
      fetchUsbStatus()
        .then((next) => {
          if (!cancelled) setUsb(next)
        })
        .catch(() => {
          if (!cancelled) setUsb(null)
        })
    poll()
    const timer = setInterval(poll, USB_POLL_MS)
    return () => {
      cancelled = true
      clearInterval(timer)
    }
  }, [running])

  const usbReady = usb?.state === "device"
  const keepAwake = async () => {
    setBusy(true)
    try {
      await setQuestProximityDisabled(true)
      toast.success("The headset stays awake until it restarts. Keep it charging.")
    } catch (reason) {
      toast.error(
        `Couldn't keep the headset awake: ${reason instanceof Error ? reason.message : String(reason)}`
      )
    } finally {
      setBusy(false)
    }
  }

  return (
    <section
      aria-label="Headset"
      data-testid="headset-card"
      className="flex min-w-0 flex-col gap-2 rounded-xl border border-white/10 bg-white/[0.02] px-4 py-3"
    >
      <div className="flex flex-wrap items-center gap-2">
        <Glasses className="size-4 text-white/50" />
        <span className="text-sm font-medium text-white/85">Headset</span>
        <span
          role="status"
          data-testid="headset-status"
          className={cn("rounded-full border px-2 py-0.5 text-[11px]", TONE[summary.tone])}
        >
          {running ? summary.label : "Not started"}
        </span>
        {running && (
          <span className="ml-auto flex flex-wrap items-center gap-1.5">
            <span className="text-[11px] text-white/40">Arms</span>
            <OwnerChip arm="left" owner={owner} headset={headset} />
            <OwnerChip arm="right" owner={owner} headset={headset} />
          </span>
        )}
      </div>
      <p data-testid="headset-next" className="text-xs text-white/55">
        {running ? summary.next : "Press Start, then drive from this page or the headset."}
      </p>
      {running && (
        <>
          <button
            type="button"
            aria-expanded={helpOpen}
            onClick={() => setHelpOpen((open) => !open)}
            className="flex w-fit items-center gap-1 text-[11px] text-white/45 hover:text-white/75"
          >
            Headset off your head
            <ChevronDown
              className={cn("size-3.5 transition-transform", helpOpen && "rotate-180")}
            />
          </button>
          {helpOpen && (
            <div className="flex flex-col gap-2 rounded-lg border border-white/10 bg-white/[0.02] p-3 text-xs text-white/55">
              <p>
                Put the headset on a stand facing your hands. Then hold the Meta button on the right
                controller to set which way is forward.
              </p>
              <div className="flex flex-wrap items-center gap-2">
                <Button
                  variant="outline"
                  size="sm"
                  onClick={keepAwake}
                  disabled={!usbReady || busy}
                  title="Stop the headset from sleeping when nobody wears it"
                >
                  {busy ? <Loader2 className="animate-spin" /> : <EyeOff />}
                  Keep awake
                </Button>
                <span className="text-[11px] text-white/40">
                  {usbReady
                    ? "The headset sleeps when nobody wears it. Keep awake stops that until it restarts."
                    : "To use Keep awake, plug the headset into the Host Computer with a USB-C cable."}
                </span>
              </div>
              <a
                href={HEADLESS_GUIDE}
                target="_blank"
                rel="noreferrer"
                className="w-fit text-[11px] text-sky-300 hover:text-sky-200"
              >
                Read the guide
              </a>
            </div>
          )}
        </>
      )}
    </section>
  )
}

/**
 * The headset's status as one small toolbar chip, for the full-screen view:
 * its colour says how the headset stands, and pressing it opens the headset
 * card.
 */
export function HeadsetPopover({
  headset,
  owner,
  running,
  open,
  onOpenChange,
}: {
  headset: HeadsetState | null
  owner: ArmOwner
  running: boolean
  open: boolean
  onOpenChange: (open: boolean) => void
}) {
  const summary = headsetSummary(running ? headset : null)
  return (
    <OverlayPopover
      label={
        <span data-testid="headset-chip">{running ? `Headset: ${summary.label}` : "Headset"}</span>
      }
      icon={<Glasses />}
      compact
      open={open}
      onOpenChange={onOpenChange}
      title="Show the headset's status"
      buttonClassName={cn(TONE[summary.tone], "bg-black/65")}
      panelClassName="w-[min(26rem,calc(100vw-2rem))] p-0"
    >
      <HeadsetCard headset={headset} owner={owner} running={running} />
    </OverlayPopover>
  )
}
