import { Loader2, Search, X } from "lucide-react"
import { useState } from "react"
import { Button } from "@/components/ui/button"
import { Card } from "@/components/ui/card"
import { useToast } from "@/components/ui/toast"
import {
  batteryPackSummary,
  findRunning,
  findStepText,
  packLabel,
  packsDot,
  packsRowText,
  protectionLabel,
  STATUS_DOT_CLASS,
} from "@/lib/jelly-view"
import {
  cancelBatteryFind,
  pairBatteryPacks,
  startBatteryFind,
  unpairBatteryPacks,
  type BatteryPack,
  type BatteryPacksStatus,
} from "@/lib/supervisor"
import { cn } from "@/lib/utils"

/** A robot runs on one battery pack or two (MAX_PACKS in battery_packs.py). */
const MAX_PACKS = 2

/** Opens the battery packs dialog: "Find packs" before pairing, "Details" after. */
export function BatteryPacksButton({
  status,
  opRunning,
  onStatus,
  className,
  variant = "ghost",
}: {
  status: BatteryPacksStatus
  opRunning: boolean
  onStatus: (status: BatteryPacksStatus) => void
  className?: string
  variant?: "ghost" | "outline"
}) {
  const [open, setOpen] = useState(false)
  return (
    <>
      <Button variant={variant} size="sm" className={className} onClick={() => setOpen(true)}>
        {status.paired ? "Details" : "Find packs"}
      </Button>
      {open && (
        <BatteryPacksDialog
          status={status}
          opRunning={opRunning}
          onStatus={onStatus}
          onClose={() => setOpen(false)}
        />
      )}
    </>
  )
}

/** The battery packs' row on the Jelly card, with the button that opens their dialog. */
export function BatteryPacksRow({
  status,
  opRunning,
  onStatus,
}: {
  status: BatteryPacksStatus
  opRunning: boolean
  onStatus: (status: BatteryPacksStatus) => void
}) {
  const finding = findRunning(status.find)
  return (
    <div className="flex min-h-7 min-w-0 items-center gap-3 text-sm">
      <span
        className={cn(
          "size-2 shrink-0 rounded-full",
          STATUS_DOT_CLASS[packsDot(status)],
          finding && "animate-pulse"
        )}
      />
      <span className="w-16 shrink-0 font-medium text-white/80">Packs</span>
      <span className="min-w-0 flex-1 truncate text-white/75">{packsRowText(status)}</span>
      <BatteryPacksButton
        status={status}
        opRunning={opRunning}
        onStatus={onStatus}
        className="h-7"
      />
    </div>
  )
}

function PackRow({ pack }: { pack: BatteryPack }) {
  const s = pack.status
  return (
    <div className="flex flex-col gap-1 rounded-md border border-white/10 px-3 py-2">
      <div className="flex items-center gap-2 text-sm">
        <span
          className={cn(
            "size-2 shrink-0 rounded-full",
            STATUS_DOT_CLASS[pack.live ? (s?.protections.length ? "err" : "ok") : "warn"]
          )}
        />
        <span className="font-medium text-white/85">{packLabel(pack)}</span>
        {s && (
          <span className="ml-auto font-mono text-xs text-white/70 tabular-nums">{s.soc}%</span>
        )}
      </div>
      {s && (
        <p className="font-mono text-xs leading-relaxed text-white/50 tabular-nums">
          {batteryPackSummary(s)}
        </p>
      )}
      {s?.protections.length ? (
        <p className="text-xs text-red-300/90">
          Protection: {s.protections.map(protectionLabel).join(", ")}
        </p>
      ) : null}
      {s?.dischargeOff && (
        <p className="text-xs text-amber-200/80">
          Output switched off in the LiTime app. Switch it on in the app.
        </p>
      )}
      {!pack.live && (
        <p className="text-xs text-amber-200/80">
          {pack.connecting
            ? "Connecting…"
            : "Not answering. Check that Jelly is on and no phone is connected to this pack."}
        </p>
      )}
    </div>
  )
}

/** Per-pack readings, and the test that finds this robot's packs. */
export function BatteryPacksDialog({
  status,
  opRunning,
  onStatus,
  onClose,
}: {
  status: BatteryPacksStatus
  opRunning: boolean
  onStatus: (status: BatteryPacksStatus) => void
  onClose: () => void
}) {
  const toast = useToast()
  const [busy, setBusy] = useState(false)
  const find = status.find
  const finding = findRunning(find)
  const results = find.state === "done" ? (find.results ?? []) : []
  const matched = results.filter((r) => r.matched)
  // When no pack followed the load, the server may name the packs that are
  // clearly closest to the robot. The operator confirms them with Pair.
  const suggested = matched.length === 0 ? results.filter((r) => r.suggested) : []
  const toPair = matched.length > 0 ? matched : suggested
  // A robot has one pack or two: more matches mean the test went wrong.
  const tooMany = matched.length > MAX_PACKS
  const canPair = toPair.length > 0 && !tooMany
  const pairedSet = new Set(status.packs.map((p) => p.address))
  const alreadyPaired =
    toPair.length > 0 &&
    toPair.length === pairedSet.size &&
    toPair.every((r) => pairedSet.has(r.address))

  const run = async (action: () => Promise<BatteryPacksStatus>) => {
    setBusy(true)
    try {
      onStatus(await action())
    } catch (error) {
      toast.error(error instanceof Error ? error.message : String(error))
    } finally {
      setBusy(false)
    }
  }

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/60 p-4"
      onClick={onClose}
    >
      <Card
        className="max-h-[90vh] w-full max-w-lg gap-4 overflow-y-auto bg-[#1a1a1a] p-5"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="flex items-start justify-between gap-3">
          <div className="flex flex-col gap-1">
            <h3 className="font-heading text-base font-semibold">Battery packs</h3>
            <p className="text-sm leading-relaxed text-white/45">
              Jelly&apos;s packs report their charge, current and temperature over Bluetooth.
            </p>
          </div>
          <Button
            variant="ghost"
            size="icon"
            className="size-8"
            aria-label="Close"
            onClick={onClose}
          >
            <X />
          </Button>
        </div>

        {!status.available && status.unavailableReason && (
          <p className="text-sm text-amber-200/80">{status.unavailableReason}</p>
        )}

        {status.paired && (
          <div className="flex flex-col gap-2">
            {status.packs.map((pack) => (
              <PackRow key={pack.address} pack={pack} />
            ))}
          </div>
        )}

        <div className="flex flex-col gap-2 border-t border-white/10 pt-4">
          <h4 className="text-sm font-medium text-white/80">Find this robot&apos;s packs</h4>
          {!finding && find.state !== "done" && (
            <p className="text-sm leading-relaxed text-white/45">
              Axol switches its computer&apos;s load on and off for about 40 seconds and watches
              which packs follow. Nothing moves. Packs on other robots and spare packs don&apos;t
              follow.
            </p>
          )}
          {finding && (
            <div className="flex flex-col gap-2">
              <p className="text-sm text-white/70">{findStepText(find)}</p>
              <div className="h-1.5 w-full overflow-hidden rounded-full bg-white/10">
                <div
                  className="h-full bg-sky-400 transition-[width]"
                  style={{
                    width: `${Math.round(100 * (find.state === "measuring" ? (find.progress ?? 0) : 0))}%`,
                  }}
                />
              </div>
            </div>
          )}
          {find.state === "error" && find.error && (
            <p className="text-sm text-red-300/90">{find.error}</p>
          )}
          {find.state === "done" && find.autoPaired && (
            <p className="text-sm text-white/60">
              Axol found its packs by itself after it detected Jelly.
            </p>
          )}
          {find.state === "done" && (
            <div className="flex flex-col gap-1.5">
              {results.length === 0 && (
                <p className="text-sm text-amber-200/80">
                  No packs in range. Check that Jelly is on and no phone is connected to its packs.
                </p>
              )}
              {results.map((r) => {
                const probably = !r.matched && suggested.includes(r)
                return (
                  <div key={r.address} className="flex items-center gap-2 text-sm">
                    <span
                      className={cn(
                        "size-2 shrink-0 rounded-full",
                        STATUS_DOT_CLASS[r.matched ? "ok" : probably ? "warn" : "idle"]
                      )}
                    />
                    <span className={r.matched || probably ? "text-white/85" : "text-white/45"}>
                      {packLabel(r)}
                    </span>
                    <span className="ml-auto text-xs text-white/45">
                      {r.matched
                        ? "This robot"
                        : probably
                          ? "Probably this robot"
                          : "Not this robot"}
                    </span>
                  </div>
                )
              })}
              {(find.skipped ?? []).map((s) => (
                <div key={s.address} className="flex items-center gap-2 text-sm">
                  <span className="size-2 shrink-0 rounded-full bg-white/20" />
                  <span className="text-white/45">{packLabel(s)}</span>
                  <span className="ml-auto text-xs text-white/35">Could not connect</span>
                </div>
              ))}
              {tooMany && (
                <p className="text-sm text-amber-200/80">
                  {matched.length} packs followed the load, but a robot has one or two. Stop
                  anything running on the other robots nearby, then try again.
                </p>
              )}
              {results.length > 0 && matched.length === 0 && suggested.length > 0 && (
                <p className="text-sm text-amber-200/80">
                  No pack followed the load. The packs marked Probably this robot are the closest to
                  Axol.
                </p>
              )}
              {results.length > 0 && matched.length === 0 && suggested.length === 0 && (
                <p className="text-sm text-amber-200/80">
                  No pack followed the load. Unplug the charger, then try again.
                </p>
              )}
            </div>
          )}
          <div className="flex flex-wrap items-center justify-end gap-2 pt-1">
            {status.paired && !finding && (
              <Button
                variant="ghost"
                size="sm"
                disabled={busy}
                title="Axol won't look for packs again until you press Find packs."
                onClick={() => void run(() => unpairBatteryPacks())}
              >
                Forget packs
              </Button>
            )}
            {finding ? (
              <Button
                variant="ghost"
                size="sm"
                disabled={busy}
                onClick={() => void run(cancelBatteryFind)}
              >
                Stop
              </Button>
            ) : (
              <Button
                variant={canPair && !alreadyPaired ? "ghost" : "default"}
                size="sm"
                disabled={busy || opRunning}
                title={opRunning ? "Stop the running operation first." : undefined}
                onClick={() => void run(startBatteryFind)}
              >
                {busy ? <Loader2 className="animate-spin" /> : <Search />}
                {find.state === "done" || find.state === "error" ? "Find again" : "Find packs"}
              </Button>
            )}
            {canPair && !alreadyPaired && !finding && (
              <Button
                size="sm"
                disabled={busy}
                onClick={() =>
                  void run(() =>
                    pairBatteryPacks(toPair.map((r) => ({ address: r.address, name: r.name })))
                  )
                }
              >
                {toPair.length === 1 ? "Pair 1 pack" : `Pair ${toPair.length} packs`}
              </Button>
            )}
          </div>
          {opRunning && !finding && (
            <p className="text-right text-xs text-amber-200/70">
              Stop the running operation to find packs.
            </p>
          )}
        </div>
      </Card>
    </div>
  )
}
