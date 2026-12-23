import { useCallback, useState } from "react"

import type { CanDiscoveryState } from "@/lib/supervisor"

/** Hardware states the operator already closed the dialog for, across pages. */
const dismissed = new Set<string>()

/**
 * Whether a page offers "Identify arms" outside the notice, which has the
 * same button while the arms are unknown.
 */
export function offersArmIdentification(
  canIdentifyArms: boolean,
  discovery: CanDiscoveryState | null
): boolean {
  return canIdentifyArms && discovery !== null && discovery.status !== "identify_arms"
}

/**
 * Whether the "which arm is which" dialog is open. It opens on its own when
 * the host reports arms it can't tell apart. Closing it keeps it closed until
 * the hardware changes; the notice's button opens it again.
 */
export function useArmIdentificationDialog(
  discovery: CanDiscoveryState | null,
  serverEpoch: string
): { open: boolean; show: () => void; close: () => void } {
  const needed = discovery?.status === "identify_arms"
  const key = `${serverEpoch}:${discovery?.generation ?? ""}`
  const [open, setOpen] = useState(false)
  const [seen, setSeen] = useState<string | null>(null)
  if (needed && seen !== key) {
    setSeen(key)
    if (!dismissed.has(key)) setOpen(true)
  }
  const show = useCallback(() => setOpen(true), [])
  const close = useCallback(() => {
    dismissed.add(key)
    setOpen(false)
  }, [key])
  return { open, show, close }
}
