import { useState } from "react"
import { Link } from "react-router-dom"
import { ArrowRight, Headset, X } from "lucide-react"
import { buttonVariants } from "@/components/ui/button"
import { useDataCollectionPrice } from "@/lib/data-collection-api"
import { REQUEST_PAGE, formatMoney, type DataCollectionOfferOperation } from "@/lib/data-collection"
import { cn } from "@/lib/utils"

const HIDDEN_KEY = "axolDataCollectionOfferHidden"

function readHidden(): boolean {
  try {
    return localStorage.getItem(HIDDEN_KEY) === "1"
  } catch {
    return false
  }
}

/** What each page's card leads with. */
const LEAD: Record<DataCollectionOfferOperation, string> = {
  overview: "Want Almond to do a task on your Axol?",
  teleop: "Want an Almond operator to drive?",
}

const BILLING = "per hour, prepaid as credit and billed by the minute."

/**
 * The teleoperator offer on Overview and the Teleoperation page: a short card
 * that leads to the Pilot page, which stays in the sidebar after the
 * card is hidden. The hourly price comes from Stripe; without a connection to
 * almond.bot the card still shows, without a number.
 */
export function TeleoperatorOffer({ operation }: { operation: DataCollectionOfferOperation }) {
  const [hidden, setHidden] = useState(readHidden)
  const price = useDataCollectionPrice(!hidden)

  if (hidden) return null

  function hide() {
    setHidden(true)
    try {
      localStorage.setItem(HIDDEN_KEY, "1")
    } catch {
      // Blocked storage: it stays hidden for this page view.
    }
  }

  return (
    <div className="relative flex flex-col gap-3 rounded-xl border border-[#eff483]/20 bg-gradient-to-br from-[#eff483]/[0.07] to-transparent p-4 sm:flex-row sm:items-center">
      <div className="flex size-9 shrink-0 items-center justify-center rounded-lg bg-[#eff483]/10">
        <Headset className="size-4 text-[#eff483]" />
      </div>
      <div className="min-w-0 flex-1 pr-6 sm:pr-0">
        <p className="text-sm font-medium text-white">{LEAD[operation]}</p>
        <p className="mt-0.5 text-xs leading-relaxed text-white/55">
          An Almond operator controls your Axol remotely and finishes a task for you.{" "}
          {price ? (
            <span className="text-white/80">
              {formatMoney(price.unitAmount, price.currency)} {BILLING}
            </span>
          ) : (
            `Priced ${BILLING}`
          )}
        </p>
      </div>
      <Link
        to={`/control/${REQUEST_PAGE}?from=${operation}`}
        className={cn(buttonVariants({ size: "sm" }), "shrink-0 self-start sm:self-auto")}
      >
        Request teleoperator
        <ArrowRight />
      </Link>
      <button
        type="button"
        onClick={hide}
        aria-label="Hide this offer"
        title="Hide this offer. You can still request from the sidebar."
        className="absolute top-2 right-2 flex size-6 items-center justify-center rounded-md text-white/30 transition-colors hover:bg-white/[0.06] hover:text-white/70 sm:static sm:self-start"
      >
        <X className="size-3.5" />
      </button>
    </div>
  )
}
