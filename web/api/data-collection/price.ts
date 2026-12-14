import {
  DATA_REQUESTS_CLOSED,
  type DataCollectionPrice,
} from "../../app/src/lib/data-collection.js"
import {
  PAYMENT_UNAVAILABLE,
  errorMessage,
  json,
  preflight,
  stripeClient,
  teleoperatorPriceId,
} from "../_lib/stripe.js"

/** GET /api/data-collection/price?price=teleoperator: the teleoperator's
 *  hourly price, which the panel shows. Any other `price`, or none, comes
 *  from a panel that still has the Request data page and gets no price. */
export async function GET(request?: Request): Promise<Response> {
  const asked = request ? new URL(request.url).searchParams.get("price") : null
  if (asked !== "teleoperator") return json({ error: DATA_REQUESTS_CLOSED }, 410)
  try {
    const price = await stripeClient().prices.retrieve(teleoperatorPriceId())
    if (!price.active || price.unit_amount == null) {
      throw new Error(`price ${price.id} is inactive or has no unit amount`)
    }
    const body: DataCollectionPrice = { unitAmount: price.unit_amount, currency: price.currency }
    // A price change shows up within five minutes.
    return json(body, 200, { "cache-control": "public, s-maxage=300, stale-while-revalidate=3600" })
  } catch (error) {
    console.error(`data-collection price: ${errorMessage(error)}`)
    return json({ error: PAYMENT_UNAVAILABLE }, 502)
  }
}

export const OPTIONS = preflight
