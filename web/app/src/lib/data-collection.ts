/**
 * The teleoperator request a customer sends from the control panel, and the
 * rules it must meet. Shared by the panel's form and the checkout
 * function in web/api, so both reject the same input with the same message.
 * Keep it free of browser APIs and `@/` imports: the serverless bundle
 * imports it directly.
 *
 * The hourly price is not here. It lives on a Stripe Price and the panel
 * reads it at runtime, so it can change without a release.
 */

export const MIN_HOURS = 1
export const MAX_HOURS = 1000
/** Stripe caps each metadata value at 500 characters. */
export const MAX_TASK_LENGTH = 500
export const MAX_LINK_LENGTH = 500

export type ExampleKind = "video" | "dataset"

/** The sidebar page that sells the service. */
export const REQUEST_PAGE = "request-teleoperator"

/** The pages that show the card leading to the request page. */
export const DATA_COLLECTION_OFFER_OPERATIONS = ["overview", "teleop"] as const
export type DataCollectionOfferOperation = (typeof DATA_COLLECTION_OFFER_OPERATIONS)[number]

/** Where a request was made from: the request page itself, or the page whose
 *  card led there. Sent as the checkout's `operation` metadata, which Beaver
 *  shows with the request. */
export const DATA_COLLECTION_OPERATIONS = [
  REQUEST_PAGE,
  ...DATA_COLLECTION_OFFER_OPERATIONS,
] as const
export type DataCollectionOperation = (typeof DATA_COLLECTION_OPERATIONS)[number]

/** The `?from=` of a link to the request page, or that page itself when it
 *  names no page with the card. */
export function requestSource(from: string | null): DataCollectionOperation {
  return (DATA_COLLECTION_OFFER_OPERATIONS as readonly (string | null)[]).includes(from)
    ? (from as DataCollectionOfferOperation)
    : REQUEST_PAGE
}

/**
 * A request for a teleoperator: an Almond operator controls the customer's
 * Axol to finish a one-off task. Billed by the minute: the customer prepays
 * hours at the hourly Stripe Price and Almond refunds unused minutes.
 */
export interface DataCollectionRequest {
  /** Always `task`. Panels that also sold training datasets sent `dataset`
   *  (or nothing) here, which the checkout turns away. */
  service: "task"
  hours: number
  task: string
  /** A video or sample dataset of the task; optional. */
  example: { kind: ExampleKind; value: string } | null
  /** The page the request came from, for Almond's records. */
  operation: DataCollectionOperation
  /** Where Stripe sends the customer back to, after paying or cancelling. */
  returnUrl: string
}

/** Shown by a panel that still has the Request data page. */
export const DATA_REQUESTS_CLOSED =
  "Almond has stopped taking data requests. Email hello@almond.bot if you need help."

/** The hourly price, as the price endpoint reports it. */
export interface DataCollectionPrice {
  /** In the currency's smallest unit (cents for USD). */
  unitAmount: number
  currency: string
}

export type Validation<T> = { ok: true; value: T } | { ok: false; error: string }

/** A Hugging Face dataset id (`owner/name`) from an id or a dataset URL. */
export function parseHuggingFaceDataset(input: string): string | null {
  const text = input.trim()
  const fromUrl = /^https?:\/\/(?:www\.)?huggingface\.co\/datasets\/([^/?#\s]+\/[^/?#\s]+)/i.exec(
    text
  )
  const id = fromUrl ? fromUrl[1] : text
  return /^[A-Za-z0-9][\w.-]*\/[A-Za-z0-9][\w.-]*$/.test(id) ? id : null
}

/** An http(s) link to a video, or null. */
export function parseVideoUrl(input: string): string | null {
  const text = input.trim()
  try {
    const url = new URL(text)
    return url.protocol === "https:" || url.protocol === "http:" ? url.toString() : null
  } catch {
    return null
  }
}

function isOperation(value: unknown): value is DataCollectionOperation {
  return (DATA_COLLECTION_OPERATIONS as readonly unknown[]).includes(value)
}

/**
 * Check a request from the form (or an untrusted request body). Errors are
 * written for the customer: they are shown in the form as they are.
 */
export function validateDataCollectionRequest(raw: unknown): Validation<DataCollectionRequest> {
  const body = (raw ?? {}) as Record<string, unknown>
  const example = (body.example ?? {}) as Record<string, unknown>

  if (body.service !== "task") return { ok: false, error: DATA_REQUESTS_CLOSED }

  const hours = Number(body.hours)
  if (!Number.isInteger(hours) || hours < MIN_HOURS || hours > MAX_HOURS) {
    return {
      ok: false,
      error: `Enter a whole number of hours from ${MIN_HOURS} to ${MAX_HOURS}.`,
    }
  }

  const task = typeof body.task === "string" ? body.task.trim() : ""
  if (!task) return { ok: false, error: "Describe the task you want done." }
  if (task.length > MAX_TASK_LENGTH) {
    return { ok: false, error: `Keep the task description to ${MAX_TASK_LENGTH} characters.` }
  }

  // The example is optional: an empty field sends none. One that is filled in
  // must be a link or a dataset that opens.
  const kind = example.kind
  const exampleText = typeof example.value === "string" ? example.value.trim() : ""
  let parsedExample: DataCollectionRequest["example"] = null
  if (exampleText) {
    let value: string | null
    if (kind === "video") {
      value = parseVideoUrl(exampleText)
      if (!value) return { ok: false, error: "Enter a link to a video of the task." }
    } else if (kind === "dataset") {
      value = parseHuggingFaceDataset(exampleText)
      if (!value) {
        return {
          ok: false,
          error: "Enter a Hugging Face dataset as owner/name, or paste its link.",
        }
      }
    } else {
      return { ok: false, error: "Choose a video link or a Hugging Face dataset." }
    }
    if (value.length > MAX_LINK_LENGTH) {
      return { ok: false, error: `Use a link of ${MAX_LINK_LENGTH} characters or fewer.` }
    }
    parsedExample = { kind, value }
  }

  const operation = body.operation
  if (!isOperation(operation)) return { ok: false, error: "Unknown page." }

  const returnUrl = parseVideoUrl(typeof body.returnUrl === "string" ? body.returnUrl : "")
  if (!returnUrl) return { ok: false, error: "Unknown return page." }

  return {
    ok: true,
    value: {
      service: "task",
      hours,
      task,
      example: parsedExample,
      operation,
      returnUrl,
    },
  }
}

/** "$50" for 5000 USD cents; whole amounts drop the decimals. */
export function formatMoney(amount: number, currency: string): string {
  const major = amount / 100
  return new Intl.NumberFormat("en-US", {
    style: "currency",
    currency: currency.toUpperCase(),
    minimumFractionDigits: Number.isInteger(major) ? 0 : 2,
  }).format(major)
}
