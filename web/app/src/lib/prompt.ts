/**
 * Split a hands-on prompt into its text and button label. A command names the
 * button by ending the prompt with "[button: Label]"; otherwise it's Continue.
 */
export function parsePrompt(prompt: string): { text: string; button: string } {
  const m = /\s*\[button: ([^\]]+)\]$/.exec(prompt)
  return m
    ? { text: prompt.slice(0, m.index).trim(), button: m[1].trim() }
    : { text: prompt, button: "Continue" }
}

/** Printed by a run after it reads the answer to a step. */
export const PROMPT_DONE = "[prompt-done]"

// A log record from a run's background threads (Python logging, the ZED SDK,
// loguru, absl): it neither answers a step nor replaces it.
const LOG_RECORDS = [
  /^(DEBUG|INFO|WARNING|ERROR|CRITICAL):[\w.]+:/,
  /^\[\d{4}-\d\d-\d\d [^\]]+\]\[ZED\]/,
  /^\d{4}-\d\d-\d\d [\d:.]+ [+-]\d\d:\d\d \| (DEBUG|INFO|WARNING|ERROR)/,
  /^[IWE]\d{4} \d\d:\d\d:\d\d\.\d+ +\d+ \S+\]/,
]

/** Whether a log line is a background log record rather than the run's own
 * output. */
export function isLogRecord(line: string): boolean {
  return LOG_RECORDS.some((re) => re.test(line))
}

/** Whether a log line is the run's own output worth showing as progress. */
export function isProgressLine(line: string): boolean {
  return (
    line.trim() !== "" &&
    !line.startsWith("[serve]") &&
    !line.startsWith("[prompt] ") &&
    line !== PROMPT_DONE &&
    !line.startsWith("@@live") &&
    !isLogRecord(line)
  )
}

/**
 * The step a run is waiting on: its latest "[prompt] …" line, with that
 * line's index. Plain output after it, or the answered marker, means nothing
 * is pending; background log records in between don't.
 */
export function pendingPromptLine(lines: string[]): { index: number; text: string } | null {
  for (let i = lines.length - 1; i >= 0; i--) {
    const l = lines[i]
    if (!l.trim() || l.startsWith("[serve]") || l.startsWith("@@live") || isLogRecord(l)) continue
    return l.startsWith("[prompt] ") ? { index: i, text: l.slice("[prompt] ".length).trim() } : null
  }
  return null
}
