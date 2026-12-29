import { act } from "react"
import { createRoot } from "react-dom/client"
import { expect, it } from "vitest"

import { useArmIdentificationDialog } from "./arm-identification"
;(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true

it("opens by itself once per hardware change and stays closed after that", () => {
  let dialog!: ReturnType<typeof useArmIdentificationDialog>
  function Probe({ status, generation }: { status: string; generation: number }) {
    dialog = useArmIdentificationDialog(
      { status, generation, candidateCount: 2 } as never,
      "instance:test"
    )
    return null
  }
  const root = createRoot(document.createElement("div"))
  const show = (status: string, generation: number) =>
    act(() => root.render(<Probe status={status} generation={generation} />))

  show("running", 1)
  expect(dialog.open).toBe(false)
  show("identify_arms", 1)
  expect(dialog.open).toBe(true)
  act(() => dialog.close())
  show("running", 1)
  show("identify_arms", 1)
  expect(dialog.open).toBe(false)
  act(() => dialog.show())
  expect(dialog.open).toBe(true)
  act(() => dialog.close())
  show("identify_arms", 2)
  expect(dialog.open).toBe(true)
  act(() => root.unmount())
})
