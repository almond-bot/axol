/**
 * Small pieces that float on Teleop's 3D view: toolbar buttons, and a
 * popover a toolbar button opens. The same pieces serve the page and the
 * full-screen view.
 */
import { useEffect, useRef, type ReactNode } from "react"
import { ChevronDown } from "lucide-react"
import { cn } from "@/lib/utils"

/** The look of a button on the view's toolbars. */
export const TOOLBAR_BUTTON =
  "flex h-8 items-center gap-1.5 rounded-md border border-white/15 bg-black/65 px-2.5 text-xs text-white/80 backdrop-blur transition-colors hover:border-white/30 hover:bg-black/80 hover:text-white disabled:cursor-not-allowed disabled:opacity-50 compact:justify-center pointer-coarse:min-h-11 pointer-coarse:min-w-11 [&_svg]:size-3.5 pointer-coarse:[&_svg]:size-4 [&_svg]:shrink-0"

/** A toolbar button with a popover under it. Esc is left to Stop motion. */
export function OverlayPopover({
  label,
  icon,
  open,
  onOpenChange,
  align = "left",
  title,
  buttonClassName,
  panelClassName,
  children,
}: {
  label: ReactNode
  icon?: ReactNode
  open: boolean
  onOpenChange: (open: boolean) => void
  align?: "left" | "right"
  title?: string
  buttonClassName?: string
  panelClassName?: string
  children: ReactNode
}) {
  const box = useRef<HTMLDivElement>(null)
  // A press anywhere else closes it.
  useEffect(() => {
    if (!open) return
    const onDown = (event: PointerEvent) => {
      if (box.current && !box.current.contains(event.target as Node)) onOpenChange(false)
    }
    document.addEventListener("pointerdown", onDown)
    return () => document.removeEventListener("pointerdown", onDown)
  }, [open, onOpenChange])
  return (
    <div ref={box} className="relative compact:static bar-flow:static">
      <button
        type="button"
        aria-expanded={open}
        title={title}
        onClick={() => onOpenChange(!open)}
        className={cn(
          TOOLBAR_BUTTON,
          open && "border-[#eff483]/50 text-[#eff483]",
          buttonClassName
        )}
      >
        {icon}
        {label}
        <ChevronDown
          className={cn(
            "transition-transform compact:hidden bar-tight:hidden",
            open && "rotate-180"
          )}
        />
      </button>
      {open && (
        <div
          className={cn(
            "absolute top-full z-30 mt-1.5 flex w-[min(22rem,calc(100vw-2rem))] flex-col gap-3 overflow-y-auto rounded-lg border border-white/15 bg-[#141416]/95 p-3 text-xs text-white/70 shadow-xl shadow-black/50 backdrop-blur",
            align === "right" ? "right-0" : "left-0",
            // On a small screen it hangs from the toolbars, as wide as they are.
            "max-h-[min(70vh,36rem,calc(var(--view-h)-var(--bar-b)-0.5rem))] compact:inset-x-0 compact:max-h-[calc(var(--view-h)-var(--bar-b)-0.5rem)] compact:w-auto",
            panelClassName
          )}
        >
          {children}
        </div>
      )}
    </div>
  )
}
