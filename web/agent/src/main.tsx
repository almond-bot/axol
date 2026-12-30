import { lazy, StrictMode, Suspense } from "react"
import { createRoot } from "react-dom/client"
import { Loader2 } from "lucide-react"
// Self-host the UI fonts (Inter + Geist) so first paint never reaches out to
// Google Fonts: the app has to run on an offline LAN.
import "@fontsource-variable/inter/index.css"
import "@fontsource-variable/geist/index.css"
import "./index.css"
import { ToastProvider } from "./components/ui/toast"

// The app is one page: Teleop, full screen. Lazy, so the first paint doesn't
// wait for three.js.
const TeleopPage = lazy(() => import("./routes/TeleopPage"))

// The robot serves this page at /agent/ (the control panel owns /), the
// hosted site at /. Any deeper path lands on the page.
const pageBase = /^\/agent(\/|$)/.test(window.location.pathname) ? "/agent/" : "/"
if (window.location.pathname !== pageBase) window.history.replaceState(null, "", pageBase)

function PageFallback() {
  return (
    <div className="flex min-h-screen items-center justify-center">
      <Loader2 className="size-6 animate-spin text-white/30" />
    </div>
  )
}

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <ToastProvider>
      <Suspense fallback={<PageFallback />}>
        <TeleopPage />
      </Suspense>
    </ToastProvider>
  </StrictMode>
)
