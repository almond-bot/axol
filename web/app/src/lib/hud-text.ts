// Code-point ranges the bundled Inter .woff (see components/vr/hud-text.tsx)
// actually contains — the "latin" subset from @fontsource/inter (its
// unicode.json). Any character outside this set isn't in our font, so troika
// hands it to its unicode-font fallback, which fetches descriptors + font
// files from a jsdelivr CDN *inside a web worker* (so a main-thread fetch
// override can't stop it, and pointing it at a bad URL just makes it retry
// the CDN). On an offline LAN that fetch never resolves and the <Text> hangs
// forever, blanking the whole XR scene. We avoid it entirely by never feeding
// <Text> a glyph we can't draw: see HudText.
const INTER_LATIN_RANGES: ReadonlyArray<readonly [number, number]> = [
  [0x0000, 0x00ff],
  [0x0131, 0x0131],
  [0x0152, 0x0153],
  [0x02bb, 0x02bc],
  [0x02c6, 0x02c6],
  [0x02da, 0x02da],
  [0x02dc, 0x02dc],
  [0x0304, 0x0304],
  [0x0308, 0x0308],
  [0x0329, 0x0329],
  [0x2000, 0x206f],
  [0x20ac, 0x20ac],
  [0x2122, 0x2122],
  [0x2191, 0x2191],
  [0x2193, 0x2193],
  [0x2212, 0x2212],
  [0x2215, 0x2215],
  [0xfeff, 0xfeff],
  [0xfffd, 0xfffd],
]

function interCovers(codePoint: number): boolean {
  for (const [lo, hi] of INTER_LATIN_RANGES) {
    if (codePoint >= lo && codePoint <= hi) return true
  }
  return false
}

// Replace any glyph the bundled font can't draw with U+FFFD ("□", itself in the
// latin subset) so unsupported text degrades to a visible placeholder instead
// of triggering the offline-hanging CDN fallback described above.
export function sanitizeHudText(text: string): string {
  let out = ""
  for (const ch of text) {
    out += interCovers(ch.codePointAt(0)!) ? ch : "�"
  }
  return out
}
