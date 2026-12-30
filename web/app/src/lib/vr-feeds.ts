/**
 * One camera's feed among the headset's negotiated tracks: its packed
 * side-by-side track (`{name}_sbs`, both eyes of a stereo camera, shown in
 * stereo), else its mono track (`{name}`, a mono camera or one eye of a
 * stereo one), else its left eye (`{name}_left`, from a robot that sends each
 * eye on its own track; shown mono, since a media layer can't span two
 * videos).
 */
export function cameraFeed<V>(
  videos: Record<string, V>,
  name: string
): { video: V | undefined; sbs: boolean } {
  const sbs = videos[`${name}_sbs`]
  if (sbs) return { video: sbs, sbs: true }
  return { video: videos[name] ?? videos[`${name}_left`], sbs: false }
}
