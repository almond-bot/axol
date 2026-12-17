"""Real to sim: a MuJoCo twin of a work area, built from the robot's sensors.

The steps, each a module:

1. :mod:`.capture` looks at a region with the wrist cameras from several arm
   poses and with the head camera, through the agent's guarded moves, and
   keeps every view's image, depth, intrinsics and camera pose (a capture
   folder, :class:`~.model.Capture`). It runs the same on the robot and in the
   simulator (``almond_axol.simlab``), since both publish their cameras the
   same way.
2. :mod:`.reconstruct` fuses the views into points in the robot's base frame,
   finds the support planes (floor, shelf boards, table tops) and splits what
   stands on them into objects, each fitted with a box or a cylinder, or kept
   as a convex hull.
3. :mod:`.polish` snaps and cleans that draft (:class:`~.model.Twin`):
   planes level, objects standing on their supports, tiny pieces gone, mass
   and friction ranges from size and material, plus the edits an agent makes
   (:func:`.polish.edit`).
4. :mod:`.export` writes the twin as MJCF and as a simlab scene (``twin``),
   and :mod:`.validate` renders its depth from every captured camera pose and
   compares it with the captured depth (and, in the simulator, with where
   things really are). :func:`.pipeline.build` runs reconstruct, polish and
   validate until it passes or stops getting better.
5. :mod:`.randomize` keeps the ranges a twin is varied over for training
   (poses, masses, friction, lighting, depth noise, camera pose, latency,
   gains) and samples variants of it.

Everything is in the *base frame*: the floor under the robot's base where it
stood for the capture, ``+x`` ahead, ``+y`` to its left, metres. A simlab
scene puts the robot there, so the twin lines up with it.
"""

from __future__ import annotations

from pathlib import Path


def root() -> Path:
    """Where captures and twins are kept (``AXOL_REALSIM_DIR`` moves it)."""
    import os  # noqa: PLC0415

    base = os.environ.get("AXOL_REALSIM_DIR", "").strip()
    return Path(base) if base else Path.home() / ".almond" / "realsim"
