"""Real to sim: a MuJoCo twin of a work area, built from the robot's sensors.

The twin is the real place: every view's depth fused into one surface,
textured from the images, with the movable items separated from the fixed
map and the parts no camera saw inferred and flagged. The robot's chat agent
makes it (:mod:`almond_axol.agent.realsim_tools`): the deterministic stages
below are its tools, and it judges what things are, separates them, infers
what is missing and checks the result.

1. :mod:`.capture` looks at a region with the wrist cameras from several arm
   poses and with the head camera, through the agent's guarded moves, and
   keeps every view (:class:`~.model.Capture`). It runs the same on the robot
   and in the simulator (``almond_axol.simlab``).
2. :mod:`.register` makes the views agree with each other (pairwise ICP and a
   pose graph): the robot's camera poses are off by millimetres to
   centimetres, differently for each camera.
3. :mod:`.mesh` fuses the views into one coloured mesh (TSDF) and takes a
   first guess at what is map and what are items; :mod:`.twin` keeps the
   twin while it is made, with the segment operations; :mod:`.infer` adds
   what no view saw, flagged with a reason and a confidence.
4. :mod:`.build` textures each segment (:mod:`.texture`), splits it into
   convex pieces (CoACD), writes the MJCF, renders every captured pose and
   compares (PSNR, SSIM, depth). :mod:`.truth` compares a twin with a simlab
   scene's true surfaces (the simulator's proof).
5. :mod:`.randomize` keeps the ranges a twin is varied over for training.

:mod:`.reconstruct` finds the support planes and the pieces standing on them,
for the first guess. :mod:`.pipeline` runs the agent's loop from a shell, or
a plain build without it. Building a twin needs the ``realsim`` extra
(Open3D, CoACD, scikit-image).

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
