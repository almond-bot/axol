"""A scene made from a scan of a real work area (``almond_axol.realsim``).

The robot stands where it stood for the scan, with its lift as it was, and
the twin's boards and objects stand round it. There is no task to check:
the scene is for trying a skill on the real place's layout.

Options: ``twin`` (the twin's name, kept under ``~/.almond/realsim/twins``,
or the path of its ``twin.json``) and ``variant`` (a number: the twin varied
by its randomization ranges with that seed; none when None).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..builder import Builder
from .base import Scene


def twin_path(name: str) -> Path:
    from ...realsim import root  # noqa: PLC0415

    p = Path(name)
    if p.suffix == ".json" and p.exists():
        return p
    return root() / "twins" / name / "twin.json"


class TwinScene(Scene):
    name = "twin"
    options = {"twin": None, "variant": None}

    def __init__(self, seed: int = 0, **options: Any) -> None:
        super().__init__(seed, **options)
        from ...realsim.model import Twin  # noqa: PLC0415

        if not self.chosen["twin"]:
            raise ValueError("twin needs the twin's name: --set twin=NAME.")
        path = twin_path(str(self.chosen["twin"]))
        if not path.exists():
            raise ValueError(f"There is no twin at {path}.")
        twin = Twin.load(path)
        variant = self.chosen["variant"]
        if variant is not None:
            from ...realsim import randomize  # noqa: PLC0415

            spec = randomize.Spec.load(path.parent)
            twin = randomize.sample_twin(twin, spec, int(variant))
        self.twin = twin
        if twin.lift is not None:
            self.lift = float(twin.lift)

    def build(self, b: Builder) -> None:
        from ...realsim.export import build_into  # noqa: PLC0415

        build_into(b, self.twin)
        self.task = (
            f"The twin of {self.twin.capture or self.twin.name}: "
            f"{len(self.twin.objects)} objects on {len(self.twin.planes)} surfaces."
        )

    def checks(self, world: Any) -> dict[str, bool]:
        return {"the twin loaded": True}
