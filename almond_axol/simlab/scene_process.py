"""The robot's 3D scene worker on the simulator's clock (:mod:`.clock`).

It is ``scene/worker.SceneWorkerHandle`` with the same process behind it. Only
how that process starts differs: it reads the simulator's time, and keeps the
priority it was started with.
"""

from __future__ import annotations

from typing import Any

from ..scene.worker import SceneWorkerHandle


class SimSceneWorker(SceneWorkerHandle):
    """See the module docs. ``clock`` is the simulator's clock's name."""

    def __init__(self, clock: str, **kw: Any) -> None:
        super().__init__(**kw)
        self._clock_name = clock

    def _launch(self) -> None:
        import multiprocessing as mp  # noqa: PLC0415

        from ..scene import worker  # noqa: PLC0415
        from .clock import run_on  # noqa: PLC0415

        real, name = mp.get_context("spawn"), self._clock_name

        class Context:
            Pipe = staticmethod(real.Pipe)

            @staticmethod
            def Process(target: Any, args: Any, **kw: Any) -> Any:  # noqa: N802
                where = (name, target.__module__, target.__name__, args)
                return real.Process(target=run_on, args=where, **kw)

        class Package:
            def __getattr__(self, attribute: str) -> Any:
                return getattr(mp, attribute)

            @staticmethod
            def get_context(_kind: str) -> Any:
                return Context

        before, worker.mp = worker.mp, Package()  # type: ignore[assignment]
        try:
            super()._launch()
        finally:
            worker.mp = before
