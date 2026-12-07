"""Agent plugins: your own tools and cameras.

A plugin is a Python module with a ``register(api)`` function. The agent
loads plugins from two places:

- files in ``~/.almond/agent/plugins/*.py`` on the robot's computer;
- installed packages that declare an entry point in the
  ``almond_axol.agent_plugins`` group::

      [project.entry-points."almond_axol.agent_plugins"]
      my_sensor = "my_package.axol_plugin"

``api`` offers:

- ``api.tool(name, group=..., effect=...)``: the same decorator as the
  built-in tools (:meth:`~.tools.ToolRegistry.tool`); the handler takes
  ``(ctx, args)`` with ``args`` a pydantic model, and ``ctx.robot`` is the
  session's robot.
- ``api.camera(name, capture)``: a camera the agent can look through with
  ``camera_capture``; ``capture()`` returns a :class:`~.robot.CameraFrame`.

Example::

    from pydantic import BaseModel

    class Args(BaseModel):
        channel: int = 0

    def register(api):
        @api.tool("scale_weight", group="sensors", effect="read")
        def scale_weight(ctx, args: Args):
            '''Read the bench scale (grams).'''
            return {"grams": read_scale(args.channel)}
"""

from __future__ import annotations

import importlib.metadata
import importlib.util
import logging
import sys
from collections.abc import Callable, Iterable
from typing import Any

from .store import agent_dir
from .tools import MODES, Handler, Tool, ToolRegistry

_logger = logging.getLogger(__name__)

ENTRY_POINT_GROUP = "almond_axol.agent_plugins"
# Cameras added by plugins: name -> capture().
PLUGIN_CAMERAS: dict[str, Callable[[], Any]] = {}


class PluginApi:
    def __init__(self, registry: ToolRegistry, source: str) -> None:
        self._registry = registry
        self.source = source

    def tool(
        self,
        name: str,
        *,
        group: str = "plugins",
        effect: str = "read",
        modes: Iterable[str] = MODES,
        description: str | None = None,
        external: bool = False,
    ) -> Callable[[Handler], Handler]:
        return self._registry.tool(
            name,
            group=group,
            effect=effect,
            modes=modes,
            source=self.source,
            description=description,
            external=external,
        )

    def add_tool(self, tool: Tool) -> Tool:
        tool.source = self.source
        return self._registry.add(tool)

    def camera(self, name: str, capture: Callable[[], Any]) -> None:
        if name in PLUGIN_CAMERAS:
            raise ValueError(f"A camera named {name!r} is already registered.")
        PLUGIN_CAMERAS[name] = capture


def _local_modules(errors: list[dict[str, str]]) -> list[tuple[str, Any]]:
    """Import each plugin file. A file that fails to import goes in
    ``errors`` and the others still load."""
    folder = agent_dir("plugins")
    if not folder.is_dir():
        return []
    out = []
    for path in sorted(folder.glob("*.py")):
        if path.name.startswith("_"):
            continue
        name = f"axol_agent_plugin_{path.stem}"
        try:
            spec = importlib.util.spec_from_file_location(name, path)
            if spec is None or spec.loader is None:
                continue
            module = importlib.util.module_from_spec(spec)
            sys.modules[name] = module
            spec.loader.exec_module(module)
        except Exception as exc:  # noqa: BLE001 - any error in the plugin's own code
            sys.modules.pop(name, None)
            _logger.exception("agent: plugin %s did not import", path.name)
            errors.append(
                {
                    "source": f"plugin:{path.stem}",
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
            continue
        out.append((path.stem, module))
    return out


def load_plugins(registry: ToolRegistry) -> list[dict[str, str]]:
    """Load every plugin into ``registry``. Returns the failures, one per
    plugin, for the Agent page; a broken plugin never stops the others."""
    PLUGIN_CAMERAS.clear()
    errors: list[dict[str, str]] = []
    try:
        modules = _local_modules(errors)
    except OSError as exc:  # the plugins folder can't be read
        _logger.exception("agent: reading the plugins folder failed")
        errors.append(
            {"source": "plugins folder", "error": f"{type(exc).__name__}: {exc}"}
        )
        modules = []
    for name, module in modules:
        _register(registry, f"plugin:{name}", module, errors)
    try:
        entry_points = importlib.metadata.entry_points(group=ENTRY_POINT_GROUP)
    except Exception:  # noqa: BLE001
        entry_points = ()
    for ep in entry_points:
        try:
            module = ep.load()
        except Exception as exc:  # noqa: BLE001
            errors.append(
                {"source": f"plugin:{ep.name}", "error": f"{type(exc).__name__}: {exc}"}
            )
            continue
        _register(registry, f"plugin:{ep.name}", module, errors)
    return errors


def _register(
    registry: ToolRegistry, source: str, module: Any, errors: list[dict[str, str]]
) -> None:
    register = getattr(module, "register", None)
    if not callable(register):
        errors.append({"source": source, "error": "It has no register(api) function."})
        return
    try:
        register(PluginApi(registry, source))
    except Exception as exc:  # noqa: BLE001
        _logger.exception("agent: plugin %s failed", source)
        errors.append({"source": source, "error": f"{type(exc).__name__}: {exc}"})
