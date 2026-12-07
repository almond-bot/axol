"""The agent service inside ``axol serve``: settings, the API key, the
simulator, the real-robot binding, tools and chats.

One :class:`AgentManager` lives per server. Only one chat runs at a time
(they share the robot). The simulator starts on first use and keeps running
for the page's 3D view until it is reconfigured or the server stops.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from typing import Any

from pydantic import BaseModel, Field

from . import store
from .session import DEFAULT_MODEL, EFFORTS, KIND, MODELS, AgentSession, new_id
from .tools import ToolRegistry

_logger = logging.getLogger(__name__)

KEY_FILE = "api_key"
CONFIG = "config"


class SimConfig(BaseModel):
    model: str = Field(
        "mobile", description="Axol model: mobile (on Jelly), ox_cart, owl, standalone."
    )
    gripper: str = "parallel"
    jelly: str = "standard"
    world: str = "tabletop"


class AgentConfig(BaseModel):
    model: str = DEFAULT_MODEL
    effort: str = "high"
    sim: SimConfig = Field(default_factory=SimConfig)


class AgentManager:
    def __init__(
        self, services: dict[str, Any] | None = None, *, load_plugins: bool = True
    ) -> None:
        self.services: dict[str, Any] = dict(services or {})
        self._lock = threading.RLock()
        self._turn_lock = threading.Lock()
        self._sessions: dict[str, AgentSession] = {}
        self._sim: Any = None
        self._sim_error: str | None = None
        self._sim_starting = threading.Event()
        self._live: Any = None
        self._client: Any = None
        self._client_key: str | None = None
        self.config = self._load_config()
        self.registry = ToolRegistry()
        self.plugin_errors: list[dict[str, str]] = []
        self._load_plugins = load_plugins
        self._build_registry(load_plugins)

    # -- tools ---------------------------------------------------------------------

    def _build_registry(self, load_plugins: bool) -> None:
        from . import builtin

        builtin.register(self.registry)
        try:
            from .connectors import ConnectorHub

            hub = self.services.get("connectors") or ConnectorHub()
            self.services["connectors"] = hub
            hub.register_tools(self.registry)
        except Exception as exc:  # noqa: BLE001 - connectors are optional
            _logger.exception("agent: connectors failed to load")
            self.plugin_errors.append({"source": "connectors", "error": str(exc)})
        if load_plugins:
            from .plugins import load_plugins as _load

            self.plugin_errors.extend(_load(self.registry))

    def reload_tools(self) -> None:
        """Rebuild the tool list (after a connector or plugin changed). Running
        chats keep their list; new turns of idle chats pick up the new one."""
        with self._lock:
            registry = ToolRegistry()
            self.registry = registry
            self.plugin_errors = []
            self._build_registry(self._load_plugins)
            for session in self._sessions.values():
                if not session.running:
                    session.registry = registry
                    session._tool_defs = None  # noqa: SLF001

    # -- config and key ---------------------------------------------------------------

    def _load_config(self) -> AgentConfig:
        try:
            return AgentConfig.model_validate(store.read_json("", CONFIG))
        except (store.StoreError, ValueError):
            return AgentConfig()

    def save_config(self) -> None:
        store.ensure_dir("")
        store.write_json("", CONFIG, self.config.model_dump())

    def update_config(self, values: dict[str, Any]) -> AgentConfig:
        with self._lock:
            data = self.config.model_dump()
            sim_changed = False
            if "model" in values:
                if values["model"] not in MODELS:
                    raise ValueError(f"Model is one of {', '.join(MODELS)}.")
                data["model"] = values["model"]
            if "effort" in values:
                if values["effort"] not in EFFORTS:
                    raise ValueError(f"Effort is one of {', '.join(EFFORTS)}.")
                data["effort"] = values["effort"]
            if isinstance(values.get("sim"), dict):
                new_sim = {**data["sim"], **values["sim"]}
                SimConfig.model_validate(new_sim)
                sim_changed = new_sim != data["sim"]
                data["sim"] = new_sim
            self.config = AgentConfig.model_validate(data)
            self.save_config()
        if sim_changed:
            self.restart_sim()
        return self.config

    def key_status(self) -> dict[str, Any]:
        saved = self._saved_key()
        env = bool(
            os.environ.get("ANTHROPIC_API_KEY")
            or os.environ.get("ANTHROPIC_AUTH_TOKEN")
        )
        source = "saved" if saved else ("environment" if env else None)
        return {
            "saved": bool(saved),
            "environment": env,
            "source": source,
            "hint": f"...{saved[-4:]}" if saved else None,
        }

    def _saved_key(self) -> str | None:
        try:
            key = store.read_text("", KEY_FILE, "").strip()
        except store.StoreError:
            return None
        return key or None

    def set_key(self, key: str | None) -> dict[str, Any]:
        """Save (or with None, remove) the Claude API key. It is never sent back."""
        if key is None or not key.strip():
            store.delete("", KEY_FILE, "")
        else:
            key = key.strip()
            if len(key) < 20 or any(c.isspace() for c in key):
                raise ValueError("That doesn't look like a Claude API key.")
            store.ensure_dir("")
            store.write_text("", KEY_FILE, "", key)
        with self._lock:
            self._client = None
        return self.key_status()

    def client(self) -> Any:
        import anthropic

        key = self._saved_key()
        with self._lock:
            if self._client is None or self._client_key != key:
                self._client = (
                    anthropic.Anthropic(api_key=key) if key else anthropic.Anthropic()
                )
                self._client_key = key
            return self._client

    def test_key(self) -> dict[str, Any]:
        """A small call that proves the key works and the model is available."""
        import anthropic

        from .session import _api_error_text

        try:
            model = self.client().models.retrieve(self.config.model)
        except (anthropic.AnthropicError, TypeError, ValueError) as exc:
            return {"ok": False, "message": _api_error_text(exc)}
        return {
            "ok": True,
            "message": f"Connected. {getattr(model, 'display_name', model.id)} is available.",
        }

    # -- robots -----------------------------------------------------------------------

    def sim(self, *, start: bool = True) -> Any:
        """The simulator, started on first use."""
        from .sim import SimRobot

        with self._lock:
            sim = self._sim
            if sim is None and start:
                cfg = self.config.sim
                try:
                    sim = SimRobot(
                        cfg.world,
                        robot_model=cfg.model,
                        gripper=cfg.gripper,
                        jelly=cfg.jelly,
                    )
                except Exception as exc:
                    self._sim_error = str(exc)
                    raise
                self._sim = sim
                self._sim_starting.clear()
                starter = threading.Thread(
                    target=self._start_sim,
                    args=(sim,),
                    name="agent-sim-start",
                    daemon=True,
                )
                starter.start()
        if sim is None:
            return None
        if start and not self._sim_starting.wait(240.0):
            raise RuntimeError("The simulator is taking too long to start.")
        if self._sim_error and self._sim is sim:
            raise RuntimeError(f"The simulator failed to start: {self._sim_error}")
        return sim

    def _start_sim(self, sim: Any) -> None:
        try:
            sim.start()
            self._sim_error = None
        except Exception as exc:  # noqa: BLE001 - shown on the page
            _logger.exception("agent: simulator failed to start")
            self._sim_error = str(exc)
        finally:
            self._sim_starting.set()

    def sim_status(self) -> dict[str, Any]:
        sim = self._sim
        if sim is None:
            return {
                "running": False,
                "starting": False,
                "error": self._sim_error,
                "config": self.config.sim.model_dump(),
            }
        return {
            "running": self._sim_starting.is_set() and not self._sim_error,
            "starting": not self._sim_starting.is_set(),
            "error": self._sim_error,
            "config": self.config.sim.model_dump(),
            "info": sim.info()
            if self._sim_starting.is_set() and not self._sim_error
            else None,
        }

    def restart_sim(self) -> None:
        with self._lock:
            old, self._sim = self._sim, None
            self._sim_error = None
        if old is not None:
            old.cancel.set()
            old.close()

    def live(self) -> Any:
        from .live import LiveRobot

        with self._lock:
            if self._live is None:
                self._live = LiveRobot(
                    settings=self.services.get("settings"),
                    lidar_hub=self.services.get("lidar"),
                    control=self.services.get("robot_control"),
                    in_use=self._robot_in_use,
                )
            return self._live

    def robot_for(self, mode: str) -> Any:
        """The sim, or the real robot (it may not be running: a turn calls
        ``connect`` to start it)."""
        if mode == "sim":
            return self.sim()
        return self.live()

    def _robot_in_use(self) -> bool:
        with self._lock:
            return any(s.running and s.mode == "robot" for s in self._sessions.values())

    def release_robot_if_unused(self) -> None:
        """Stop the Teleop the agent started when no open chat is in Robot mode."""
        with self._lock:
            if any(s.mode == "robot" for s in self._sessions.values()):
                return
            live = self._live
        if live is not None:
            live.release()

    # -- sessions ---------------------------------------------------------------------

    def _make(self, session_id: str) -> AgentSession:
        return AgentSession(
            session_id,
            registry=self.registry,
            robots=self.robot_for,
            client=self.client,
            services=self.services,
            turn_lock=self._turn_lock,
            model=self.config.model,
            effort=self.config.effort,
        )

    def create(self, mode: str = "sim") -> AgentSession:
        session = self._make(new_id())
        session.configure(mode=mode)
        with self._lock:
            self._sessions[session.id] = session
        session.save()
        return session

    def get(self, session_id: str) -> AgentSession:
        store.check_name(session_id, "chat id")
        with self._lock:
            session = self._sessions.get(session_id)
            if session is not None:
                return session
            data = store.read_json(KIND, session_id)
            session = self._make(session_id)
            session.load_from(data)
            self._sessions[session_id] = session
            return session

    def list(self) -> list[dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for name in store.list_names(KIND, ".json"):
            with self._lock:
                live = self._sessions.get(name)
            if live is not None:
                out[name] = live.summary()
                continue
            try:
                data = store.read_json(KIND, name)
            except store.StoreError:
                continue
            out[name] = {
                "id": name,
                "title": data.get("title") or "Chat",
                "mode": data.get("mode") or "sim",
                "status": "idle",
                "created": data.get("created") or 0,
                "updated": data.get("updated") or 0,
                "turns": sum(
                    1 for i in data.get("items") or [] if i.get("kind") == "user"
                ),
            }
        return sorted(out.values(), key=lambda s: -float(s.get("updated") or 0))

    def delete(self, session_id: str) -> bool:
        store.check_name(session_id, "chat id")
        with self._lock:
            session = self._sessions.pop(session_id, None)
        if session is not None:
            session.deleted = True
            if session.running:
                session.stop()
        images = store.agent_dir("images")
        if images.is_dir():
            for path in images.glob(f"{session_id}-*.jpg"):
                try:
                    path.unlink()
                except OSError:
                    pass
        return store.delete(KIND, session_id, ".json")

    def running(self) -> AgentSession | None:
        with self._lock:
            for session in self._sessions.values():
                if session.running:
                    return session
        return None

    def stop_all(self) -> None:
        with self._lock:
            sessions = list(self._sessions.values())
        for session in sessions:
            if session.running:
                session.stop()

    def close(self) -> None:
        self.stop_all()
        with self._lock:
            sim, self._sim = self._sim, None
            live = self._live
        if sim is not None:
            sim.close()
        if live is not None:
            live.release()
        hub = self.services.get("connectors")
        if hub is not None:
            try:
                hub.close()
            except Exception:  # noqa: BLE001
                pass

    def image_path(self, name: str) -> Any:
        store.check_name(name, "image")
        path = store.agent_dir("images", f"{name}.jpg")
        return path if path.is_file() else None

    def status(self) -> dict[str, Any]:
        running = self.running()
        return {
            "config": self.config.model_dump(),
            "models": list(MODELS),
            "efforts": list(EFFORTS),
            "key": self.key_status(),
            "sim": self.sim_status(),
            "robot": self.live().status(),
            "running": running.id if running else None,
            "pluginErrors": self.plugin_errors,
            "time": time.time(),
        }
