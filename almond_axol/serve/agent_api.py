"""The Agent page's API: chats, approvals, the simulator, skills, worlds,
memory and connectors (``/api/agent/...``).

The :class:`~almond_axol.agent.manager.AgentManager` is built on the first
request, so a server that never opens the Agent page pays nothing for it.

Live updates:

- ``/api/agent/sessions/{id}/ws``: a chat's items as they stream (see
  :mod:`almond_axol.agent.session`). The first message is a ``snapshot``.
- ``/api/agent/sim/ws``: the simulator at 15 Hz for the 3D view, with the
  world layout whenever it changes.
"""

from __future__ import annotations

import asyncio
import logging
import threading
from typing import Any

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, Field

_logger = logging.getLogger(__name__)

SIM_RATE_HZ = 15.0


class _Holder:
    def __init__(self, services: dict[str, Any]) -> None:
        # The server adds services after the routes (the robot control);
        # the manager reads them when it is built.
        self.services = services
        self._lock = threading.Lock()
        self.manager: Any = None

    def get(self) -> Any:
        with self._lock:
            if self.manager is None:
                from ..agent.manager import AgentManager

                self.manager = AgentManager(self.services)
            return self.manager

    def close(self) -> None:
        with self._lock:
            manager, self.manager = self.manager, None
        if manager is not None:
            manager.close()


class ConfigBody(BaseModel):
    model: str | None = None
    effort: str | None = None
    sim: dict[str, Any] | None = None


class KeyBody(BaseModel):
    key: str | None = None


class NewSessionBody(BaseModel):
    mode: str = "sim"


class SessionPatch(BaseModel):
    mode: str | None = None
    model: str | None = None
    effort: str | None = None
    approvals: str | None = None
    title: str | None = None


class MessageBody(BaseModel):
    text: str = Field(max_length=20_000)


class ApprovalBody(BaseModel):
    toolId: str
    approved: bool
    note: str = ""
    always: bool = False


class SkillBody(BaseModel):
    code: str = Field(max_length=200_000)


class WorldBody(BaseModel):
    name: str


class MapBody(BaseModel):
    map: str
    cell: float = 0.1


def _error(exc: BaseException, status: int = 400) -> JSONResponse:
    # str(KeyError("x")) is "'x'": use the message itself.
    message = exc.args[0] if isinstance(exc, KeyError) and exc.args else exc
    text = str(message) or type(exc).__name__
    return JSONResponse({"error": text}, status_code=status)


def register_agent_routes(app: FastAPI, services: dict[str, Any]) -> _Holder:
    """Add the agent's routes. Returns the holder (close it on shutdown)."""
    from ..agent import store
    from ..agent.session import SessionBusy

    holder = _Holder(services)

    def mgr() -> Any:
        return holder.get()

    # -- status and settings ---------------------------------------------------------

    @app.get("/api/agent/status")
    async def agent_status() -> dict[str, Any]:
        return await asyncio.to_thread(lambda: mgr().status())

    @app.post("/api/agent/robot/off", response_model=None)
    async def agent_robot_off() -> Any:
        """Turn the real robot off: park the arms, motors off, cameras closed.

        Stops every chat's motion first.
        """
        manager = mgr()
        await asyncio.to_thread(manager.stop_all)
        try:
            return await asyncio.to_thread(manager.live().disable)
        except Exception as exc:  # noqa: BLE001 - shown to the operator
            return _error(exc, 409)

    @app.put("/api/agent/config", response_model=None)
    async def agent_config(body: ConfigBody) -> Any:
        values = body.model_dump(exclude_none=True)
        try:
            config = await asyncio.to_thread(mgr().update_config, values)
        except ValueError as exc:
            return _error(exc)
        return config.model_dump()

    @app.put("/api/agent/key", response_model=None)
    async def agent_key(body: KeyBody) -> Any:
        try:
            return await asyncio.to_thread(mgr().set_key, body.key)
        except (ValueError, store.StoreError) as exc:
            return _error(exc)

    @app.post("/api/agent/key/test")
    async def agent_key_test() -> dict[str, Any]:
        return await asyncio.to_thread(mgr().test_key)

    @app.post("/api/agent/stop")
    async def agent_stop_all() -> dict[str, Any]:
        """Stop every chat and every motion the agent started."""
        manager = mgr()
        await asyncio.to_thread(manager.stop_all)
        sim = manager.sim(start=False)
        if sim is not None:
            await asyncio.to_thread(sim.stop)
        return {"stopped": True}

    @app.get("/api/agent/tools")
    async def agent_tools() -> dict[str, Any]:
        manager = mgr()
        return {
            "tools": [t.info() for t in manager.registry.tools()],
            "pluginErrors": manager.plugin_errors,
        }

    # -- chats ---------------------------------------------------------------------

    @app.get("/api/agent/sessions")
    async def agent_sessions() -> list[dict[str, Any]]:
        return await asyncio.to_thread(lambda: mgr().list())

    @app.post("/api/agent/sessions", response_model=None)
    async def agent_new_session(body: NewSessionBody) -> Any:
        try:
            session = await asyncio.to_thread(mgr().create, body.mode)
        except ValueError as exc:
            return _error(exc)
        return session.state()

    async def _session(session_id: str) -> Any:
        return await asyncio.to_thread(mgr().get, session_id)

    @app.get("/api/agent/sessions/{session_id}", response_model=None)
    async def agent_session(session_id: str) -> Any:
        try:
            session = await _session(session_id)
        except store.StoreError as exc:
            return _error(exc, 404)
        return {"state": session.state(), "items": list(session.items)}

    def release_robot() -> None:
        """Turn the real robot off if no chat needs it.

        On a thread of its own: turning off parks the arms first.
        """
        threading.Thread(
            target=mgr().release_robot_if_unused, name="agent-release", daemon=True
        ).start()

    @app.patch("/api/agent/sessions/{session_id}", response_model=None)
    async def agent_session_patch(session_id: str, body: SessionPatch) -> Any:
        try:
            session = await _session(session_id)
            session.configure(**body.model_dump(exclude_none=True))
        except store.StoreError as exc:
            return _error(exc, 404)
        except (ValueError, SessionBusy) as exc:
            return _error(exc, 409)
        if body.mode == "sim":
            release_robot()
        return session.state()

    @app.delete("/api/agent/sessions/{session_id}", response_model=None)
    async def agent_session_delete(session_id: str) -> Any:
        try:
            removed = await asyncio.to_thread(mgr().delete, session_id)
        except store.StoreError as exc:
            return _error(exc, 404)
        release_robot()
        return {"deleted": removed}

    @app.post("/api/agent/sessions/{session_id}/messages", response_model=None)
    async def agent_send(session_id: str, body: MessageBody) -> Any:
        try:
            session = await _session(session_id)
            await asyncio.to_thread(session.send, body.text)
        except store.StoreError as exc:
            return _error(exc, 404)
        except (ValueError, SessionBusy) as exc:
            return _error(exc, 409)
        return session.state()

    @app.post("/api/agent/sessions/{session_id}/stop", response_model=None)
    async def agent_session_stop(session_id: str) -> Any:
        try:
            session = await _session(session_id)
        except store.StoreError as exc:
            return _error(exc, 404)
        await asyncio.to_thread(session.stop)
        return session.state()

    @app.post("/api/agent/sessions/{session_id}/approval", response_model=None)
    async def agent_approval(session_id: str, body: ApprovalBody) -> Any:
        try:
            session = await _session(session_id)
            session.answer(body.toolId, body.approved, body.note, body.always)
        except store.StoreError as exc:
            return _error(exc, 404)
        except ValueError as exc:
            return _error(exc, 409)
        return session.state()

    @app.websocket("/api/agent/sessions/{session_id}/ws")
    async def agent_session_ws(ws: WebSocket, session_id: str) -> None:
        await ws.accept()
        try:
            session = await _session(session_id)
        except store.StoreError as exc:
            await ws.send_json({"op": "error", "error": str(exc)})
            await ws.close()
            return
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()

        def listener(event: dict[str, Any]) -> None:
            loop.call_soon_threadsafe(queue.put_nowait, event)

        unsubscribe = session.subscribe(listener)
        try:
            await ws.send_json(
                {
                    "op": "snapshot",
                    "state": session.state(),
                    "items": list(session.items),
                }
            )

            async def pump() -> None:
                while True:
                    event = await queue.get()
                    await ws.send_json(event)

            async def drain() -> None:
                while True:
                    await ws.receive_text()

            done, pending = await asyncio.wait(
                {asyncio.create_task(pump()), asyncio.create_task(drain())},
                return_when=asyncio.FIRST_COMPLETED,
            )
            for task in pending:
                task.cancel()
            for task in done:
                exc = task.exception()
                if exc is not None and not isinstance(exc, WebSocketDisconnect):
                    _logger.debug("agent ws ended: %s", exc)
        except WebSocketDisconnect:
            pass
        finally:
            unsubscribe()

    @app.get("/api/agent/images/{name}", response_model=None)
    async def agent_image(name: str) -> Any:
        try:
            path = mgr().image_path(name)
        except store.StoreError as exc:
            return _error(exc, 404)
        if path is None:
            return _error(FileNotFoundError("No such image."), 404)
        data = await asyncio.to_thread(path.read_bytes)
        return Response(
            data, media_type="image/jpeg", headers={"Cache-Control": "max-age=86400"}
        )

    # -- the simulator ------------------------------------------------------------

    @app.post("/api/agent/sim/start", response_model=None)
    async def agent_sim_start() -> Any:
        try:
            await asyncio.to_thread(mgr().sim)
        except Exception as exc:  # noqa: BLE001 - shown to the operator
            return _error(exc, 500)
        return mgr().sim_status()

    @app.post("/api/agent/sim/world", response_model=None)
    async def agent_sim_world(body: WorldBody) -> Any:
        from ..agent.worlds import load_world

        try:
            spec = await asyncio.to_thread(load_world, body.name)
            sim = await asyncio.to_thread(mgr().sim)
            await asyncio.to_thread(sim.set_world, spec)
            manager = mgr()
            manager.config.sim.world = body.name
            await asyncio.to_thread(manager.save_config)
        except (store.StoreError, ValueError) as exc:
            return _error(exc, 404)
        except Exception as exc:  # noqa: BLE001
            return _error(exc, 500)
        return spec.summary()

    @app.post("/api/agent/sim/rest", response_model=None)
    async def agent_sim_rest() -> Any:
        sim = mgr().sim(start=False)
        if sim is None:
            return _error(RuntimeError("The simulator is not running."), 409)
        try:
            await asyncio.to_thread(sim.rest)
        except Exception as exc:  # noqa: BLE001
            return _error(exc, 409)
        return {"ok": True}

    @app.get("/api/agent/sim/camera/{camera}", response_model=None)
    async def agent_sim_camera(camera: str) -> Any:
        sim = mgr().sim(start=False)
        if sim is None:
            return _error(RuntimeError("The simulator is not running."), 409)
        try:
            frame = await asyncio.to_thread(sim.render_camera, camera)
        except Exception as exc:  # noqa: BLE001
            return _error(exc, 404)
        data = await asyncio.to_thread(frame.jpeg, 78, 640)
        return Response(
            data, media_type="image/jpeg", headers={"Cache-Control": "no-store"}
        )

    @app.websocket("/api/agent/sim/ws")
    async def agent_sim_ws(ws: WebSocket) -> None:
        await ws.accept()
        sent_version = -1
        try:
            while True:
                manager = mgr()
                sim = manager.sim(start=False)
                status = manager.sim_status()
                if sim is None or not status["running"]:
                    await ws.send_json({"type": "status", "status": status})
                    sent_version = -1
                    await asyncio.sleep(0.5)
                    continue
                version = sim.world_version
                snap = await asyncio.to_thread(
                    sim.snapshot, include_world=version != sent_version
                )
                sent_version = version
                await ws.send_json({"type": "snapshot", **snap})
                await asyncio.sleep(1.0 / SIM_RATE_HZ)
        except (WebSocketDisconnect, RuntimeError):
            pass

    # -- skills, worlds, maps, memory -------------------------------------------------------

    @app.get("/api/agent/skills")
    async def agent_skills() -> list[dict[str, Any]]:
        from ..agent import skills

        return await asyncio.to_thread(skills.list_skills)

    @app.get("/api/agent/skills/{name}", response_model=None)
    async def agent_skill(name: str) -> Any:
        from ..agent import skills

        try:
            code = await asyncio.to_thread(skills.read_skill, name)
        except store.StoreError as exc:
            return _error(exc, 404)
        return {"name": name, "code": code}

    @app.put("/api/agent/skills/{name}", response_model=None)
    async def agent_skill_save(name: str, body: SkillBody) -> Any:
        from ..agent import skills

        try:
            return await asyncio.to_thread(skills.save_skill, name, body.code)
        except (store.StoreError, skills.SkillError) as exc:
            return _error(exc)

    @app.delete("/api/agent/skills/{name}", response_model=None)
    async def agent_skill_delete(name: str) -> Any:
        from ..agent import skills

        try:
            return {"deleted": await asyncio.to_thread(skills.delete_skill, name)}
        except skills.SkillError as exc:
            return _error(exc)
        except store.StoreError as exc:
            return _error(exc, 404)

    @app.get("/api/agent/worlds")
    async def agent_worlds() -> list[dict[str, Any]]:
        from ..agent import worlds

        return await asyncio.to_thread(worlds.list_worlds)

    @app.delete("/api/agent/worlds/{name}", response_model=None)
    async def agent_world_delete(name: str) -> Any:
        from ..agent import worlds

        try:
            return {"deleted": await asyncio.to_thread(worlds.delete_world, name)}
        except store.StoreError as exc:
            return _error(exc)

    @app.post("/api/agent/worlds/from-map", response_model=None)
    async def agent_world_from_map(body: MapBody) -> Any:
        from ..agent import worlds

        def build() -> dict[str, Any]:
            spec = worlds.world_from_map(body.map, cell=body.cell)
            name = worlds.save_world(spec)
            return {"world": name, "blocks": len(spec.objects)}

        try:
            return await asyncio.to_thread(build)
        except (FileNotFoundError, OSError, ValueError) as exc:
            return _error(exc)

    @app.get("/api/agent/maps")
    async def agent_maps() -> dict[str, Any]:
        from ..nav.mapping import list_maps

        return {"maps": await asyncio.to_thread(list_maps)}

    @app.get("/api/agent/memory")
    async def agent_memory() -> list[dict[str, Any]]:
        from ..agent import memory

        return await asyncio.to_thread(memory.list_files)

    @app.get("/api/agent/memory/file", response_model=None)
    async def agent_memory_file(path: str) -> Any:
        from ..agent import memory

        try:
            return {
                "path": path,
                "text": await asyncio.to_thread(memory.read_file, path),
            }
        except (memory.MemoryError_, OSError) as exc:
            return _error(exc, 404)

    @app.delete("/api/agent/memory/file", response_model=None)
    async def agent_memory_delete(path: str) -> Any:
        from ..agent import memory

        try:
            await asyncio.to_thread(memory.delete_file, path)
        except (memory.MemoryError_, OSError) as exc:
            return _error(exc, 404)
        return {"deleted": True}

    # -- connectors -----------------------------------------------------------------------

    def _hub() -> Any:
        return mgr().services["connectors"]

    @app.get("/api/agent/connectors")
    async def agent_connectors() -> dict[str, Any]:
        return _hub().public()

    @app.put("/api/agent/connectors/{connector_id}", response_model=None)
    async def agent_connector_save(connector_id: str, body: dict[str, Any]) -> Any:
        try:
            result = await asyncio.to_thread(
                _hub().upsert, {**body, "id": connector_id}
            )
        except ValueError as exc:
            return _error(exc)
        await asyncio.to_thread(mgr().reload_tools)
        return result

    @app.delete("/api/agent/connectors/{connector_id}")
    async def agent_connector_delete(connector_id: str) -> dict[str, Any]:
        result = await asyncio.to_thread(_hub().remove, connector_id)
        await asyncio.to_thread(mgr().reload_tools)
        return result

    @app.post("/api/agent/connectors/{connector_id}/test", response_model=None)
    async def agent_connector_test(connector_id: str) -> Any:
        try:
            return await asyncio.to_thread(_hub().test, connector_id)
        except KeyError:
            return _error(KeyError("No such connector."), 404)

    @app.put("/api/agent/parcels/settings", response_model=None)
    async def agent_parcel_settings(body: dict[str, Any]) -> Any:
        try:
            return await asyncio.to_thread(_hub().set_parcels, body)
        except ValueError as exc:
            return _error(exc)

    @app.get("/api/agent/parcels")
    async def agent_parcels() -> list[dict[str, Any]]:
        return await asyncio.to_thread(_hub().parcels.list)

    @app.delete("/api/agent/parcels/{parcel_id}", response_model=None)
    async def agent_parcel_delete(parcel_id: str) -> Any:
        from ..agent.tools import ToolError

        try:
            await asyncio.to_thread(_hub().parcels.remove, parcel_id)
        except ToolError as exc:
            return _error(exc, 404)
        return {"deleted": True}

    return holder
