"""One simulator, kept running, with the chat agent's tools in front of it.

:class:`Simulator` builds the world, the cameras, the 3D scene, the session and
the agent's own ``AgentChat`` and ``RobotTools``, wired as ``serve/app.py``
wires them. :func:`serve` runs it behind a Unix socket: one JSON request a
line, one JSON answer back (:mod:`.cli` is the other end).

Time stands still between requests (:mod:`.clock`). After :data:`IDLE_S`
without one the physics and the cameras stop, and the next request starts them
where they were.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import logging
import os
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from .clock import wall

_logger = logging.getLogger(__name__)

IDLE_S = 2.0
READY_S = 150.0
FILL_S = 90.0


class Simulator:
    """Everything of one run (see the module docs). ``folder`` takes its
    images and transcript, and the robot's own files in ``folder/home``."""

    def __init__(self, scene: Any, config: Any, mistakes: Any, folder: Path) -> None:
        from ..agent.chat import AgentChat, server_tools  # noqa: PLC0415
        from ..agent.robot import RobotTools  # noqa: PLC0415
        from ..jog.planner import JogPlanner  # noqa: PLC0415
        from ..kinematics.arm_ik import ArmKinematics  # noqa: PLC0415
        from ..scene import feed  # noqa: PLC0415
        from ..serve.scene_link import SceneHub  # noqa: PLC0415
        from ..servo.runner import ServoRunner  # noqa: PLC0415
        from .cameras import CameraRig  # noqa: PLC0415
        from .clock import installed  # noqa: PLC0415
        from .nav import SimNav  # noqa: PLC0415
        from .scene_process import SimSceneWorker  # noqa: PLC0415
        from .segmenter import SimSegmenter, watch_cutouts  # noqa: PLC0415
        from .session import SimSession  # noqa: PLC0415
        from .world import World  # noqa: PLC0415

        self.folder = folder
        self.images = folder / "images"
        self.images.mkdir(parents=True, exist_ok=True)
        self.transcript = folder / "transcript.jsonl"
        self.scene = scene
        self.world = World(scene, config)
        self.rig = CameraRig(self.world)
        self._feed = feed
        feed.clear_history()
        feed.set_depth_sources(self, self.rig.specs())

        def planner() -> JogPlanner:
            return JogPlanner(
                ArmKinematics(
                    "mobile", gripper="parallel", jelly="v2",
                    wrist_camera="zed_x_nano", urdf=self.world.urdf,
                )
            )  # fmt: skip

        self.session = SimSession(self.world, planner, self.rig)
        clock = installed()
        assert clock is not None
        self.hub = SceneHub(
            lidar_present=lambda: True,
            # A picture may wait for its turn here longer than on the robot.
            worker_factory=lambda: SimSceneWorker(
                clock.name, lods=(0,), options={"stale_s": 2.0}
            ),
        )
        self.session.scene_at = self._scene_at
        self.nav = SimNav(self.session, getattr(scene, "waypoints", None))
        watch_cutouts()
        self.segmenter = SimSegmenter(
            self.world, self.rig.masks, mistakes, self.world.config.seed
        )
        self.servo = ServoRunner(
            self.hub, factory=lambda: self.segmenter, mode="thread", idle_s=1e6
        )
        self.robot = RobotTools(
            lambda: self.session, self.hub, has_lidar=lambda: True, servo=self.servo
        )
        self.chat = AgentChat(
            self.robot,
            nav_request=self.nav.request,
            nav_now=self.nav.now,
            nav_pose=self.nav.pose,
            map_snapshot=lambda: None,
            has_lidar=lambda: True,
            workdir=folder / "home" / ".almond" / "agent",
        )
        self.tools = {t.name: t for t in server_tools(self.chat)}
        self._viewer: Any = None
        self._used = wall()
        self._busy = 0
        self._calls = 0
        self._draw = ThreadPoolExecutor(1, thread_name_prefix="simlab-view")
        self._eye: Any = None

    # -- starting and stopping ------------------------------------------------------------

    async def start(self) -> None:
        self._viewer = self.hub.subscribe("panel", clouds=True)
        self.session.start()
        self.rig.block.running = True
        end = wall() + READY_S
        while True:
            self._fail_if_dead()
            why = await asyncio.to_thread(self._not_ready)
            if why is None:
                break
            if wall() > end:
                _logger.error("simlab: the scene's status: %s", self.hub.status())
                raise RuntimeError(f"The simulator didn't come up: {why}")
            await asyncio.sleep(0.1)
        await self._fill()
        # As in a reply: what uses the surveyed items watches the desk.
        self.chat._busy = True  # noqa: SLF001
        self._used = wall()

    async def _fill(self) -> None:
        """Wait until the 3D scene has filled in and the things lie still: a
        robot's scene has been running long before anyone asks it anything."""
        end, before = wall() + FILL_S, 0
        while wall() < end:
            until = self.world.time + 2.0
            while self.world.time < until and wall() < end:
                await asyncio.sleep(0.05)
                self._fail_if_dead()
            cells = int(self.hub.status().get("voxels") or 0)
            if before > 2000 and cells < 1.02 * before:
                return
            before = cells

    def _not_ready(self) -> str | None:
        from .cameras import CAMERAS  # noqa: PLC0415

        if not self.session.controller.planner_ready:
            return "the arm planner is still loading"
        for slot in CAMERAS:
            if self.hub.latest_cloud(slot) is None:
                return f"no new picture from the {slot} camera"
        return self.hub.planning_problem()

    def _fail_if_dead(self) -> None:
        if self.session.error is not None:
            raise RuntimeError(f"The physics stopped: {self.session.error!r}")
        if not self.rig.alive:
            raise RuntimeError("The camera renderer stopped. See server.log.")

    async def close(self) -> None:
        with contextlib.suppress(Exception):
            self.chat.sight.stop()
        self.session.resume()
        self.session.close()
        if self._viewer is not None:
            self.hub.unsubscribe(self._viewer)
        self._feed.clear(self)
        await asyncio.to_thread(self.hub.shutdown)
        self.servo.close()
        await asyncio.to_thread(self.rig.close)
        self._draw.shutdown(wait=False)

    # -- time ---------------------------------------------------------------------------------

    async def wake(self) -> None:
        """Let time run."""
        self._busy += 1
        self._fail_if_dead()
        if self.session.paused:
            self.session.resume()

    def _scene_at(self) -> float:
        """When the 3D scene's oldest newest picture was taken; now, until it
        has one of each camera."""
        from ..scene.clouds import cloud_time  # noqa: PLC0415
        from .cameras import CAMERAS  # noqa: PLC0415

        times = [
            cloud_time(c)
            for s in CAMERAS
            if (c := self.hub.latest_cloud(s)) is not None
        ]
        return min(times) if len(times) == len(CAMERAS) else self._feed.now()

    def rest(self) -> None:
        self._busy -= 1
        self._used = wall()

    async def sleep_when_idle(self) -> None:
        while True:
            await asyncio.sleep(0.3)
            if (
                not self._busy
                and not self.session.paused
                and wall() - self._used > IDLE_S
            ):
                await asyncio.to_thread(self.chat.sight.stop)
                if not self._busy:
                    self.session.pause()

    # -- requests -------------------------------------------------------------------------------

    async def handle(self, request: dict[str, Any]) -> dict[str, Any]:
        command = str(request.get("command"))
        work = getattr(self, f"_do_{command}", None)
        if work is None:
            return {"ok": False, "error": f"The simulator has no command {command!r}."}
        return await work(request)

    async def _do_tools(self, request: dict[str, Any]) -> dict[str, Any]:
        wanted = request.get("name")
        out = [
            {
                "name": t.name,
                "description": t.description,
                "schema": t.input_schema,
            }
            for t in self.tools.values()
            if wanted in (None, t.name)
        ]
        if not out:
            return self._no_tool(str(wanted))
        return {"ok": True, "tools": out}

    def _no_tool(self, name: str) -> dict[str, Any]:
        import difflib  # noqa: PLC0415

        close = difflib.get_close_matches(name, self.tools, 3, 0.4)
        hint = f" Did you mean {' or '.join(close)}?" if close else ""
        return {"ok": False, "error": f"There is no tool {name!r}.{hint}"}

    def _bad_arguments(self, tool: Any, args: Any) -> str | None:
        if not isinstance(args, dict):
            return 'The arguments must be a JSON object, such as \'{"camera": "overhead"}\'.'
        try:
            import jsonschema  # noqa: PLC0415
        except ImportError:
            return None
        checker = jsonschema.Draft202012Validator(tool.input_schema)
        problems = [
            ("" if not e.path else f"{'.'.join(map(str, e.path))}: ") + e.message
            for e in checker.iter_errors(args)
        ]
        return "; ".join(problems) or None

    async def _do_tool(self, request: dict[str, Any]) -> dict[str, Any]:
        name, args = str(request.get("name")), request.get("args") or {}
        tool = self.tools.get(name)
        if tool is None:
            return self._no_tool(name)
        problem = self._bad_arguments(tool, args)
        if problem:
            return {
                "ok": False,
                "error": f"{name}: {problem}",
                "schema": tool.input_schema,
            }
        await self.wake()
        self._calls += 1
        number = self._calls
        began, sim = wall(), self.world.time
        try:
            raw = await asyncio.wait_for(
                tool.handler(args), float(request.get("timeout") or 600.0)
            )
        except TimeoutError:
            await asyncio.to_thread(self.robot.interrupt)
            self.robot.resume()
            raw = {
                "content": [{"type": "text", "text": f"{name} took too long."}],
                "is_error": True,
            }
        except Exception as exc:  # noqa: BLE001 - the caller reads it
            _logger.exception("simlab: %s failed", name)
            raw = {
                "content": [{"type": "text", "text": f"{name} failed: {exc!r}"}],
                "is_error": True,
            }
        finally:
            self.rest()
        out: dict[str, Any] = {"ok": not raw.get("is_error", False), "tool": name}
        texts, images = [], []
        for k, part in enumerate(raw.get("content") or []):
            if part.get("type") == "text":
                texts.append(str(part["text"]))
            elif part.get("type") == "image":
                suffix = "png" if "png" in str(part.get("mimeType")) else "jpg"
                tail = f"-{k}" if k else ""
                path = self.images / f"{number:04d}-{name}{tail}.{suffix}"
                path.write_bytes(base64.b64decode(part["data"]))
                images.append(str(path))
        text = "\n".join(texts)
        try:
            out["result"] = json.loads(text)
        except ValueError:
            out["result"] = text
        if images:
            out["images"] = images
        out["seconds"] = round(wall() - began, 2)
        out["sim_seconds"] = round(self.world.time - sim, 2)
        if self.session.limp:
            out["arms_limp"] = (
                f"The arms went limp: {self.session.limp}. The tool go_to_rest "
                "takes them up again (or the command `operator hold`)."
            )
        with self.transcript.open("a") as f:
            f.write(json.dumps({"n": number, "time": time.time(), "args": args, **out}))
            f.write("\n")
        return out

    async def _do_wait(self, request: dict[str, Any]) -> dict[str, Any]:
        seconds = min(120.0, max(0.0, float(request.get("seconds") or 1.0)))
        await self.wake()
        try:
            end = self.world.time + seconds
            while self.world.time < end and self.session.error is None:
                await asyncio.sleep(0.02)
        finally:
            self.rest()
        self._fail_if_dead()
        return {"ok": True, "time": round(self.world.time, 2)}

    async def _do_status(self, request: dict[str, Any]) -> dict[str, Any]:  # noqa: ARG002
        return {
            "ok": self.session.error is None and self.rig.alive,
            "scene": self.scene.name,
            "seed": self.scene.seed,
            "options": self.scene.chosen,
            "task": self.scene.task,
            "folder": str(self.folder),
            "simulated_s": round(self.world.time, 2),
            "speed": round(self.session.speed, 2),
            "paused": self.session.paused,
            "calls": self._calls,
            "arms_limp": self.session.limp,
            "problem": None if self.session.error is None else repr(self.session.error),
        }

    async def _do_score(self, request: dict[str, Any]) -> dict[str, Any]:  # noqa: ARG002
        out = await asyncio.to_thread(self.scene.score, self.world)
        with self.world.lock:
            out["bumps"] = self._bumps()
        out["ok"] = True
        return out

    def _bumps(self) -> list[dict[str, Any]]:
        return [
            {
                "link": b.link,
                "hit": b.other,
                "force_n": round(b.force, 1),
                "from_s": round(b.first, 2),
                "to_s": round(b.last, 2),
            }
            for b in sorted(self.world.bumps.values(), key=lambda b: -b.force)[:20]
        ]

    async def _do_state(self, request: dict[str, Any]) -> dict[str, Any]:  # noqa: ARG002
        return await asyncio.to_thread(self._state)

    def _state(self) -> dict[str, Any]:
        """The truth, in the world's and the torso's frame."""
        w = self.world
        with w.lock:
            T = np.linalg.inv(w.pose("robot/root"))
            things = {}
            for name, thing in w.things.items():
                p = w.place_of(thing.body)
                torso = T[:3, :3] @ p + T[:3, 3]
                things[name] = {
                    "torso_cm": [round(float(v) * 100, 1) for v in torso],
                    "world_m": [round(float(v), 4) for v in p],
                }
                if w.touching(w.pads, self._geoms(thing.body)):
                    things[name]["touched_by_fingers"] = True
            arms = {}
            for side in ("left", "right"):
                tip = T[:3, :3] @ w.tip(side) + T[:3, 3]
                pads = w.pads & np.array([f"robot/{side}_" in n for n in w.geom_names])
                arms[side] = {
                    "fingertips_torso_cm": [round(float(v) * 100, 1) for v in tip],
                    "gap_cm": round(
                        200.0 * w.joint_value(f"{side}_finger_1_joint"), 2
                    ),
                    "push_on_fingers_n": [round(float(v), 1) for v in w.push(pads)],
                    "residuals_nm": [
                        round(float(v), 2) for v in self.session.backend.raw.get(
                            side, np.zeros(7))
                    ],
                }  # fmt: skip
            return {
                "ok": True,
                "note": "The truth, for debugging. The robot doesn't know it.",
                "things": things,
                "arms": arms,
                "base": [round(float(v), 3) for v in w.base],
                "lift": round(w.raised, 3),
                "contacts": int(w.data.ncon),
                "bumps": self._bumps(),
                **self.scene.truth(w),
            }

    def _geoms(self, body: str) -> np.ndarray:
        w = self.world
        if body.startswith("flex:"):
            return np.zeros(w.model.ngeom, bool)
        try:
            return w.geoms_under(body)
        except KeyError:
            mask = np.zeros(w.model.ngeom, bool)
            mask[w.geom(body)] = True
            return mask

    async def _do_view(self, request: dict[str, Any]) -> dict[str, Any]:
        loop = asyncio.get_running_loop()
        path = await loop.run_in_executor(self._draw, self._view, request)
        return {"ok": True, "images": [path]}

    def _view(self, request: dict[str, Any]) -> str:
        """The scene from outside, for debugging."""
        import cv2  # noqa: PLC0415

        from .world import load_snapshot  # noqa: PLC0415

        mj = self.world.mj
        if self._eye is None:
            self._eye = (
                mj.Renderer(self.world.model, height=600, width=900),
                mj.MjData(self.world.model),
            )
        renderer, data = self._eye
        load_snapshot(self.world.model, data, self.world.snapshot())
        mj.mj_kinematics(self.world.model, data)
        mj.mj_camlight(self.world.model, data)
        camera = mj.MjvCamera()
        camera.lookat[:] = request.get("at") or (0.5, 0.0, 0.8)
        camera.distance = float(request.get("distance") or 1.6)
        camera.azimuth = float(request.get("azimuth") or 215.0)
        camera.elevation = float(request.get("elevation") or -25.0)
        renderer.update_scene(data, camera=camera)
        rgb = renderer.render()
        self._views = getattr(self, "_views", 0) + 1
        path = self.images / f"view-{self._views:04d}.jpg"
        cv2.imwrite(str(path), np.ascontiguousarray(rgb[..., ::-1]))
        return str(path)

    async def _do_operator(self, request: dict[str, Any]) -> dict[str, Any]:
        """What a person at the robot could do."""
        action = request.get("action")
        if action == "hold":
            await asyncio.to_thread(self.session.take_up)
            return {"ok": True}
        if action == "grip-torque":
            self.world.set_grip_torque(min(5.0, max(0.1, float(request["value"]))))
            return {"ok": True, "grip_torque_nm": self.world.grip_torque}
        if action == "next":
            step = getattr(self.scene, "next_part", None)
            if step is None:
                return {
                    "ok": False,
                    "error": f"{self.scene.name} isn't a station: it has one go. Use reset.",
                }
            done = await asyncio.to_thread(
                self.session.on_loop, lambda: step(self.world)
            )
            return {"ok": True, "finished": done}
        if action == "park":
            mm = float(request.get("value") or 3.0)
            moved = await asyncio.to_thread(self.session.park_again, mm / 1000.0)
            return {"ok": True, "parked_off": moved}
        return {
            "ok": False,
            "error": "The operator can: next, park [mm], hold, grip-torque <Nm>.",
        }


async def serve(make: Any, folder: Path) -> None:
    """Build the simulator with ``make()`` and answer requests on
    ``folder/socket`` until told to stop."""
    socket = folder / "socket"
    ready = folder / "session.json"
    with contextlib.suppress(OSError):
        socket.unlink()

    def note(**fields: Any) -> None:
        tmp = ready.with_suffix(".tmp")
        tmp.write_text(json.dumps({"pid": os.getpid(), **fields}))
        tmp.replace(ready)

    note(state="starting")
    began = wall()
    sim: Simulator | None = None
    try:
        sim = make()
        await sim.start()
    except Exception as exc:
        note(state="failed", error=f"{type(exc).__name__}: {exc}")
        if sim is not None:
            with contextlib.suppress(Exception):
                await sim.close()
        raise
    stopped = asyncio.Event()
    one = asyncio.Lock()

    async def talk(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        answer: dict[str, Any]
        try:
            request = json.loads(await reader.readline())
            if request.get("command") == "stop":
                answer = {"ok": True}
                stopped.set()
            elif request.get("command") == "interrupt":
                await asyncio.to_thread(sim.robot.interrupt)
                sim.nav.request({"type": "nav-stop"})
                async with one:
                    sim.robot.resume()
                answer = {"ok": True}
            elif request.get("command") == "status":
                answer = await sim.handle(request)
            else:
                async with one:
                    answer = await sim.handle(request)
        except Exception as exc:  # noqa: BLE001 - the caller reads it
            _logger.exception("simlab: a request failed")
            answer = {
                "ok": False,
                "error": f"{type(exc).__name__}: {exc}",
                "trace": traceback.format_exc(limit=4),
            }
        with contextlib.suppress(ConnectionError):
            writer.write(json.dumps(answer, default=_plain).encode() + b"\n")
            await writer.drain()
        writer.close()

    server = await asyncio.start_unix_server(talk, path=str(socket), limit=2**24)
    idle = asyncio.create_task(sim.sleep_when_idle())
    note(state="ready", took_s=round(wall() - began, 1))
    try:
        await stopped.wait()
    finally:
        idle.cancel()
        server.close()
        note(state="stopped")
        await sim.close()
        with contextlib.suppress(OSError):
            socket.unlink()


def _plain(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    return str(value)
