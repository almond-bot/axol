from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from almond_axol.serve import app as app_module
from almond_axol.serve.commands import _format_value, build_argv, command_specs
from almond_axol.serve.introspect import build_argparse_schema, build_schema
from almond_axol.serve.settings import SettingsStore
from tests.safety_isolation import setUpModule, tearDownModule  # noqa: F401


@dataclass
class NestedConfig:
    enabled: bool = False
    gains: list[float] = field(default_factory=lambda: [1.0, 2.0])


@dataclass
class ExampleConfig:
    """Example config.

    Attributes:
        count: Number of attempts.
    """

    count: int = 2
    nested: NestedConfig = field(default_factory=NestedConfig)


def test_draccus_schema_preserves_types_defaults_and_help() -> None:
    schema = build_schema(ExampleConfig)
    count = next(node for node in schema.nodes if node["key"] == "count")
    nested = next(node for node in schema.nodes if node["key"] == "nested")

    assert count["type"] == "number"
    assert count["default"] == 2
    assert count["help"] == "Number of attempts."
    assert [child["key"] for child in nested["children"]] == [
        "nested.enabled",
        "nested.gains",
    ]
    assert nested["children"][1]["type"] == "vector"


def test_argparse_schema_understands_required_flags_and_switches() -> None:
    def add_parser(subparsers: argparse._SubParsersAction) -> None:  # type: ignore[type-arg]
        parser = subparsers.add_parser("demo")
        parser.add_argument("name")
        parser.add_argument("--count", type=int, default=3)
        parser.add_argument("--verbose", action="store_true")

    schema = build_argparse_schema(add_parser)
    fields = {node["key"]: node for node in schema.nodes}

    assert fields["name"]["required"] is True
    assert fields["count"]["type"] == "number"
    assert fields["verbose"]["type"] == "boolean"


def test_settings_store_persists_merges_and_validates(tmp_path: Path) -> None:
    path = tmp_path / "settings.json"
    store = SettingsStore(path)
    snapshot = store.update(
        values={"axol.has_gripper": False, "robot.left_channel": "can9"},
        cameras={"serials": {"overhead": "123"}},
    )
    assert snapshot["values"]["axol.has_gripper"] is False
    assert store.can_channels()[0] == "can9"
    assert store.has_gripper() is False
    assert SettingsStore(path).snapshot() == snapshot
    with pytest.raises(KeyError, match="unknown settings"):
        store.update(values={"does.not.exist": 1})


def test_command_catalog_and_argv_contracts() -> None:
    specs = command_specs()
    by_id = {spec["id"]: spec for spec in specs}
    assert {"teleop", "gravity-comp", "waypoints"} <= by_id.keys()
    assert by_id["teleop"]["simCapable"] is True
    assert by_id["teleop"]["isOperation"] is True

    argv = build_argv("teleop", {"sim": True, "arms": False})
    assert argv == ["--sim", "true", "--arms", "false"]
    # Keys the schema does not know are dropped, never forwarded.
    assert build_argv("teleop", {"not_a_field": "x"}) == []
    assert _format_value([1, 2]) == "[1, 2]"
    assert _format_value(True) == "true"
    assert _format_value("  ") is None
    assert _format_value(None) is None
    with pytest.raises(KeyError):
        build_argv("missing", {})


def test_fastapi_read_only_routes_without_hardware(tmp_path: Path) -> None:
    static = tmp_path / "dist"
    (static / "assets").mkdir(parents=True)
    (static / "index.html").write_text("<html>app</html>")
    (static / "assets" / "bundle.js").write_text("console.log('ok')")
    app = app_module.create_app(static_dir=static)
    routes = {route.path for route in app.routes}
    assert {"/api/info", "/api/commands", "/api/settings", "/api/op/start"} <= routes

    with TestClient(app) as client:
        command_response = client.get("/api/commands")
        assert command_response.status_code == 200
        assert any(item["id"] == "teleop" for item in command_response.json())
        settings_response = client.get("/api/settings")
        assert settings_response.status_code == 200
        assert settings_response.json()["robotModel"] in ("classic", "mobile")
        assert client.post("/api/op/start", json={"op": "missing"}).status_code == 400
        assert client.post("/api/run", json={"command": "missing"}).status_code == 400
        assert client.get("/api/sessions/missing/log").status_code == 404
        # A dev checkout is not updatable, with or without a channel switch;
        # an unknown channel never reaches the updater.
        for body in (None, {"channel": "main"}, {"channel": "branch", "branch": "x"}):
            refused = client.post("/api/update/start", json=body)
            assert refused.status_code == 409
            assert refused.json() == {"error": "not a release install"}
        assert (
            client.post("/api/update/start", json={"channel": "beta"}).status_code
            == 422
        )
        too_long = {"channel": "branch", "branch": "x" * 201}
        assert client.post("/api/update/start", json=too_long).status_code == 422
        assert client.get("/api/update/branches").status_code == 409
        assert (
            client.get("/assets/bundle.js")
            .headers["cache-control"]
            .startswith("public")
        )
        assert client.get("/some/client/route").text == "<html>app</html>"
        assert client.get("/api/not-real").status_code == 404


def test_the_agent_page_is_served_under_agent(tmp_path: Path) -> None:
    """The control panel owns /; the agent page (web/agent) is staged at agent/."""
    static = tmp_path / "dist"
    (static / "assets").mkdir(parents=True)
    (static / "agent" / "assets").mkdir(parents=True)
    (static / "index.html").write_text("<html>panel</html>")
    (static / "agent" / "index.html").write_text("<html>agent</html>")
    (static / "agent" / "assets" / "page.js").write_text("console.log('agent')")
    app = app_module.create_app(static_dir=static)

    with TestClient(app) as client:
        moved = client.get("/agent", follow_redirects=False)
        assert moved.status_code == 307
        assert moved.headers["location"] == "/agent/"
        assert client.get("/agent/").text == "<html>agent</html>"
        assert client.get("/agent/anything").text == "<html>agent</html>"
        asset = client.get("/agent/assets/page.js")
        assert asset.text == "console.log('agent')"
        assert asset.headers["cache-control"].startswith("public")
        assert client.get("/agent/index.html").headers["cache-control"] == "no-cache"
        # The control panel's own routes, including ones that start with
        # "agent" but aren't the agent page.
        assert client.get("/").text == "<html>panel</html>"
        assert client.get("/control/operations").text == "<html>panel</html>"
        assert client.get("/agents").text == "<html>panel</html>"


def _battery_threads() -> set[object]:
    import threading

    return {t for t in threading.enumerate() if t.name == "axol-battery-link"}


def test_battery_link_runs_only_while_the_app_is_served(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from almond_axol.robot.battery_packs import PackPairing

    monkeypatch.setattr(
        PackPairing, "default_path", staticmethod(lambda: tmp_path / "packs.json")
    )
    before = _battery_threads()
    app = app_module.create_app()
    # Building the app (as tests do) leaves no battery thread behind.
    assert _battery_threads() == before
    with TestClient(app) as client:
        started = _battery_threads() - before
        assert len(started) == 1
        assert client.get("/api/battery/status").json()["paired"] is False
    (thread,) = started
    thread.join(5.0)  # type: ignore[attr-defined]
    assert not thread.is_alive()  # type: ignore[attr-defined]
