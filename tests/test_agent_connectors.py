"""Agent connectors: secrets, the parcel log, web services, MCP servers and
Bambu Lab printers, all against local stand-ins on 127.0.0.1."""

from __future__ import annotations

import datetime
import json
import os
import socket
import ssl
import struct
import sys
import tempfile
import threading
import unittest
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from almond_axol.agent import connectors as C
from almond_axol.agent.tools import ToolContext, ToolError, ToolRegistry


class _AlmondHomeCase(unittest.TestCase):
    """Point ``ALMOND_HOME`` at a fresh directory and keep requests to
    127.0.0.1 off any configured proxy."""

    def setUp(self) -> None:
        super().setUp()
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name)
        self._setenv("ALMOND_HOME", tmp.name)
        self._setenv("NO_PROXY", "127.0.0.1,localhost")
        self._setenv("no_proxy", "127.0.0.1,localhost")
        self.ctx = ToolContext(robot=None, mode="sim")

    def _setenv(self, key: str, value: str) -> None:
        old = os.environ.get(key)
        os.environ[key] = value

        def restore() -> None:
            if old is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = old

        self.addCleanup(restore)

    def hub(self) -> C.ConnectorHub:
        hub = C.ConnectorHub()
        self.addCleanup(hub.close)
        return hub

    def tools(self, hub: C.ConnectorHub) -> ToolRegistry:
        reg = ToolRegistry()
        hub.register_tools(reg)
        return reg


# -- pure helpers --------------------------------------------------------------------------


class HelpersTest(_AlmondHomeCase):
    def test_masking(self) -> None:
        self.assertEqual(C._mask_text(""), "")
        self.assertEqual(C._mask_text(None), "")
        self.assertEqual(C._mask_text("12345678"), C.MASK)
        self.assertEqual(C._mask_text("secret-token-1234"), C.MASK + "1234")
        self.assertEqual(
            C._mask({"A": "short", "B": "a-longer-secret"}),
            {"A": C.MASK, "B": C.MASK + "cret"},
        )

    def test_unmasking_keeps_stored_secrets(self) -> None:
        self.assertEqual(
            C._unmask(C.MASK + "1234", "old-secret-1234"), "old-secret-1234"
        )
        self.assertEqual(C._unmask("new-secret", "old-secret"), "new-secret")
        self.assertEqual(
            C._unmask(
                {"Auth": C.MASK + "1234", "X-New": "plain", "X-Gone": C.MASK},
                {"Auth": "Bearer abc1234"},
            ),
            {"Auth": "Bearer abc1234", "X-New": "plain", "X-Gone": ""},
        )
        self.assertEqual(C._unmask({"Auth": C.MASK}, None), {"Auth": ""})

    def test_detect_carrier(self) -> None:
        cases = {
            "1Z999AA10123456784": (
                "UPS",
                "https://www.ups.com/track?tracknum=1Z999AA10123456784",
            ),
            "1z 999 aa1-0123456784": (
                "UPS",
                "https://www.ups.com/track?tracknum=1Z999AA10123456784",
            ),
            "TBA123456789012": ("Amazon", None),
            "9400111899223456789012": (
                "USPS",
                "https://tools.usps.com/go/TrackConfirmAction?tLabels=9400111899223456789012",
            ),
            "ea123456789us": (
                "USPS",
                "https://tools.usps.com/go/TrackConfirmAction?tLabels=EA123456789US",
            ),
            "123456789012": (
                "FedEx",
                "https://www.fedex.com/fedextrack/?trknbr=123456789012",
            ),
            "123456789012345": (
                "FedEx",
                "https://www.fedex.com/fedextrack/?trknbr=123456789012345",
            ),
            "1234567890": (
                "DHL",
                "https://www.dhl.com/global-en/home/tracking/tracking-express.html?submit=1&tracking-id=1234567890",
            ),
            "JD014600006281230704": (
                "DHL",
                "https://www.dhl.com/global-en/home/tracking/tracking-express.html?submit=1&tracking-id=JD014600006281230704",
            ),
            "ABC123": (None, None),
            "": (None, None),
        }
        for number, expected in cases.items():
            with self.subTest(number=number):
                self.assertEqual(C.detect_carrier(number), expected)

    def test_below(self) -> None:
        base = "http://127.0.0.1:9/api"
        self.assertEqual(C._below(base, "v1/items"), "http://127.0.0.1:9/api/v1/items")
        self.assertEqual(
            C._below(base + "/", "/v1/items"), "http://127.0.0.1:9/api/v1/items"
        )
        self.assertEqual(C._below(base, ""), "http://127.0.0.1:9/api/")
        self.assertEqual(
            C._below(base, "//evil.example/x"), "http://127.0.0.1:9/api/evil.example/x"
        )
        for path in (
            "../secret",
            "v1/../../secret",
            "http://evil.example/api/x",
            "https://127.0.0.1:9/api/x",
        ):
            with (
                self.subTest(path=path),
                self.assertRaisesRegex(ToolError, "must stay below"),
            ):
                C._below(base, path)

    def test_below_refuses_a_sibling_path(self) -> None:
        # "/apix" is a sibling of "/api", not below it.
        with self.assertRaises(ToolError):
            C._below("http://127.0.0.1:9/api", "../apix/secret")

    def test_check_settings(self) -> None:
        good = [
            (
                "bambu",
                {"host": "10.0.0.5", "serial": "01S00A", "accessCode": "12345678"},
            ),
            ("http", {"baseUrl": "https://example.invalid/api"}),
            ("http", {"baseUrl": "http://127.0.0.1:8080"}),
            ("mcp", {"command": "npx"}),
            ("mcp", {"url": "http://127.0.0.1:9/mcp"}),
        ]
        for kind, settings in good:
            C._check_settings(C.ConnectorSpec(id="c", kind=kind, settings=settings))
        bad = [
            ("bambu", {"host": "10.0.0.5", "serial": "01S00A"}, "access code"),
            ("bambu", {"host": " ", "serial": "x", "accessCode": "y"}, "IP address"),
            ("http", {"baseUrl": "ftp://example.invalid"}, "base URL"),
            ("http", {}, "base URL"),
            ("mcp", {}, "command that starts the MCP server"),
        ]
        for kind, settings, message in bad:
            with (
                self.subTest(kind=kind, settings=settings),
                self.assertRaisesRegex(ValueError, message),
            ):
                C._check_settings(C.ConnectorSpec(id="c", kind=kind, settings=settings))

    def test_bambu_summary(self) -> None:
        report = {
            "gcode_state": "RUNNING",
            "subtask_name": "bracket_v2",
            "gcode_file": "/sdcard/bracket.gcode",
            "mc_percent": 42,
            "mc_remaining_time": 17,
            "layer_num": 30,
            "total_layer_num": 120,
            "nozzle_temper": 219.8,
            "bed_temper": 60.0,
            "print_error": 0,
            "lights_report": [{"node": "chamber_light", "mode": "on"}, "junk"],
        }
        self.assertEqual(
            C.bambu_summary(report),
            {
                "state": "running",
                "job": "bracket_v2",
                "progressPercent": 42,
                "minutesLeft": 17,
                "layer": [30, 120],
                "nozzleC": 219.8,
                "bedC": 60.0,
                "lights": {"chamber_light": "on"},
            },
        )
        done = C.bambu_summary(
            {"gcode_state": "FINISH", "gcode_file": "a.gcode", "print_error": 50348044}
        )
        self.assertEqual(done["state"], "finish")
        self.assertEqual(done["job"], "a.gcode")
        self.assertEqual(done["errorCode"], 50348044)
        self.assertIn("ready to collect", done["note"])
        self.assertEqual(C.bambu_summary({})["state"], "unknown")

    def test_mqtt_framing(self) -> None:
        for length, header in (
            (0, b"\x30\x00"),
            (127, b"\x30\x7f"),
            (128, b"\x30\x80\x01"),
            (16384, b"\x30\x80\x80\x01"),
        ):
            with self.subTest(length=length):
                body = bytes(range(256)) * (length // 256) + bytes(length % 256)
                packet = C._mqtt_packet(0x30, body)
                self.assertEqual(packet[: len(header)], header)
                self.assertEqual(C._mqtt_read(_TrickleSocket(packet)), (0x30, body))
        with self.assertRaisesRegex(C.BambuError, "closed the connection"):
            C._mqtt_read(_TrickleSocket(b"\x30\x05ab"))


class _TrickleSocket:
    """Hands out its bytes a few at a time, like a slow TLS socket."""

    def __init__(self, data: bytes) -> None:
        self._data = data

    def recv(self, n: int) -> bytes:
        chunk, self._data = self._data[: min(n, 3)], self._data[min(n, 3) :]
        return chunk


# -- configuration -------------------------------------------------------------------------


class HubConfigTest(_AlmondHomeCase):
    HTTP = {
        "id": "orders",
        "kind": "http",
        "name": "Orders",
        "settings": {
            "baseUrl": "https://example.invalid/api",
            "headers": {"Authorization": "Bearer secret-token-1234"},
        },
    }

    def stored(self) -> dict[str, Any]:
        return json.loads((self.home / "agent" / "connectors.json").read_text())

    def test_secrets_are_saved_but_masked(self) -> None:
        hub = self.hub()
        public = hub.upsert(self.HTTP)
        self.assertEqual(
            public["connectors"][0]["settings"]["headers"],
            {"Authorization": C.MASK + "1234"},
        )
        self.assertEqual(
            public["connectors"][0]["settings"]["baseUrl"],
            "https://example.invalid/api",
        )
        self.assertEqual(
            self.stored()["connectors"][0]["settings"]["headers"],
            {"Authorization": "Bearer secret-token-1234"},
        )
        path = self.home / "agent" / "connectors.json"
        self.assertEqual(path.stat().st_mode & 0o777, 0o600)

        # The page sends the masked value back: the secret stays.
        edited = json.loads(json.dumps(public["connectors"][0]))
        edited["name"] = "Order desk"
        edited["settings"]["headers"]["X-Extra"] = "new"
        hub.upsert(edited)
        saved = self.stored()["connectors"][0]
        self.assertEqual(saved["name"], "Order desk")
        self.assertEqual(
            saved["settings"]["headers"],
            {"Authorization": "Bearer secret-token-1234", "X-Extra": "new"},
        )

        # A new value replaces it.
        edited["settings"]["headers"] = {"Authorization": "Bearer other"}
        hub.upsert(edited)
        self.assertEqual(
            self.stored()["connectors"][0]["settings"]["headers"],
            {"Authorization": "Bearer other"},
        )

        # A fresh hub reads the file.
        again = C.ConnectorHub()
        self.assertEqual(again.spec("orders", "http").name, "Order desk")
        self.assertEqual(
            again.public()["connectors"][0]["settings"]["headers"],
            {"Authorization": C.MASK + "ther"},
        )

        hub.remove("orders")
        self.assertEqual(self.stored()["connectors"], [])

    def test_bambu_access_code_and_parcel_headers_are_masked(self) -> None:
        hub = self.hub()
        hub.upsert(
            {
                "id": "x1c",
                "kind": "bambu",
                "settings": {
                    "host": "127.0.0.1",
                    "serial": "01S",
                    "accessCode": "87654321",
                },
            }
        )
        hub.set_parcels(
            {
                "providerUrl": "https://track.invalid/{tracking}",
                "providerHeaders": {"Key": "provider-key-9876"},
            }
        )
        public = hub.public()
        self.assertEqual(public["connectors"][0]["settings"]["accessCode"], C.MASK)
        self.assertEqual(public["connectors"][0]["settings"]["serial"], "01S")
        self.assertEqual(
            public["parcels"],
            {
                "providerUrl": "https://track.invalid/{tracking}",
                "providerHeaders": {"Key": C.MASK + "9876"},
            },
        )
        hub.set_parcels(public["parcels"])
        self.assertEqual(
            self.stored()["parcels"]["providerHeaders"], {"Key": "provider-key-9876"}
        )
        self.assertEqual(
            self.stored()["connectors"][0]["settings"]["accessCode"], "87654321"
        )

    def test_upsert_validates(self) -> None:
        hub = self.hub()
        for bad_id in ("Orders", "1orders", "has-dash", "a" * 25):
            with (
                self.subTest(id=bad_id),
                self.assertRaisesRegex(ValueError, "lowercase letters"),
            ):
                hub.upsert({**self.HTTP, "id": bad_id})
        with self.assertRaises(ValueError):
            hub.upsert({**self.HTTP, "kind": "ftp"})
        with self.assertRaisesRegex(ValueError, "base URL"):
            hub.upsert({**self.HTTP, "settings": {"baseUrl": "example.invalid"}})
        self.assertEqual(hub.public()["connectors"], [])
        self.assertFalse((self.home / "agent" / "connectors.json").exists())

    def test_failed_edit_keeps_the_connector(self) -> None:
        # An invalid edit is refused and the saved connector stays.
        hub = self.hub()
        hub.upsert(self.HTTP)
        with self.assertRaises(ValueError):
            hub.upsert({**self.HTTP, "settings": {"baseUrl": "ftp://example.invalid"}})
        self.assertEqual([c["id"] for c in hub.public()["connectors"]], ["orders"])

    def test_spec_and_tool_sets(self) -> None:
        hub = self.hub()
        hub.upsert(self.HTTP)
        hub.upsert(
            {
                "id": "x1c",
                "kind": "bambu",
                "enabled": False,
                "settings": {"host": "h", "serial": "s", "accessCode": "a"},
            }
        )
        with self.assertRaisesRegex(ToolError, "turned off"):
            hub.spec("x1c")
        with self.assertRaisesRegex(
            ToolError, r"No connector named 'nope' \(connected: orders\)"
        ):
            hub.spec("nope", "http")
        with self.assertRaisesRegex(
            ToolError, r"No connector named 'orders' \(connected: x1c\)"
        ):
            hub.spec("orders", "bambu")
        with self.assertRaisesRegex(ToolError, r"connected: none"):
            hub.spec("orders", "mcp")

        reg = self.tools(hub)
        names = [t.name for t in reg.tools()]
        self.assertEqual(
            names,
            [
                "parcel_list",
                "parcel_add",
                "parcel_update",
                "parcel_track",
                "web_get",
                "web_send",
            ],
        )
        self.assertIn("orders: Orders", reg.get("web_get").description)
        for tool in reg.tools():
            with self.subTest(tool=tool.name):
                outside = tool.name in ("parcel_track", "web_get", "web_send")
                self.assertEqual(tool.external, outside)
                self.assertIn(tool.group, ("connectors", "parcels"))
        self.assertTrue(reg.get("web_send").needs_approval("sim"))
        self.assertFalse(reg.get("web_get").needs_approval("sim"))
        self.assertFalse(reg.get("parcel_add").needs_approval("robot"))


# -- parcels -------------------------------------------------------------------------------


class ParcelsTest(_AlmondHomeCase):
    def test_log(self) -> None:
        hub = self.hub()
        reg = self.tools(hub)
        self.assertEqual(
            reg.run("parcel_list", {}, self.ctx).summary(), "The parcel log is empty."
        )

        out = reg.run(
            "parcel_add",
            {
                "tracking": "1z 999 aa1 0123456784",
                "description": "Bolts",
                "location": "dock",
            },
            self.ctx,
        )
        self.assertFalse(out.is_error, out.summary())
        parcel = out.data
        self.assertEqual(parcel["tracking"], "1Z999AA10123456784")
        self.assertEqual(parcel["carrier"], "UPS")
        self.assertEqual(
            parcel["trackingUrl"],
            "https://www.ups.com/track?tracknum=1Z999AA10123456784",
        )
        self.assertEqual((parcel["status"], parcel["location"]), ("arrived", "dock"))
        self.assertTrue(parcel["id"].startswith("p"))

        out = reg.run("parcel_add", {"tracking": "1Z999AA10123456784"}, self.ctx)
        self.assertTrue(out.is_error)
        self.assertIn(f"already in the log (id {parcel['id']})", out.summary())
        self.assertTrue(reg.run("parcel_add", {"tracking": "   "}, self.ctx).is_error)
        self.assertTrue(
            reg.run(
                "parcel_add", {"tracking": "X", "status": "lost"}, self.ctx
            ).is_error
        )

        other = reg.run(
            "parcel_add",
            {"tracking": "local-42", "carrier": "Courier", "status": "expected"},
            self.ctx,
        ).data
        self.assertEqual(
            (other["tracking"], other["carrier"], other["trackingUrl"]),
            ("LOCAL-42", "Courier", None),
        )

        out = reg.run(
            "parcel_update",
            {
                "parcel": "1z999aa1 0123456784",
                "status": "stored",
                "location": "shelf B, top",
                "note": "Heavy",
            },
            self.ctx,
        )
        self.assertFalse(out.is_error, out.summary())
        self.assertEqual(
            [h["status"] for h in out.data["history"]], ["arrived", "stored"]
        )
        self.assertEqual(out.data["note"], "Heavy")

        stored = reg.run("parcel_list", {"status": "stored"}, self.ctx).data
        self.assertEqual([p["id"] for p in stored], [parcel["id"]])
        self.assertEqual(stored[0]["location"], "shelf B, top")
        self.assertEqual(len(reg.run("parcel_list", {}, self.ctx).data), 2)
        self.assertTrue(reg.run("parcel_update", {"parcel": "nope"}, self.ctx).is_error)

        saved = json.loads((self.home / "agent" / "parcels.json").read_text())
        self.assertEqual(len(saved["parcels"]), 2)
        hub.parcels.remove(other["id"])
        self.assertEqual([p["id"] for p in C.ParcelLog().list()], [parcel["id"]])
        with self.assertRaisesRegex(ToolError, "No parcel"):
            hub.parcels.get(other["id"])

    def test_track_without_a_service(self) -> None:
        reg = self.tools(self.hub())
        out = reg.run("parcel_track", {"parcel": "1234567890"}, self.ctx)
        self.assertFalse(out.is_error, out.summary())
        self.assertEqual(out.data["carrier"], "DHL")
        self.assertIn("tracking-id=1234567890", out.data["trackingUrl"])
        self.assertIn("No tracking service is connected", out.data["note"])


# -- web services (a local HTTP server) -------------------------------------------------------


class _Handler(BaseHTTPRequestHandler):
    server: _Server

    def log_message(self, *_args: Any) -> None:
        return None

    def _reply(
        self,
        status: int,
        body: Any,
        kind: str = "application/json",
        headers: dict[str, str] | None = None,
    ) -> None:
        data = (
            body
            if isinstance(body, bytes)
            else (json.dumps(body) if kind == "application/json" else body).encode()
        )
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(data)))
        for key, value in (headers or {}).items():
            self.send_header(key, value)
        self.end_headers()
        self.wfile.write(data)

    def _record(self) -> Any:
        length = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(length)) if length else None
        self.server.requests.append(
            {
                "method": self.command,
                "path": self.path,
                "headers": dict(self.headers.items()),
                "body": body,
            }
        )
        return body

    def do_GET(self) -> None:  # noqa: N802
        self._record()
        path = urllib.parse.urlsplit(self.path).path
        if path == "/api/items":
            self._reply(200, {"items": [1, 2]})
        elif path == "/api/big":
            self._reply(200, "x" * (C.MAX_BODY_CHARS + 10), "text/plain")
        elif path.startswith("/track/"):
            self._reply(
                200, {"status": "in transit", "tracking": path.rsplit("/", 1)[-1]}
            )
        elif path == "/api":
            self._reply(200, "ok", "text/plain")
        else:
            self._reply(404, "not here", "text/plain")

    def do_POST(self) -> None:  # noqa: N802
        body = self._record()
        if self.path.startswith("/mcp"):
            self._mcp(body)
        elif self.path.startswith("/api/"):
            self._reply(201, {"received": body})
        else:
            self._reply(404, "not here", "text/plain")

    def do_DELETE(self) -> None:  # noqa: N802
        self._record()
        self._reply(204, b"", "text/plain")

    def _mcp(self, msg: dict[str, Any]) -> None:
        if "id" not in msg:
            self._reply(202, b"", "text/plain")
            return
        method = msg["method"]
        if method == "initialize":
            result = {
                "protocolVersion": msg["params"]["protocolVersion"],
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "web", "version": "1"},
            }
            self._reply(
                200,
                {"jsonrpc": "2.0", "id": msg["id"], "result": result},
                headers={"Mcp-Session-Id": "sess-1"},
            )
            return
        if self.headers.get("Mcp-Session-Id") != "sess-1":
            self._reply(400, {"error": "no session"})
            return
        if method == "tools/list":
            tools = [
                {
                    "name": "lookup",
                    "description": "Look up a part.",
                    "inputSchema": {
                        "type": "object",
                        "properties": {"part": {"type": "string"}},
                    },
                }
            ]
            self._reply(
                200, {"jsonrpc": "2.0", "id": msg["id"], "result": {"tools": tools}}
            )
        else:
            # Answer as an event stream, with an unrelated event first.
            part = msg["params"]["arguments"].get("part")
            events = [
                {"jsonrpc": "2.0", "method": "notifications/progress", "params": {}},
                {
                    "jsonrpc": "2.0",
                    "id": msg["id"],
                    "result": {
                        "content": [{"type": "text", "text": f"{part}: 12 in stock"}]
                    },
                },
            ]
            stream = "".join(
                f"event: message\ndata: {json.dumps(e)}\n\n" for e in events
            )
            self._reply(200, stream, "text/event-stream")


class _Server(ThreadingHTTPServer):
    daemon_threads = True
    requests: list[dict[str, Any]]


class WebServiceTest(_AlmondHomeCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.server = _Server(("127.0.0.1", 0), _Handler)
        cls.server.requests = []
        cls.base = f"http://127.0.0.1:{cls.server.server_address[1]}"
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(5)

    def setUp(self) -> None:
        super().setUp()
        self.server.requests.clear()
        self.hub_ = self.hub()
        self.hub_.upsert(
            {
                "id": "shop",
                "kind": "http",
                "name": "Shop",
                "settings": {
                    "baseUrl": self.base + "/api",
                    "headers": {"Authorization": "Bearer shop-secret"},
                    "description": "Parts shop",
                },
            }
        )
        self.reg = self.tools(self.hub_)

    def test_get_with_secret_headers(self) -> None:
        out = self.reg.run(
            "web_get",
            {"service": "shop", "path": "/items", "query": {"q": "m3 bolt"}},
            self.ctx,
        )
        self.assertFalse(out.is_error, out.summary())
        self.assertEqual(out.summary(), 'HTTP 200\n{\n "items": [\n  1,\n  2\n ]\n}')
        self.assertEqual(out.data, {"status": 200})
        (req,) = self.server.requests
        self.assertEqual((req["method"], req["path"]), ("GET", "/api/items?q=m3+bolt"))
        self.assertEqual(req["headers"]["Authorization"], "Bearer shop-secret")
        self.assertEqual(req["headers"]["User-Agent"], "almond-axol-agent")
        self.assertIn("shop: Parts shop", self.reg.get("web_get").description)

    def test_errors_and_limits(self) -> None:
        out = self.reg.run("web_get", {"service": "shop", "path": "missing"}, self.ctx)
        self.assertTrue(out.is_error)
        self.assertEqual(out.summary(), "HTTP 404\nnot here")
        out = self.reg.run("web_get", {"service": "shop", "path": "big"}, self.ctx)
        self.assertTrue(out.summary().endswith("\n... (cut)"))
        self.assertEqual(
            len(out.summary()),
            len("HTTP 200\n") + C.MAX_BODY_CHARS + len("\n... (cut)"),
        )

        before = len(self.server.requests)
        out = self.reg.run(
            "web_get", {"service": "shop", "path": "../track/x"}, self.ctx
        )
        self.assertEqual(
            (out.is_error, out.summary()),
            (True, f"Requests must stay below {self.base}/api."),
        )
        out = self.reg.run("web_get", {"service": "nope"}, self.ctx)
        self.assertIn("No connector named 'nope'", out.summary())
        self.assertEqual(len(self.server.requests), before)

    def test_send(self) -> None:
        out = self.reg.run(
            "web_send",
            {
                "service": "shop",
                "method": "POST",
                "path": "orders",
                "body": {"part": "m3", "qty": 2},
            },
            self.ctx,
        )
        self.assertFalse(out.is_error, out.summary())
        self.assertEqual(out.data, {"status": 201})
        req = self.server.requests[-1]
        self.assertEqual(
            (req["method"], req["path"], req["body"]),
            ("POST", "/api/orders", {"part": "m3", "qty": 2}),
        )
        self.assertEqual(req["headers"]["Content-Type"], "application/json")

        out = self.reg.run(
            "web_send",
            {"service": "shop", "method": "DELETE", "path": "orders/1"},
            self.ctx,
        )
        self.assertEqual((out.is_error, out.data), (False, {"status": 204}))
        out = self.reg.run("web_send", {"service": "shop", "path": "items"}, self.ctx)
        self.assertEqual((out.is_error, out.summary()), (True, "Use web_get to read."))

    def test_connection_test_and_unreachable_service(self) -> None:
        self.assertEqual(
            self.hub_.test("shop")["message"], "Connected. The service answered 200."
        )
        self.assertTrue(self.hub_.status["shop"]["ok"])
        port = _closed_port()
        self.hub_.upsert(
            {
                "id": "dead",
                "kind": "http",
                "settings": {"baseUrl": f"http://127.0.0.1:{port}"},
            }
        )
        result = self.hub_.test("dead")
        self.assertFalse(result["ok"])
        self.assertIn(f"Could not reach 127.0.0.1:{port}", result["message"])
        with self.assertRaises(KeyError):
            self.hub_.test("ghost")

    def test_parcel_tracking_service(self) -> None:
        self.hub_.set_parcels(
            {
                "providerUrl": self.base + "/track/{tracking}?carrier={carrier}",
                "providerHeaders": {"X-Key": "track-secret"},
            }
        )
        reg = self.tools(self.hub_)
        reg.run("parcel_add", {"tracking": "1Z999AA10123456784"}, self.ctx)
        out = reg.run("parcel_track", {"parcel": "1Z999AA10123456784"}, self.ctx)
        self.assertFalse(out.is_error, out.summary())
        self.assertEqual(
            out.data["service"],
            {"status": "in transit", "tracking": "1Z999AA10123456784"},
        )
        self.assertEqual(out.data["serviceStatus"], 200)
        req = self.server.requests[-1]
        self.assertEqual(req["path"], "/track/1Z999AA10123456784?carrier=ups")
        self.assertEqual(req["headers"]["X-Key"], "track-secret")

    def test_mcp_over_http(self) -> None:
        client = C.McpClient(
            {
                "url": self.base + "/mcp",
                "headers": {"Authorization": "Bearer mcp-secret"},
            }
        )
        self.assertEqual(client.transport, "http")
        client.start()
        self.assertEqual([t["name"] for t in client.list_tools()], ["lookup"])
        result = client.call_tool("lookup", {"part": "m3"})
        self.assertEqual(result["content"][0]["text"], "m3: 12 in stock")
        methods = [r["body"]["method"] for r in self.server.requests]
        self.assertEqual(
            methods,
            ["initialize", "notifications/initialized", "tools/list", "tools/call"],
        )
        self.assertTrue(
            all(
                r["headers"]["Authorization"] == "Bearer mcp-secret"
                for r in self.server.requests
            )
        )
        self.assertNotIn("Mcp-Session-Id", self.server.requests[0]["headers"])
        self.assertEqual(
            self.server.requests[-1]["headers"]["Mcp-Session-Id"], "sess-1"
        )

        with self.assertRaisesRegex(C.McpError, "answered 404"):
            C.McpClient({"url": self.base + "/nothing"}).start()


def _closed_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


# -- MCP over stdio (a fake server script) ---------------------------------------------------

FAKE_MCP_SERVER = r"""
import json
import os
import sys

TOOLS = [
    {"name": "echo-text", "description": "Echo the text back.",
     "inputSchema": {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]},
     "annotations": {"readOnlyHint": True}},
    {"name": "env", "description": "Report the server's state."},
    {"name": "fail", "description": "Always fails.", "inputSchema": {"type": "object", "properties": {}}},
]
initialized = False


def send(msg):
    sys.stdout.write(json.dumps(msg) + "\n")
    sys.stdout.flush()


for line in sys.stdin:
    msg = json.loads(line)
    if "id" not in msg:
        if msg.get("method") == "notifications/initialized":
            initialized = True
        continue
    method, params = msg["method"], msg.get("params") or {}
    if method == "initialize":
        result = {"protocolVersion": params["protocolVersion"], "capabilities": {"tools": {}},
                  "serverInfo": {"name": "fake", "version": "1"}}
    elif method == "tools/list":
        # Two pages, to exercise the cursor.
        result = {"tools": TOOLS[2:]} if params.get("cursor") == "page2" else {"tools": TOOLS[:2], "nextCursor": "page2"}
    elif method == "tools/call" and params["name"] == "echo-text":
        result = {"content": [{"type": "text", "text": params["arguments"]["text"]}]}
    elif method == "tools/call" and params["name"] == "env":
        state = {"initialized": initialized, "var": os.environ.get("FAKE_MCP_VAR"), "args": sys.argv[1:]}
        result = {"content": [], "structuredContent": state}
    elif method == "tools/call" and params["name"] == "fail":
        result = {"content": [{"type": "text", "text": "it broke"}], "isError": True}
    else:
        send({"jsonrpc": "2.0", "id": msg["id"], "error": {"code": -32601, "message": f"Unknown method or tool: {method}"}})
        continue
    send({"jsonrpc": "2.0", "id": msg["id"], "result": result})
"""


class McpStdioTest(_AlmondHomeCase):
    def setUp(self) -> None:
        super().setUp()
        script = self.home / "fake_mcp.py"
        script.write_text(FAKE_MCP_SERVER)
        self.settings = {
            "command": sys.executable,
            "args": [str(script), "--flag"],
            "env": {"FAKE_MCP_VAR": "env-secret"},
        }

    def test_client(self) -> None:
        client = C.McpClient(self.settings)
        self.assertEqual(client.transport, "stdio")
        client.start()
        self.addCleanup(client.close)
        self.assertEqual(
            [t["name"] for t in client.list_tools()], ["echo-text", "env", "fail"]
        )
        self.assertEqual(
            client.call_tool("echo-text", {"text": "hi"})["content"],
            [{"type": "text", "text": "hi"}],
        )
        with self.assertRaisesRegex(C.McpError, "Unknown method or tool"):
            client.request("resources/list", {})
        state = client.call_tool("env", {})["structuredContent"]
        self.assertEqual(
            state, {"initialized": True, "var": "env-secret", "args": ["--flag"]}
        )
        client.close()
        with self.assertRaisesRegex(C.McpError, "not running"):
            client.call_tool("echo-text", {"text": "again"})

    def test_bad_commands(self) -> None:
        with self.assertRaisesRegex(C.McpError, "Set the command"):
            C.McpClient({"transport": "stdio"}).start()
        with self.assertRaisesRegex(C.McpError, "Could not start"):
            C.McpClient({"command": str(self.home / "no-such-server")}).start()

    def test_hub_adds_the_server_tools(self) -> None:
        hub = self.hub()
        public = hub.upsert(
            {"id": "fake", "kind": "mcp", "name": "Fake", "settings": self.settings}
        )
        self.assertEqual(
            public["connectors"][0]["settings"]["env"],
            {"FAKE_MCP_VAR": C.MASK + "cret"},
        )
        self.assertEqual(hub.test("fake")["message"], "Connected. 3 tools.")

        reg = self.tools(hub)
        self.assertEqual(hub.status["fake"]["message"], "Connected.")
        echo, env, fail = (
            reg.get(n) for n in ("fake_echo_text", "fake_env", "fake_fail")
        )
        for tool in (echo, env, fail):
            self.assertEqual(
                (tool.group, tool.source, tool.external), ("connectors", "fake", True)
            )
            self.assertTrue(tool.description.endswith("\n(From the Fake connector.)"))
        self.assertEqual(echo.effect, "read")
        self.assertEqual(env.effect, "act")
        self.assertFalse(echo.needs_approval("sim"))
        self.assertTrue(env.needs_approval("sim"))
        self.assertEqual(echo.definition()["input_schema"]["required"], ["text"])
        self.assertEqual(
            env.definition()["input_schema"], {"type": "object", "properties": {}}
        )
        self.assertIs(echo.definition()["eager_input_streaming"], True)

        out = reg.run("fake_echo_text", {"text": "hello"}, self.ctx)
        self.assertEqual((out.is_error, out.summary()), (False, "hello"))
        out = reg.run("fake_env", {}, self.ctx)
        self.assertEqual(json.loads(out.summary())["var"], "env-secret")
        out = reg.run("fake_fail", {}, self.ctx)
        self.assertEqual((out.is_error, out.summary()), (True, "it broke"))

        # A server that won't start is reported, not raised.
        hub.upsert(
            {
                "id": "broken",
                "kind": "mcp",
                "settings": {"command": str(self.home / "missing")},
            }
        )
        with self.assertLogs("almond_axol.agent.connectors", "WARNING"):
            reg = self.tools(hub)
        self.assertFalse(hub.status["broken"]["ok"])
        self.assertIsNotNone(reg.get("fake_echo_text"))

    def test_mcp_output(self) -> None:
        out = C.mcp_output(
            {
                "content": [
                    {"type": "text", "text": "Label:"},
                    {"type": "image", "data": "aGVsbG8=", "mimeType": "image/png"},
                    {"type": "image", "data": "abc"},
                    {"type": "resource", "resource": {"uri": "file:///x"}},
                ]
            }
        )
        self.assertEqual(
            [b["type"] for b in out.content], ["text", "image", "text", "text"]
        )
        self.assertEqual(
            out.content[1]["source"],
            {"type": "base64", "media_type": "image/png", "data": "aGVsbG8="},
        )
        self.assertEqual(out.content[2]["text"], "(an image that could not be read)")
        self.assertEqual(out.content[3]["text"], "(resource file:///x)")
        self.assertEqual(C.mcp_output({}).summary(), "(no output)")


# -- Bambu Lab printers (a fake MQTT broker over TLS) ------------------------------------------


def _self_signed(folder: Path) -> tuple[str, str]:
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.x509.oid import NameOID

    key = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "printer")])
    now = datetime.datetime.now(datetime.timezone.utc)
    cert = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(days=1))
        .not_valid_after(now + datetime.timedelta(days=1))
        .sign(key, hashes.SHA256())
    )
    certfile, keyfile = folder / "cert.pem", folder / "key.pem"
    certfile.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    keyfile.write_bytes(
        key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        )
    )
    return str(certfile), str(keyfile)


class _FakePrinter:
    """One-connection-at-a-time MQTT broker that acts like a printer in LAN mode."""

    def __init__(self, certfile: str, keyfile: str, serial: str, code: str) -> None:
        self.serial, self.code = serial, code
        self.ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        self.ctx.load_cert_chain(certfile, keyfile)
        self.sock = socket.socket()
        self.sock.bind(("127.0.0.1", 0))
        self.sock.listen(4)
        self.sock.settimeout(0.1)
        self.port = self.sock.getsockname()[1]
        self._stop = threading.Event()
        self.received: list[dict[str, Any]] = []
        self.login: tuple[str, str] | None = None
        self.disconnected = threading.Event()
        self._thread = threading.Thread(target=self._serve, daemon=True)
        self._thread.start()

    def close(self) -> None:
        self._stop.set()
        self._thread.join(5)
        self.sock.close()

    def _serve(self) -> None:
        while not self._stop.is_set():
            try:
                raw, _addr = self.sock.accept()
            except TimeoutError:
                continue
            except OSError:
                return
            try:
                with self.ctx.wrap_socket(raw, server_side=True) as conn:
                    conn.settimeout(5)
                    self._session(conn)
            except (OSError, ssl.SSLError, ValueError):
                pass

    def _session(self, conn: ssl.SSLSocket) -> None:
        head, body = C._mqtt_read(conn)
        assert head == 0x10, head
        fields, at = [], 10  # after "MQTT", level, flags and keep-alive
        for _ in range(3):
            (n,) = struct.unpack("!H", body[at : at + 2])
            fields.append(body[at + 2 : at + 2 + n].decode())
            at += 2 + n
        self.login = (fields[1], fields[2])
        if fields[2] != self.code:
            conn.sendall(C._mqtt_packet(0x20, b"\x00\x05"))
            return
        conn.sendall(C._mqtt_packet(0x20, b"\x00\x00"))
        while True:
            try:
                head, body = C._mqtt_read(conn)
            except C.BambuError:
                return
            kind = head >> 4
            if kind == 8:  # SUBSCRIBE
                conn.sendall(C._mqtt_packet(0x90, body[:2] + b"\x00"))
            elif kind == 3:  # PUBLISH
                (n,) = struct.unpack("!H", body[:2])
                message = json.loads(body[2 + n :])
                self.received.append(
                    {"topic": body[2 : 2 + n].decode(), "message": message}
                )
                if message.get("pushing", {}).get("command") == "pushall":
                    self._report(conn)
            elif kind == 14:  # DISCONNECT
                self.disconnected.set()
                return

    def _report(self, conn: ssl.SSLSocket) -> None:
        topic = C._mqtt_str(f"device/{self.serial}/report")
        # A partial report first; the printer sends its state in pieces.
        parts = [
            {"print": {"mc_percent": 42, "nozzle_temper": 219.5}},
            {"info": {"command": "get_version"}},
            {
                "print": {
                    "gcode_state": "PAUSE",
                    "subtask_name": "bracket",
                    "bed_temper": 55.0,
                }
            },
        ]
        for part in parts:
            conn.sendall(C._mqtt_packet(0x30, topic + json.dumps(part).encode()))


class BambuTest(_AlmondHomeCase):
    SERIAL = "01S00A123456789"
    CODE = "24681357"

    @classmethod
    def setUpClass(cls) -> None:
        cls._certs = tempfile.TemporaryDirectory()
        cls.printer = _FakePrinter(
            *_self_signed(Path(cls._certs.name)), cls.SERIAL, cls.CODE
        )

    @classmethod
    def tearDownClass(cls) -> None:
        cls.printer.close()
        cls._certs.cleanup()

    def setUp(self) -> None:
        super().setUp()
        self.printer.received.clear()
        self.printer.disconnected.clear()

    def test_status_and_control(self) -> None:
        report = C.bambu_exchange(
            "127.0.0.1", self.SERIAL, self.CODE, timeout=5, port=self.printer.port
        )
        self.assertEqual(self.printer.login, ("bblp", self.CODE))
        self.assertEqual(
            C.bambu_summary(report),
            {
                "state": "pause",
                "job": "bracket",
                "progressPercent": 42,
                "nozzleC": 219.5,
                "bedC": 55.0,
                "layer": [None, None],
            },
        )
        self.assertEqual(
            self.printer.received,
            [
                {
                    "topic": f"device/{self.SERIAL}/request",
                    "message": {"pushing": {"sequence_id": "0", "command": "pushall"}},
                }
            ],
        )
        self.assertTrue(self.printer.disconnected.wait(5))

        self.printer.received.clear()
        C.bambu_exchange(
            "127.0.0.1",
            self.SERIAL,
            self.CODE,
            C.BAMBU_COMMANDS["resume"],
            timeout=5,
            port=self.printer.port,
        )
        self.assertEqual(
            self.printer.received[0]["message"], C.BAMBU_COMMANDS["resume"]
        )
        self.assertEqual(
            self.printer.received[1]["message"]["pushing"]["command"], "pushall"
        )

    def test_wrong_access_code_and_no_printer(self) -> None:
        with self.assertRaisesRegex(C.BambuError, "refused the access code"):
            C.bambu_exchange(
                "127.0.0.1", self.SERIAL, "wrong", timeout=5, port=self.printer.port
            )
        with self.assertRaisesRegex(
            C.BambuError, "Could not reach the printer at 127.0.0.1"
        ):
            C.bambu_exchange(
                "127.0.0.1", self.SERIAL, self.CODE, timeout=2, port=_closed_port()
            )

    def test_printer_tools(self) -> None:
        # An enabled printer registers its tools (their argument annotations
        # must resolve at module level).
        hub = self.hub()
        hub.upsert(
            {
                "id": "x1c",
                "kind": "bambu",
                "name": "X1C",
                "settings": {
                    "host": "127.0.0.1",
                    "serial": self.SERIAL,
                    "accessCode": self.CODE,
                },
            }
        )
        reg = self.tools(hub)
        self.assertEqual(
            reg.run("printer_list", {}, self.ctx).data,
            [{"printer": "x1c", "name": "X1C", "host": "127.0.0.1"}],
        )
        self.assertTrue(reg.get("printer_control").needs_approval("sim"))
        self.assertFalse(reg.get("printer_status").needs_approval("robot"))
        out = reg.run(
            "printer_control", {"printer": "x1c", "action": "explode"}, self.ctx
        )
        self.assertTrue(out.is_error)
        # The tools use the standard port; this printer listens elsewhere.
        out = reg.run("printer_status", {"printer": "x1c"}, self.ctx)
        self.assertTrue(out.is_error)
        result = hub.test("x1c")
        self.assertFalse(result["ok"])
        self.assertEqual(hub.status["x1c"], result)


if __name__ == "__main__":
    unittest.main()
