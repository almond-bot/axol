"""Connectors: services outside the robot that the agent can use.

Kinds:

- ``bambu``: a Bambu Lab 3D printer on the local network (LAN mode, MQTT
  over TLS). Status (state, progress, time left, temperatures), pause,
  resume, stop and the chamber light.
- ``http``: a web service with a base URL and secret headers. The agent
  sends requests below that URL only.
- ``mcp``: a Model Context Protocol server, started as a local command
  (stdio) or reached at a URL (streamable HTTP). Its tools join the agent's.
- The parcel log (always there): packages the robot receives and stores,
  with carrier detection, tracking links and an optional tracking service.

The configuration lives in ``~/.almond/agent/connectors.json`` (mode 0600).
Secret values (access codes, header values, environment values) are never
sent back to the page or the model: the page sees a masked hint.
"""

from __future__ import annotations

import json
import logging
import re
import socket
import ssl
import struct
import subprocess
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from typing import Any, Literal

from pydantic import BaseModel, Field

from . import store
from .tools import NoArgs, ToolContext, ToolError, ToolOutput, ToolRegistry

_logger = logging.getLogger(__name__)

CONFIG = "connectors"
PARCELS = "parcels"
SECRET_KEYS = {"accessCode", "headers", "env", "providerHeaders"}
MASK = "••••"
HTTP_TIMEOUT_S = 15.0
MAX_BODY_CHARS = 20_000


# -- configuration ---------------------------------------------------------------------


class ConnectorSpec(BaseModel):
    id: str = Field(description="Short id used in tool names (letters, digits, _).")
    kind: Literal["bambu", "http", "mcp"]
    name: str = ""
    enabled: bool = True
    settings: dict[str, Any] = Field(default_factory=dict)


class ParcelSettings(BaseModel):
    provider_url: str = Field("", alias="providerUrl")
    provider_headers: dict[str, str] = Field(
        default_factory=dict, alias="providerHeaders"
    )

    model_config = {"populate_by_name": True}


class ConnectorConfig(BaseModel):
    connectors: list[ConnectorSpec] = Field(default_factory=list)
    parcels: ParcelSettings = Field(default_factory=ParcelSettings)


ID_RE = re.compile(r"^[a-z][a-z0-9_]{0,23}$")


def _mask(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _mask_text(v) for k, v in value.items()}
    return _mask_text(value)


def _mask_text(value: Any) -> str:
    text = str(value or "")
    if not text:
        return ""
    return MASK + text[-4:] if len(text) > 8 else MASK


def _unmask(new: Any, old: Any) -> Any:
    """A secret the page sent back: masked values keep the stored one."""
    if isinstance(new, dict):
        old = old if isinstance(old, dict) else {}
        return {
            k: (old.get(k, "") if isinstance(v, str) and v.startswith(MASK) else v)
            for k, v in new.items()
        }
    if isinstance(new, str) and new.startswith(MASK):
        return old
    return new


# -- Bambu Lab (MQTT 3.1.1 over TLS, LAN mode) ------------------------------------------


class BambuError(RuntimeError):
    pass


def _mqtt_str(text: str) -> bytes:
    data = text.encode("utf-8")
    return struct.pack("!H", len(data)) + data


def _mqtt_packet(kind: int, body: bytes) -> bytes:
    length = len(body)
    out = bytearray([kind])
    while True:
        byte = length % 128
        length //= 128
        out.append(byte | (0x80 if length else 0))
        if not length:
            break
    return bytes(out) + body


def _recv_exact(sock: ssl.SSLSocket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise BambuError("The printer closed the connection.")
        buf.extend(chunk)
    return bytes(buf)


def _mqtt_read(sock: ssl.SSLSocket) -> tuple[int, bytes]:
    head = _recv_exact(sock, 1)[0]
    mult, length = 1, 0
    for _ in range(4):
        byte = _recv_exact(sock, 1)[0]
        length += (byte & 0x7F) * mult
        if not byte & 0x80:
            break
        mult *= 128
    return head, _recv_exact(sock, length) if length else b""


def bambu_exchange(
    host: str,
    serial: str,
    access_code: str,
    command: dict[str, Any] | None = None,
    *,
    timeout: float = 8.0,
    port: int = 8883,
) -> dict[str, Any]:
    """Connect to a printer in LAN mode, optionally send ``command``, ask for
    a full report and return the merged ``print`` section."""
    ctx = ssl.create_default_context()
    # Bambu printers present a self-signed certificate.
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE
    try:
        raw = socket.create_connection((host, port), timeout=timeout)
    except OSError as exc:
        raise BambuError(
            f"Could not reach the printer at {host}: {exc}. Check its IP address and that LAN mode is on."
        ) from None
    report: dict[str, Any] = {}
    with ctx.wrap_socket(raw, server_hostname=host) as sock:
        sock.settimeout(timeout)
        client_id = "axol-" + uuid.uuid4().hex[:8]
        body = (
            _mqtt_str("MQTT")
            + bytes([4, 0xC2])
            + struct.pack("!H", 30)
            + _mqtt_str(client_id)
            + _mqtt_str("bblp")
            + _mqtt_str(access_code)
        )
        sock.sendall(_mqtt_packet(0x10, body))
        head, payload = _mqtt_read(sock)
        if head >> 4 != 2 or len(payload) < 2 or payload[1] != 0:
            raise BambuError(
                "The printer refused the access code. Check it on the printer's screen (LAN only mode)."
            )
        sock.sendall(
            _mqtt_packet(
                0x82,
                struct.pack("!H", 1) + _mqtt_str(f"device/{serial}/report") + b"\x00",
            )
        )
        request_topic = _mqtt_str(f"device/{serial}/request")
        if command is not None:
            sock.sendall(
                _mqtt_packet(0x30, request_topic + json.dumps(command).encode())
            )
        push = {"pushing": {"sequence_id": "0", "command": "pushall"}}
        sock.sendall(_mqtt_packet(0x30, request_topic + json.dumps(push).encode()))
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            try:
                head, payload = _mqtt_read(sock)
            except TimeoutError:
                break
            if head >> 4 != 3:
                continue
            topic_len = struct.unpack("!H", payload[:2])[0]
            offset = 2 + topic_len + (2 if (head >> 1) & 0x3 else 0)
            try:
                message = json.loads(payload[offset:].decode("utf-8", "replace"))
            except json.JSONDecodeError:
                continue
            section = message.get("print")
            if isinstance(section, dict):
                report.update(section)
                if "gcode_state" in section and "mc_percent" in report:
                    break
        try:
            sock.sendall(b"\xe0\x00")
        except OSError:
            pass
    if not report:
        raise BambuError(
            "The printer sent no status. Check that LAN mode is on and the serial number is right."
        )
    return report


def bambu_summary(report: dict[str, Any]) -> dict[str, Any]:
    state = str(report.get("gcode_state") or "unknown").lower()
    out: dict[str, Any] = {
        "state": state,
        "job": report.get("subtask_name") or report.get("gcode_file") or None,
        "progressPercent": report.get("mc_percent"),
        "minutesLeft": report.get("mc_remaining_time"),
        "layer": [report.get("layer_num"), report.get("total_layer_num")],
        "nozzleC": report.get("nozzle_temper"),
        "bedC": report.get("bed_temper"),
        "chamberC": report.get("chamber_temper"),
    }
    if report.get("print_error"):
        out["errorCode"] = report.get("print_error")
    lights = report.get("lights_report")
    if isinstance(lights, list):
        out["lights"] = {
            str(item.get("node")): item.get("mode")
            for item in lights
            if isinstance(item, dict)
        }
    if state == "finish":
        out["note"] = "The print is finished and ready to collect."
    return {k: v for k, v in out.items() if v is not None}


BAMBU_COMMANDS: dict[str, dict[str, Any]] = {
    "pause": {"print": {"sequence_id": "0", "command": "pause", "param": ""}},
    "resume": {"print": {"sequence_id": "0", "command": "resume", "param": ""}},
    "stop": {"print": {"sequence_id": "0", "command": "stop", "param": ""}},
    "light_on": {
        "system": {
            "sequence_id": "0",
            "command": "ledctrl",
            "led_node": "chamber_light",
            "led_mode": "on",
            "led_on_time": 500,
            "led_off_time": 500,
            "loop_times": 0,
            "interval_time": 0,
        }
    },
    "light_off": {
        "system": {
            "sequence_id": "0",
            "command": "ledctrl",
            "led_node": "chamber_light",
            "led_mode": "off",
            "led_on_time": 500,
            "led_off_time": 500,
            "loop_times": 0,
            "interval_time": 0,
        }
    },
}


# -- HTTP --------------------------------------------------------------------------------


def http_call(
    method: str,
    url: str,
    *,
    headers: dict[str, str] | None = None,
    body: Any = None,
    timeout: float = HTTP_TIMEOUT_S,
) -> tuple[int, dict[str, str], str]:
    data = None
    hdrs = {"User-Agent": "almond-axol-agent", **(headers or {})}
    if body is not None:
        data = json.dumps(body).encode()
        hdrs.setdefault("Content-Type", "application/json")
    req = urllib.request.Request(url, data=data, method=method.upper(), headers=hdrs)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310 - operator-configured URL
            text = resp.read(2_000_000).decode("utf-8", "replace")
            return resp.status, dict(resp.headers.items()), text
    except urllib.error.HTTPError as exc:
        text = exc.read(200_000).decode("utf-8", "replace") if exc.fp else ""
        return exc.code, dict(exc.headers.items()) if exc.headers else {}, text
    except (urllib.error.URLError, OSError, TimeoutError) as exc:
        raise ToolError(
            f"Could not reach {urllib.parse.urlsplit(url).netloc}: {exc}"
        ) from None


def _below(base_url: str, path: str) -> str:
    base = base_url.rstrip("/")
    url = urllib.parse.urljoin(base + "/", path.lstrip("/"))
    b, u = urllib.parse.urlsplit(base), urllib.parse.urlsplit(url)
    root = b.path.rstrip("/")
    inside = u.path == root or u.path.startswith(root + "/")
    if (u.scheme, u.netloc) != (b.scheme, b.netloc) or not inside:
        raise ToolError(f"Requests must stay below {base_url}.")
    return url


# -- MCP (JSON-RPC over stdio or streamable HTTP) -------------------------------------------


class McpError(RuntimeError):
    pass


class McpClient:
    """A small, synchronous MCP client (tools only)."""

    PROTOCOL = "2025-06-18"

    def __init__(self, settings: dict[str, Any]) -> None:
        self.settings = settings
        self.transport = settings.get("transport") or (
            "http" if settings.get("url") else "stdio"
        )
        self._proc: subprocess.Popen[bytes] | None = None
        self._pending: dict[int, dict[str, Any]] = {}
        self._cond = threading.Condition()
        self._next = 0
        self._session_id: str | None = None
        self._lock = threading.Lock()

    def start(self) -> None:
        if self.transport == "stdio":
            command = self.settings.get("command")
            if not command:
                raise McpError("Set the command that starts the MCP server.")
            import os

            env = {
                **os.environ,
                **{str(k): str(v) for k, v in (self.settings.get("env") or {}).items()},
            }
            try:
                self._proc = subprocess.Popen(  # noqa: S603 - operator-configured command
                    [command, *[str(a) for a in self.settings.get("args") or []]],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                    env=env,
                )
            except OSError as exc:
                raise McpError(f"Could not start {command}: {exc}") from None
            threading.Thread(
                target=self._read_loop, name="mcp-read", daemon=True
            ).start()
        result = self.request(
            "initialize",
            {
                "protocolVersion": self.PROTOCOL,
                "capabilities": {},
                "clientInfo": {"name": "axol-agent", "version": "1"},
            },
        )
        del result
        self.notify("notifications/initialized", {})

    def close(self) -> None:
        proc, self._proc = self._proc, None
        if proc is not None:
            try:
                proc.terminate()
                proc.wait(timeout=3)
            except Exception:  # noqa: BLE001
                proc.kill()

    def _read_loop(self) -> None:
        proc = self._proc
        assert proc is not None and proc.stdout is not None
        for line in proc.stdout:
            try:
                msg = json.loads(line)
            except json.JSONDecodeError:
                continue
            if (
                isinstance(msg, dict)
                and "id" in msg
                and ("result" in msg or "error" in msg)
            ):
                with self._cond:
                    self._pending[msg["id"]] = msg
                    self._cond.notify_all()
        with self._cond:
            self._cond.notify_all()

    def _send_stdio(self, payload: dict[str, Any]) -> None:
        proc = self._proc
        if proc is None or proc.stdin is None or proc.poll() is not None:
            raise McpError("The MCP server is not running.")
        proc.stdin.write(json.dumps(payload).encode() + b"\n")
        proc.stdin.flush()

    def request(
        self, method: str, params: dict[str, Any], timeout: float = 30.0
    ) -> Any:
        with self._lock:
            self._next += 1
            rid = self._next
        payload = {"jsonrpc": "2.0", "id": rid, "method": method, "params": params}
        if self.transport == "stdio":
            self._send_stdio(payload)
            deadline = time.monotonic() + timeout
            with self._cond:
                while rid not in self._pending:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise McpError(
                            f"The MCP server did not answer {method} in time."
                        )
                    if self._proc is None or self._proc.poll() is not None:
                        raise McpError("The MCP server stopped.")
                    self._cond.wait(min(remaining, 0.5))
                msg = self._pending.pop(rid)
        else:
            msg = self._http(payload, timeout)
        if "error" in msg:
            err = msg["error"] or {}
            raise McpError(str(err.get("message") or err))
        return msg.get("result")

    def notify(self, method: str, params: dict[str, Any]) -> None:
        payload = {"jsonrpc": "2.0", "method": method, "params": params}
        if self.transport == "stdio":
            self._send_stdio(payload)
        else:
            try:
                self._http(payload, 10.0, expect=False)
            except McpError:
                pass

    def _http(
        self, payload: dict[str, Any], timeout: float, expect: bool = True
    ) -> dict[str, Any]:
        url = self.settings.get("url")
        if not url:
            raise McpError("Set the MCP server's URL.")
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
            "MCP-Protocol-Version": self.PROTOCOL,
            **{str(k): str(v) for k, v in (self.settings.get("headers") or {}).items()},
        }
        if self._session_id:
            headers["Mcp-Session-Id"] = self._session_id
        req = urllib.request.Request(
            url, data=json.dumps(payload).encode(), method="POST", headers=headers
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310
                sid = resp.headers.get("Mcp-Session-Id")
                if sid:
                    self._session_id = sid
                kind = resp.headers.get("Content-Type", "")
                text = resp.read(5_000_000).decode("utf-8", "replace")
        except urllib.error.HTTPError as exc:
            raise McpError(f"The MCP server answered {exc.code}.") from None
        except (urllib.error.URLError, OSError) as exc:
            raise McpError(f"Could not reach the MCP server: {exc}") from None
        if not expect:
            return {}
        if "text/event-stream" in kind:
            for line in text.splitlines():
                if line.startswith("data:"):
                    try:
                        msg = json.loads(line[5:].strip())
                    except json.JSONDecodeError:
                        continue
                    if isinstance(msg, dict) and msg.get("id") == payload.get("id"):
                        return msg
            raise McpError("The MCP server sent no answer.")
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            raise McpError("The MCP server sent something that is not JSON.") from None

    def list_tools(self) -> list[dict[str, Any]]:
        tools: list[dict[str, Any]] = []
        cursor = None
        for _ in range(20):
            result = self.request("tools/list", {"cursor": cursor} if cursor else {})
            tools.extend(result.get("tools") or [])
            cursor = result.get("nextCursor")
            if not cursor:
                break
        return tools

    def call_tool(
        self, name: str, arguments: dict[str, Any], timeout: float = 120.0
    ) -> dict[str, Any]:
        return self.request(
            "tools/call", {"name": name, "arguments": arguments}, timeout=timeout
        )


def mcp_output(result: dict[str, Any]) -> ToolOutput:
    import base64

    out = ToolOutput()
    for block in result.get("content") or []:
        kind = block.get("type")
        if kind == "text":
            out.add_text(block.get("text") or "")
        elif kind == "image" and block.get("data"):
            try:
                out.add_image(
                    base64.b64decode(block["data"]),
                    block.get("mimeType") or "image/png",
                )
            except (ValueError, TypeError):
                out.add_text("(an image that could not be read)")
        elif kind == "resource":
            res = block.get("resource") or {}
            out.add_text(res.get("text") or f"(resource {res.get('uri')})")
    if result.get("structuredContent") is not None and not out.content:
        out.add_text(json.dumps(result["structuredContent"], indent=1))
    if not out.content:
        out.add_text("(no output)")
    out.is_error = bool(result.get("isError"))
    return out


# -- parcels ----------------------------------------------------------------------------------

CARRIERS: list[tuple[str, re.Pattern[str], str]] = [
    ("UPS", re.compile(r"^1Z[0-9A-Z]{16}$"), "https://www.ups.com/track?tracknum={n}"),
    ("Amazon", re.compile(r"^TBA\d{12}$"), ""),
    (
        "USPS",
        re.compile(r"^(9[1-5]\d{20}|[A-Z]{2}\d{9}US)$"),
        "https://tools.usps.com/go/TrackConfirmAction?tLabels={n}",
    ),
    (
        "FedEx",
        re.compile(r"^(\d{12}|\d{15})$"),
        "https://www.fedex.com/fedextrack/?trknbr={n}",
    ),
    (
        "DHL",
        re.compile(r"^(\d{10}|JD\d{18})$"),
        "https://www.dhl.com/global-en/home/tracking/tracking-express.html?submit=1&tracking-id={n}",
    ),
]
PARCEL_STATES = ("expected", "arrived", "stored", "picked_up", "returned")


def detect_carrier(tracking: str) -> tuple[str | None, str | None]:
    number = re.sub(r"[\s-]", "", tracking.upper())
    for name, pattern, link in CARRIERS:
        if pattern.match(number):
            return name, link.format(n=number) if link else None
    return None, None


class ParcelLog:
    def __init__(self) -> None:
        self._lock = threading.Lock()

    def _load(self) -> list[dict[str, Any]]:
        try:
            data = store.read_json("", PARCELS)
            return list(data.get("parcels") or []) if isinstance(data, dict) else []
        except store.StoreError:
            return []

    def _save(self, parcels: list[dict[str, Any]]) -> None:
        store.ensure_dir("")
        store.write_json("", PARCELS, {"parcels": parcels})

    def list(self, status: str | None = None) -> list[dict[str, Any]]:
        parcels = self._load()
        if status:
            parcels = [p for p in parcels if p.get("status") == status]
        return parcels

    def add(
        self,
        tracking: str,
        carrier: str | None,
        description: str,
        status: str,
        location: str,
    ) -> dict[str, Any]:
        tracking = re.sub(r"\s", "", tracking).upper()
        if not tracking:
            raise ToolError("Give the tracking number.")
        guess, link = detect_carrier(tracking)
        with self._lock:
            parcels = self._load()
            for p in parcels:
                if p["tracking"] == tracking:
                    raise ToolError(
                        f"Parcel {tracking} is already in the log (id {p['id']})."
                    )
            now = time.time()
            parcel = {
                "id": "p" + uuid.uuid4().hex[:6],
                "tracking": tracking,
                "carrier": carrier or guess,
                "trackingUrl": link,
                "description": description,
                "status": status,
                "location": location,
                "created": now,
                "updated": now,
                "history": [{"at": now, "status": status, "location": location}],
            }
            parcels.append(parcel)
            self._save(parcels)
        return parcel

    def update(
        self, key: str, status: str | None, location: str | None, note: str | None
    ) -> dict[str, Any]:
        with self._lock:
            parcels = self._load()
            parcel = self._find(parcels, key)
            now = time.time()
            if status:
                parcel["status"] = status
            if location is not None:
                parcel["location"] = location
            if note:
                parcel["note"] = note
            parcel["updated"] = now
            parcel.setdefault("history", []).append(
                {
                    "at": now,
                    "status": parcel["status"],
                    "location": parcel.get("location"),
                    "note": note,
                }
            )
            self._save(parcels)
        return parcel

    def remove(self, key: str) -> None:
        with self._lock:
            parcels = self._load()
            parcel = self._find(parcels, key)
            parcels.remove(parcel)
            self._save(parcels)

    def get(self, key: str) -> dict[str, Any]:
        return self._find(self._load(), key)

    @staticmethod
    def _find(parcels: list[dict[str, Any]], key: str) -> dict[str, Any]:
        k = re.sub(r"\s", "", key).upper()
        for p in parcels:
            if p["id"] == key or p["tracking"] == k:
                return p
        raise ToolError(f"No parcel {key!r} in the log.")


# -- the hub ---------------------------------------------------------------------------------


class ConnectorHub:
    """Connector settings, live MCP clients, and their tools."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self.config = self._load()
        self.parcels = ParcelLog()
        self._mcp: dict[str, McpClient] = {}
        self.status: dict[str, dict[str, Any]] = {}

    # -- config ---------------------------------------------------------------------

    def _load(self) -> ConnectorConfig:
        try:
            return ConnectorConfig.model_validate(store.read_json("", CONFIG))
        except (store.StoreError, ValueError):
            return ConnectorConfig()

    def _save(self) -> None:
        store.ensure_dir("")
        store.write_json("", CONFIG, self.config.model_dump(by_alias=True))

    def public(self) -> dict[str, Any]:
        """The configuration for the page, secrets masked."""
        with self._lock:
            items = []
            for c in self.config.connectors:
                settings = {
                    k: (_mask(v) if k in SECRET_KEYS else v)
                    for k, v in c.settings.items()
                }
                items.append(
                    {
                        **c.model_dump(),
                        "settings": settings,
                        "status": self.status.get(c.id),
                    }
                )
            parcels = self.config.parcels.model_dump(by_alias=True)
            parcels["providerHeaders"] = _mask(parcels.get("providerHeaders") or {})
            return {"connectors": items, "parcels": parcels}

    def upsert(self, raw: dict[str, Any]) -> dict[str, Any]:
        spec = ConnectorSpec.model_validate(raw)
        if not ID_RE.match(spec.id):
            raise ValueError(
                "The id uses lowercase letters, digits and _, starting with a letter (24 characters at most)."
            )
        with self._lock:
            old = next((c for c in self.config.connectors if c.id == spec.id), None)
            if old is not None:
                for key in SECRET_KEYS:
                    if key in spec.settings:
                        spec.settings[key] = _unmask(
                            spec.settings[key], old.settings.get(key)
                        )
            # Check first, so a bad edit leaves the old connector in place.
            _check_settings(spec)
            if old is not None:
                self.config.connectors.remove(old)
            self.config.connectors.append(spec)
            self._save()
            self._drop_client(spec.id)
        return self.public()

    def remove(self, connector_id: str) -> dict[str, Any]:
        with self._lock:
            self.config.connectors = [
                c for c in self.config.connectors if c.id != connector_id
            ]
            self._save()
            self._drop_client(connector_id)
            self.status.pop(connector_id, None)
        return self.public()

    def set_parcels(self, raw: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            new = ParcelSettings.model_validate(raw)
            new.provider_headers = _unmask(
                new.provider_headers, self.config.parcels.provider_headers
            )
            self.config.parcels = new
            self._save()
        return self.public()

    def spec(self, connector_id: str, kind: str | None = None) -> ConnectorSpec:
        for c in self.config.connectors:
            if c.id == connector_id and (kind is None or c.kind == kind):
                if not c.enabled:
                    raise ToolError(f"The connector {connector_id} is turned off.")
                return c
        names = (
            ", ".join(
                c.id for c in self.config.connectors if kind is None or c.kind == kind
            )
            or "none"
        )
        raise ToolError(f"No connector named {connector_id!r} (connected: {names}).")

    # -- MCP clients ------------------------------------------------------------------

    def _drop_client(self, connector_id: str) -> None:
        client = self._mcp.pop(connector_id, None)
        if client is not None:
            client.close()

    def _client(self, spec: ConnectorSpec) -> McpClient:
        with self._lock:
            client = self._mcp.get(spec.id)
            if client is None:
                client = McpClient(spec.settings)
                client.start()
                self._mcp[spec.id] = client
            return client

    def close(self) -> None:
        with self._lock:
            for cid in list(self._mcp):
                self._drop_client(cid)

    def test(self, connector_id: str) -> dict[str, Any]:
        """Try a connector; the result also lands in its status."""
        spec = next((c for c in self.config.connectors if c.id == connector_id), None)
        if spec is None:
            raise KeyError(connector_id)
        try:
            if spec.kind == "bambu":
                s = spec.settings
                summary = bambu_summary(
                    bambu_exchange(
                        s.get("host", ""), s.get("serial", ""), s.get("accessCode", "")
                    )
                )
                message = f"Connected. The printer is {summary['state']}."
            elif spec.kind == "http":
                status, _h, _t = http_call(
                    "GET",
                    spec.settings.get("baseUrl", ""),
                    headers=spec.settings.get("headers"),
                )
                message = f"Connected. The service answered {status}."
            else:
                self._drop_client(spec.id)
                tools = self._client(spec).list_tools()
                message = f"Connected. {len(tools)} tools."
            result = {"ok": True, "message": message, "at": time.time()}
        except (BambuError, McpError, ToolError, OSError) as exc:
            result = {"ok": False, "message": str(exc), "at": time.time()}
        self.status[connector_id] = result
        return result

    # -- tools --------------------------------------------------------------------------

    def register_tools(self, registry: ToolRegistry) -> None:
        _register_parcels(registry, self)
        kinds = {c.kind for c in self.config.connectors if c.enabled}
        if "bambu" in kinds:
            _register_bambu(registry, self)
        if "http" in kinds:
            _register_http(registry, self)
        for spec in self.config.connectors:
            if spec.kind == "mcp" and spec.enabled:
                try:
                    self._register_mcp(registry, spec)
                    self.status[spec.id] = {
                        "ok": True,
                        "message": "Connected.",
                        "at": time.time(),
                    }
                except (McpError, OSError, ValueError) as exc:
                    _logger.warning("agent: MCP connector %s failed: %s", spec.id, exc)
                    self.status[spec.id] = {
                        "ok": False,
                        "message": str(exc),
                        "at": time.time(),
                    }

    def _register_mcp(self, registry: ToolRegistry, spec: ConnectorSpec) -> None:
        from .tools import Tool

        client = self._client(spec)
        for info in client.list_tools():
            remote = str(info.get("name") or "")
            local = re.sub(r"[^a-zA-Z0-9_]", "_", f"{spec.id}_{remote}")[:64]
            if not remote or registry.get(local) is not None:
                continue
            annotations = info.get("annotations") or {}
            read_only = bool(annotations.get("readOnlyHint"))
            schema = info.get("inputSchema") or {"type": "object", "properties": {}}

            def handler(
                ctx: ToolContext,
                args: Any,
                _remote: str = remote,
                _spec: ConnectorSpec = spec,
            ) -> ToolOutput:
                try:
                    result = self._client(_spec).call_tool(
                        _remote, dict(args.root if hasattr(args, "root") else args)
                    )
                except McpError as exc:
                    raise ToolError(str(exc)) from None
                return mcp_output(result)

            registry.add(
                Tool(
                    name=local,
                    description=(info.get("description") or remote).strip()[:2000]
                    + f"\n(From the {spec.name or spec.id} connector.)",
                    params=_RawArgs,
                    handler=handler,
                    group="connectors",
                    effect="read" if read_only else "act",
                    source=spec.id,
                    external=True,
                    raw_schema=schema,
                )
            )


class _RawArgs(BaseModel):
    """MCP tool input, passed through as the server's schema describes."""

    model_config = {"extra": "allow"}

    @property
    def root(self) -> dict[str, Any]:
        return dict(self.model_extra or {})


def _check_settings(spec: ConnectorSpec) -> None:
    s = spec.settings
    if spec.kind == "bambu":
        for key, label in (
            ("host", "IP address"),
            ("serial", "serial number"),
            ("accessCode", "access code"),
        ):
            if not str(s.get(key) or "").strip():
                raise ValueError(f"Enter the printer's {label}.")
    elif spec.kind == "http":
        url = str(s.get("baseUrl") or "")
        if urllib.parse.urlsplit(url).scheme not in ("http", "https"):
            raise ValueError("Enter the service's base URL, starting with https://.")
    elif spec.kind == "mcp":
        if not (s.get("command") or s.get("url")):
            raise ValueError(
                "Enter the command that starts the MCP server, or its URL."
            )


# -- tool sets --------------------------------------------------------------------------------


class PrinterArgs(BaseModel):
    printer: str = Field(description="The printer connector's id (see printer_list).")


class PrinterControlArgs(PrinterArgs):
    action: Literal["pause", "resume", "stop", "light_on", "light_off"]


def _register_bambu(registry: ToolRegistry, hub: ConnectorHub) -> None:
    @registry.tool(
        "printer_list", group="connectors", effect="read", source="bambu", external=True
    )
    def printer_list(ctx: ToolContext, args: NoArgs) -> Any:
        """List the Bambu Lab 3D printers connected to the agent."""
        return [
            {"printer": c.id, "name": c.name or c.id, "host": c.settings.get("host")}
            for c in hub.config.connectors
            if c.kind == "bambu" and c.enabled
        ]

    @registry.tool(
        "printer_status",
        group="connectors",
        effect="read",
        source="bambu",
        external=True,
    )
    def printer_status(ctx: ToolContext, args: PrinterArgs) -> Any:
        """A Bambu Lab printer's status: state (idle, running, pause, finish,
        failed), job name, progress, minutes left, layer and temperatures.
        A finished print is ready for the robot to collect once the bed has
        cooled (bedC under about 35)."""
        spec = hub.spec(args.printer, "bambu")
        s = spec.settings
        try:
            report = bambu_exchange(s["host"], s["serial"], s["accessCode"])
        except (BambuError, KeyError) as exc:
            raise ToolError(str(exc)) from None
        return {"printer": spec.id, **bambu_summary(report)}

    @registry.tool(
        "printer_control",
        group="connectors",
        effect="act",
        source="bambu",
        external=True,
    )
    def printer_control(ctx: ToolContext, args: PrinterControlArgs) -> Any:
        """Pause, resume or stop a Bambu Lab printer's job, or turn its
        chamber light on or off (to see the bed with a camera)."""
        spec = hub.spec(args.printer, "bambu")
        s = spec.settings
        try:
            report = bambu_exchange(
                s["host"], s["serial"], s["accessCode"], BAMBU_COMMANDS[args.action]
            )
        except (BambuError, KeyError) as exc:
            raise ToolError(str(exc)) from None
        return {"printer": spec.id, "sent": args.action, **bambu_summary(report)}


class WebArgs(BaseModel):
    service: str = Field(description="The web service connector's id.")
    method: Literal["GET", "POST", "PUT", "PATCH", "DELETE"] = "GET"
    path: str = Field(
        "", description="Path below the service's base URL, such as /v1/orders."
    )
    query: dict[str, str] = Field(default_factory=dict)
    body: Any = Field(None, description="JSON body for POST, PUT and PATCH.")


def _register_http(registry: ToolRegistry, hub: ConnectorHub) -> None:
    services = [c for c in hub.config.connectors if c.kind == "http" and c.enabled]
    listing = "; ".join(
        f"{c.id}: {c.settings.get('description') or c.name or c.settings.get('baseUrl')}"
        for c in services
    )

    def call(args: WebArgs) -> ToolOutput:
        spec = hub.spec(args.service, "http")
        url = _below(spec.settings.get("baseUrl", ""), args.path)
        if args.query:
            url += ("&" if "?" in url else "?") + urllib.parse.urlencode(args.query)
        status, headers, text = http_call(
            args.method, url, headers=spec.settings.get("headers"), body=args.body
        )
        kind = headers.get("Content-Type", headers.get("content-type", ""))
        if "json" in kind:
            try:
                text = json.dumps(json.loads(text), indent=1)
            except json.JSONDecodeError:
                pass
        if len(text) > MAX_BODY_CHARS:
            text = text[:MAX_BODY_CHARS] + "\n... (cut)"
        out = ToolOutput.text(f"HTTP {status}\n{text}", {"status": status})
        out.is_error = status >= 400
        return out

    @registry.tool(
        "web_get",
        group="connectors",
        effect="read",
        source="http",
        external=True,
        description=f"Read from a connected web service (GET). Services: {listing}.",
    )
    def web_get(ctx: ToolContext, args: WebArgs) -> ToolOutput:
        args.method = "GET"
        return call(args)

    @registry.tool(
        "web_send",
        group="connectors",
        effect="act",
        source="http",
        external=True,
        description=f"Send a request that changes something on a connected web service (POST, PUT, PATCH, DELETE). Services: {listing}.",
    )
    def web_send(ctx: ToolContext, args: WebArgs) -> ToolOutput:
        if args.method == "GET":
            raise ToolError("Use web_get to read.")
        return call(args)


class ParcelListArgs(BaseModel):
    status: str | None = Field(
        None, description=f"Only parcels in this state: {', '.join(PARCEL_STATES)}."
    )


class ParcelAddArgs(BaseModel):
    tracking: str = Field(
        description="The tracking number (read it off the label with a camera if needed)."
    )
    carrier: str | None = Field(
        None, description="Carrier name; detected from the number when left out."
    )
    description: str = Field(
        "", max_length=200, description="What it is or who it's for."
    )
    status: Literal["expected", "arrived", "stored", "picked_up", "returned"] = (
        "arrived"
    )
    location: str = Field(
        "", max_length=120, description="Where it is, such as 'shelf B, top'."
    )


class ParcelUpdateArgs(BaseModel):
    parcel: str = Field(description="The parcel's id or tracking number.")
    status: Literal["expected", "arrived", "stored", "picked_up", "returned"] | None = (
        None
    )
    location: str | None = Field(None, max_length=120)
    note: str | None = Field(None, max_length=300)


class ParcelKeyArgs(BaseModel):
    parcel: str = Field(description="The parcel's id or tracking number.")


def _register_parcels(registry: ToolRegistry, hub: ConnectorHub) -> None:
    log = hub.parcels

    @registry.tool("parcel_list", group="parcels", effect="read", source="parcels")
    def parcel_list(ctx: ToolContext, args: ParcelListArgs) -> Any:
        """The parcel log: packages expected, arrived, stored by the robot and
        picked up, with where each one is."""
        parcels = log.list(args.status)
        return parcels or "The parcel log is empty."

    @registry.tool("parcel_add", group="parcels", effect="data", source="parcels")
    def parcel_add(ctx: ToolContext, args: ParcelAddArgs) -> Any:
        """Add a parcel to the log (an expected delivery, or one that just
        arrived). The carrier and tracking link come from the number."""
        return log.add(
            args.tracking, args.carrier, args.description, args.status, args.location
        )

    @registry.tool("parcel_update", group="parcels", effect="data", source="parcels")
    def parcel_update(ctx: ToolContext, args: ParcelUpdateArgs) -> Any:
        """Update a parcel: its state, where it is now, or a note. Record
        where the robot put a parcel so people can find it."""
        return log.update(args.parcel, args.status, args.location, args.note)

    @registry.tool(
        "parcel_track", group="parcels", effect="read", source="parcels", external=True
    )
    def parcel_track(ctx: ToolContext, args: ParcelKeyArgs) -> Any:
        """Look up a parcel's delivery status with the carrier, through the
        tracking service set up in Connectors. Without one, returns the
        carrier's tracking link."""
        try:
            parcel = log.get(args.parcel)
            tracking, carrier = parcel["tracking"], parcel.get("carrier")
        except ToolError:
            tracking = re.sub(r"\s", "", args.parcel).upper()
            carrier, _ = detect_carrier(tracking)
        guess, link = detect_carrier(tracking)
        out: dict[str, Any] = {
            "tracking": tracking,
            "carrier": carrier or guess,
            "trackingUrl": link,
        }
        settings = hub.config.parcels
        if not settings.provider_url:
            out["note"] = (
                "No tracking service is connected. Add one in Connectors to look up status here."
            )
            return out
        url = settings.provider_url.replace(
            "{tracking}", urllib.parse.quote(tracking)
        ).replace("{carrier}", urllib.parse.quote((carrier or guess or "").lower()))
        status, _headers, text = http_call(
            "GET", url, headers=settings.provider_headers
        )
        try:
            out["service"] = json.loads(text)
        except json.JSONDecodeError:
            out["service"] = text[:MAX_BODY_CHARS]
        out["serviceStatus"] = status
        return out
