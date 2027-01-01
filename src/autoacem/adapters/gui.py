"""The control PC's GUI, as a trial uses it: one interface, the E-stop before every call.

Some steps of a trial have no call in the scripting API, only a button: a FEG register, an
alignment file, a flash of the cold FEG, the corrector's tableau exposure. A GUI automation
server on the control PC presses them, and this module talks to it (DESIGN §3.33). Here are:

* **The client** (:class:`McpHttpTransport`): MCP over streamable HTTP, a bearer token, JSON or
  event-stream replies, on the standard library alone. The address and the token come from the
  site config (``gui:``), never from code. A reply the server marks ``isError`` is a failure
  here.
* **The actions** (:class:`Gui`): ``health``, ``wait_for_level``, ``dialogs``, ``gun_panel``,
  ``load_feg_register``, ``load_alignment``, ``flash_gun``, ``tableau_exposure`` and
  ``set_tableau_exposure``. Their step counts and waits are in ``GuiMcpConfig``.
* **The E-stop before every call.** ``before_call`` (the door's ``check``) runs before each
  tool call, so a flag set mid-action stops it at the next step, before anything more is sent.
* **Never self-confirmed.** A reply that asks for a person's confirmation stops the action
  (:class:`GuiNeedsPerson`): an agent confirming its own action would be approving itself.
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import re
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..errors import AdapterError, ConfigError, SafetyError

if TYPE_CHECKING:
    from ..config import GuiMcpConfig, GuiNamesConfig

#: ``(tool, arguments) -> the reply's text``: an MCP session, or the twin's stand-in.
GuiTransport = Callable[[str, "dict[str, Any]"], str]

#: The MCP protocol version this client announces.
MCP_PROTOCOL_VERSION = "2025-06-18"

#: How each tool the actions use is booked in the record: ``observe`` reads, ``view`` changes
#: only what is on screen, ``act`` changes the instrument or its software's state.
TOOL_KINDS: dict[str, str] = {
    "system_health": "observe",
    "test_mode": "observe",
    "list_dialogs": "observe",
    "read_text": "observe",
    "get_control": "observe",
    "find_elements": "observe",
    "show_panel": "view",
    "restore_view": "view",
    "click_element": "view",
    "load_feg_register": "act",
    "load_alignment_file": "act",
    "gun_flash": "act",
    "select_item": "act",
}

#: The server's levels, lowest ``L1``: a flash needs one of these.
FLASH_LEVELS: tuple[str, ...] = ("L3", "L4")
_END_STATES = ("failed", "error", "refused")
_TOKEN = re.compile(r'token="?([A-Za-z0-9_-]{6,})')
_REPLY_KEEP = 1500


class GuiFailed(AdapterError):
    """A GUI action did not do what it was asked: the server said so, or it never finished."""


class GuiRefused(SafetyError):
    """A GUI action refused before it sent what would change anything."""


class GuiNeedsPerson(SafetyError):
    """The server asks a person to confirm; the action stopped without confirming."""

    def __init__(self, message: str, token: str | None = None) -> None:
        super().__init__(message)
        self.token = token


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _maybe_json(text: str) -> dict[str, Any] | None:
    try:
        value = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return None
    return value if isinstance(value, dict) else None


def _json(tool: str, text: str) -> dict[str, Any]:
    value = _maybe_json(text)
    if value is None:
        raise GuiFailed(f"{tool}: expected a JSON object, got {text[:200]!r}")
    return value


def _bool(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and value in (0, 1):
        return bool(value)
    if isinstance(value, str) and value.strip().lower() in ("true", "false", "1", "0"):
        return value.strip().lower() in ("true", "1")
    return None


def _confirmation(status: str, text: str, reply: dict[str, Any] | None) -> str | None:
    """The token of a reply that asks for a person's confirmation, ``""`` if it gives none."""
    token = (reply or {}).get("token")
    if not token:
        found = _TOKEN.search(text)
        token = found.group(1) if found else None
    if token or "confirm" in status.lower() or "CONFIRMATION NEEDED" in text.upper():
        return str(token or "")
    return None


# -- the client -------------------------------------------------------------------------------


class McpHttpTransport:
    """An MCP session over streamable HTTP.

    Opens on the first call: ``initialize``, then ``notifications/initialized``. The session id
    the server returns is sent back on every request. The token is sent as a bearer header and
    appears in no message, record or ``repr``.
    """

    def __init__(
        self,
        url: str,
        token: str,
        *,
        timeout_s: float = 120.0,
        server_version: str | None = None,
        client_name: str = "autoacem",
    ) -> None:
        if not token:
            raise ConfigError("the GUI server needs a token")
        self.url = url
        self._token = token
        self.timeout_s = float(timeout_s)
        self.expected_version = server_version
        self.client_name = client_name
        self.session_id: str | None = None
        #: What the server said it is at ``initialize`` (``name``, ``version``): the record of
        #: which server the client spoke to.
        self.server_info: dict[str, Any] | None = None
        self._n = 0

    def __repr__(self) -> str:
        return f"McpHttpTransport({self.url!r}, token=<hidden>)"

    def _post(self, payload: dict[str, Any]) -> dict[str, Any] | None:
        headers = {
            "Authorization": f"Bearer {self._token}",
            "Accept": "application/json, text/event-stream",
            "Content-Type": "application/json",
        }
        if self.session_id:
            headers["Mcp-Session-Id"] = self.session_id
        request = urllib.request.Request(
            self.url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST"
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_s) as reply:
                body = reply.read()
                sid = reply.headers.get("mcp-session-id")
                ctype = reply.headers.get("content-type", "")
        except urllib.error.HTTPError as exc:
            said = exc.read()[:300].decode("utf-8", errors="replace")
            raise GuiFailed(f"the GUI server answered HTTP {exc.code}: {said}") from None
        except (urllib.error.URLError, OSError) as exc:
            raise GuiFailed(f"the GUI server at {self.url} did not answer: {exc}") from None
        if sid:
            self.session_id = sid
        if not body:
            return None
        text = body.decode("utf-8", errors="replace")
        try:
            if ctype.startswith("text/event-stream"):
                messages = [
                    json.loads(line[5:]) for line in text.splitlines() if line.startswith("data:")
                ]
                return next(
                    (m for m in messages if "result" in m or "error" in m),
                    messages[-1] if messages else None,
                )
            return json.loads(text)
        except json.JSONDecodeError as exc:
            raise GuiFailed(
                f"the GUI server sent something that is not JSON: {text[:200]!r}"
            ) from exc

    def rpc(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        self._n += 1
        payload = {"jsonrpc": "2.0", "id": self._n, "method": method, "params": params or {}}
        reply = self._post(payload)
        if not reply:
            raise GuiFailed(f"{method}: the GUI server sent no reply")
        if "error" in reply:
            raise GuiFailed(f"{method}: {reply['error']}")
        return reply.get("result") or {}

    def open(self) -> dict[str, Any]:
        """Start the session; refuse a server whose version is not the one pinned."""
        from .. import __version__

        info = self.rpc(
            "initialize",
            {
                "protocolVersion": MCP_PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": {"name": self.client_name, "version": __version__},
            },
        )
        self._post({"jsonrpc": "2.0", "method": "notifications/initialized"})
        self.server_info = dict(info.get("serverInfo") or {})
        version = self.server_info.get("version")
        if self.expected_version is not None and version != self.expected_version:
            raise GuiRefused(
                f"the GUI server reports version {version!r}; this client was checked against "
                f"{self.expected_version!r} (gui.server_version)"
            )
        return info

    def tools(self) -> list[str]:
        """The server's own tool names (``tools/list``)."""
        if self.server_info is None:
            self.open()
        return [str(t.get("name")) for t in self.rpc("tools/list").get("tools", [])]

    def __call__(self, tool: str, arguments: dict[str, Any]) -> str:
        if self.server_info is None:
            self.open()
        result = self.rpc("tools/call", {"name": tool, "arguments": arguments})
        text = "\n".join(
            str(item.get("text", ""))
            for item in result.get("content", [])
            if item.get("type") == "text"
        )
        if result.get("isError"):
            raise GuiFailed(f"{tool}: the GUI server reports an error: {text[:300]}")
        return text


# -- results ----------------------------------------------------------------------------------


@dataclass(frozen=True)
class GuiHealth:
    """``system_health``: the level the server allows now, and its whole reply."""

    level: str | None
    raw: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class GunPanel:
    """The cold FEG's panel: the lines worth keeping, and whether a flash is advised."""

    lines: tuple[str, ...]
    advised: bool | None
    advised_raw: Any = None

    def text(self) -> str:
        """The panel in one line."""
        return " | ".join(self.lines)


@dataclass(frozen=True)
class GuiProcedure:
    """A multi-step GUI action that finished: its tool, how many calls it took, the last reply."""

    tool: str
    status: str
    steps: int
    reply: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class TableauExposure:
    """The corrector GUI's tableau exposure before and after a set, as its list reads."""

    before: str
    now: str


# -- the actions ------------------------------------------------------------------------------


class Gui:
    """The trial's GUI actions over a transport, each call behind ``before_call``.

    ``calls`` records every call: when, which tool, its arguments, how it is booked
    (:data:`TOOL_KINDS`), and the reply's start or the error. The step layer writes it to the
    step log.
    """

    def __init__(
        self,
        transport: GuiTransport,
        config: GuiMcpConfig | None = None,
        *,
        before_call: Callable[[], None] | None = None,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        from ..config import GuiMcpConfig

        self._transport = transport
        self.config = config if config is not None else GuiMcpConfig(kind="twin")
        self._before_call = before_call
        self._sleep = sleep
        self._clock = clock
        self.calls: list[dict[str, Any]] = []

    @property
    def names(self) -> GuiNamesConfig:
        return self.config.names

    @property
    def server_info(self) -> dict[str, Any] | None:
        """What the server said it is, when the transport knows."""
        return getattr(self._transport, "server_info", None)

    def _call(self, tool: str, arguments: dict[str, Any] | None = None) -> str:
        args = dict(arguments or {})
        kind = TOOL_KINDS.get(tool, "act")
        if tool == "gun_flash" and not args.get("go"):
            kind = "observe"  # the flash's plan
        entry: dict[str, Any] = {"at": _now(), "tool": tool, "args": args, "kind": kind}
        try:
            if self._before_call is not None:
                self._before_call()
            text = self._transport(tool, args)
        except Exception as exc:
            entry["error"] = f"{type(exc).__name__}: {exc}"
            self.calls.append(entry)
            raise
        entry["reply"] = text[:_REPLY_KEEP]
        self.calls.append(entry)
        return text

    # -- reads ------------------------------------------------------------------------------

    def health(self) -> GuiHealth:
        """The server's health: ``max_level_now`` is the highest tool level it allows now."""
        reply = _json("system_health", self._call("system_health"))
        level = reply.get("max_level_now")
        return GuiHealth(level=None if level is None else str(level), raw=reply)

    def wait_for_level(self, levels: tuple[str, ...] = FLASH_LEVELS) -> str:
        """Wait until the server allows one of ``levels``; return the level."""
        deadline = self._clock() + self.config.level_wait_s
        while True:
            level = self.health().level
            if level in levels:
                return str(level)
            if self._clock() + self.config.level_period_s > deadline:
                raise GuiFailed(
                    f"the GUI server stayed at {level}, below {'/'.join(levels)}, for "
                    f"{self.config.level_wait_s:g} s (it rises again after a time without errors)"
                )
            self._sleep(self.config.level_period_s)

    def dialogs(self) -> str:
        """The dialogs open on the control PC, as the server lists them."""
        return self._call("list_dialogs").strip()

    def gun_panel(self) -> GunPanel:
        """The cold FEG's panel lines and the flash-advised bit."""
        names = self.names
        text = self._call("read_text", {"window": names.gun_window, "max_chars": 2500})
        keep = re.compile(r"^Text: .*" + names.gun_line, re.IGNORECASE)
        lines = tuple(
            line.strip()[len("Text: ") :] for line in text.splitlines() if keep.search(line)
        )
        raw = _json("get_control", self._call("get_control", {"name": names.flash_advised_control}))
        value = raw.get("value")
        return GunPanel(lines=lines, advised=_bool(value), advised_raw=value)

    # -- multi-step actions -----------------------------------------------------------------

    def _procedure(self, tool: str, arguments: dict[str, Any], steps: int) -> GuiProcedure:
        """Call ``tool`` one step at a time until it reports success."""
        for step in range(1, steps + 1):
            text = self._call(tool, arguments)
            reply = _maybe_json(text)
            status = str((reply or {}).get("status", ""))
            if status == "success":
                return GuiProcedure(tool, status, step, reply or {})
            if status in _END_STATES or (reply is None and text.lstrip().startswith("ERROR")):
                raise GuiFailed(f"{tool} {status or 'error'}: {text[:600]}")
            token = _confirmation(status, text, reply)
            if token is not None:
                raise GuiNeedsPerson(
                    f"{tool} asks a person to confirm (token {token or 'none'}); not confirmed "
                    "here: a person confirms it, never the agent",
                    token or None,
                )
            self._sleep(self.config.step_period_s)
        raise GuiFailed(f"{tool} did not finish in {steps} steps")

    def load_feg_register(self, register: str) -> GuiProcedure:
        """Load and Set a FEG register in the TEM UI. The Set can unblank the beam:
        the caller closes the valves before and blanks after."""
        if not register.strip():
            raise GuiRefused("load_feg_register needs a register name")
        return self._procedure(
            "load_feg_register",
            {"register": register, "go": True, "step": ""},
            self.config.register_steps,
        )

    def load_alignment(self, name: str) -> GuiProcedure:
        """Reload a TEM UI alignment file, all parts, which also reloads the corrector.
        It never saves or changes a file. The corrector ledger's
        rebase that follows is the caller's (``autoacem corrector rebase``)."""
        if not name.strip():
            raise GuiRefused("load_alignment needs an alignment file name")
        return self._procedure(
            "load_alignment_file",
            {"alignment_file": name, "go": True, "step": ""},
            self.config.alignment_steps,
        )

    def flash_gun(self) -> GuiProcedure:
        """Flash the cold FEG, never self-confirmed.

        The caller has blanked the beam and closed the column valves through ``autoacem tem``;
        the server's own check refuses a flash with them open. Refused below L3. The vacuum
        panel goes on screen first, because the check reads it and it is stale off screen; the
        view is restored at the end, whatever happened.
        """
        cfg = self.config
        self._call("test_mode")  # the server's mode, for the record
        level = self.health().level
        if level not in FLASH_LEVELS:
            raise GuiRefused(
                f"the GUI server allows {level} now and a flash is L3: wait for the level "
                "(it rises again after a time without errors)"
            )
        self._call("show_panel", {"panel": self.names.vacuum_panel})
        try:
            self._sleep(cfg.flash_settle_s)
            for _ in range(cfg.flash_plan_checks):
                plan = self._call("gun_flash", {"go": False})
                if "close them first" not in plan and "no fresh instrument reading" not in plan:
                    break
                self._sleep(cfg.step_period_s)
            else:
                raise GuiFailed(
                    f"the flash check still reads the column valves open after "
                    f"{cfg.flash_plan_checks} looks: close them (autoacem tem valves close)"
                )
            retries = 0
            for step in range(1, cfg.flash_steps + 1):
                out = self._call("gun_flash", {"go": True})
                reply = _maybe_json(out)
                status = str((reply or {}).get("status", ""))
                stale = status == "failed" and "close them first" in out
                if stale and retries < cfg.flash_stale_retries:
                    retries += 1  # a stale reading of the valves: wait for a fresh one
                    self._sleep(cfg.flash_settle_s)
                    continue
                if status == "success":
                    return GuiProcedure("gun_flash", status, step, reply or {})
                if status in _END_STATES or out.startswith(("ERROR", "EXCEPTION")):
                    said = (reply or {}).get("result") or (reply or {}).get("reason") or out
                    raise GuiFailed(f"gun_flash {status or 'error'}: {str(said)[:300]}")
                token = _confirmation(status, out, reply)
                if token is not None:
                    raise GuiNeedsPerson(
                        f"gun_flash asks a person to confirm (token {token or 'none'}); not "
                        "confirmed here: a person confirms it, never the agent",
                        token or None,
                    )
                self._sleep(cfg.step_period_s)
            raise GuiFailed(f"gun_flash did not finish in {cfg.flash_steps} steps")
        finally:
            # A refusal here (the E-stop) is in ``calls``; the action's own outcome wins.
            with contextlib.suppress(Exception):
                self._call("restore_view")

    # -- the corrector GUI's tableau exposure ------------------------------------------------

    def _exposure_box(self) -> tuple[str, str]:
        """The exposure list's element id and its value. The list exists only while the
        Tableau tab is shown, so the tab is selected (a view change) when it is missing."""
        names = self.names
        window = names.corrector_window
        aid = re.escape(names.tableau_exposure_aid)
        combo = re.compile(
            rf"^\[([0-9.]+)\] ComboBox value='([^']*)' aid=\S*\.{aid}\b",
            re.MULTILINE,
        )
        text = ""
        for attempt in range(2):
            text = self._call(
                "find_elements", {"window": window, "control_type": "ComboBox", "max_results": 30}
            )
            found = combo.search(text)
            if found:
                return found.group(1), found.group(2)
            if attempt == 0:
                tab = names.tableau_tab
                tabs = self._call(
                    "find_elements",
                    {
                        "window": window,
                        "name_regex": f"^{re.escape(tab)}$",
                        "control_type": "TabItem",
                        "max_results": 3,
                    },
                )
                item = re.search(rf"^\[([0-9.]+)\] TabItem '{re.escape(tab)}'", tabs, re.MULTILINE)
                if not item:
                    break
                self._call(
                    "click_element",
                    {
                        "window": window,
                        "element_id": item.group(1),
                        "expect_type": "TabItem",
                        "expect_name": tab,
                    },
                )
        raise GuiFailed(f"no tableau exposure list in the corrector GUI ({text[:200]!r})")

    def tableau_exposure(self) -> str:
        """The tableau exposure the corrector GUI's list shows, e.g. ``'0.7 s'``."""
        return self._exposure_box()[1]

    def set_tableau_exposure(self, seconds: float) -> TableauExposure:
        """Choose the tableau exposure in the corrector GUI's list and read it back.

        The list holds tenths of a second, so a value between two of them is refused rather
        than rounded.
        """
        if not math.isfinite(seconds) or seconds <= 0.0:
            raise GuiRefused(f"a tableau exposure must be a positive number of seconds: {seconds}")
        if abs(round(seconds, 1) - seconds) > 1e-9:
            raise GuiRefused(f"the tableau exposure list holds tenths of a second: {seconds:g} s")
        item = f"{seconds:.1f} s"
        element, before = self._exposure_box()
        if before != item:
            text = self._call(
                "select_item",
                {"window": self.names.corrector_window, "element_id": element, "item": item},
            )
            token = _confirmation("", text, _maybe_json(text))
            if token is not None:
                raise GuiNeedsPerson(
                    f"the tableau exposure list asks a person to confirm; not confirmed here "
                    f"({text[:200]!r})",
                    token or None,
                )
        _, now = self._exposure_box()
        if now != item:
            raise GuiFailed(f"asked the tableau exposure for {item}; it reads {now!r}")
        return TableauExposure(before=before, now=now)


# -- building one from the site config --------------------------------------------------------


def read_token(config: GuiMcpConfig) -> str:
    """The bearer token: the environment variable, else the token file. Never printed."""
    if os.environ.get(config.token_env):
        return os.environ[config.token_env]
    if config.token_file is not None:
        path = Path(config.token_file).expanduser()
        try:
            return path.read_text(encoding="utf-8").strip()
        except OSError as exc:
            raise ConfigError(f"gui: cannot read the token file {path}: {exc.strerror}") from None
    raise ConfigError(f"gui: no token: set {config.token_env} or gui.token_file")


def create_gui(
    config: GuiMcpConfig,
    *,
    before_call: Callable[[], None] | None = None,
    microscope: Any = None,
    corrector: Any = None,
) -> Gui:
    """The GUI the config names: the MCP client, or the twin's stand-in.

    ``microscope`` and ``corrector`` are the twin's: the stand-in reads the twin's valves,
    unblanks it as a register Set does, and resets the fake corrector on an alignment reload.
    """
    if config.kind == "twin":
        from .gui_twin import TwinGuiServer

        server = TwinGuiServer(microscope=microscope, corrector=corrector, names=config.names)
        return Gui(server, config, before_call=before_call)
    transport = McpHttpTransport(
        str(config.url),
        read_token(config),
        timeout_s=config.timeout_s,
        server_version=config.server_version,
    )
    return Gui(transport, config, before_call=before_call)


__all__ = [
    "FLASH_LEVELS",
    "MCP_PROTOCOL_VERSION",
    "TOOL_KINDS",
    "Gui",
    "GuiFailed",
    "GuiHealth",
    "GuiNeedsPerson",
    "GuiProcedure",
    "GuiRefused",
    "GuiTransport",
    "GunPanel",
    "McpHttpTransport",
    "TableauExposure",
    "create_gui",
    "read_token",
]
