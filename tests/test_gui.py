"""The GUI interface (DESIGN §3.33): its actions on the twin's stand-in, the E-stop, the client."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from autoacem.adapters.gui import (
    Gui,
    GuiFailed,
    GuiNeedsPerson,
    GuiRefused,
    McpHttpTransport,
    create_gui,
    read_token,
)
from autoacem.adapters.gui_twin import TwinGuiServer
from autoacem.config import GuiMcpConfig, SiteConfig, create_microscope, load_config
from autoacem.corrector.fake import DEFAULT_STATE, FakeGateway
from autoacem.errors import ConfigError
from autoacem.instrument.microscope import VALVES_CLOSED
from autoacem.tem.door import Door, EStopEngaged

REPO = Path(__file__).resolve().parents[1]
#: No waits: every pause the actions make is a sleep this suite skips.
FAST = GuiMcpConfig(
    kind="twin", step_period_s=0.0, flash_settle_s=0.0, level_period_s=0.0, level_wait_s=0.0
)


@pytest.fixture
def mic():
    microscope = create_microscope(load_config(REPO / "configs" / "twin.yaml"))
    microscope.set_column_valves(False)
    microscope.blank_beam()
    return microscope


def _gui(server: TwinGuiServer, config: GuiMcpConfig = FAST, **kw) -> Gui:
    return Gui(server, config, sleep=lambda s: None, **kw)


# -- reads ------------------------------------------------------------------------------------


def test_health_and_the_gun_panel_read_as_the_trial_read_them(mic) -> None:
    gui = _gui(TwinGuiServer(mic))
    assert gui.health().level == "L3"
    panel = gui.gun_panel()
    # The twin's cold FEG, 4.5 h after its flash (DESIGN §3.46): no advice yet.
    gun = mic.gun_reading()
    assert panel.advised is False and gun["advised"] is False
    assert panel.lines == (
        "Extractor 3954 V",
        f"Emission {gun['emission_ua']:.1f} µA",
        f"Beam current {gun['beam_current_na']:.1f} nA",
        "Operate",
    )
    assert panel.text().startswith("Extractor 3954 V | ")
    assert [c["kind"] for c in gui.calls] == ["observe", "observe", "observe"]


def test_without_a_falling_gun_the_panel_keeps_its_words() -> None:
    config = load_config(REPO / "configs" / "twin.yaml")
    backend = config.backend.model_copy(update={"models": {"cold_feg": False}})
    mic = create_microscope(config.model_copy(update={"backend": backend}))
    panel = _gui(TwinGuiServer(mic)).gun_panel()
    assert panel.advised is True
    assert panel.lines == ("Extractor 4350 V", "Emission 4.2 µA", "Operate", "Flashing advised")


def test_waiting_for_the_level_gives_up_with_its_reason(mic) -> None:
    clock = iter(range(1000))
    config = FAST.model_copy(update={"level_wait_s": 30.0, "level_period_s": 10.0})
    server = TwinGuiServer(mic, level="L1")
    gui = Gui(server, config, sleep=lambda s: None, clock=lambda: next(clock))
    with pytest.raises(GuiFailed, match="stayed at L1, below L3/L4"):
        gui.wait_for_level()
    assert _gui(TwinGuiServer(mic)).wait_for_level() == "L3"


# -- multi-step actions -----------------------------------------------------------------------


def test_a_register_load_steps_to_success_and_its_set_unblanks(mic) -> None:
    server = TwinGuiServer(mic, steps=3)
    gui = _gui(server)
    done = gui.load_feg_register("300kV-STEM")
    assert (done.status, done.steps) == ("success", 3)
    assert server.register == "300kV-STEM"
    assert not mic.is_beam_blanked()  # as on the column: the caller blanks after
    assert mic.get_column_valves() == VALVES_CLOSED
    assert all(c["kind"] == "act" for c in gui.calls)


def test_a_register_load_that_never_finishes_fails_after_its_steps(mic) -> None:
    gui = _gui(TwinGuiServer(mic, steps=99), FAST.model_copy(update={"register_steps": 4}))
    with pytest.raises(GuiFailed, match="did not finish in 4 steps"):
        gui.load_feg_register("300kV-TEM")
    assert len(gui.calls) == 4


def test_a_failed_status_stops_at_once() -> None:
    def server(tool, args):
        return json.dumps({"status": "refused", "reason": "not in this mode"})

    gui = _gui(server)
    with pytest.raises(GuiFailed, match="load_feg_register refused"):
        gui.load_feg_register("300kV-TEM")
    assert len(gui.calls) == 1


def test_a_reply_asking_for_confirmation_is_never_confirmed(mic) -> None:
    server = TwinGuiServer(mic, confirm=("load_alignment_file",))
    gui = _gui(server)
    with pytest.raises(GuiNeedsPerson, match="a person confirms it") as caught:
        gui.load_alignment("300kV-routine")
    assert caught.value.token == "twin0confirm"
    assert [t for t, _ in server.log] == ["load_alignment_file"]  # no confirm_action sent
    assert server.alignment is None


def test_an_alignment_reload_resets_the_fake_corrector(mic) -> None:
    corrector = FakeGateway()
    corrector("correctAberration", {"name": "C1", "value": [20e-9]}, 5.0)
    assert corrector.state["C1"] != DEFAULT_STATE["C1"]
    done = _gui(TwinGuiServer(mic, corrector)).load_alignment("300kV-routine")
    assert done.status == "success"
    assert corrector.state == DEFAULT_STATE


def test_empty_names_are_refused_before_anything_is_sent(mic) -> None:
    server = TwinGuiServer(mic)
    gui = _gui(server)
    with pytest.raises(GuiRefused):
        gui.load_feg_register(" ")
    with pytest.raises(GuiRefused):
        gui.load_alignment("")
    assert server.log == []


# -- the flash --------------------------------------------------------------------------------


def test_a_flash_with_the_valves_closed_runs_and_clears_the_advice(mic) -> None:
    server = TwinGuiServer(mic, stale_reads=2)
    gui = _gui(server)
    done = gui.flash_gun()
    assert done.status == "success" and server.flashes == 1
    assert gui.gun_panel().advised is False
    tools = [t for t, _ in server.log]
    assert tools[:3] == ["test_mode", "system_health", "show_panel"]
    assert tools.count("gun_flash") == 3 + server.steps  # two stale plans, one clear, then go
    assert "restore_view" in tools and server.panel is None
    plans = [c for c in gui.calls if c["tool"] == "gun_flash" and not c["args"]["go"]]
    assert {c["kind"] for c in plans} == {"observe"}


def test_a_flash_with_the_valves_open_is_never_sent(mic) -> None:
    mic.set_column_valves(True)
    server = TwinGuiServer(mic)
    gui = _gui(server, FAST.model_copy(update={"flash_plan_checks": 3}))
    with pytest.raises(GuiFailed, match="still reads the column valves open"):
        gui.flash_gun()
    assert {a.get("go") for t, a in server.log if t == "gun_flash"} == {False}
    assert server.flashes == 0
    assert server.log[-1][0] == "restore_view"


def test_a_flash_below_l3_is_refused(mic) -> None:
    server = TwinGuiServer(mic, level="L2")
    with pytest.raises(GuiRefused, match="allows L2 now"):
        _gui(server).flash_gun()
    assert "gun_flash" not in [t for t, _ in server.log]


def test_a_flash_that_asks_for_confirmation_stops(mic) -> None:
    server = TwinGuiServer(mic, confirm=("gun_flash",))
    with pytest.raises(GuiNeedsPerson):
        _gui(server).flash_gun()
    assert server.flashes == 0 and server.log[-1][0] == "restore_view"


def test_a_stale_valves_failure_is_retried_then_given_up() -> None:
    stale = {"status": "failed", "reason": "the column valves are open: close them first"}
    replies = iter(["plan: ok"] + [json.dumps(stale)] * 5)

    def server(tool, args):
        if tool == "system_health":
            return json.dumps({"max_level_now": "L3"})
        if tool == "gun_flash":
            return next(replies)
        return json.dumps({"status": "success"})

    gui = _gui(server, FAST.model_copy(update={"flash_stale_retries": 2}))
    with pytest.raises(GuiFailed, match="gun_flash failed: the column valves are open"):
        gui.flash_gun()
    assert sum(1 for c in gui.calls if c["tool"] == "gun_flash" and c["args"]["go"]) == 3


# -- the tableau exposure ---------------------------------------------------------------------


def test_the_tableau_exposure_is_set_and_read_back_with_the_tab_hidden(mic) -> None:
    server = TwinGuiServer(mic, tableau_shown=False)
    gui = _gui(server)
    assert gui.set_tableau_exposure(0.5).__dict__ == {"before": "0.7 s", "now": "0.5 s"}
    assert server.exposure == "0.5 s" and server.tableau_shown
    assert "click_element" in [t for t, _ in server.log]
    server.log.clear()
    assert gui.set_tableau_exposure(0.5).before == "0.5 s"
    assert "select_item" not in [t for t, _ in server.log]  # already there: nothing written


@pytest.mark.parametrize("seconds", [0.25, 0.0, -0.5, float("nan")])
def test_a_tableau_exposure_off_the_list_is_refused(mic, seconds) -> None:
    server = TwinGuiServer(mic)
    with pytest.raises(GuiRefused):
        _gui(server).set_tableau_exposure(seconds)
    assert server.log == []


def test_a_tableau_exposure_that_does_not_take_fails(mic) -> None:
    class Sticky(TwinGuiServer):
        def _tool_select_item(self, window, element_id, item):
            return json.dumps({"status": "success"})  # says yes, changes nothing

    with pytest.raises(GuiFailed, match="it reads '0.7 s'"):
        _gui(Sticky(mic)).set_tableau_exposure(0.2)


def test_a_tableau_exposure_that_asks_for_confirmation_stops(mic) -> None:
    server = TwinGuiServer(mic, confirm=("select_item",))
    with pytest.raises(GuiNeedsPerson):
        _gui(server).set_tableau_exposure(0.2)
    assert server.exposure == "0.7 s"


# -- the E-stop -------------------------------------------------------------------------------


def test_the_e_stop_refuses_before_the_first_call(mic, tmp_path) -> None:
    flag = tmp_path / "STOP"
    flag.write_text("operator 10:00", encoding="utf-8")
    server = TwinGuiServer(mic)
    gui = _gui(server, before_call=Door(flag).check)
    with pytest.raises(EStopEngaged):
        gui.load_feg_register("300kV-STEM")
    assert server.log == []
    assert "EStopEngaged" in gui.calls[0]["error"]


def test_the_e_stop_stops_an_action_between_its_steps(mic, tmp_path) -> None:
    flag = tmp_path / "STOP"
    door = Door(flag)
    server = TwinGuiServer(mic, steps=5)

    def check() -> None:
        if len(server.log) == 2:
            flag.write_text("operator", encoding="utf-8")
        door.check()

    with pytest.raises(EStopEngaged):
        _gui(server, before_call=check).load_feg_register("300kV-STEM")
    assert len(server.log) == 2 and server.register is None
    assert mic.is_beam_blanked()  # the Set never ran


def test_a_flash_stopped_by_the_e_stop_sends_nothing_more(mic, tmp_path) -> None:
    flag = tmp_path / "STOP"
    door = Door(flag)
    server = TwinGuiServer(mic)

    def check() -> None:
        if server.panel is not None:  # the vacuum panel is up: the operator stops
            flag.write_text("operator", encoding="utf-8")
        door.check()

    gui = _gui(server, before_call=check)
    with pytest.raises(EStopEngaged):
        gui.flash_gun()
    assert "gun_flash" not in [t for t, _ in server.log]
    assert gui.calls[-1]["tool"] == "restore_view" and "EStopEngaged" in gui.calls[-1]["error"]


# -- building one from the config -------------------------------------------------------------


def test_the_config_block_validates() -> None:
    with pytest.raises(ValueError, match="needs url"):
        GuiMcpConfig()
    assert GuiMcpConfig(url="http://mpc:1/mcp").kind == "mcp-http"
    site = SiteConfig.model_validate(
        {"name": "t", "backend": {"kind": "twin"}, "gui": {"kind": "twin"}}
    )
    assert site.gui is not None and site.gui.names.gun_window == "X-CFEG Control"
    assert SiteConfig.model_validate({"name": "t", "backend": {"kind": "twin"}}).gui is None


def test_the_token_comes_from_the_environment_or_the_file(tmp_path, monkeypatch) -> None:
    monkeypatch.delenv("TEST_GUI_TOKEN", raising=False)
    config = GuiMcpConfig(url="http://mpc:1/mcp", token_env="TEST_GUI_TOKEN")
    with pytest.raises(ConfigError, match="no token"):
        read_token(config)
    file = tmp_path / "token.txt"
    file.write_text("from-file\n", encoding="utf-8")
    assert read_token(config.model_copy(update={"token_file": file})) == "from-file"
    monkeypatch.setenv("TEST_GUI_TOKEN", "from-env")
    assert read_token(config.model_copy(update={"token_file": file})) == "from-env"
    missing = config.model_copy(update={"token_file": tmp_path / "none.txt"})
    monkeypatch.delenv("TEST_GUI_TOKEN")
    with pytest.raises(ConfigError, match="cannot read the token file"):
        read_token(missing)


def test_create_gui_builds_the_twin_and_the_client(mic, monkeypatch) -> None:
    twin = create_gui(GuiMcpConfig(kind="twin"), microscope=mic)
    assert isinstance(twin._transport, TwinGuiServer)
    monkeypatch.setenv("TEST_GUI_TOKEN", "secret-token-value")
    real = create_gui(GuiMcpConfig(url="http://mpc:1/mcp", token_env="TEST_GUI_TOKEN"))
    assert isinstance(real._transport, McpHttpTransport)
    assert "secret-token-value" not in repr(real._transport)


# -- the client against a local server --------------------------------------------------------


class _Server:
    """A minimal MCP endpoint: JSON or event-stream replies, a session id, the token checked."""

    def __init__(self, token: str = "tok-123456", sse: bool = False, version: str = "1.4") -> None:
        self.token, self.sse, self.version = token, sse, version
        self.seen: list[dict] = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args) -> None:  # quiet
                pass

            def do_POST(self) -> None:
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                outer.seen.append(
                    {
                        "body": body,
                        "auth": self.headers.get("Authorization"),
                        "sid": self.headers.get("Mcp-Session-Id"),
                    }
                )
                if self.headers.get("Authorization") != f"Bearer {outer.token}":
                    self.send_response(401)
                    self.end_headers()
                    self.wfile.write(b"bad token")
                    return
                if "id" not in body:  # a notification
                    self.send_response(202)
                    self.end_headers()
                    return
                result = outer.answer(body["method"], body.get("params") or {})
                message = {"jsonrpc": "2.0", "id": body["id"], **result}
                self.send_response(200)
                self.send_header("mcp-session-id", "sid-1")
                if outer.sse:
                    data = f"event: message\ndata: {json.dumps(message)}\n\n".encode()
                    self.send_header("content-type", "text/event-stream")
                else:
                    data = json.dumps(message).encode()
                    self.send_header("content-type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}/mcp"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def answer(self, method: str, params: dict) -> dict:
        if method == "initialize":
            return {"result": {"serverInfo": {"name": "spectra-ultra", "version": self.version}}}
        if method == "tools/list":
            return {"result": {"tools": [{"name": "system_health"}, {"name": "gun_flash"}]}}
        if method == "tools/call":
            name = params["name"]
            if name == "system_health":
                text = '{"max_level_now": "L3"}'
                return {"result": {"content": [{"type": "text", "text": text}]}}
            if name == "broken":
                return {"result": {"isError": True, "content": [{"type": "text", "text": "boom"}]}}
            return {"error": {"code": -32602, "message": f"Unknown tool: {name}"}}
        return {"error": {"code": -32601, "message": method}}

    def close(self) -> None:
        self.httpd.shutdown()


@pytest.mark.parametrize("sse", [False, True])
def test_the_client_opens_a_session_and_calls_a_tool(sse) -> None:
    server = _Server(sse=sse)
    try:
        transport = McpHttpTransport(server.url, server.token, timeout_s=5.0)
        gui = Gui(transport, FAST, sleep=lambda s: None)
        assert gui.health().level == "L3"
        assert gui.server_info == {"name": "spectra-ultra", "version": "1.4"}
        methods = [s["body"]["method"] for s in server.seen]
        assert methods == ["initialize", "notifications/initialized", "tools/call"]
        assert server.seen[0]["sid"] is None and server.seen[2]["sid"] == "sid-1"
        assert {s["auth"] for s in server.seen} == {f"Bearer {server.token}"}
        assert transport.tools() == ["system_health", "gun_flash"]
        assert server.token not in json.dumps(gui.calls)
    finally:
        server.close()


def test_the_client_fails_loudly_and_never_shows_the_token() -> None:
    server = _Server()
    try:
        wrong = McpHttpTransport(server.url, "wrong-token-xyz", timeout_s=5.0)
        with pytest.raises(GuiFailed, match="HTTP 401") as caught:
            wrong("system_health", {})
        assert "wrong-token-xyz" not in str(caught.value)
        good = McpHttpTransport(server.url, server.token, timeout_s=5.0)
        with pytest.raises(GuiFailed, match="reports an error: boom"):
            good("broken", {})
        with pytest.raises(GuiFailed, match="Unknown tool"):
            good("no_such_tool", {})
    finally:
        server.close()


def test_the_client_refuses_a_server_of_another_version() -> None:
    server = _Server(version="2.0")
    try:
        pinned = McpHttpTransport(server.url, server.token, timeout_s=5.0, server_version="1.4")
        with pytest.raises(GuiRefused, match="reports version '2.0'"):
            pinned("system_health", {})
        assert "tools/call" not in [s["body"]["method"] for s in server.seen]
    finally:
        server.close()


def test_the_client_says_when_nothing_answers() -> None:
    transport = McpHttpTransport("http://127.0.0.1:9/mcp", "tok-123456", timeout_s=1.0)
    with pytest.raises(GuiFailed, match="did not answer"):
        transport("system_health", {})
