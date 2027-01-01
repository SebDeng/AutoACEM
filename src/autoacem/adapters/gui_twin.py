"""A stand-in for the control PC's GUI server: its tools, answered from the twin.

For the tests and for rehearsing a trial's GUI steps on the twin, never for physics. It answers
in the shapes ``adapters.gui`` reads. What it changes:

* **A FEG register's Set unblanks the beam.** It changes neither the optical mode nor the valves.
* **An alignment reload resets the corrector** to its starting state: the twin's own, which is
  part of its probe, and the fake gateway's if one was passed.
* **The flash's check reads the twin's valves** and refuses while they are open ("close them
  first"); ``stale_reads`` makes its first answers say "no fresh instrument reading yet", as
  a server's can just after a close. A flash clears "flashing advised".
* **The gun panel reads the twin's cold FEG** where it falls (DESIGN §3.46, ``cold_feg``): the
  extractor, the emission, the beam current and the gun lens as the twin has them now, and "Low
  T flashing is advised" below the emission threshold; a flash restores the gun
  (``TwinMicroscope.flash_gun``). Elsewhere, the panel's fixed words and the ``advised`` knob.
* **An unknown control name drops the level to L1**, as an error on a server does.
* **The tableau exposure list exists only while the Tableau tab is shown.**

``confirm`` names tools that ask a person to confirm instead of running, to test that nothing is
self-confirmed. A procedure takes ``steps`` calls to finish.

**The column's states** (DESIGN §3.37): a twin passed as ``microscope`` may hold states its doors
set (``set_gui``, ``set_gun``), and these answer over the server's own knobs: the health level,
the dialogs open, the tools that ask a person, the stale reads to come, the gun panel's emission
and advice, and a flash that fails its check.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from ..instrument.microscope import VALVES_CLOSED
from . import twin_actions

if TYPE_CHECKING:
    from ..config import GuiNamesConfig

#: The items the tableau exposure list offers (tenths of a second).
EXPOSURES: tuple[str, ...] = tuple(f"{t / 10:.1f} s" for t in range(1, 21))
_COMBO_ID = "1.2"
_OTHER_COMBO_ID = "1.1"
_TAB_ID = "1.3"


def _ok(**extra: Any) -> str:
    return json.dumps({"status": "success", **extra})


class TwinGuiServer:
    """``(tool, arguments) -> text``, like an MCP session with a server."""

    def __init__(
        self,
        microscope: Any = None,
        corrector: Any = None,
        *,
        names: GuiNamesConfig | None = None,
        level: str = "L3",
        advised: bool = True,
        steps: int = 2,
        stale_reads: int = 0,
        confirm: tuple[str, ...] = (),
        exposure: str = "0.7 s",
        tableau_shown: bool = True,
    ) -> None:
        from ..config import GuiNamesConfig

        self.microscope = microscope
        self.corrector = corrector
        self.names = names if names is not None else GuiNamesConfig()
        self.level = level
        self.advised = advised
        self.steps = int(steps)
        self.stale_reads = int(stale_reads)
        self.confirm = tuple(confirm)
        self.exposure = exposure
        self.tableau_shown = tableau_shown
        self.register: str | None = None
        self.alignment: str | None = None
        self.panel: str | None = None
        self.flashes = 0
        #: The panel's words where the twin's gun does not fall (no twin, or cold_feg off).
        self.emission_ua = 4.2
        #: Every call, as the server's audit log would keep it.
        self.log: list[tuple[str, dict[str, Any]]] = []
        self._progress: dict[str, int] = {}

    def __call__(self, tool: str, arguments: dict[str, Any]) -> str:
        self.log.append((tool, dict(arguments)))
        self._take_states()
        handler = getattr(self, f"_tool_{tool}", None)
        if handler is None:
            from .gui import GuiFailed

            raise GuiFailed(f"{tool}: the GUI server reports an error: Unknown tool: {tool}")
        return handler(**arguments)

    # -- helpers ----------------------------------------------------------------------------

    def _states(self) -> Any:
        """The twin's column states (DESIGN §3.37), or ``None`` without a twin that holds them."""
        return getattr(self.microscope, "_states", None)

    def _take_states(self) -> None:
        """What the twin's doors set answers over this server's own knobs."""
        states = self._states()
        if states is None:
            return
        if states.gui_level is not None:
            self.level = states.gui_level
        if states.gui_stale_reads > 0:
            self.stale_reads += states.gui_stale_reads
            states.gui_stale_reads = 0
        if states.flash_advised is not None:
            self.advised = states.flash_advised
        if states.emission_ua is not None:
            self.emission_ua = states.emission_ua

    def _gun(self) -> dict[str, Any] | None:
        """The twin's gun as its panel shows it now (DESIGN §3.46), or ``None`` where it does
        not fall and the panel keeps its fixed words."""
        reading = getattr(self.microscope, "gun_reading", None)
        return None if reading is None else reading()

    def _valves_closed(self) -> bool:
        if self.microscope is None:
            return True
        return self.microscope.get_column_valves() == VALVES_CLOSED

    def _step(self, tool: str, go: bool) -> str | None:
        """``None`` once the procedure's last step ran, else an in-progress reply."""
        states = self._states()
        asks = self.confirm + (tuple(states.gui_needs_person) if states is not None else ())
        if tool in asks:
            return json.dumps(
                {"status": "confirmation_required", "token": "twin0confirm", "tool": tool}
            )
        if not go:
            return json.dumps({"status": "plan", "tool": tool})
        done = self._progress.get(tool, 0) + 1
        if done < self.steps:
            self._progress[tool] = done
            return json.dumps({"status": "in_progress", "step": done, "of": self.steps})
        self._progress.pop(tool, None)
        return None

    # -- reads ------------------------------------------------------------------------------

    def _tool_system_health(self) -> str:
        return json.dumps({"max_level_now": self.level, "errors_last_10_min": 0})

    def _tool_test_mode(self) -> str:
        return json.dumps({"test_mode": False, "mode": "user"})

    def _tool_list_dialogs(self) -> str:
        states = self._states()
        if states is not None and states.gui_dialogs:
            return "\n".join(f"Dialog: {d}" for d in states.gui_dialogs)
        return "no dialogs open"

    def _tool_read_text(self, window: str, max_chars: int = 2500) -> str:
        if window != self.names.gun_window:
            return f"ERROR: no window {window!r}"
        gun = self._gun()
        if gun is not None:
            lens = getattr(self.microscope, "get_gun_lens", None)
            lines = [
                f"Window: {window}",
                f"Text: Extractor {gun['extractor_v']:.0f} V",
                f"Text: Emission {gun['emission_ua']:.1f} µA",
                f"Text: Beam current {gun['beam_current_na']:.1f} nA",
                *([] if lens is None else [f"Text: Gun lens {lens():g}"]),
                "Text: Operate",
            ]
            if gun["advised"]:
                lines.append("Text: Low T flashing is advised")
            return "\n".join(lines)[:max_chars]
        lines = [
            f"Window: {window}",
            "Text: Extractor 4350 V",
            f"Text: Emission {self.emission_ua:.1f} µA",
            "Text: Gun lens 2.48",
            "Text: Operate",
        ]
        if self.advised:
            lines.append("Text: Flashing advised")
        return "\n".join(lines)[:max_chars]

    def _tool_get_control(self, name: str) -> str:
        if name != self.names.flash_advised_control:
            self.level = "L1"  # an error lowers the level the server allows
            return f"ERROR: unknown control {name!r}"
        gun = self._gun()
        advised = self.advised if gun is None else bool(gun["advised"])
        return json.dumps({"name": name, "value": advised})

    def _tool_find_elements(
        self,
        window: str,
        control_type: str = "",
        max_results: int = 30,
        name_regex: str = "",
    ) -> str:
        if window != self.names.corrector_window:
            return f"ERROR: no window {window!r}"
        if control_type == "TabItem":
            return f"[{_TAB_ID}] TabItem '{self.names.tableau_tab}'"
        rows = [f"[{_OTHER_COMBO_ID}] ComboBox value='Standard' aid=Window.otherList"]
        if self.tableau_shown:
            rows.append(
                f"[{_COMBO_ID}] ComboBox value='{self.exposure}' "
                f"aid=Window.{self.names.tableau_exposure_aid}"
            )
        return "\n".join(rows[:max_results])

    # -- view changes -----------------------------------------------------------------------

    def _tool_show_panel(self, panel: str) -> str:
        self.panel = panel
        return _ok(shown=panel)

    def _tool_restore_view(self) -> str:
        self.panel = None
        return _ok()

    def _tool_click_element(
        self, window: str, element_id: str, expect_type: str = "", expect_name: str = ""
    ) -> str:
        if element_id == _TAB_ID:
            self.tableau_shown = True
            return _ok(clicked=expect_name)
        return f"ERROR: no element {element_id}"

    # -- actions ----------------------------------------------------------------------------

    def _tool_select_item(self, window: str, element_id: str, item: str) -> str:
        if "select_item" in self.confirm:
            return "CONFIRMATION NEEDED: token=twin0confirm"
        if element_id != _COMBO_ID or not self.tableau_shown:
            return f"ERROR: no element {element_id}"
        if item not in EXPOSURES:
            return f"ERROR: {item!r} is not in the list"
        self.exposure = item
        return _ok(selected=item)

    def _spend(self, cost: Callable[[Any], float]) -> None:
        """What a GUI action takes on the column, charged to the twin's clock when the twin times
        its actions (DESIGN §3.43); ``cost`` reads it from the twin's facts. Nothing without a
        twin behind the GUI."""
        twin = self.microscope
        times = getattr(twin, "_times_actions", None)
        if twin is None or times is None or not times():
            return
        twin._spend_action(cost(twin.facts))

    def _apply_register(self, register: str) -> None:
        """What the register's Set puts on the column where a record says it (DESIGN §3.45): its
        spot, gun lens and C2 aperture, on a twin whose beam current follows them."""
        twin = self.microscope
        models = getattr(twin, "models", None)
        if twin is None or models is None or not models.on("illumination_current"):
            return
        settings = twin.facts.value("register.settings").get(register)
        if not settings:
            return
        if "spot" in settings:
            twin.set_spot_size_index(int(settings["spot"]))
        if "gun_lens" in settings:
            twin.set_gun_lens(float(settings["gun_lens"]))
        if "C2" in settings and str(settings["C2"]) in twin.get_aperture("C2").available:
            twin.set_aperture("C2", str(settings["C2"]))

    def _tool_load_feg_register(self, register: str, go: bool = False, step: str = "") -> str:
        pending = self._step("load_feg_register", go)
        if pending is not None:
            return pending
        self.register = register
        self._spend(lambda facts: twin_actions.register_s(facts, register))
        self._apply_register(register)
        if self.microscope is not None:
            self.microscope.unblank_beam()  # the Set unblanks
        return _ok(result=f"register {register} loaded and Set")

    def _tool_load_alignment_file(
        self, alignment_file: str, go: bool = False, step: str = ""
    ) -> str:
        pending = self._step("load_alignment_file", go)
        if pending is not None:
            return pending
        self.alignment = alignment_file
        self._spend(lambda facts: float(facts.value("time.gui.alignment_s")))
        reload = getattr(self.microscope, "reload_alignment", None)
        if reload is not None:
            reload()  # the twin's own corrector goes back to its start (DESIGN §3.35)
        if self.corrector is not None:
            from ..corrector.fake import DEFAULT_STATE

            self.corrector.load(DEFAULT_STATE)
        return _ok(result=f"{alignment_file}: all parts applied\nLast loaded: {alignment_file}")

    def _tool_gun_flash(self, go: bool = False, step: str = "") -> str:
        if not go and self.stale_reads > 0:
            self.stale_reads -= 1
            return "plan: no fresh instrument reading yet"
        if not self._valves_closed():
            if not go:
                return "plan: the column valves are open: close them first"
            return json.dumps(
                {"status": "failed", "reason": "the column valves are open: close them first"}
            )
        if not go:
            return "plan: flash the gun (the column valves are closed)"
        pending = self._step("gun_flash", go)
        if pending is not None:
            return pending
        states = self._states()
        if states is not None and states.flash_fails:
            return json.dumps(
                {"status": "failed", "reason": "the flash did not run: its check failed"}
            )
        self._spend(lambda facts: float(facts.value("time.gui.flash_s")))
        flash = getattr(self.microscope, "flash_gun", None)
        if flash is not None:
            flash()  # the twin's gun comes back (DESIGN §3.46)
        self.flashes += 1
        self.advised = False
        self.emission_ua = 6.0
        if states is not None:
            states.flash_advised = False
            states.emission_ua = None
        return _ok(result="flashed")


__all__ = ["EXPOSURES", "TwinGuiServer"]
