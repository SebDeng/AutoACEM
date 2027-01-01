"""States the column can be in, as the twin's doors (DESIGN §3.37).

The twin has no faults. It has states, healthy and not, because the column has them: a vacuum
that is not Ready, a high tension that tripped, a gateway that does not answer, a holder other
than the one a trial assumes, an axis that does not arrive. Each door puts the twin in one, and
the twin then behaves as the column does in it, everywhere an operator could look: the TEM
state, the frames and looks (dark without a beam), the tools' own preflights, the GUI's answers,
the CEOS gateway's. Who calls a door is not the twin's business: a test, a person practising, or
a benchmark, which sets a state at a moment it chose: faults are set when a benchmark is designed, never
at random. Left alone, the twin is a healthy column.

The truth keeps what no operator sees: every door with its twin time (``door_log``), and every
write the twin received (``write_log``), each with who made it (``actor``): the operator unless a
caller says otherwise with ``acting_as`` (a benchmark moving the stage as another client, a tool's
injected disturbance). Scoring reads it; the operator never does.
"""

from __future__ import annotations

import contextlib
import dataclasses
import math
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

from ..errors import AdapterError
from ..instrument.microscope import VALVES_CLOSED, VALVES_OPEN
from ..instrument.types import StagePosition

#: The holder's word the twin reads for a single-tilt holder (the double tilt's is "DoubleTilt",
#: ``get_holder_type``).
SINGLE_TILT = "SingleTilt"
#: Who makes a write unless a caller says otherwise (``acting_as``).
OPERATOR = "operator"
#: The stage's axes a door may hold still.
AXES = ("x", "y", "z", "alpha", "beta")
#: What a client reads when the CEOS gateway is not running: its port refuses (the trial's gateway
#: stand-in raises the same, and AutoACEM's own client lets the socket's error through,
#: ``adapters/ceos_rpc.call``).
GATEWAY_REFUSED = (
    10061,
    "No connection could be made because the target machine actively refused it",
)


@dataclass(frozen=True)
class BeamRule:
    """What stops the beam for one kind of acquisition. A high tension away from the config's
    stops every kind (DESIGN §3.37)."""

    #: Closed valves stop it on every world (``"always"``), or only on a world whose STEM beam
    #: needs them (``"world"``: ``beam_needs_valves``; the twin's valves start closed). On a
    #: column a STEM acquisition with the valves closed returns an empty frame. A world without
    #: ``beam_needs_valves`` differs from that only to keep its earlier answers.
    valves: Literal["always", "world"]
    #: The blanker stops it (``"stops"``), or it is an action of the scan generator, which on a
    #: world with ``scan_ignores_blanker`` exposes whatever the blanker reads (``"scan"``).
    blanker: Literal["stops", "scan"]
    #: What the row rests on.
    record: str


#: Whether the beam reaches the specimen, one row per kind of acquisition (DESIGN §3.37, "One
#: rule for whether the beam reaches the specimen"). When it does not, each path returns what it
#: returned dark before this table, and books no dose.
#:
#: No acquisition the twin runs changes what the blanker reads, whether it starts on an open beam
#: or a blanked one. Velox blanks when its scan stops, and the twin has no Velox.
#:
#: Whether a scan from a blanked start is lit is not settled: on a column a blanked acquisition has
#: returned an empty frame, and scans with the blanker reading True have also exposed the specimen.
#: ``scan_ignores_blanker`` chooses the second; off, a blanked scan is dark. A dark frame keeps its
#: baseline (DESIGN §3.37).
BEAM_RULES: dict[str, BeamRule] = {
    # A STEM scan. Where scans ignore the blanker, a blanked one is lit (above).
    "frame": BeamRule("world", "scan", "seen on a column, both ways (above)"),
    # A parked probe. A park can be a region scan (beam_control: region_scan), and such a scan
    # exposes the specimen with the blanker reading True.
    "park": BeamRule("world", "scan", "seen on a column"),
    # A 4D scan. Not tried with the blanker in: how the EMPAD takes the scan over is open. So the
    # blanker stops it.
    "4d": BeamRule("world", "stops", "the twin's own rule"),
    # A stationary probe read by a camera (a diffraction pattern, an EMPAD frame). Not tried with
    # the blanker in, so the blanker stops it.
    "exposure": BeamRule("world", "stops", "the twin's own rule"),
    # The FluCam look in STEM. Not tried with the blanker in, so the blanker stops it. The
    # cameras' looks always need the valves open (DESIGN §3.37).
    "look": BeamRule("always", "stops", "the twin's own rule (DESIGN §3.37)"),
    # A TEM exposure on the FluCam or the Ceta. An operator blanks while the exposure changes, to
    # spare the Ceta, so the blanker stops it.
    "tem_camera": BeamRule("always", "stops", "how a TEM camera is protected"),
    # The screen current. Blanked with the valves closed a column reads a few fA; the twin reads
    # zero.
    "screen": BeamRule("always", "stops", "seen on a column"),
    # A CEOS tableau: the trial's gateway stand-in (trial/twin_tools.py) asks this row.
    "tableau": BeamRule("always", "stops", "the trial gateway stand-in's rule"),
}


@dataclass
class ColumnStates:
    """What the column is doing that no operator asked for. Healthy by default."""

    #: The vacuum's word: the config's at start (``vacuum_state``, "Ready").
    vacuum: str
    #: The high tension as it reads now, volts; ``None``: as configured.
    high_tension_v: float | None = None
    #: The gun panel: the emission it shows, whether it advises a flash, whether a flash fails.
    emission_ua: float | None = None
    flash_advised: bool | None = None
    flash_fails: bool = False
    #: The CEOS RPC gateway answers or refuses its port.
    gateway_up: bool = True
    #: The GUI automation server: its health level, the dialogs open, the tools that ask a person to
    #: confirm, and how many reads to come answer "no fresh instrument reading yet".
    gui_level: str | None = None
    gui_dialogs: tuple[str, ...] = ()
    gui_needs_person: tuple[str, ...] = ()
    gui_stale_reads: int = 0
    #: The holder's word; ``None``: the config's.
    holder: str | None = None
    #: Axes whose moves do not arrive.
    stuck: frozenset[str] = field(default_factory=frozenset)


class TwinStatesMixin:
    """The doors of DESIGN §3.37 for ``TwinMicroscope``.

    Relies on the twin's ``_config``, ``_tem``, ``_blanked``, ``_twin_time_s``,
    ``_motion_policy``, ``_drive``, ``_advance_clock``, ``_ensure_open``, ``_update_stage`` and
    ``move_stage``; ``_init_states`` is called from its constructor.
    """

    _config: Any
    _tem: Any
    _blanked: bool
    _twin_time_s: float
    _motion_policy: Any
    _drive: StagePosition
    _states: ColumnStates
    _door_log: list[dict[str, Any]]
    _write_log: list[dict[str, Any]]
    _recording: bool
    _actor: str
    _start: dict[str, Any] | None

    if TYPE_CHECKING:

        def _ensure_open(self) -> None: ...

        def _advance_clock(self, seconds: float) -> float: ...

        def _update_stage(self, previous: StagePosition) -> None: ...

        def move_stage(self, position: StagePosition, *, relative: bool = False) -> None: ...

        def hold_clock(self) -> contextlib.AbstractContextManager[None]: ...

        def _show_gun(
            self, *, emission_ua: float | None = None, advised: bool | None = None
        ) -> bool: ...

        def gun_reading(self) -> dict[str, float | bool] | None: ...

    def _init_states(self) -> None:
        self._states = ColumnStates(vacuum=str(self._config.vacuum_state))
        self._door_log = []
        self._write_log = []
        #: Whether a write is the operator's, for the write log and the event bus; off only while
        #: a start is laid down (``begin_from``).
        self._recording = True
        #: Who makes the writes now (``acting_as``): the operator unless a caller says otherwise.
        self._actor = OPERATOR
        #: The start the session began from (``twin_start.Start.to_dict``), or ``None``.
        self._start = None

    # -- what the rest of the twin asks ---------------------------------------------------

    def _high_tension_ok(self) -> bool:
        set_v = self._states.high_tension_v
        return set_v is None or math.isclose(set_v, float(self._config.ht_v), rel_tol=1e-3)

    def _beam_on_specimen(self) -> bool:
        """Whether a beam reaches the specimen at all: the high tension holds, and, on a column
        whose STEM frames need them (``beam_needs_valves``), the valves are open. The blanker is
        the caller's (a scan can ignore it)."""
        if not self._high_tension_ok():
            return False
        return not self._config.beam_needs_valves or self._tem.valves == VALVES_OPEN

    def _beam_reaches_specimen(self, kind: str) -> bool:
        """Whether the beam reaches the specimen for an acquisition of ``kind``, by its row in
        ``BEAM_RULES``: the high tension, the valves as the row says, and the blanker as the row
        says. Every path that puts the beam on the specimen asks this, and books dose only when
        it answers True."""
        rule = BEAM_RULES.get(kind)
        if rule is None:
            raise AdapterError(f"no beam rule for {kind!r}; the kinds are {sorted(BEAM_RULES)}")
        if rule.valves == "always":
            if not (self._high_tension_ok() and self._tem.valves == VALVES_OPEN):
                return False
        elif not self._beam_on_specimen():
            return False
        if not self._blanked:
            return True
        return rule.blanker == "scan" and bool(self._config.scan_ignores_blanker)

    def _single_tilt(self) -> bool:
        """Whether the holder in is a single tilt: the door's word when a door set one, else the
        config's. Every reader of the stage asks this, so a single tilt has no beta for all."""
        if self._states.holder is not None:
            return self._states.holder == SINGLE_TILT
        return self._config.holder == "single_tilt"

    def _refuse_if_gateway_down(self) -> None:
        """A call through the CEOS gateway, with the gateway not running: its port refuses."""
        if not self._states.gateway_up:
            raise ConnectionRefusedError(*GATEWAY_REFUSED)

    def _record_write(self, name: str, args: dict[str, Any]) -> None:
        if not getattr(self, "_recording", True):
            return
        at = float(getattr(self, "_twin_time_s", 0.0))
        actor = getattr(self, "_actor", OPERATOR)
        self._write_log.append({"twin_s": round(at, 3), "name": name, "actor": actor, **args})

    def _operator_writes(self) -> bool:
        """Whether a write now is the operator's own: recorded, and not laid down or made by
        another actor. Only the operator's writes go on the event bus, the operator's software's
        own record of what it sent."""
        return getattr(self, "_recording", True) and getattr(self, "_actor", OPERATOR) == OPERATOR

    @contextlib.contextmanager
    def acting_as(self, actor: str) -> Iterator[None]:
        """Writes made inside are ``actor``'s, not the operator's: the write log names them so,
        and they stay off the operator's event bus (the operator's software did not send them).
        For a benchmark that moves the stage as a second user, or a disturbance a tool injects; the
        twin behaves exactly as it does for the operator's own writes."""
        actor = str(actor)
        if not actor:
            raise AdapterError("acting_as needs an actor's name")
        before = self._actor
        self._actor = actor
        try:
            yield
        finally:
            self._actor = before

    def _door(self, door: str, **args: Any) -> None:
        entry = {"twin_s": round(float(self._twin_time_s), 3), "door": door}
        entry.update({k: (sorted(v) if isinstance(v, (set, frozenset)) else v) for k, v in args.items()})
        self._door_log.append(entry)

    # -- the doors ------------------------------------------------------------------------

    def set_vacuum(self, word: str, *, close_valves: bool = False) -> None:
        """The vacuum reads ``word``; with ``close_valves`` the column closes its valves, as it
        protects the gun. The twin does not refuse a request to open them again while the vacuum
        is bad: what a column does then is not known here."""
        self._ensure_open()
        self._states.vacuum = str(word)
        if close_valves:
            self._tem.valves = VALVES_CLOSED
        self._door("set_vacuum", word=str(word), close_valves=bool(close_valves))

    def set_high_tension(self, volts: float | None) -> None:
        """The high tension reads ``volts`` (``None``: back to the config's). Away from the
        config's, no beam reaches the specimen (``BEAM_RULES``): frames, looks and patterns go
        dark, parks and exposures book no dose, and the screen reads no current."""
        self._ensure_open()
        if volts is not None and not (math.isfinite(float(volts)) and float(volts) >= 0.0):
            raise AdapterError(f"a high tension is a voltage of 0 or more, not {volts!r}")
        self._states.high_tension_v = None if volts is None else float(volts)
        self._door("set_high_tension", volts=self._states.high_tension_v)

    def set_gun(
        self,
        *,
        emission_ua: float | None = None,
        advised: bool | None = None,
        flash_fails: bool | None = None,
    ) -> None:
        """The gun panel: the emission it shows, whether it advises a flash, whether the next
        flash fails its check. A field left ``None`` is left as it is. Where the twin's gun
        falls (DESIGN §3.46), the emission sets how long ago it was flashed, so the beam current
        and the probe's follow, and the advice holds until the next flash."""
        self._ensure_open()
        changed: dict[str, Any] = {}
        if emission_ua is not None:
            changed["emission_ua"] = float(emission_ua)
        if advised is not None:
            changed["advised"] = bool(advised)
        if not self._show_gun(emission_ua=emission_ua, advised=advised):
            if emission_ua is not None:
                self._states.emission_ua = float(emission_ua)
            if advised is not None:
                self._states.flash_advised = bool(advised)
        if flash_fails is not None:
            self._states.flash_fails = changed["flash_fails"] = bool(flash_fails)
        self._door("set_gun", **changed)

    def set_gateway(self, up: bool) -> None:
        """The CEOS RPC gateway answers (``up``) or refuses its port, as when it is not running.
        Down, a corrector write through the twin (``correct_aberration``) is refused as the
        tools' calls are."""
        self._ensure_open()
        self._states.gateway_up = bool(up)
        self._door("set_gateway", up=bool(up))

    def set_gui(
        self,
        *,
        level: str | None = None,
        dialogs: tuple[str, ...] | list[str] | None = None,
        needs_person: tuple[str, ...] | list[str] | None = None,
        stale_reads: int | None = None,
    ) -> None:
        """The GUI automation server: its health level, the dialogs open, the tools that ask a
        person to confirm, and how many reads to come answer "no fresh instrument reading yet".
        A field left ``None`` is left as it is."""
        self._ensure_open()
        changed: dict[str, Any] = {}
        if level is not None:
            self._states.gui_level = changed["level"] = str(level)
        if dialogs is not None:
            self._states.gui_dialogs = tuple(str(d) for d in dialogs)
            changed["dialogs"] = list(self._states.gui_dialogs)
        if needs_person is not None:
            self._states.gui_needs_person = tuple(str(t) for t in needs_person)
            changed["needs_person"] = list(self._states.gui_needs_person)
        if stale_reads is not None:
            self._states.gui_stale_reads = changed["stale_reads"] = max(0, int(stale_reads))
        self._door("set_gui", **changed)

    def set_holder(self, name: str | None) -> None:
        """The holder reads ``name`` (``None``: the config's). A single-tilt holder has no beta,
        in the stage's read-back and in its limits (``_single_tilt``), and holds none: putting
        one in brings the drive's beta to 0, so no tilt hides behind a beta that reads ``None``
        (a column reads ``b`` as None with a single tilt in). ``move_stage`` refuses a beta other
        than 0 while it is in."""
        self._ensure_open()
        self._states.holder = None if name is None else str(name)
        beta = float(self._drive.beta or 0.0)
        if self._single_tilt() and beta != 0.0:
            previous = self._drive
            self._drive = previous.model_copy(update={"beta": 0.0})
            self._update_stage(previous)
            self._door("set_holder", name=self._states.holder, beta_was=beta)
            return
        self._door("set_holder", name=self._states.holder)

    def set_stage_stuck(self, axis: str, stuck: bool = True) -> None:
        """A move on ``axis`` does not arrive: the stage reads where it stopped, which is where it
        was. The move is not refused: on the column it is sent, and the read-back tells."""
        self._ensure_open()
        if axis not in AXES:
            raise AdapterError(f"no stage axis {axis!r}; the axes are {AXES}")
        now = set(self._states.stuck)
        if stuck:
            now.add(axis)
        else:
            now.discard(axis)
        self._states.stuck = frozenset(now)
        self._door("set_stage_stuck", axis=axis, stuck=bool(stuck))

    def move_as_someone_else(self, position: StagePosition, *, relative: bool = False) -> None:
        """Another client moves the stage: nothing the operator sent, and nothing in its journal.
        No motion policy of the operator's applies to it."""
        self._ensure_open()
        held, self._motion_policy = self._motion_policy, None
        try:
            # Their write, not the operator's: the write log names it so, and the operator's
            # event bus never hears of it (DESIGN §3.43). It takes the column's time all the same.
            with self.acting_as("someone else"):
                self.move_stage(position, relative=relative)
        finally:
            self._motion_policy = held
        moved = {k: v for k, v in position.model_dump().items() if v is not None}
        self._door("move_as_someone_else", relative=bool(relative), **moved)

    def pass_time(self, seconds: float) -> None:
        """Time passes on the column with nothing sent: an operator thinking, a person away. The
        weather goes on with the clock (DESIGN §3.36)."""
        self._ensure_open()
        if not (math.isfinite(float(seconds)) and float(seconds) >= 0.0):
            raise AdapterError(f"time passes forwards: {seconds!r}")
        self._advance_clock(float(seconds))
        self._door("pass_time", seconds=float(seconds))

    @contextlib.contextmanager
    def _laid_down(self) -> Iterator[None]:
        """Writes that command nothing, because the column is already in that state: no time
        spent, nothing in the write log, nothing on the event bus."""
        with self.hold_clock():
            self._recording = False
            try:
                yield
            finally:
                self._recording = True

    def begin_from(self, start: Any) -> None:
        """The state a session finds the column in, before it begins: ``start`` is a
        ``twin_start.Start``, laid down through the twin's own setters, so every bound they keep
        holds. Only at the very beginning (no time spent, nothing written), because a start is
        where a session begins and not something that happens in one."""
        self._ensure_open()
        if self._twin_time_s > 0.0 or self._write_log:
            raise AdapterError(
                "a start is laid down before the session begins: this twin has already spent "
                f"{self._twin_time_s:.1f} s and received {len(self._write_log)} write(s)"
            )
        with self._laid_down():
            start.apply(self)
        self._start = start.to_dict()
        self._door("begin_from", seed=int(start.seed))

    def start_state(self) -> dict[str, Any] | None:
        """Truth: the start the session began from (``begin_from``), or ``None``."""
        return None if self._start is None else dict(self._start)

    # -- the truth --------------------------------------------------------------------------

    def column_states(self) -> dict[str, Any]:
        """Truth: the states the doors have set, as plain values, and the gun as it is now
        (``gun``: ``gun_reading``, ``None`` where it does not fall, DESIGN §3.46)."""
        self._ensure_open()
        out = dataclasses.asdict(self._states)
        out["gun"] = self.gun_reading()
        out["stuck"] = sorted(self._states.stuck)
        out["gui_dialogs"] = list(self._states.gui_dialogs)
        out["gui_needs_person"] = list(self._states.gui_needs_person)
        return out

    def door_log(self) -> list[dict[str, Any]]:
        """Truth: every door called, in order, with the twin's time."""
        return [dict(entry) for entry in self._door_log]

    def write_log(self) -> list[dict[str, Any]]:
        """Truth: every write the twin received, in order, with the twin's time and who made it
        (``actor``: ``"operator"`` unless it was made inside ``acting_as``)."""
        return [dict(entry) for entry in self._write_log]


__all__ = [
    "AXES",
    "BEAM_RULES",
    "GATEWAY_REFUSED",
    "OPERATOR",
    "SINGLE_TILT",
    "BeamRule",
    "ColumnStates",
    "TwinStatesMixin",
]
