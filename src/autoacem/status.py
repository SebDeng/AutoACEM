"""Read the column's state once, and say honestly what came back.

This is the data layer behind the console's Column Board and behind
``autoacem status``. It is deliberately Qt-free and lives outside ``qtui`` so
the CLI can use it without importing PySide6 at all: that import
can fail on Windows over a conflicting ICU DLL, and a shell command that reports on the
instrument should not depend on a working GUI stack.

Three rules shape everything here:

* **Never render a value we did not just earn.** Every entry carries the state
  of its own read, and a read that failed produces ``unknown`` — never a
  plausible-looking last value.
* **"Cannot" and "did not" are different answers.** A backend that has no
  vacuum read answers ``absent``; a backend whose vacuum read failed answers
  ``unknown``. They are told apart by exception type, which is why the ABC
  raises :class:`NotSupportedError` for the first and :class:`AdapterError`
  arrives for the second.
* **Never raise.** :func:`read_column_status` is called from a GUI thread and
  from a CLI; one refused attribute must not take the whole report down. A
  column may raise on attribute access for an unlicensed option, so per-field
  degradation is the normal case, not the exception.

Nothing here writes, and nothing here reads a property whose access is itself
a state change — a detector's ``insertion_state`` included, which is read,
never set.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Literal

from .errors import NotSupportedError
from .instrument.microscope import DETECTOR_INSERTED, DETECTOR_RETRACTED, Microscope
from .instrument.types import OpticalMode, utc_now

#: What a single indicator can say about itself.
#:
#: There is no ``bad``. The vendor does not list every word a state may take,
#: and the stage limits are a declared setting, so nothing read here reliably
#: separates *wrong* from *unfamiliar*, and an indicator that cries wolf for unfamiliar is one
#: the operator learns to ignore within a week. ``attention`` means "a human
#: should look at this", which is the strongest honest claim available.
State = Literal["ok", "attention", "unknown", "absent"]

#: Display groups, in the order they are meant to be read.
GROUPS: tuple[str, ...] = ("Session", "Column", "Specimen", "Detection")

#: Things a status board would like to show and cannot, because no verified
#: attribute path for them exists in this repository. They are listed, dimmed,
#: rather than silently omitted: a board whose missing rows are invisible
#: cannot tell you what it is not telling you. A line graduates from here to a
#: real indicator only once its read has been checked on a column.
NOT_YET_READABLE: tuple[str, ...] = (
    "high tension",
    "gun / emission state",
    "screen position and screen current",
    "column valves",
    "apertures",
    "holder or cryo temperature",
    "EDC beam current",
)


@dataclass(frozen=True)
class StatusEntry:
    """One indicator: what was asked, what came back, and how much to trust it."""

    key: str
    label: str
    group: str
    state: State
    value: str
    detail: str = ""
    #: Where the value came from, for the markdown export and the tooltip:
    #: an attribute path for a vendor read, or a short phrase for a derived one.
    source: str = ""


@dataclass(frozen=True)
class ColumnStatus:
    """One complete reading of the column, at one moment."""

    taken_at: datetime
    backend: str
    entries: tuple[StatusEntry, ...] = field(default_factory=tuple)

    def by_group(self, group: str) -> tuple[StatusEntry, ...]:
        return tuple(e for e in self.entries if e.group == group)

    def get(self, key: str) -> StatusEntry | None:
        for entry in self.entries:
            if entry.key == key:
                return entry
        return None

    @property
    def worst(self) -> State:
        """The most demanding state present, for a one-line banner.

        ``unknown`` outranks ``attention``: a blanked beam is a fact you can
        act on, a read that failed is a claim you cannot make at all, and the
        banner must not let the first hide the second.
        """
        for state in ("unknown", "attention"):
            if any(e.state == state for e in self.entries):
                return state  # type: ignore[return-value]
        return "ok"


def _entry(
    key: str, label: str, group: str, source: str, read: object
) -> StatusEntry:
    """Run one read and turn whatever happens into an entry.

    ``read`` is a zero-argument callable; it is typed loosely because the
    callers pass bound methods of a Protocol-ish ABC.
    """
    try:
        value = read()  # type: ignore[operator]
    except NotSupportedError as exc:
        return StatusEntry(key, label, group, "absent", "-", str(exc), source)
    except Exception as exc:  # noqa: BLE001 — see the module docstring
        # Deliberately Exception, not AutoAcemError. The adapters do not
        # actually guarantee the narrower contract: AutoScriptMicroscope
        # iterates the detector list and floats the stage axes outside its own
        # _vendor() wrapper, so an unexpected vendor answer arrives here as a
        # bare TypeError. Since this reader is called inline while the console
        # window is being constructed, letting one through means no console at
        # all.
        return StatusEntry(key, label, group, "unknown", "-", str(exc), source)
    return StatusEntry(key, label, group, "ok", str(value), "", source)


def _vacuum(mic: Microscope) -> StatusEntry:
    entry = _entry(
        "vacuum", "Vacuum", "Column", "vacuum.state", mic.get_vacuum_state
    )
    if entry.state != "ok":
        return entry
    if entry.value.strip().casefold() == "ready":
        return entry
    # Not a fault — an unfamiliar word. Say so, and ask for it to be recorded:
    # "Ready" is the only vacuum state this console knows to be fine.
    return StatusEntry(
        entry.key,
        entry.label,
        entry.group,
        "attention",
        entry.value,
        "not a state this console has seen before — do not start a run on it, "
        "and record it in your site notes",
        entry.source,
    )


def _mode(mic: Microscope) -> StatusEntry:
    """Exactly one round trip.

    The adapters do not cache within a read cycle, so the mode is not read a
    second time to get the enum for display: AutoScriptMicroscope._read_mode touches
    optics.optical_mode on every call and only *writes* its cache, which is
    consulted on the acquisition path. A second read would double the round trip
    against the DESIGN §4.0 budget, and, being outside the try, it would be the
    one way this "never raises" module could raise.
    """
    entry = _entry(
        "mode", "Optical mode", "Column", "optics.optical_mode", mic.get_optical_mode
    )
    if entry.state != "ok":
        return entry
    # Both modes are green. A column found in TEM is not
    # a fault; what costs the operator something is a RUN that switches it, and
    # that warning belongs on the Run path, where it already is.
    # str(OpticalMode.STEM) is "OpticalMode.STEM", so take .value off the first
    # read's own return rather than re-reading.
    value = entry.value.rsplit(".", 1)[-1].upper()
    return StatusEntry(
        entry.key, entry.label, entry.group, "ok", value, "", entry.source
    )


def _beam(mic: Microscope) -> StatusEntry:
    entry = _entry(
        "beam", "Beam", "Column", "optics.is_beam_blanked", mic.is_beam_blanked
    )
    if entry.state != "ok":
        return entry
    # bool() of the value, not a comparison against its stringification: a
    # numpy bool or a plain 1 would render as something other than "True", and
    # the failure would be toward "open" — the board saying the beam is on when
    # it is blanked.
    blanked = entry.value not in {"False", "0", ""}
    return StatusEntry(
        entry.key,
        entry.label,
        entry.group,
        "attention" if blanked else "ok",
        "BLANKED" if blanked else "open",
        'legitimate, and the answer to "why is my image flat"' if blanked else "",
        entry.source,
    )


def _specimen(mic: Microscope, limits: dict[str, tuple[float, float]]) -> list[StatusEntry]:
    """Holder type and stage sanity, from ONE stage read."""
    source = "stage.position"
    try:
        stage = mic.get_stage()
    except Exception as exc:  # noqa: BLE001 — see _entry
        return [
            StatusEntry("holder", "Holder", "Specimen", "unknown", "-", str(exc), source),
            StatusEntry("stage", "Stage", "Specimen", "unknown", "-", str(exc), source),
        ]

    single = stage.beta is None
    holder = StatusEntry(
        "holder",
        "Holder",
        "Specimen",
        # Green, not amber: a single-tilt holder is common and the whole stack
        # already handles it — the dock disables the row, the driver refuses
        # the axis.
        "ok",
        "single-tilt (alpha only)" if single else "double-tilt (alpha, beta)",
        "inferred from the stage readback, not read from the holder",
        source,
    )

    outside = []
    for axis, (low, high) in limits.items():
        value = getattr(stage, axis, None)
        if value is None:
            continue
        if value < low or value > high:
            outside.append(f"{axis} reads {value:.4g} (limit {low:.4g}…{high:.4g})")
    if outside:
        stage_entry = StatusEntry(
            "stage",
            "Stage within declared limits",
            "Specimen",
            # Capped at attention forever: this judges OUR belief about the
            # stage, not the stage. The linear limits are declared, not read
            # from the column, so a red here could call the instrument wrong on
            # the strength of a wrong setting.
            "attention",
            "; ".join(outside),
            "the manual controls for these axes are disabled while this holds, "
            "because the number they would show is clamped — check the "
            "declared limits",
            "derived",
        )
    else:
        stage_entry = StatusEntry(
            "stage", "Stage within declared limits", "Specimen", "ok", "yes", "", "derived"
        )
    return [holder, stage_entry]


def _piezo(mic: Microscope) -> StatusEntry:
    """Where the piezo stage has moved the sample, and whether it is still moving it.

    A jog found running when nothing is running a plan is amber: the stage is
    walking the sample at whatever rate somebody asked for, and the driver
    that would have stopped it is not there (DESIGN §3.24).
    """
    source = "specimen.piezo_stage"
    try:
        state = mic.get_piezo_state()
    except NotSupportedError as exc:
        return StatusEntry("piezo", "Piezo stage", "Specimen", "absent", "-", str(exc), source)
    except Exception as exc:  # noqa: BLE001 — see _entry
        return StatusEntry("piezo", "Piezo stage", "Specimen", "unknown", "-", str(exc), source)
    where = f"at ({state.x * 1e9:+.2f}, {state.y * 1e9:+.2f}) nm"
    if not state.moving:
        return StatusEntry("piezo", "Piezo stage", "Specimen", "ok", where, "", source)
    return StatusEntry(
        "piezo",
        "Piezo stage",
        "Specimen",
        "attention",
        f"{where}, jogging ({state.vx * 1e12:+.1f}, {state.vy * 1e12:+.1f}) pm/s",
        "a jog is moving the sample; outside a run nothing will stop it but a person",
        source,
    )


def _detectors(mic: Microscope, mode: StatusEntry) -> tuple[StatusEntry, list[str]]:
    """The roster entry, and the names it read — so insertion costs no second roster read."""
    names: list[str] = []

    def read() -> list[str]:
        names.extend(mic.list_stem_detectors())
        return names

    entry = _entry(
        "detectors",
        "STEM detectors",
        "Detection",
        "detectors.scanning_detectors",
        read,
    )
    if entry.state != "ok":
        return entry, []
    read_in = mode.value if mode.state == "ok" else "an unknown mode"
    note = ""
    if read_in == OpticalMode.TEM.value.upper():
        # The list read in TEM omits the Panther segments,
        # which is expected rather than alarming — the roster is mode-gated.
        # Re-reading in STEM would mean a mode switch, so the board says so and
        # does nothing about it.
        note = (
            "read in TEM - this list is mode-gated, so it is not the STEM "
            "roster; re-reading in STEM means switching the column"
        )
    return StatusEntry(
        entry.key, entry.label, entry.group, "ok", entry.value, note, entry.source
    ), names


def _insertion(mic: Microscope, detector: str) -> StatusEntry:
    """One detector in or out of the beam — both green, since both are fine.

    Several detectors may be in at once; they only shadow each other, so
    neither word is a fault. A
    third word — a detector mid-move, an error state — is amber, for the same
    reason an unfamiliar vacuum word is: it is worth writing down.
    """
    entry = _entry(
        f"insertion:{detector}",
        f"{detector} position",
        "Detection",
        f"get_scanning_detector({detector!r}).insertion_state",
        lambda: mic.get_detector_insertion(detector),
    )
    if entry.state != "ok" or entry.value in (DETECTOR_INSERTED, DETECTOR_RETRACTED):
        return entry
    return StatusEntry(
        entry.key,
        entry.label,
        entry.group,
        "attention",
        entry.value,
        "not an insertion state this console has seen - a detector mid-move or a "
        "fault; record it in your site notes",
        entry.source,
    )


def _corrector(mic: Microscope) -> StatusEntry:
    """Probe the control seam without touching the wire.

    ``get_control_value`` raises NotSupportedError from the ABC default before
    any vendor access, so on AutoScript this costs nothing and answers
    ``absent`` — which is the truthful answer: the corrector is not
    driven through the AutoScript adapter.
    """
    entry = _entry(
        "corrector",
        "Corrector",
        "Detection",
        "control seam (A1.x)",
        lambda: mic.get_control_value("A1.x"),
    )
    if entry.state == "absent":
        return StatusEntry(
            entry.key,
            entry.label,
            entry.group,
            "absent",
            "-",
            "CEOS corrector, driven through its own software - not reachable on this "
            "transport; it would take a separate adapter",
            entry.source,
        )
    if entry.state == "ok":
        return StatusEntry(
            entry.key, entry.label, entry.group, "ok", "reachable", "", entry.source
        )
    return entry


def read_column_status(
    mic: Microscope,
    *,
    backend: str,
    identity: str = "",
    identity_ok: bool = True,
    stage_limits: dict[str, tuple[float, float]] | None = None,
) -> ColumnStatus:
    """Read every indicator once. Never raises.

    ``stage_limits`` are in SI, keyed by axis name, and are the console's own
    declared travel limits — the ones the manual dock enforces.
    """
    entries: list[StatusEntry] = [
        StatusEntry(
            "backend",
            "Backend",
            "Session",
            "ok" if backend == "autoscript" else "attention",
            backend,
            ""
            if backend == "autoscript"
            else "not the column - nothing here reaches the instrument",
            "site config",
        )
    ]
    # Always emitted, so the row can never be orphaned by a later read that
    # omits it — and never green unless describe() actually answered. Both
    # callers pass their own fallback string on failure, so the state has to be
    # decided here rather than inferred from "the string is non-empty".
    entries.append(
        StatusEntry(
            "identity",
            "Instrument",
            "Session",
            "ok" if identity_ok else "unknown",
            identity or "-",
            "" if identity_ok else "describe() did not answer",
            "describe()",
        )
    )

    mode = _mode(mic)
    entries += [_vacuum(mic), mode, _beam(mic)]
    entries += _specimen(mic, stage_limits or {})
    entries.append(_piezo(mic))
    roster, names = _detectors(mic, mode)
    entries += [roster, *(_insertion(mic, name) for name in names), _corrector(mic)]
    return ColumnStatus(taken_at=utc_now(), backend=backend, entries=tuple(entries))


def format_table(status: ColumnStatus) -> str:
    """Render one reading as plain text for a terminal."""
    glyphs = {"ok": "[ ok ]", "attention": "[ !! ]", "unknown": "[ ?? ]", "absent": "[ -- ]"}
    lines = [
        (
            f"column status - backend {status.backend} - "
            f"read {status.taken_at.isoformat(timespec='seconds')}"
        )
    ]
    for group in GROUPS:
        rows = status.by_group(group)
        if not rows:
            continue
        lines.append(f"\n{group}")
        for entry in rows:
            lines.append(f"  {glyphs[entry.state]} {entry.label}: {entry.value}")
            if entry.detail:
                lines.append(f"         {entry.detail}")
    lines.append("\nNot readable yet: " + ", ".join(NOT_YET_READABLE))
    lines.append("  (check the read on your column, then add a row)")
    return "\n".join(lines)


def format_markdown(status: ColumnStatus) -> str:
    """Render one reading as markdown, for pasting into your site notes.

    A fact that stays in a terminal scrollback is a fact the next person at
    the column does not have.
    """
    lines = [
        (
            f"### Column readback ({status.backend}) "
            f"[MEASURED {status.taken_at.date().isoformat()}]"
        ),
        "",
        "| Indicator | Source | Value | State | Note |",
        "|---|---|---|---|---|",
    ]
    for entry in status.entries:
        value = entry.value.replace("|", "\\|")
        # The detail is not decoration: it is what separates "the holder is
        # double-tilt" from "we inferred that from the stage readback", and
        # what tells the reader an unfamiliar vacuum word must be recorded.
        # Dropping it here would put unqualified claims into a record of
        # measured fact.
        detail = entry.detail.replace("|", "\\|").replace("\n", " ")
        lines.append(
            f"| {entry.label} | `{entry.source}` | {value} | {entry.state} | {detail} |"
        )
    lines.append("")
    lines.append("Not readable yet: " + ", ".join(NOT_YET_READABLE) + ".")
    return "\n".join(lines)


__all__ = [
    "GROUPS",
    "NOT_YET_READABLE",
    "ColumnStatus",
    "State",
    "StatusEntry",
    "format_markdown",
    "format_table",
    "read_column_status",
]
