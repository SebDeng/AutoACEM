"""Executes a plan's intents: where the stop, the beam, the checks and the record live.

The engine says what to do next. The driver does it, and owns everything a plan must not be able to
forget:

* the beam is open only during a tableau, and a blanker that does not close ends the run;
* a tableau is read only at the profile's field, and counts only if its probe is in the window;
* a stop ends the run: a watcher blanks the beam at once, even with a call in flight, since the
  gateway has no way to cancel a running tableau, and nothing more is measured or written;
* writes go out as the operator chose: ``auto``, ``confirm`` (each one asked) or ``dry`` (none);
* every step goes on the record as it happens.

A fine tune adds frames and the two knobs that are not the corrector's. A frame cannot be cut short
either, so a stop during one waits for it, at most one frame. The beam is closed and checked after
every frame, and a move of a knob is checked against its limit before it goes out. If a fine tune does
not finish, its end says what still stands from it.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import Any

import numpy as np

from . import __version__
from .clock import now
from .engine import Elapsed, Emit, KeepOffset, Measure, Plan, Stats, Write, WriteResult
from .errors import ProbetuneError, Refused, RunFailed, Stopped
from .fine import KeepImage, Knob, Look, frame_dose
from .offsets import OffsetBook
from .profile import TABLEAU_TYPES, Profile
from .terms import State, show_value, to_state

#: The events a record holds, in schema version 1: start, tableau, measure, round, offset, plan,
#: pending, write, note, checks, stop, end. A fine tune adds lattice, look, score, fit, scan, kick and
#: knob.
SCHEMA = 1
_ELEMENTARY_CHARGE = 1.602176634e-19


class StopSignal:
    """The stop: pressed in this process, or a file another process can create."""

    def __init__(self, flag_file: Path | None = None) -> None:
        self.flag_file = None if flag_file is None else Path(flag_file)
        self._event = threading.Event()
        self._reason = ""

    def request(self, reason: str = "the operator's stop") -> None:
        self._reason = reason
        self._event.set()

    def engaged(self) -> str | None:
        """Why the run must stop, or ``None``. Once seen, a stop file stays seen."""
        if self._event.is_set():
            return self._reason
        if self.flag_file is not None and self.flag_file.exists():
            self.request(f"the stop file {self.flag_file}")
            return self._reason
        return None


def dose_of(profile: Profile, kind: str, exposure_s: float | None) -> float | None:
    """One measurement's dose on the field it lands on, e/A^2, if the profile can say."""
    dose, field = profile.dose, profile.tableau.field_m
    if dose.current_pa is None or field is None:
        return None
    exposure = exposure_s if exposure_s is not None else profile.tableau.reference_exposure_s
    if kind == "C1A1":
        seconds = dose.c1a1_images * dose.c1a1_exposure_s
    elif kind == "Fast":
        seconds = dose.fast_images * exposure
    else:
        seconds = dose.standard_images * exposure
    electrons = dose.current_pa * 1e-12 * seconds / _ELEMENTARY_CHARGE
    return electrons / (field * 1e10) ** 2


def _plain(value: Any) -> Any:
    """Numpy out of a record's payload."""
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Mapping):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    return value


class Driver:
    """One run of one plan."""

    def __init__(
        self,
        corrector: Any,
        column: Any,
        profile: Profile,
        *,
        writes: str = "auto",
        gui_idle: bool = False,
        approve: Callable[[Write], bool] | None = None,
        sinks: Iterable[Callable[[dict[str, Any]], None]] = (),
        stop: StopSignal | None = None,
        offsets: OffsetBook | None = None,
        run_id: str = "",
        exposure_s: float | None = None,
        started_by: str = "operator",
        watch_s: float = 0.1,
        images_dir: Path | None = None,
    ) -> None:
        if writes not in ("auto", "confirm", "dry"):
            raise ValueError(f"writes are auto, confirm or dry, not {writes!r}")
        if writes == "confirm" and approve is None:
            raise ValueError("confirming writes needs someone to ask")
        self.corrector = corrector
        self.column = column
        self.profile = profile
        self.writes = writes
        self.gui_idle = gui_idle
        self.approve = approve
        self.sinks = list(sinks)
        self.stop = stop or StopSignal()
        self.offsets = offsets or OffsetBook(None)
        self.run_id = run_id or now().strftime("run_%Y%m%d_%H%M%S")
        self.exposure_s = exposure_s
        self.started_by = started_by
        self.watch_s = watch_s
        self.images_dir = images_dir
        self.frames = 0
        self.knob_moves = 0
        self._field_at_start: float | None = None
        self._field_now: float | None = None
        #: Where this run first found each knob, and where it last sent it.
        self._knob_first: dict[str, list[float]] = {}
        self._knob_last: dict[str, list[float]] = {}
        self._fine = False
        self.clock: Callable[[], float] = getattr(corrector, "clock", None) or time.monotonic
        self._emit_lock = threading.Lock()
        self._beam_lock = threading.Lock()
        self._t0 = 0.0
        self.counts = {"Standard": 0, "Fast": 0, "C1A1": 0}
        self.n_writes = 0
        self.beam_s = 0.0
        self.dose = 0.0
        self._watching = threading.Event()
        self._beam_failure: str | None = None
        self._sink_failure: str | None = None

    # -- the record -----------------------------------------------------------------------

    def minutes(self) -> float:
        return (self.clock() - self._t0) / 60.0

    def emit(self, event: str, **data: Any) -> None:
        with self._emit_lock:
            record = {
                "event": event,
                "t_min": round(self.minutes(), 4),
                "at": now().isoformat(timespec="seconds"),
                **_plain(data),
            }
            for sink in self.sinks:
                try:
                    sink(record)
                except Exception as exc:  # noqa: BLE001 - the next check ends the run
                    self._sink_failure = self._sink_failure or f"{type(exc).__name__}: {exc}"

    def stats(self) -> dict[str, Any]:
        return {
            "minutes": self.minutes(),
            "measurements": self.counts["Standard"] + self.counts["Fast"],
            "standard": self.counts["Standard"],
            "fast": self.counts["Fast"],
            "writes": self.n_writes,
            "frames": self.frames,
            "knob_moves": self.knob_moves,
            "beam_open_s": self.beam_s,
            "dose_e_per_a2": self.dose if self.profile.dose.current_pa is not None else None,
        }

    # -- the stop and the beam ------------------------------------------------------------

    def _check_stop(self) -> None:
        reason = self.stop.engaged()
        if reason:
            raise Stopped(reason)
        if self._sink_failure:
            raise RunFailed(f"the record could not be written: {self._sink_failure}")

    def _watch(self) -> None:
        """Blank the beam the moment a stop is engaged, and keep it blanked."""
        said = False
        while self._watching.is_set():
            reason = self.stop.engaged()
            if reason:
                with self._beam_lock:
                    try:
                        if self.column.is_blanked() is not True:
                            self.column.blank()
                    except Exception as exc:  # noqa: BLE001 - the run's own end says so too
                        self._beam_failure = f"{type(exc).__name__}: {exc}"
                if not said:
                    said = True
                    self.emit("stop", reason=reason)
            time.sleep(self.watch_s)

    def _open_beam(self) -> None:
        with self._beam_lock:
            self._check_stop()
            self.column.unblank()

    def _close_beam(self) -> None:
        with self._beam_lock:
            self.column.blank()
            if self.column.is_blanked() is False:
                raise RunFailed("the blanker did not close: the beam may be open")

    def _check_field(self) -> None:
        wanted = self.profile.tableau.field_m
        if wanted is None:
            return
        got = self.column.field_of_view_m()
        if got is None:
            return
        if abs(got / wanted - 1.0) > self.profile.tableau.field_tolerance:
            raise RunFailed(
                f"the field is {got * 1e9:.1f} nm, not {wanted * 1e9:.1f} nm: the tableau would "
                "not read the probe"
            )

    # -- the intents ----------------------------------------------------------------------

    def _required(self, kind: str) -> tuple[str, ...]:
        """What a reply must carry. A term a reply lacks would read as a term that is zero: the D50
        would come out too small, and could pass for a goal reached."""
        planner = self.profile.planner
        if kind == "Standard":
            return (*planner.fast_terms, *planner.candidates)
        if kind == "Fast":
            return planner.fast_terms
        return ("C1", "A1")

    def _measure(self, kind: str) -> State:
        self._check_stop()
        self._check_field()
        tableau = self.profile.tableau
        started = self.clock()
        self.emit("tableau", kind=kind)
        self._open_beam()
        try:
            if kind == "C1A1":
                reading = self.corrector.measure_c1a1()
            else:
                reading = self.corrector.tableau(kind, tableau.angle_mrad)
        except Exception as exc:
            self.emit(
                "measure", kind=kind, elapsed_s=self.clock() - started,
                failed=f"{type(exc).__name__}: {exc}",
            )
            self._check_stop()  # a tableau cut short by the stop is the stop, not a failure
            raise
        finally:
            spent = self.clock() - started
            self.beam_s += spent
            self._close_beam()
        # On the record before it is judged: the beam was open, and a bad reply is evidence.
        state = to_state(reading.coefficients)
        probe = float(state["FWHM"][0]) if "FWHM" in state else 0.0
        self.counts[kind] = self.counts.get(kind, 0) + 1
        dose = dose_of(self.profile, kind, self.exposure_s)
        if dose is not None:
            self.dose += dose
        self.emit(
            "measure", kind=kind, elapsed_s=spent, probe_px=probe, dose_e_per_a2=dose,
            dose_total=self.dose if dose is not None else None, raw=reading.raw,
        )
        self._check_stop()
        lo, hi = tableau.probe_px
        if not lo <= probe <= hi:
            raise RunFailed(f"invalid {kind} reading (probe {probe:.1f} px): get near focus first")
        missing = [
            k for k in self._required(kind) if k not in state or not np.isfinite(state[k]).all()
        ]
        if missing:
            hint = (
                "; if your gateway's default fit leaves a term out, see policy.tableau_params in "
                "the tool card" if kind in TABLEAU_TYPES else ""
            )
            raise RunFailed(
                f"the {kind} reply has no {', '.join(missing)}: it cannot be judged{hint}"
            )
        return state

    def _write(self, intent: Write) -> WriteResult:
        self._check_stop()
        payload = {
            "round": intent.round,
            "term": intent.term,
            "each": intent.each,
            "pieces": intent.pieces,
            "fraction": intent.fraction,
            "why": intent.why,
        }
        if self.writes == "dry":
            self.emit("write", sent=False, dry=True, **payload)
            return WriteResult(sent=False)
        if self.writes == "confirm":
            self.emit("pending", **payload)
            assert self.approve is not None
            answer = self.approve(intent)
            self._check_stop()
            if not answer:
                self.emit("write", sent=False, skipped=True, **payload)
                return WriteResult(sent=False, skipped=True)
        seqs: list[int] = []
        try:
            booked_before = self._booked_this_run()
            for _ in range(intent.pieces):
                self._check_stop()
                value = (float(intent.each[0]), float(intent.each[1]))
                entry = self.corrector.nudge(
                    intent.term, value, gui_idle=self.gui_idle, why=intent.why, run=self.run_id,
                    started_by=self.started_by,
                )
                self.n_writes += 1
                seqs.append(entry["seq"])
        except Exception as exc:
            # Some pieces may have gone out: the record must say which. A piece that timed out is
            # booked as sent, the worse case, and may have been applied.
            late = sorted(self._booked_this_run() - booked_before - set(seqs))
            seqs.extend(late)
            self.n_writes += len(late)
            self.emit(
                intent.event, sent=bool(seqs), partial=True, ledger=seqs,
                failed=f"{type(exc).__name__}: {exc}", **payload,
            )
            raise
        self.emit(intent.event, sent=True, ledger=seqs, **payload)
        return WriteResult(sent=True)

    # -- the fine tune's intents ----------------------------------------------------------

    def _booked_this_run(self) -> set[int]:
        ledger = getattr(self.corrector, "ledger", None)
        if ledger is None:
            return set()
        return {e["seq"] for e in ledger.live() if e.get("run") == self.run_id}

    def _set_field(self, field_m: float) -> None:
        """A frame is read at the field it was asked at, so that is read back each time: a clamped
        write, or a hand on the console, would give every reading after it the wrong pixel."""
        if self._field_at_start is None:
            self._field_at_start = self.column.field_of_view_m()
        if self._field_now != field_m:
            self._field_now = field_m  # first: a call that times out may still have applied
            self.column.set_field_of_view_m(field_m)
        got = self.column.field_of_view_m()
        if got is None or abs(got / field_m - 1.0) > self.profile.tableau.field_tolerance:
            raise Refused(
                f"the field reads {None if got is None else f'{got * 1e9:.2f} nm'}, not "
                f"{field_m * 1e9:.2f} nm: something else has it, or it cannot be set"
            )

    def _look(self, intent: Look) -> list[np.ndarray]:
        self._check_stop()
        self._set_field(intent.field_m)
        per_frame = frame_dose(self.profile, intent.size_px, intent.dwell_s, intent.field_m)
        started = self.clock()
        self.emit(
            "tableau", kind="Look", round=intent.round, tag=intent.tag, frames=intent.frames,
            field_m=intent.field_m,
        )
        frames: list[np.ndarray] = []
        try:
            for _ in range(intent.frames):
                self._check_stop()
                try:
                    # What was just scanned counts whatever happens next: it was dose.
                    self.frames += 1
                    if per_frame is not None:
                        self.dose += per_frame
                    frames.append(self.column.acquire_frame(intent.size_px, intent.dwell_s))
                finally:
                    self._close_beam()
        except Stopped as exc:
            # The frames scanned before it were dose, and the record must count their beam time.
            self.emit(
                "measure", kind="Look", tag=intent.tag, elapsed_s=self.clock() - started,
                failed=str(exc), dose_total=self.dose if per_frame is not None else None,
            )
            raise
        except Exception as exc:
            self.emit(
                "measure", kind="Look", tag=intent.tag, elapsed_s=self.clock() - started,
                failed=f"{type(exc).__name__}: {exc}",
            )
            self._check_stop()  # a frame cut short by the stop is the stop, not a failure
            raise
        finally:
            self.beam_s += self.clock() - started
        self.emit(
            "measure", kind="Look", tag=intent.tag, elapsed_s=self.clock() - started,
            frames=len(frames), dose_e_per_a2=None if per_frame is None else per_frame * len(frames),
            dose_total=self.dose if per_frame is not None else None,
        )
        self._check_stop()
        return frames

    def _knob(self, intent: Knob) -> None:
        self._check_stop()
        policy = self.corrector.policy
        if policy.knobs != "on":
            raise Refused(
                f"policy.knobs is {policy.knobs}: a site turns the stigmator and the objective on "
                "in its local policy file"
            )
        if intent.name == "stig":
            here = [float(v) for v in self.column.stigmator()]
            target = [here[0] + intent.dx, here[1] + intent.dy]
            if max(abs(v) for v in target) > policy.max_stig:
                raise Refused(
                    f"the stigmator would read ({target[0]:+.5f}, {target[1]:+.5f}), past "
                    f"+-{policy.max_stig:g} (policy.max_stig)"
                )
            send = lambda p: self.column.set_stigmator(p[0], p[1])
        elif intent.name == "focus":
            here = [float(self.column.defocus_m())]
            target = [here[0] + intent.dx]
            if abs(target[0]) > policy.max_focus_m:
                raise Refused(
                    f"the objective would read {target[0] * 1e9:+.1f} nm, past "
                    f"+-{policy.max_focus_m * 1e9:.0f} nm (policy.max_focus_m): take it up by Z"
                )
            send = lambda p: self.column.set_defocus_m(p[0])
        else:
            raise TypeError(f"no knob is called {intent.name!r}")
        self._knob_first.setdefault(intent.name, list(here))
        self._knob_last[intent.name] = target  # first: a call that times out may still have applied
        send(target)
        self.knob_moves += 1
        # What the column says, not what was asked: it may round.
        reads = self.column.stigmator() if intent.name == "stig" else (self.column.defocus_m(),)
        self.emit(
            "knob", round=intent.round, name=intent.name, before=here,
            after=[float(v) for v in reads], why=intent.why,
        )

    def _keep(self, intent: KeepImage) -> dict[str, str]:
        if self.images_dir is None:
            return {}
        self.images_dir.mkdir(parents=True, exist_ok=True)
        image = self.images_dir / f"{intent.tag}.npy"
        np.save(image, np.asarray(intent.mean, dtype=np.float32))
        kept = {"image": str(image)}
        if intent.cell is not None:
            cell = self.images_dir / f"{intent.tag}_cell.npy"
            np.save(cell, np.asarray(intent.cell, dtype=np.float32))
            kept["cell"] = str(cell)
        return kept

    def _do(self, intent: Any) -> Any:
        if isinstance(intent, Measure):
            return self._measure(intent.kind)
        if isinstance(intent, Write):
            return self._write(intent)
        if isinstance(intent, Elapsed):
            return self.minutes()
        if isinstance(intent, Stats):
            return self.stats()
        if isinstance(intent, Emit):
            self.emit(intent.event, **intent.data)
        elif isinstance(intent, KeepOffset):
            self.offsets.keep(
                intent.offset, self.exposure_s, f"{self.run_id}: {intent.source}", intent.s3
            )
        elif isinstance(intent, Look):
            return self._look(intent)
        elif isinstance(intent, Knob):
            self._knob(intent)
        elif isinstance(intent, KeepImage):
            return self._keep(intent)
        else:
            raise TypeError(f"a plan yielded {intent!r}")
        return None

    def _drive(self, plan: Plan) -> dict[str, Any]:
        answer: Any = None
        while True:
            try:
                intent = plan.send(answer)
            except StopIteration as done:
                return dict(done.value or {})
            answer = self._do(intent)

    def _still_standing(self) -> str:
        """What a fine tune that did not finish has left moved, in words."""
        ledger = getattr(self.corrector, "ledger", None)
        totals: dict[str, np.ndarray] = {}
        for entry in [] if ledger is None else ledger.live():
            if entry.get("run") == self.run_id and "value_m" in entry:
                totals[entry["name"]] = totals.get(entry["name"], np.zeros(2)) + entry["value_m"]
        parts = [
            f"{name} sent {show_value(name, value)}"
            for name, value in totals.items()
            if float(np.hypot(*value)) > 1e-13
        ]
        if "stig" in self._knob_last:
            dx = self._knob_last["stig"][0] - self._knob_first["stig"][0]
            dy = self._knob_last["stig"][1] - self._knob_first["stig"][1]
            if max(abs(dx), abs(dy)) > 1e-9:
                parts.append(f"the stigmator moved by ({dx:+.5f}, {dy:+.5f})")
        if "focus" in self._knob_last:
            moved = self._knob_last["focus"][0] - self._knob_first["focus"][0]
            if abs(moved) > 1e-13:
                parts.append(f"the objective moved by {moved * 1e9:+.1f} nm")
        return "; ".join(parts)

    # -- one run --------------------------------------------------------------------------

    def _put_back_the_field(self, status: str, reason: str) -> str:
        """A fine tune's field is its own. After a stop nothing more is sent, the field included."""
        if self._field_at_start is None or self._field_now in (None, self._field_at_start):
            return reason
        if status == "stopped" or self.stop.engaged():
            return f"{reason}; the field is left at {self._field_now * 1e9:.1f} nm"
        try:
            self.column.set_field_of_view_m(self._field_at_start)
        except Exception as exc:  # noqa: BLE001 - said in the end event
            return f"{reason}; the field was not put back: {type(exc).__name__}: {exc}".lstrip("; ")
        return reason

    def run(self, plan: Plan, config: Mapping[str, Any]) -> dict[str, Any]:
        """Run the plan to its end, a stop or a failure. Always blanks; always ends the record."""
        self._t0 = self.clock()
        self._fine = config.get("mode") == "fine"
        self.emit(
            "start", schema=SCHEMA, version=__version__, run=self.run_id, writes=self.writes,
            started_by=self.started_by, column=getattr(self.column, "label", "?"),
            config=dict(config), profile=self.profile.to_dict(),
        )
        self._watching.set()
        watcher = threading.Thread(target=self._watch, name="probetune-stop", daemon=True)
        watcher.start()
        # Asked again just before anything goes on the wire, past the checks a write's own
        # status read can take a moment to get through.
        add_door = getattr(self.corrector, "add_door", None)
        if add_door is not None:
            add_door(self._check_stop)
        status, reason, summary = "done", "", {}
        try:
            self.column.blank()  # a beam left open by something else does not sit through a tune
            summary = self._drive(plan)
            reason = str(summary.get("reason", ""))
        except Stopped as exc:
            status, reason = "stopped", str(exc)
        except Refused as exc:
            status, reason = "refused", str(exc)
        except ProbetuneError as exc:
            status, reason = "failed", str(exc)
        except KeyboardInterrupt:
            status, reason = "stopped", "interrupted"
        except Exception as exc:  # noqa: BLE001 - whatever it was, the record gets an end
            status, reason = "failed", f"{type(exc).__name__}: {exc}"
        finally:
            plan.close()
            if add_door is not None:
                self.corrector.remove_door(self._check_stop)
            self._watching.clear()
            watcher.join(timeout=5.0)
            try:
                self._close_beam()
            except Exception as exc:  # noqa: BLE001 - said in the end event, in capitals
                self._beam_failure = str(exc)
            reason = self._put_back_the_field(status, reason)
        if self._beam_failure:
            status = "failed"
            reason = f"{reason}; THE BEAM MAY BE OPEN: {self._beam_failure}".lstrip("; ")
        # The summary's numbers are the tune's, taken before its checks. Without one (a stop, a
        # failure) the run's numbers so far are all there is.
        whole = self.stats()
        end = {**whole, **{k: v for k, v in summary.items() if k != "rounds"}}
        end.update(
            writes=whole["writes"],
            status=status,
            reason=reason,
            total_minutes=whole["minutes"],
            total_beam_open_s=whole["beam_open_s"],
            total_dose_e_per_a2=whole["dose_e_per_a2"],
        )
        if self._fine and status != "done":
            end["left"] = self._still_standing()
        self.emit("end", **end)
        return {**summary, **end, "run": self.run_id}


__all__ = ["SCHEMA", "Driver", "StopSignal", "dose_of"]
