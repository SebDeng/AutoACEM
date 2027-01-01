"""Executes a plan's intents: where the stop, the beam, the limits and the record live.

The plan says what to do next. The driver does it, and owns everything a plan must not be able to forget:

* the beam is closed and read back after every frame, because an AutoScript frame opens it itself and
  leaves it open, and a blanker that does not close ends the run;
* no objective write leaves the limit, and no Z write leaves the window around where the run started;
* every write is read back, and one that did not take ends the run;
* the frame and dose budgets are checked before each frame, not after;
* a stop ends the run: nothing more moves and no further frame is taken, and nothing is put back;
* every step goes on the record as it happens, and the record's last line says what still stands.

One socket carries everything on this column and one call at a time goes through it, so a stop during a
frame blanks when the frame ends, and a stop during a stage move when the move ends. AutoScript cannot
stop a stage move in progress.
"""

from __future__ import annotations

import math
import threading
import time
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import Any

import numpy as np

from . import __version__
from .errors import Refused, RunFailed, StemfocusError, Stopped
from .plan import (
    MoveZ,
    Plan,
    Position,
    ReadPosition,
    Say,
    SetField,
    SetObjective,
    TakeFrame,
    Taken,
)
from .profile import Profile
from .record import now
from .rulers import saturated_fraction

#: The events a record holds, in schema version 1: start, home, write, frame, pair, sweep_frame, sweep,
#: fallback, walk_frame, walk, stop, end.
SCHEMA = 1
_ELEMENTARY_CHARGE = 1.602176634e-19


class StopSignal:
    """The stop: pressed in this process, or a file another process can create."""

    def __init__(self, *flag_files: Path | None) -> None:
        self.flag_files = [Path(f) for f in flag_files if f is not None]
        self._event = threading.Event()
        self._reason = ""

    def request(self, reason: str = "the operator's stop") -> None:
        self._reason = reason
        self._event.set()

    def engaged(self) -> str | None:
        """Why the run must stop, or ``None``. Once seen, a stop file stays seen."""
        if self._event.is_set():
            return self._reason
        for flag in self.flag_files:
            if flag.exists():
                self.request(f"the stop file {flag}")
                return self._reason
        return None


def frame_dose(current_pa: float | None, field_m: float, size_px: int, dwell_s: float) -> float | None:
    """One frame's dose on its field, e/A^2, if the current is known."""
    if current_pa is None:
        return None
    electrons = current_pa * 1e-12 * size_px * size_px * dwell_s / _ELEMENTARY_CHARGE
    return electrons / (field_m * 1e10) ** 2


def _plain(value: Any) -> Any:
    """NumPy and non-numbers out of a record's payload: a record is strict JSON, line by line."""
    if isinstance(value, np.ndarray):
        return _plain(value.tolist())
    if isinstance(value, np.generic):
        return _plain(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, Mapping):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    return value


class Driver:
    """One run of one plan."""

    def __init__(
        self,
        column: Any,
        profile: Profile,
        *,
        sinks: Iterable[Callable[[dict[str, Any]], None]] = (),
        stop: StopSignal | None = None,
        run_id: str = "",
        frames_dir: Path | None = None,
        watch_s: float = 0.1,
    ) -> None:
        self.column = column
        self.profile = profile
        self.sinks = list(sinks)
        self.stop = stop or StopSignal()
        self.run_id = run_id
        self.frames_dir = frames_dir
        self.watch_s = watch_s
        self.clock: Callable[[], float] = getattr(column, "clock", None) or time.monotonic
        self._emit_lock = threading.Lock()
        self._beam_lock = threading.Lock()
        self._t0 = 0.0
        self.frames = 0
        self.dose: float | None = 0.0 if profile.dose.current_pa is not None else None
        self.beam_found_open = 0
        self.home: Position | None = None
        self._watching = threading.Event()
        self._beam_failure: str | None = None
        self._sink_failure: str | None = None

    # -- the record -----------------------------------------------------------------------------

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

    # -- the stop and the beam ------------------------------------------------------------------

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

    def _close_beam(self) -> bool:
        """Close the beam and read it back. Returns whether it was found open."""
        with self._beam_lock:
            found_open = self.column.is_blanked() is not True
            self.column.blank()
            if self.column.is_blanked() is not True:
                raise RunFailed("the blanker did not close: the beam may be open")
            return found_open

    def _wait(self, seconds: float) -> None:
        """A wait the stop can cut short."""
        left = seconds
        while left > 0.0:
            self._check_stop()
            piece = min(left, 0.2)
            self.column.wait(piece)
            left -= piece

    # -- the intents ----------------------------------------------------------------------------

    def _position(self) -> Position:
        return Position(self.column.objective_m(), self.column.z_m(), self.column.field_m())

    def _set_field(self, intent: SetField) -> None:
        self._check_stop()
        before = self.column.field_m()
        if abs(before / intent.field_m - 1.0) <= 1e-6:
            return
        self.column.set_field(intent.field_m)
        got = self.column.field_m()
        self.emit("write", axis="field", from_m=before, to_m=intent.field_m, read_m=got)
        if abs(got / intent.field_m - 1.0) > self.profile.field_tolerance:
            raise RunFailed(
                f"the field reads {got * 1e9:.1f} nm after a write of {intent.field_m * 1e9:.1f} nm"
            )

    def _set_objective(self, intent: SetObjective) -> None:
        self._check_stop()
        limit = self.profile.policy.objective_limit_m
        if limit is None or abs(intent.value_m) > limit:
            raise Refused(
                f"objective {intent.value_m * 1e9:+.1f} nm is outside the limit "
                f"(+-{(limit or 0.0) * 1e9:.0f} nm): the height is corrected by Z"
            )
        before = self.column.objective_m()
        self.column.set_objective(intent.value_m)
        got = self.column.objective_m()
        self.emit(
            "write", axis="objective", from_m=before, to_m=intent.value_m, read_m=got, why=intent.why
        )
        if abs(got - intent.value_m) > self.profile.objective_tolerance_m:
            raise RunFailed(
                f"the objective reads {got * 1e9:+.1f} nm after a write of "
                f"{intent.value_m * 1e9:+.1f} nm"
            )

    def _z_bound(self) -> tuple[float, float]:
        window = self.profile.policy.z_window_m
        if window is None or self.home is None:
            raise Refused("no Z window is stated: nothing may move Z")
        return self.home.z_m - window, self.home.z_m + window

    def _move_z(self, intent: MoveZ) -> None:
        self._check_stop()
        lo, hi = self._z_bound()
        lowest = intent.target_m - intent.approach_m
        if lowest < lo - 1e-12 or intent.target_m > hi + 1e-12:
            raise Refused(
                f"a Z move to {intent.target_m * 1e6:+.3f} um (by way of {lowest * 1e6:+.3f} um) leaves "
                f"the window {lo * 1e6:+.3f} to {hi * 1e6:+.3f} um around the run's start"
            )
        if intent.approach_m > 0.0:
            self._z_write(lowest, intent.why + " (the approach)")
            self._check_stop()
        self._z_write(intent.target_m, intent.why)
        self._wait(self.profile.z.settle_s)

    def _z_write(self, target_m: float, why: str) -> None:
        before = self.column.z_m()
        self.column.move_z_by(target_m - before)
        got = self.column.z_m()
        self.emit("write", axis="z", from_m=before, to_m=target_m, read_m=got, why=why)
        if abs(got - target_m) > self.profile.z.landing_tolerance_m:
            raise RunFailed(
                f"Z reads {got * 1e6:+.3f} um after a move to {target_m * 1e6:+.3f} um: "
                "the move did not land"
            )

    def _take_frame(self, intent: TakeFrame) -> Taken:
        self._check_stop()
        frame = self.profile.frame
        policy = self.profile.policy
        if self.frames >= policy.max_frames:
            raise RunFailed(f"the frame budget is used up ({policy.max_frames} frames)")
        position = self._position()
        dose = frame_dose(
            self.profile.dose.current_pa, position.field_m, frame.size_px, frame.dwell_s
        )
        budget = policy.max_run_dose_e_per_a2
        if budget is not None and dose is not None and (self.dose or 0.0) + dose > budget:
            raise RunFailed(
                f"the next frame would take the run past its dose budget of {budget:g} e/A^2"
            )
        try:
            data = self.column.frame(frame.size_px, frame.dwell_s, frame.detector)
        finally:
            # Whatever the frame did, the beam is shut before anything reads it.
            self.frames += 1
            if dose is not None:
                self.dose = (self.dose or 0.0) + dose
            found_open = self._close_beam()
            self.beam_found_open += int(found_open)
        data = np.asarray(data)
        saturated = saturated_fraction(data, saturated_counts=frame.saturated_counts)
        saved = self._keep(data, intent.label) if frame.keep else None
        self.emit(
            "frame",
            label=intent.label,
            n=self.frames,
            objective_m=position.objective_m,
            z_m=position.z_m,
            field_m=position.field_m,
            mean=float(data.mean()),
            saturated=saturated,
            dose_e_per_a2=dose,
            dose_total=self.dose,
            beam_found_open=found_open,
            saved=saved,
        )
        self._check_stop()
        if saturated > frame.max_saturated:
            raise RunFailed(
                f"{saturated * 100:.0f} % of the frame is saturated, over "
                f"{frame.max_saturated * 100:.0f} %: lower the detector's gain"
            )
        return Taken(data=data, pixel_m=position.field_m / data.shape[0], position=position)

    def _keep(self, data: np.ndarray, label: str) -> str | None:
        if self.frames_dir is None:
            return None
        self.frames_dir.mkdir(parents=True, exist_ok=True)
        path = self.frames_dir / f"{self.frames:03d}_{label}.npy"
        np.save(path, data)
        return path.name

    def _drive(self, plan: Plan) -> dict[str, Any]:
        answer: Any = None
        while True:
            try:
                intent = plan.send(answer)
            except StopIteration as done:
                return dict(done.value or {})
            answer = None
            if isinstance(intent, TakeFrame):
                answer = self._take_frame(intent)
            elif isinstance(intent, ReadPosition):
                answer = self._position()
            elif isinstance(intent, SetObjective):
                self._set_objective(intent)
            elif isinstance(intent, MoveZ):
                self._move_z(intent)
            elif isinstance(intent, SetField):
                self._set_field(intent)
            elif isinstance(intent, Say):
                self.emit(intent.event, **intent.data)
            else:
                raise TypeError(f"a plan yielded {intent!r}")

    # -- one run --------------------------------------------------------------------------------

    def _stands(self, *, closed: bool, near_focus: bool) -> dict[str, Any]:
        """What a person or an agent can rely on after this run. A read that fails is said to fail."""
        out: dict[str, Any] = {
            "beam_closed": closed,
            "near_focus": near_focus,
            "frames": self.frames,
            "dose_e_per_a2": self.dose,
            "beam_found_open_after_frames": self.beam_found_open,
        }
        try:
            now = self._position()
            out.update(objective_m=now.objective_m, z_m=now.z_m, field_m=now.field_m)
            out["xy_m"] = self.column.xy_m()
            if self.home is not None:
                out["started_at"] = {
                    "objective_m": self.home.objective_m,
                    "z_m": self.home.z_m,
                    "field_m": self.home.field_m,
                }
        except Exception as exc:  # noqa: BLE001 - said in the record, whatever it was
            out["unread"] = f"{type(exc).__name__}: {exc}"
        out["holds"] = (
            "only at this stage position, on this material: focus does not transfer to a bent crystal"
            if near_focus
            else "no focus is claimed: the axes are left where the run stopped, and nothing was put back"
        )
        return out

    def run(self, plan: Plan, config: Mapping[str, Any]) -> dict[str, Any]:
        """Run the plan to its end, a stop or a failure. Always closes the beam; always ends the record."""
        self._t0 = self.clock()
        self.emit(
            "start", schema=SCHEMA, version=__version__, run=self.run_id,
            column=getattr(self.column, "label", "?"), config=dict(config),
            profile=self.profile.to_dict(),
        )
        self._watching.set()
        watcher = threading.Thread(target=self._watch, name="stemfocus-stop", daemon=True)
        watcher.start()
        status, reason, summary = "done", "", {}
        try:
            self._close_beam()  # a beam left open by something else does not sit through a run
            self.home = self._position()
            summary = self._drive(plan)
        except Stopped as exc:
            status, reason = "stopped", str(exc)
        except Refused as exc:
            status, reason = "refused", str(exc)
        except StemfocusError as exc:
            status, reason = "failed", str(exc)
        except KeyboardInterrupt:
            status, reason = "stopped", "interrupted"
        except Exception as exc:  # noqa: BLE001 - whatever it was, the record gets an end
            status, reason = "failed", f"{type(exc).__name__}: {exc}"
        finally:
            plan.close()
            self._watching.clear()
            watcher.join(timeout=5.0)
            closed = True
            try:
                self._close_beam()
            except Exception as exc:  # noqa: BLE001 - said in the end event, in capitals
                self._beam_failure = str(exc)
                closed = False
        if self._beam_failure:
            closed = False
            status = "failed"
            reason = f"{reason}; THE BEAM MAY BE OPEN: {self._beam_failure}".lstrip("; ")
        if status == "done" and self.stop.engaged():
            # It finished, and a stop came in during its last call. It is still a stop: say so.
            status, reason = "stopped", str(self.stop.engaged())
        near = status == "done" and bool(summary.get("near_focus"))
        stands = self._stands(closed=closed, near_focus=near)
        end = {**summary, "status": status, "reason": reason, "stands": stands}
        end["minutes"] = self.minutes()
        self.emit("end", **end)
        return {**end, "run": self.run_id}


__all__ = ["SCHEMA", "Driver", "StopSignal", "frame_dose"]
