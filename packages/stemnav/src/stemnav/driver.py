"""Executes a plan's intents: where the stop, the beam, the limits and the record live.

A plan says what to do next. The driver does it, and owns everything a plan must not be able to forget:

* the beam is closed and read back after every frame, because an AutoScript frame opens it and leaves it
  open, and a blanker that does not close ends the run in capitals;
* a stage move goes out only with the beam closed, in legs (``plans.legs_for``), each within the cap, the
  stage's travel and the tilt bound, and the stage is read back after it;
* a written field is read back, and one that did not take ends the run;
* the frame budget is checked before each frame, not after;
* a stop ends the run: a watcher blanks at once, and nothing more goes out. A stage move in progress cannot be
  stopped, and the record says so;
* every step goes on the record as it happens, and the record's end says where the stage was left.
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
from .backends import Backend, ColumnState
from .errors import Refused, RunFailed, StemnavError, Stopped
from .plans import MoveStage, Plan, Preload, ReadState, Say, SetField, TakeFrame, Taken, legs_for
from .profile import Profile
from .record import now

#: The events a record holds, in schema version 1: start, state, write, frame, stage, where, round, test_move,
#: note, stop, end.
SCHEMA = 1
_ELEMENTARY_CHARGE = 1.602176634e-19


class StopSignal:
    """The stop: Ctrl-C in this process, or a file any process can create."""

    def __init__(self, files: Iterable[Path | None] = ()) -> None:
        self.files = [Path(f) for f in files if f]
        self._event = threading.Event()
        self._reason = ""

    def request(self, reason: str) -> None:
        self._reason = reason
        self._event.set()

    def engaged(self) -> str | None:
        """Why the run must stop, or ``None``. Once seen, a stop file stays seen."""
        if self._event.is_set():
            return self._reason
        for path in self.files:
            if path.exists():
                self.request(f"the stop file {path}")
                return self._reason
        return None


def frame_dose(current_pa: float | None, field_nm: float, px: int, dwell_s: float) -> float | None:
    """One frame's dose on its field, e/A^2, if the current is known."""
    if current_pa is None:
        return None
    electrons = current_pa * 1e-12 * px * px * dwell_s / _ELEMENTARY_CHARGE
    return electrons / (field_nm * 10.0) ** 2


def plain(value: Any) -> Any:
    """NumPy, paths and non-numbers out of what goes on the record: a record is strict JSON, line by line."""
    if isinstance(value, np.ndarray):
        return plain(value.tolist())
    if isinstance(value, np.generic):
        return plain(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, Mapping):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, ColumnState):
        return plain(value.to_dict())
    return value


def tilt_problem(state: ColumnState, alpha_deg: float) -> str | None:
    """What is wrong with the tilt, for a stage move: unknown is not within bounds."""
    if state.tilt_deg is None:
        return "the tilt is not known"
    for axis in ("alpha", "beta"):
        problem = state.tilt_beyond(axis, state.tilt_deg[axis], alpha_deg)
        if problem:
            return problem
    return None


def travel_problem(state: ColumnState, dx_um: float, dy_um: float) -> str | None:
    """A move against each axis's travel, read from the column. Unknown means refused, not unlimited."""
    limits, stage = state.stage_limits_um or {}, state.stage_um
    for axis, delta in (("x", dx_um), ("y", dy_um)):
        if delta == 0.0:
            continue
        if axis not in limits or stage is None:
            return f"the column did not say the stage's {axis} travel: stop and ask"
        low, high = limits[axis]
        if not low <= stage[axis] + delta <= high:
            return f"the move would take {axis} to {stage[axis] + delta:.2f} um, past its travel"
    return None


class Driver:
    """One run of one plan."""

    def __init__(
        self,
        backend: Backend,
        profile: Profile,
        *,
        command: str,
        run_id: str = "",
        stop: StopSignal | None = None,
        sinks: Iterable[Callable[[dict[str, Any]], None]] = (),
        frames_dir: Path | None = None,
        watch_s: float = 0.05,
    ) -> None:
        self.backend = backend
        self.profile = profile
        self.command = command
        self.run_id = run_id
        self.stop = stop or StopSignal()
        self.sinks = list(sinks)
        self.frames_dir = frames_dir
        self.watch_s = watch_s
        self.frames = 0
        self.legs = 0
        self.dose: float | None = 0.0 if profile.dose.current_pa is not None else None
        self.beam_found_open = 0
        self.start: ColumnState | None = None
        self._t0 = 0.0
        self._emit_lock = threading.Lock()
        self._beam_lock = threading.Lock()
        self._watching = threading.Event()
        self._beam_failure: str | None = None
        self._sink_failure: str | None = None
        self._stop_said = False
        self._moving = False

    # -- the record -----------------------------------------------------------------------------

    def minutes(self) -> float:
        return (self.backend.clock() - self._t0) / 60.0

    def emit(self, event: str, **data: Any) -> None:
        with self._emit_lock:
            record = {
                "event": event,
                "t_min": round(self.minutes(), 4),
                "at": now().isoformat(timespec="seconds"),
                **plain(data),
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

    def _say_stop(self, reason: str) -> None:
        if not self._stop_said:
            self._stop_said = True
            self.emit("stop", reason=reason, stage_move_in_progress=self._moving)

    def _watch(self) -> None:
        """Blank the moment a stop is engaged, and keep it blanked."""
        while self._watching.is_set():
            reason = self.stop.engaged()
            if reason:
                with self._beam_lock:
                    try:
                        if self.backend.is_blanked() is not True:
                            self.backend.blank()
                    except Exception as exc:  # noqa: BLE001 - the run's own end says so too
                        self._beam_failure = f"{type(exc).__name__}: {exc}"
                self._say_stop(reason)
            time.sleep(self.watch_s)

    def _close_beam(self) -> bool:
        """Close the beam and read it back. Returns whether it was found open."""
        with self._beam_lock:
            found_open = self.backend.is_blanked() is not True
            self.backend.blank()
            if self.backend.is_blanked() is not True:
                raise RunFailed("the blanker did not close: the beam may be open")
            return found_open

    def _wait(self, seconds: float) -> None:
        """A wait the stop can cut short."""
        left = seconds
        while left > 0.0:
            self._check_stop()
            piece = min(left, 0.2)
            self.backend.sleep(piece)
            left -= piece

    # -- the intents ----------------------------------------------------------------------------

    def _state(self) -> ColumnState:
        state = self.backend.state()
        self.emit("state", **state.to_dict())
        return state

    def _set_field(self, intent: SetField) -> None:
        self._check_stop()
        fov = self.profile.fov
        if not fov.min_nm <= intent.field_nm <= fov.max_nm:
            raise Refused(
                f"a {intent.field_nm:.0f} nm field is outside {fov.min_nm:g} to {fov.max_nm:g} nm, where this "
                "tool navigates"
            )
        before = self.backend.state().field_nm
        if before is not None and abs(before / intent.field_nm - 1.0) <= 1e-6:
            return
        self.backend.set_field(intent.field_nm)
        got = self.backend.state().field_nm
        self.emit("write", axis="field", from_nm=before, to_nm=intent.field_nm, read_nm=got)
        if got is None or abs(got / intent.field_nm - 1.0) > fov.tolerance:
            raise RunFailed(f"the field reads {got} nm after a write of {intent.field_nm:.0f} nm")

    def _frame(self, intent: TakeFrame) -> Taken:
        self._check_stop()
        settings, policy = self.profile.frame, self.profile.policy
        if self.frames >= policy.max_frames:
            raise RunFailed(f"the frame budget is used up ({policy.max_frames} frames)")
        state = self.backend.state()
        if state.field_nm is None:
            raise RunFailed("the field cannot be read, so a frame's pixel is not known")
        dose = frame_dose(self.profile.dose.current_pa, state.field_nm, intent.px, settings.dwell_s)
        started = self.backend.clock()
        data, failure = None, None
        try:
            data = self.backend.scan(intent.px, settings.dwell_s, settings.detector)
        except Exception as exc:  # noqa: BLE001 - after the beam is closed
            failure = exc
        finally:
            # Whatever the frame did, the beam is shut before anything reads it.
            self.frames += 1
            if dose is not None:
                self.dose = (self.dose or 0.0) + dose
            found_open = self._close_beam()
            self.beam_found_open += int(found_open)
        if failure is not None:
            self._check_stop()
            raise failure
        image = np.asarray(data)
        if image.shape != (intent.px, intent.px):
            raise RunFailed(f"the column returned a {image.shape} frame for {intent.px} px")
        saturated = float(np.mean(image >= settings.saturated_counts))
        saved = self._keep(image, intent.label)
        self.emit(
            "frame",
            label=intent.label,
            n=self.frames,
            field_nm=state.field_nm,
            scan_rotation_rad=state.scan_rotation_rad,
            stage_um=state.stage_um,
            wall_s=self.backend.clock() - started,
            mean=float(image.mean()),
            saturated=saturated,
            dose_e_per_a2=dose,
            beam_found_open=found_open,
            saved=saved,
        )
        self._check_stop()
        if saturated > settings.max_saturated:
            raise RunFailed(
                f"{saturated * 100:.0f} % of the frame is saturated, over {settings.max_saturated * 100:.0f} %: "
                "lower the detector's gain"
            )
        return Taken(data=image, field_nm=float(state.field_nm), state=state, saved=saved)

    def _keep(self, image: np.ndarray, label: str) -> str | None:
        if self.frames_dir is None or not self.profile.frame.keep:
            return None
        self.frames_dir.mkdir(parents=True, exist_ok=True)
        path = self.frames_dir / f"{self.frames:03d}_{label}.npy"
        np.save(path, image)
        return str(path)

    def _move(self, intent: MoveStage) -> dict[str, Any]:
        moves = self.profile.moves
        legs = legs_for(intent.dx_um, intent.dy_um, moves.approach_um, moves.min_leg_um)
        return self._send(legs, intent.dx_um, intent.dy_um, intent.why)

    def _preload(self) -> dict[str, Any] | None:
        a = self.profile.moves.approach_um
        if not self.profile.moves.preload or a <= 0.0:
            return None
        return self._send([(-a, -a), (a, a)], 0.0, 0.0, "the preload: the play taken up upward")

    def _send(self, legs: list[tuple[float, float]], dx_um: float, dy_um: float, why: str) -> dict[str, Any]:
        self._check_stop()
        cap = self.profile.goto.max_move_um
        for dx, dy in legs:
            if max(abs(dx), abs(dy)) > cap + 1e-9:
                raise Refused(f"a leg of ({dx:+.2f}, {dy:+.2f}) um is over the {cap:g} um cap")
        state = self.backend.state()
        problem = tilt_problem(state, self.profile.limits.alpha_deg)
        if problem:
            raise Refused(f"{problem}: no stage move")
        before = dict(state.stage_um or {})
        for n, (dx, dy) in enumerate(legs):
            self._check_stop()
            state = self.backend.state() if n else state
            problem = travel_problem(state, dx, dy)
            if problem:
                raise Refused(problem)
            if self.backend.is_blanked() is not True:
                self._close_beam()
            self._moving = True
            try:
                self.backend.move_stage(dx, dy)
            finally:
                self._moving = False
            self.legs += 1
        after_state = self.backend.state()
        after = dict(after_state.stage_um or {})
        read = [after.get(a, 0.0) - before.get(a, 0.0) for a in ("x", "y")] if before and after else None
        self.emit(
            "stage", dx_um=dx_um, dy_um=dy_um, legs=[list(leg) for leg in legs],
            stage_um=after, read_move_um=read, why=why,
        )
        landing = self.profile.moves.landing_tolerance_um
        if read is not None and max(abs(read[0] - dx_um), abs(read[1] - dy_um)) > landing:
            raise RunFailed(
                f"the stage reads a move of ({read[0]:+.3f}, {read[1]:+.3f}) um after one of "
                f"({dx_um:+.3f}, {dy_um:+.3f}): the move did not go out as sent"
            )
        self._wait(self.profile.goto.settle_s)
        return {"legs": legs, "stage_um": after}

    def _drive(self, plan: Plan) -> dict[str, Any]:
        answer: Any = None
        while True:
            try:
                intent = plan.send(answer)
            except StopIteration as done:
                return dict(done.value or {})
            answer = None
            if isinstance(intent, ReadState):
                answer = self._state()
            elif isinstance(intent, TakeFrame):
                answer = self._frame(intent)
            elif isinstance(intent, MoveStage):
                answer = self._move(intent)
            elif isinstance(intent, Preload):
                answer = self._preload()
            elif isinstance(intent, SetField):
                self._set_field(intent)
            elif isinstance(intent, Say):
                self.emit(intent.event, **intent.data)
            else:
                raise TypeError(f"a plan yielded {intent!r}")

    # -- one run --------------------------------------------------------------------------------

    def _stands(self, *, closed: bool) -> dict[str, Any]:
        """What still stands: read back, so that it is what is true and not what was asked for."""
        out: dict[str, Any] = {
            "beam_closed": closed,
            "frames": self.frames,
            "stage_legs": self.legs,
            "dose_e_per_a2": self.dose,
            "beam_found_open_after_frames": self.beam_found_open,
        }
        try:
            state = self.backend.state()
        except Exception as exc:  # noqa: BLE001 - said in the record, whatever it was
            out["unread"] = f"{type(exc).__name__}: {exc}"
            return out
        out.update(
            stage_um=state.stage_um,
            tilt_deg=state.tilt_deg,
            field_nm=state.field_nm,
            scan_rotation_deg=None
            if state.scan_rotation_rad is None
            else math.degrees(state.scan_rotation_rad),
        )
        start = self.start
        if self.legs and start is not None and start.stage_um and state.stage_um and state.tilt_deg:
            dx = state.stage_um["x"] - start.stage_um["x"]
            dy = state.stage_um["y"] - start.stage_um["y"]
            out["stage_moved_um"] = [dx, dy]
            alpha, beta = (math.radians(state.tilt_deg[k]) for k in ("alpha", "beta"))
            height = abs(dy * math.tan(alpha)) + abs(dx * math.tan(beta))
            out["height_change_up_to_nm"] = height * 1e3
            if math.hypot(dx, dy) < 0.01:
                return out
            out["focus"] = (
                f"at alpha {state.tilt_deg['alpha']:+.1f}, beta {state.tilt_deg['beta']:+.1f} deg a lateral move "
                f"changes the specimen's height, here by up to about {height * 1e3:.0f} nm (|dy tan alpha| + "
                "|dx tan beta|; its sign depends on the holder). Nothing here refocuses"
            )
        return out

    def run(self, plan: Plan, config: Mapping[str, Any]) -> dict[str, Any]:
        """Run the plan to its end, a stop or a failure. Always closes the beam; always ends the record."""
        self._t0 = self.backend.clock()
        self.emit(
            "start", schema=SCHEMA, version=__version__, run=self.run_id, command=self.command,
            column=getattr(self.backend, "label", "?"), config=dict(config),
            profile=self.profile.to_dict(),
        )
        self._watching.set()
        watcher = threading.Thread(target=self._watch, name="stemnav-stop", daemon=True)
        watcher.start()
        status, reason, summary = "done", "", {}
        try:
            self.start = self._state()
            if self._close_beam():  # a beam left open by something else does not sit through a run
                self.emit("note", text="the beam was found open at the start, and is now closed")
            summary = self._drive(plan)
            reason = str(summary.pop("reason", ""))
        except Stopped as exc:
            status, reason = "stopped", str(exc)
            self._say_stop(reason)
        except Refused as exc:
            status, reason = "refused", str(exc)
        except StemnavError as exc:
            status, reason = "failed", str(exc)
        except KeyboardInterrupt:
            status, reason = "stopped", "interrupted"
            self._say_stop(reason)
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
        stands = self._stands(closed=closed)
        if status == "stopped" and self.legs:
            stands["note"] = "AutoScript cannot stop a stage move in progress: read the stage above"
        end = {**plain(summary), "status": status, "reason": reason, "stands": stands,
               "minutes": self.minutes()}
        self.emit("end", **end)
        return {"command": self.command, "run": self.run_id, **plain(end)}


__all__ = ["SCHEMA", "Driver", "StopSignal", "frame_dose", "plain", "tilt_problem", "travel_problem"]
