"""Executes a plan's intents: where the stop, the beam, the budget and the record live.

A plan says what to do next. The driver does it, and owns everything a plan must not be able to forget:

* the beam is open only during a look or a frame, and is closed and read back after each one. A blanker
  that does not close ends the run in capitals. AutoScript's scan leaves the beam open;
* no dose goes out past the budget. Each look or frame is asked about first, and refused with its reason;
* a stop ends the run: a watcher blanks at once, even with a call in flight, and nothing more goes out. A
  stage move in progress cannot be stopped, and the record says so;
* every step goes on the record as it happens, and the record's end says where the stage and probe were left;
* a FluCam look takes the HAADF detector out and puts it back, each read back: a detector that does not come
  back in ends the run, and the run's end puts it back whatever happened, even after a stop. The beam is open
  for the exposure and the camera's own calls only, and that time is what is booked;
* a tilt goes one axis at a time, alpha then beta, within the profile's step and bound, each read back; Z moves
  within a window about where the run began. Neither can be stopped once sent.
"""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Callable, Iterable, Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from . import __version__
from .backends import Backend, ColumnState
from .dose import DoseBook, electrons, over_field, over_spot
from .errors import NoPattern, Refused, RunFailed, Stopped, ZonewalkError
from .geometry import frame_offset_nm
from .kikuchi import read_frame
from .plans import (
    NO_PATTERN,
    PLAIN_DISC,
    Frame,
    Look,
    LookResult,
    Moved,
    MoveStage,
    MoveZ,
    Note,
    Plan,
    PoleLook,
    PoleLookResult,
    ReadState,
    RecallTiltMap,
    SetPark,
    StoreTiltMap,
    Tilt,
    classify,
)
from .pole import read_look
from .profile import Profile

#: The events a record holds, in schema version 1: start, state, look, frame, park, stage, moved, note,
#: stop, end; and since the tilt, haadf, tilt, z and map.
SCHEMA = 1


class StopSignal:
    """The stop: Ctrl-C in this process, or a file any process can create."""

    def __init__(self, files: Iterable[Path] = ()) -> None:
        self.files = [Path(f) for f in files]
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


def plain(value: Any) -> Any:
    """Numpy and paths out of what goes on the record."""
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Mapping):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    return value


def state_dict(state: ColumnState) -> dict[str, Any]:
    return {
        "optical_mode": state.optical_mode,
        "vacuum": state.vacuum,
        "valves": state.valves,
        "scan_rotation_rad": state.scan_rotation_rad,
        "field_nm": state.field_nm,
        "park": None if state.park is None else list(state.park),
        "stage_um": state.stage_um,
        "tilt_deg": state.tilt_deg,
        "tilt_limits_deg": None if state.tilt_limits_deg is None else {k: list(v) for k, v in state.tilt_limits_deg.items()},
        "blanked": state.blanked,
        "haadf_inserted": state.haadf_inserted,
        "screen_inserted": state.screen_inserted,
    }


def place_of(state: ColumnState) -> dict[str, float] | None:
    """Where the stage is, as the dose ledger compares it."""
    if state.stage_um is None or state.tilt_deg is None:
        return None
    return {
        "x_um": state.stage_um["x"],
        "y_um": state.stage_um["y"],
        "z_um": state.stage_um["z"],
        "alpha_deg": state.tilt_deg["alpha"],
        "beta_deg": state.tilt_deg["beta"],
    }


class Driver:
    """One run of one plan."""

    def __init__(
        self,
        backend: Backend,
        profile: Profile,
        book: DoseBook,
        *,
        current_pa: float,
        budget: float,
        command: str,
        run_id: str,
        stop: StopSignal,
        sinks: Iterable[Callable[[dict[str, Any]], None]] = (),
        frames_dir: Path | None = None,
        watch_s: float = 0.05,
        map_path: Path | None = None,
    ) -> None:
        self.backend = backend
        self.profile = profile
        self.book = book
        self.current_pa = current_pa
        self.budget = budget
        self.command = command
        self.run_id = run_id
        self.stop = stop
        self.sinks = list(sinks)
        self.frames_dir = frames_dir
        self.watch_s = watch_s
        self.map_path = None if map_path is None else Path(map_path)
        self.progress: dict[str, Any] = {}
        self.looks = 0
        self.frames = 0
        self.beam_open_s = 0.0
        self.total_electrons = 0.0
        self.stage_moves = 0
        self.tilts = 0
        self.z_moves = 0
        self.look_open_s: list[float] = []
        self._haadf_out = False
        self._haadf_used = False
        self._haadf_failure: str | None = None
        self._t0 = 0.0
        self._emit_lock = threading.Lock()
        self._beam_lock = threading.Lock()
        self._watching = threading.Event()
        self._open_since: float | None = None
        self._beam_failure: str | None = None
        self._sink_failure: str | None = None
        self._overran = False
        self._park: tuple[float, float] = (0.5, 0.5)
        self._field_nm = 0.0
        self._last_panel: np.ndarray | None = None
        self._shift_at_start = np.zeros(2)
        self._stop_said = False

    # -- the record -----------------------------------------------------------------------------

    def minutes(self) -> float:
        return (self.backend.clock() - self._t0) / 60.0

    def emit(self, event: str, **data: Any) -> None:
        with self._emit_lock:
            record = {
                "event": event,
                "t_min": round(self.minutes(), 4),
                "at": datetime.now(UTC).astimezone().isoformat(timespec="seconds"),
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

    def _watch(self) -> None:
        """Blank the moment a stop is engaged and keep it blanked; blank too if a look overruns."""
        max_open = self.profile.look.max_open_s
        while self._watching.is_set():
            reason = self.stop.engaged()
            overrun = self._open_since is not None and self.backend.clock() - self._open_since > max_open
            if reason or overrun:
                with self._beam_lock:
                    try:
                        if self.backend.is_blanked() is not True:
                            self.backend.blank()
                    except Exception as exc:  # noqa: BLE001 - the run's own end says so too
                        self._beam_failure = f"{type(exc).__name__}: {exc}"
                if overrun:
                    self._overran = True
                if reason:
                    self._say_stop(reason)
            time.sleep(self.watch_s)

    def _say_stop(self, reason: str) -> None:
        if not self._stop_said:
            self._stop_said = True
            self.emit("stop", reason=reason)

    def _open_beam(self) -> None:
        with self._beam_lock:
            self._check_stop()
            self.backend.unblank()
            self._open_since = self.backend.clock()

    def _close_beam(self) -> bool:
        """Close and read back. Says whether it was found open."""
        with self._beam_lock:
            was_open = self.backend.is_blanked() is not True
            self.backend.blank()
            self._open_since = None
            if self.backend.is_blanked() is not True:
                raise RunFailed("the blanker did not close: the beam may be open")
            return was_open

    def _try_to_close(self) -> Exception | None:
        """Close the beam, handing back what went wrong, so that the dose gets booked first."""
        try:
            self._close_beam()
        except Exception as exc:  # noqa: BLE001 - raised by the caller, once the books are right
            return exc
        return None

    # -- the budget -----------------------------------------------------------------------------

    def _cost_of_a_look(self, open_s: float) -> float:
        return over_spot(self.current_pa, open_s, self.profile.look.footprint_nm)

    def _ask_for_look(self, offset_nm: np.ndarray, label: str, open_s: float | None = None) -> None:
        open_s = self.profile.look.open_s if open_s is None else open_s
        cost, there = self._cost_of_a_look(open_s), self.book.at(offset_nm)
        if there + cost > self.budget:
            raise Refused(
                f"look '{label}' would put {cost:.3g} e/A^2 on a place that already has {there:.3g}, past "
                f"the budget of {self.budget:.3g} e/A^2 (a parked look spreads {self.current_pa:g} pA for "
                f"{open_s:g} s over {self.profile.look.footprint_nm:g} nm)"
            )

    def _cost_of_a_frame(self) -> tuple[float, float]:
        settings = self.profile.frame
        seconds = settings.px**2 * settings.dwell_s
        return over_field(self.current_pa, seconds, self._field_nm), seconds

    def _ask_for_frame(self, label: str) -> None:
        cost, _ = self._cost_of_a_frame()
        there = self.book.at(frame_offset_nm(self._park, self._field_nm))
        if there + cost > self.budget:
            raise Refused(
                f"frame '{label}' would take the place under the probe from {there:.3g} past the budget of "
                f"{self.budget:.3g} e/A^2"
            )

    # -- the intents ----------------------------------------------------------------------------

    def _state(self) -> ColumnState:
        state = self.backend.state()
        if state.field_nm is not None:
            self._field_nm = state.field_nm
        if state.park is not None:
            self._park = state.park
        self.emit("state", **state_dict(state))
        return state

    def _set_park(self, park: tuple[float, float], why: str) -> None:
        self._check_stop()
        margin = self.profile.walk.park_margin
        if not (margin < park[0] < 1.0 - margin and margin < park[1] < 1.0 - margin):
            raise RunFailed(f"the park ({park[0]:.3f}, {park[1]:.3f}) is outside the field's margin")
        if self.backend.is_blanked() is not True:
            self._close_beam()
        self.backend.set_park(park[0], park[1])
        self._park = (float(park[0]), float(park[1]))
        self.emit("park", park=list(park), why=why)

    def _look(self, intent: Look) -> LookResult:
        self._check_stop()
        park = intent.park if intent.park is not None else self._park
        offset = frame_offset_nm(park, self._field_nm)
        self._ask_for_look(offset, intent.label)
        if intent.park is not None:
            self._set_park(intent.park, f"look {intent.label}")
        started = self.backend.clock()
        self._open_beam()
        panel, mrad_per_px = None, 0.0
        failure: Exception | None = None
        try:
            self.backend.sleep(self.profile.look.settle_s)
            panel, mrad_per_px = self.backend.camera_frame()
        except Exception as exc:  # noqa: BLE001 - after the beam is closed
            failure = exc
        spent = self.backend.clock() - started
        not_closed = self._try_to_close()
        # Booked whatever else went wrong: the dose landed.
        dose = over_spot(self.current_pa, spent, self.profile.look.footprint_nm)
        self.book.add_look(offset, dose, label=intent.label, run=self.run_id)
        self.looks += 1
        self.beam_open_s += spent
        self.total_electrons += electrons(self.current_pa, spent)
        if failure is not None:
            self.emit("look", label=intent.label, park=list(park), open_s=spent, failed=str(failure))
        if not_closed is not None:
            raise not_closed
        self._check_stop()  # a frame cut short by the stop is the stop, not a failure or a reading
        if failure is not None:
            raise failure
        self._check_overrun()
        result = self._read(panel, mrad_per_px, park)
        self._keep(intent.label, panel)
        self.emit(
            "look", label=intent.label, open_s=spent, dose_e_per_a2=dose, dose_here=self.book.at(offset),
            **result.to_dict(),
        )
        self._check_stop()
        return result

    # -- the FluCam look and the HAADF detector -------------------------------------------------

    def _wait_haadf(self, inserted: bool) -> bool:
        """Poll the detector's read-back until it says ``inserted``, for up to the profile's wait."""
        deadline = self.backend.clock() + self.profile.flucam.haadf_wait_s
        while True:
            if self.backend.haadf_inserted() is inserted:
                return True
            if self.backend.clock() >= deadline:
                return False
            self.backend.sleep(0.2)

    def _retract_haadf(self) -> None:
        self._check_stop()
        self._haadf_out = self._haadf_used = True  # from here on, the run's end puts it back
        self.backend.retract_haadf()
        if not self._wait_haadf(False):
            raise RunFailed(
                f"the HAADF detector did not read back retracted within {self.profile.flucam.haadf_wait_s:g} s: "
                "no look"
            )
        self.emit("haadf", inserted=False)
        self.backend.sleep(self.profile.flucam.haadf_settle_s)

    def _insert_haadf(self) -> str | None:
        """Put the detector back and read it back. What went wrong, or ``None``. Never raises."""
        try:
            self.backend.insert_haadf()
            if not self._wait_haadf(True):
                return (
                    f"the HAADF detector did not read back inserted within {self.profile.flucam.haadf_wait_s:g} s "
                    "after a look"
                )
        except Exception as exc:  # noqa: BLE001 - said by the caller
            return f"the HAADF detector could not be put back: {type(exc).__name__}: {exc}"
        self._haadf_out = False
        self.emit("haadf", inserted=True)
        self.backend.sleep(self.profile.flucam.haadf_settle_s)
        return None

    def _pole_look(self, intent: PoleLook) -> PoleLookResult:
        """Detector out, beam open for the exposure, beam closed, detector in, each read back; then read it."""
        self._check_stop()
        settings = self.profile.flucam
        park = intent.park if intent.park is not None else self._park
        offset = frame_offset_nm(park, self._field_nm)
        self._ask_for_look(offset, intent.label, settings.exposure_s)
        if intent.park is not None:
            self._set_park(intent.park, f"look {intent.label}")
        if self.backend.is_blanked() is not True:
            self._close_beam()
        self._retract_haadf()
        started = self.backend.clock()
        frame: np.ndarray | None = None
        failure: Exception | None = None
        self._open_beam()
        try:
            frame = self.backend.flucam_frame(settings.exposure_s)
        except Exception as exc:  # noqa: BLE001 - after the beam is closed
            failure = exc
        spent = self.backend.clock() - started
        not_closed = self._try_to_close()
        dose = over_spot(self.current_pa, spent, self.profile.look.footprint_nm)
        self.book.add_look(offset, dose, label=intent.label, run=self.run_id)
        self.looks += 1
        self.look_open_s.append(spent)
        self.beam_open_s += spent
        self.total_electrons += electrons(self.current_pa, spent)
        haadf = self._insert_haadf() if not_closed is None else None
        if failure is not None:
            self.emit("look", label=intent.label, park=list(park), open_s=spent, failed=str(failure))
        if not_closed is not None:
            raise not_closed
        if haadf is not None:
            self._haadf_failure = haadf
            raise RunFailed(f"{haadf}: no frame is taken with it out. Put it in by hand and read it back")
        self._check_stop()
        if failure is not None:
            raise failure
        self._check_overrun()
        if self._last_panel is not None and np.array_equal(frame, self._last_panel):
            raise RunFailed("the camera frame did not change between looks: is it live?")
        self._last_panel = frame
        try:
            reading = read_look(frame, min_bands=settings.min_bands, min_support=settings.min_support)
            result = PoleLookResult(park, reading, settings.px_per_deg)
        except NoPattern as exc:
            result = PoleLookResult(park, None, settings.px_per_deg, why=str(exc))
        self._keep(intent.label, frame)
        self.emit(
            "look", label=intent.label, camera="flucam", exposure_s=settings.exposure_s, open_s=spent,
            dose_e_per_a2=dose, dose_here=self.book.at(offset), **result.to_dict(),
        )
        self._check_stop()
        return result

    # -- tilt and height -------------------------------------------------------------------------

    def _tilt(self, intent: Tilt) -> None:
        """Alpha, then beta, never both at once. Each within the step and the column's range, and read back."""
        self._check_stop()
        settings = self.profile.tilt
        steps = {"alpha": float(intent.dalpha_deg), "beta": float(intent.dbeta_deg)}
        if max(abs(v) for v in steps.values()) > settings.max_step_deg + 1e-9:
            raise Refused(
                f"the tilt ({steps['alpha']:+.2f}, {steps['beta']:+.2f}) deg is over the step of "
                f"{settings.max_step_deg:g} deg"
            )
        state = self.backend.state()
        if state.tilt_deg is None:
            raise Refused("the tilt is not known: no tilt")
        targets = {axis: state.tilt_deg[axis] + steps[axis] for axis in steps}
        for axis, target in targets.items():
            problem = state.tilt_beyond(axis, target, self.profile.limits.alpha_deg)
            if problem:
                raise Refused(f"the tilt would end with {problem}")
        if self.backend.is_blanked() is not True:
            self._close_beam()
        for axis in ("alpha", "beta"):
            if abs(steps[axis]) < 1e-6:
                continue
            self._check_stop()
            self.backend.tilt(**{f"{axis}_deg": targets[axis]})
            self.tilts += 1
            self.backend.sleep(settings.settle_s)
            read = self.backend.state().tilt_deg
            got = None if read is None else read[axis]
            self.emit("tilt", axis=axis, target_deg=targets[axis], read_deg=got, why=intent.why)
            if got is None or abs(got - targets[axis]) > settings.readback_deg:
                raise RunFailed(f"{axis} reads back {got} after a tilt to {targets[axis]:+.2f} deg: no more tilts")

    def _move_z(self, intent: MoveZ) -> None:
        self._check_stop()
        settings = self.profile.tilt
        state = self.backend.state()
        if state.stage_um is None:
            raise Refused("Z is not known: no Z move")
        z = state.stage_um["z"]  # Z goes where the height is: only the stage's travel limits it
        limits = state.stage_limits_um or {}
        if "z" not in limits:
            raise Refused("the column did not say the stage's Z travel: stop and ask")
        if not limits["z"][0] <= z + intent.dz_um <= limits["z"][1]:
            raise Refused(f"the Z move would take Z to {z + intent.dz_um:.2f} um, past its travel")
        if self.backend.is_blanked() is not True:
            self._close_beam()
        self.backend.move_z(intent.dz_um)
        self.z_moves += 1
        self.emit("z", dz_um=intent.dz_um, why=intent.why)
        self.backend.sleep(settings.z_settle_s)

    # -- the tilt map ----------------------------------------------------------------------------

    def _recall_map(self) -> Any:
        """The stored tilt map if it is fresh and near, else ``None``. The record says which."""
        settings = self.profile.tilt
        if self.map_path is None or not self.map_path.exists():
            self.emit("map", used=False, why="none stored")
            return None
        try:
            stored = json.loads(self.map_path.read_text(encoding="utf-8"))
            age_h = (time.time() - float(stored["at_unix"])) / 3600.0
            then = stored["stage_um"]
        except (OSError, ValueError, KeyError, TypeError) as exc:
            self.emit("map", used=False, why=f"unreadable: {exc}")
            return None
        stage = self.backend.state().stage_um or {}
        far = max((abs(stage.get(k, np.inf) - then[k]) for k in ("x", "y")), default=np.inf)
        if age_h > settings.map_max_age_h or far > settings.map_reuse_um:
            self.emit("map", used=False, why=f"{age_h:.1f} h old and {far:.1f} um away", stored=stored)
            return None
        self.emit("map", used=True, age_h=age_h, away_um=far, px_per_deg=stored["px_per_deg"])
        return stored["px_per_deg"]

    def _store_map(self, intent: StoreTiltMap) -> None:
        if self.map_path is None:
            return
        state = self.backend.state()
        entry = {
            "px_per_deg": [list(row) for row in intent.jacobian],
            "stage_um": state.stage_um,
            "tilt_deg": state.tilt_deg,
            "at_unix": time.time(),
            "run": self.run_id,
        }
        self.map_path.parent.mkdir(parents=True, exist_ok=True)
        self.map_path.write_text(json.dumps(plain(entry)), encoding="utf-8")
        self.emit("map", stored=True, px_per_deg=entry["px_per_deg"])

    def _check_overrun(self) -> None:
        if self._overran:
            raise RunFailed(
                f"the beam was open over {self.profile.look.max_open_s:g} s and the watcher closed it: "
                "the camera or the scan did not come back in time"
            )

    def _read(self, panel: np.ndarray, mrad_per_px: float, park: tuple[float, float]) -> LookResult:
        if self._last_panel is not None and np.array_equal(panel, self._last_panel):
            raise RunFailed("the camera frame did not change between looks: is it live?")
        self._last_panel = panel
        camera = self.profile.camera
        try:
            reading = read_frame(panel, fan_min=camera.fan_min)
        except NoPattern as exc:
            return LookResult(NO_PATTERN, park, why=str(exc), mrad_per_px=mrad_per_px)
        disc_mrad = reading.disc.r * mrad_per_px
        if abs(disc_mrad / camera.alpha_mrad - 1.0) > camera.alpha_tolerance:
            raise RunFailed(
                f"the disc reads {disc_mrad:.1f} mrad, not {camera.alpha_mrad:g}: the camera length or the "
                "aperture is not what this profile is for"
            )
        verdict = classify(reading, on_zone_s90=camera.on_zone_s90, bands_min=camera.bands_min)
        # A fan read from a plain disc is its rim and noise: nothing to walk toward.
        pole = None if verdict == PLAIN_DISC else reading.pole_mrad(mrad_per_px)
        return LookResult(verdict, park, reading, pole, mrad_per_px)

    def _frame(self, intent: Frame) -> np.ndarray:
        self._check_stop()
        self._ask_for_frame(intent.label)
        settings = self.profile.frame
        cost, seconds = self._cost_of_a_frame()
        started = self.backend.clock()
        with self._beam_lock:
            self._check_stop()
            self._open_since = started
        image, failure = None, None
        try:
            image = self.backend.scan(settings.px, settings.dwell_s)
        except Exception as exc:  # noqa: BLE001 - after the beam is closed
            failure = exc
        spent = self.backend.clock() - started
        found_open = self.backend.is_blanked() is not True
        not_closed = self._try_to_close()
        # The scan's own time is what lands on the field. The rest of ``spent`` the probe is idle. A scan that
        # failed may have landed some of it, so it is booked too.
        self.book.add_frame(cost, label=intent.label, run=self.run_id)
        self.frames += 1
        self.beam_open_s += seconds
        self.total_electrons += electrons(self.current_pa, seconds)
        if not_closed is not None:
            raise not_closed
        if failure is not None:
            self._check_stop()
            raise failure
        self._keep(intent.label, image)
        self.emit(
            "frame", label=intent.label, wall_s=spent, dose_e_per_a2=cost, found_beam_open=found_open,
        )
        self._check_stop()
        self._check_overrun()
        return np.asarray(image, dtype=float)

    def _move_stage(self, intent: MoveStage) -> None:
        self._check_stop()
        cap = self.profile.centre.max_move_um
        size = max(abs(intent.dx_um), abs(intent.dy_um))
        if size > cap:
            raise Refused(f"the stage move ({intent.dx_um:+.2f}, {intent.dy_um:+.2f}) um is over {cap:g} um")
        state = self.backend.state()
        _within_stage_limits(state, intent.dx_um, intent.dy_um)
        problem = tilt_problem(state, self.profile.limits.alpha_deg)
        if problem:
            raise Refused(f"{problem}: no stage move")
        if self.backend.is_blanked() is not True:
            self._close_beam()
        self.backend.move_stage(intent.dx_um, intent.dy_um)
        self.stage_moves += 1
        self.emit("stage", dx_um=intent.dx_um, dy_um=intent.dy_um, why=intent.why)
        self.backend.sleep(self.profile.centre.settle_s)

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
            elif isinstance(intent, Look):
                answer = self._look(intent)
            elif isinstance(intent, Frame):
                answer = self._frame(intent)
            elif isinstance(intent, SetPark):
                self._set_park(intent.park, intent.why)
            elif isinstance(intent, MoveStage):
                self._move_stage(intent)
            elif isinstance(intent, PoleLook):
                answer = self._pole_look(intent)
            elif isinstance(intent, Tilt):
                self._tilt(intent)
            elif isinstance(intent, MoveZ):
                self._move_z(intent)
            elif isinstance(intent, RecallTiltMap):
                answer = self._recall_map()
            elif isinstance(intent, StoreTiltMap):
                self._store_map(intent)
            elif isinstance(intent, Moved):
                self.book.moved(self._shift_at_start + np.asarray(intent.shift_nm, dtype=float))
                self.emit("moved", shift_nm=list(intent.shift_nm))
            elif isinstance(intent, Note):
                self.emit("note", text=intent.text)
            else:
                raise TypeError(f"a plan yielded {intent!r}")

    def _keep(self, label: str, image: np.ndarray) -> None:
        if self.frames_dir is None:
            return
        self.frames_dir.mkdir(parents=True, exist_ok=True)
        data = np.asarray(image)
        if data.dtype.kind == "f":
            data = data.astype(np.float32)
        np.save(self.frames_dir / f"{self.run_id}_{label}.npy", data)

    # -- one run --------------------------------------------------------------------------------

    def _left(self) -> dict[str, Any]:
        """What still stands: read back, so that it is what is true and not what was asked for."""
        try:
            state = self.backend.state()
        except Exception as exc:  # noqa: BLE001 - said in the end event
            return {"read_failed": f"{type(exc).__name__}: {exc}"}
        place = place_of(state)
        if place is not None:
            self.book.note_place(place)
        keep = ("park", "stage_um", "tilt_deg", "blanked")
        out = {k: v for k, v in state_dict(state).items() if k in keep}
        if self._haadf_used:
            out["haadf_inserted"] = state.haadf_inserted
        out["field_nm"] = state.field_nm
        if state.park is not None and state.field_nm:
            offset = frame_offset_nm(state.park, state.field_nm)
            out["probe_from_field_centre_nm"] = [float(v) for v in offset]
            out["dose_under_probe_e_per_a2"] = self.book.at(offset)
            out["nearest_look_nm"] = self.book.nearest_look_nm(offset)
        return out

    def run(self, plan: Plan, config: Mapping[str, Any]) -> dict[str, Any]:
        """Run the plan to its end, a stop or a failure. Always blanks; always ends the record."""
        self._t0 = self.backend.clock()
        self.emit(
            "start", schema=SCHEMA, version=__version__, run=self.run_id, command=self.command,
            column=getattr(self.backend, "label", "?"), config=dict(config),
            profile=self.profile.to_dict(),
        )
        self._watching.set()
        watcher = threading.Thread(target=self._watch, name="zonewalk-stop", daemon=True)
        watcher.start()
        status, reason, summary = "done", "", {}
        try:
            state = self._state()
            place = place_of(state)
            if place is not None:
                moved = self.book.check_place(
                    place,
                    same_stage_um=self.profile.dose.same_stage_um,
                    same_tilt_deg=self.profile.dose.same_tilt_deg,
                )
                if moved:
                    self.emit("note", text=moved)
            self._shift_at_start = self.book.shift_nm.copy()
            if self._close_beam():  # a beam left open by something else does not sit through this
                self.emit("note", text="the beam was found open at the start, and is now closed")
            summary = self._drive(plan)
            reason = str(summary.get("reason", ""))
        except Stopped as exc:
            status, reason = "stopped", str(exc)
            self._say_stop(reason)
        except Refused as exc:
            status, reason = "refused", str(exc)
        except ZonewalkError as exc:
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
            try:
                self._close_beam()
            except Exception as exc:  # noqa: BLE001 - said in the end event, in capitals
                self._beam_failure = str(exc)
            # A look's detector goes back in whatever ended the run, a stop included: it is a restore, like the
            # blank. Not with the beam perhaps open.
            if self._haadf_out and not self._beam_failure:
                self._haadf_failure = self._insert_haadf() or None
        # Put the probe back on what the plan last settled on. A stop sends nothing more.
        goal = self.progress.pop("park_goal", None)
        if goal is not None and status != "stopped" and not self._beam_failure:
            try:
                self._set_park((float(goal[0]), float(goal[1])), "where the run settled")
            except Exception as exc:  # noqa: BLE001 - the left block reads where it is
                reason = f"{reason}; the probe could not be put back: {exc}".lstrip("; ")
        if self._beam_failure:
            status = "failed"
            reason = f"{reason}; THE BEAM MAY BE OPEN: {self._beam_failure}".lstrip("; ")
        if self._haadf_out:
            status = "failed"
            said = self._haadf_failure or "it was not put back"
            reason = f"{reason}; THE HAADF DETECTOR MAY BE OUT: {said}".lstrip("; ")
        left = self._left()
        if status == "stopped" and (self.stage_moves or self.tilts or self.z_moves):
            left["note"] = "AutoScript cannot stop a stage move or tilt in progress: read the stage above"
        dose = {
            "current_pa": self.current_pa,
            "budget_e_per_a2": self.budget,
            "peak_e_per_a2": self.book.peak(),
            "looks": self.looks,
            "frames": self.frames,
            "beam_open_s": self.beam_open_s,
            "looks_open_s": float(sum(self.look_open_s)),
            "look_open_s_each": [round(v, 3) for v in self.look_open_s],
            "looks_e_per_a2": over_spot(self.current_pa, float(sum(self.look_open_s)), self.profile.look.footprint_nm),
            "electrons": self.total_electrons,
        }
        end = {
            "status": status, "reason": reason, "left": left, "dose": dose, "stage_moves": self.stage_moves,
            "tilt_moves": self.tilts, "z_moves": self.z_moves, "minutes": self.minutes(), **plain(self.progress),
        }
        self.emit("end", **end)
        return {"command": self.command, "run": self.run_id, **end}


def tilt_problem(state: ColumnState, alpha_deg: float) -> str | None:
    """What is wrong with the tilt, for a stage move: unknown is not within bounds."""
    if state.tilt_deg is None:
        return "the tilt is not known"
    for axis in ("alpha", "beta"):
        problem = state.tilt_beyond(axis, state.tilt_deg[axis], alpha_deg)
        if problem:
            return problem
    return None


def _within_stage_limits(state: ColumnState, dx_um: float, dy_um: float) -> None:
    """The move against each axis's travel, read from the column. Unknown means refused, not unlimited."""
    limits, stage = state.stage_limits_um or {}, state.stage_um
    for axis, delta in (("x", dx_um), ("y", dy_um)):
        if axis not in limits or stage is None:
            raise Refused(f"the column did not say the stage's {axis} travel: stop and ask")
        low, high = limits[axis]
        if not low <= stage[axis] + delta <= high:
            raise Refused(f"the stage move would take {axis} to {stage[axis] + delta:.2f} um, past its travel")


__all__ = ["SCHEMA", "Driver", "StopSignal", "place_of", "plain", "state_dict", "tilt_problem"]
