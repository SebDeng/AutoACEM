"""One TEM action, end to end: door, frames, the plan driver, the step log.

Each call, in order:

1. refuse without a reason and a source — the log is the point of the run;
2. refuse while the operator's STOP flag exists (the door);
3. grab a before-frame;
4. drive the command's plan: the driver checks the stop between steps and
   every cap before the wire, and keeps the intent with each step's outcome;
5. grab the after-frame once the view has settled (a fixed sleep reads
   frames mid-normalisation);
6. append the step-log entry, built from the driver's provenance — the exact
   messages the column received — never from a separate narration;
7. report a refusal or failure as ``failed``, loudly, so nothing reads an
   unchanged frame as the new state.
"""

from __future__ import annotations

import sys
import threading
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import ValidationError

from ..adapters.tem_optics import display_view
from ..config import SiteConfig, create_microscope
from ..events import EventBus
from ..instrument.microscope import Microscope
from ..instrument.types import Frame, FrameMetadata, TemState
from ..plans.driver import PlanDriver
from ..plans.messages import Intent, Plan, ReadTem
from ..png import encode_png_gray8, encode_png_rgb8
from ..recipes.engine import RecipeContext
from .commands import (
    COMMANDS,
    CommandEnv,
    Outcome,
    SavedFrame,
    TemFailed,
    TemRefused,
    action_plan,
)
from .door import Door, EStopEngaged, through_door
from .journal import Journal, parse_src, src_pairs
from .observe import NullObserver, Observation, Observer, frame_warnings, make_observer
from .tiltcomp import CalibrationStore

TOOL = "autoacem tem"


class MissingProvenance(TemRefused):
    """An action without ``why`` and a source: refused, and not logged — there is
    nothing to log it under."""


@dataclass
class ActionOutcome:
    ok: bool
    result: str
    entry: dict[str, Any]
    warnings: list[str] = field(default_factory=list)
    error: BaseException | None = None
    #: For a failure: ``"no"`` when nothing reached the column, ``"maybe"`` when
    #: a write ran (or may have run) before it failed. ``None`` on success.
    column_changed: str | None = None


#: The step kinds that write to the column.
_WRITES = frozenset({"SetTem", "Deflect", "Move", "Blank", "InsertDetector"})
#: Errors raised before a write reaches the wire: a cap, a gate, the stop,
#: the plan's own refusal. An AdapterError is not among them — it is also
#: how a read-back that disagrees after the write is reported.
_BEFORE_THE_WIRE = frozenset(
    {"SafetyError", "NotSupportedError", "EStopEngaged", "Stopped", "TemRefused", "TiltCompRefused"}
)


def column_changed(steps: list[dict[str, Any]]) -> str:
    """``"no"`` if no write in ``steps`` can have reached the column, else ``"maybe"``."""
    for step in steps:
        if step.get("kind") not in _WRITES:
            continue
        error = str(step.get("error", ""))
        if not error or error.split(":", 1)[0] not in _BEFORE_THE_WIRE:
            return "maybe"
    return "no"


class TemSession:
    """The pieces one ``autoacem tem`` call needs, each built only when needed.

    The journal and the observer never touch the column; ``microscope``
    connects on first use, after the door's STOP check, registers this process
    with the E-stop and starts its watcher.
    """

    def __init__(
        self,
        config: SiteConfig,
        *,
        microscope: Microscope | None = None,
        hard_exit: bool = True,
        observer: Observer | None = None,
    ) -> None:
        self.config = config
        self.tem = config.tem
        self.journal = Journal(self.tem.journal_root)
        self.door = Door(self.tem.stop_flag, self.tem.pid_dir)
        self.backend = config.backend.kind
        self._inner = microscope
        self._hard_exit = hard_exit
        self._microscope: Microscope | None = None
        self.stop: threading.Event | None = None
        self.registration = ""
        self._observer = observer

    @property
    def observer(self) -> Observer:
        if self._observer is None:
            self._observer = make_observer(
                self.tem.observer, self.tem.vnc, self.journal, self.backend
            )
        return self._observer

    @property
    def microscope(self) -> Microscope:
        if self._microscope is None:
            if self.door.stop_flag is None and self.backend != "twin":
                # A column without the operator's stop is refused, not warned
                # about: one misspelt key in the site config would otherwise
                # leave every command running through a pressed E-stop.
                raise EStopEngaged(
                    "tem.stop_flag is not configured: the operator's E-stop could not refuse "
                    "this tool, so it will not open the column. Set tem.stop_flag in the site "
                    "config"
                )
            self.door.check()
            self.registration = self.door.register()
            self.stop = self.door.watch(hard_exit=self._hard_exit)
            inner = self._inner if self._inner is not None else create_microscope(self.config)
            self._microscope = through_door(inner, self.door)
        return self._microscope

    def driver(
        self, *, acquisition_budget: int | None = None, exposure_budget_s: float | None = None
    ) -> PlanDriver:
        # The TEM surface stores no frames: no Stash/Fetch/Export ever reaches
        # this context, so it carries no DataStore (see RecipeContext).
        ctx = RecipeContext(
            microscope=self.microscope,
            datastore=None,  # type: ignore[arg-type]
            events=EventBus(),
            data_keys=[],
        )
        return PlanDriver(
            ctx,
            stop=self.stop,
            acquisition_budget=acquisition_budget,
            exposure_budget_s=exposure_budget_s,
        )

    def close(self) -> None:
        """Disconnect and unregister; a failing disconnect never undoes a logged result."""
        try:
            if self._microscope is not None:
                self._microscope.close()
        except Exception as exc:  # noqa: BLE001 - the action is already logged
            print(f"WARNING: disconnect failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        finally:
            self.door.close()

    def grab(self, label: str, *, settle: bool = False, min_wait_s: float = 0.0) -> Observation:
        """A frame, or the reason there is none; an observer failure never blocks an action."""
        try:
            return self.observer.grab(label, settle=settle, min_wait_s=min_wait_s)
        except Exception as exc:  # noqa: BLE001 - reported on the entry and printed
            return Observation(
                path=None,
                info={"observer": self.observer.name, "error": f"{type(exc).__name__}: {exc}"},
            )


def _state_plan() -> Plan[TemState]:
    return (yield ReadTem("state"))


def read_state(session: TemSession, *, why: str = "", src: Any = None) -> TemState:
    """The whole TEM state, read-only, logged as an observation."""
    state = session.driver().drive(_state_plan())
    session.journal.add(
        "observe",
        "Read the column state (read-only)",
        why=why,
        src=src or ["repo:autoacem tem state"],
        saw=state.model_dump_json(),
        verdict="n/a",
        tool=TOOL,
        backend=session.backend,
    )
    return state


def _store_frame(session: TemSession, frame: Frame) -> tuple[str, str]:
    """Write an acquired frame as ``.npy`` (the counts), ``.json`` (its metadata)
    and ``.png`` (a display view); return its stem and its summary line.

    The PNG is for a look, never a measurement: it is the
    high-contrast mapping; the counts are in the ``.npy``, and the scale, the
    detector, the plane and the dose that make them a measurement are in the
    ``.json`` beside it, not only in the summary string.
    """
    stamp = time.strftime("%H%M%S")
    plane = str(frame.metadata.extra.get("plane", "camera"))
    stem = f"frames/{stamp}_{frame.metadata.detector}_{plane}"
    run = session.journal.run_dir()
    (run / "frames").mkdir(parents=True, exist_ok=True)
    # Two exposures in one second (the twin takes many) must not overwrite each other.
    base, n = stem, 1
    while (run / f"{stem}.npy").exists():
        n += 1
        stem = f"{base}_{n}"
    np.save(run / f"{stem}.npy", frame.data)
    (run / f"{stem}.json").write_text(frame.metadata.model_dump_json(indent=1), encoding="utf-8")
    (run / f"{stem}.png").write_bytes(
        encode_png_gray8(display_view(frame.data, "high_contrast"))
    )
    extra = frame.metadata.extra
    if frame.metadata.pixel_size_m:
        scale = f"{frame.metadata.pixel_size_m * 1e9:.3g} nm/px"
    elif "angular_pixel_rad" in extra:
        scale = f"{extra['angular_pixel_rad'] * 1e3:.4g} mrad/px"
    else:  # the column's FluCam: no angular calibration yet
        scale = "scale uncalibrated"
    return stem, (
        f"{frame.metadata.detector} {plane} {frame.data.shape[1]}x{frame.data.shape[0]}, "
        f"{scale}, max {float(frame.data.max()):.0f}, saturated "
        f"{100 * float(extra.get('saturated_fraction', 0.0)):.2f} % -> {stem}.npy"
    )


def _store_frames(session: TemSession, frames: list[Frame]) -> tuple[str, list[str]]:
    """Save every frame of a series; one summary line, and each frame's PNG for the log."""
    stems = [_store_frame(session, frame)[0] for frame in frames]
    first, last = frames[0].metadata, frames[-1].metadata
    span = (last.acquired_at - first.acquired_at).total_seconds()
    peak = max(float(f.data.max()) for f in frames)
    saturated = max(float(f.metadata.extra.get("saturated_fraction", 0.0)) for f in frames)
    plane = str(first.extra.get("plane", "camera"))
    line = (
        f"{len(frames)} x {first.dwell_time_s:g} s {first.detector} {plane} "
        f"{frames[0].data.shape[1]}x{frames[0].data.shape[0]} over {span:.1f} s, max {peak:.0f}, "
        f"saturated up to {100 * saturated:.2f} % -> "
        + ", ".join(f"{stem}.npy" for stem in stems)
    )
    return line, [f"{stem}.png" for stem in stems]


def load_saved_frame(session: TemSession, ref: str) -> SavedFrame:
    """A frame saved by an earlier call, by its ``.npy``, ``.json`` or ``.png`` path or
    its stem, absolute or under the run folder; its sidecar gives the geometry."""
    given = Path(ref)
    stem = given.with_suffix("") if given.suffix in (".npy", ".json", ".png") else given
    run = session.journal.run_dir()
    for base in (stem, run / stem, run / "frames" / stem.name):
        npy, sidecar = base.with_suffix(".npy"), base.with_suffix(".json")
        if npy.is_file() and sidecar.is_file():
            break
    else:
        raise TemRefused(f"no saved frame {ref!r} (looked for its .npy and .json, also in {run})")
    meta = FrameMetadata.model_validate_json(sidecar.read_text(encoding="utf-8"))
    shape = np.load(npy, mmap_mode="r").shape
    return SavedFrame(
        path=str(npy),
        width=int(shape[1]),
        height=int(shape[0]),
        pixel_size_m=float(meta.pixel_size_m),
        binning=int(meta.extra.get("binning", 1)),
        stage=meta.stage,
    )


#: Card colours: the pick in red, the centre of the view in green.
_MARK_RGB = {"pick": (255, 64, 64), "centre": (64, 255, 64)}


def render_card(data: np.ndarray, marks: tuple[tuple[float, float, str], ...]) -> np.ndarray:
    """A frame's display view with its marks: a cross on the pick, a ring on the centre.

    For the checkpoint by eye, never a measurement.
    """
    gray = display_view(data, "high_contrast")
    rgb = np.repeat(gray[..., None], 3, axis=2)
    height, width = gray.shape
    size = max(6, round(0.03 * max(width, height)))
    rows, cols = np.ogrid[:height, :width]
    for u, v, kind in marks:
        colour = _MARK_RGB.get(kind, (255, 255, 0))
        cu, cv = round(u), round(v)
        if kind == "centre":
            ring = np.abs(np.hypot(cols - u, rows - v) - size) < 1.0
            rgb[ring] = colour
            continue
        for du in range(-size, size + 1):
            for t in (-1, 0, 1):
                for x, y in ((cu + du, cv + t), (cu + t, cv + du)):
                    if 0 <= x < width and 0 <= y < height:
                        rgb[y, x] = colour
    return rgb


def _draw_cards(
    session: TemSession, outcome: Outcome, stems: list[str]
) -> list[str]:
    """Render each card next to its frame; return the PNG paths, relative to the run."""
    run = session.journal.run_dir()
    drawn = []
    for card in outcome.cards:
        if isinstance(card.source, int):
            data, base = outcome.frames[card.source].data, stems[card.source]
        else:
            source = Path(card.source)
            data, base = np.load(source), f"frames/{source.stem}"
        out = f"{base}_{card.tag}_{time.strftime('%H%M%S')}.png"
        (run / out).write_bytes(encode_png_rgb8(render_card(data, card.marks)))
        drawn.append(out)
    return drawn


def run_action(
    session: TemSession,
    name: str,
    raw: dict[str, Any],
    *,
    why: str,
    src: Any,
    expect: str = "",
    saw: str = "",
    cmd_line: str = "",
    frames: bool = True,
) -> ActionOutcome:
    """Run one command; the outcome carries the journal entry it wrote."""
    command = COMMANDS.get(name)
    if command is None:
        raise TemRefused(f"unknown TEM command {name!r}; one of {sorted(COMMANDS)}")
    if not why.strip() or not src:
        raise MissingProvenance("an action needs --why and at least one --src kind:ref")
    try:
        sources = parse_src(src)
    except ValueError as exc:
        raise MissingProvenance(str(exc)) from exc
    tem = session.tem
    settle_s = tem.settle_s.get(name, tem.default_settle_s)
    record: dict[str, Any] = {"tool": TOOL, "backend": session.backend}
    error: BaseException | None = None
    what = name
    before = after = Observation(path=None, info={})
    framed = False
    provenance: dict[str, Any] = {}
    #: The camera frames and cards this action saved (PNGs, relative to the run).
    saved: list[str] = []
    restore_failed: list[str] = []
    restore_reported = False
    t0 = time.monotonic()
    try:
        try:
            params = command.params.model_validate(raw)
        except ValidationError as exc:
            what = f"{name} {' '.join(f'{k}={v}' for k, v in raw.items() if v is not None)}"
            raise TemRefused(f"invalid {name} parameters: {exc.errors()[0]['msg']}") from exc
        what = command.describe(params)
        intent = Intent(what=what, why=why, src=src_pairs(sources), expect=expect)
        store = CalibrationStore(session.journal)
        env = CommandEnv(
            tem,
            calibration=store.load() if name == "tilt-comp" else {},
            frame=load_saved_frame(session, params.frame) if command.needs_frame else None,
        )
        # Refuse on the flag before any frame: a stopped column is not a scene to wait on.
        session.door.check()
        if frames:
            before, framed = session.grab("before"), True
        acquisitions, exposure_s = command.budget(params) if command.budget else (None, None)
        driver = session.driver(acquisition_budget=acquisitions, exposure_budget_s=exposure_s)
        try:
            value = driver.drive(action_plan(command, params, env, intent))
        finally:
            provenance = driver.provenance[-1] if driver.provenance else {}
            # The driver records a scope it could not put back (an `--unblank`
            # whose re-blank failed) and carries on: here that is a failure.
            restore_failed = list(driver.restore_failures)
        if isinstance(value, Frame):  # acquire: the frame goes to the run's frames/
            stem, result = _store_frame(session, value)
            saved.append(f"{stem}.png")
        elif isinstance(value, list) and value and isinstance(value[0], Frame):
            result, pngs = _store_frames(session, value)  # acquire --frames N
            saved.extend(pngs)
        elif isinstance(value, Outcome):  # centre-on: a line, frames and cards
            stored = [_store_frame(session, frame) for frame in value.frames]
            saved.extend(f"{stem}.png" for stem, _ in stored)
            cards = _draw_cards(session, value, [stem for stem, _ in stored])
            saved.extend(cards)
            result = "; ".join(
                [value.text, *(line for _, line in stored), *(f"card {c}" for c in cards)]
            )
        elif isinstance(value, dict):  # tilt-comp: the owed sub-step corrections persist
            calibration = store.load()
            calibration["owed_um"] = value["owed_um"]
            store.save(calibration)
            result = str(value["result"])
        else:
            result = str(value)
        if restore_failed:
            restore_reported = True
            raise TemFailed(f"{result}; but the restore failed: {'; '.join(restore_failed)}")
    except Exception as exc:  # noqa: BLE001 - a refusal or failure is logged, then reported
        error = exc
        result = f"EXCEPTION {type(exc).__name__}: {exc}"
        kept_frames: list[Frame] = []
        kept_stems: list[str] = []
        for kept in getattr(exc, "frames", ()):  # the dose is spent: keep its counts
            if not isinstance(kept, Frame):
                continue
            try:
                stem, line = _store_frame(session, kept)
                kept_frames.append(kept)
                kept_stems.append(stem)
                saved.append(f"{stem}.png")
                result += f"; frame kept: {line}"
            except Exception as save_exc:  # noqa: BLE001 - the failure is the news
                result += f"; frame not saved: {save_exc}"
        cards = [
            c
            for c in getattr(exc, "cards", ())
            if not isinstance(c.source, int) or c.source < len(kept_frames)
        ]
        if cards:  # e.g. centre-on's pick, when the look after the move failed
            try:
                drawn = _draw_cards(
                    session, Outcome("", tuple(kept_frames), tuple(cards)), kept_stems
                )
                saved.extend(drawn)
                result += "".join(f"; card {c}" for c in drawn)
            except Exception as card_exc:  # noqa: BLE001 - the failure is the news
                result += f"; card not drawn: {card_exc}"
        if restore_failed and not restore_reported:
            result += f"; and the restore failed: {'; '.join(restore_failed)}"
        record["traceback"] = traceback.format_exc()
    if restore_failed:
        record["restore_failed"] = restore_failed
    if framed:
        after = session.grab("after", settle=True, min_wait_s=settle_s)
    infos = [o.info for o in (before, after) if o.info]
    warnings = frame_warnings(infos)
    for obs in (before, after):
        if "error" in obs.info:
            warnings.append(f"frame not taken: {obs.info['error']}")
    if warnings:
        record["frame_warnings"] = warnings
    changed = None if error is None else column_changed(provenance.get("steps", []))
    if changed is not None:
        record["column_changed"] = changed
    entry = session.journal.add(
        "act",
        what,
        why,
        sources,
        expect=expect,
        saw=saw,
        verdict="failed" if error is not None else "unverified",
        frames=[o.path for o in (before, after) if o.path] + saved,
        cmd=cmd_line,
        result=result,
        duration_s=round(time.monotonic() - t0, 2),
        frame_info=infos,
        steps=provenance.get("steps", []),
        **record,
    )
    return ActionOutcome(
        ok=error is None,
        result=result,
        entry=entry,
        warnings=warnings,
        error=error,
        column_changed=changed,
    )


__all__ = [
    "TOOL",
    "ActionOutcome",
    "MissingProvenance",
    "NullObserver",
    "TemSession",
    "read_state",
    "run_action",
]
