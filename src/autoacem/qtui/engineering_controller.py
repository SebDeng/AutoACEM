"""Interaction state of atomic engineering: bind, draw, persist, run, witness.

Everything the dock and the viewports do not own lives here, so the console
window only wires signals. The controller holds the binding (which window,
which frame), the record being edited, the selected shape, an undo stack,
and the run it launched; it asks the console for the few things only the
console can do (allocate a window, start a run) through ``EngineeringHost``.
"""

from __future__ import annotations

import bisect
import logging
import math
import time
from collections.abc import Iterable
from datetime import datetime
from itertools import accumulate
from typing import Any, Protocol

from pydantic import ValidationError
from PySide6.QtCore import QObject, QTimer
from shiboken6 import isValid

from ..engineering import (
    EngineeringRecord,
    EngineeringStore,
    Programme,
    RunOutcome,
    Shape,
    compile_programme,
)
from ..errors import RecipeError
from ..instrument.types import Frame, TimingOverheads, utc_now
from ..observation.records import FrameRef
from ..plans.patterns import FrameGeometry
from ..recipes.engine import RecipeResult
from .engineering_geometry import (
    Cancel,
    Click,
    DeleteSelected,
    Drag,
    Finish,
    Gesture,
    Hit,
    RotateDrag,
    Undo,
    VertexDrag,
    fraction_to_pixel,
)
from .panels.engineering_panel import EngineeringPanel
from .panels.image_panel import ImagePanel
from .workspace import WorkspacePanel

logger = logging.getLogger(__name__)

_UNDO_DEPTH = 50
#: The vertex index a rotation drag claims in ``_dragging`` — a shape has no
#: vertex there, so a rotation and a corner drag can never be confused.
_ROTATION_HANDLE = -1
#: The preview's frame rate. The marker is a dot on a micrograph, not an
#: instrument reading: thirty a second is smooth and costs one setData.
_TICK_MS = 33
#: Stops the preview will materialise for one walk. ``stops_in_order``
#: expands a scanned pass into its pixel centres, and a region at a fine
#: pitch is tens of millions of them — minutes of tuple building for a
#: picture no one can read. Beyond this the numbers still price the run
#: honestly; only the walk is not drawn.
_WALK_CAP = 200_000
#: A park may reach this much past the frame's half-diagonal before the run
#: would refuse it — ``recipes.beam_pattern._REACH_MARGIN``, mirrored here so
#: the console warns in exactly the terms the driver refuses in.
_REACH_MARGIN = 1.001
#: Beam time is all a run costs until a backend says otherwise.
_NO_OVERHEADS = TimingOverheads()


class EngineeringHost(Protocol):
    """The console, seen from here: a window allocator and a run launcher."""

    def frames_for(self, key: str) -> list[Frame] | None: ...

    def archive_reference(self, frames: list[Frame]) -> str: ...

    def is_archival(self, key: str) -> bool: ...

    def start_run(self, recipe: str, params: dict[str, Any]) -> bool: ...

    def outline(self, recipe: str, params: dict[str, Any]) -> dict[str, Any] | None: ...

    def open_frame(self, key: str, index: int) -> WorkspacePanel | None: ...

    def run_active(self) -> bool: ...

    def status(self, text: str) -> None: ...

    def timing_overheads(self) -> TimingOverheads: ...


def _frame_ref(key: str, index: int, frame: Frame) -> FrameRef:
    data = frame.data
    return FrameRef(
        key=key,
        index=index,
        archival=True,
        shape=tuple(int(n) for n in data.shape),
        dtype=str(data.dtype),
    )


def _first_error(exc: ValidationError) -> str:
    """The first complaint in an operator's language, not pydantic's report."""
    error = exc.errors()[0]
    where = ".".join(str(part) for part in error.get("loc", ()))
    message = str(error.get("msg", "invalid value"))
    return f"{where}: {message}" if where else message


def _panel_of(image_panel: ImagePanel) -> WorkspacePanel | None:
    parent = image_panel.parentWidget()
    return parent if isinstance(parent, WorkspacePanel) else None


def _first_off_frame(programme: Programme, reach_m: float) -> int | None:
    """Position in the walk of the first park the driver would refuse, if any.

    Only the first: a pattern dragged off the frame puts thousands of stops
    outside it, and the operator has to fix one shape either way. Scanned
    passes are counted but not checked — a sub-rectangle of the raster is on
    the frame by construction.

    A pass whose furthest stop is inside the reach is skipped whole, on the
    number the compiler already worked out: the stops of a rotated region are
    a hundred thousand tuples, and walking them per pass per cycle for a
    check that passes is the difference between an edit and a stall.
    """
    offset = 0
    for one in programme.passes:
        if one.mode == "scan" or one.reach_m <= reach_m:
            offset += one.count
            continue
        for index, (x, y, _) in enumerate(one.stops):
            if math.hypot(x, y) > reach_m:
                return offset + index + 1
        offset += len(one.stops)
    return None


def _skip_reason(shape: Shape, fov_m: float) -> str:
    """Why ``compile_programme`` dropped this shape, in the compiler's own words."""
    frame = FrameGeometry(field_of_view_m=fov_m)
    try:
        geometry = shape.region_geometry(frame) if shape.kind == "region" else None
        if geometry is not None and geometry.is_axis_aligned:
            # What ``_passes_of`` builds for a scanned region, built and
            # thrown away: constructing it IS the check — the same call, so
            # the dock says what the run would refuse, word for word, down to
            # a pixel dwell past the scan generator's own limit.
            shape.scan_settings(frame)
        else:
            shape.compile(frame)
    except (ValueError, RecipeError) as exc:
        return str(exc)
    return "it compiles to no stops"


def _toolpath_warnings(
    record: EngineeringRecord,
    programme: Programme,
    overheads: TimingOverheads = _NO_OVERHEADS,
) -> list[str]:
    """The refusals the run would make, said before the beam is unblanked.

    Every line here is a refusal the driver would actually raise, in the
    terms it meters — not a general worry about the numbers. Advice, not a
    veto: the Run button stays live, because the recipe is the one that
    refuses, honestly and by number, and a console that guesses ahead of it
    would eventually guess wrong.
    """
    warnings: list[str] = []
    # The driver's own reach, mirrored: every park must land on the frame the
    # shapes were drawn on (``beam_pattern`` builds the same radius).
    reach_m = record.field_of_view_m * 2**0.5 / 2.0 * _REACH_MARGIN
    off_frame = _first_off_frame(programme, reach_m)
    if off_frame is not None:
        warnings.append(f"stop {off_frame} is off the reference frame")
    # Parked seconds, not total beam time: the exposure ledger meters what
    # the *driver* spends, and an axis-aligned region is spent by the scan
    # generator instead (``BeamPattern.exposure_budget_s``). Warning on the
    # total would refuse a region run the driver would happily accept — the
    # whole beam time is still on the estimate table, as an estimate.
    #
    # The programme's own park passes, not ``worst_case_exposure_s``: the
    # ledger budgets ``min(worst, max_exposure_s)`` and trips on what is
    # actually spent, so a run refuses exactly when the *compiled* parked
    # seconds pass the cap. A path's worst case is its longest possible
    # diagonal at its pitch — several times what it compiles to — and
    # warning on that would be the same false refusal one step milder.
    parked_s = sum(one.seconds for one in programme.passes if one.mode == "parks")
    if parked_s > record.max_exposure_s:
        # "stop", not "refuse": the ledger trips on the park that would
        # overrun, mid-run — everything up to it has already been exposed and
        # the witness of it is kept. Saying "refuse" would promise the
        # operator a run that never started.
        warnings.append(
            f"parked beam time {parked_s:.3g} s exceeds the budget "
            f"{record.max_exposure_s:.3g} s — the run will stop at the budget"
        )
    # A park shorter than the column's own per-park overhead does not make a
    # shorter exposure: the deflector write lands, the probe rests, and the
    # *next* write is what ends it. So the dose per stop is the overhead, and
    # a rotated region at a microsecond pitch deposits orders of magnitude
    # more than its dwell says. Zero-overhead backends (the twin) never say it.
    if overheads.park_s > 0.0:
        below = sum(
            one.count
            for one in programme.passes
            if one.mode == "parks" and one.dwell_s < overheads.park_s
        )
        if below:
            warnings.append(
                f"{below} parks below the column's {overheads.park_s:.3g} s overhead — "
                "dose per stop is the overhead, not the dwell"
            )
    compiled = {one.shape_id for one in programme.passes}
    for n, shape in enumerate(record.shapes, start=1):
        if shape.shape_id not in compiled:
            reason = _skip_reason(shape, record.field_of_view_m)
            warnings.append(f"shape {n} cannot run: {reason}")
    return warnings


class EngineeringController(QObject):
    """One dock, one binding, one record under the cursor."""

    def __init__(
        self,
        store: EngineeringStore,
        panel: EngineeringPanel,
        host: EngineeringHost,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self.store = store
        self._dock = panel
        self._host = host
        self.bound_panel: WorkspacePanel | None = None
        self.bound_ref: FrameRef | None = None
        self.current: EngineeringRecord | None = None
        self.selected_shape_id: str | None = None
        self._open_shape_id: str | None = None  # a points/path shape still taking clicks
        self._dragging: tuple[str, int] | None = None  # (shape_id, vertex) under the mouse
        self._undo: list[list[Shape]] = []
        self._drawing_enabled = True
        self._running_record_id: str | None = None
        self._comparison_record_id: str | None = None
        self._run_started_at: datetime | None = None
        self._run_params: dict[str, Any] = {}
        #: The tool the dock had when a run took drawing away, to give back.
        self._disarmed_tool: str | None = None
        # -- toolpath preview: a cache, a marker and a timer, nothing else.
        self._programme: Programme | None = None
        self._programme_for: str | None = None  # the record the cache belongs to
        self._walk_m: list[tuple[float, float]] | None = None
        self._walk_px: list[tuple[float, float]] | None = None
        self._walk_capped = False
        self._cumulative_s: list[float] = []
        self._pass_ends: list[int] = []
        self._warnings: list[str] = []
        self._marker: int | None = None
        self._played_s = 0.0
        self._last_tick = 0.0
        self._speed = 1.0
        self._playing = False
        self._timer = QTimer(self)
        self._timer.setInterval(_TICK_MS)
        self._timer.timeout.connect(self._tick)

        panel.tool_changed.connect(self._on_tool)
        panel.undo_requested.connect(self._undo_last)
        panel.delete_shape_requested.connect(self._delete_selected)
        panel.shape_selected.connect(self._select_shape)
        panel.shape_params_changed.connect(self._edit_shape)
        panel.record_params_changed.connect(self._edit_record)
        panel.preview_requested.connect(self._preview)
        panel.run_requested.connect(self._run)
        panel.comparison_requested.connect(self._comparison)
        panel.record_selected.connect(self._pick_record)
        panel.open_reference_requested.connect(self._open_reference)
        panel.open_witness_requested.connect(self._open_witness)
        panel.delete_record_requested.connect(self._delete_record)
        panel.new_record_requested.connect(self._new_record)
        panel.play_requested.connect(self.play)
        panel.speed_changed.connect(self.set_speed)
        self.refresh_records()

    # -- binding --------------------------------------------------------------

    def bind(self, panel: WorkspacePanel) -> None:
        """Bind the dock to the frame this window shows now (archiving it if ephemeral)."""
        image = panel.image_panel
        frame = image.current_frame
        key = panel.shown_key
        if (
            frame is None
            or key is None
            or frame.metadata is None
            or not frame.metadata.field_of_view_m
        ):
            self._host.status("atomic engineering: this window shows no frame with a field of view")
            return
        try:
            FrameGeometry.of(frame.metadata)
        except RecipeError as exc:
            self._host.status(f"atomic engineering: {exc}")
            return
        index = image.current_index
        if not self._host.is_archival(key):
            # A pattern must be re-findable next week: an ephemeral frame is
            # copied to the archive first, and the window follows the copy.
            frames = self._host.frames_for(key) or [frame]
            key = self._host.archive_reference(frames)
            panel.show_key_frames(key, frames, index)
        self._finish_open_shape()
        previous = self._panel()
        if previous is not None and previous is not panel:
            # The dock arms one window at a time — the one it is bound to.
            previous.image_panel.set_tool(None)
        self.bound_panel = panel
        self.bound_ref = _frame_ref(key, index, frame)
        drafts = [r for r in self.store.for_frame(key, index) if r.state == "draft"]
        if drafts:
            self.current = drafts[-1]
        else:
            self.current = EngineeringRecord(
                reference=self.bound_ref,
                field_of_view_m=float(frame.metadata.field_of_view_m),
                label=f"engineering {len(self.store.list()) + 1}",
            )
        self.selected_shape_id = None
        self._undo.clear()
        self._dragging = None
        self._sync_dock()
        self._arm_bound_tool()
        self.refresh_records()
        self.on_frame_shown(image)

    def on_panel_closed(self, panel: WorkspacePanel) -> None:
        """The bound window is going away: let go of it, and keep the record.

        The record lives in the store, not in the window — it stays listed,
        openable and runnable. Only the binding dies with the tile.
        """
        if panel is not self.bound_panel:
            return
        self._finish_open_shape()
        self.bound_panel = None
        self.bound_ref = None
        self._sync_dock()

    def _panel(self) -> WorkspacePanel | None:
        """The bound window, or ``None`` once its C++ half has been destroyed.

        Every read of the binding goes through here. A closed tile normally
        announces itself (``on_panel_closed``), but a window can also die with
        its whole workspace, and a wrapper over a deleted object answers plain
        attribute reads with stale data rather than raising — so validity is
        checked, not inferred from an exception.
        """
        panel = self.bound_panel
        if panel is None:
            return None
        if not isValid(panel):
            self.bound_panel = None
            self.bound_ref = None
            return None
        return panel

    def _arm_bound_tool(self) -> None:
        """The dock's armed tool belongs to whichever window holds the binding."""
        panel = self._panel()
        if panel is not None:
            panel.image_panel.set_tool(self._dock.tool if self._drawing_enabled else None)

    def _binding_text(self) -> str | None:
        panel = self._panel()
        if self.bound_ref is None or panel is None:
            return None
        count = max(panel.image_panel.frame_count, 1)
        return f"on {self.bound_ref.key} · frame {self.bound_ref.index + 1}/{count}"

    def _bound_shown(self) -> bool:
        panel = self._panel()
        ref = self.bound_ref
        if panel is None or ref is None:
            return False
        return panel.shown_key == ref.key and panel.image_panel.current_index == ref.index

    def _sync_dock(self) -> None:
        # Suspension is decided first: reading it validates the binding (and
        # drops a window that has been destroyed), so the header below is
        # written from a binding that still exists.
        suspended = self.bound_ref is not None and not self._bound_shown()
        self._dock.set_binding(self._binding_text(), suspended=suspended)
        # The preview first, and the dock reads its programme: one compile per
        # edit answers the shape list, the totals, the estimate table and the
        # warnings. The dock used to compile a second one of its own, which
        # doubled the cost of every keystroke on a record with a big region.
        self.refresh_preview()
        self._dock.show_record(self.current, self.selected_shape_id, programme=self._programme)
        self._dock.set_drawing_enabled(self._drawing_enabled)

    # -- overlays -------------------------------------------------------------

    def on_frame_shown(self, image: ImagePanel) -> None:
        """Decide what this viewport overlays for the frame it now shows."""
        panel = _panel_of(image)
        if panel is None or panel.shown_key is None:
            image.set_overlay(None)
            return
        key, index = panel.shown_key, image.current_index
        if panel is self._panel():
            self._dock.set_binding(self._binding_text(), suspended=not self._bound_shown())
            if self._playing and not self._bound_shown():
                # The bound window has been paged to another frame: the walk
                # is off screen, and a marker crawling over nothing is not a
                # preview. It restarts when the operator comes back.
                self._stop_animation()
        # Every overlay carries the field of view its record was drawn at:
        # a region's pitch is a length, and the frame on screen need not be
        # the one the shapes were authored on.
        if panel is self._panel() and self._bound_shown() and self.current is not None:
            # A record that has run is evidence, and evidence is not dragged
            # about: it is shown in the read-only ink, on the very frame the
            # dock is bound to, so the viewport refuses the gesture the dock
            # already refuses.
            editable = self.current.state == "draft"
            image.set_overlay(
                self.current.shapes,
                "editable" if editable else "plain",
                self.selected_shape_id,
                fov_m=self.current.field_of_view_m,
            )
            image.set_toolpath(self._toolpath_pixels(), self._marker)
            return
        image.set_toolpath(None)  # the walk belongs to the bound frame alone
        drawn = self.store.for_frame(key, index)
        if drawn:
            image.set_overlay(drawn[-1].shapes, "plain", fov_m=drawn[-1].field_of_view_m)
            return
        witnessed = self.store.witnessing(key, index)
        if witnessed:
            image.set_overlay(witnessed[-1].shapes, "witness", fov_m=witnessed[-1].field_of_view_m)
            return
        image.set_overlay(None)

    def refresh_overlays(self, panels: Iterable[WorkspacePanel]) -> None:
        """Re-decide every viewport's overlay — a record saved after a frame was shown."""
        for panel in panels:
            try:
                self.on_frame_shown(panel.image_panel)
            except RuntimeError:  # the window was closed under us
                continue

    def _redraw_bound(self) -> None:
        panel = self._panel()
        if panel is not None:
            self.on_frame_shown(panel.image_panel)

    # -- editing --------------------------------------------------------------

    def _mutable(self) -> bool:
        """A record takes edits only while it is a draft.

        Once a run has ended the record is the evidence of what the beam did,
        and evidence does not change: the dock locks it, and every path that
        writes asks here as well, so a still-armed viewport cannot slip past.
        """
        return self.current is not None and self.current.state == "draft"

    def _editable(self, image: ImagePanel) -> bool:
        panel = self._panel()
        return (
            self._drawing_enabled
            and self._mutable()
            and panel is not None
            and _panel_of(image) is panel
            and self._bound_shown()
        )

    def _snapshot(self) -> None:
        assert self.current is not None
        self._undo.append([s.model_copy() for s in self.current.shapes])
        del self._undo[:-_UNDO_DEPTH]

    def _save(self, record: EngineeringRecord) -> bool:
        """Every write to the store goes through here: a full disk is a
        message and a log line, never a traceback out of a button."""
        try:
            self.store.save(record)
        except OSError as exc:
            logger.exception("engineering: could not save record %s", record.record_id)
            self._host.status(f"atomic engineering: could not save the record: {exc}")
            return False
        return True

    def _persist(self) -> None:
        if self.current is None:
            return
        if self.current.shapes or self.store.get(self.current.record_id) is not None:
            self._save(self.current)
        self._sync_dock()
        self._redraw_bound()
        self.refresh_records()

    def _template(self) -> dict[str, Any]:
        """A new shape inherits the previous shape's exposure settings.

        Its geometry it does not inherit: a box is dragged out square with
        the frame, and turns only when the operator turns it.
        """
        if self.current is None or not self.current.shapes:
            return {}
        last = self.current.shapes[-1]
        return last.model_dump(exclude={"shape_id", "kind", "vertices", "angle_rad"})

    def _on_tool(self, kind: object) -> None:
        self._finish_open_shape()
        tool = kind if isinstance(kind, str) else None
        panel = self._panel()
        if panel is not None:
            panel.image_panel.set_tool(tool)
            if tool is not None:
                panel.image_panel.setFocus()

    def _finish_open_shape(self) -> None:
        """Close the points/path shape taking clicks; a path shorter than 2 is dropped."""
        if self.current is None or self._open_shape_id is None:
            return
        shape = self.current.shape(self._open_shape_id)
        self._open_shape_id = None
        if shape is not None and shape.kind == "path" and len(shape.vertices) < 2:
            self.current.shapes = [s for s in self.current.shapes if s.shape_id != shape.shape_id]
            if self.selected_shape_id == shape.shape_id:
                self.selected_shape_id = None
            self._persist()

    def on_gesture(self, image: ImagePanel, gesture: Gesture) -> None:
        """One gesture from a viewport, meant for the record bound to it."""
        if isinstance(gesture, Undo):
            self._undo_last()
            return
        if not self._editable(image):
            return
        record = self.current
        assert record is not None
        tool = image.tool
        if isinstance(gesture, Click) and tool in ("points", "path"):
            open_shape = record.shape(self._open_shape_id) if self._open_shape_id else None
            self._snapshot()
            if open_shape is None or open_shape.kind != tool:
                shape = Shape(kind=tool, vertices=((gesture.u, gesture.v),), **self._template())
                record.shapes.append(shape)
                self._open_shape_id = shape.shape_id
            else:
                record.replace_shape(
                    open_shape.model_copy(
                        update={"vertices": (*open_shape.vertices, (gesture.u, gesture.v))}
                    )
                )
            self.selected_shape_id = self._open_shape_id
            self._persist()
        elif isinstance(gesture, Drag) and tool == "region":
            if not gesture.done:
                return
            if gesture.u1 - gesture.u0 <= 0.0 or gesture.v1 - gesture.v0 <= 0.0:
                return  # a degenerate box is not a shape
            self._finish_open_shape()
            self._snapshot()
            shape = Shape(
                kind="region",
                vertices=((gesture.u0, gesture.v0), (gesture.u1, gesture.v1)),
                angle_rad=0.0,
                **self._template(),
            )
            record.shapes.append(shape)
            self.selected_shape_id = shape.shape_id
            self._persist()
        elif isinstance(gesture, Finish):
            self._finish_open_shape()
        elif isinstance(gesture, Cancel):
            if self._open_shape_id is not None:
                self._snapshot()
                record.shapes = [s for s in record.shapes if s.shape_id != self._open_shape_id]
                self._open_shape_id = None
                self.selected_shape_id = None
                self._persist()
        elif isinstance(gesture, Hit):
            self._finish_open_shape()
            self._select_shape(gesture.shape_id)
        elif isinstance(gesture, VertexDrag):
            shape = record.shape(gesture.shape_id)
            if shape is None or not 0 <= gesture.vertex_index < len(shape.vertices):
                return
            handle = (gesture.shape_id, gesture.vertex_index)
            if self._dragging != handle:
                # The first event of the drag is the only moment the pre-drag
                # vertex still exists: snapshotting on `done` instead would put
                # the last mouse position on the undo stack, not the start.
                self._snapshot()
                self._dragging = handle
            vertices = list(shape.vertices)
            vertices[gesture.vertex_index] = (gesture.u, gesture.v)
            record.replace_shape(shape.model_copy(update={"vertices": tuple(vertices)}))
            if gesture.done:
                self._dragging = None
                self._persist()
            else:
                self._redraw_bound()
        elif isinstance(gesture, RotateDrag):
            shape = record.shape(gesture.shape_id)
            if shape is None or shape.kind != "region":
                return
            # A rotation is one edit like a vertex drag, snapshotted at the
            # moment the grip is first moved: undo goes back to the angle the
            # box had before the operator started turning it.
            handle = (gesture.shape_id, _ROTATION_HANDLE)
            if self._dragging != handle:
                self._snapshot()
                self._dragging = handle
            angle = min(max(float(gesture.angle_rad), -math.pi), math.pi)
            record.replace_shape(shape.model_copy(update={"angle_rad": angle}))
            if gesture.done:
                self._dragging = None
                self._persist()
            else:
                self._redraw_bound()
        elif isinstance(gesture, DeleteSelected):
            self._delete_selected()

    def _select_shape(self, shape_id: str) -> None:
        if self.current is None or self.current.shape(shape_id) is None:
            return
        self.selected_shape_id = shape_id
        self._dock.show_record(self.current, shape_id)
        self._redraw_bound()

    def _edit_shape(self, shape_id: str, update: dict[str, Any]) -> None:
        if self.current is None or not self._mutable():
            return
        shape = self.current.shape(shape_id)
        if shape is None:
            return
        try:
            # Validated, not copied: model_copy(update=) writes whatever it is
            # given, and a negative dwell would reach the driver as a park.
            edited = Shape.model_validate({**shape.model_dump(), **update})
        except ValidationError as exc:
            self._host.status(f"atomic engineering: {_first_error(exc)}")
            return
        self._snapshot()
        self.current.replace_shape(edited)
        self._persist()

    def _edit_record(self, update: dict[str, Any]) -> None:
        if self.current is None or not self._mutable():
            return
        try:
            edited = EngineeringRecord.model_validate({**self.current.model_dump(), **update})
        except ValidationError as exc:
            self._host.status(f"atomic engineering: {_first_error(exc)}")
            return
        for name in update:
            setattr(self.current, name, getattr(edited, name))
        self._persist()

    def _delete_selected(self) -> None:
        if self.selected_shape_id is None or not self._drawing_enabled or not self._mutable():
            return
        assert self.current is not None
        self._snapshot()
        gone = self.selected_shape_id
        self.current.shapes = [s for s in self.current.shapes if s.shape_id != gone]
        if self._open_shape_id == gone:
            self._open_shape_id = None
        self.selected_shape_id = None
        self._persist()

    def _undo_last(self) -> None:
        if not self._undo or not self._drawing_enabled or not self._mutable():
            return
        assert self.current is not None
        self.current.shapes = self._undo.pop()
        ids = {s.shape_id for s in self.current.shapes}
        if self.selected_shape_id not in ids:
            self.selected_shape_id = None
        if self._open_shape_id not in ids:
            self._open_shape_id = None
        self._persist()

    # -- toolpath preview -----------------------------------------------------

    @property
    def programme(self) -> Programme | None:
        """The passes the current record would run, cached until it is edited.

        ``None`` when there is nothing to run. The compile is not free (a
        park shape materialises its stream), so it is done once per edit and
        held; ``refresh_preview`` is what drops it.
        """
        record = self.current
        if record is None or not record.shapes:
            return None
        if self._programme is None or self._programme_for != record.record_id:
            self._programme = compile_programme(
                record.shapes,
                FrameGeometry(field_of_view_m=record.field_of_view_m),
                schedule=record.schedule,
                cycles=record.cycles,
                overheads=self._overheads(),
            )
            self._programme_for = record.record_id
        return self._programme

    def _overheads(self) -> TimingOverheads:
        """What a park and a scan cost this backend — the column's own numbers."""
        try:
            return self._host.timing_overheads()
        except Exception:  # an estimate must never be the failure
            logger.exception("engineering: could not read the backend's timing overheads")
            return TimingOverheads()

    def refresh_preview(self) -> None:
        """Recompile the programme, re-price it, redraw the walk. Stops the animation.

        Called from every path that changes what would run — an edit, a
        binding, a record switch — because a marker walking last minute's
        programme is worse than no marker at all.
        """
        self._programme = None
        self._programme_for = None
        self._walk_m = None
        self._walk_px = None
        self._walk_capped = False
        self._cumulative_s = []
        self._pass_ends = []
        self._warnings = []
        # After the cache is dropped, so the marker comes off a walk nobody
        # is holding any more rather than off the one being replaced.
        self._stop_animation()
        programme = self.programme
        record = self.current
        if programme is None or record is None:
            self._dock.show_toolpath("", None, [])
            self._push_toolpath()
            return
        self._pass_ends = list(
            accumulate(
                len(one.stops) if one.mode == "parks" else one.pixels for one in programme.passes
            )
        )
        self._warnings = _toolpath_warnings(record, programme, self._overheads())
        self._build_walk(programme)
        self._show_toolpath()

    def _build_walk(self, programme: Programme) -> None:
        """The stops in execution order, and the beam clock that runs beside them."""
        total = self._pass_ends[-1] if self._pass_ends else 0
        if total > _WALK_CAP:
            # Refusing to build is the honest answer: expanding a fine-pitch
            # region into tens of millions of pixel centres would freeze the
            # console for minutes to draw a solid block.
            self._walk_capped = True
            return
        self._walk_m = programme.stops_in_order()
        dwells: list[float] = []
        for one in programme.passes:
            if one.mode == "parks":
                dwells.extend(stop[2] for stop in one.stops)
            else:
                dwells.extend([one.dwell_s] * one.pixels)
        self._cumulative_s = list(accumulate(dwells))

    def _toolpath_pixels(self) -> list[tuple[float, float]] | None:
        """The walk in the bound frame's own pixels, built once per walk.

        Metres from the frame centre become fractions of the field the
        record was drawn at — the same conversion the overlay makes, so ink
        and marker cannot disagree about where a stop is.
        """
        if self._walk_px is not None:
            return self._walk_px
        walk = self._walk_m
        record = self.current
        panel = self._panel()
        if walk is None or record is None or panel is None or not self._bound_shown():
            return None
        frame = panel.image_panel.current_frame
        if frame is None:
            return None
        rows, cols = (int(n) for n in frame.data.shape[:2])
        fov_m = record.field_of_view_m
        self._walk_px = [fraction_to_pixel(x / fov_m, y / fov_m, cols, rows) for x, y in walk]
        return self._walk_px

    def _push_toolpath(self) -> None:
        """Hand the bound viewport the walk and the marker it should show."""
        panel = self._panel()
        if panel is None or not self._bound_shown():
            return
        panel.image_panel.set_toolpath(self._toolpath_pixels(), self._marker)

    def _pass_text(self) -> str:
        programme = self.programme
        record = self.current
        if programme is None or record is None or not programme.passes:
            return ""
        if self._walk_capped:
            total = self._pass_ends[-1] if self._pass_ends else 0
            return f"{total} stops — too many to draw; the numbers below still hold"
        at = bisect.bisect_right(self._pass_ends, self._marker or 0)
        one = programme.passes[min(at, len(programme.passes) - 1)]
        position = {shape.shape_id: n for n, shape in enumerate(record.shapes, start=1)}
        return f"pass {one.index}/{one.total} · {one.kind} {position.get(one.shape_id, 0)}"

    def _show_toolpath(self) -> None:
        programme = self.programme
        estimate = programme.estimate if programme is not None else None
        self._dock.show_toolpath(self._pass_text(), estimate, self._warnings)
        self._push_toolpath()

    def play(self, playing: bool = True) -> None:
        """Start or pause the walk. A pause keeps the marker where it stands."""
        if not playing:
            self._timer.stop()
            self._playing = False
            self._dock.set_playing(False)
            return
        walk = self._toolpath_pixels()
        if not walk:
            self._dock.set_playing(False)
            return
        self._playing = True
        self._dock.set_playing(True)
        if math.isinf(self._speed):
            self._finish_walk()
            return
        if self._marker is None or self._marker >= len(walk) - 1:
            self._marker, self._played_s = 0, 0.0
        self._last_tick = time.monotonic()
        self._timer.start()
        self._show_toolpath()

    def set_speed(self, speed: float) -> None:
        """How much faster than the beam the marker walks; ``inf`` is instant."""
        self._speed = float(speed) if speed > 0.0 else 1.0
        if self._playing and math.isinf(self._speed):
            self._finish_walk()

    def _tick(self) -> None:
        """One frame of the walk: advance the beam clock, then find the stop it is on."""
        if not isValid(self._dock):
            # The dock died without anyone telling the timer (a console torn
            # down mid-walk): stop before painting into a destroyed widget.
            self._timer.stop()
            return
        walk = self._walk_px
        if not walk or not self._cumulative_s:
            self._stop_animation()
            return
        now = time.monotonic()
        self._played_s += (now - self._last_tick) * self._speed
        self._last_tick = now
        # The clock decides how far, not the frame rate: a dwell shorter than
        # a frame passes many stops at once, a long one none at all.
        index = bisect.bisect_right(self._cumulative_s, self._played_s)
        if index >= len(walk):
            self._finish_walk()
            return
        if index != self._marker:
            self._marker = index
            self._show_toolpath()

    def _finish_walk(self) -> None:
        """The end of the programme: the marker stands on the last stop."""
        self._timer.stop()
        self._playing = False
        walk = self._walk_px or []
        self._marker = len(walk) - 1 if walk else None
        self._played_s = self._cumulative_s[-1] if self._cumulative_s else 0.0
        self._dock.set_playing(False)
        self._show_toolpath()

    def _stop_animation(self) -> None:
        """Take the marker off the frame: the programme under it has changed."""
        self._timer.stop()
        self._playing = False
        self._marker = None
        self._played_s = 0.0
        self._dock.set_playing(False)
        self._push_toolpath()

    def shutdown(self) -> None:
        """Stop the preview for good — the console is closing.

        A Qt timer outlives the widgets it drives: nothing else stops this
        one, and a tick after the dock's C++ half is gone would paint into a
        corpse. The walk goes with it, because it indexes a viewport that is
        about to be destroyed.
        """
        self._timer.stop()
        self._playing = False
        self._marker = None
        self._walk_m = None
        self._walk_px = None
        self._cumulative_s = []

    # -- running --------------------------------------------------------------

    def set_drawing_enabled(self, enabled: bool) -> None:
        self._drawing_enabled = enabled
        if not enabled:
            # The column is busy: dock and viewport disarm together, or the
            # panel stays armed for a record no gesture may reach. The
            # preview stops with them — it is a picture of what would run,
            # and something else is running.
            self._stop_animation()
            self._disarmed_tool = self._dock.tool
            self._dock.set_tool(None)
            panel = self._panel()
            if panel is not None:
                panel.image_panel.set_tool(None)
        else:
            # The run took the tool away; the operator did not put it down.
            # It comes back with the beam — but only onto a record that still
            # takes edits, so a finished record is never armed over.
            #
            # The console releases the lock *before* the record takes its
            # outcome, so at this moment a record it ran is still "running"
            # and still refuses edits. That is not the operator putting the
            # tool down: the tool is kept, and ``_after_run`` gives it back
            # once the successor draft exists. Anything else — a record left
            # done, failed or stopped — has ended for good, and the tool goes.
            if not (self.current is not None and self.current.state == "running"):
                tool, self._disarmed_tool = self._disarmed_tool, None
                if tool is not None and self._mutable():
                    self._dock.set_tool(tool)
                    self._arm_bound_tool()
        self._dock.set_drawing_enabled(enabled)

    def owns_active_run(self) -> bool:
        return self._running_record_id is not None or self._comparison_record_id is not None

    def _scan_params(self) -> dict[str, Any]:
        """The reference frame's own scan settings, for the witness and the comparison."""
        assert self.current is not None
        frames = self._host.frames_for(self.current.reference.key)
        if not frames:
            return {}
        frame = frames[min(self.current.reference.index, len(frames) - 1)]
        md = frame.metadata
        params: dict[str, Any] = {"size_px": int(frame.data.shape[0])}
        if md is not None:
            params["dwell_time_s"] = float(md.dwell_time_s)
            params["detector"] = str(md.detector)
        return params

    def _params(self) -> dict[str, Any] | None:
        if self.current is None or not self.current.shapes:
            return None
        if self._host.frames_for(self.current.reference.key) is None:
            self._host.status("atomic engineering: the reference frame is missing from the session")
            return None
        return self.current.to_params(scan=self._scan_params())

    def _preview(self) -> None:
        params = self._params()
        if params is None:
            return
        outline = self._host.outline("beam_pattern", params)
        if outline is not None:
            self._dock.show_preview(outline)

    def _run(self) -> None:
        if self._host.run_active():
            self._host.status("atomic engineering: a run is already in progress")
            return
        if self.current is not None and not self._mutable():
            self._host.status(
                "atomic engineering: this record has already run — edit and run its draft"
            )
            return
        # Before the params are read, not after: a path still taking clicks is
        # dropped here, and a run must never carry a shape the record does not.
        self._finish_open_shape()
        self._stop_animation()  # the beam is about to walk it for real
        params = self._params()
        if params is None or self.current is None:
            return
        record = self.current
        record.state = "running"
        self._save(record)
        self._run_started_at = utc_now()
        self._run_params = params
        self._running_record_id = record.record_id
        if not self._host.start_run("beam_pattern", params):
            record.state = "draft"
            self._save(record)
            self._running_record_id = None
        self._sync_dock()
        self.refresh_records()

    def _comparison(self) -> None:
        """One more frame at the reference's own settings — the operator's before/after."""
        if self._host.run_active() or self.current is None:
            return
        if self._host.frames_for(self.current.reference.key) is None:
            self._host.status("atomic engineering: the reference frame is missing from the session")
            return
        params = self._scan_params()
        self._comparison_record_id = self.current.record_id
        if not self._host.start_run("single_haadf", params):
            self._comparison_record_id = None

    def on_run_finished(self, state: str, result: RecipeResult | None, error: str | None) -> None:
        """Called by the console at every run's terminal state; ignores runs it did not start."""
        if self._comparison_record_id is not None:
            record = self.store.get(self._comparison_record_id)
            self._comparison_record_id = None
            if record is not None and result is not None and result.data_keys:
                key = result.data_keys[-1]
                frames = self._host.frames_for(key)
                if frames:
                    record.follow_ups.append(_frame_ref(key, 0, frames[0]))
                    self._save(record)
            self._after_run()
            return
        if self._running_record_id is None:
            return
        record = self.store.get(self._running_record_id)
        self._running_record_id = None
        if record is None:
            return
        witness: list[FrameRef] = []
        summary = result.summary if result is not None else {}
        for key in summary.get("witness_keys", []):
            frames = self._host.frames_for(key)
            if frames:
                witness.append(_frame_ref(key, 0, frames[0]))
        record.run = RunOutcome(
            started_at=self._run_started_at or utc_now(),
            finished_at=utc_now(),
            recipe="beam_pattern",
            params=self._run_params,
            data_keys=list(result.data_keys) if result is not None else [],
            witness=witness,
            exposed_s=float(summary.get("exposed_s", 0.0)),
            stops=int(summary.get("stops", 0)),
            summary=summary,
            error=error,
        )
        record.state = {"succeeded": "done", "stopped": "stopped"}.get(state, "failed")
        self._save(record)
        if self.current is record:
            self.current = self._successor_draft(record)
            self.selected_shape_id = None
            self._open_shape_id = None
            self._undo.clear()
            self._dragging = None
        self._after_run()

    def _successor_draft(self, record: EngineeringRecord) -> EngineeringRecord:
        """A fresh draft of the finished record, on the same frame.

        The run has made ``record`` evidence, and evidence stops taking edits;
        the operator's next gesture still has to land somewhere. It lands
        here: the same shapes under new identities, the same cycles and
        budget, saved at once so the records list carries it.
        """
        draft = EngineeringRecord(
            reference=record.reference,
            field_of_view_m=record.field_of_view_m,
            label=f"engineering {len(self.store.list()) + 1}",
            shapes=[Shape(**s.model_dump(exclude={"shape_id"})) for s in record.shapes],
            cycles=record.cycles,
            schedule=record.schedule,
            max_exposure_s=record.max_exposure_s,
            blank_between=record.blank_between,
        )
        self._save(draft)
        return draft

    def _after_run(self) -> None:
        # Now the record has taken its outcome and its successor draft exists,
        # the tool the run took can be given back. It could not be given back
        # when drawing was unlocked: the console releases the lock first, and
        # the record was still "running" then (see ``set_drawing_enabled``).
        if self._drawing_enabled and self._disarmed_tool is not None and self._mutable():
            tool, self._disarmed_tool = self._disarmed_tool, None
            self._dock.set_tool(tool)
            self._arm_bound_tool()
        self._sync_dock()
        self.refresh_records()
        self._redraw_bound()

    # -- records list ---------------------------------------------------------

    def refresh_records(self) -> None:
        current = self.current.record_id if self.current is not None else None
        self._dock.show_records(self.store.list(), current)

    def _pick_record(self, record_id: str) -> None:
        record = self.store.get(record_id)
        if record is None:
            return
        bound = self.bound_ref
        drawn_here = (
            bound is not None
            and record.reference.key == bound.key
            and record.reference.index == bound.index
        )
        if drawn_here:
            self._finish_open_shape()
            self.current = record
            self.selected_shape_id = None
            self._undo.clear()
            self._dragging = None
            self._sync_dock()
            self._redraw_bound()
        else:
            # A record drawn on another frame is readable, not editable: the
            # dock shows it, the binding stays where the operator put it.
            # The preview goes blank rather than lie: the numbers on screen
            # would be the bound record's, under another record's name.
            self._stop_animation()
            self._dock.show_record(record, None, editable=False)
            self._dock.show_toolpath("", None, [])
            suspended = self.bound_ref is not None and not self._bound_shown()
            self._dock.set_binding(self._binding_text(), suspended=suspended)

    def _open_reference(self, record_id: str) -> None:
        record = self.store.get(record_id)
        if record is None:
            return
        panel = self._host.open_frame(record.reference.key, record.reference.index)
        if panel is None:
            self._host.status("atomic engineering: the reference frame is missing from the session")
            return
        self.bind(panel)
        if self.current is not None and self.current.record_id != record_id:
            self._pick_record(record_id)

    def _open_witness(self, record_id: str, which: int) -> None:
        record = self.store.get(record_id)
        if record is None:
            return
        refs = (record.run.witness if record.run else []) + record.follow_ups
        if not refs:
            self._host.status("atomic engineering: this record has no witness frame yet")
            return
        ref = refs[min(which, len(refs) - 1)]
        if self._host.open_frame(ref.key, ref.index) is None:
            self._host.status("atomic engineering: the witness frame is missing from the session")

    def _delete_record(self, record_id: str) -> None:
        self.store.delete(record_id)
        if self.current is not None and self.current.record_id == record_id:
            self.current = None
            self.selected_shape_id = None
            self._open_shape_id = None
            # The undo stack held the deleted record's shapes; an undo on the
            # replacement below would have pasted them back in and saved them.
            self._undo.clear()
            self._dragging = None
            panel = self._panel()
            if self.bound_ref is not None and panel is not None:
                frame = panel.image_panel.current_frame
                if frame is not None and frame.metadata is not None:
                    self.current = EngineeringRecord(
                        reference=self.bound_ref,
                        field_of_view_m=float(frame.metadata.field_of_view_m),
                    )
        self._sync_dock()
        self.refresh_records()
        self._redraw_bound()

    def _new_record(self) -> None:
        panel = self._panel()
        if self.bound_ref is None or panel is None:
            return
        frame = panel.image_panel.current_frame
        if frame is None or frame.metadata is None:
            return
        self._finish_open_shape()
        self.current = EngineeringRecord(
            reference=self.bound_ref,
            field_of_view_m=float(frame.metadata.field_of_view_m),
            label=f"engineering {len(self.store.list()) + 1}",
        )
        self.selected_shape_id = None
        self._undo.clear()
        self._dragging = None
        self._sync_dock()
        self.refresh_records()
        self._redraw_bound()


__all__ = ["EngineeringController", "EngineeringHost"]
