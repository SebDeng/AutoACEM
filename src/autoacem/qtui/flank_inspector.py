"""Flank inspector: look at one frame the way the lamella test looks at it.

The lamella test is four numbers derived from a silhouette, and four numbers
are exactly the kind of thing that can be confidently wrong. This window puts
the frame, the silhouette it produced, and the verdict side by side, so a
disagreement is visible rather than argued about.

What it shows, left to right:

* **the DF-S frame**, with the two traced contours drawn on it — the outline
  of *anything present* and the outline of *bulk metal alone*. On a bare
  flank they lie on top of each other; where a window hangs, the first steps
  out and the second does not, and the gap between them is the window.
* **the HAADF frame from the same scan.** Both detectors read out together,
  so the confirming channel costs no extra frame and no extra dose: these are
  the same electrons, sorted by scattering angle.
* **the silhouette itself**, plotted against row: the two contours, the
  thin-ledge gap between them, and any bump the test accepted, with the
  numbers it was accepted on.

Twin-only by construction, like the search lab: it builds its own
:class:`~autoacem.adapters.twin.TwinMicroscope` and cannot reach a column.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QMainWindow,
    QPlainTextEdit,
    QPushButton,
    QSpinBox,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from ..adapters.twin import TwinMicroscope
from ..adapters.twin_samples import HalfGridSample, grid_profile
from ..analysis import (
    estimate_levels,
    find_flank_bumps,
    flank_contour,
    thin_ledge,
)
from ..analysis.carrier import _BULK_ABOVE, _VACUUM_BELOW
from ..config import TwinBackendConfig
from ..instrument.types import ScanSettings, StagePosition
from .theme import palette

_UM = 1e-6
_US = 1e-6
_FOV_M = 22.4e-6
# The flank line — a post's half-width plus its support ridge — comes from
# the sample per post (post_flank_offsets_m): the measured grid has two
# width classes 27 um apart, so one shared 42 um constant would aim inside
# the wide posts' metal.
_OUTER_COLOR = "#d048d0"  # anything present
_BULK_COLOR = "#4a90d9"  # bulk metal only
_BUMP_COLOR = "#3fb950"


class FlankInspectorWindow(QMainWindow):
    """One frame, its silhouette, and the verdict — all three at once."""

    def __init__(self, dark: bool = False, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Flank inspector — digital twin")
        self.resize(1420, 820)
        self._dark = dark

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.addWidget(self._build_controls())
        # After the controls exist, because the world is whatever they say —
        # including the carrier picker, which defaults to the measured grid.
        self._sample = self._make_sample()
        right = QSplitter(Qt.Orientation.Vertical)
        right.addWidget(self._build_views())
        right.addWidget(self._build_report())
        right.setStretchFactor(0, 3)
        right.setStretchFactor(1, 1)
        right.setSizes([520, 240])
        splitter.addWidget(right)
        splitter.setStretchFactor(1, 1)
        self.setCentralWidget(splitter)
        self._refresh_targets()
        self.inspect()

    # -- construction ------------------------------------------------------

    def _build_controls(self) -> QWidget:
        panel = QWidget()
        panel.setMaximumWidth(320)
        layout = QVBoxLayout(panel)

        world = QGroupBox("World")
        form = QFormLayout(world)
        self._carrier_combo = QComboBox()
        # Same two worlds and same default as the search lab: the measured
        # 10GM04 first, the vendor stand-in kept for reproducing older
        # numbers.
        self._carrier_combo.addItem("measured 10GM04", "measured-10gm04")
        self._carrier_combo.addItem("vendor stand-in (450 um pitch)", "vendor")
        self._carrier_combo.currentIndexChanged.connect(self._on_world_changed)
        form.addRow("Carrier", self._carrier_combo)
        self._seed_spin = QSpinBox()
        self._seed_spin.setRange(0, 9999)
        self._seed_spin.setValue(5)
        self._seed_spin.valueChanged.connect(self._on_world_changed)
        form.addRow("Grid seed", self._seed_spin)
        self._lamella_spin = QSpinBox()
        self._lamella_spin.setRange(0, 4)
        self._lamella_spin.setValue(2)
        self._lamella_spin.valueChanged.connect(self._on_world_changed)
        form.addRow("Lamellae", self._lamella_spin)
        layout.addWidget(world)

        where = QGroupBox("Where to look")
        where_form = QFormLayout(where)
        self._target_combo = QComboBox()
        self._target_combo.currentIndexChanged.connect(self.inspect)
        where_form.addRow("Target", self._target_combo)
        self._offset_spin = QDoubleSpinBox()
        self._offset_spin.setRange(-90.0, 90.0)
        self._offset_spin.setSuffix(" um")
        self._offset_spin.setToolTip("Slide along the flank from the target")
        self._offset_spin.valueChanged.connect(self.inspect)
        where_form.addRow("Along flank", self._offset_spin)
        layout.addWidget(where)

        optics = QGroupBox("Optics")
        optics_form = QFormLayout(optics)
        self._px_combo = QComboBox()
        self._px_combo.addItems(["64", "128", "256"])
        self._px_combo.setCurrentText("128")
        self._px_combo.currentIndexChanged.connect(self.inspect)
        optics_form.addRow("Scan size", self._px_combo)
        self._dwell_spin = QDoubleSpinBox()
        self._dwell_spin.setRange(0.1, 100.0)
        self._dwell_spin.setValue(1.0)
        self._dwell_spin.setSuffix(" us")
        self._dwell_spin.valueChanged.connect(self.inspect)
        optics_form.addRow("Dwell", self._dwell_spin)
        layout.addWidget(optics)

        again = QPushButton("Re-acquire")
        again.setToolTip("Same place, fresh shot noise — is the verdict stable?")
        again.clicked.connect(self.inspect)
        layout.addWidget(again)
        layout.addStretch(1)
        return panel

    def _build_views(self) -> QWidget:
        colors = palette(self._dark)
        wrapper = QWidget()
        box = QHBoxLayout(wrapper)

        self._df_plot = pg.PlotWidget(background=colors.viewport, title="DF-S — silhouette")
        self._df_plot.setAspectLocked(True)
        self._df_image = pg.ImageItem()
        self._df_plot.addItem(self._df_image)
        self._outer_curve = self._df_plot.plot([], [], pen=pg.mkPen(_OUTER_COLOR, width=2))
        self._bulk_curve = self._df_plot.plot(
            [], [], pen=pg.mkPen(_BULK_COLOR, width=2, style=Qt.PenStyle.DashLine)
        )
        box.addWidget(self._df_plot, 2)

        self._haadf_plot = pg.PlotWidget(
            background=colors.viewport, title="HAADF — same scan, no extra dose"
        )
        self._haadf_plot.setAspectLocked(True)
        self._haadf_image = pg.ImageItem()
        self._haadf_plot.addItem(self._haadf_image)
        box.addWidget(self._haadf_plot, 2)

        self._trace = pg.PlotWidget(background=colors.viewport, title="silhouette vs row")
        self._trace.setLabel("bottom", "reach from the flank (um)")
        self._trace.setLabel("left", "row")
        # pyqtgraph rescales axis values and appends "(x0.001)" unless told
        # not to, which on a bare flank turned a half-micron ledge into "500".
        for edge in ("bottom", "left"):
            self._trace.getAxis(edge).enableAutoSIPrefix(False)
        self._trace.showGrid(x=True, y=True, alpha=0.15)
        self._outer_trace = self._trace.plot([], [], pen=pg.mkPen(_OUTER_COLOR, width=2))
        self._bulk_trace = self._trace.plot(
            [], [], pen=pg.mkPen(_BULK_COLOR, width=2, style=Qt.PenStyle.DashLine)
        )
        self._bump_marks: list[pg.GraphicsObject] = []
        box.addWidget(self._trace, 3)
        return wrapper

    def _build_report(self) -> QWidget:
        self._report = QPlainTextEdit()
        self._report.setReadOnly(True)
        self._report.setMinimumHeight(150)
        return self._report

    # -- acting ------------------------------------------------------------

    def _carrier_name(self) -> str:
        """The grid_profile name behind the combo's display text."""
        return self._carrier_combo.currentData()

    def _make_sample(self) -> HalfGridSample:
        return HalfGridSample(
            seed=self._seed_spin.value(),
            lamella_count=self._lamella_spin.value(),
            profile=grid_profile(self._carrier_name()),
        )

    def _on_world_changed(self) -> None:
        self._sample = self._make_sample()
        self._refresh_targets()
        self.inspect()

    def _refresh_targets(self) -> None:
        """One entry per place worth looking: every window, and a bare flank."""
        self._target_combo.blockSignals(True)
        self._target_combo.clear()
        # Per target: (label, flank x, stage y, side, that post's STAGE tip
        # height). Stage coordinates throughout: the mount pins the disc
        # centre at the origin, so on the measured world the flat edge — and
        # everything standing on it — sits chord-offset below where the
        # carrier frame puts it. The tip rides along because the vacuum
        # level reference is taken above it — see inspect().
        self._targets: list[tuple[str, float, float, float, float]] = []
        flanks = self._sample.post_flank_offsets_m
        edge_y = self._sample.flat_edge_y_m
        tips = [edge_y + post.height_m for post in self._sample.profile.posts]
        for index, box in enumerate(self._sample.lamella_boxes):
            post_index = self._sample.lamella_posts[index]
            post_x, _ = self._sample.post_sites[post_index]
            side = 1.0 if (box[0] + box[2]) / 2.0 > post_x else -1.0
            flank_x = post_x + side * flanks[post_index]
            self._targets.append(
                (
                    f"lamella {index + 1}",
                    flank_x,
                    (box[1] + box[3]) / 2.0,
                    side,
                    tips[post_index],
                )
            )
        for index, (post_x, _dots) in enumerate(self._sample.post_sites):
            for side, name in ((-1.0, "left"), (1.0, "right")):
                self._targets.append(
                    (
                        f"tooth {index + 1} {name} flank",
                        post_x + side * flanks[index],
                        edge_y + 40 * _UM,
                        side,
                        tips[index],
                    )
                )
        self._target_combo.addItems([name for name, *_ in self._targets])
        self._target_combo.blockSignals(False)

    def inspect(self) -> None:
        """Acquire both channels at the chosen spot and read the silhouette."""
        if not self._targets:
            return
        _name, flank_x, base_y, side, tip_m = self._targets[self._target_combo.currentIndex()]
        y = base_y + self._offset_spin.value() * _UM
        px = int(self._px_combo.currentText())
        settings = ScanSettings(size_px=px, dwell_time_s=self._dwell_spin.value() * _US)

        twin = TwinMicroscope(
            TwinBackendConfig(
                seed=self._seed_spin.value(),
                sample="half_grid",
                lamella_count=self._lamella_spin.value(),
                carrier=self._carrier_name(),
            )
        )
        try:
            twin.set_field_of_view(_FOV_M)

            def shot(x_m: float, y_m: float) -> tuple[np.ndarray, np.ndarray]:
                # ONE scan, both detectors: the STEM signals read out
                # together, so the confirming channel is free.
                twin.move_stage(StagePosition(x=x_m, y=y_m))
                got = twin.acquire_stem_frames(settings, ["DF-S", "HAADF"])
                return (
                    -np.asarray(got[0].data, dtype=float),  # DF-S reads metal dark
                    np.asarray(got[1].data, dtype=float),
                )

            # Levels from the run's own frames, as every rung does. The
            # vacuum reference is taken straight ABOVE the post tip, not a
            # fixed 200 um sideways: the measured grid's inner posts sit
            # 201 um centre-to-centre — only ~148 um of metal-to-metal
            # clearance — so a 200 um horizontal reference lands on the
            # neighbouring post and the levels collapse. Above the tip is
            # vacuum in every world — a window reaches 10 um out from a
            # flank, never over the top face.
            post_ref = flank_x - side * 30 * _UM
            vacuum_df, _ = shot(flank_x + side * 30 * _UM, tip_m + 80 * _UM)
            metal_df, _ = shot(post_ref, -300 * _UM)
            levels = estimate_levels([vacuum_df, metal_df])
            df, haadf = shot(flank_x, y)
        finally:
            twin.close()

        if levels is None:
            self._report.setPlainText("no metal/vacuum contrast here — nothing to trace")
            return
        self._draw(df, haadf, levels, side, px)

    def _draw(
        self, df: np.ndarray, haadf: np.ndarray, levels: Any, side: float, px: int
    ) -> None:
        outer = flank_contour(df, levels, level=_VACUUM_BELOW)
        bulk = flank_contour(df, levels, level=_BULK_ABOVE)
        ledge = thin_ledge(df, levels, outward=side)
        bumps = find_flank_bumps(outer, outward=side)

        self._df_image.setImage(df.T)
        self._haadf_image.setImage(haadf.T)
        for image in (self._df_image, self._haadf_image):
            image.setRect(0, 0, px, px)

        rows = np.arange(len(outer))
        # Contours are fractions of the frame from its centre; on the image
        # they are columns.
        self._outer_curve.setData((outer + 0.5) * (px - 1), rows)
        self._bulk_curve.setData((bulk + 0.5) * (px - 1), rows)

        um = _FOV_M / _UM
        baseline = float(np.nanmedian(bulk))
        self._outer_trace.setData((outer - baseline) * side * um, rows)
        self._bulk_trace.setData((bulk - baseline) * side * um, rows)

        for item in self._bump_marks:
            self._trace.removeItem(item)
        self._bump_marks = []
        for bump in bumps:
            band = pg.LinearRegionItem(
                values=(bump.first_row, bump.last_row),
                orientation="horizontal",
                brush=pg.mkBrush("#3fb95033"),
                movable=False,
            )
            self._trace.addItem(band)
            self._bump_marks.append(band)

        self._report.setPlainText(self._describe(bumps, ledge, haadf, um))

    def _describe(self, bumps: list, ledge: np.ndarray, haadf: np.ndarray, um: float) -> str:
        peak_ledge = float(np.nanmax(ledge)) if np.isfinite(ledge).any() else 0.0
        lines = [
            (
                f"thin ledge, peak      {peak_ledge * um:6.2f} um   "
                "(gap between the two contours: material that is not bulk)"
            ),
            (
                f"HAADF brightest       {float(haadf.max()):6.0f} counts   "
                f"median {float(np.median(haadf)):6.0f}"
            ),
            "",
        ]
        if not bumps:
            lines.append("no bump accepted — this flank reads straight")
            return "\n".join(lines)
        for index, bump in enumerate(bumps):
            lines.append(
                f"bump {index + 1}: rows {bump.first_row}-{bump.last_row}  "
                f"along {bump.along_fraction * um:5.2f} um  "
                f"reach {bump.reach_fraction * um:5.2f} um"
            )
            lines.append(
                f"         corner ramp {bump.rise_rows} / {bump.fall_rows} rows  "
                f"(0 = a right angle — a cut slab; a burr ramps over many)"
            )
        return "\n".join(lines)


def open_flank_inspector(
    dark: bool = False, parent: QWidget | None = None
) -> FlankInspectorWindow:
    """Build and show the inspector as an independent top-level window."""
    window = FlankInspectorWindow(dark=dark, parent=parent)
    if parent is not None:
        window.setStyleSheet(parent.styleSheet())
    window.show()
    return window


__all__ = ["FlankInspectorWindow", "open_flank_inspector"]
