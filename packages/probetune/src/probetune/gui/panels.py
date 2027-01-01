"""The window's panels. Each shows one thing, from the run's model, and holds no run state."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPainterPath, QPaintEvent, QPen
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from ..probe import ProbeModel
from ..record import LookView, RoundView, WriteView
from ..terms import DISPLAY_ORDER, SCALAR, show_value, unit_of
from .controls import caption, muted
from .style import T, caption_font, mono_font, nice, ui_font

#: The label of the mean of the checks, which is not a reading of its own.
MEAN_LABEL = "Mean of checks"


def kind_text(r: RoundView) -> str:
    if r.label == MEAN_LABEL:
        return ""
    if r.is_check:
        return "check"
    return "Fast minus offset" if r.kind == "Fast" else r.kind


class Metric(QWidget):
    """A number and what it is."""

    def __init__(self, title: str) -> None:
        super().__init__()
        column = QVBoxLayout(self)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(3)
        column.addWidget(caption(title))
        self.value = QLabel("–")
        self.value.setFont(mono_font(16))
        column.addWidget(self.value)

    def set(self, text: str) -> None:
        self.value.setText(text)


class Hero(QFrame):
    """The one number that matters, and the few around it."""

    def __init__(self, right: QWidget) -> None:
        super().__init__()
        self.setObjectName("card")
        row = QHBoxLayout(self)
        row.setContentsMargins(20, 10, 16, 10)
        row.setSpacing(0)
        lead = QVBoxLayout()
        lead.setSpacing(0)
        self.lead = caption("Probe D50")
        lead.addWidget(self.lead)
        self.d50 = QLabel()
        self.d50.setFont(ui_font(40, QFont.Weight.Light))
        self.d50.setTextFormat(Qt.TextFormat.RichText)
        lead.addWidget(self.d50)
        self.sub = muted()
        self.sub.setWordWrap(False)
        lead.addWidget(self.sub)
        holder = QWidget()
        holder.setLayout(lead)
        holder.setMinimumWidth(300)
        row.addWidget(holder)
        row.addSpacing(16)
        self.time = Metric("Time")
        self.dose = Metric("Dose")
        self.writes = Metric("Writes")
        self.beam = Metric("Beam open")
        for metric, width in ((self.time, 92), (self.dose, 136), (self.writes, 76), (self.beam, 92)):
            metric.setFixedWidth(width)
            row.addWidget(metric, 0, Qt.AlignmentFlag.AlignVCenter)
        row.addStretch(1)
        row.addWidget(right, 0, Qt.AlignmentFlag.AlignVCenter)
        self.d50_text = ""
        self.show_round(None, None)

    def show_round(
        self, r: RoundView | None, goal_pm: float | None, tune_dose: float | None = None
    ) -> None:
        """``tune_dose``: what a check's dose line shows, since checks are not in the tune's dose."""
        self.lead.setText("Probe D50")
        if r is None:
            self.d50_text = ""
            self.d50.setText(f'<span style="color:{T.line_strong}">–</span>')
            self.sub.setText("Nothing measured yet")
            self.time.set("–")
            self.dose.set("–")
            return
        self.d50_text = f"{r.d50_pm:.1f} pm"
        self.d50.setText(
            f"{r.d50_pm:.1f}"
            f'<span style="font-size:17px; color:{T.text2}">&nbsp;pm</span>'
        )
        parts = [p for p in (r.label, kind_text(r)) if p]
        if goal_pm is not None:
            delta = r.d50_pm - goal_pm
            parts.append(
                "at the goal" if abs(delta) < 0.05
                else f"{abs(delta):.1f} pm {'above' if delta > 0 else 'under'} the goal"
            )
        self.sub.setText(" · ".join(parts))
        self.time.set(f"{r.t_min:.1f} min")
        dose = tune_dose if r.is_check else r.dose_total
        self.dose.set("–" if dose is None else f"{dose:,.0f} e/Å²")

    def show_fine(
        self, first: LookView | None, final: LookView | None, t_min: float, dose: float | None
    ) -> None:
        """A fine tune has no D50: what it aims at is the columns' shape, before and after."""
        self.lead.setText("Column shape, m = 3")
        if first is None:
            self.d50_text = ""
            self.d50.setText(f'<span style="color:{T.line_strong}">–</span>')
            self.sub.setText("Nothing scanned yet")
            self.time.set("–")
            self.dose.set("–")
            return
        limit = (lambda v: f"{v.limit_pm:.0f} pm" if v.limit_pm is not None else "–")
        if final is None:
            self.d50_text = f"{first.size(3):.3f}"
            self.sub.setText(f"score {first.score:.2f} · FFT to {limit(first)}")
        else:
            self.d50_text = f"{first.size(3):.3f} → {final.size(3):.3f}"
            self.sub.setText(
                f"score {first.score:.2f} → {final.score:.2f} · FFT to {limit(first)} → {limit(final)}"
            )
        self.d50.setText(self.d50_text)
        self.time.set(f"{t_min:.1f} min")
        self.dose.set("–" if dose is None else f"{dose / 1e6:.2f} M e/Å²")

    def show_totals(self, writes: int | None, beam_s: float | None) -> None:
        self.writes.set("–" if writes is None else str(writes))
        self.beam.set("–" if beam_s is None else f"{beam_s:.0f} s")


class D50Plot(pg.PlotWidget):
    """The probe's D50 against time, log scale: rounds filled, checks open. Click a point."""

    selected = Signal(str)

    def __init__(self, goal_pm: float = 54.9, promise_pm: float = 80.0) -> None:
        super().__init__()
        self.setBackground(QColor(T.surface))
        self.setAntialiasing(True)
        self.setMenuEnabled(False)
        self.setMouseEnabled(x=False, y=False)
        self.hideButtons()
        self.setFrameShape(QFrame.Shape.NoFrame)
        item = self.getPlotItem()
        item.setLogMode(x=False, y=True)
        item.showGrid(x=False, y=True, alpha=0.7)
        item.layout.setContentsMargins(0, 4, 8, 0)
        for side in ("left", "bottom"):
            axis = item.getAxis(side)
            axis.setPen(pg.mkPen(T.line))
            axis.setTextPen(pg.mkPen(T.text3))
            axis.setTickFont(mono_font(11))
            axis.setStyle(tickLength=0, tickTextOffset=8)
        ticks = [(math.log10(v), str(v)) for v in (50, 100, 200, 500, 1000, 2000, 5000)]
        item.getAxis("left").setTicks([ticks, []])
        item.getAxis("left").setWidth(44)
        item.getAxis("bottom").setHeight(24)
        accent = QColor(T.accent)
        surface = QColor(T.surface)
        self._goal = pg.InfiniteLine(
            angle=0, pos=math.log10(goal_pm), pen=pg.mkPen(T.text2, style=Qt.PenStyle.DashLine)
        )
        self._promise = pg.InfiniteLine(
            angle=0, pos=math.log10(promise_pm), pen=pg.mkPen(T.text3, style=Qt.PenStyle.DotLine)
        )
        item.addItem(self._goal)
        item.addItem(self._promise)
        self._goal_label = self._note(f"goal {goal_pm:g}", T.text2, (0, 1))
        self._promise_label = self._note(f"{promise_pm:g}", T.text3, (0, 1))
        self._hint = self._note("Readings appear here as the tune runs", T.text3, (0.5, 0.5))
        self._hint.setFont(ui_font(12))
        self._tuned = item.plot(
            [], [], pen=pg.mkPen(accent, width=2), symbol="o", symbolSize=9, symbolBrush=accent,
            symbolPen=pg.mkPen(surface, width=2),
        )
        self._checks = item.plot(
            [], [], pen=None, symbol="o", symbolSize=9, symbolBrush=surface,
            symbolPen=pg.mkPen(accent, width=2),
        )
        self._mean = item.plot(
            [], [], pen=None, symbol="d", symbolSize=12, symbolBrush=accent,
            symbolPen=pg.mkPen(surface, width=2),
        )
        self._ring = item.plot(
            [], [], pen=None, symbol="o", symbolSize=20, symbolBrush=None,
            symbolPen=pg.mkPen(T.text, width=1),
        )
        self._point_labels: list[pg.TextItem] = []
        self._tuned_labels: list[str] = []
        self._check_labels: list[str] = []
        self._tuned.sigPointsClicked.connect(lambda _i, pts, _e: self._pick(pts, self._tuned_labels))
        self._checks.sigPointsClicked.connect(lambda _i, pts, _e: self._pick(pts, self._check_labels))
        self._mean.sigPointsClicked.connect(lambda _i, _pts, _e: self.selected.emit(MEAN_LABEL))

    def _note(self, text: str, colour: str, anchor: tuple[float, float]) -> pg.TextItem:
        note = pg.TextItem(text, color=colour, anchor=anchor)
        note.setFont(mono_font(11))
        self.getPlotItem().addItem(note, ignoreBounds=True)
        return note

    def _pick(self, points: Sequence, labels: Sequence[str]) -> None:
        if len(points):
            self.selected.emit(labels[points[0].index()])

    def set_goal(self, goal_pm: float) -> None:
        self._goal.setPos(math.log10(goal_pm))
        self._goal_label.setText(f"goal {goal_pm:g}")

    def _label_points(self, rounds: Sequence[RoundView]) -> None:
        item = self.getPlotItem()
        for old in self._point_labels:
            item.removeItem(old)
        self._point_labels = []
        for r in rounds:
            note = pg.TextItem(r.label.split(".")[-1], color=T.text3, anchor=(-0.35, 1.2))
            note.setFont(mono_font(10))
            note.setPos(r.t_min, math.log10(r.d50_pm))
            item.addItem(note, ignoreBounds=True)
            self._point_labels.append(note)

    def show_run(
        self, rounds: Sequence[RoundView], mean: RoundView | None, selected: RoundView | None
    ) -> None:
        tuned = [r for r in rounds if not r.is_check]
        checks = [r for r in rounds if r.is_check]
        self._tuned_labels = [r.label for r in tuned]
        self._check_labels = [r.label for r in checks]
        self._tuned.setData([r.t_min for r in tuned], [r.d50_pm for r in tuned])
        self._checks.setData([r.t_min for r in checks], [r.d50_pm for r in checks])
        self._mean.setData(*(([mean.t_min], [mean.d50_pm]) if mean is not None else ([], [])))
        self._ring.setData(
            *(([selected.t_min], [selected.d50_pm]) if selected is not None else ([], []))
        )
        self._label_points(tuned)
        readings = [r.d50_pm for r in rounds] or [100.0]
        top = max(max(readings) * 1.6, 300.0)
        right = max([r.t_min for r in rounds] + [5.0]) * 1.06
        item = self.getPlotItem()
        low, high = math.log10(40.0), math.log10(top)
        item.setYRange(low, high, padding=0)
        item.setXRange(0.0, right, padding=0)
        # At the left, where no reading ever is: the first comes after a tableau.
        self._goal_label.setPos(right * 0.008, self._goal.value())
        self._promise_label.setPos(right * 0.008, self._promise.value())
        step = 1 if right <= 12 else 2 if right <= 24 else 5
        item.getAxis("bottom").setTickSpacing(step, step)
        self._hint.setVisible(not rounds)
        self._hint.setPos(right / 2, math.log10(145.0))  # between two grid lines


#: Magma, by nine stops: a ramp that keeps its order in greyscale and for colour-blind eyes.
_MAGMA = np.array(
    [
        (0, 0, 4), (28, 16, 68), (79, 18, 123), (129, 37, 129), (181, 54, 122),
        (229, 80, 100), (251, 135, 97), (254, 194, 135), (252, 253, 191),
    ],
    dtype=float,
)
_LUT = np.stack(
    [np.interp(np.linspace(0, 8, 256), np.arange(9), _MAGMA[:, i]) for i in range(3)], axis=1
).astype(np.uint8)


class ProbeView(QWidget):
    """The probe a reading implies, computed from its coefficients.

    The field follows the probe, so that a tuned probe shows its shape and not just a dot.
    """

    #: Above this D50 (pm), this field (m) and this scale bar (m).
    FIELDS = ((250.0, 2.4e-9, 500e-12), (100.0, 1.2e-9, 200e-12), (0.0, 0.6e-9, 100e-12))
    SHOWN_PX = 256

    def __init__(self, probe: ProbeModel) -> None:
        super().__init__()
        self.model = probe
        self._cache: dict[tuple, np.ndarray] = {}
        self._image: QImage | None = None
        self._bar_m = self.FIELDS[0][2]
        self.field_m = self.FIELDS[0][1]
        self.caption = ""
        self.setMinimumSize(280, 180)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    def _shown(self, coef: Mapping[str, Sequence[float]], d50_pm: float) -> np.ndarray:
        """The probe at the field that suits it, always ``SHOWN_PX`` across."""
        n = self.SHOWN_PX
        widest = self.FIELDS[0][1]
        key = tuple(sorted((k, tuple(v)) for k, v in coef.items()))
        full = self._cache.get(key)
        if full is None:
            # Sampled for the narrowest field, so that the widest is only ever binned down.
            ratio = round(widest / self.FIELDS[-1][1])
            full = self.model.image(coef, n=n * ratio, field_m=widest)[0]
            if len(self._cache) > 16:
                self._cache.clear()
            self._cache[key] = full
        field = next(f for above, f, _ in self.FIELDS if d50_pm >= above)
        self.field_m = field
        crop = round(full.shape[0] * field / widest)
        start = (full.shape[0] - crop) // 2
        part = full[start : start + crop, start : start + crop]
        k = crop // n
        binned = part[: n * k, : n * k].reshape(n, k, n, k).mean(axis=(1, 3))
        return np.sqrt(binned / binned.max())

    def show_round(self, r: RoundView | None) -> None:
        if r is None:
            self.caption = ""
            self._image = None
            self.update()
            return
        terms = ("A1", "B2", "A2", "C3", "S3", "A3", "B4", "D4", "A4")
        coef = {k: r.state[k] for k in terms if k in r.state}
        shown = self._shown(coef, r.d50_pm)
        rgb = _LUT[np.clip((shown * 255).astype(int), 0, 255)]
        n = shown.shape[0]
        self._image = QImage(rgb.tobytes(), n, n, n * 3, QImage.Format.Format_RGB888).copy()
        self._bar_m = next(b for above, _, b in self.FIELDS if r.d50_pm >= above)
        self.caption = r.label
        self.update()

    def paintEvent(self, event: QPaintEvent) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        box = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        outline = QPainterPath()
        outline.addRoundedRect(box, 12, 12)
        p.fillPath(outline, QColor(T.viewport))
        side = min(self.width(), self.height())
        square = QRectF((self.width() - side) / 2, (self.height() - side) / 2, side, side)
        if self._image is not None:
            p.save()
            p.setClipPath(outline)
            p.drawImage(square, self._image)
            p.restore()
        p.setFont(caption_font())
        p.setPen(QColor(T.on_viewport2))
        p.drawText(box.adjusted(14, 12, -14, -12), Qt.AlignmentFlag.AlignLeft, "Computed probe")
        if self._image is None:
            p.setFont(ui_font(13))
            p.drawText(box, Qt.AlignmentFlag.AlignCenter, "No reading yet")
            p.end()
            return
        p.setFont(mono_font(12))
        p.setPen(QColor(T.on_viewport))
        p.drawText(box.adjusted(14, 10, -14, -12), Qt.AlignmentFlag.AlignRight, self.caption)
        length = self._bar_m / self.field_m * side
        x, y = 16.0 + square.left(), self.height() - 18.0
        pen = QPen(QColor(T.on_viewport), 2)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        p.setPen(pen)
        p.drawLine(int(x), int(y), int(x + length), int(y))
        p.setFont(mono_font(11))
        p.setPen(QColor(T.on_viewport))
        p.drawText(
            QRectF(x, y - 22, max(length, 70), 18), Qt.AlignmentFlag.AlignLeft,
            f"{self._bar_m * 1e12:.0f} pm",
        )
        p.end()


class LatticeView(QWidget):
    """The look's frame as it was scanned, filling the view, and its columns in one unit cell."""

    #: A wider frame is cropped to this, so that its columns can be seen.
    SHOWN_NM = 6.0
    MAX_PX = 640
    BAR_NM = 1.0

    def __init__(self, title: str = "Scanned frame") -> None:
        super().__init__()
        self.title = title
        self._path: str | None = None
        self._image: QImage | None = None
        self._cell: QImage | None = None
        self.shown_nm = self.SHOWN_NM
        self.caption = ""
        self.note = "No frame yet"
        self.setMinimumSize(280, 180)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    @staticmethod
    def _to_image(data: np.ndarray) -> QImage:
        lo, hi = np.percentile(data, (1.0, 99.7))
        scaled = np.clip((data - lo) / max(float(hi - lo), 1e-9), 0.0, 1.0)
        rgb = _LUT[(scaled * 255).astype(np.uint8)]
        n, m = rgb.shape[:2]
        return QImage(rgb.tobytes(), m, n, m * 3, QImage.Format.Format_RGB888).copy()

    def _load(self, look: LookView) -> None:
        self._image = self._cell = None
        self.note = "No frame on this computer"
        if look.image is None:
            return
        try:
            frame = np.load(look.image)
            cell = None if look.cell is None else np.load(look.cell)
        except (OSError, ValueError):
            return
        n = frame.shape[0]
        keep = min(n, round(self.SHOWN_NM / look.px_nm))
        start = (n - keep) // 2
        frame = frame[start : start + keep, start : start + keep]
        self.shown_nm = keep * look.px_nm
        k = max(1, keep // self.MAX_PX)
        side = keep // k
        frame = frame[: side * k, : side * k].reshape(side, k, side, k).mean(axis=(1, 3))
        self._image = self._to_image(frame)
        self._cell = None if cell is None else self._to_image(cell)

    def show_look(self, look: LookView | None) -> None:
        if look is None:
            self._path = None
            self._image = self._cell = None
            self.caption = ""
        else:
            self.caption = look.label
            if look.image != self._path:
                self._path = look.image
                self._load(look)
        self.update()

    @staticmethod
    def _chip(p: QPainter, box: QRectF, text: str, align: Qt.AlignmentFlag, colour: str) -> None:
        """Words over an image, on a dark plate so that any frame leaves them readable."""
        width = p.fontMetrics().horizontalAdvance(text) + 12
        left = box.right() - width if align == Qt.AlignmentFlag.AlignRight else box.left()
        plate = QRectF(left, box.top(), width, 20)
        path = QPainterPath()
        path.addRoundedRect(plate, 5, 5)
        fill = QColor(T.viewport)
        fill.setAlphaF(0.72)
        p.fillPath(path, fill)
        p.setPen(QColor(colour))
        p.drawText(plate, Qt.AlignmentFlag.AlignCenter, text)

    def paintEvent(self, event: QPaintEvent) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        box = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        outline = QPainterPath()
        outline.addRoundedRect(box, 12, 12)
        p.fillPath(outline, QColor(T.viewport))
        if self._image is None:
            p.setFont(caption_font())
            p.setPen(QColor(T.on_viewport2))
            p.drawText(box.adjusted(14, 12, -14, -12), Qt.AlignmentFlag.AlignLeft, self.title)
            p.setFont(ui_font(13))
            p.drawText(box, Qt.AlignmentFlag.AlignCenter, self.note)
            p.end()
            return
        # The frame covers the view: it is square and the view is not, and its edges hold nothing
        # that its middle does not.
        side = float(max(self.width(), self.height()))
        square = QRectF((self.width() - side) / 2, (self.height() - side) / 2, side, side)
        p.save()
        p.setClipPath(outline)
        p.drawImage(square, self._image)
        p.restore()
        p.setFont(caption_font())
        self._chip(p, box.adjusted(10, 10, -10, -10), self.title, Qt.AlignmentFlag.AlignLeft, T.on_viewport2)
        p.setFont(mono_font(12))
        self._chip(p, box.adjusted(10, 10, -10, -10), self.caption, Qt.AlignmentFlag.AlignRight, T.on_viewport)
        length = self.BAR_NM / self.shown_nm * side
        x, y = box.left() + 14.0, box.bottom() - 14.0
        plate = QPainterPath()
        plate.addRoundedRect(QRectF(x - 6, y - 26, max(length, 34.0) + 12, 34), 5, 5)
        fill = QColor(T.viewport)
        fill.setAlphaF(0.72)
        p.fillPath(plate, fill)
        pen = QPen(QColor(T.on_viewport), 2)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        p.setPen(pen)
        p.drawLine(int(x), int(y), int(x + length), int(y))
        p.setFont(mono_font(11))
        p.drawText(QRectF(x, y - 24, max(length, 40), 18), Qt.AlignmentFlag.AlignLeft, "1 nm")
        if self._cell is not None:
            size = min(112.0, min(self.width(), self.height()) * 0.36)
            inset = QRectF(box.right() - size - 12, box.bottom() - size - 12, size, size)
            p.drawImage(inset, self._cell)
            p.setPen(QPen(QColor(T.on_viewport2), 1))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawRect(inset)
            p.setFont(caption_font())
            self._chip(
                p, QRectF(inset.left(), inset.top() - 24, size, 20), "Unit cell",
                Qt.AlignmentFlag.AlignRight, T.on_viewport2,
            )
        p.end()


class FinePage(QWidget):
    """A fine tune: the crystal before and after, and what it did. The rest is in the report."""

    def __init__(self) -> None:
        super().__init__()
        self.before = LatticeView("Before")
        self.after = LatticeView("Now")
        self.after.note = "Not yet"
        frames = QHBoxLayout()
        frames.setContentsMargins(0, 0, 0, 0)
        frames.setSpacing(12)
        frames.addWidget(self.before, 1)
        frames.addWidget(self.after, 1)
        self.did = QLabel("")
        self.did.setFont(ui_font(13))
        self.did.setWordWrap(True)
        self.did.setStyleSheet(f"color: {T.text2};")
        self.did.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.did_card = QFrame()
        self.did_card.setObjectName("card")
        self.did_card.setVisible(False)
        inner = QVBoxLayout(self.did_card)
        inner.setContentsMargins(20, 14, 20, 14)
        inner.addWidget(self.did)
        column = QVBoxLayout(self)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(12)
        column.addLayout(frames, 1)
        column.addWidget(self.did_card)

    def show_run(
        self,
        first: LookView | None,
        now: LookView | None,
        *,
        finished: bool,
        lines: Sequence[str],
    ) -> None:
        self.before.show_look(first)
        self.after.title = "After" if finished else "Now"
        self.after.show_look(now)
        self.did.setText("\n".join(lines))
        self.did_card.setVisible(bool(lines))


@dataclass
class _Row:
    term: str
    value: str = "–"
    limit: str = ""
    ratio: float | None = None
    status: str | None = None


class TermGauges(QWidget):
    """Each term's reading against its limit, as a level you can read across the room.

    The tick is the limit; the bar runs to twice it. Low orders above the line, high orders below.
    """

    ROW = 21
    HEAD = 21
    GAP = 9

    def __init__(self) -> None:
        super().__init__()
        self._rows: dict[str, _Row] = {t: _Row(t) for t in DISPLAY_ORDER}
        self.setMinimumHeight(self.HEAD + self.ROW * len(DISPLAY_ORDER) + self.GAP + 2)
        self.setToolTip(
            "The tick is the term's limit: its target in the profile, or for WD and C1 the tableau's noise "
            "floor, where the tune stops writing them. The bar runs to twice the limit."
        )

    def value_text(self, term: str) -> str:
        return self._rows[term].value

    def status_of(self, term: str) -> str | None:
        return self._rows[term].status

    def show_state(
        self,
        state: Mapping[str, Sequence[float]] | None,
        targets: Mapping[str, float],
        sigma: Mapping[str, float],
        floor: float,
    ) -> None:
        for term in DISPLAY_ORDER:
            row = _Row(term)
            factor, unit = unit_of(term)
            limit = None
            if term in targets:
                limit = targets[term]
                row.limit = f"< {limit * factor:g}"
            elif term in sigma:
                limit = floor * sigma[term]
                row.limit = f"{floor:g}σ {limit * factor:.2g}"
            value = None if state is None else state.get(term)
            if value is not None:
                if term in SCALAR:
                    size = abs(value[0])
                    row.value = nice(f"{value[0] * factor:+.2f} {unit}")
                else:
                    size = float(np.hypot(value[0], value[1]))
                    digits = 2 if size * factor < 10 else 0
                    row.value = nice(f"{size * factor:.{digits}f} {unit}")
                if limit:
                    row.ratio = size / limit
                row.status = "ok" if limit is None or size <= limit else "out"
            self._rows[term] = row
        self.update()

    def paintEvent(self, event: QPaintEvent) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        w = self.width()
        value_right = 122.0
        gauge_left, gauge_right = 140.0, max(w - 92.0, 180.0)
        limit_right = w - 22.0
        left = Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter
        right = Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        p.setFont(caption_font())
        p.setPen(QColor(T.text3))
        p.drawText(QRectF(0, 0, value_right, self.HEAD - 4), right, "Now")
        p.drawText(QRectF(gauge_left, 0, gauge_right - gauge_left, self.HEAD - 4), left, "Against limit")
        p.drawText(QRectF(gauge_right, 0, limit_right - gauge_right, self.HEAD - 4), right, "Limit")
        y = float(self.HEAD)
        for term in DISPLAY_ORDER:
            row = self._rows[term]
            box_h = self.ROW
            out = row.status == "out"
            p.setFont(mono_font(12, QFont.Weight.Medium))
            p.setPen(QColor(T.text))
            p.drawText(QRectF(0, y, 36, box_h), left, term)
            p.setFont(mono_font(12))
            p.setPen(QColor(T.warn if out else (T.text if row.status else T.text3)))
            p.drawText(QRectF(30, y, value_right - 30, box_h), right, row.value)
            cy = y + box_h / 2
            span = gauge_right - gauge_left
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(T.sunken))
            p.drawRoundedRect(QRectF(gauge_left, cy - 2, span, 4), 2, 2)
            if row.ratio is not None:
                fill = span * min(row.ratio, 2.0) / 2.0
                p.setBrush(QColor(T.warn if out else T.text2))
                p.drawRoundedRect(QRectF(gauge_left, cy - 2, max(fill, 3.0), 4), 2, 2)
            mid = gauge_left + span / 2
            p.setPen(QPen(QColor(T.text3), 1))
            p.drawLine(int(mid), int(cy - 5), int(mid), int(cy + 5))
            p.setFont(mono_font(11))
            p.setPen(QColor(T.text3))
            p.drawText(QRectF(gauge_right, y, limit_right - gauge_right, box_h), right, row.limit)
            if row.status is not None:
                self._draw_mark(p, w - 8.0, cy, out)
            y += box_h
            if term == "C1":
                p.setPen(QPen(QColor(T.line), 1))
                p.drawLine(0, int(y + self.GAP / 2), w, int(y + self.GAP / 2))
                y += self.GAP
        p.end()

    @staticmethod
    def _draw_mark(p: QPainter, x: float, y: float, out: bool) -> None:
        p.setPen(Qt.PenStyle.NoPen)
        if out:  # a triangle, so that it says so without colour too
            path = QPainterPath()
            path.moveTo(x, y - 4.5)
            path.lineTo(x + 5, y + 4)
            path.lineTo(x - 5, y + 4)
            path.closeSubpath()
            p.fillPath(path, QColor(T.warn))
        else:
            p.setBrush(QColor(T.good))
            p.drawEllipse(QRectF(x - 2.5, y - 2.5, 5, 5))


class WritesPanel(QScrollArea):
    """A round's planned writes, each with its reason and what became of it."""

    def __init__(self, answer: Callable[[WriteView, bool], None]) -> None:
        super().__init__()
        self.answer = answer
        self.can_answer = True
        self.setWidgetResizable(True)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._body = QWidget()
        self._layout = QVBoxLayout(self._body)
        self._layout.setContentsMargins(0, 0, 4, 0)
        self._layout.setSpacing(0)
        self.setWidget(self._body)
        self.send_button: QPushButton | None = None
        self.skip_button: QPushButton | None = None

    def _clear(self) -> None:
        self.send_button = self.skip_button = None
        while self._layout.count():
            item = self._layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.setParent(None)
                widget.deleteLater()

    @staticmethod
    def _status_text(w: WriteView) -> tuple[str, str]:
        return {
            "sent": ("sent", T.good),
            "partial": ("partly sent", T.bad),
            "skipped": ("skipped", T.warn),
            "dry": ("not sent", T.text3),
            "unsent": ("not sent", T.text3),
            "planned": ("planned", T.text3),
            "pending": ("asking", T.accent),
        }[w.status]

    def _row(self, w: WriteView) -> QWidget:
        asking = w.status == "pending" and self.can_answer
        row = QFrame()
        row.setObjectName("writePending" if asking else "writeRow")
        grid = QHBoxLayout(row)
        grid.setContentsMargins(10 if asking else 2, 7, 10 if asking else 2, 7)
        grid.setSpacing(10)
        text = QVBoxLayout()
        text.setSpacing(1)
        pieces = f"{w.pieces} × " if w.pieces > 1 else ""
        value = nice(show_value(w.term, np.array(w.each)))
        head = QLabel(f"<b>{w.term}</b>&nbsp;&nbsp;{pieces}{value}")
        head.setFont(mono_font(12))
        reason = muted(nice(w.why), 12)
        text.addWidget(head)
        text.addWidget(reason)
        grid.addLayout(text, 1)
        if asking:
            send, skip = QPushButton("Send"), QPushButton("Skip")
            send.setObjectName("send")

            def press(yes: bool) -> None:
                # This write's answer, once: a second click cannot reach the next write.
                send.setEnabled(False)
                skip.setEnabled(False)
                self.answer(w, yes)

            send.clicked.connect(lambda: press(True))
            skip.clicked.connect(lambda: press(False))
            grid.addWidget(send)
            grid.addWidget(skip)
            self.send_button, self.skip_button = send, skip
        else:
            label, colour = self._status_text(w)
            status = QLabel(label)
            status.setFont(ui_font(12))
            status.setStyleSheet(f"color: {colour};")
            grid.addWidget(status)
        return row

    def show_round(self, r: RoundView | None, *, note: str = "") -> None:
        self._clear()
        if r is None or not r.writes:
            empty = muted(note or "No writes for this reading.", 13)
            empty.setStyleSheet(f"color: {T.text3};")
            self._layout.addWidget(empty)
        else:
            for w in r.writes:
                self._layout.addWidget(self._row(w))
        self._layout.addStretch(1)


__all__ = [
    "MEAN_LABEL",
    "D50Plot",
    "FinePage",
    "Hero",
    "LatticeView",
    "ProbeView",
    "TermGauges",
    "WritesPanel",
    "kind_text",
]
