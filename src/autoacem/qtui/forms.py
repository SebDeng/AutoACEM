"""Schema-driven parameter forms — the Qt face of "one command surface".

The same ``unit``/``scale`` json_schema_extra that drives the web form and
will drive MCP tools generates these widgets. Values are SI internally and
human-scaled at the edge: a ``min_step_m`` of 2e-8 renders as ``20 nm``.

The form reads the schema properly rather than approximately, because a
composed workflow's parameters are its children's: a workflow that runs an
autofocus and then an atlas declares nested ``Params`` models, pydantic emits
them as ``$ref`` into ``$defs``, and the form renders each as its own group.
Nesting IS the promotion mechanism — a field the workflow lifts to its own top
level is the one an operator sets at launch, and everything else is one group
away instead of re-declared flat.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QLabel,
    QLineEdit,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

UNIT_FACTOR: dict[str, float] = {
    "pm": 1e-12,
    "nm": 1e-9,
    "um": 1e-6,
    "mm": 1e-3,
    "m": 1.0,
    "us": 1e-6,
    "ms": 1e-3,
    "s": 1.0,
    "deg": math.pi / 180.0,
    "mrad": 1e-3,
    "rad": 1.0,
    "px": 1.0,
    "pm/s": 1e-12,
    "nm/s": 1e-9,
    "um/s": 1e-6,
    "m/s": 1.0,
}
UNIT_LABEL: dict[str, str] = {
    "pm": "pm",
    "nm": "nm",
    "um": "µm",
    "mm": "mm",
    "m": "m",
    "us": "µs",
    "ms": "ms",
    "s": "s",
    "deg": "°",
    "mrad": "mrad",
    "rad": "rad",
    "px": "px",
    "pm/s": "pm/s",
    "nm/s": "nm/s",
    "um/s": "µm/s",
    "m/s": "m/s",
}

#: Widest range a unit-less numeric field may take when the schema declares no
#: bounds. Schema bounds always win — an ``overlap`` of ``ge=0, le=0.5`` used to
#: accept -3.0 here and fail only once the run started.
_UNBOUNDED = 1e12


def display_unit(spec: dict[str, Any]) -> str | None:
    return spec.get("scale") or spec.get("unit")


def field_label(name: str) -> str:
    base = name.removesuffix("_rad").removesuffix("_m").removesuffix("_s").removesuffix("_px")
    base = base.replace("_", " ")
    return base[:1].upper() + base[1:]


def format_si(key: str, value: Any) -> str:
    """Human-readable rendering of an SI summary value by field-name suffix."""
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return str(value)
    v = float(value)
    if key.endswith("_m"):
        a = abs(v)
        if a >= 1e-3:
            return f"{v * 1e3:.2f} mm"
        if a >= 1e-6:
            return f"{v * 1e6:.2f} µm"
        return f"{v * 1e9:.1f} nm"
    if key.endswith("_s"):
        a = abs(v)
        if a >= 1:
            return f"{v:.2f} s"
        if a >= 1e-3:
            return f"{v * 1e3:.2f} ms"
        return f"{v * 1e6:.2f} µs"
    if isinstance(value, int):
        return str(value)
    return f"{v:.5g}"


def _unwrap(spec: dict[str, Any], defs: dict[str, Any]) -> dict[str, Any]:
    """Resolve ``$ref`` / single-branch ``allOf`` / optional ``anyOf``.

    pydantic writes a nested model as ``$ref`` (or ``allOf`` with one ``$ref``
    when the field also carries a default), and ``float | None`` as ``anyOf``
    with a null branch. Reading those as "some string" is how a nested group
    turns into a text box.
    """
    if "$ref" in spec:
        name = str(spec["$ref"]).rsplit("/", 1)[-1]
        resolved = dict(defs.get(name, {}))
        resolved.update({k: v for k, v in spec.items() if k != "$ref"})
        return resolved
    branches = spec.get("allOf") or spec.get("anyOf")
    if isinstance(branches, list):
        real = [b for b in branches if isinstance(b, dict) and b.get("type") != "null"]
        if len(real) == 1:
            merged = _unwrap(real[0], defs)
            merged.update({k: v for k, v in spec.items() if k not in ("allOf", "anyOf")})
            return merged
    return spec


def _bounds(
    spec: dict[str, Any], factor: float, *, decimals: int | None = None
) -> tuple[float, float]:
    """Schema bounds in display units, rounded INWARD so they stay legal.

    Three things this has to get right, each of which was wrong once:

    * ``gt``/``lt`` reach the schema as ``exclusiveMinimum``/
      ``exclusiveMaximum``. Offering them as attainable endpoints hands the
      operator a value the model will reject.
    * A bound divided by a display factor does not survive the trip back.
      ``1e-6 / 1e-9`` is ``999.9999999999999``; Qt rounds the endpoint to the
      widget's decimals, and ``1000.0 * 1e-9`` is ``1.0000000000000002e-06``,
      one ULP above an ``le=1e-6``. So the endpoint is nudged inward until it
      round-trips legally.
    * An absent minimum is not zero. Defaulting to zero silently rewrote any
      legitimately negative field into a non-negative one.
    """
    low = spec.get("minimum")
    high = spec.get("maximum")
    low_ex = spec.get("exclusiveMinimum")
    high_ex = spec.get("exclusiveMaximum")

    lo = float(low if low is not None else low_ex) / factor if (
        low is not None or low_ex is not None
    ) else -_UNBOUNDED
    hi = float(high if high is not None else high_ex) / factor if (
        high is not None or high_ex is not None
    ) else _UNBOUNDED
    if lo > hi:
        lo, hi = hi, lo

    if decimals is not None:
        step = 10.0**-decimals
        if lo > -_UNBOUNDED:
            lo = round(lo, decimals)
            if low_ex is not None and low is None:
                lo += step
            while lo * factor < float(low if low is not None else low_ex):
                lo += step
        if hi < _UNBOUNDED:
            hi = round(hi, decimals)
            if high_ex is not None and high is None:
                hi -= step
            while hi * factor > float(high if high is not None else high_ex):
                hi -= step
    return lo, hi


class ParamsForm(QWidget):
    """A form generated from a recipe Params JSON schema.

    ``values()`` returns the parameter dict in SI units, ready for the engine —
    nested for nested models, which is exactly what pydantic validates.
    """

    #: Any field changed. A derived plan preview goes stale the moment a
    #: parameter moves, and a stale preview of an instrument session is worse
    #: than none.
    changed = Signal()

    def __init__(
        self,
        schema: dict[str, Any],
        parent: QWidget | None = None,
        *,
        defs: dict[str, Any] | None = None,
        choices: dict[str, list[str]] | None = None,
    ) -> None:
        super().__init__(parent)
        self._widgets: dict[str, tuple[QWidget, str, str | None]] = {}
        self._groups: dict[str, ParamsForm] = {}
        self._arrays: dict[str, list[Any]] = {}
        self._choices = choices or {}
        defs = defs if defs is not None else (schema.get("$defs") or {})

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(6)
        layout = QFormLayout()
        layout.setContentsMargins(0, 0, 0, 0)
        outer.addLayout(layout)

        for name, raw in (schema.get("properties") or {}).items():
            spec = _unwrap(raw, defs)
            kind = spec.get("type", "string")
            unit = display_unit(spec)
            default = spec.get("default")

            if kind == "object" and spec.get("properties"):
                # A child workflow's parameters: its own group, one level in.
                # The field name, not the schema title: two nested models both
                # called `Params` would otherwise give two groups called
                # "Params", where the workflow author already named them
                # "focus" and "atlas".
                group = QGroupBox(field_label(name))
                inner = QVBoxLayout(group)
                inner.setContentsMargins(8, 6, 8, 6)
                sub = ParamsForm(spec, defs=defs, choices=choices)
                inner.addWidget(sub)
                sub.changed.connect(self.changed)
                self._groups[name] = sub
                outer.addWidget(group)
                continue

            if kind == "array":
                # A list of nested models has no operator widget: it is set
                # programmatically (the atomic-engineering dock fills `shapes`)
                # and carried through values() untouched, shown as a count.
                items = list(default) if isinstance(default, list) else []
                label = QLabel(self._array_summary(name, items))
                label.setObjectName("dimLabel")
                self._arrays[name] = items
                self._widgets[name] = (label, "array", None)
                layout.addRow(field_label(name), label)
                continue

            widget: QWidget
            if kind == "boolean":
                check = QCheckBox()
                check.setChecked(bool(default))
                widget = check
            elif spec.get("enum"):
                combo = QComboBox()
                for choice in spec["enum"]:
                    combo.addItem(str(choice))
                # As wide as the longest choice: the macOS popup is the combo's
                # own width, and a form that squeezes it cuts the names short
                # ("BF-S/Inne").
                combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToContents)
                combo.setMinimumContentsLength(max(len(str(c)) for c in spec["enum"]))
                if default is not None:
                    index = combo.findText(str(default))
                    if index >= 0:
                        combo.setCurrentIndex(index)
                widget = combo
                kind = "enum"
            elif kind == "integer":
                spin = QSpinBox()
                lo, hi = _bounds(spec, 1.0, decimals=0)
                spin.setRange(
                    int(max(lo, -(2**31))) if lo > -_UNBOUNDED else -1_000_000_000,
                    int(min(hi, 2**31 - 1)) if hi < _UNBOUNDED else 1_000_000_000,
                )
                if default is not None:
                    spin.setValue(int(default))
                widget = spin
            elif kind == "number":
                # Local import: quantity imports this module's unit tables, so
                # a module-level import here would be circular.
                from .quantity import UnitSpinBox

                dspin: QDoubleSpinBox
                try:
                    # Fields with a unit family accept explicit typed units
                    # ("0.5 us" into a µs dwell, "20 nm" into a µm step).
                    dspin = UnitSpinBox(unit or "")
                except ValueError:
                    dspin = QDoubleSpinBox()
                    if unit and unit in UNIT_LABEL and unit != "px":
                        dspin.setSuffix(f" {UNIT_LABEL[unit]}")
                dspin.setDecimals(4)
                dspin.setRange(
                    *_bounds(spec, UNIT_FACTOR.get(unit or "", 1.0), decimals=4)
                )
                dspin.setStepType(QDoubleSpinBox.StepType.AdaptiveDecimalStepType)
                if default is not None:
                    factor = UNIT_FACTOR.get(unit or "", 1.0)
                    dspin.setValue(float(default) / factor)
                widget = dspin
            elif name in self._choices and kind == "string":
                # Runtime choices the schema cannot know (the column's actual
                # detector list) — editable, so an unlisted name can still be
                # typed. Editable text commits through currentText, so the
                # enum read path serves both.
                combo = QComboBox()
                combo.setEditable(True)
                combo.addItems([str(c) for c in self._choices[name]])
                if default is not None:
                    combo.setCurrentText(str(default))
                widget = combo
                kind = "enum"
            else:
                edit = QLineEdit()
                if default is not None:
                    edit.setText(str(default))
                widget = edit
            self._widgets[name] = (widget, kind, unit)
            self._connect_changed(widget)
            layout.addRow(field_label(name), widget)

    @staticmethod
    def _array_summary(name: str, items: list[Any]) -> str:
        text = f"{len(items)} {field_label(name).lower()}"
        if name == "shapes":
            text += " — set from the Atomic engineering panel"
        return text

    def _connect_changed(self, widget: QWidget) -> None:
        for signal_name in ("valueChanged", "textChanged", "toggled", "currentTextChanged"):
            signal = getattr(widget, signal_name, None)
            if signal is not None:
                signal.connect(self.changed)
                return

    def set_values(self, params: Mapping[str, Any]) -> None:
        """Populate widgets from an SI params dict; unknown keys are ignored.

        The inverse of :meth:`values`, so something that computes parameters
        — a pattern drawn on a micrograph — can hand them to the same form
        the operator would otherwise type into, and then adjust the rest
        there. Numbers arrive in SI and are shown in the field's human unit.
        """
        for name, value in params.items():
            if name in self._groups:
                if isinstance(value, Mapping):
                    self._groups[name].set_values(value)
                continue
            entry = self._widgets.get(name)
            if entry is None:
                continue
            widget, kind, unit = entry
            if kind == "array":
                assert isinstance(widget, QLabel)
                self._arrays[name] = list(value) if isinstance(value, list) else []
                widget.setText(self._array_summary(name, self._arrays[name]))
                continue
            if kind == "integer":
                assert isinstance(widget, QSpinBox)
                widget.setValue(int(value))
            elif kind == "number":
                assert isinstance(widget, QDoubleSpinBox)
                factor = UNIT_FACTOR.get(unit or "", 1.0)
                widget.setValue(float(value) / factor)
            elif kind == "boolean":
                assert isinstance(widget, QCheckBox)
                widget.setChecked(bool(value))
            elif kind == "enum":
                assert isinstance(widget, QComboBox)
                index = widget.findText(str(value))
                if index >= 0:
                    widget.setCurrentIndex(index)
                elif widget.isEditable():
                    widget.setCurrentText(str(value))
            else:
                assert isinstance(widget, QLineEdit)
                widget.setText(str(value))

    def values(self) -> dict[str, Any]:
        params: dict[str, Any] = {}
        for name, (widget, kind, unit) in self._widgets.items():
            if kind == "array":
                params[name] = list(self._arrays[name])
                continue
            if kind == "integer":
                assert isinstance(widget, QSpinBox)
                params[name] = int(widget.value())
            elif kind == "number":
                assert isinstance(widget, QDoubleSpinBox)
                factor = UNIT_FACTOR.get(unit or "", 1.0)
                params[name] = float(widget.value()) * factor
            elif kind == "boolean":
                assert isinstance(widget, QCheckBox)
                params[name] = widget.isChecked()
            elif kind == "enum":
                assert isinstance(widget, QComboBox)
                params[name] = widget.currentText()
            else:
                assert isinstance(widget, QLineEdit)
                text = widget.text().strip()
                if text:
                    params[name] = text
        for name, group in self._groups.items():
            params[name] = group.values()
        return params


__all__ = [
    "UNIT_FACTOR",
    "UNIT_LABEL",
    "ParamsForm",
    "display_unit",
    "field_label",
    "format_si",
]
