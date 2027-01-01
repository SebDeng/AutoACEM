"""Quantity spin box: one display unit, any typed unit of the same family.

A field shows one human unit ("40.0 nm", "2.000 µm") but an operator jumping
between magnification scales should never convert in their head: typed input
may carry an explicit unit — ``150 nm``, ``0.15 um``, ``4e-2µm``, ``5 mrad`` —
and is converted into the field's display unit. A bare number means exactly
what the field shows, which is what the suffix already promises.

The widget's ``value()`` stays in the display unit; SI conversion remains
the caller's job (via ``forms.UNIT_FACTOR``), so existing commit paths are
unchanged.

The unit label is rendered by ``textFromValue`` as part of the text, NOT
via Qt's suffix mechanism — deliberately. QAbstractSpinBox's internal
validator force-appends a missing suffix to every keystroke, which makes
the unit impossible to delete (each backspace grows a new copy) and lets
half-edited text commit under the wrong unit. With the unit in the text
body, the field is plain editable text: select-all, delete, retype anything
of the form "number [unit]".
"""

from __future__ import annotations

import re

from PySide6.QtGui import QValidator, QWheelEvent
from PySide6.QtWidgets import QDoubleSpinBox

from .forms import UNIT_FACTOR, UNIT_LABEL

#: Units that may be typed interchangeably; a unit outside the field's
#: family is rejected (typing "5 s" into a length field stays Intermediate
#: and reverts on focus-out).
_FAMILIES: dict[str, tuple[str, ...]] = {
    "length": ("pm", "nm", "um", "mm", "m"),
    "angle": ("mrad", "rad", "deg"),
    "time": ("us", "ms", "s"),
    "speed": ("pm/s", "nm/s", "um/s", "m/s"),
}
_FAMILY_OF: dict[str, str] = {
    unit: family for family, units in _FAMILIES.items() for unit in units
}

#: Human spellings → canonical unit keys. Both the micro sign (µ) and the
#: Greek mu (μ) appear in pasted text.
_UNIT_ALIASES: dict[str, str] = {
    "µm": "um",
    "μm": "um",
    "µs": "us",
    "μs": "us",
    "°": "deg",
    "µm/s": "um/s",
    "μm/s": "um/s",
}

_NUMBER_WITH_UNIT_RE = re.compile(
    r"^\s*([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)\s*([a-zA-Zµμ°/]*)\s*$"
)


def _canonical_unit(text: str) -> str | None:
    candidate = _UNIT_ALIASES.get(text, text.lower())
    candidate = _UNIT_ALIASES.get(candidate, candidate)
    return candidate if candidate in _FAMILY_OF else None


class UnitSpinBox(QDoubleSpinBox):
    """``QDoubleSpinBox`` whose text accepts an explicit unit of its family."""

    def __init__(self, display_unit: str, parent=None) -> None:
        super().__init__(parent)
        if display_unit not in _FAMILY_OF:
            raise ValueError(f"unit {display_unit!r} belongs to no unit family")
        self._display_unit = display_unit
        self._family = _FAMILY_OF[display_unit]
        self.setKeyboardTracking(False)  # commit on Enter/focus-out/arrows only
        # No setSuffix here — ever. See the module docstring.

    @property
    def display_unit(self) -> str:
        return self._display_unit

    def set_display_unit(
        self, unit: str, *, decimals: int, step: float, low: float, high: float
    ) -> None:
        """Re-skin the field in another unit of the same family (values are
        the caller's to convert — used by adaptive displays like FOV)."""
        if _FAMILY_OF.get(unit) != self._family:
            raise ValueError(f"unit {unit!r} is not in the {self._family} family")
        self._display_unit = unit
        self.setDecimals(decimals)
        self.setRange(low, high)
        self.setSingleStep(step)
        self.lineEdit().setText(self.textFromValue(self.value()))

    # -- parsing -------------------------------------------------------------

    def _parse(self, text: str) -> float | None:
        """Text → value in display units, or None while not (yet) valid."""
        match = _NUMBER_WITH_UNIT_RE.match(text)
        if match is None:
            return None
        number_text, unit_text = match.group(1), match.group(2)
        if unit_text:
            unit = _canonical_unit(unit_text)
            if unit is None or _FAMILY_OF[unit] != self._family:
                return None
        else:
            unit = self._display_unit
        try:
            value = float(number_text)
        except ValueError:
            return None
        return value * UNIT_FACTOR[unit] / UNIT_FACTOR[self._display_unit]

    # -- QDoubleSpinBox text plumbing ----------------------------------------

    def validate(self, text: str, pos: int):  # Qt naming
        if self._parse(text) is not None:
            return QValidator.State.Acceptable, text, pos
        return QValidator.State.Intermediate, text, pos

    def valueFromText(self, text: str) -> float:  # Qt naming
        parsed = self._parse(text)
        return float(parsed) if parsed is not None else self.value()

    def wheelEvent(self, event: QWheelEvent) -> None:
        """Ignore the wheel unless this field has keyboard focus.

        These fields commit on ``valueChanged``, so on the Instrument dock a
        wheel notch is a write to the column. Qt delivers wheel events to
        whatever sits under the cursor, focused or not, which makes scrolling
        past a control indistinguishable from adjusting it: one notch over
        Defocus is a real ``optics.defocus`` write, one notch over Alpha is a
        real stage move. Scrolling a dock must not command hardware.
        """
        if self.hasFocus():
            super().wheelEvent(event)
        else:
            event.ignore()

    def textFromValue(self, value: float) -> str:  # Qt naming
        # The unit lives in the text body (module docstring); "." decimal
        # point to match the parser — the repo is en-locale throughout.
        return f"{value:.{self.decimals()}f} {UNIT_LABEL[self._display_unit]}"


__all__ = ["UnitSpinBox"]
