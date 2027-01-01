"""The probe's own terms, told apart from the detector's distortion by a defocus series.

A distortion of the detector's angle scale turns part of the defocus into the other terms, in
proportion to it: a radial one into C30, an elliptical one (or a wrong slow/fast step ratio) into
C12. The probe's own terms do not change with defocus. So over a series each term is fitted as

    T(C10) = T(0) + s C10

and T(0) is the probe's. ``s`` belongs to the camera, the camera length and the scan, and corrects
later single sets taken with the same ones.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .fit import Fit


@dataclass(frozen=True)
class Series:
    """``values`` at zero defocus, ``slopes`` per metre of C10, and each term's rms misfit."""

    values: dict[str, complex]
    slopes: dict[str, complex]
    #: NaN with two sets, whose line is exact.
    misfit: dict[str, float]

    def correct(self, one: Fit) -> dict[str, complex]:
        """A single set's terms with the detector's share taken out."""
        return {
            t: v if t == "C10" else v - self.slopes[t] * one.defocus_m
            for t, v in one.values.items()
        }


def separate(fits: list[Fit]) -> Series:
    """Fit the line of every term over two or more sets of one probe at different defocus."""
    if len(fits) < 2:
        raise ValueError("a defocus series needs at least two sets")
    c10 = np.array([f.defocus_m for f in fits])
    if np.ptp(c10) < 50e-9:
        raise ValueError("the sets' defoci differ by less than 50 nm: nothing to separate")
    a = np.column_stack([np.ones_like(c10), c10]).astype(complex)
    values, slopes, misfit = {}, {}, {}
    for term in fits[0].values:
        if term == "C10":
            continue
        y = np.array([f.values[term] for f in fits])
        line, *_ = np.linalg.lstsq(a, y, rcond=None)
        values[term], slopes[term] = complex(line[0]), complex(line[1])
        rms = float(np.sqrt(np.mean(np.abs(y - a @ line) ** 2)))
        misfit[term] = rms if len(fits) > 2 else float("nan")
    return Series(values, slopes, misfit)
