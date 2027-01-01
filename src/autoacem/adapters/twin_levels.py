"""STEM detector levels: the gain and offset act on the counts, as on the column (DESIGN §3.14.1).

The model ``detector_levels`` (``twin_models``), on by default. Every number it reads is a fact of
the world's preset (``twin_facts``), with its source there. In short:

* **The gain.** A detector's counts per electron go as ``(gain / reference) ** n``, the
  reference being the gain the world's level is quoted at (``TwinBackendConfig.detector_gain``,
  33.0). ``n`` (``detector.gain_exponent``) is an estimate from two gain settings, not a
  measurement on one field. Applied to every STEM detector; the Panther's own law is not known.
* **The offset.** A detector's dark level, in counts, follows its offset setting on a straight
  line through two points: the HAADF's about 1450 counts at offset -1.752 and about 8335 at -1.32.
  The Panther's dark levels are measured but not how they move with the offset, so its offset is
  stored and refused outside the API's range and moves nothing.
* **Two kinds of world.** A world that declares its level (``haadf_full_scale_counts``) counts in
  the column's units: its counts get the analogue chain of ``autoacem_scene.detectors`` (counting
  noise, the amplifier's fast-axis lag, the read noise averaged by the dwell, the gain and the dark
  level, quantisation, the 16-bit well). That chain is the whole detector: the noise block's
  shared response (``noise.detector_gain``, ``detector_offset_counts``, ``readout_noise_counts``)
  and ``noise.segment_dark_counts`` are not drawn on top of it, or the dark level and the read
  noise would be counted twice. A world that counts electrons keeps counting them; the
  gain multiplies them and a change of offset moves them by what it moves the column's level,
  in electrons at the counts per electron the twin's declared world counts at
  (``detector.haadf.counts_per_electron``, 73 at gain 33 and 2 us). Its frames carry no lag and
  no read noise (6.85 counts at 2 us, 0.09 e at that calibration): drawing them would move every
  wave and analytic route.
* **Whole detectors and segments.** The column's whole BF-S or DF-S frame is the mean of its eight
  segments, so it has a segment's read noise over sqrt(8); a segment channel reads
  ``segment_read_noise_counts_us``, the whole one ``read_noise_counts_us``.

The module holds no state: the twin keeps each detector's gain and offset and asks here.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from autoacem_scene import detectors as scene_detectors
from autoacem_scene.types import StemResponse

if TYPE_CHECKING:
    from .twin_facts import Facts

#: The model's name in ``twin_models``.
MODEL = "detector_levels"
#: The 16-bit well every STEM frame is clipped into (the frames are ``uint16``).
WELL_COUNTS = float(np.iinfo(np.uint16).max)
#: The dwell the HAADF's counts per electron are quoted at.
REFERENCE_DWELL_S = 2e-6
#: The whole detectors whose chain the facts describe, by the key their facts use.
FACT_KEYS = {"HAADF": "haadf", "BF-S": "bf_s", "DF-S": "df_s"}
#: Below this, a gain factor is treated as this: the read noise is expressed in electrons by
#: dividing by the counts per electron, and a gain of 0 would divide by zero.
_MIN_COUNTS_PER_E = 1e-9


def whole_detector(name: str) -> str:
    """The whole detector a channel belongs to: ``"BF-S/Inner1"`` is ``"BF-S"``'s."""
    return name.split("/", 1)[0]


@dataclass(frozen=True)
class Channel:
    """One detector's chain, from the facts. A detector the facts do not name has none of it:
    no dark level, no read noise, no lag, and an offset that moves nothing."""

    #: The dark level at ``default_offset``, counts (what the vacuum reads).
    dark_counts: float = 0.0
    #: The offset the twin's detector reads until something sets it.
    default_offset: float = 0.0
    #: How far the dark level moves per unit of offset, counts.
    counts_per_offset: float = 0.0
    #: Read noise times the square root of the dwell in microseconds: an integrating ADC
    #: averages it over the dwell. The whole detector's or the segment's, as the channel is.
    read_noise_counts_us: float = 0.0
    #: The amplifier's lag-1 correlation along the fast axis.
    lag1: float = 0.0
    #: The offsets the API takes; ``None`` where the column's range is not recorded.
    offset_range: tuple[float, float] | None = None


def channel(facts: Facts, detector: str) -> Channel:
    """The chain of ``detector`` (a whole detector or one of its segments) from ``facts``.

    A segment takes its detector's dark level, lag and offset, and its own read noise where the
    facts give one (``segment_read_noise_counts_us``): the whole detector is the mean of eight."""
    key = FACT_KEYS.get(whole_detector(detector))
    if key is None:
        return Channel()

    def fact(name: str, default: float = 0.0) -> float:
        full = f"detector.{key}.{name}"
        return float(facts.value(full)) if full in facts else default

    span = facts.value(f"detector.{key}.offset_range") if f"detector.{key}.offset_range" in facts else None
    segment = "/" in detector and f"detector.{key}.segment_read_noise_counts_us" in facts
    return Channel(
        dark_counts=fact("dark_counts"),
        default_offset=fact("offset"),
        counts_per_offset=fact("counts_per_offset"),
        read_noise_counts_us=fact(
            "segment_read_noise_counts_us" if segment else "read_noise_counts_us"
        ),
        lag1=fact("fast_axis_lag1"),
        offset_range=None if span is None else (float(span[0]), float(span[1])),
    )


def gain_factor(gain: float, reference: float, exponent: float) -> float:
    """What the gain multiplies the counts per electron by, against the world's reference gain."""
    if reference <= 0.0 or gain == reference:
        return 1.0
    return (max(gain, 0.0) / reference) ** exponent


def dark_counts(ch: Channel, offset: float) -> float:
    """The dark level at ``offset``, counts (unclipped: a level below 0 clips the noise floor)."""
    return ch.dark_counts + ch.counts_per_offset * (offset - ch.default_offset)


def read_noise_counts(ch: Channel, dwell_s: float) -> float:
    """The read noise at this dwell, counts rms."""
    if ch.read_noise_counts_us <= 0.0 or dwell_s <= 0.0:
        return 0.0
    return ch.read_noise_counts_us / math.sqrt(dwell_s * 1e6)


def check_offset(detector: str, ch: Channel, offset: float) -> None:
    """Refuse an offset the column's API would refuse (raises ``ValueError``)."""
    if not math.isfinite(offset):
        raise ValueError(f"{detector} offset {offset} is not a number")
    if ch.offset_range is not None:
        low, high = ch.offset_range
        if not low <= offset <= high:
            raise ValueError(f"{detector} offset {offset:g} is outside {low:g} to {high:g}")


@dataclass(frozen=True)
class Levels:
    """How one detector's frame turns electrons into counts under the model.

    ``analogue``: the world counts in the column's units (it declares a level), and the counts
    are ``stem_counts`` with this response. Otherwise the world counts electrons and only
    ``gain_factor`` and ``shift_counts`` act, after the Poisson draw the twin always made.
    """

    analogue: bool
    gain_factor: float
    #: Counts per detected electron at this gain (analogue) or 1.0 (electrons).
    counts_per_electron: float
    #: The dark level the frame sits on, counts (analogue), or the shift a change of offset
    #: moved an electron-counting world by (electrons).
    shift_counts: float
    read_noise_counts: float
    lag1: float

    def response(self) -> StemResponse:
        """The scene package's response for the analogue chain."""
        per_e = max(self.counts_per_electron, _MIN_COUNTS_PER_E)
        return StemResponse(
            gain_counts_per_e=per_e,
            offset_counts=self.shift_counts,
            read_noise_e=self.read_noise_counts / per_e,
            excess_f=1.0,  # this column's excess factor is not recorded
            fir_lag1=self.lag1,
            quant_step=1.0,
            clip_max=WELL_COUNTS,
        )

    def record(self) -> dict[str, float | bool]:
        """The frame's ``extra["detector_levels"]``: plain values."""
        return {
            "analogue": self.analogue,
            "gain_factor": self.gain_factor,
            "counts_per_electron": self.counts_per_electron,
            "dark_counts" if self.analogue else "offset_shift": self.shift_counts,
            "read_noise_counts": self.read_noise_counts,
            "fast_axis_lag1": self.lag1,
        }


def analogue_counts(
    expected: np.ndarray, levels: Levels, rng: np.random.Generator
) -> np.ndarray:
    """The analogue chain's counts (float64: whole numbers in the well) of one frame whose
    expected detected electrons per pixel are ``expected``: ``autoacem_scene``'s
    ``stem_counts``, rows along the fast axis."""
    out, _ = scene_detectors.stem_counts(expected, levels.response(), rng, fast_axis=1)
    return out.astype(np.float64)


__all__ = [
    "FACT_KEYS",
    "MODEL",
    "REFERENCE_DWELL_S",
    "WELL_COUNTS",
    "Channel",
    "Levels",
    "analogue_counts",
    "channel",
    "check_offset",
    "dark_counts",
    "gain_factor",
    "read_noise_counts",
    "whole_detector",
]
