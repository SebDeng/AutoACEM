"""The data the simulator passes between its stages.

One view is rendered in four steps, each a pure function of the one before:

1. a world rasterises a :class:`Grid` into a :class:`MaterialMap`: how much of
   each phase every pixel holds (a thickness over the pixel's open part, the part
   nothing opaque covers: averaged over that part, never point-sampled), what
   stops the beam outright, and the labelled :class:`Instance` objects;
2. an imaging mode (:mod:`.imaging`) turns the map into the EXPECTED number of
   electrons per pixel on each channel, from the dose and per-phase scattering
   tables (:mod:`.phasetable`);
3. a detector model (:mod:`.detectors`) draws the counts: counting noise from
   those electrons, then the detector's own filter, read noise, gain, offset,
   quantisation and clipping, in the order the hardware applies them;
4. labels and the model input (:mod:`.labels`, :mod:`.model_input`) are derived
   from the map, the expected image and the counts.

Units at every boundary: lengths in metres, angles in radians, doses in
electrons per square angstrom, signals in electrons (expected) or counts
(recorded). A phase's amount is in the phase's own unit (nm of thickness, or
layers for a 2D crystal); see :mod:`.materials`.

Pixel convention: ``array[i, j]`` is row ``i``, column ``j``; rows follow +y and
columns +x in the view's own frame, and pixel ``(i, j)`` covers
``[j, j + 1) x [i, i + 1)`` in pixel units, its centre at ``(j + 0.5, i + 0.5)``.
:meth:`Grid.pixel_to_world` maps pixel coordinates to world (stage) metres
through the view's rotation and mirror.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

Mode = Literal["STEM", "TEM"]


@dataclass(frozen=True)
class Grid:
    """A view's pixel grid in world (stage) coordinates.

    ``rotation_rad`` turns the view's +x axis away from the world's +x
    (counter-clockwise); ``mirror`` flips the view's y axis before the
    rotation. Both exist so a generator can draw orientation as nuisance.
    """

    nx: int
    ny: int
    pixel_m: float
    center_x_m: float = 0.0
    center_y_m: float = 0.0
    rotation_rad: float = 0.0
    mirror: bool = False

    def __post_init__(self) -> None:
        if self.nx < 1 or self.ny < 1:
            raise ValueError("a grid needs at least one pixel each way")
        if not (self.pixel_m > 0.0 and math.isfinite(self.pixel_m)):
            raise ValueError("pixel_m must be positive and finite")

    @property
    def shape(self) -> tuple[int, int]:
        return (self.ny, self.nx)

    @property
    def fov_x_m(self) -> float:
        return self.nx * self.pixel_m

    @property
    def fov_y_m(self) -> float:
        return self.ny * self.pixel_m

    @property
    def pixel_area_a2(self) -> float:
        """One pixel's area in square angstroms (dose x this = electrons per pixel)."""
        return (self.pixel_m * 1e10) ** 2

    def pixel_to_world(self, col: Any, row: Any) -> tuple[np.ndarray, np.ndarray]:
        """World (x, y) metres of pixel coordinates (col, row); centres are at +0.5."""
        u = (np.asarray(col, dtype=np.float64) - self.nx / 2.0) * self.pixel_m
        v = (np.asarray(row, dtype=np.float64) - self.ny / 2.0) * self.pixel_m
        if self.mirror:
            v = -v
        c, s = math.cos(self.rotation_rad), math.sin(self.rotation_rad)
        return self.center_x_m + c * u - s * v, self.center_y_m + s * u + c * v

    def world_to_pixel(self, x: Any, y: Any) -> tuple[np.ndarray, np.ndarray]:
        """Pixel coordinates (col, row) of world (x, y) metres; the inverse of the above."""
        dx = np.asarray(x, dtype=np.float64) - self.center_x_m
        dy = np.asarray(y, dtype=np.float64) - self.center_y_m
        c, s = math.cos(self.rotation_rad), math.sin(self.rotation_rad)
        u = c * dx + s * dy
        v = -s * dx + c * dy
        if self.mirror:
            v = -v
        return u / self.pixel_m + self.nx / 2.0, v / self.pixel_m + self.ny / 2.0

    def world_bounds(self, margin_m: float = 0.0) -> tuple[float, float, float, float]:
        """Axis-aligned world box (x0, y0, x1, y1) that contains the whole view."""
        cols = np.array([0.0, self.nx, 0.0, self.nx])
        rows = np.array([0.0, 0.0, self.ny, self.ny])
        x, y = self.pixel_to_world(cols, rows)
        return (
            float(x.min()) - margin_m,
            float(y.min()) - margin_m,
            float(x.max()) + margin_m,
            float(y.max()) + margin_m,
        )


@dataclass
class Instance:
    """One labelled object: a node of the hierarchy grid > square > support > film > feature.

    ``pixels`` (flat indices into the view, ``i * nx + j``) and ``weights`` are
    filled by the rasteriser for the view being rendered; an instance that does
    not reach the view has empty arrays and is dropped from the view's table.
    A weight is the share of the pixel the object covers (0..1); for a line it
    is the band coverage, signed as the line's mass; and it is NEGATIVE where
    the object removes material (a flap fold's vacated strip), so the labels
    can take the sign as the contrast and the magnitude as the geometry.
    ``attrs`` holds class-specific numbers: ``layers``, ``thickness_nm``,
    ``line_mass_layer_nm`` (excess film per unit length), ``turns``,
    ``diameter_nm``, ``height_nm`` and so on, always in the named unit; a
    feature generated by a co-occurrence rule also carries ``assoc_rule``,
    ``assoc_parent`` (the parent instance's id), ``assoc_parent_kind`` and
    ``assoc_parent_present`` (whether that parent reaches this view).

    ``own``, optional: the material the object itself adds, per phase, on its
    ``pixels`` (a thickness over the open part, as ``MaterialMap.amounts``). A world sets it for a
    thin deposit lying on a structured background (a weld pad or a scan mark on a
    lamella's cap, frame and window); the labels then score the contrast it causes
    itself, S(background + own) - S(background), instead of its pixels against the
    ring round it, which would credit it with the background's own structure.
    """

    id: int
    parent_id: int
    cls: str
    attrs: dict[str, float | int | str] = field(default_factory=dict)
    pixels: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))
    weights: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float32))
    own: dict[str, np.ndarray] | None = None


@dataclass
class MaterialMap:
    """What a view holds, per pixel, before any imaging.

    ``amounts[key]`` is the amount of phase ``key`` (in that phase's unit, see
    :data:`.materials.PHASES`), float32 of ``grid.shape``: a thickness over the
    pixel's open part (1 - ``opaque``), averaged over that part and not over the whole
    pixel, so imaging multiplies each pixel's signal by its open share.
    ``opaque`` is the covered fraction of material that stops the beam outright
    (grid bars, carrier bulk), float32 0..1. ``instances`` lists every object that
    reaches the view, parents before children. A world may return the subclass
    :class:`~autoacem_scene.worlds.base.CompactMaterialMap`, which also marks
    compact dense objects (particles) so imaging treats them as thick footprints
    rather than as their volume spread thin over the pixel.
    """

    grid: Grid
    amounts: dict[str, np.ndarray]
    opaque: np.ndarray
    instances: list[Instance]


@dataclass(frozen=True)
class StemDetector:
    """One annular STEM detector at the REFERENCE camera length.

    Collection angles scale as ``1 / cl_scale`` when the camera length is
    ``cl_scale`` times the reference (:class:`StemOptics`).
    """

    name: str
    inner_rad: float
    outer_rad: float


@dataclass(frozen=True)
class StemOptics:
    """The STEM illumination and collection geometry of one view."""

    ht_v: float
    alpha_rad: float
    detectors: tuple[StemDetector, ...]
    cl_scale: float = 1.0
    #: Offset of the transmitted disc from the detectors' centre (descan error), rad.
    descan_offset_rad: float = 0.0
    #: Probe current (A) and dwell (s): together the electrons per pixel.
    current_a: float = 40e-12
    dwell_s: float = 1e-6
    #: Gaussian blur of the probe at this pixel size (defocus, source), metres sigma.
    probe_sigma_m: float = 0.0


@dataclass(frozen=True)
class TemOptics:
    """The TEM illumination and contrast geometry of one view.

    ``acceptance_rad`` is the half-angle the contrast aperture passes: the
    objective aperture in HM (d / 2f), an LM contrast acceptance in LM (the
    objective lens is off there; its value is a prior, not a measurement).
    ``beam_radius_m`` is the illuminated disc at the specimen, centred at
    ``beam_center_m`` (world); ``exposure_s`` and ``current_a`` set the dose.
    """

    ht_v: float
    acceptance_rad: float
    current_a: float
    exposure_s: float
    beam_radius_m: float
    beam_center_m: tuple[float, float] = (0.0, 0.0)
    #: Soft edge of the illuminated disc, as a fraction of its radius.
    beam_edge_frac: float = 0.05
    lens_mode: Literal["LM", "HM"] = "HM"


@dataclass(frozen=True)
class StemResponse:
    """How a STEM detector chain turns detected electrons into counts.

    The order is fixed (``detectors.stem_counts``): blur of the EXPECTED signal
    by the probe, then counting noise with excess factor ``excess_f`` (1 = Poisson;
    a scintillator/PMT is >1), then the amplifier's fast-axis filter acting on
    the signal (a one-pole low-pass whose lag-1 correlation on white input is
    ``fir_lag1``), then white read noise ``read_noise_e`` (electrons rms), then
    ``gain_counts_per_e`` and ``offset_counts``, quantised by ``quant_step`` and
    clipped to [0, ``clip_max``].
    """

    gain_counts_per_e: float = 1.0
    offset_counts: float = 0.0
    read_noise_e: float = 0.0
    excess_f: float = 1.0
    fir_lag1: float = 0.0
    quant_step: float = 1.0
    clip_max: float = 65535.0
    #: Fraction of the electrons reaching the annulus that are detected (DQE-like scale).
    efficiency: float = 1.0


@dataclass(frozen=True)
class CameraResponse:
    """How a TEM camera turns arriving electrons into counts.

    Order (``detectors.camera_counts``): counting noise with excess factor
    ``excess_f`` (one electron's light yield in the phosphor varies; 1 = Poisson),
    then the scintillator PSF (which correlates the noise), then read noise, gain,
    offset, quantisation (the FluCam reads 12 bits x 16) and clipping.
    """

    gain_counts_per_e: float = 1.0
    offset_counts: float = 0.0
    read_noise_e: float = 0.0
    psf_sigma_px: float = 1.0
    quant_step: float = 1.0
    clip_max: float = 65535.0
    binning: int = 1
    excess_f: float = 1.0


@dataclass
class View:
    """One rendered view: what a detector recorded, what it should have, and the truth.

    ``counts[channel]`` are the recorded counts (float32, already quantised and
    clipped); ``expected_e[channel]`` the noise-free expected electrons after any
    blur that acts BEFORE the noise (the STEM probe; a TEM camera's PSF acts after
    it, so a TEM expectation is the image before the PSF); ``instances`` the
    labelled objects with their per-channel visibility in ``attrs``
    (``snr_<channel>``, NaN when the view holds no background to compare with;
    ``visible_<channel>``: 1 visible, 0 invisible, -1 ignore band or no
    background); ``meta`` every parameter that was drawn, so a view regenerates
    exactly from its seed and the package revision.
    """

    mode: Mode
    grid: Grid
    counts: dict[str, np.ndarray]
    expected_e: dict[str, np.ndarray]
    material: MaterialMap
    instances: list[Instance]
    meta: dict[str, Any]


# --- an operator's brightness and contrast of a STEM channel ---


@dataclass(frozen=True)
class AutoContrast:
    """How an operator sets one STEM channel's contrast (gain) and brightness (offset) from
    the frame's own signal, as an auto brightness/contrast does (``detectors.auto_contrast``).

    The frame's expected detected electrons per pixel at the ``percentiles`` (dark end,
    bright end) are mapped to counts: the bright end to ``level`` of the range between the
    dark level and full scale, the dark end to the dark level -- ``dark_fraction`` of full
    scale when given (brightness set too: the offset follows), else the response's own
    offset at zero electrons (brightness left at the detector's dark level, raised only as
    far as keeps the frame's noise floor above zero counts). The dark end is that noise
    floor, below zero electrons over vacuum, so no pixel's read noise is clipped at 0
    counts beyond the dark percentile's share. The gain stays
    within ``gain_range`` (what the detector reaches); the bright end is taken at least
    ``min_span_e`` electrons above the dark end (a featureless frame is not stretched past
    one electron's worth of the range). ``level`` above 1 saturates the bright end on
    purpose, a small one under-exposes.
    """

    level: float
    dark_fraction: float | None = None
    percentiles: tuple[float, float] = (0.5, 99.5)
    gain_range: tuple[float, float] = (0.0, float("inf"))
    min_span_e: float = 1.0


# --- end ---


__all__ = [
    "AutoContrast",
    "CameraResponse",
    "Grid",
    "Instance",
    "MaterialMap",
    "Mode",
    "StemDetector",
    "StemOptics",
    "StemResponse",
    "TemOptics",
    "View",
]
