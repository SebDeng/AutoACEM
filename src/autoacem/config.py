"""Site configuration — the only place site constants are allowed to live.

Red line: zero site constants in code. A new microscope is a new YAML file
validated against these schemas, conventionally under ``configs/`` (tracked
examples) or ``configs/local/`` (gitignored, real site values).
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from itertools import pairwise
from pathlib import Path
from typing import Annotated, Any, Literal

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    ValidationError,
    field_validator,
    model_validator,
)

from .compute.config import ComputeConfig, KindConfig
from .errors import ConfigError
from .survey_contract import SurveyContract


def _angles_at(
    label: str,
    inner_rad: float,
    outer_rad: float,
    reference_camera_length_m: float,
    camera_length_m: float,
) -> tuple[float, float]:
    """``(inner, outer)`` radians of a fixed band seen at ``camera_length_m``.

    The one place the camera-length scaling lives: metal does not move, the
    camera length moves the angle it subtends, so every angle scales by
    ``reference / cl``. A whole detector, one ring and one segment all scale
    the same way, and this is why they cannot drift apart.
    """
    camera_length_m = float(camera_length_m)
    if camera_length_m <= 0.0:
        # Zero divides and a negative reflects every angle through the optic
        # axis; neither is a camera length, so refuse rather than hand back
        # arithmetic nobody can point a detector at.
        raise ValueError(f"{label}: camera length must be positive, got {camera_length_m}")
    scale = reference_camera_length_m / camera_length_m
    return (inner_rad * scale, outer_rad * scale)


class RingGeometry(BaseModel):
    """One annulus of a STEM detector, optionally cut into equal sectors.

    A detector is a fixed piece of metal; a ring is one annulus of it, and a
    ring with ``segments > 1`` is cut into that many equal sectors numbered
    from ``azimuth_rad`` in the ring's own sense. The ring carries no
    reference camera length: every ring of one detector sits at the same
    distance, so the detector owns it.
    """

    model_config = ConfigDict(frozen=True)

    #: The vendor's own ring name — ``Single`` for a one-segment detector,
    #: ``Inner`` / ``Outer`` for the Panther's two rings.
    name: str
    inner_rad: float = Field(ge=0.0)
    outer_rad: float = Field(gt=0.0)
    segments: int = Field(default=1, ge=1, le=16)
    #: Azimuth of segment 1's leading edge, radians counter-clockwise from +x.
    #: An assumption until it is measured on the column.
    azimuth_rad: float = 0.0
    #: True when the segment numbers run clockwise from ``azimuth_rad``.
    #: An assumption until it is measured on the column.
    clockwise: bool = False

    @model_validator(mode="after")
    def _inner_below_outer(self) -> RingGeometry:
        if self.inner_rad >= self.outer_rad:
            raise ValueError(f"{self.name}: inner angle must be below the outer angle")
        return self

    @property
    def sector_width_rad(self) -> float:
        return 2.0 * math.pi / self.segments

    def segment_names(self) -> tuple[str, ...]:
        """This ring's segment names, 1-based, as AutoScript spells them.

        A one-segment ring is the ring itself (``Single``); a cut ring is
        ``Inner1``..``Inner4``. These are the names ``get_segments()``
        returns, not a spelling of ours.
        """
        if self.segments == 1:
            return (self.name,)
        return tuple(f"{self.name}{index}" for index in range(1, self.segments + 1))

    def azimuth_range_rad(self, index: int) -> tuple[float, float]:
        """``(start, end)`` azimuth of the 1-based ``index``, in the ring's sense.

        Both measured counter-clockwise from +x, and deliberately NOT folded
        into ``[0, 2*pi)``: the pair exists to be averaged into a sector
        centre, and folding would put the centre of a wrapping sector on the
        wrong side of the circle. ``end`` below ``start`` is exactly what
        says the numbering turns clockwise.
        """
        if not 1 <= index <= self.segments:
            raise ValueError(f"{self.name}: segment index {index} outside 1..{self.segments}")
        width = self.sector_width_rad
        if self.clockwise:
            start = self.azimuth_rad - (index - 1) * width
            return (start, start - width)
        start = self.azimuth_rad + (index - 1) * width
        return (start, start + width)


class SegmentGeometry(BaseModel):
    """One addressable segment: a ring's sector, named as the column names it.

    Built by :meth:`DetectorGeometry.segment`; never written in a config.
    """

    model_config = ConfigDict(frozen=True)

    detector: str
    ring: str
    #: 1-based, as ``Inner1``..``Inner4`` are.
    index: int = Field(ge=1)
    #: How many sectors the ring has — 1 means the ring is the segment.
    segments: int = Field(ge=1)
    inner_rad: float = Field(ge=0.0)
    outer_rad: float = Field(gt=0.0)
    azimuth_range_rad: tuple[float, float]
    clockwise: bool = False
    reference_camera_length_m: float = Field(default=0.140, gt=0.0)

    @property
    def name(self) -> str:
        """``BF-S/Inner1`` — the detector name a recipe writes."""
        if self.segments == 1:
            return f"{self.detector}/{self.ring}"
        return f"{self.detector}/{self.ring}{self.index}"

    @property
    def azimuth_centre_rad(self) -> float:
        """The sector's mid-azimuth: the unit vector iDPC weights it by."""
        start, end = self.azimuth_range_rad
        return 0.5 * (start + end)

    def angles_at(self, camera_length_m: float) -> tuple[float, float]:
        return _angles_at(
            self.name,
            self.inner_rad,
            self.outer_rad,
            self.reference_camera_length_m,
            camera_length_m,
        )


class DetectorGeometry(BaseModel):
    """One STEM detector: rings of metal, at angles the camera length sets.

    A detector is a fixed piece of metal; the camera length puts it at an
    angle, so ``angles_at(cl) = reference angles × reference_cl / cl``.
    Numbers are site facts; ``provisional`` stays True until the column has
    been measured at that detector.

    A segment is addressed by ``"<detector>/<ring><index>"`` and IS a
    detector name everywhere else in this codebase: ``acquire_stem_frames``
    takes it beside a whole detector's, and the whole detector's signal is
    defined as the sum of its segments (DESIGN §3.15).
    """

    model_config = ConfigDict(frozen=True)

    name: str
    rings: tuple[RingGeometry, ...]
    reference_camera_length_m: float = Field(default=0.140, gt=0.0)
    provisional: bool = True

    @model_validator(mode="after")
    def _rings_are_a_detector(self) -> DetectorGeometry:
        if not self.rings:
            raise ValueError(f"{self.name}: a detector needs at least one ring")
        seen: set[str] = set()
        for ring in self.rings:
            if ring.name in seen:
                raise ValueError(f"{self.name}: two rings named {ring.name!r}")
            seen.add(ring.name)
        # The rings must tile ONE band with no overlap and no gap, because
        # that band is what the detector is: ``angles_at`` reports the whole
        # detector as [innermost inner, outermost outer] and the whole
        # detector's signal is the sum of its segments. An overlap would be
        # counted twice; a gap would claim metal that is not there. Two rings
        # of real metal with real vacuum between them are two detectors, and
        # are configured as two.
        ordered = sorted(self.rings, key=lambda r: r.inner_rad)
        for previous, following in pairwise(ordered):
            if following.inner_rad < previous.outer_rad:
                raise ValueError(
                    f"{self.name}: rings {previous.name!r} and {following.name!r} overlap "
                    f"({previous.outer_rad} > {following.inner_rad}); a ring ends where the "
                    "next begins"
                )
            if following.inner_rad != previous.outer_rad:
                raise ValueError(
                    f"{self.name}: rings {previous.name!r} and {following.name!r} leave a gap "
                    f"({previous.outer_rad} to {following.inner_rad}); a detector with metal "
                    "missing in the middle is two detectors, not one"
                )
        return self

    def ring(self, name: str) -> RingGeometry | None:
        for ring in self.rings:
            if ring.name == name:
                return ring
        return None

    def angles_at(self, camera_length_m: float, ring: str | None = None) -> tuple[float, float]:
        """``(inner, outer)`` radians at this camera length.

        The whole detector by default — its innermost inner and its
        outermost outer, which the rings tile with no overlap and no gap, so
        that band IS the metal a frame on the summed detector collected on.
        ``ring`` narrows it to one annulus.
        """
        if ring is None:
            inner = min(r.inner_rad for r in self.rings)
            outer = max(r.outer_rad for r in self.rings)
        else:
            found = self.ring(ring)
            if found is None:
                raise ValueError(f"{self.name}: no ring named {ring!r}")
            inner, outer = found.inner_rad, found.outer_rad
        return _angles_at(
            self.name, inner, outer, self.reference_camera_length_m, camera_length_m
        )

    def segment_names(self) -> tuple[str, ...]:
        """Every segment of this detector, as ``<detector>/<ring><index>``."""
        return tuple(
            f"{self.name}/{local}" for ring in self.rings for local in ring.segment_names()
        )

    def segment(self, name: str) -> SegmentGeometry | None:
        """Resolve ``BF-S/Inner1`` — or the bare ``Inner1`` — to its geometry."""
        if name == self.name:
            return None  # a detector is not one of its own segments, ever
        local = name.split("/", 1)[1] if name.startswith(f"{self.name}/") else name
        for ring in self.rings:
            for index, candidate in enumerate(ring.segment_names(), start=1):
                if candidate == local:
                    return SegmentGeometry(
                        detector=self.name,
                        ring=ring.name,
                        index=index,
                        segments=ring.segments,
                        inner_rad=ring.inner_rad,
                        outer_rad=ring.outer_rad,
                        azimuth_range_rad=ring.azimuth_range_rad(index),
                        clockwise=ring.clockwise,
                        reference_camera_length_m=self.reference_camera_length_m,
                    )
        return None


def find_segment(detectors: Sequence[DetectorGeometry], name: str) -> SegmentGeometry | None:
    """The segment ``name`` names in this table, or None if it names none.

    The one lookup the twin, the renderer and ``analysis.dpc`` share, so
    "is this string a segment?" has a single answer.
    """
    detector_name = name.split("/", 1)[0]
    for geometry in detectors:
        if geometry.name == detector_name:
            return geometry.segment(name)
    return None


#: The default table of STEM detectors, as a Panther detector has them: three
#: detectors, seventeen segments. HAADF is one ring ``Single`` at 61-200 mrad
#: at 140 mm. BF-S and DF-S are two rings of four quadrants each, and their
#: OUTER EDGES are measured, 9.81 and 10.13-51.71 mrad. So a 30 mrad probe
#: covers all of BF-S and DF-S's inner part, and DF-S, across the disc edge,
#: is where the DPC is.
#:
#: The SPLIT inside each detector, where Inner ends and Outer begins, is a
#: STAND-IN that tiles the measured band with no gap: half the band for BF-S,
#: an estimate for DF-S. DF-S's also keeps a ring edge off the twin's default
#: 30 mrad disc edge, where a segment would read the sampling of that edge.
#: This is why BF-S and DF-S stay ``provisional``. Quadrant azimuth 0 and
#: counter-clockwise numbering are ASSUMED as well. A site that measures them
#: overrides this table in its config.
ACEM_DETECTORS: tuple[DetectorGeometry, ...] = (
    DetectorGeometry(
        name="HAADF",
        rings=(RingGeometry(name="Single", inner_rad=61e-3, outer_rad=200e-3),),
        provisional=False,
    ),
    DetectorGeometry(
        name="BF-S",
        rings=(
            RingGeometry(name="Inner", inner_rad=0.0, outer_rad=5e-3, segments=4),
            RingGeometry(name="Outer", inner_rad=5e-3, outer_rad=9.81e-3, segments=4),
        ),
    ),
    DetectorGeometry(
        name="DF-S",
        rings=(
            RingGeometry(name="Inner", inner_rad=10.13e-3, outer_rad=18e-3, segments=4),
            RingGeometry(name="Outer", inner_rad=18e-3, outer_rad=51.71e-3, segments=4),
        ),
    ),
)


class CameraGeometry(BaseModel):
    """One camera's geometry, and — where it has been measured — its response.

    A camera is geometry first: a pixel shape and a
    maximum scattering semi-angle at a reference camera length, scaled by
    ``reference / cl`` exactly as :class:`DetectorGeometry` scales a
    detector's annulus. ``max_angle_rad`` is the OUTER EDGE of the readout
    along an axis, so the angular pixel is ``2 * max_angle / n`` per axis and
    an even camera puts no pixel on the optic axis (DESIGN §3.14).

    The response — counts per electron, an offset and a readout sigma — is
    per camera, because the EMPAD's 155 ADU per electron is not the HAADF's
    gain: the three fields are given together or not at all, and ``None``
    means "use the shared ``TwinNoiseConfig`` block". A camera frame is float32 in the camera's own
    counts, with no 16-bit well: the EMPAD's range is 10^6 : 1, and at 155 ADU per
    electron a bright-field pixel of a 1 ms pattern would saturate the
    ``uint16`` the STEM frames clip into.

    ``provisional`` is the geometry's flag and ``response_provisional`` the
    response's; each stays True until the column has been measured for it.
    The EMPAD's geometry is measured; its response numbers lose their flag
    with a dark frame from the site's own detector.
    """

    model_config = ConfigDict(frozen=True)

    name: str
    #: (ny, nx) readout pixels, rows = y like every array in this project.
    shape: tuple[int, int] = (128, 128)
    max_angle_rad: float = Field(gt=0.0)
    reference_camera_length_m: float = Field(default=0.270, gt=0.0)
    provisional: bool = True
    #: The camera's own response, or ``None`` (all three) for the shared block.
    gain_counts_per_e: float | None = Field(default=None, gt=0.0)
    offset_counts: float | None = None
    readout_sigma_counts: float | None = Field(default=None, ge=0.0)
    response_provisional: bool = True

    @model_validator(mode="after")
    def _a_camera_shape_and_a_whole_response(self) -> CameraGeometry:
        ny, nx = self.shape
        if not (8 <= ny <= 8192 and 8 <= nx <= 8192):
            raise ValueError(f"{self.name}: camera shape {self.shape} is not 8..8192 per axis")
        given = [
            field
            for field, value in (
                ("gain_counts_per_e", self.gain_counts_per_e),
                ("offset_counts", self.offset_counts),
                ("readout_sigma_counts", self.readout_sigma_counts),
            )
            if value is not None
        ]
        if given and len(given) != 3:
            raise ValueError(
                f"{self.name}: a camera response is three numbers or none — "
                f"gain_counts_per_e, offset_counts and readout_sigma_counts together; "
                f"got only {given}"
            )
        return self

    @property
    def has_response(self) -> bool:
        """Whether this camera carries its own gain, offset and readout sigma."""
        return self.gain_counts_per_e is not None

    def max_angle_at(self, camera_length_m: float) -> float:
        camera_length_m = float(camera_length_m)
        if camera_length_m <= 0.0:
            raise ValueError(f"{self.name}: camera length must be positive, got {camera_length_m}")
        return self.max_angle_rad * self.reference_camera_length_m / camera_length_m

    def angular_pixel_at(self, camera_length_m: float) -> tuple[float, float]:
        """The camera's ``(dy, dx)`` angular pixel at a camera length, in radians."""
        max_angle = self.max_angle_at(camera_length_m)
        ny, nx = self.shape
        return (2.0 * max_angle / ny, 2.0 * max_angle / nx)


#: The default table of cameras, as geometry and, for the EMPAD, response. The
#: EMPAD row is MEASURED at a 270 mm camera length: 1.689 mrad per pixel,
#: 108.1 mrad at the readout edge, 155.06 ADU per electron, no offset and a
#: 6.20 ADU readout sigma; the response keeps its own flag until a dark frame
#: confirms it. The EMPAD's 128 x 128 is also a datasheet fact and BM-Ceta's
#: 4096 x 4096 is a 4K camera at binning 1; the Flucam's and BM-Ceta's MAXIMUM
#: ANGLES are PROVISIONAL stand-ins, and so is the Flucam's shape.
ACEM_CAMERAS: tuple[CameraGeometry, ...] = (
    CameraGeometry(
        name="EMPAD",
        shape=(128, 128),
        max_angle_rad=0.1081,
        reference_camera_length_m=0.270,
        provisional=False,
        gain_counts_per_e=155.06,
        offset_counts=0.0,
        readout_sigma_counts=6.20,
    ),
    CameraGeometry(
        name="Flucam",
        shape=(1024, 1024),
        max_angle_rad=100e-3,
        reference_camera_length_m=0.140,
    ),
    CameraGeometry(
        name="BM-Ceta",
        shape=(4096, 4096),
        max_angle_rad=80e-3,
        reference_camera_length_m=0.140,
    ),
)


#: Samples made of atoms, which the wave kernel can put through a multislice.
ATOMIC_SAMPLES = frozenset(
    {"mos2", "ws2", "mose2", "wse2", "graphene", "bilayer", "mapbi3", "file"}
)
#: Samples the analytic worlds (adapters.twin_samples) know how to draw.
ANALYTIC_SAMPLES = frozenset(
    {"nanoparticles", "au_holey", "au_film", "half_grid", "mos2", "transfer_grid", "scene_half_grid"}
)
#: The dichalcogenides the wave twin can build. Kept in step with
#: ``physics.wave.structure.TMD`` by a test rather than by an import: config
#: describes the site and must not depend on the kernel.
TMDName = Literal["mos2", "ws2", "mose2", "wse2"]
SampleKind = Literal[
    "nanoparticles",
    "au_holey",
    "au_film",
    "half_grid",
    "scene_half_grid",
    "transfer_grid",
    "mos2",
    "ws2",
    "mose2",
    "wse2",
    "graphene",
    "bilayer",
    "mapbi3",
    "file",
]


class TransferGridSpec(BaseModel):
    """2D flakes transferred onto a TEM grid, with layer stacks and a twist distribution.

    The world of a user who asks "what twist does my transfer method give?"
    It is a Cu mesh with a support film and flakes on top. Each flake has a
    base layer, may carry a second layer twisted by an angle drawn from the
    distribution below, and may carry a thicker AB-stacked piece. Everything
    is drawn from the sample's seed, and ``TransferGridSample.truth()`` returns
    what was drawn (DESIGN §3.29).
    """

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    material: Literal["graphene", "mos2", "ws2", "mose2", "wse2"] = "graphene"
    flake_count: int = Field(default=40, ge=0, le=400)
    flake_size_um: tuple[float, float] = (5.0, 40.0)
    #: The share of flakes that carry a twisted second layer.
    bilayer_fraction: float = Field(default=0.6, ge=0.0, le=1.0)
    #: The share of flakes that carry a thicker AB-stacked piece (3-8 layers).
    multilayer_fraction: float = Field(default=0.2, ge=0.0, le=1.0)
    #: The twist distribution, degrees: |N(mean, sigma)| folded into [0, 60).
    twist_mean_deg: float = Field(default=3.0, ge=0.0, lt=60.0)
    twist_sigma_deg: float = Field(default=1.5, ge=0.0, le=30.0)
    #: Twist inhomogeneity inside one bilayer region, degrees per micrometre.
    twist_gradient_deg_per_um: float = Field(default=0.0, ge=0.0, le=1.0)
    #: Wrinkles as an in-plane orientation spread, which broadens spots along
    #: their arc.
    wrinkle_mosaic_deg: float = Field(default=0.1, ge=0.0, le=5.0)
    #: The Cu grid: lines per inch, bar width, and its seating (None means
    #: drawn from the seed).
    mesh: int = Field(default=300, ge=50, le=2000)
    bar_width_um: float = Field(default=25.0, gt=0.0)
    grid_rotation_deg: float | None = Field(default=None, ge=-180.0, le=180.0)
    #: The support film under the flakes.
    film: Literal["holey", "lacey", "continuous", "none"] = "holey"
    film_thickness_nm: float = Field(default=12.0, ge=0.0, le=200.0)
    hole_diameter_um: float = Field(default=2.0, gt=0.0)
    hole_pitch_um: float = Field(default=4.0, gt=0.0)

    @model_validator(mode="after")
    def _sizes_make_sense(self) -> TransferGridSpec:
        low, high = self.flake_size_um
        if not 0.0 < low <= high:
            raise ValueError(f"flake_size_um needs 0 < min <= max, got {self.flake_size_um}")
        pitch_um = 25400.0 / self.mesh
        if self.bar_width_um >= pitch_um:
            raise ValueError(
                f"a {self.mesh}-mesh grid has a {pitch_um:.1f} um pitch; bars of "
                f"{self.bar_width_um} um leave no opening"
            )
        if self.film == "holey" and self.hole_diameter_um >= self.hole_pitch_um:
            raise ValueError("holes must be smaller than their pitch")
        return self


class GoldFilmSpec(BaseModel):
    """Hypothetical projected Au film; the nominal deposition is not a height measurement.

    Mirrors the pure-numpy GoldFilm parameters; an interface test keeps them
    aligned. Channel length and width control coverage jointly. Fringes are
    procedural grain texture, not a multislice calculation.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    morphology: Literal["procedural", "synthesized", "reference_a", "reference_b", "reference_c"] = "procedural"
    reference_padding_m: float = Field(default=50e-9, ge=0)
    synthesis_reference: Literal["reference_a", "reference_b", "reference_c"] = "reference_a"
    synthesis_extent_m: float = Field(default=900e-9, gt=0)
    synthesis_pixel_m: float = Field(default=1e-9, ge=.5e-9, le=2e-9)
    synthesis_patch_m: float = Field(default=100e-9, gt=0)
    nominal_thickness_m: float = Field(default=10e-9, gt=0)
    feature_size_m: float = Field(default=55e-9, gt=0)
    gap_width_m: float = Field(default=6e-9, gt=0)
    edge_width_m: float = Field(default=1.5e-9, gt=0)
    channel_fraction: float = Field(default=0.68, ge=0, le=1)
    grain_size_m: float = Field(default=12e-9, gt=0)
    fringe_contrast: float = Field(default=0.35, ge=0, le=1)
    fringed_fraction: float = Field(default=0.85, ge=0, le=1)
    thickness_variation: float = Field(default=0.15, ge=0, le=1)
    carbon_signal: float = Field(default=0.06, ge=0, le=1)
    gold_signal_per_nm: float = Field(default=0.075, gt=0)


class PhysicalProbeConfig(BaseModel):
    """Numerical controls for physical-wavelength projected imaging, not site facts."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    tail_radii: float = Field(default=12.0, ge=2)
    sampling_factor: float = Field(default=1.0, ge=1, le=8)
    max_grid_px: int = Field(default=2049, ge=3, le=8193)
    support_radius_m: float | None = Field(default=None, gt=0)
    specimen_supersampling: int = Field(default=1, ge=1, le=4)
    max_canvas_pixels: int = Field(default=16_000_000, ge=64)


class ContaminationSpec(BaseModel):
    """Amorphous carbon on a sample's faces, as the builder takes it.

    A verbatim carrier of ``physics.wave.structure.contaminate``'s arguments,
    so its lengths are in ANGSTROM rather than the SI this file otherwise
    uses — the same exception ``SampleSpec.repeats`` makes by counting unit
    cells. ``coverage = 0`` is no film at all, and is the default, so every
    spec written before this class existed builds the sample it always did.

    This is what is ALREADY on the sample. How contamination GROWS under the
    beam is ``TwinContaminationConfig``, on the backend rather than on the
    sample, because it is a property of the column and not of the flake.
    """

    model_config = ConfigDict(frozen=True)

    coverage: float = Field(default=0.0, ge=0.0, le=1.0)
    thickness_a: float = Field(default=10.0, ge=0.0)
    patch_a: float = Field(default=20.0, gt=0.0)
    seed: int = 0
    side: Literal["top", "bottom", "both"] = "top"
    density_per_a3: float = Field(default=0.10, gt=0.0)
    gap_a: float = Field(default=3.3, gt=0.0)
    min_distance_a: float = Field(default=1.4, gt=0.0)


class DisplacementSpec(BaseModel):
    """A moiré-periodic lattice distortion on a bilayer's atoms, of a known amplitude.

    ``amplitude_pm`` is the displacement amplitude per wavevector, in
    picometres; the top layer moves by ``+u`` and the bottom by ``-u``, so the
    RELATIVE field the lattice analysis measures is ``2u``. ``torsional`` is
    the Nature 647, 619 effect (a local twist modulation) and the default;
    ``longitudinal`` is a breathing field. A hypothesis with a known
    amplitude, never a measured value: the twin puts 1 pm in so a pipeline can
    show whether 1 pm comes out.
    """

    model_config = ConfigDict(frozen=True)

    amplitude_pm: float = Field(ge=0.0, le=100.0)
    polarisation: Literal["torsional", "longitudinal"] = "torsional"
    phase_rad: float = 0.0


class SampleSpec(BaseModel):
    """What sits on the twin's stage, as a value the twin can be handed at runtime.

    Carries every parameter any world needs; a world ignores the ones that
    are not its own. ``rotation_rad`` None means "drawn from the seed", as
    the analytic MoS2 grain always was.
    """

    model_config = ConfigDict(frozen=True)

    kind: SampleKind = "nanoparticles"
    seed: int = 0
    gold_film: GoldFilmSpec = GoldFilmSpec()
    #: transfer_grid only: the flakes, their layers and twists, the grid and film.
    transfer_grid: TransferGridSpec = TransferGridSpec()
    particle_count: int = Field(default=40, ge=1, le=500)
    vacancy_fraction: float = Field(default=0.005, ge=0.0, le=0.2)
    lamella_count: int = Field(default=3, ge=0, le=4)
    carrier: Literal["vendor", "measured-10gm04"] = "vendor"
    #: scene_half_grid only: the seeded world's spec (``autoacem_scene.worlds.fib_half_grid``'s
    #: ``FibHalfGridSpec`` keys, e.g. ``lamella_count``, ``lamella_phase``, ``liftout.template``).
    scene: dict[str, Any] = Field(default_factory=dict)
    carrier_rotation_rad: float = Field(default=0.0, ge=-math.pi, le=math.pi)
    mount_offset_x_m: float = Field(default=0.0, allow_inf_nan=False)
    mount_offset_y_m: float = Field(default=0.0, allow_inf_nan=False)
    rotation_rad: float | None = Field(default=None, ge=-math.pi, le=math.pi)
    repeats: tuple[int, int] = (8, 5)
    # bilayer only: which two materials, which commensurate cell, and how the
    # top layer sits on the bottom. The moire cell IS the repeat for this kind,
    # so ``repeats`` is ignored (physics.wave.structure.twisted_bilayer).
    # (3, 2) is the R-type imaging fixture: 13.17 degrees, 228 atoms, and a
    # coincidence cell that is also the moire beat. The angle runs over the
    # full (0, 60) degrees, so a twist naming an H-type cell (5, 1) is 42.10
    # degrees, not 17.90 -- a different bilayer, not the same one folded.
    layers: tuple[TMDName, TMDName] = ("mos2", "mos2")
    twist: tuple[int, int] = (3, 2)
    stacking: Literal["AA", "AB"] = "AA"
    # None and a zero-coverage spec build the same sample; the field exists so
    # a recipe can say which.
    contamination: ContaminationSpec | None = None
    #: bilayer only: a moiré-periodic distortion of a known amplitude.
    displacement: DisplacementSpec | None = None
    #: bilayer only: a rigid translation of the top layer, picometres — with the
    #: untwisted (1, 0) cell it is a resolution ruler.
    interlayer_shift_pm: tuple[float, float] = (0.0, 0.0)
    #: mapbi3 only: the slab's thickness in unit cells along [001] (12.6 Å each);
    #: None is the material's default, the 3 cells (3.8 nm) of Yuan et al.'s
    #: ultrathin nanosheets (Nature 647, 364 (2025)). ``repeats`` tiles the
    #: 8.85 Å cell in the plane as it does a dichalcogenide's.
    thickness_uc: int | None = Field(default=None, ge=1, le=16)
    #: mapbi3 only: how the methylammonium lies — "cross" alternates the C–N
    #: axis 90° between the two molecules of a column (the low-contrast case
    #: those authors simulated with), "axial" stands it along the beam.
    ma_orientation: Literal["cross", "axial"] = "cross"
    #: mapbi3 only: one atom removed per entry ``(species, i, j)`` — "I" (one of an
    #: I site's pair), "Pb" or "MA" — from cell ``(i, j)`` of the tiling; the
    #: single-defect truth a reconstruction's visibility is measured against.
    point_defects: tuple[tuple[Literal["I", "Pb", "MA"], int, int], ...] = ()
    path: Path | None = None

    @property
    def is_atomic(self) -> bool:
        return self.kind in ATOMIC_SAMPLES

    @model_validator(mode="after")
    def _a_file_needs_a_path(self) -> SampleSpec:
        if self.kind == "file" and self.path is None:
            raise ValueError("sample kind 'file' needs a path to an extended-XYZ file")
        if self.displacement is not None and self.kind != "bilayer":
            raise ValueError(
                f"a periodic lattice distortion needs a bilayer's moiré; sample kind is "
                f"{self.kind!r}"
            )
        if self.repeats[0] < 1 or self.repeats[1] < 1:
            raise ValueError("repeats must be >= 1")
        if self.interlayer_shift_pm != (0.0, 0.0) and self.kind != "bilayer":
            raise ValueError(f"an interlayer shift needs a bilayer; sample kind is {self.kind!r}")
        if max(abs(v) for v in self.interlayer_shift_pm) > 400.0:
            raise ValueError("interlayer_shift_pm is a fraction of a bond, at most 400 pm")
        if self.thickness_uc is not None and self.kind != "mapbi3":
            raise ValueError(
                f"thickness_uc counts a perovskite slab's unit cells; sample kind is {self.kind!r}"
            )
        if self.ma_orientation != "cross" and self.kind != "mapbi3":
            raise ValueError(f"ma_orientation names methylammonium; sample kind is {self.kind!r}")
        if self.point_defects and self.kind != "mapbi3":
            raise ValueError(f"point_defects name perovskite sites; sample kind is {self.kind!r}")
        m, n = self.twist
        if not m > n >= 0:
            raise ValueError(f"a commensurate twist needs m > n >= 0, got {self.twist}")
        if math.gcd(m, n) != 1:
            raise ValueError(
                f"twist {self.twist} is not coprime, so it names the same lattice as "
                f"a smaller pair with a larger cell"
            )
        return self


def _is_235_smooth(n: int) -> bool:
    """Whether ``n`` factors into 2s, 3s and 5s alone — an FFT-friendly length."""
    for factor in (2, 3, 5):
        while n % factor == 0:
            n //= factor
    return n == 1


class TwinStageConfig(BaseModel):
    """The twin's goniometer: where the tilt axes are, what Z does, and the drives' play.

    ``flat`` is the twin's first model and the default, so nothing that existed moves by a
    bit: the stage's read-back is where the specimen is, Z does nothing, and a tilt only
    foreshortens the picture. ``goniometer`` is a rigid body (``adapters.twin_stage``, DESIGN
    §3.35): the x, y and z drives and the beta cup ride on the alpha tilt, whose axis crosses
    the optical axis at the eucentric height. From that one assumption follow the things an
    operator works against on the column:

    - a specimen ``dZ`` off the axis moves ``2 dZ sin(A)`` between alpha = +A and -A;
    - a beta tilt changes the height of a specimen ``x`` from beta's axis by about
      ``-x tan(beta)``, and through alpha that moves the field sideways as well;
    - a Z move at an alpha tilt shifts the field by ``sin(alpha)`` of it, which no read-back
      shows;
    - the height sets the probe's focus, one for one.

    Every number is a fact about one column and one holder, so the defaults are neutral and a
    site's values live in its config, each with its source.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    kinematics: Literal["flat", "goniometer"] = "flat"
    #: The Z read-back at which a specimen of zero height sits on the alpha axis.
    eucentric_z_m: float = Field(default=0.0, allow_inf_nan=False)
    #: The specimen's height above the holder's plane, where the sample has no height map of
    #: its own (a sample's ``height_m(xs, ys)`` adds to it).
    specimen_height_m: float = Field(default=0.0, allow_inf_nan=False)
    #: Where beta's axis crosses the stage's x, and how far below the holder's plane it runs.
    beta_axis_x_m: float = Field(default=0.0, allow_inf_nan=False)
    beta_pivot_depth_m: float = Field(default=0.0, allow_inf_nan=False)
    #: The specimen's true rise per unit of the Z read-back.
    z_scale: float = Field(default=1.0, gt=0.0, le=10.0)
    #: The probe's true defocus per unit of the objective's defocus setting.
    defocus_scale: float = Field(default=1.0, gt=0.0, le=10.0)
    #: Each drive's play, metres (x, y, z) and radians (beta): a drive that reverses moves
    #: nothing until it has taken the play up, and its read-back does not say so.
    backlash_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    beta_backlash_rad: float = Field(default=0.0, ge=0.0, le=0.1)
    #: How far a Z move carries y with it, per unit of Z, read-back and all. A cross-talk of
    #: the drives themselves, apart from the geometry above.
    z_to_y: float = Field(default=0.0, ge=-1.0, le=1.0)
    #: An x or y move shorter than ``short_move_m`` turns the drive by only this share of it.
    short_move_m: float = Field(default=0.0, ge=0.0)
    short_response: float = Field(default=1.0, gt=0.0, le=1.0)

    @model_validator(mode="after")
    def _play_is_not_negative(self) -> TwinStageConfig:
        if any(not (b >= 0.0 and math.isfinite(b)) for b in self.backlash_m):
            raise ValueError(f"backlash_m must be finite and >= 0, got {self.backlash_m}")
        return self

    @property
    def has_play(self) -> bool:
        return (
            any(b > 0.0 for b in self.backlash_m)
            or self.beta_backlash_rad > 0.0
            or (self.short_move_m > 0.0 and self.short_response < 1.0)
        )


class TwinZoneLookConfig(BaseModel):
    """How the FluCam sees the diffraction plane in STEM (``adapters.twin_kikuchi``, DESIGN §3.35).

    Set, a FluCam exposure in STEM is the look the trial tilts by: the bright-field disc, a
    halo, and with the HAADF detector out a crystal's Kikuchi star. Every number is a fact of
    one camera length on one column, so none has a default. Unset,
    the twin refuses a FluCam exposure in STEM, as before.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    #: The raw frame's size (the camera's 1024 px preset), and the disc on it: centre, radius.
    frame_px: int = Field(default=1024, ge=64)
    disc_px: tuple[float, float]
    disc_radius_px: float = Field(gt=0.0)
    #: Where the pole moves on the frame, px, per degree of alpha (first column) and of beta
    #: (second column).
    pole_px_per_deg: tuple[tuple[float, float], tuple[float, float]]
    #: How the star is turned on the camera, degrees.
    star_turn_deg: float = 0.0
    #: The charge of the look whose counts the pattern's levels are: current times exposure.
    reference_charge_c: float = Field(gt=0.0)


#: The corrector's terms a twin can hold: the probe's (as ``autoacem_optics.Aberrations``
#: takes them) and WD, the beam's tilt off the axis, radians.
CORRECTOR_TERMS: tuple[str, ...] = (
    "C1", "A1", "B2", "A2", "C3", "S3", "A3", "B4", "D4", "A4", "WD",
)


class TwinCorrectorConfig(BaseModel):
    """The corrector as part of the twin's probe (DESIGN §3.35, piece 3).

    Set, the twin's probe is the objective's focus and the specimen's height plus this
    state, all of it, and a frame shows it. ``start`` is what reloading the alignment
    leaves: a very coarse state. ``first_write_kick`` is what the
    first write after a reload adds beyond what was asked.
    Both are measurements of one column, so they live in its config with their source.
    Metres as ``(x, y)``; WD in radians. Unset, the twin has no corrector, as before.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    start: dict[str, tuple[float, float]]
    first_write_kick: dict[str, tuple[float, float]] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _known_terms(self) -> TwinCorrectorConfig:
        unknown = (set(self.start) | set(self.first_write_kick)) - set(CORRECTOR_TERMS)
        if unknown:
            raise ValueError(
                f"unknown corrector term(s) {sorted(unknown)}; the twin holds {CORRECTOR_TERMS}"
            )
        return self


#: The probe's terms a drift can move, by the corrector's names (DESIGN §3.36). C1 and C3 are
#: round: only their first component moves.
DRIFT_TERMS: tuple[str, ...] = ("C1", "A1", "B2", "A2", "C3", "S3", "A3", "B4", "D4", "A4")


class TwinDriftTermConfig(BaseModel):
    """One term's drift: an integrated Ornstein-Uhlenbeck velocity (DESIGN §3.36).

    The term moves at a velocity that keeps its direction for about ``turn_s`` and then turns,
    which is what readings over half an hour look like, not a straight line.
    ``speed_m_per_s`` is the velocity's RMS in each component once settled.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    speed_m_per_s: float = Field(gt=0.0)
    turn_s: float = Field(gt=0.0)


class TwinWeatherConfig(BaseModel):
    """What moves on the column by itself, with time (DESIGN §3.36). Unset, nothing does.

    The weather is a function of the twin's clock and its seed only, so a seed replays
    exactly whatever is asked of the twin and when. It is the column's, not anyone's
    alignment: a write or a reload changes what the corrector holds, never the drift.

    * ``probe_drift``: per term, how the probe drifts with nothing written.
    * ``focus_settle_m``: after each stage move the focus the specimen sees is this much
      over and relaxes back over ``focus_settle_time_s``: the creep of the focus after a
      move. Its sign is the column's.
    * ``step_s``: the drift is held for this long between steps, so the frames of one
      exposure share one probe.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    probe_drift: dict[str, TwinDriftTermConfig] = Field(default_factory=dict)
    focus_settle_m: float = 0.0
    focus_settle_time_s: float = Field(default=180.0, gt=0.0)
    step_s: float = Field(default=5.0, gt=0.0)

    @model_validator(mode="after")
    def _known_terms(self) -> TwinWeatherConfig:
        unknown = set(self.probe_drift) - set(DRIFT_TERMS)
        if unknown:
            raise ValueError(f"unknown drift term(s) {sorted(unknown)}; a drift moves {DRIFT_TERMS}")
        return self


class LamellaSpec(BaseModel):
    """What a half grid's lamella is made of, when it is more than a grey rectangle.

    The trial's lamella (``adapters.twin_lamella``, DESIGN §3.35), with the sizes and levels of
    one SrTiO3 lamella measured on a 300 kV probe-corrected column: a thin window whose bottom
    edge, against the vacuum, is a thin grainy jagged band; a thick rim beside the weld and at
    the far end; and the Pt cap, a block on the window's other side behind a straight interface
    with a row of bright particles, and vacuum beyond. Lengths are in the lamella's own frame,
    ``s`` outward from the post and ``t`` from the bottom edge toward the cap. Which way the cap
    faces in the frame is the specimen's, drawn from the twin's seed, since every sample is
    mounted its own way.

    The sizes are one lamella's, not a range.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    #: Where the lamella's shapes come from: "drawn", ``twin_lamella.Lamella``'s rectangles;
    #: "scene", one lamella of the scene's FIB process built to these sizes and read on these
    #: levels (``twin_scene_lamella``, DESIGN §3.38): walls along the ion beam, the
    #: bottom edge worn back and jagged with its band, the unthinned end at the post.
    geometry: Literal["drawn", "scene"] = "drawn"
    #: The Pt cap's depth, interface to vacuum. It runs the lamella's whole length; over the
    #: rims it is as white as they are.
    cap_m: float = Field(default=2.6e-6, gt=0.0)
    #: The window: across (along the interface), between the rims, and from the interface to the
    #: bottom edge, the band included.
    window_m: tuple[float, float] = (4.0e-6, 5.4e-6)
    #: The thick rim beside the weld and at the far end. Where the lamella laps onto the post
    #: (``twin_samples``' 1.5 um weld) the post's metal is drawn instead.
    rim_m: tuple[float, float] = (2.0e-6, 0.7e-6)
    #: The window's sides: over its last ``wall_m`` the window thickens, to ``1 + wall_rise``
    #: times its signal above the vacuum, and then the rim rises in a step (a cut face;
    #: ``wall_step_m``). Across the cap the rim's edge is soft instead, ``wall_m`` wide.
    wall_m: float = Field(default=0.25e-6, gt=0.0)
    wall_rise: float = Field(default=0.45, ge=0.0)
    wall_step_m: float = Field(default=5e-9, gt=0.0)
    #: How sharp the interface and the cap's outer edge are, 10 to 90 %: the interface is a cut
    #: face, the original surface, and the cap's edge against the vacuum is the deposit's
    #: surface. At stemnav's 5 nm edge scale the interface is the field's edge.
    interface_m: float = Field(default=4e-9, gt=0.0)
    cap_edge_m: float = Field(default=88e-9, gt=0.0)
    #: The band on the window's bottom edge, against the vacuum: thin, grainy and jagged, and
    #: easily mistaken for the cap. Its width, how far its outer edge strays from a straight
    #: line (rms), its HAADF level, between the window and the cap, and its thickness.
    edge_band_m: float = Field(default=0.11e-6, gt=0.0)
    edge_jag_m: float = Field(default=0.025e-6, ge=0.0)
    edge_haadf: float = Field(default=0.096, gt=0.0)
    edge_nm: float = Field(default=67.0, gt=0.0)
    #: The row of bright particles on the interface, drawn at 1.5 times the cap:
    #: ``particle_haadf`` is what they add. ``None`` leaves it bare.
    particle_spacing_m: float | None = Field(default=66e-9, gt=0.0)
    particle_radius_m: float = Field(default=12e-9, gt=0.0)
    particle_haadf: float = Field(default=0.13, gt=0.0)
    #: The window's thickness at the cap and at the bottom edge, nm, and the curtaining on it.
    #: Thickest at the cap. The ratio follows a measured HAADF level; the thicknesses
    #: themselves are not measured.
    window_nm: tuple[float, float] = (140.0, 60.0)
    curtain_nm: float = Field(default=6.0, ge=0.0)
    curtain_period_m: float = Field(default=0.35e-6, gt=0.0)
    rim_nm: float = Field(default=2000.0, gt=0.0)
    cap_nm: float = Field(default=180.0, gt=0.0)
    #: What the HAADF reads, as a share of full scale: the window per nm, and the cap. With
    #: ``haadf_full_scale_counts`` the cap reads 21000 counts. The level follows the
    #: probe's current; the shares above the vacuum are what stay.
    haadf_per_nm: float = Field(default=0.00102, gt=0.0)
    cap_haadf: float = Field(default=0.26, gt=0.0)
    #: The thick rim beside the weld and at the far end, as shares of full scale: 2.1 and 1.35
    #: times the cap above the vacuum. At the twin's level, the cap at 21000, the rim is not
    #: saturated.
    rim_haadf: tuple[float, float] = (0.55, 0.35)
    #: The cap's grain: contrast^2 nm^2 at these wavenumbers, 1/nm. Measured on a real cap
    #: (stemfocus's scenario).
    cap_psd_k_inv_nm: tuple[float, float] = (0.01, 0.1)
    cap_psd_contrast2_nm2: tuple[float, float] = (0.02, 0.1)
    #: The window's own texture, what stays put from one frame to the next (an amorphous skin,
    #: contamination, thickness): contrast^2 nm^2 at these wavenumbers, 1/nm. Measured from
    #: the cross-power of consecutive frames, the second shifted back by the drift between
    #: them. Shot noise does not correlate between frames, so this is the specimen's. About
    #: 0.6 % rms over a 37 nm field: what a stack's frames are aligned by, under the lattice
    #: (``trial/image/judge.align``).
    window_psd_k_inv_nm: tuple[float, ...] = (0.042, 0.077, 0.141, 0.265, 0.458, 0.775, 1.225)
    window_psd_contrast2_nm2: tuple[float, ...] = (
        9.6e-4, 5.4e-4, 6.7e-5, 2.0e-5, 5.2e-6, 1.3e-6, 6.4e-7,
    )  # fmt: skip
    #: How far the probe gets before it is scattered off the screen, nm: the crystal, the cap.
    mean_free_path_nm: tuple[float, float] = (500.0, 400.0)
    #: The bend: how the crystal turns across the window, mrad per um, and the ripple on it.
    #: About a degree a micrometre (both are in zonewalk's scenario).
    bend_mrad_per_um: tuple[tuple[float, float], tuple[float, float]] = (
        (17.0, 6.0),
        (-6.0, 17.0),
    )
    ripple_mrad: float = Field(default=3.0, ge=0.0)
    ripple_m: float = Field(default=0.095e-6, gt=0.0)
    #: The stage tilt (alpha, beta), degrees, at which the crystal's zone lies along the beam
    #: at the window's centre: how the lamella was cut and mounted.
    zone_tilt_deg: tuple[float, float] = (0.0, 0.0)
    #: The crystal down its zone, as columns on a square lattice (``adapters.twin_lattice``):
    #: the cell, each column's place in it and how much it scatters, the width the specimen
    #: itself gives a column, and how the lattice is turned in the lamella. The defaults are
    #: [001] SrTiO3 as probetune's simulator draws it (Sr, Ti-O and two O columns).
    #: ``lattice_a_m: 0`` leaves the window without one.
    lattice_a_m: float = Field(default=0.3905e-9, ge=0.0)
    lattice_motif: tuple[tuple[float, float, float], ...] = (
        (0.0, 0.0, 1.0),
        (0.5, 0.5, 0.62),
        (0.5, 0.0, 0.12),
        (0.0, 0.5, 0.12),
    )
    column_sigma_m: float = Field(default=28e-12, gt=0.0)
    lattice_rotation_deg: float = 10.1
    #: The share of the window's signal that is not in the columns, on the zone.
    lattice_background: float = Field(default=0.35, ge=0.0, lt=1.0)
    #: How far off the zone the columns' contrast halves, mrad. Not measured: a crystal of
    #: this thickness stops channelling within about half a degree.
    lattice_half_width_mrad: float = Field(default=8.0, gt=0.0)
    #: The crystal's atomic columns as a focused probe finds them, over tilt and thickness
    #: (``autoacem_optics.wave.columns``): what an atomic-resolution HAADF frame shows. It is
    #: of one crystal, one beam energy and one probe semi-angle, and the twin's ``ht_v`` and
    #: ``aperture_rad`` have to be the table's. Set, it replaces ``lattice_motif``,
    #: ``column_sigma_m``, ``lattice_background`` and ``lattice_half_width_mrad`` above, which
    #: are what a twin with ``None`` here draws by.
    columns_table: str | None = "columns-srtio3-001-300kv-30mrad.npz"
    #: The crystal's Kikuchi table about its zone (``autoacem_optics.wave.kikuchi``): the
    #: pattern a FluCam look at this crystal shows. It is of one crystal at one beam energy,
    #: and the twin's ``ht_v`` has to be the table's.
    kikuchi_table: str = "kikuchi-srtio3-001-300kv.npz"
    #: The crystal's transmission table about its zone (``autoacem_optics.wave.rocking``): what
    #: a TEM image shows of its bend, the contours. ``None`` leaves the crystal as flat as its
    #: mass makes it.
    rocking_table: str | None = "rocking-srtio3-001-300kv.npz"

    @model_validator(mode="after")
    def _a_window_fits(self) -> LamellaSpec:
        if min(*self.window_m, *self.rim_m) <= 0.0 or self.edge_band_m >= self.window_m[1]:
            raise ValueError("window_m and rim_m must be positive, the band inside the window")
        k, psd = self.window_psd_k_inv_nm, self.window_psd_contrast2_nm2
        if len(k) != len(psd) or len(k) < 2 or any(b <= a for a, b in itertools.pairwise(k)):
            raise ValueError("window_psd_*: as many levels as wavenumbers, at least two, rising")
        if min(k) <= 0.0 or min(psd) <= 0.0:
            raise ValueError("window_psd_*: wavenumbers and levels must be positive")
        return self


class TwinClockConfig(BaseModel):
    """What the twin charges its own clock for, beyond beam time.

    The twin keeps a monotonic ``twin_time_s`` that starts at zero when it is
    built and advances by what the instrument would have spent. Beam time — pixels times dwell, a
    park's dwell, an exposure — is physics and is always charged. These three are the
    OVERHEADS around it, and they default to zero because they are a fact of
    each column, to be measured there. A zero here is the twin's truthful answer, not a claim that
    the column is instant.
    ``configs/twin-mos2-wave.yaml`` carries illustrative non-zero values,
    labelled as illustrative.

    Deliberately independent of ``time_scale``: that field governs the real
    ``sleep``s which pace a live view for a human, this one governs physics.
    A CI run at ``time_scale = 0`` therefore has deterministic drift and a
    deterministic dose ledger.
    """

    model_config = ConfigDict(frozen=True)

    acquire_overhead_s: float = Field(default=0.0, ge=0.0)
    stage_settle_s: float = Field(default=0.0, ge=0.0)
    optics_settle_s: float = Field(default=0.0, ge=0.0)
    #: A STEM frame's readout beyond its dwell, per pixel: reading the frame out and moving
    #: it to the client, which grows with the frame (DESIGN §3.36). Added to
    #: ``acquire_overhead_s``; a camera exposure pays only the latter.
    acquire_per_pixel_s: float = Field(default=0.0, ge=0.0)
    #: What a move that tilts the stage costs beyond ``stage_settle_s``: a tilt is slower than
    #: a shift (DESIGN §3.36).
    tilt_settle_s: float = Field(default=0.0, ge=0.0)


class TwinNoiseConfig(BaseModel):
    """The twin's noise and artefact model — seven sources, every one off by default.

    Applied as one stage in ``acquire_stem_frames`` after the renderer has
    produced the noise-free expectation and before counts are drawn, on both physics paths. The
    order the stage RUNS in is not the order this class lists its fields: the padded canvas is
    rendered and converted per detector, the source blur acts on that padded canvas (the
    convolution is circular, so a band cropped first would wrap its own edges
    into each other), then each row is read back at its own drift + scan-noise
    offset, then the crop, the existing Poisson draw, and the detector
    response. The geometric offsets are *computed* first — they decide the
    pad — which is why they are listed first and why they draw from the rng
    first.

    **When every field is at its default the stage is skipped entirely** and
    the analytic path is bit-for-bit what it was before this config existed.
    That is what the predicates below are for, and it is a test
    (tests/test_twin_noise.py). The twin asks the narrow ones
    (``moves_the_raster``, ``blurs_the_image``, ``changes_counts``,
    ``distorts_the_raster``) directly, each at the stage it guards, and reads
    ``flyback_s`` straight into the row period; ``is_off`` has no production
    caller and is kept as the single-question form of the same claim, for a
    test or a console to ask.

    Nothing here is fitted to a picture of a real frame. Each field is a
    documented model with a knob, and a site that measures its own drift rate
    or readout noise writes it into ``configs/local/``.

    ``source_fwhm_m`` here is the IMAGE path's half of one column's source; the
    DIFFRACTION plane's half is :class:`IlluminationSpread`, which sums over
    probe states rather than convolving, and ``TwinBackendConfig`` refuses two
    different nonzero sizes for what is one source.
    """

    model_config = ConfigDict(frozen=True)

    #: Constant sample velocity in world (stage) axes, m/s. The sample's
    #: displacement at twin time t is v*t, so a frame shears by
    #: vx * row_time / pixel_size pixels per row. SIGN: a positive vx moves
    #: the SPECIMEN, so the picture walks +x while the scan window stays put
    #: -- the opposite of move_stage(+x), which moves the window and sends
    #: the picture -x.
    drift_velocity_m_per_s: tuple[float, float] = (0.0, 0.0)
    #: Exponential settle after every stage move: offset(t) = A*exp(-(t-t_move)/tau)
    #: along the direction the stage moved in. t_move is the moment the stage
    #: ARRIVES, not the moment it was commanded: a settle is what the
    #: mechanics do once the motion stops, and starting it at the command
    #: instant would decay it by exp(-settle/tau) before any frame saw it.
    drift_settle_amplitude_m: float = Field(default=0.0, ge=0.0)
    drift_settle_time_s: float = Field(default=1.0, gt=0.0)
    #: A move shorter than this settles in proportion to its length (DESIGN §3.36): a
    #: Z step's 50 nm of carried y does not ring the whole amplitude. 0: every lateral move
    #: rings all of it, as before.
    drift_settle_reach_m: float = Field(default=0.0, ge=0.0)
    #: A drift that CHANGES with time: an excess
    #: velocity that decays exponentially from the moment the noise block was
    #: set -- a thermal transient, say, which
    #: fades across the scan. v(t) = drift_velocity + drift_relaxing_velocity
    #: * exp(-(t - t0) / tau), t0 the twin time set_noise was called at (0 for
    #: the block a config loaded), so the displacement it adds is
    #: drift_relaxing_velocity * tau * (1 - exp(-(t - t0) / tau)).
    drift_relaxing_velocity_m_per_s: tuple[float, float] = (0.0, 0.0)
    drift_relaxation_time_s: float = Field(default=60.0, gt=0.0)
    #: One random lateral (fast-axis) offset per scan row, Gaussian, metres
    #: (Jones & Nellist's scan noise). Drawn from the twin's own seeded rng.
    scan_noise_rms_m: float = Field(default=0.0, ge=0.0)
    #: An affine map of the RASTER about the frame's centre, dimensionless:
    #: the sample is read at ``centre + M @ (p - centre)``, so a scan that is
    #: 1 % anisotropic and 0.5 % skewed is ``((1.01, 0.005), (0.005, 1.0))``.
    #: Centred rather than cornered because a scan distortion is a property
    #: of the field, not a shear growing out of one corner — and because it
    #: halves the pad. ``None``, and an exact identity, mean a perfect scan
    #: and the resample is not entered at all.
    #:
    #: This is what makes the single-frame drift estimator answerable: inside
    #: one frame a constant drift and a constant scan shear are the same
    #: picture (DESIGN §3.17.1), so the estimator has to be validated against
    #: a distortion it was NOT told about. PROVISIONAL and off: a
    #: scan's distortion is measured per column. Like
    #: ``flyback_s`` below, it reaches ``acquire_stem_frames`` and not the 4D
    #: raster.
    scan_distortion: tuple[tuple[float, float], tuple[float, float]] | None = None
    #: Dead time between the end of one line and the start of the next, in
    #: seconds, so ``T_line = columns * dwell + flyback_s``. It costs
    #: instrument TIME and no dose — the beam is blanked or parked during
    #: flyback on the column — so the clock advances by ``rows * flyback_s``
    #: more and the dose ledger is untouched. PROVISIONAL and zero: the column
    #: does not report it.
    #:
    #: It reaches ``acquire_stem_frames`` and NOT the 4D raster, which is the
    #: same limit ``scan_distortion`` has: ``acquire_4d`` times its rows at
    #: ``columns * dwell`` and its clock at ``dwell * pixels + overhead``, so a
    #: 4D scan on this twin has no flyback and no scan distortion. A plan that
    #: needs either in the diffraction plane has to put it there first
    #: (DESIGN §3.17.1, "Not built, and named").
    flyback_s: float = Field(default=0.0, ge=0.0)
    #: Finite source size as a Gaussian blur of the IMAGE, full width at half
    #: maximum in metres on the specimen — the standard incoherent-source
    #: treatment, never a blur of the probe's own intensity.
    source_fwhm_m: float = Field(default=0.0, ge=0.0)
    #: Detector response, shared by every STEM detector and camera in this
    #: spec: counts -> gain*counts + offset + N(0, readout). Per-detector
    #: response arrives with the Panther segment table, where each segment
    #: has its own gain and offset on the AutoScript surface.
    detector_gain: float = Field(default=1.0, gt=0.0)
    detector_offset_counts: float = 0.0
    readout_noise_counts: float = Field(default=0.0, ge=0.0)
    #: Each STEM channel's OWN dark level, in counts, keyed by the exact name
    #: a recipe acquires it under (``"BF-S/Inner1"``, ``"HAADF"``) and added
    #: on top of the shared response above — to a lit frame and to a blanked
    #: one alike, because it is the electronics' baseline, not signal. A
    #: segmented detector reads a different level on every segment with the
    #: beam blanked, which is what a DPC reduction has to take out before it divides by the ring's
    #: total; this is the knob that lets the twin say so. Empty by default:
    #: a channel not named here has no baseline of its own.
    segment_dark_counts: dict[str, float] = Field(default_factory=dict)

    @property
    def drifts_the_sample(self) -> bool:
        """Whether the SAMPLE moves under the probe — the drift terms alone.

        The predicate a stationary probe asks: nothing sweeps it, so scan
        noise (a property of the scan generator) must not switch its drift
        offset on, nor be drawn and discarded.
        """
        return (
            self.drift_velocity_m_per_s != (0.0, 0.0)
            or self.drift_settle_amplitude_m != 0.0
            or self.drift_relaxing_velocity_m_per_s != (0.0, 0.0)
        )

    @property
    def moves_the_raster(self) -> bool:
        """Whether any source displaces the probe, and so needs a padded render."""
        return self.drifts_the_sample or self.scan_noise_rms_m != 0.0

    @property
    def blurs_the_image(self) -> bool:
        return self.source_fwhm_m > 0.0

    @property
    def changes_counts(self) -> bool:
        return (
            self.detector_gain != 1.0
            or self.detector_offset_counts != 0.0
            or self.readout_noise_counts != 0.0
        )

    @property
    def distorts_the_raster(self) -> bool:
        """Whether the raster is read anywhere but where it was commanded.

        An identity answers False on purpose: entering the warp for it would
        cost a bilinear read of every frame to reproduce the frame exactly.
        """
        return self.scan_distortion is not None and self.scan_distortion != (
            (1.0, 0.0),
            (0.0, 1.0),
        )

    @property
    def delays_the_line(self) -> bool:
        """Whether a line costs more than its pixels."""
        return self.flyback_s > 0.0

    @property
    def is_off(self) -> bool:
        """True when nothing here would change a frame.

        The whole claim in one question. Not the skip guard itself: the twin
        asks the FOUR narrow predicates above -- ``moves_the_raster``,
        ``blurs_the_image``, ``changes_counts`` and ``distorts_the_raster`` --
        each at the stage it guards, and reads ``flyback_s`` straight into the
        row period rather than asking ``delays_the_line``. All five are here
        because this is the single-question form and a flyback does change a
        frame: it changes when its rows were taken — and so is the per-channel
        dark table, which ``counts_from`` reads by the channel's name.
        """
        return not (
            self.moves_the_raster
            or self.blurs_the_image
            or self.changes_counts
            or self.distorts_the_raster
            or self.delays_the_line
            or bool(self.segment_dark_counts)
        )


class TwinContaminationConfig(BaseModel):
    """How fast contamination grows where the beam has been. PROVISIONAL.

    Beam-induced contamination is the twin's first sample history that is not
    damage: the dark or bright square a scan leaves behind. The model is one
    number — ``growth_a_per_e_per_a2`` angstrom of amorphous carbon per
    electron per square angstrom of dose — advanced from the dose ledger the
    twin already keeps.

    It is **zero by default, because the rate is a fact of each column and has
    to be measured there** (scan a spot, time the darkening). A zero is
    the twin's truthful answer, not a claim that a column is clean, and at
    zero no thickness map is built and nothing on the sample path runs at all.
    Lengths here are ANGSTROM, like ``ContaminationSpec``, because they belong
    to the builder rather than to the column's SI surface.

    ``max_thickness_a`` and ``rebuild_step_a`` are EXECUTION bounds, not site
    facts: the first stops a runaway burn from asking for a thousand-slice
    multislice, and the second is the policy that keeps a burn sequence from
    rebuilding the S-matrix once per frame — the sample is re-atomised only
    when the map's mean thickness has moved that far since the last build.

    ``deposit_sigma_m`` is the footprint a PARKED probe grows its film over,
    as a gaussian sigma in SI metres — the one field here that is not in
    angstrom, because it is a length on the specimen like every other length
    the column's surface carries. ``None``, the default, means "use
    ``TwinBackendConfig.crater_radius_m``", the sputtering crater's own sigma:
    contamination is grown by the same probe that sputters, so one footprint
    is the honest default and a site that measures them apart says so here.
    Both are provisional until a site measures them.
    """

    model_config = ConfigDict(frozen=True)

    growth_a_per_e_per_a2: float = Field(default=0.0, ge=0.0)
    max_thickness_a: float = Field(default=50.0, gt=0.0)
    rebuild_step_a: float = Field(default=0.5, gt=0.0)
    deposit_sigma_m: float | None = Field(default=None, gt=0.0)
    provisional: bool = True

    @property
    def grows(self) -> bool:
        """Whether this config can change a sample at all."""
        return self.growth_a_per_e_per_a2 > 0.0


def _refuse_two_source_sizes(image_fwhm_m: float, pattern_fwhm_m: float) -> None:
    """One column has one source; refuse two different nonzero sizes for it.

    Shared by :class:`TwinBackendConfig` and :class:`HybridBackendConfig`,
    which builds a ``TwinBackendConfig`` out of its own fields — so the hybrid
    raises this out of ``load_config`` rather than at connect time, beside a
    live vendor session, exactly as ``_physics_matches_the_sample`` does.
    """
    if image_fwhm_m > 0.0 and pattern_fwhm_m > 0.0 and image_fwhm_m != pattern_fwhm_m:
        raise ValueError(
            f"noise.source_fwhm_m ({image_fwhm_m:.4g} m) and illumination.source_fwhm_m "
            f"({pattern_fwhm_m:.4g} m) are ONE column's source size applied on two paths — the "
            f"image path convolves the scanned image with it (DESIGN §3.14), the "
            f"diffraction path sums over probe positions (§3.18). Two different nonzero "
            f"values are one source with two sizes: set them equal, or leave the path you "
            f"are not using at 0."
        )


#: Atomic numbers of the elements the twin's atomic samples are built from.
#: A frozen-phonon amplitude is given per element symbol, so a symbol outside
#: this table is refused by name rather than guessed.
ELEMENT_Z: dict[str, int] = {"C": 6, "S": 16, "Se": 34, "Mo": 42, "W": 74}


class PhononConfig(BaseModel):
    """Frozen phonons in the diffraction plane; provisional and OFF by default.

    Thermal diffuse scattering as the Einstein model gives it
    (``autoacem_optics.wave.phonons``): each of ``configurations`` frozen
    displacements of the lattice — every atom moved in-plane by a Gaussian of
    its element's root-mean-square amplitude per axis — is put through the
    multislice, and the intensities are averaged. What it adds is the diffuse
    background between and beyond the Bragg discs and the Debye–Waller damping
    of the sharp ones, which the still lattice lacks (DESIGN §3.13's "absolute
    HAADF low by tens of percent"; the PACBED corners of a real EMPAD frame
    that are not dark). Cost: ``configurations`` multislices per
    pattern, which is why a 4D scan REFUSES it unless ``apply_to_4d`` says the
    bill is accepted, exactly as ``IlluminationSpread`` is gated.

    ``rms_pm`` is per element SYMBOL in picometres, and carries no defaults:
    the amplitudes that matter here are measured numbers with sources — Zhang
    et al., Science 389 (2025) report 5.5 pm for W and 6.32 pm for Se in-plane
    at room temperature (their ref. 57) — and a value nobody sourced would be a
    stand-in dressed as a fact. Empty means still.
    """

    model_config = ConfigDict(frozen=True)

    rms_pm: dict[str, float] = {}
    configurations: int = Field(default=8, ge=1, le=256)
    seed: int = 0
    apply_to_4d: bool = False
    provisional: bool = True

    @model_validator(mode="after")
    def _symbols_are_known(self) -> PhononConfig:
        unknown = sorted(symbol for symbol in self.rms_pm if symbol not in ELEMENT_Z)
        if unknown:
            raise ValueError(
                f"phonons: no atomic number for element symbol(s) {unknown}; the table knows "
                f"{sorted(ELEMENT_Z)}"
            )
        bad = {symbol: value for symbol, value in self.rms_pm.items() if not 0.0 <= value < 100.0}
        if bad:
            raise ValueError(f"phonons: an RMS displacement is 0 <= u < 100 pm, got {bad}")
        return self

    @property
    def is_still(self) -> bool:
        return not self.rms_pm or all(value == 0.0 for value in self.rms_pm.values())

    def kernel(self) -> object:
        """The kernel's ``Phonons`` for this block (``STILL`` when still).

        Typed ``object`` because config.py may not import the kernel; the
        renderer that consumes it knows what it is."""
        from autoacem_optics.wave.phonons import STILL, Phonons

        if self.is_still:
            return STILL
        return Phonons(
            rms_a={ELEMENT_Z[symbol]: value * 0.01 for symbol, value in self.rms_pm.items()},
            configurations=self.configurations,
            seed=self.seed,
        )

    def record(self) -> dict[str, object]:
        """What a frame writes down about the vibration it was computed under."""
        return {
            "configurations": 1 if self.is_still else int(self.configurations),
            "rms_pm": dict(self.rms_pm),
            "seed": int(self.seed),
        }


class IlluminationSpread(BaseModel):
    """Partial coherence, primarily in the diffraction plane; provisional and off by default.

    The physical projected-image probe also consumes ``defocus_spread_m``
    and ``points``. Its source convolution uses ``noise.source_fwhm_m`` on
    the fine probe grid, before coarse integration; it does not apply the
    legacy image blur a second time. The legacy projected path is unchanged.

    Three effects, one mechanism: a finite source is an
    incoherent sum over probe POSITIONS, a chromatic spread a sum over probe
    DEFOCUS, and the drift a stationary probe accumulates during an exposure a
    sum over positions IN TIME. All three go through one projected potential,
    so an exposure costs ``sample_count()`` patterns.

    **Nothing here comes with a measured value**, and at
    these defaults not a line of it runs: the twin's diffraction plane stays
    the fully coherent, perfectly still one whose golden hashes DESIGN §3.16
    pins.

    **Vibration has no knob of its own, deliberately.** For a stationary probe
    a Gaussian jitter over the exposure and a Gaussian source are the same
    convolution, and two unmeasured parameters where the data can constrain one
    is a model flattering itself — so mechanical vibration folds into
    ``source_fwhm_m``, and the drift the twin can actually model in time is
    ``exposure_smear``.

    **This is not ``TwinNoiseConfig.source_fwhm_m``, and the two are not
    double-counting.** That one blurs the scanned IMAGE, which is exactly right
    there: a scanned signal is ``I(r0)``, so a source shift shifts ``r0`` and
    the incoherent sum IS a convolution of the image. A diffraction pattern is
    not an image of the specimen and the equivalence fails outright — in one
    test the two answers differ by 39.6 % of the pattern's peak — so the
    diffraction plane sums over probe states instead. One column has one
    source, and a validator on ``TwinBackendConfig`` refuses two different
    nonzero sizes.

    ``points`` is the node count PER ACTIVE AXIS and must be ODD, so the
    coherent centre sample exists and ``points = 1`` reduces exactly to today.
    How many is a physics question, not a taste one — see
    ``physics.wave.coherence``, which computes it from the wavelength and the
    aperture and REFUSES a count too small for the configured width, naming
    this field. A source needs ``points**2`` samples, a defocus spread
    ``points``, and a smeared exposure ``points`` again, so all three at once
    is ``points**4``.
    """

    model_config = ConfigDict(frozen=True)

    #: The effective source at the specimen, FWHM in metres — a real column's
    #: demagnified source plus whatever vibration blurs it. PROVISIONAL.
    source_fwhm_m: float = Field(default=0.0, ge=0.0)
    #: The chromatic defocus spread Cc * dE/E, ONE SIGMA in metres. PROVISIONAL.
    defocus_spread_m: float = Field(default=0.0, ge=0.0)
    #: Sample the twin's OWN drift across the exposure, by the midpoint rule.
    #: No new site number: the drift model and the clock are already there, so
    #: a pattern's effective moment becomes t0 + T/2 rather than t0.
    exposure_smear: bool = False
    #: ODD nodes per ACTIVE axis; 1 is the fully coherent probe. The ceiling is
    #: an execution bound, not a site fact: 401 on two source axes is already
    #: 160801 multislices for one exposure.
    points: int = Field(default=1, ge=1, le=401)
    #: A 4D scan pays ``sample_count()`` multislices PER PROBE POSITION.
    #: False refuses such a scan with the arithmetic rather than starting one.
    apply_to_4d: bool = False
    provisional: bool = True

    @field_validator("points")
    @classmethod
    def _points_are_odd(cls, value: int) -> int:
        if value % 2 == 0:
            raise ValueError(
                f"points must be ODD, so the quadrature holds the coherent centre sample "
                f"and points=1 is exactly the coherent probe; got {value}"
            )
        return value

    @property
    def is_coherent(self) -> bool:
        """True when nothing here would change a pattern."""
        return self.points <= 1 or not (
            self.source_fwhm_m > 0.0 or self.defocus_spread_m > 0.0 or self.exposure_smear
        )

    def sample_count(self, *, smear: bool = False) -> int:
        """Probe states one exposure costs. ``smear`` says whether it drifts."""
        if self.is_coherent:
            return 1
        count = 1
        if self.source_fwhm_m > 0.0:
            count *= self.points**2
        if self.defocus_spread_m > 0.0:
            count *= self.points
        if smear and self.exposure_smear:
            count *= self.points
        return count


class TwinMagnification(BaseModel):
    """One row of the twin's TEM magnification table."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    label: str
    nominal: float = Field(gt=0.0)
    lens_mode: Literal["HM", "LM"]
    sub_mode: str


def _twin_magnifications() -> tuple[TwinMagnification, ...]:
    rows = [("LM", "LM", n) for n in (46, 97, 190, 460, 1150, 2300)]
    rows += [("HM", "SA", n) for n in (2150, 5000, 11000, 14000, 28500, 46000, 96000)]
    rows += [("HM", "Mh", n) for n in (52000, 120000, 245000, 480000)]
    return tuple(
        TwinMagnification(label=f"{sub} {n} x", nominal=float(n), lens_mode=lens, sub_mode=sub)
        for lens, sub, n in rows
    )


class TwinApertureMechanism(BaseModel):
    """One aperture mechanism of the twin: its aperture names and the one in at start."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    names: tuple[str, ...]
    #: The aperture inserted when the twin starts; ``None`` = retracted.
    inserted: str | None = None


def _twin_apertures() -> dict[str, TwinApertureMechanism]:
    return {
        "C1": TwinApertureMechanism(names=("2000", "1000"), inserted="2000"),
        "C2": TwinApertureMechanism(names=("150", "70", "50", "30"), inserted="150"),
        "C3": TwinApertureMechanism(names=("1000", "100", "50"), inserted="1000"),
        "objective": TwinApertureMechanism(names=("100", "40", "20", "10")),
        "SA": TwinApertureMechanism(names=("800", "200", "40", "10")),
    }


class TwinCameraResponse(BaseModel):
    """A TEM camera's response: counts per electron, noise, the well, the blur.

    Every number is provisional, to be measured on the site's own camera. The
    STEM path's `ACEM_CAMERAS` rows are left alone, because one
    golden route pins a FluCam exposure in STEM.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    gain_counts_per_e: float = Field(default=0.1, gt=0.0)
    offset_counts: float = Field(default=0.0, ge=0.0)
    readout_sigma_counts: float = Field(default=2.0, ge=0.0)
    saturation_counts: float = Field(default=16383.0, gt=0.0)
    psf_sigma_px: float = Field(default=1.0, ge=0.0)
    provisional: bool = True


class TwinBeamStop(BaseModel):
    """The beam stop's shadow on the camera, in camera pixels.

    The geometry is provisional: a rod from the right edge, with a disc over
    the direct beam when it is fully in.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    rod_half_width_px: float = Field(default=14.0, gt=0.0)
    disc_radius_px: float = Field(default=26.0, gt=0.0)
    half_gap_px: float = Field(default=120.0, ge=0.0)


class TwinTemOpticsConfig(BaseModel):
    """What the twin's TEM column does to the beam: the scales and calibrations (DESIGN §3.29).

    Each number is a stand-in of a plausible size, or was measured once on one
    column. ``provisional`` stays True until a site has measured its own.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    #: The parallel beam's current at the specimen. Not measured.
    beam_current_a: float = Field(default=1.0e-9, gt=0.0)
    #: The Intensity knob reads larger than the disc it makes: ~3.5x in LM.
    #: HM is unmeasured.
    reported_beam_diameter_factor: dict[str, float] = Field(
        default_factory=lambda: {"LM": 3.5, "HM": 1.0}
    )
    #: The parallel illumination's convergence semi-angle. It sets a SAED
    #: spot's width, and with it the smallest twist two spot sets separate at
    #: a given camera length. Not measured.
    illumination_semi_angle_rad: float = Field(default=5e-5, gt=0.0)
    #: FluCam pixels per micrometre at the specimen per unit of nominal
    #: magnification.
    image_px_per_um_per_nominal: float = Field(default=0.0209, gt=0.0)
    #: Stage (x, y) onto camera (column, row): +X stage is image left, +Y
    #: stage is image down, in LM and SA. The same
    #: handedness is applied to diffraction patterns.
    stage_to_camera: tuple[tuple[float, float], tuple[float, float]] = ((-1.0, 0.0), (0.0, 1.0))
    #: Image rotation per magnification label, beyond the matrix above.
    #: Empty: none.
    image_rotation_rad: dict[str, float] = Field(default_factory=dict)
    #: The diffraction pattern's rotation against the image. Not measured.
    diffraction_rotation_rad: float = 0.0
    #: Selected-area aperture diameter / the diameter it selects at the
    #: specimen: a 40 um aperture selects ~0.84 um.
    sa_magnification: float = Field(default=47.6, gt=0.0)
    #: True camera length / nominal: d-spacings read with the nominal value
    #: come out 2.6 % low. The twin's truth carries the error, so
    #: a recipe that ignores the calibration is caught here first.
    camera_length_scale: float = Field(default=1.026, gt=0.0)
    #: An objective aperture of diameter d passes scattering up to d / (2 f).
    #: 1.7 mm puts 10 um at 2.9 mrad and 20 um at 5.9 mrad.
    objective_focal_m: float = Field(default=1.7e-3, gt=0.0)
    #: With no objective aperture, what reaches the screen. Not measured.
    acceptance_rad: float = Field(default=30e-3, gt=0.0)
    #: The same in the LM lens series, where the objective lens is off and far less of the
    #: scattering reaches the screen. ``None`` is ``acceptance_rad``.
    lm_acceptance_rad: float | None = Field(default=None, gt=0.0)
    #: Illumination tilt per vendor unit of beam tilt.
    beam_tilt_rad_per_unit: float = Field(default=0.29, gt=0.0)
    flucam: TwinCameraResponse = TwinCameraResponse()
    #: Imaging only: a SAED pattern never goes to this camera, to protect it.
    ceta: TwinCameraResponse = TwinCameraResponse(
        gain_counts_per_e=1.0,
        readout_sigma_counts=5.0,
        saturation_counts=65535.0,
        psf_sigma_px=0.5,
    )
    beam_stop: TwinBeamStop = TwinBeamStop()
    provisional: bool = True


class TwinTemConfig(BaseModel):
    """The twin's TEM column: the state the TEM surface drives, and its optics.

    A generic three-condenser TEM, not any site's column. The tables below
    are shaped like the Spectra Ultra's: sub-modes, and a camera-length list
    that exists only in diffraction and spans 35-3400 mm. That way the policy above the adapter (a
    number stays in its sub-mode, a camera length needs diffraction) is exercised here before it
    meets the column. A real column's own numbers are read from it at runtime. What the optics do to
    the beam is ``optics`` (DESIGN §3.29).
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    magnifications: tuple[TwinMagnification, ...] = Field(default_factory=_twin_magnifications)
    #: Where each lens mode lands when entered (the column remembers per mode).
    start_magnification: dict[str, str] = Field(
        default_factory=lambda: {"HM": "SA 14000 x", "LM": "LM 2300 x"}
    )
    start_lens_mode: Literal["HM", "LM"] = "HM"
    #: The optical mode the twin starts in. Every ``autoacem tem`` call builds
    #: a fresh twin, so a shell rehearsal of the TEM optics commands needs it
    #: to start in TEM; recipes keep the STEM default.
    start_optical_mode: Literal["stem", "tem"] = "stem"
    camera_lengths_m: tuple[float, ...] = (
        0.035,
        0.044,
        0.056,
        0.071,
        0.089,
        0.110,
        0.135,
        0.185,
        0.245,
        0.340,
        0.430,
        0.520,
        0.660,
        0.840,
        1.050,
        1.350,
        1.700,
        2.100,
        2.700,
        3.400,
    )
    apertures: dict[str, TwinApertureMechanism] = Field(default_factory=_twin_apertures)
    optics: TwinTemOpticsConfig = TwinTemOpticsConfig()
    #: The intensity clips here, as a column's does.
    beam_diameter_max_m: float = Field(default=3.42e-3, gt=0.0)
    beam_diameter_start_m: float = Field(default=1.0e-6, gt=0.0)
    spot_size_index: int = Field(default=5, ge=1)
    illumination_mode: str = "parallel"

    @model_validator(mode="after")
    def _starts_are_in_the_tables(self) -> TwinTemConfig:
        labels = {m.label: m for m in self.magnifications}
        for lens, label in self.start_magnification.items():
            if label not in labels or labels[label].lens_mode != lens:
                raise ValueError(f"start magnification {label!r} is not an {lens} row")
        if self.start_lens_mode not in self.start_magnification:
            raise ValueError(f"no start magnification for lens mode {self.start_lens_mode}")
        for name, mech in self.apertures.items():
            if mech.inserted is not None and mech.inserted not in mech.names:
                raise ValueError(f"aperture {name}: {mech.inserted!r} is not in {mech.names}")
        return self


class TwinBackendConfig(BaseModel):
    model_config = ConfigDict(frozen=True)

    kind: Literal["twin"] = "twin"
    seed: int = 0
    particle_count: int = Field(default=40, ge=1, le=500)
    # What sits on the twin's stage (adapters.twin_samples): the original
    # gaussian-nanoparticle world, Au on holey carbon with lattice fringes —
    # the realistic fine-tuning demo stage — a FIB lift-out half grid at
    # true mm scale, the lamella survey's world, or one grain of
    # monolayer MoS2, the atomic-resolution lattice a parked probe writes on.
    # Under ``physics: wave`` the atomic worlds are the reachable set instead
    # (ATOMIC_SAMPLES): one of the dichalcogenides in physics.wave.structure.TMD,
    # a twisted bilayer of two of them, graphene, a tetragonal MAPbI3 slab
    # (physics.wave.structure.mapbi3_slab), or a structure read from a file.
    sample: SampleKind = "nanoparticles"
    gold_film: GoldFilmSpec = GoldFilmSpec()
    transfer_grid: TransferGridSpec = TransferGridSpec()
    # Auto uses physical wavelength for au_film and preserves all older
    # sample routes. An explicit choice also applies after load_sample().
    # "analytic" is the legacy sampler at this config's own `ht_v` and
    # `aperture_rad` instead of its fixed 200 kV and 30 mrad: any defocus, the
    # right diffraction limit, and none of the physical probe's partial coherence.
    projected_probe: Literal["auto", "legacy", "physical", "analytic"] = "auto"
    physical_probe: PhysicalProbeConfig = PhysicalProbeConfig()
    projected_signal_rate_per_s: float = Field(default=2e9, gt=0, allow_inf_nan=False)
    # Dichalcogenides only: what fraction of unit cells are missing their
    # chalcogen column (S2 on MoS2, Se2 on WSe2).
    # Real monolayers always carry some; a few give an image landmarks a
    # drift or a park can be measured against. Which cells is deterministic
    # in the seed.
    vacancy_fraction: float = Field(default=0.005, ge=0.0, le=0.2)
    # half_grid only: how many teeth carry a lamella window (ground truth for
    # survey tests; which teeth is deterministic in the seed).
    lamella_count: int = Field(default=3, ge=0, le=4)
    # half_grid only: which morphology sits on the stage
    # (adapters.twin_samples.grid_profile). "vendor" is the even-pitch
    # stand-in, and stays the default so older results keep reproducing
    # bit-for-bit; "measured-10gm04" is a real grid, measured: uneven pitch, two post width classes,
    # offset chord, end walls.
    carrier: Literal["vendor", "measured-10gm04"] = "vendor"
    # sample: scene_half_grid only: the seeded world's spec (DESIGN §3.38), as `SampleSpec.scene`.
    scene: dict[str, Any] = Field(default_factory=dict)
    # half_grid only: how the three detectors respond to carrier material.
    # "measured" reproduces a measurement on a column (DF-S ~4:1,
    # BF-S ~5%, HAADF blind to bulk), which is what makes a
    # search tuned on the twin mean anything on the column. "idealized" is
    # the older shared inversion, where every detector carries full contrast;
    # keep it only to reproduce a pre-measurement result.
    carrier_response: Literal["measured", "idealized"] = "measured"
    # Temporal fidelity: 0 = instant (the test/CI default), 1 = realistic
    # pacing (scan duration + recorded overheads), >1 = slow motion.
    time_scale: float = Field(default=0.0, ge=0.0, le=10.0)
    # What the twin answers for vacuum. A string, not an enum, for the reason
    # given on Microscope.get_vacuum_state: the real vocabulary is open, and a test needs to be able
    # to produce an unfamiliar one.
    vacuum_state: str = "Ready"
    # Each STEM detector's gain until something sets it, and the range the
    # column's API takes.
    # The twin renders nothing from the gain; it is state for `haadf-gain`.
    detector_gain: float = 33.0
    detector_gain_range: tuple[float, float] = (0.0, 81.0)
    # How far the modelled stage travels from centre, per linear axis. A real
    # stage ends; a twin with infinite travel cannot reproduce the failure the
    # driver's move guard exists for. The reachable region of the modelled
    # stage is a CIRCLE of radius ~990 µm. This field is a per-axis half-range because
    # get_stage_limits returns the shape AutoScript exposes, so the box it
    # describes circumscribes that circle and still permits corners at 1.4 mm
    # the stage refuses. 990 µm is the tightest honest value the interface can
    # carry; survey execution intersects it with the configured radial
    # envelope through the shared motion policy.
    stage_travel_m: float = Field(default=990e-6, gt=0.0, le=0.1)
    # Stage-frame translation of the mounted sample origin. These are part of
    # the simulated world, not display metadata: render and truth geometry use
    # the same offsets so a measured loading is exercised exactly as declared.
    mount_offset_x_m: float = Field(default=0.0, allow_inf_nan=False)
    mount_offset_y_m: float = Field(default=0.0, allow_inf_nan=False)
    # Which holder is in. A single-tilt holder reads beta as None;
    # this makes that reachable from a config, so the console, the dock and the
    # driver can all be exercised against it.
    holder: Literal["double_tilt", "single_tilt"] = "double_tilt"
    # The goniometer (DESIGN §3.35): the tilt axes, what Z does, the drives'
    # play. The default is the flat stage the twin always had.
    stage: TwinStageConfig = TwinStageConfig()
    # The half grid's lamellae as the trial meets them (DESIGN §3.35): a thin
    # window, a thick rim, a Pt cap. Unset, they are the flat grey rectangles a
    # survey needs, as before.
    lamella: LamellaSpec | None = None
    # An analogue STEM detector reads a level, not a number of electrons: a
    # longer dwell averages the same level. Set, a frame's counts are the
    # signal's share of this full scale whatever the dwell, and what exceeds
    # the 16-bit well saturates; the shot noise is still the dwell's. Unset,
    # counts are electrons, as they always were. Analytic frames only.
    haadf_full_scale_counts: float | None = Field(default=None, gt=0.0)
    # Whether a STEM scan puts the beam on the specimen whatever the blanker
    # says. On some columns it does, so a scan started blanked still doses the
    # specimen. The blanker reads what it read before. Off, a blanked scan reads the
    # baseline, as the twin always had it.
    scan_ignores_blanker: bool = False
    # A STEM frame needs the column valves open for a beam to reach the specimen, as the
    # cameras' looks already do (DESIGN §3.37). Off, a frame is lit with them closed, as the
    # twin always had it.
    beam_needs_valves: bool = False
    # The corrector's state as part of the probe (DESIGN §3.35). Unset, the
    # twin's probe is its defocus and its three low-order controls, as before.
    corrector: TwinCorrectorConfig | None = None
    # What moves on its own with time: the probe's drift and the focus's creep after a move
    # (DESIGN §3.36). Unset, the probe holds for ever, as before.
    weather: TwinWeatherConfig | None = None
    # The disc a probe at rest burns, for the dose account (DESIGN §3.35):
    # a look's or a park's electrons are spread over it. zonewalk's 2 nm.
    resting_probe_diameter_m: float = Field(default=2e-9, gt=0.0)
    # The FluCam's look at the diffraction plane in STEM (DESIGN §3.35): the
    # disc, the halo, a crystal's Kikuchi star. Unset, the twin refuses it.
    zone_look: TwinZoneLookConfig | None = None
    # The TEM-mode surface's bookkeeping (valves, screen, lenses, apertures,
    # deflectors): state only, no image physics.
    tem: TwinTemConfig = TwinTemConfig()
    # Beam patterning physics (DESIGN §3.12). A parked probe sputters the
    # sample where it rests: the thinning saturates as 1 - exp(-t / tau)
    # with ``sputter_dwell_s`` the time constant, over a crater of
    # ``crater_radius_m`` (gaussian sigma). Neither is measured on any real
    # sample — they are the twin's stand-in until a burn test on the site's
    # column pins the real rates, and they are set so a
    # 50 ms park is a clearly visible mark at atomic-scale fields of view
    # and correctly invisible at survey magnifications.
    # ``crater_radius_m`` does double duty: it is also the footprint a park
    # grows CONTAMINATION over, unless TwinContaminationConfig.deposit_sigma_m
    # names its own. Same probe, so one sigma until a site measures two.
    sputter_dwell_s: float = Field(default=0.05, gt=0.0)
    crater_radius_m: float = Field(default=5e-10, gt=0.0)
    # Whether imaging dose (frames, live view, 4D scans, TEM exposures of the
    # field) damages the specimen. The one switch every damage and mass-change
    # model reads (DESIGN §3.38). Physically it does; off by default so a world's specimen stays as
    # it was unless the world says otherwise (a benchmark's world, or the
    # beam_pattern recipe's region scanned in place). A parked probe and a
    # stationary exposure always damage, and the dose account books every
    # dose either way.
    dose_from_imaging: bool = False
    # The column's measured facts the twin's physics reads (adapters.twin_facts,
    # DESIGN §3.41): a preset by name, and any facts this world sets otherwise
    # (a dotted key to a value of the same kind). The facts live in the twin's
    # own module so a piece adds them without a change here.
    # This file may not import the twin: names and overrides are checked when
    # the twin is built.
    facts: str = "acem-spectra-ultra"
    facts_overrides: dict[str, Any] = Field(default_factory=dict)
    # Which of the twin's newer models this world runs, by name: on or off
    # (adapters.twin_models, DESIGN §3.41). The defaults are the twin's, and
    # new physics is on by default; a golden-hash or precision test that
    # needs a world as it was pins a model off. A piece adds its model there
    # without a change here. Names are checked when the twin
    # is built.
    models: dict[str, StrictBool] = Field(default_factory=dict)
    # Furthest the twin deflects the probe from the unshifted centre (radius,
    # metres): the reach a beam shift or park is refused beyond — refused,
    # never clamped. Mirrors the AutoScript default so a plan that runs on
    # the twin runs on the column; provisional until measured. The console's beam-shift rows offer
    # this range.
    beam_shift_max_m: float = Field(default=5e-6, gt=0.0)
    # The piezo stage's travel either side of its zero, per axis, metres
    # (DESIGN §3.24). A jog that reaches it stops there, as a piezo at the end
    # of its range does. PROVISIONAL: the column's own is what
    # ``specimen.piezo_stage.get_axis_limits()`` answers; a micrometre holds a 100 pm/s drift for
    # close to three hours.
    piezo_range_m: float = Field(default=1e-6, gt=0.0)
    # half_grid only: how the carrier is seated. A FIB grid is glued to a
    # holder and the holder goes into the column at whatever rotation it goes
    # in at, so the flat edge is not generally parallel to a stage axis. This
    # is the SPECIMEN rotation, which nobody controls — not the scan
    # rotation, which AutoACEM pins to 0 (see AutoScriptBackendConfig.
    # scan_flip_y below: a different quantity, on the real-hardware
    # backend). 0.0 seats the edge along a stage axis.
    carrier_rotation_rad: float = Field(default=0.0, ge=-math.pi, le=math.pi)
    # What a park and a scan cost beyond their beam time
    # (Microscope.timing_overheads). A park is free:
    # nothing has to move. A scan is not — the twin's own pacing charges
    # every acquisition a fixed set-up (adapters.twin._ACQUIRE_OVERHEAD_S)
    # scaled by time_scale, so LEAVING scan_overhead_s UNSET makes
    # timing_overheads() report exactly that, and an estimate on a paced twin
    # is its wall time. Setting either field here overrides the derivation:
    # an explicit number is a measurement, and a measurement wins.
    park_overhead_s: float = Field(default=0.0, ge=0.0)
    scan_overhead_s: float = Field(default=0.0, ge=0.0)
    # The STEM camera length the twin starts at, metres, and the detector
    # table whose angles follow it (DetectorGeometry.angles_at). Both are
    # site facts, provisional where marked — never constants in code.
    camera_length_m: float = Field(default=0.140, gt=0.0)
    detectors: tuple[DetectorGeometry, ...] = ACEM_DETECTORS
    # The cameras the diffraction plane is read out on (CameraGeometry), and
    # the ceiling on one 4D dataset held in memory. The byte budget is an
    # EXECUTION RANGE, not a site fact: 512 MB is about a 90 x 90 scan of
    # 128 x 128 float32 patterns (a camera frame is float32, CameraGeometry),
    # and a request past it is refused with the numbers rather than swallowed.
    cameras: tuple[CameraGeometry, ...] = ACEM_CAMERAS
    max_4d_bytes: int = Field(default=512 * 1024 * 1024, gt=0)
    # The twin's own clock (TwinClockConfig): what an event costs in
    # instrument time. Independent of time_scale, which paces real sleeps.
    clock: TwinClockConfig = TwinClockConfig()
    # Noise and artefacts (TwinNoiseConfig): drift, scan noise, source size,
    # detector response. Every source defaults to off, and at the defaults
    # the stage does not run at all.
    noise: TwinNoiseConfig = TwinNoiseConfig()
    # Partial coherence in the DIFFRACTION plane (IlluminationSpread): source
    # size, chromatic defocus spread and the drift across one exposure. Every
    # field off by default; the raster path's source blur stays in `noise`,
    # and the validator below refuses the one way the two can disagree.
    illumination: IlluminationSpread = IlluminationSpread()
    phonons: PhononConfig = PhononConfig()
    # Which imaging physics renders the frame. "analytic" is the incoherent
    # model; "wave" is the multislice/S-matrix kernel
    # (physics.wave), which needs an atomic sample.
    physics: Literal["analytic", "wave"] = "analytic"
    # Atomic samples: how the grain is seated (None: drawn from the seed),
    # the supercell in unit cells (defects repeat with it — a documented
    # approximation), and the extended-XYZ file for sample "file".
    rotation_rad: float | None = Field(default=None, ge=-math.pi, le=math.pi)
    supercell: tuple[int, int] = (8, 5)
    # bilayer only: which two materials, which commensurate cell, and how the
    # top layer sits on the bottom. The moire cell IS the repeat for this kind,
    # so ``supercell`` is ignored (physics.wave.structure.twisted_bilayer).
    # (3, 2) is the R-type imaging fixture: 13.17 degrees, 228 atoms, and a
    # coincidence cell that is also the moire beat. The angle runs over the
    # full (0, 60) degrees, so a twist naming an H-type cell (5, 1) is 42.10
    # degrees, not 17.90 -- a different bilayer, not the same one folded.
    layers: tuple[TMDName, TMDName] = ("mos2", "mos2")
    twist: tuple[int, int] = (3, 2)
    stacking: Literal["AA", "AB"] = "AA"
    # Amorphous carbon already on the flake when it reaches the column
    # (ContaminationSpec, angstrom). None and a zero-coverage spec build the
    # same sample: no film.
    sample_contamination: ContaminationSpec | None = None
    #: bilayer only: a moiré-periodic lattice distortion of a known amplitude on
    #: the atoms, off unless stated.
    displacement: DisplacementSpec | None = None
    #: bilayer only: a rigid translation of the top layer, pm (the ruler with twist (1, 0)).
    interlayer_shift_pm: tuple[float, float] = (0.0, 0.0)
    #: mapbi3 only: unit cells along the beam (None = 3, Yuan et al.'s 3.8 nm) and
    #: how the methylammonium lies (SampleSpec).
    thickness_uc: int | None = Field(default=None, ge=1, le=16)
    ma_orientation: Literal["cross", "axial"] = "cross"
    point_defects: tuple[tuple[Literal["I", "Pb", "MA"], int, int], ...] = ()
    # How contamination GROWS under the beam (TwinContaminationConfig), as
    # opposed to sample_contamination above, which is what is already on the
    # flake. Growth is a property of this column and its vacuum; the film is a
    # property of the sample.
    contamination: TwinContaminationConfig = TwinContaminationConfig()
    sample_path: Path | None = None
    # The wave kernel's optics: high tension, probe-forming aperture, probe
    # current and detector efficiency (counts = fraction × I/e × dwell × η).
    # 80 kV / 30 mrad / 30 pA are where MoS2 is imaged below its knock-on
    # threshold; provisional site numbers, not constants in code. They stay the
    # default because tests/test_twin_golden.py's hashes are pinned to them; a
    # site config sets its own, e.g. `aperture_rad: 21.4e-3`.
    ht_v: float = Field(default=80e3, gt=0.0)
    aperture_rad: float = Field(default=30e-3, gt=0.0)
    probe_current_a: float = Field(default=30e-12, gt=0.0)
    detector_efficiency: float = Field(default=1.0, gt=0.0, le=1.0)
    # The probe's residual spherical aberration, SI metres: round residuals
    # that shape the probe tails — twin state, not a driven control (they are
    # deliberately absent from CONTROL_NAMES, because automation stays
    # low-order). Zero is the corrected
    # column and is what every world rendered before this field existed was
    # rendered with, so the analytic path stays bit-for-bit at the default.
    c3_m: float = 0.0
    c5_m: float = 0.0
    # PRISM interpolation (f² fewer beams, f² smaller window) and where the
    # S-matrix cache lives (None: memory only).
    smatrix_interpolation: int = Field(default=4, ge=1, le=16)
    smatrix_cache_dir: Path | None = None
    # How far a beam tilt may move the LIT APERTURE, radians (DESIGN §3.18).
    # 0.0 — the default — is the twin's tilt as it has always been: phase
    # only, moving chi(omega + tau) and not the disc, which is what every
    # frame hashed before this field existed was rendered with. A nonzero
    # value opens BOTH planes at once: the direct-multislice Ronchigram, where
    # the beams are rebuilt per call and it costs nothing, and the cached
    # S-matrix, where the stored beam set has to cover alpha + headroom and
    # grows quadratically with it (69 beams and 0.118 GiB at 0 on the shipped
    # 8 x 5 at f = 4; 191 and 0.328 GiB at 15 mrad; 331 and 0.568 GiB at 30).
    # One switch, because a twin whose Ronchigram disc moves while its HAADF
    # tilt is phase-only would break every tilt tableau silently. The
    # disc-moving part is quantised to the beam grid's lambda*f/L and the
    # remainder stays in chi; both are on every frame's record, each plane
    # reporting its own quantum (f = 1 for a Ronchigram, f for a scan).
    # Capped at the +/-50 mrad PER AXIS the beam_tilt controls clamp to
    # (twin.py's _BEAM_TILT_ABS_MAX_RAD). The headroom is compared against the
    # tilt's MAGNITUDE (physics.wave.probe, hypot), so the two are not the
    # same bound: a legal (50, 50) mrad tilt is 70.7 mrad of magnitude and no
    # headroom this field allows can cover it.
    beam_tilt_headroom_rad: float = Field(default=0.0, ge=0.0, le=0.05)
    #: The camera's frame turned from the corrector's (the column's), in
    #: radians. 0.0 here means "not measured". With it set, a fit
    #: of the camera's pattern answers ``rotate_aberrations(truth,
    #: +camera_rotation_rad)`` and declaring the same value as
    #: ``AberrationMeasureConfig.pattern_rotation_rad`` turns it back — the
    #: twin's stand-in for a number the column has not given. The sample's own
    #: rotation is separate: it turns the pattern with the crystal, this turns
    #: the camera. Cameras only: the Panther's segment azimuths are its own
    #: geometry (DetectorGeometry).
    camera_rotation_rad: float = Field(default=0.0, ge=-math.pi, le=math.pi)

    @model_validator(mode="after")
    def _one_column_has_one_source(self) -> TwinBackendConfig:
        # Pure arithmetic on two config fields: this file may NOT import the
        # kernel, so the other half of the illumination rules — whether
        # `points` is enough for the width — is enforced where the wavelength
        # and the aperture are, at the first exposure (physics.wave.coherence).
        _refuse_two_source_sizes(self.noise.source_fwhm_m, self.illumination.source_fwhm_m)
        return self

    @model_validator(mode="after")
    def _detector_names_are_unique(self) -> TwinBackendConfig:
        # ``find_segment`` and ``_rows_for`` take the FIRST row with a given
        # name, so two rows called "X" would silently hand back half the
        # metal: the whole detector's signal would be the sum of one row's
        # segments while the other row's angles answered nothing. The rings
        # inside a detector already get their own contiguity check
        # (DetectorGeometry); this is the same rule one level up.
        seen: set[str] = set()
        for geometry in self.detectors:
            if geometry.name in seen:
                raise ValueError(
                    f"two detectors named {geometry.name!r}; a detector name is the "
                    "handle a recipe writes and has to resolve to one piece of metal"
                )
            seen.add(geometry.name)
        return self

    @model_validator(mode="after")
    def _physics_matches_the_sample(self) -> TwinBackendConfig:
        if self.physics == "wave" and self.sample not in ATOMIC_SAMPLES:
            raise ValueError(
                f"physics 'wave' needs an atomic sample ({sorted(ATOMIC_SAMPLES)}), "
                f"not {self.sample!r}"
            )
        if self.physics == "analytic" and self.sample not in ANALYTIC_SAMPLES:
            raise ValueError(
                f"physics 'analytic' has no renderer for {self.sample!r}; "
                f"choose one of {sorted(ANALYTIC_SAMPLES)} or physics 'wave'"
            )
        if self.sample == "file" and self.sample_path is None:
            raise ValueError("sample 'file' needs sample_path")
        if self.supercell[0] < 1 or self.supercell[1] < 1:
            raise ValueError(f"supercell must be at least 1 x 1 unit cells, got {self.supercell}")
        # The interpolation factor divides the S-matrix grid, so it has to be
        # a length Grid.next_fast_length can reach; refuse it here, where the
        # message can name the field, rather than deep in the kernel.
        if not _is_235_smooth(self.smatrix_interpolation):
            raise ValueError(
                f"smatrix_interpolation must be 2-3-5 smooth (2, 4, 8, ... in "
                f"practice), got {self.smatrix_interpolation}"
            )
        return self

    def sample_spec(self) -> SampleSpec:
        """The sample this backend puts on the stage, as a standalone value."""
        return SampleSpec(
            kind=self.sample,
            seed=self.seed,
            gold_film=self.gold_film,
            transfer_grid=self.transfer_grid,
            particle_count=self.particle_count,
            vacancy_fraction=self.vacancy_fraction,
            lamella_count=self.lamella_count,
            carrier=self.carrier,
            scene=self.scene,
            carrier_rotation_rad=self.carrier_rotation_rad,
            mount_offset_x_m=self.mount_offset_x_m,
            mount_offset_y_m=self.mount_offset_y_m,
            rotation_rad=self.rotation_rad,
            repeats=self.supercell,
            layers=self.layers,
            twist=self.twist,
            stacking=self.stacking,
            contamination=self.sample_contamination,
            displacement=self.displacement,
            interlayer_shift_pm=self.interlayer_shift_pm,
            thickness_uc=self.thickness_uc,
            ma_orientation=self.ma_orientation,
            point_defects=self.point_defects,
            path=self.sample_path,
        )


class AutoScriptBackendConfig(BaseModel):
    model_config = ConfigDict(frozen=True)

    kind: Literal["autoscript"] = "autoscript"
    host: str
    port: int | None = None
    # Progressive reveal of one acquisition, by scanning it as horizontal
    # bands. AutoScript has no partial-frame readout — no
    # push channel exists at all — so several shorter calls is the only
    # granularity the protocol offers. 1 = one-shot, no banding.
    #
    # The limit is not data rate: a 2048 px / 10 µs survey spends ~20 ms per
    # row, which is ample for an RPC. It is scan settling at each band start,
    # which may show as seams. Left as a site knob precisely because the
    # threshold is empirical and sample-dependent — raise it until seams
    # appear, then back off.
    live_bands: int = Field(default=1, ge=1, le=64)
    # Only band scans expected to take at least this long: below it the
    # per-band overhead costs more than the reveal is worth.
    live_band_min_scan_s: float = Field(default=2.0, ge=0.0)
    # The column delivers "north-up" frames: stage +y maps to DECREASING row
    # index, the opposite of the frame-orientation contract (Microscope ABC:
    # rows follow +y). Measured on a column by overlap-correlating a 3x3
    # atlas of a grid under all eight axis conventions: only the y-flip joins
    # the tiles into one picture. The adapter flips rows to normalize; valid at scan
    # rotation 0, which is the only rotation AutoACEM drives.
    scan_flip_y: bool = True
    # The residual angle between the scan raster axes (at scan rotation 0)
    # and the stage mechanical axes — the flip above resolves only the 90°
    # family, and one column measured about -0.285 rad (-16.3°). 0.0 means "not calibrated on
    # this site", never "verified aligned"; the measured value belongs in
    # configs/local/ once the on-site two-move calibration confirms it. The
    # adapter stamps it into every frame's provenance; applying it to
    # content-derived directions is the analysis plane's job.
    scan_to_stage_rotation_rad: float = 0.0
    # How the adapter positions the probe for beam patterning (DESIGN §3.12).
    # "off" refuses every beam-shift and park command with a message naming
    # this switch, and is the default until the site has measured it:
    # "beam_shift" drives ``optics.deflectors.beam_shift`` and relies on the
    # probe resting at the shifted scan centre while the scan generator is
    # idle — a claim a burn test on the site's column has to confirm before this reads anything but
    # "off" in configs/local/. "region_scan" holds the probe with the scan generator instead: a park
    # is a ``park_box_px``-square sub-rectangle of a ``park_raster_px`` raster
    # scanned at the point, dwell chunked at the 1 s per-pixel cap. Measured
    # on a column: marks land within ~0.2 nm of the box at 9.8 nm FOV, while a
    # deflector or ``paused_scan_beam_position`` write can leave an idle probe
    # off the field.
    # A region park never touches the deflectors, so ``beam_shift`` is
    # virtual (always the unshifted centre) and ``set_beam_shift`` refuses.
    beam_control: Literal["off", "beam_shift", "region_scan"] = "off"
    # region_scan only: the raster a park is a sub-rectangle of (pixel pitch
    # = field of view / park_raster_px), the box edge in those pixels, and
    # the detector the park scan reads (None = the column's first STEM
    # detector; the frame is discarded either way).
    park_raster_px: int = Field(default=512, ge=16, le=8192)
    park_box_px: int = Field(default=2, ge=1, le=64)
    park_detector: str | None = None
    # region_scan only: also let ``set_beam_shift`` re-centre the scan frame
    # through ``optics.deflectors.beam_shift`` — the fine move of the
    # low-dose ROI approach (``recipes.approach_roi``, DESIGN §3.21), for
    # displacements within ``beam_shift_max_m``.
    # Parks are still region scans; they are placed relative to the SHIFTED
    # frame, and snapshot/restore then carry the real deflector. Off by
    # default: the signs and reach of the deflector as a re-centring tool are
    # an on-site measurement.
    region_scan_recentre: bool = False
    # How the beam-shift deflector's axes sit on the image: the window moves
    # by the deflector vector turned by this angle, in the contract frame
    # (rows = +y, after scan_flip_y). The adapter converts both ways, so
    # plans, snapshots and the console's beam_shift.x/.y speak image axes.
    # +90 means +y slides the features right and +x slides them down. A site
    # sets its own in configs/local/.
    beam_shift_rotation_deg: float = Field(default=0.0, ge=-180.0, le=180.0)
    # Furthest the adapter will deflect the probe from the unshifted centre,
    # metres. A deflector reach, not a stage travel: past a few field widths
    # the probe leaves the corrected optical axis. Provisional until measured;
    # the plan driver additionally bounds every park
    # to the reference frame it was authored on.
    beam_shift_max_m: float = Field(default=5e-6, gt=0.0)
    # The piezo stage's jog (DESIGN §3.24). ``off`` refuses every
    # jog by name; ``on`` drives ``specimen.piezo_stage`` through the call
    # shape recorded in the adapter, which is a HYPOTHESIS until the
    # signature has been read on the column and one jog has been watched to
    # move the picture.
    # Reads are never gated: they move nothing.
    piezo_jog: Literal["off", "on"] = "off"
    # The TEM-mode surface's WRITES (column valves, screen, lenses, apertures,
    # TEM deflectors, beam stop, camera length). Reads are always on; writes
    # stay off until a smoke test on the site's column has passed with the
    # operator watching (DESIGN §2: a real path is supported only after a
    # smoke test), and are then switched on in configs/local/.
    tem_controls: Literal["off", "on"] = "off"
    # TEM camera reads. ``off`` refuses every camera;
    # ``flucam`` reads the FluCam through acquisition.acquire_camera_image and
    # still refuses the Ceta. Whether the vendor call reads it while the
    # FluCam Viewer is open is what the first call on a column finds out.
    # ``flucam+ceta`` also reads the Ceta, for patterns only, and only as
    # ``tem.ceta_diffraction`` allows; its imaging read stays refused. An
    # operator watches the first read on a column.
    tem_camera: Literal["off", "flucam", "flucam+ceta"] = "off"
    # The FluCam's readout, square pixels at binning 1 (AutoScript ImageSize:
    # 128-4096). 1024 is a stand-in until the column reports its shape.
    flucam_size_px: Literal[128, 256, 512, 1024, 2048, 4096] = 1024
    # The Ceta's, likewise: 4096 (a 16M sensor) is a stand-in until its first read.
    ceta_size_px: Literal[128, 256, 512, 1024, 2048, 4096] = 4096
    # What one park and one scan cost this column beyond their beam time
    # (Microscope.timing_overheads). PROVISIONAL: 2 ms is the round-trip of a
    # deflector write over the RPC and 0.3 s the scan set-up the banded live
    # view pays per band — both inferred, neither measured. A site's measured
    # pair belongs in configs/local/.
    park_overhead_s: float = Field(default=2e-3, ge=0.0)
    scan_overhead_s: float = Field(default=0.3, ge=0.0)


class HybridBackendConfig(BaseModel):
    """AutoScript offline simulator with twin physics injected behind it."""

    model_config = ConfigDict(frozen=True)

    kind: Literal["autoscript-hybrid"] = "autoscript-hybrid"
    host: str
    port: int | None = None
    seed: int = 0
    particle_count: int = Field(default=40, ge=1, le=500)
    # Pacing of the injected twin physics; see TwinBackendConfig.time_scale.
    time_scale: float = Field(default=0.0, ge=0.0, le=10.0)
    # What the injected twin renders and how (TwinBackendConfig.physics/.sample).
    physics: Literal["analytic", "wave"] = "analytic"
    sample: SampleKind = "nanoparticles"
    gold_film: GoldFilmSpec = GoldFilmSpec()
    transfer_grid: TransferGridSpec = TransferGridSpec()
    projected_probe: Literal["auto", "legacy", "physical", "analytic"] = "auto"
    physical_probe: PhysicalProbeConfig = PhysicalProbeConfig()
    projected_signal_rate_per_s: float = Field(default=2e9, gt=0, allow_inf_nan=False)
    ht_v: float = Field(default=80e3, gt=0)
    aperture_rad: float = Field(default=30e-3, gt=0)
    c3_m: float = 0.0
    c5_m: float = 0.0
    # Pass-throughs into the injected twin, with TwinBackendConfig's own
    # defaults and meanings. They are here because the twin behind a hybrid is
    # built from this config alone: without them a production hybrid always
    # ran the zero-overhead clock, no noise, the shipped camera table and a
    # perfectly coherent diffraction plane, whatever the site file asked for —
    # and `extra="ignore"` would drop the site file's field without a word.
    # The AutoScript side has no opinion on any of the six: the physics they
    # govern is the twin's — including how far a tilt may move the lit
    # aperture, which is the injected renderer's beam set and nothing the
    # vendor simulator has ever heard of.
    clock: TwinClockConfig = TwinClockConfig()
    noise: TwinNoiseConfig = TwinNoiseConfig()
    illumination: IlluminationSpread = IlluminationSpread()
    cameras: tuple[CameraGeometry, ...] = ACEM_CAMERAS
    max_4d_bytes: int = Field(default=512 * 1024 * 1024, gt=0)
    beam_tilt_headroom_rad: float = Field(default=0.0, ge=0.0, le=0.05)

    @model_validator(mode="after")
    def _one_column_has_one_source(self) -> HybridBackendConfig:
        """The same one-source rule the twin this config builds would raise."""
        _refuse_two_source_sizes(self.noise.source_fwhm_m, self.illumination.source_fwhm_m)
        return self

    @model_validator(mode="after")
    def _physics_matches_the_sample(self) -> HybridBackendConfig:
        """Refuse here what the injected TwinBackendConfig would refuse later.

        The adapter builds a TwinBackendConfig out of these two fields, so an
        impossible pair is already an error — but one raised at connect time,
        next to a live vendor session. Raising it here makes it a ConfigError
        out of ``load_config``, before anything dials the column.
        """
        if self.physics == "wave" and self.sample not in ATOMIC_SAMPLES:
            raise ValueError(
                f"physics 'wave' needs an atomic sample ({sorted(ATOMIC_SAMPLES)}), "
                f"not {self.sample!r}"
            )
        if self.physics == "analytic" and self.sample not in ANALYTIC_SAMPLES:
            raise ValueError(
                f"physics 'analytic' has no renderer for {self.sample!r}; "
                f"choose one of {sorted(ANALYTIC_SAMPLES)} or physics 'wave'"
            )
        if self.sample == "file":
            raise ValueError(
                "sample 'file' needs a path to an extended-XYZ file, which this "
                "backend has no field for; load it at runtime with load_sample"
            )
        return self


BackendConfig = Annotated[
    TwinBackendConfig | AutoScriptBackendConfig | HybridBackendConfig,
    Field(discriminator="kind"),
]


class DataConfig(BaseModel):
    model_config = ConfigDict(frozen=True)

    root: Path = Path("outputs")


class ClaudeConfig(BaseModel):
    """The console's Claude panel (DESIGN §3.26): which Claude Code it hosts.

    Every field is optional; an empty block is the normal case. ``command`` is
    the CLI to run, either a name looked up on PATH or a full path. Unset means
    PATH, then the places Claude Code's installers put it, which matters when
    a double-clicked door starts the console with Explorer's PATH. ``args`` are
    appended to every start (``["--model", "opus"]``, a permission mode).
    ``cwd`` overrides where it runs; unset means the repository checkout, else
    the session folder.
    """

    model_config = ConfigDict(frozen=True)

    command: str | None = None
    args: tuple[str, ...] = ()
    cwd: Path | None = None


#: The bar ``analysis.drift.estimate_shift`` refuses a search window at, as a
#: fraction of the frame's own shortest translation: half a lattice constant,
#: past which a displacement is only defined modulo the lattice. Restated here
#: rather than imported because ``config`` sits under ``analysis`` in the
#: layering (DESIGN §4) and a config module that imports the analysis plane
#: inverts it. Two copies of one number is how the cadence rule and the window
#: came apart in the first place, so
#: ``tests/test_drift_estimator.py::test_the_bar_this_estimator_refuses_at_is_the_one_the_config_ties_itself_to``
#: pins this copy against the estimator's own behaviour.
ESTIMATOR_WINDOW_BAR = 0.5
#: And the widest window this table can name — ``search_radius_fraction``'s own
#: cap, one step inside that bar.
WIDEST_WINDOW_FRACTION = 0.49


def check_drift_windows(
    *,
    alias_fraction: float,
    search_radius_fraction: float,
    landmark_radius_fraction: float,
    banded: bool,
) -> None:
    """Refuse a cadence rule no window will hold. Raises ``ValueError``.

    ``alias_fraction`` says how far the sample may move between frames before
    the series is refused; the window says how far the estimator may look. Two
    fields, one question — and untied they came apart silently: a site that
    widens the first or narrows the second gets pairs clamped at the window
    edge with nothing refusing anywhere, which is the failure the cadence rule
    exists to prevent.

    Two doors call this, because the recipe reads ``MeasureDrift.Params`` and
    only the defaults come from ``DriftMeasureConfig`` — validating one of
    them would leave the other open.

    ``banded`` here means a band was DECLARED, which is not the same question
    the run asks: the run only takes the landmark route when the band is
    measured to suppress the comb (``MIN_SUPPRESSING_COARSE_FACTOR``), and a
    declared band that suppresses nothing leaves it on the lattice route with
    ``search_radius_fraction``. Nothing at load can tell which — the ratio is
    against the frame's own translation, which no config knows — so a declared
    band has BOTH windows checked. Validating only the landmark one let
    ``keep_coarser_than_m = 3.8e-10`` (1.21x the lattice, suppressing nothing)
    pass beside ``search_radius_fraction = 0.1``, and the run then measured a
    158 pm cadence through a 31 pm window with nothing objecting until the
    witness, seventeen acquisitions later.

    The shipped pair passes, and the 2 % between them is the reason the bar
    reads as it does: 0.5 is the cadence rule (``a/2``, the same
    number the estimator refuses a window at) and 0.49 the widest window a
    caller can ask for, so the window is allowed to fall one step short of the
    bar and no further.
    """
    step = float(alias_fraction)
    if step > ESTIMATOR_WINDOW_BAR:
        raise ValueError(
            f"alias_fraction {step:g} admits a step no window can hold: a displacement is "
            f"defined only modulo the lattice past {ESTIMATOR_WINDOW_BAR:g} of the frame's "
            "own shortest translation, so estimate_shift refuses a window there and every "
            "pair beyond it is clamped at the window edge without saying so. Declare a "
            "cadence rule at or under half a lattice constant, or suppress the lattice with "
            "keep_coarser_than_m and register on a landmark"
        )
    # The lattice route's window always; the landmark route's as well when a
    # band is declared, because which of the two the run takes is decided on
    # the reference frame and not here.
    windows = [("search_radius_fraction", float(search_radius_fraction))]
    if banded:
        windows.append(("landmark_radius_fraction", float(landmark_radius_fraction)))
    required = min(step, WIDEST_WINDOW_FRACTION)
    for which, window in windows:
        if window < required:
            raise ValueError(
                f"{which} {window:g} is narrower than the step alias_fraction {step:g} still "
                "admits: this run would refuse a cadence it cannot measure and accept one it "
                "cannot see, and a pair beyond the window comes back clamped at its edge "
                f"rather than refused. Widen {which} to at least {required:g}, or tighten "
                "alias_fraction to the window"
            )


def check_dwell_pair_ratio(*, dwell_pair_ratio: float, min_dwell_pair_ratio: float) -> None:
    """Refuse a dwell pair the estimator will refuse anyway. Raises ``ValueError``.

    ``drift_from_dwell_pair`` refuses a period ratio under ``min_period_ratio``
    because what separates a drift shear from a scan distortion is that the
    drift's scales with the line period: a pair too close together separates
    almost nothing and spends a second frame to be less precise than the frame
    it started from (the extrapolation's leverage is 1.89x at the shipped 4 and
    7.07x at the bar). That refusal is a statement about two numbers and needs
    no picture to make, so it is made here — at load, for nothing — rather than
    after two frames of dose.

    Two doors again, and for ``check_drift_windows``' reason: the recipe reads
    ``MeasureDrift.Params`` and only the defaults come from
    ``DriftMeasureConfig``.
    """
    ratio, bar = float(dwell_pair_ratio), float(min_dwell_pair_ratio)
    if ratio < bar:
        raise ValueError(
            f"dwell_pair_ratio {ratio:g} is under min_dwell_pair_ratio {bar:g}, which is the "
            "bar drift_from_dwell_pair refuses at: what separates a drift shear from a scan "
            "distortion is that the drift's scales with the line period, so a pair this "
            "close separates almost nothing -- the extrapolation's leverage is sqrt(2) r / "
            f"(r - 1), {2.0**0.5 * ratio / (ratio - 1.0):.2f}x here against 1.89x at the "
            "shipped 4. Refused at load rather than after two frames of dose"
        )


class DriftMeasureConfig(BaseModel):
    """Every number ``recipes.measure_drift.MeasureDrift`` defaults to.

    One place for them, so a site that measures its own stage writes numbers
    rather than edits code, and ``provisional`` records whether anyone has.
    **Nothing here has been measured on a column**, so ``provisional`` starts
    True and the two numbers that would spend the column's time —
    ``expected_drift_m_per_s`` and ``probe_current_a`` — start at **zero,
    meaning "not known"** rather than at a guess.

    The cadence fields (``frames``, ``size_px``, ``dwell_time_s``) are
    defaults for an operator's per-run choice rather than site facts, and they
    are here so the whole surface is one class: 16 frames of 128 px at a 10 us
    dwell over a 4 nm field is the series DESIGN §3.17's envelope was measured
    on. ``dwell_time_s`` is deliberately 1e-5 and not ``ScanParams``' 1e-6,
    which is under one HAADF count per pixel at 30 pA.

    ``search_radius_fraction``, ``landmark_radius_fraction``,
    ``alias_fraction``, ``min_significance`` and ``min_dwell_pair_ratio`` are
    ALGORITHM bounds, not site facts: 0.49 is the widest window that is still
    strictly inside the half-lattice-constant refusal, 0.5 is that refusal,
    3.0 lattice constants is the window a suppressing band earns instead,
    3 sigma is what a velocity component must clear before a correction is
    written on it, and 1.25 is where the dwell pair's extrapolation is already
    levering its noise by 7.07x. They are here rather than as literals in
    ``MeasureDrift.Params`` for the reason every other number is: there is one
    table rather than two, and a site that wants to loosen one has a named place to do it. That place is **not a
    yaml** today: ``SiteConfig`` does not carry this table, so the routes are
    ``MeasureDrift.Params`` per run or the defaults here in source. Every
    field below is a recipe parameter with two exceptions, and both are
    exceptions for the same reason — a per-run choice cannot make an
    unmeasured number measured. ``provisional`` is a mark on the TABLE: it
    says none of this has been measured on the column. ``scan_calibration``
    is the column's own raster distortion, which is a site fact measured once
    and not a per-run choice of what this scan is; its SIGMA is a ``Params``
    field, because zeroing that for one run is how an operator turns the
    single-frame route off without editing the table. DESIGN §3.17 records why
    nothing reads this table off a config yet.

    The frame routes add two SITE FACTS, each to be measured on the column,
    and BOTH belong to the single-frame route alone. ``flyback_s`` is the dead
    time between lines, which scales one frame's velocity by exactly the
    factor it is wrong by (measured: 12.8 sigma of wrong answer on a 1 ms
    flyback left undeclared) and cancels in the dwell pair's extrapolation.
    ``scan_calibration`` / ``scan_calibration_sigma`` is this column's own
    raster distortion, which inside one frame is the same picture as the
    drift, and which the dwell pair measures for itself. Both carry a
    "not measured" value that is not a number — ``None`` and ``0.0`` — and
    both refuse the single-frame route by name when they hold it. Neither
    number is on the AutoScript surface, so a site measures both, and with them
    ``max_acquire_overhead_s`` -- the bar that lets a dwell pair check a
    declared flyback against the instrument's own clock, and the same clock
    reading that, differenced at two frame widths, MEASURES the
    flyback -- ``max_field_mismatch`` (a 512 px-only column should declare
    1e-3), ``frame_route_min_duration_s``, the cadence bar ``method="auto"``
    reads before it spends anything, and ``frame_residual_max_rad``.

    ``keep_coarser_than_m`` and ``keep_finer_than_m`` are 0.0 for "no bound on
    that side" rather than None, because a None float reaches the Qt form as a
    zeroed spin box and comes back as 0.0 anyway; 6.3e-10 in the first is the
    band that measured (+96.1 +- 1.11, -49.7 +- 0.61) pm/s through a window
    three lattice constants wide on a contaminated flake.
    """

    model_config = ConfigDict(frozen=True)

    frames: int = Field(default=16, ge=4, le=256)
    size_px: int = Field(default=128, ge=16, le=8192)
    dwell_time_s: float = Field(default=1e-5, gt=0.0, le=1.0)
    #: Settle before the series starts; the recipe waits it out with the beam
    #: where it is. 0.0 is right for a column nobody just moved.
    settle_s: float = Field(default=0.0, ge=0.0)
    search_radius_fraction: float = Field(default=0.49, gt=0.0, le=0.49)
    #: The window a band that genuinely suppresses the comb earns instead, as
    #: a multiple of the same translation. A suppressed lattice is no longer
    #: what caps the window, and a landmark route still capped at half a
    #: lattice constant is registering on the lattice under another name:
    #: measured, row 5's suppressing band answers +65.3 pm/s at 0.49 and
    #: (+96.1 +- 1.11, -49.7 +- 0.61) at 3.0 (DESIGN 3.17). Anything at or
    #: below `search_radius_fraction` buys nothing and is not a landmark
    #: window; the estimator refuses a window wider than the frame.
    landmark_radius_fraction: float = Field(default=3.0, gt=0.0)
    keep_coarser_than_m: float = Field(default=0.0, ge=0.0)
    keep_finer_than_m: float = Field(default=0.0, ge=0.0)
    #: The operator's prior on this column's drift speed, m/s, and an UPPER
    #: BOUND rather than a best guess: the cadence check it arms refuses a
    #: series whose expected step outruns the window it will be measured
    #: through, so a number ABOVE the truth costs a refusal a shorter cadence
    #: answers, while a number below it admits a cadence whose pairs wrap --
    #: and a wrapped fit comes back slow enough to clear every check
    #: (DESIGN 3.17). Round it up. PROVISIONAL and zero: nobody has measured
    #: it, and zero disables the check entirely, because `|v|.T` needs a v and
    #: a wrapped estimate will not supply one.
    expected_drift_m_per_s: float = Field(default=0.0, ge=0.0)
    alias_fraction: float = Field(default=0.5, gt=0.0, le=1.0)
    #: How far one run may move the field, metres. PROVISIONAL: the deflector
    #: reach is `TwinBackendConfig.beam_shift_max_m` and the stage's smallest
    #: usable step has never been exercised from the API.
    max_correction_m: float = Field(default=2e-8, gt=0.0)
    #: Fraction of `max_correction_m` above which the correction is handed to
    #: the stage instead of the deflectors. PROVISIONAL.
    stage_threshold_frac: float = Field(default=0.5, gt=0.0, le=1.0)
    #: How many sigma a velocity component must clear before a CORRECTION is
    #: written on it; a component under the bar is held at exactly zero and
    #: the whole fit is refused when neither clears it. 3.0 is the
    #: conservative choice and measured as such (DESIGN 3.17): the break-even
    #: for taking a real drift out is near 1 sigma, but a 1 sigma gate passes
    #: zero-truth noise about a third of the time and would void the blindness
    #: refusal it shares a threshold with. Below 1.0 the gate stops being a
    #: test at all -- a component smaller than its own error bar is not a
    #: measurement -- so that is the floor rather than 0.0.
    #:
    #: THREE uses, not two, and the third moves in the direction that looks
    #: safe: it is also the sigma multiplier on the refusal that catches a
    #: declared `expected_drift_m_per_s` the fit outran (`plans.steps`
    #: drift_series), so RAISING this number tightens the write gate and
    #: LOOSENS that refusal. There is no ceiling on the field; a site moving
    #: it far above 3.0 should know it is spending that arm as well.
    min_significance: float = Field(default=3.0, ge=1.0)
    #: Beam current, for pricing the series' dose. 0.0 means "not accounted":
    #: the current is not on the Microscope surface.
    probe_current_a: float = Field(default=0.0, ge=0.0)
    #: Dead time between lines, seconds: ``T_line = size_px * dwell_time_s +
    #: flyback_s``. **None means NOT MEASURED and a measured 0.0 is a value**
    #: -- the one distinction this field exists to carry, because a column
    #: whose flyback is genuinely zero is indistinguishable from one nobody
    #: has ever timed, and only the first may be handed to a single frame.
    #: PROVISIONAL and None: the column does not report
    #: it, and it is timed by scanning one frame at two column counts and
    #: differencing.
    #:
    #: A wrong flyback scales the SINGLE-FRAME velocity by exactly the same
    #: factor and nothing in that route can see it: measured on the twin with
    #: a real 1 ms flyback left undeclared, one frame at 512 px / 16 us reads
    #: (+112.3, -55.3) pm/s against a truth of (+100, -50) behind a sigma of
    #: 0.96 -- 12.8 sigma of confidently wrong answer -- and at 512 px / 4 us
    #: +49.4 pm/s high at 12.5 sigma. The dwell pair is nearly immune (0.63 %
    #: at the same cadence) because a flyback common to both frames cancels in
    #: the extrapolation's ``T_b - T_a``, and the two-frame series never reads
    #: a line period at all. So this is the single frame's own site fact, and
    #: ``method="auto"`` will not spend that route until it is declared.
    #:
    #: A Qt form's zeroed spin box submits 0.0, which this field reads as a
    #: MEASURED zero: ``qtui.forms.ParamsForm`` collapses ``float | None`` to a
    #: spin box, and a submitted form does hand back ``flyback_s = 0.0``
    #: (verified). It is unreachable today, because the single-frame route also
    #: needs a declared reference the same form submits empty, and the pair's
    #: clock check and the reference-period guard stand behind it — but the
    #: form needs a "not measured" affordance before it offers this number
    #: (DESIGN §3.17.1, "Not built, and named").
    flyback_s: float | None = Field(default=None, ge=0.0)
    #: The scan's own affine distortion, ``((1+ex, sxy), (syx, 1+ey))``; None
    #: is the identity. A site fact measured once, so it is here and NOT on
    #: ``Params`` -- there is no per-run choice of what this column's scan is.
    scan_calibration: tuple[tuple[float, float], tuple[float, float]] | None = None
    #: How well the entry above is known. PROVISIONAL and **zero, meaning
    #: "nobody has measured it"** -- which refuses the single-frame route by
    #: name, because inside one frame a constant drift and a constant scan
    #: shear are the same picture and an unmeasured calibration is an unbounded
    #: bias (``sigma_C * pixel / T_line``, 954 pm/s per unit sigma at 512 px
    #: over 4 nm at 16 us). The dwell pair needs neither entry: it measures its
    #: own consistency and reports it as the floor. It is a ``Params`` field as
    #: well as a table entry because zeroing it for one run is how an operator
    #: turns the single-frame route off without editing the table.
    scan_calibration_sigma: float = Field(default=0.0, ge=0.0)
    #: Weighted RMS of the per-row phase residual above which a frame estimate
    #: is refused rather than reported. PROVISIONAL, and the two populations it
    #: sits between are only 3.2x apart: measured **0.074 to 0.120 rad** over
    #: the whole of DESIGN §3.17.1's envelope -- 0.099-0.101 clean at
    #: 512 px / 16 us, 0.108-0.110 at 5 % vacancies, 0.104-0.105 under a
    #: contamination film, 0.074-0.076 at 128 px / 100 us and 0.105-0.120 at
    #: 128 px / 10 us -- against **0.382** on a settling frame fitted as a
    #: straight line, which is what it catches (that frame would have reported
    #: +41.2 pm/s for a truth of +100). So the bar has 2.5x over the worst
    #: frame it must NOT refuse and 1.27x under the one it must, and the second
    #: of those is the tightest margin in this design. It is also the backstop
    #: for a frame with more than half its rows dead, where every wrong seed
    #: carries a residual of 0.67 to 1.33 rad. Raising it costs the settle
    #: refusal in the same edit.
    frame_residual_max_rad: float = Field(default=0.3, gt=0.0)
    #: The dwell pair's second frame is the first's dwell over this. 4.0 is the
    #: shipped separation, where the extrapolation's leverage is 1.89x; the
    #: estimator refuses under ``min_dwell_pair_ratio``, where it is 7.07x.
    dwell_pair_ratio: float = Field(default=4.0, gt=1.0, le=64.0)
    #: The closest pair ``drift_from_dwell_pair`` will extrapolate through,
    #: as a ratio of the two line periods. It is a CONDITIONING bound and not
    #: a measured edge -- the twin shows no cliff at 1.25 -- and what it
    #: refuses is cost rather than blindness: the extrapolation's leverage is
    #: ``sqrt(2) r / (r - 1)``, 1.89x at the shipped 4.0, 7.07x here and 15.6x
    #: at 1.10, so a pair that close spends a second frame to be less precise
    #: than the frame it started from. It is a field so that the estimator's
    #: bar and the ratio the recipe asks for are one number: with the two
    #: apart, ``dwell_pair_ratio = 1.1`` loaded clean and cost two frames of
    #: dose before the estimator refused it.
    min_dwell_pair_ratio: float = Field(default=1.25, gt=1.0, le=64.0)
    #: How far the dwell pair's two frames may disagree along the FAST axis --
    #: which drift cannot move -- before they are refused as two different
    #: fields, as a fraction of |h|. PROVISIONAL: 4e-3 is set by the noisiest
    #: cadence in the envelope (1.3e-3 at 128 px / 10 us) and sits 2.4x under a
    #: 1 % magnification change. **A column running only 512 px should declare
    #: 1e-3**, which is 3.8x over the worst reading measured there and catches
    #: the 0.2 % this default lets through.
    max_field_mismatch: float = Field(default=4e-3, gt=0.0)
    #: The longest gap this column may plausibly leave between the end of one
    #: frame's scan and the start of the next, seconds -- and therefore the
    #: bar that lets a dwell pair CHECK the declared flyback against the
    #: instrument's own clock, at no extra dose.
    #:
    #: The arithmetic: the pair measures ``elapsed`` between its two frames'
    #: starts, and ``elapsed - rows * T_declared`` is the acquisition overhead
    #: PLUS ``rows`` times whatever the declared flyback is short by. Those two
    #: cannot be separated from same-sized frames -- the flyback cancels
    #: between any two intervals -- so what the clock can say is that one of
    #: them is too large. Measured on the twin (``acquire_overhead_s = 0.4``,
    #: a real 1 ms flyback, 512 rows): 0.4000 s with the flyback declared
    #: right and 0.9120 s with it declared zero, which is 0.4 + 512 x 1 ms to
    #: the microsecond.
    #:
    #: PROVISIONAL, and its margins are 1.5x on both sides rather than 2x
    #: because on this twin the overhead being tolerated and the error being
    #: caught are the same size: 0.6 s sits 1.5x over the honest 0.4000 s and
    #: 1.52x under the 0.9120 s a 1 ms flyback declared as zero produces. The
    #: real column's per-acquisition overhead is what sets this number, and it
    #: is measured there, beside the flyback it polices.
    max_acquire_overhead_s: float = Field(default=0.6, gt=0.0)
    #: The shortest FRAME (``size_px * T_line``, seconds) ``method="auto"``
    #: will take a frame route on; 0.0 switches the bar off. What a frame
    #: route reads is the drift's own shear written across the frame, so its
    #: precision goes with how long the frame lasted.
    #:
    #: MEASURED on the twin at a period ratio of 4, six pairs per row, and on
    #: the quantity the significance gate actually consumes: the mean over
    #: those six draws of each draw's own ``hypot(sigma, bias_floor)``, not
    #: the sigma alone. Both columns are per-draw quantities averaged, and the
    #: floor moves draw to draw (it is the pair's own fast-axis consistency),
    #: so a single pair will not reproduce a row to better than about 2x.
    #: The comparison is the sixteen-frame series on the same twin at the
    #: shipped cadence, (6.0, 4.8) pm/s.
    #:
    #: ==========  ========  =================  =================  ============
    #: cadence     frame     pair sigma         hypot(sigma,floor) vs series
    #: ==========  ========  =================  =================  ============
    #: 128/10 us   0.164 s   (13.1, 26.6) pm/s  (31.6, 39.8) pm/s  5.3x, 8.4x
    #: 128/20 us   0.328 s   (5.3, 10.9) pm/s   (11.4, 15.1) pm/s  1.9x, 3.2x
    #: 256/10 us   0.655 s   (2.3, 4.5) pm/s    (4.0, 5.6) pm/s    0.7x, 1.2x
    #: 128/40 us   0.655 s   (2.4, 5.2) pm/s    (3.1, 5.6) pm/s    0.5x, 1.2x
    #: 256/16 us   1.049 s   (1.5, 2.6) pm/s    (2.8, 3.6) pm/s    0.5x, 0.8x
    #: 128/100 us  1.638 s   (0.85, 2.0) pm/s   (1.9, 2.6) pm/s    0.3x, 0.6x
    #: 512/16 us   4.194 s   (0.20, 0.49) pm/s  (0.44, 0.64) pm/s  0.07x, 0.14x
    #: ==========  ========  =================  =================  ============
    #:
    #: The two 0.655 s rows are why the bar is on the FRAME and not on the
    #: line period: same frame, different pixels and dwell, and the gated
    #: quantity agrees to 1 % in y and 32 % in x, while the two rows that
    #: share a line period of 2.56 ms (128/20 and 256/10) differ by 2.8x and
    #: 2.7x. Over this range sigma tracks ``duration^-1.5``, which is what a
    #: slope fit over ``rows`` points of a ramp proportional to the frame's
    #: own time does.
    #:
    #: PROVISIONAL. 0.5 s refuses the shipped 0.164 s frame (3.0x under the
    #: bar), where the pair is 8.4x the series in y, and the 0.328 s frame
    #: (1.5x under) where it is still 3.2x; it admits 0.655 s (1.3x over),
    #: where the pair matches the series, and everything longer. An operator
    #: who wants a frame route on a shorter frame asks for it by name; `auto`
    #: will not spend it for them.
    frame_route_min_duration_s: float = Field(default=0.5, ge=0.0)
    provisional: bool = True

    @model_validator(mode="after")
    def _windows_hold_the_cadence(self) -> DriftMeasureConfig:
        try:
            check_drift_windows(
                alias_fraction=self.alias_fraction,
                search_radius_fraction=self.search_radius_fraction,
                landmark_radius_fraction=self.landmark_radius_fraction,
                banded=self.keep_coarser_than_m > 0.0,
            )
            check_dwell_pair_ratio(
                dwell_pair_ratio=self.dwell_pair_ratio,
                min_dwell_pair_ratio=self.min_dwell_pair_ratio,
            )
        except ValueError as exc:
            raise ValueError(str(exc)) from exc
        return self


#: The single source of the drift recipe's defaults; `MeasureDrift.Params`
#: reads its Field defaults from here so there is one table, not two.
DRIFT_DEFAULTS = DriftMeasureConfig()


class AutofocusConfig(BaseModel):
    """Every number ``recipes.autofocus_parabola.AutofocusParabola`` defaults to.

    One place for them, so a site that measures its own column writes numbers
    rather than edits code, and ``provisional`` records that **nothing here has
    been measured on a column**. The two that are
    properties of the SAMPLE rather than of the column -- ``ring_g_inv_m`` and
    ``ring_width_inv_m`` -- carry MoS2's ``{110}`` because that is what the twin
    puts under the beam, and a site imaging anything else must change them or
    turn the cross-check off with ``ring_g_inv_m = 0.0``.

    ``step_m`` is not a convenience. Measured on the twin (DESIGN §3.19
    table 2), the reported vertex moves **73 to 82 pm** between a ±2 nm and a
    ±4 nm step, because the metric curve is not a parabola -- so this field is
    part of the answer and travels into the run summary beside it. The two
    doses are NOT resolved apart: three consecutive 20-repeat draws read
    82.1 / 72.6 / 73.3 pm at 10 µs and 75.2 / 76.4 / 75.5 pm at 100 µs, which
    is why this says a range and not a pair.
    """

    model_config = ConfigDict(frozen=True)

    size_px: int = Field(default=128, ge=16, le=8192)
    dwell_time_s: float = Field(default=1e-4, gt=0.0, le=1.0)
    #: Half-width of the three-point bracket. 2 nm
    #: is about half a depth of focus (λ/α² = 4.64 nm at 80 kV /
    #: 30 mrad), which is what makes the three points straddle the peak.
    #:
    #: It also fixes the CAPTURE RANGE, which is the number to know before
    #: running the recipe at all: a bracket whose three points all sit on one
    #: convex flank has no maximum in it and is refused rather than answered,
    #: so this recipe answers only from about |C1| <= one step. Measured on
    #: the twin at ±2 nm: centred at +1 nm it answers (-0.278 nm), at +2 nm it
    #: extrapolates outside its own bracket, and at +3 nm the triple 1/3/5 is
    #: convex and refused outright. Further out than that is the coarse hill
    #: climb's job -- which is what ``coarse_first`` is for.
    step_m: float = Field(default=2e-9, gt=0.0)
    #: Frames per probe point. The scatter over them IS the metric sigma the
    #: vertex's error bar is propagated from, so 1 buys a vertex with no error
    #: bar at all (``sigma_m`` is then NaN, which is the honest answer).
    repeats: int = Field(default=3, ge=1, le=32)
    #: The cross-check ring, as a spatial frequency. MoS2's {110}: d = a/2 =
    #: 1.58 Å. PROVISIONAL -- it is the SAMPLE's number, not the column's.
    #:
    #: 0.0 turns the cross-check off, and then NOTHING IS KEPT. A three-point
    #: bracket measures a curvature, never its own distance from true focus:
    #: past the parabola's capture range normalized variance has local maxima
    #: an order of magnitude above its own floor, and a bracket sitting on one
    #: is concave with its vertex inside itself, so every guard in the recipe
    #: passes it. Measured on the twin at +25 nm: +23.193 nm with a
    #: 10.0 pm error bar, and the ring -- which fails differently, by
    #: aliasing -- refuses the same bracket at 1060 pm. So with 0.0 here
    #: `AutofocusParabola` runs measure-only (it reports the vertex and puts
    #: the column back) and refuses `coarse_first` outright. A site imaging
    #: something other than MoS2 sets its own g here rather than switching the
    #: pair off.
    ring_g_inv_m: float = Field(default=1.0 / 1.58e-10, ge=0.0)
    ring_width_inv_m: float = Field(default=1.0e9, gt=0.0)
    #: How far the two metrics' vertices may sit apart before the run refuses
    #: to pick one. Measured on the twin's own table they differ by 94 pm at a
    #: ±2 nm step (re-measured 92 pm here); 0.5 nm is 5× that. PROVISIONAL.
    max_ring_disagreement_m: float = Field(default=5e-10, gt=0.0)
    #: Pre-write runaway bound on the defocus axis, as a half-window around
    #: where the FINE search starts. A fine focus that has travelled this far
    #: is not a fine focus.
    #:
    #: The recipe spends it as ``Bound(lo=..., hi=...)`` rather than as
    #: ``max_excursion``, and that is not a detail: the driver measures an
    #: excursion from the RUN's baseline, which with ``coarse_first`` is where
    #: the column sat before the coarse climb walked it back -- microns away.
    #: An excursion bound there would refuse the fine search's first probe.
    #: SurveyTuneAtlas records the same asymmetry from the other side (a bound
    #: the driver cannot rebase mid-run); an absolute window is what a plan can
    #: do about it without one.
    max_excursion_m: float = Field(default=2e-8, gt=0.0)
    provisional: bool = True


#: The single source of the parabola autofocus's defaults; ``Params`` reads its
#: Field defaults from here so there is one table, not two.
AUTOFOCUS_DEFAULTS = AutofocusConfig()


class AberrationMeasureConfig(BaseModel):
    """Every number ``recipes.measure_aberrations.MeasureAberrations`` defaults to.

    **Nothing here has been measured on a column**, so
    ``provisional`` starts True. Three of these are not the column's at all but
    the SAMPLE's — ``lattice_a_m``, ``shells``, and the azimuth — and one,
    ``ht_v``, is on this table only because **the accelerating voltage is not
    on the Microscope surface**: it is on no ``Microscope`` method, in no
    ``InstrumentInfo`` or ``FrameMetadata`` field and in no plan message, so a
    run that needs λ has to be told. That is a gap, and closing it deletes this
    field. Wrong, it is absorbed rather than
    caught: measured on the twin at a declared 160 kV against a true 80, the
    run ANSWERS with ``C1`` out by +0.80 nm at ten of its own sigma, contrast
    0.090 and every guard green; at a declared 40 kV, +0.94 nm at six sigma.
    The failure is a plausible number, not a wild one, which is why the
    value has to be given rather than watched for.

    ``pattern_rotation_rad`` is the one that matters most and is the most
    completely unmeasured: the fit reads the orders where the CAMERA puts them,
    so its answer is in the camera's frame, and the corrector's ``A1.x``/
    ``A1.y`` axes are not necessarily the camera's. 0.0 means "assume they
    are", which on a twin whose ``camera_rotation_rad`` is 0.8105 rad is wrong
    by 84 nm of ``A2`` (DESIGN §3.19 table 6, measured on that configuration).
    """

    model_config = ConfigDict(frozen=True)

    camera: str = "Flucam"
    #: Per exposure. 10 ms at 30 pA is 22 counts per pixel inside the direct
    #: disc; at 1 ms only C1 and A1 survive and at 100 ms the odd terms tighten
    #: by about 3x (DESIGN §3.19 table 4).
    exposure_s: float = Field(default=1e-2, gt=0.0, le=10.0)
    #: The series is `patterns` exposures at 0, step, 2*step, ... A step of
    #: ZERO is refused by the estimator, not clamped: a series at one defocus
    #: cannot tell chi from -chi (DESIGN §3.19).
    patterns: int = Field(default=3, ge=2, le=16)
    defocus_step_m: float = Field(default=20e-9, ge=0.0)
    #: The accelerating voltage. See the class docstring: this is here because
    #: the instrument surface does not carry it.
    ht_v: float = Field(default=80e3, gt=0.0)
    #: The sample's hexagonal lattice constant. MoS2's 3.160 Å.
    lattice_a_m: float = Field(default=3.160e-10, gt=0.0)
    #: Reflection shells kept. Three ({100}, {110}, {200}) is the shipped
    #: default on COST: four and seven fit the data better -- `1 - R^2` falls
    #: monotonically -- and seven costs three times the fit time for a gain in
    #: accuracy the measurement could not see (DESIGN §3.19 table 8). Another
    #: draw measured the outer shells
    #: recovering the odd terms clearly worse; one draw per row is not a
    #: measurement of a difference that size, and the section says so.
    shells: int = Field(default=3, ge=1, le=8)
    #: Take one SCANNED frame before the series and measure the sample's
    #: shortest lattice translation off it (`analysis.drift.lattice_periods`).
    #: On by default: it is the only check on `lattice_a_m` there is, it costs
    #: one HAADF frame and no camera exposure, and the run is refused before
    #: the beam ever stands still.
    verify_lattice: bool = True
    #: Scan geometry for that one frame. 128 px over the twin's 4 nm field is
    #: 31.25 pm per pixel, where MoS2's 3.160 Å translation is 10.11 px —
    #: comfortably resolved. A field so wide that `a` falls under about three
    #: pixels has no lattice to find and the check refuses by name rather than
    #: reporting a number.
    lattice_size_px: int = Field(default=128, ge=16, le=8192)
    #: 100 us is 79 HAADF counts per pixel at 30 pA.
    lattice_dwell_time_s: float = Field(default=1e-4, gt=0.0, le=1.0)
    lattice_detector: str = "HAADF"
    #: Fractional disagreement between the declared `lattice_a_m` and the one
    #: the image measures, past which the run is refused. Measured on the twin
    #: over three corrector states (clean, A1 only, and 40/58 nm of B2/A2):
    #: 3.159, 3.161 and 3.165 Å against a true 3.160 — a worst error of
    #: **0.16 %**. 5 % is 31x that, and it still refuses an 11 % declaration
    #: error with 2.2x to spare, which is the error that puts C1 out by 3.3 nm
    #: at 72 of its own sigma at this recipe's defaults. (At stride 4
    #: with C1 and A1 free, the same failure is +4.44 nm at 37 sigma.)
    #:
    #: PROVISIONAL, and what it stands on is the IMAGE PLANE's pixel-size
    #: calibration: the measured `a` is a pixel count times
    #: `field_of_view_m / size_px`, so it is exactly as true as the scan's
    #: magnification, which each site has to check.
    #: A magnification off by more than this tolerance
    #: turns the check into the thing it was built to prevent.
    lattice_tolerance: float = Field(default=0.05, gt=0.0, le=1.0)
    measure_azimuth: bool = True
    azimuth_rad: float = Field(default=0.0)
    azimuth_step_rad: float = Field(default=math.radians(2.5), gt=0.0)
    #: How much better the best azimuth must be than the worst before the scan
    #: counts as having found the lattice. Measured contrast on the twin's own
    #: 10 ms series is 0.110 at the true 316 pm; this is 5.5× under it.
    #:
    #: **It is an ANGLE detector and it validates no lattice constant at all**,
    #: and this is the number to have in front of you before trusting a ``C1``:
    #: the contrast at a declaration 4.4 % wrong reads 0.1121, HIGHER than the
    #: true lattice's own 0.1096, and it is still 0.0646 at 2.3x wrong -- while
    #: the ANSWER is already 17 sigma out at that 4.4 %. Measured on
    #: the twin at stride 4 with C1 and A1 free (declared a; contrast; reported
    #: C1 against a truth of +1.000 nm): 316 pm, 0.1096, +1.009 | 330 pm,
    #: 0.1121, **+2.528** | 350 pm, 0.1148, **+4.425** | 400 pm, 0.0945,
    #: +9.061 | 500 pm, 0.0627, -1.191 | 730 pm, 0.0646, +6.963. The last four
    #: needed ``c1_search_m`` widened to 16 nm to be taken at all: at the
    #: shipped +-4 nm the wrong scale puts the fitted C1 outside the capture
    #: range and ``fit_aberrations`` refuses first. At 330 pm -- a 4.4 % error,
    #: INSIDE the tolerance above -- the contrast is indistinguishable from the
    #: truth's and the reported C1 is 17 of its own sigma out; the error is not
    #: even monotonic in the declared constant, so an operator cannot reason
    #: "my answer is scaled by my error". What this guard was built to catch is
    #: a probe that is not on a crystal, and with the fit's own capture refusal
    #: it does not get the chance: measured, a 4.7x declaration is refused
    #: inside the fit at every search width tried (+-8, +-16, +-32 nm), so the
    #: only way to reach this bound is to raise it above what a good series
    #: reads (``tests/test_measure_aberrations.py``).
    #: ``lattice_a_m`` itself is UNVERIFIED — see ``lattice_verified`` in
    #: ``MeasureAberrations``' summary and its module docstring for the five
    #: probes that were built and measured and none of which was sound enough
    #: to ship.
    min_azimuth_contrast: float = Field(default=0.02, ge=0.0, le=1.0)
    #: Pixels trimmed off every disc edge. The camera resamples the pattern, so
    #: the aperture edge is a ramp; 8 beats 3 on every component.
    edge_margin_px: int = Field(default=8, ge=0, le=64)
    #: In-disc pixel decimation. 2 is the shipped default; C1 and A1 survive 4
    #: and the odd terms do not (DESIGN §3.19 table 9).
    stride: int = Field(default=2, ge=1, le=16)
    radial_c3: bool = False
    c1_search_m: float = Field(default=4e-9, gt=0.0)
    c1_step_m: float = Field(default=0.5e-9, gt=0.0)
    #: Levenberg-Marquardt's budget, and NOT a knob to spend down: an
    #: exhausted budget is refused by the recipe rather than reported, so
    #: lowering this buys a refusal and nothing else. It is here so that a fit
    #: which cannot settle costs a bounded amount of wall time.
    #:
    #: 300 on both sides -- ``fit_aberrations``' own default is 300 too -- and
    #: not 60, because 60 is measured to be at the edge: over 27 recipe runs on
    #: the twin, both grain rotations, three and seven free parameters, stride 2 and 4, with and without
    #: ``radial_c3`` — the loop took 8 to 61 iterations, and the run that took
    #: 61 would have been refused at 60 for taking one step too many. 300 is
    #: about 5× the worst of those, so an exhausted budget means a fit that is
    #: not going to settle rather than one that needed a little longer.
    max_iterations: int = Field(default=300, ge=1, le=1000)
    #: The rotation from the CAMERA's frame to the CORRECTOR's. PROVISIONAL and
    #: zero, and zero is not "small": it is "nobody has measured it".
    pattern_rotation_rad: float = Field(default=0.0)
    #: How far the series may walk the defocus from the run's baseline, checked
    #: BEFORE the write. `patterns * defocus_step_m` with headroom.
    max_defocus_excursion_m: float = Field(default=2e-7, gt=0.0)
    #: The share of the direct disc a lune must cover on average before the
    #: geometry is worth fitting. Measured 0.481 at three shells; 0.2 is 2.4×
    #: under it.
    min_overlap_fraction: float = Field(default=0.2, ge=0.0, le=1.0)
    #: `1 - R^2` above which the fit explained nothing. Measured 0.23 at
    #: 100 ms, 0.84 at 10 ms and 0.97 at 1 ms, so this is a "did anything fit
    #: at all" bar and deliberately not a quality one.
    max_residual: float = Field(default=0.995, gt=0.0, le=1.0)
    #: Beam current, for pricing the series' dose. 0.0 means "not accounted":
    #: the current is not on the Microscope surface.
    probe_current_a: float = Field(default=0.0, ge=0.0)
    provisional: bool = True


#: The single source of the aberration recipe's defaults; ``Params`` reads its
#: Field defaults from here so there is one table, not two.
ABERRATION_DEFAULTS = AberrationMeasureConfig()


#: The names a corrector bound may be set for: ``autoacem.corrector.client.WRITABLE``.
CorrectorWritable = Literal["C1", "A1", "B2", "A2", "WD", "C3", "A3", "S3", "A4", "D4", "B4"]


class CorrectorPolicyConfig(BaseModel):
    """What ``autoacem corrector`` may do to the corrector.

    A ladder, one rung per value, every one off until the site sets it in
    ``configs/local/``:

    * ``measure``: ``measureC1A1`` and ``acquireTableau``. They write nothing to
      the corrector, but they drive the column (scans, tilted beams) and spend
      dose, so they are a watched first run too.
    * ``writes``: ``off``; ``sign_test`` allows ``correctAberration`` on ``C1``
      alone, the one write that tells compensation from offset; ``on``
      allows the low orders, and only once ``semantics`` is known.
    * ``semantics``: what ``correctAberration(v)`` does to the aberration, as the
      sign test measured it: ``offset`` (it changes by +v) or ``compensate`` (by
      -v). ``unknown`` until then.

    Automation writes the low orders, WD and the high orders up to fourth
    (``autoacem.corrector.client.WRITABLE``), each only with a bound: a
    name with no bound in ``max_step_m`` is refused. ``max_step_m`` caps one call's
    value per name, metres (radians for ``WD``), as a vector length; ``max_total_m``
    caps the ledger's outstanding sum per name, so a sequence of small steps cannot
    walk away. Both are the site's to set.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    measure: Literal["off", "on"] = "off"
    writes: Literal["off", "sign_test", "on"] = "off"
    semantics: Literal["unknown", "offset", "compensate"] = "unknown"
    max_step_m: dict[CorrectorWritable, float] = Field(default_factory=dict)
    max_total_m: dict[CorrectorWritable, float] = Field(default_factory=dict)
    #: How ``C1``'s value goes on the wire. ``pair`` sends ``[x, 0]``;
    #: ``single`` sends ``[x]``, for a gateway that the first call shows wants it.
    c1_value: Literal["pair", "single"] = "pair"
    #: A tableau is a synchronous, minutes-long call. ``measureC1A1`` is shorter.
    measure_timeout_s: float = Field(default=300.0, gt=0.0)

    @model_validator(mode="after")
    def _bounds_are_positive(self) -> CorrectorPolicyConfig:
        for table in (self.max_step_m, self.max_total_m):
            for name, value in table.items():
                if not (math.isfinite(value) and value > 0.0):
                    raise ValueError(f"{name}: a bound is a positive length, not {value!r}")
        return self


class CeosRpcConfig(BaseModel):
    """Where the CEOS remote-scripting gateway answers.

    A JSON-RPC 2.0 server, netstring-framed, hosted on the
    microscope PC or beside it. The port is a site constant, not a protocol
    one; ``7072`` is only a common default. This
    block belongs in ``configs/local/`` and its absence means "no corrector
    gateway here": ``doctor`` then says nothing about one, and nothing in
    AutoACEM tries to reach one.
    """

    model_config = ConfigDict(frozen=True)

    #: ``fake`` is ``autoacem.corrector.fake``'s gateway, for rehearsing on the
    #: twin; its state lives beside the step log. ``doctor`` never dials it.
    kind: Literal["ceos-rpc", "fake"] = "ceos-rpc"
    host: str
    port: int = Field(default=7072, ge=1, le=65535)
    #: Per-call socket timeout. ``getInfo`` answers in about a millisecond;
    #: a measurement waits ``policy.measure_timeout_s``.
    timeout_s: float = Field(default=5.0, gt=0.0)
    policy: CorrectorPolicyConfig = CorrectorPolicyConfig()


class GuiNamesConfig(BaseModel):
    """The names on the microscope PC's screens that the GUI actions look for (DESIGN §3.33).

    They belong to the vendor's software and its version, not to AutoACEM, so a site sets
    its own here.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    #: The cold FEG's window, whose text is the gun panel.
    gun_window: str = "X-CFEG Control"
    #: The gun panel lines worth keeping: voltages, currents and states, matched
    #: case-insensitively at the line's end.
    gun_line: str = r"( V|nA|\d .A|acquiring|advised|Operate|Ramping)\s*$"
    #: The control that says a flash is advised. An unknown name is an "unclassified" health
    #: error on the server, which drops ``max_level_now`` to L1 for 10 min.
    flash_advised_control: str = "source.is_flashing_advised"
    #: The TEM UI panel the flash's valve check reads; it is stale while off screen, so a flash
    #: puts it on screen first.
    vacuum_panel: str = "Vacuum (Supervisor)"
    #: The probe corrector GUI's window title; its status follows a colon.
    corrector_window: str = "Probe Corrector"
    #: The tableau exposure list's automation id. It exists only while the GUI's Measurement >
    #: Tableau tab is shown; after a C1A1 the GUI may show another tab.
    tableau_exposure_aid: str = "comboBoxExposureTimeTableau"
    tableau_tab: str = "Tableau"


class GuiMcpConfig(BaseModel):
    """The microscope PC's GUI MCP as the trial uses it (DESIGN §3.33).

    The server runs on the microscope PC and is the site's own; only its client is here. ``url`` and
    the token are site facts: this block belongs in ``configs/local/``. ``twin`` answers the same
    tools from the twin, for tests and rehearsal.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["mcp-http", "twin"] = "mcp-http"
    #: The streamable-HTTP endpoint, ``http://<host>:<port>/mcp``. Required for ``mcp-http``.
    url: str | None = None
    #: The bearer token comes from this environment variable when it is set, else from
    #: ``token_file``. It is never printed or recorded.
    token_env: str = "AUTOACEM_GUI_TOKEN"
    token_file: Path | None = None
    #: The server version the client was checked against. When set, a server reporting another
    #: version is refused; ``None`` records what it reports and goes on.
    server_version: str | None = None
    timeout_s: float = Field(default=120.0, gt=0.0)
    #: The pause between two steps of a multi-step GUI action: the server checks for a fresh
    #: instrument reading between them.
    step_period_s: float = Field(default=3.0, ge=0.0)
    register_steps: int = Field(default=60, ge=1)
    alignment_steps: int = Field(default=20, ge=1)
    flash_steps: int = Field(default=120, ge=1)
    #: Before a flash: a valves reading from before the close counts for 10 s, so wait that out,
    #: then ask the flash's plan until it no longer reads them open.
    flash_settle_s: float = Field(default=12.0, ge=0.0)
    flash_plan_checks: int = Field(default=40, ge=1)
    flash_stale_retries: int = Field(default=3, ge=0)
    #: How long an action waits for the server's ``max_level_now`` to reach the level it
    #: needs. The level falls after an error and rises after 10 min without one.
    level_wait_s: float = Field(default=800.0, ge=0.0)
    level_period_s: float = Field(default=10.0, ge=0.0)
    names: GuiNamesConfig = GuiNamesConfig()

    @model_validator(mode="after")
    def _url_for_mcp(self) -> GuiMcpConfig:
        if self.kind == "mcp-http" and not self.url:
            raise ValueError("gui: kind mcp-http needs url (http://<host>:<port>/mcp)")
        return self


class TrialToolConfig(BaseModel):
    """How a trial step calls one of the standalone tools (stemnav, stemfocus, zonewalk, probetune).

    ``column`` drives the microscope, through the tool's own connection and local policy file,
    which turns it on and names the E-stop flag (``stop_file``): a step refuses a policy whose
    flag is not ``tem.stop_flag``. ``sim`` is the tool's simulator, allowed only when the site's
    backend is the twin, where the steps are tested. Neither is a default: a step that drifted
    onto a simulator would report success on nothing (the tools' own rule).
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    backend: Literal["sim", "column"]
    #: The tool's local policy file (``column`` only).
    policy: Path | None = None
    #: Where the tool keeps its runs and state; the tool's own default when unset.
    state_dir: Path | None = None
    #: A profile by name or path; the tool's own default when unset.
    profile: str | None = None
    #: The simulator's noise seed and scenario (``sim`` only).
    seed: int | None = None
    scenario: str | None = None

    @model_validator(mode="after")
    def _backend_args(self) -> TrialToolConfig:
        if self.backend == "column":
            if self.policy is None:
                raise ValueError("a column backend needs the tool's local policy file")
            if self.seed is not None or self.scenario is not None:
                raise ValueError("seed and scenario are the simulator's")
        elif self.policy is not None:
            raise ValueError("the simulator takes no policy: it touches no column")
        return self


class TrialImageConfig(BaseModel):
    """``image-field``: the lattice, the 2 nm pass, the columns, the stack."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    #: The field: 3 Mx where 140 kx is 794.07 nm wide.
    field_nm: float = Field(default=794.0699 * 140.0 / 3000.0, gt=0.0)
    detector: str = "HAADF"
    #: Step 1, the lattice: small frames outward from where the objective is, in steps; a hit is
    #: scanned around in finer steps, and past an end while the score holds up.
    search_px: int = Field(default=512, ge=16)
    search_dwell_us: float = Field(default=4.0, gt=0.0)
    search_step_nm: float = Field(default=30.0, gt=0.0)
    local_step_nm: float = Field(default=15.0, gt=0.0)
    local_reach_nm: float = Field(default=75.0, gt=0.0)
    #: The search's range, nm of defocus either side of zero: past it the height is wrong, and Z
    #: comes first.
    defocus_limit_nm: float = Field(default=500.0, gt=0.0)
    #: Step 2, the high orders: a pass of ``step_nm`` frames ``span_nm`` either side, extended by
    #: at most ``extend_max`` frames until its peak has frames on both sides.
    px: int = Field(default=1024, ge=16)
    span_nm: float = Field(default=12.0, gt=0.0)
    step_nm: float = Field(default=2.0, gt=0.0)
    pass_dwell_us: float = Field(default=2.0, gt=0.0)
    extend_max: int = Field(default=25, ge=0)
    #: With nothing believed in the whole range, the least high-order score still worth a stack
    #: (noise reads about 20).
    least_hi: float = Field(default=60.0, ge=0.0)
    #: Step 3, the columns: frames ``round_span_nm`` either side of the high-order peak, and the
    #: roundest of those with at least ``keep`` of the peak's high orders.
    round_span_nm: float = Field(default=4.0, ge=0.0)
    keep: float = Field(default=0.4, gt=0.0, le=1.0)
    #: Step 4, the stack.
    stack_frames: int = Field(default=5, ge=1)
    stack_dwell_us: float = Field(default=4.0, gt=0.0)
    #: The judge: column stretch at most this on both columns, and
    #: the lattice's four orders at 100 % of pairs with this signal-to-noise.
    stretch_max: float = Field(default=1.2, gt=1.0)
    snr: float = Field(default=5.0, gt=0.0)
    #: The high tension and the probe's convergence semi-angle the stack is taken at. Together
    #: they bound the judge's finest spacing by the aperture's cutoff, lambda / (2 alpha)
    #: (without it a single noise pair can read past the cutoff). Unset, the finest spacing is its
    #: family's alone; the pass does not depend on them.
    kv: float | None = Field(default=None, gt=0.0)
    alpha_mrad: float | None = Field(default=None, gt=0.0)

    @model_validator(mode="after")
    def _cutoff_needs_both(self) -> TrialImageConfig:
        if (self.kv is None) != (self.alpha_mrad is None):
            raise ValueError("kv and alpha_mrad go together: the cutoff needs both")
        return self

    @model_validator(mode="after")
    def _frames_resolve_the_bands(self) -> TrialImageConfig:
        # A frame too coarse for its band scores NaN, and the search reads a NaN as a hit: the
        # search frames must reach the low orders (0.15 nm), the others the high orders (0.09 nm).
        for name, size, finest in (("search_px", self.search_px, 0.15), ("px", self.px, 0.09)):
            nyquist = 2 * self.field_nm / size
            if nyquist >= finest:
                raise ValueError(
                    f"{name} {size} over {self.field_nm:g} nm resolves {nyquist:.3f} nm, not the "
                    f"{finest} nm the score needs"
                )
        return self


class TrialHeightConfig(BaseModel):
    """``height``: alpha +-A pairs on raw FluCam frames at two heights."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    alpha_deg: float = Field(default=10.0, gt=0.0, le=35.0)
    #: The patch matched between the two frames, half its side, and how far it may have moved, px.
    half_px: int = Field(default=90, ge=4)
    reach_px: int = Field(default=160, ge=1)
    #: After each tilt, before the look.
    settle_s: float = Field(default=3.0, ge=0.0)
    #: The trial height: down by ``probe_dz_um`` past it, then up by ``approach_um``, so every Z
    #: move ends going up.
    probe_dz_um: float = Field(default=-5.2)
    approach_um: float = Field(default=1.2, gt=0.0)


class TrialConfig(BaseModel):
    """The trial's steps (``autoacem trial``; DESIGN §3.34).

    The names are those of a site's saved alignments and registers, so a site whose names
    differ sets them in ``configs/local/``.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    #: The TEM UI alignment file the clock starts from. Reloading it also reloads the corrector,
    #: and leaves a coarse state to tune from.
    alignment: str = "300kV-routine"
    #: The FEG registers loaded in TEM (the reload) and for STEM (To-Stem).
    register_tem: str = "300kV-TEM"
    register_stem: str = "300kV-STEM"
    #: The HAADF detector's name and the site's gain for it.
    haadf: str = "HAADF"
    haadf_gain: float = Field(default=33.0068, ge=0.0)
    #: The first look: the lowest LM magnification and the beam for it (2 mm at 40x).
    lm_mag: str = "40"
    lm_beam_m: float = Field(default=2e-3, gt=0.0)
    #: One look in LM: the camera, its exposure, and its width in pixels (the frame's centre is
    #: where Centre-LM brings a pixel).
    look_camera: Literal["Flucam", "BM-Ceta"] = "Flucam"
    look_exposure_s: float = Field(default=0.05, gt=0.0)
    look_px: int = Field(default=1024, ge=2)
    #: A stage move goes in steps of at most this, micrometres, and never more than
    #: ``tem.bounds.max_stage_step_um``.
    max_stage_step_um: float = Field(default=195.0, gt=0.0)
    #: Centre-LM: done when what is left is under this on both axes, in at most this many moves.
    centre_tolerance_um: float = Field(default=0.05, gt=0.0)
    centre_moves: int = Field(default=12, ge=1)
    #: Reset-Start: x and y back to within this of the stage's origin, in at most this many moves;
    #: Z moved back when it is further than ``reset_z_tolerance_um``.
    reset_tolerance_um: float = Field(default=3.0, gt=0.0)
    reset_moves: int = Field(default=8, ge=1)
    reset_z_tolerance_um: float = Field(default=0.05, gt=0.0)
    #: After a flash, how long before the gun panel is read again.
    flash_settle_s: float = Field(default=75.0, ge=0.0)

    #: The four tools the package steps call. Unset, a step that needs one
    #: refuses, having sent nothing.
    stemnav: TrialToolConfig | None = None
    stemfocus: TrialToolConfig | None = None
    zonewalk: TrialToolConfig | None = None
    probetune: TrialToolConfig | None = None
    #: Focus-Pt: how long after unblanking before the probe current is read (read at once, it comes
    #: back far too low), and where near focus starts from by default.
    current_settle_s: float = Field(default=1.0, ge=0.0)
    focus_from: Literal["coarse", "medium", "fine"] = "medium"
    #: Tune-Probe: the D50 good enough to move on; the C1A1 gate's probe width, pixels, outside
    #: which no tune runs; the tableau's exposure for the tune and the one it is set back to.
    goal_pm: float = Field(default=90.0, gt=0.0)
    gate_fwhm_px: tuple[float, float] = (15.0, 25.0)
    tune_exposure_s: float = Field(default=0.5, gt=0.0)
    tableau_exposure_s: float = Field(default=0.7, gt=0.0)
    #: probetune's ``--c1a1-follow``; ``None`` leaves it out.
    tune_c1a1_follow: int | None = Field(default=1, ge=0)
    #: probetune's ``--verify-n``: the Standard checks after the tune.
    tune_verify_n: int = Field(default=1, ge=0)
    #: Tilt-Zone and Look-Here: the probe current zonewalk budgets the dose with (AutoScript
    #: cannot read it), and the budget, e/A^2 on any one place.
    zone_current_pa: float = Field(default=87.5, gt=0.0)
    zone_budget_e_per_a2: float = Field(default=1e9, gt=0.0)
    #: Place-Field: the reference frame's field, and how far back toward the field's centre the
    #: fresh field goes from the look spot, on each axis (40 nm: about 57 nm off the spot, and a
    #: 3 Mx field's half-diagonal is 26 nm; much farther away a bent crystal is off zone).
    place_field_nm: float = Field(default=5560.0, gt=0.0)
    place_back_nm: float = Field(default=40.0, ge=0.0)
    #: The image chain and the height.
    image: TrialImageConfig = TrialImageConfig()
    height: TrialHeightConfig = TrialHeightConfig()

    @field_validator("gate_fwhm_px")
    @classmethod
    def _gate_window(cls, value: tuple[float, float]) -> tuple[float, float]:
        if not 0 < value[0] < value[1]:
            raise ValueError("gate_fwhm_px is (low, high) with 0 < low < high")
        return value


class CetaDiffractionConfig(BaseModel):
    """SAED on the Ceta at a measured low current.

    By default (``refuse``) a pattern goes to the FluCam only, which spares the Ceta the
    direct beam. The FluCam's phosphor has a long afterglow, so a site may choose
    ``low_current`` instead. ``tem acquire`` then measures the current
    with the beam on the screen, refuses above the cap, lifts the screen, opens
    the beam only for each exposure and puts the screen back; changing the camera
    length with the screen out is refused. Set ``low_current`` in configs/local/
    only after checking the limit for the site's own camera.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    mode: Literal["refuse", "low_current"] = "refuse"
    #: The screen current a pattern on the Ceta may be taken at, amperes. A
    #: cautious default: the screen-current read itself may be off, so check it
    #: against a Faraday cup.
    max_screen_current_a: float = Field(default=5e-12, gt=0.0)
    #: How old a reading may be when an exposure starts, seconds. Covers a change
    #: made at the panel, which no adapter sees; a write through AutoACEM voids the
    #: reading at once.
    max_reading_age_s: float = Field(default=60.0, gt=0.0)


class TemBoundsConfig(BaseModel):
    """Per-action caps of the TEM surface, checked before the wire.

    The defaults are small; a site tightens or widens them in configs/local/.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    #: One stage translation per axis, micrometres. A stage move already
    #: started cannot be stopped (AutoScript has no stop), so each one is small.
    max_stage_step_um: float = Field(default=200.0, gt=0.0)
    #: |alpha| and |beta| after a tilt, degrees.
    max_tilt_deg: float = Field(default=15.0, gt=0.0, le=80.0)
    #: One TEM beam-shift (trackball) step, micrometres. The stored LM value
    #: can sit far from zero, so this caps the step, not the value.
    max_beam_shift_step_um: float = Field(default=20.0, gt=0.0)
    #: One image-shift step, micrometres: a measurement control, not an alignment.
    max_image_shift_step_um: float = Field(default=0.5, gt=0.0)
    #: One beam-tilt step, AutoScript's units.
    max_beam_tilt_step: float = Field(default=0.05, gt=0.0)
    #: One condenser-stigmator step, AutoScript's units.
    max_stigmator_step: float = Field(default=0.05, gt=0.0)
    #: One diffraction-shift (``image_tilt``) step, radians. 5 mrad moves the
    #: pattern about 50 FluCam pixels at CL 340 mm: enough to put
    #: the 000 under the beam stop, too little to throw the pattern off the camera.
    max_image_tilt_step: float = Field(default=0.005, gt=0.0)
    #: How far one ``diff-shift --to`` may take the diffraction shift from where it
    #: reads, radians per axis; it goes in steps under ``max_image_tilt_step``.
    #: Three steps.
    max_image_tilt_travel: float = Field(default=0.015, gt=0.0)
    #: One focus step, micrometres (optics.focusing.tem.defocus). In imaging it is
    #: the objective defocus; in diffraction mode, check on your column whether it
    #: drives the diffraction lens.
    max_focus_step_um: float = Field(default=2.0, gt=0.0)
    #: How far one ``focus --to`` may take the defocus from where it reads,
    #: micrometres; it goes in steps under ``max_focus_step_um``. Three
    #: steps.
    max_focus_travel_um: float = Field(default=6.0, gt=0.0)
    #: One aperture 'Adjust' step, micrometres.
    max_aperture_step_um: float = Field(default=50.0, gt=0.0)
    #: One STEM objective-defocus step, nanometres (``stem-focus``; the operator's focus
    #: knob).
    max_stem_focus_step_nm: float = Field(default=20.0, gt=0.0)
    #: How far one ``stem-focus --to`` may take the defocus from where it reads, nm.
    max_stem_focus_travel_nm: float = Field(default=100.0, gt=0.0)
    #: One condenser-stigmator step in STEM, vendor units (``stem-stig``). In STEM it is
    #: the probe's stigmator. Small until the site has measured what a unit does to A1;
    #: not a measured margin.
    max_stem_stigmator_step: float = Field(default=0.002, gt=0.0)


class VncObserverConfig(BaseModel):
    """Where the TEM UI sits in the support PC's UltraVNC viewer grab.

    The defaults fit one 3840x1310 capture. A resized viewer or a changed TEM UI layout turns
    ``ui_visible`` False — "layout unknown", never a reading — until these are
    re-measured.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    #: The viewer window's title starts with the microscope PC's host name.
    #: No default: it is a site fact, set in configs/local/.
    title_prefix: str | None = None
    flucam_box: tuple[int, int, int, int] = (509, 151, 1415, 1057)
    mode_row_y: int = 1062
    modes: dict[str, int] = Field(
        default_factory=lambda: {
            "Natural": 305,
            "Linear": 410,
            "High Contrast": 514,
            "HDR": 617,
            "Manual": 721,
            "High Resolution": 835,
            "FFT": 940,
        }
    )
    #: Overlay pixels in the FluCam view: under this many, the UI is hidden.
    min_overlay_px: int = Field(default=300, ge=0)
    #: Smallest frame (width, height) the layout can be in.
    min_frame_px: tuple[int, int] = (1500, 1100)
    #: Mean |diff| of 113 px thumbnails below which the view is still: a
    #: static scene reads 0.3-0.7 grey levels, a wobbler 1-4.
    settled_diff: float = Field(default=1.2, gt=0.0)
    settle_timeout_s: float = Field(default=15.0, gt=0.0)
    settle_period_s: float = Field(default=0.6, gt=0.0)
    #: Consecutive still differences needed: a wobble sampled twice in the same
    #: phase gives two low differences.
    settle_need: int = Field(default=3, ge=1)


class TiltCompConfig(BaseModel):
    """Tilt compensation (``autoacem tem tilt-comp``): the model's limits."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    #: FluCam-crop pixels per micrometre per unit of nominal magnification:
    #: ~870 px/um at SA 46000 x (nominal 46453).
    px_per_um_per_nominal: float = Field(default=870.0 / 46453.0, gt=0.0)
    #: Refuse predictions beyond this multiple of the calibrated half-range.
    extrapolate: float = Field(default=1.25, ge=1.0)
    #: A fit whose residual rms exceeds this is not used for stage moves.
    max_resid_um: float = Field(default=0.3, gt=0.0)
    #: Leave-one-out error above this names a misread calibration point.
    max_loo_um: float = Field(default=0.5, gt=0.0)
    #: x/y corrections below this are lost in the stage: they are
    #: owed and paid once they add up.
    min_xy_step_um: float = Field(default=0.3, ge=0.0)


class TemSurfaceConfig(BaseModel):
    """The TEM command surface (``autoacem tem``): bounds, the door, the record.

    Every field has a working default for the twin; on a real column,
    ``journal_root``, ``stop_flag`` and ``pid_dir`` point into one folder that the
    E-stop watches and the step log is kept in.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    bounds: TemBoundsConfig = TemBoundsConfig()
    #: SAED on the Ceta: refused unless the site allows a measured low current.
    ceta_diffraction: CetaDiffractionConfig = CetaDiffractionConfig()
    #: Minimum wait before an after-frame, per command, seconds: lens
    #: normalisation blanks the view for a few seconds. The frame itself is
    #: taken only once the view has settled.
    settle_s: dict[str, float] = Field(
        default_factory=lambda: {
            "mag": 6.0,
            "lens-mode": 8.0,
            "tilt": 4.0,
            "tilt-comp": 5.0,
            "aperture": 3.0,
            "projector": 5.0,
            "beamstop": 4.0,
            "camera-length": 4.0,
        }
    )
    default_settle_s: float = Field(default=1.5, ge=0.0)
    #: The step log goes to ``<journal_root>/runs/<date>/log.jsonl``.
    #: ``None``: the current directory.
    journal_root: Path | None = None
    #: The operator's E-stop flag: while this file exists nothing reaches the
    #: column, and a running command exits within ~0.1 s of it appearing.
    stop_flag: Path | None = None
    #: Where a running command registers its PID so the E-stop can kill it
    #: (``<pid_dir>/<pid>`` holding the process start time).
    pid_dir: Path | None = None
    #: The file name of your own E-stop program, as preflight finds it among running
    #: processes. This repository does not ship one.
    estop_marker: str = "estop.py"
    #: Before/after frames: ``vnc`` grabs a VNC viewer's window (Windows only);
    #: ``none`` records no frames (the twin, any other machine).
    observer: Literal["none", "vnc"] = "none"
    vnc: VncObserverConfig = VncObserverConfig()
    tilt_comp: TiltCompConfig = TiltCompConfig()
    #: How a stage move shows on the camera: row i is the picture's (column, row)
    #: motion per +x (i = 0) and +y (i = 1) of the stage. +X moves the picture left
    #: and +Y moves it down, in LM and SA. ``centre-on`` turns a pixel into a stage move with it.
    stage_to_image: tuple[tuple[float, float], tuple[float, float]] = ((-1.0, 0.0), (0.0, 1.0))
    #: The site's machine-readable facts, a JSON file:
    #: preflight compares the column against them. ``None``: those checks skip.
    site_facts: Path | None = None


class SiteConfig(BaseModel):
    model_config = ConfigDict(frozen=True)

    name: str
    backend: BackendConfig
    data: DataConfig = DataConfig()
    survey: SurveyContract | None = None
    #: The corrector's remote-scripting gateway, when the site has one
    #: enabled. Independent of ``backend``: it is a second service on the
    #: microscope PC, not a property of the AutoScript link.
    corrector: CeosRpcConfig | None = None
    #: The microscope PC's GUI MCP, when the site uses it (DESIGN §3.33). ``None``: nothing
    #: in AutoACEM tries to reach it.
    gui: GuiMcpConfig | None = None
    #: The trial's steps (``autoacem trial``).
    trial: TrialConfig = TrialConfig()
    #: Where a session's GPU work runs. ``None`` means no
    #: compute plane here: the routes answer "not configured" and nothing
    #: tries to reach a cluster.
    compute: ComputeConfig | None = None
    #: The console's Claude panel. Defaults find the CLI by itself.
    claude: ClaudeConfig = ClaudeConfig()
    #: The TEM command surface (``autoacem tem``); defaults suit the twin.
    tem: TemSurfaceConfig = TemSurfaceConfig()


def load_config(path: str | Path) -> SiteConfig:
    """Load and validate a site config YAML. Raises ConfigError on any failure."""
    path = Path(path)
    if not path.is_file():
        raise ConfigError(f"config file not found: {path}")
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ConfigError(f"config file is not valid YAML: {path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ConfigError(f"config root must be a mapping: {path}")
    try:
        return SiteConfig.model_validate(raw)
    except ValidationError as exc:
        raise ConfigError(f"config failed schema validation: {path}:\n{exc}") from exc


def create_microscope(config: SiteConfig):
    """Instantiate the Microscope adapter selected by the config."""
    from .instrument.microscope import Microscope  # noqa: F401  (typing aid)

    if config.backend.kind == "twin":
        from .adapters.twin import TwinMicroscope

        return TwinMicroscope(
            config.backend,
            survey_contract=config.survey,
            ceta_diffraction=config.tem.ceta_diffraction,
        )
    if config.backend.kind == "autoscript":
        from .adapters.autoscript import AutoScriptMicroscope

        return AutoScriptMicroscope(config.backend, ceta_diffraction=config.tem.ceta_diffraction)
    if config.backend.kind == "autoscript-hybrid":
        from .adapters.hybrid import HybridTwinMicroscope

        return HybridTwinMicroscope(config.backend)
    raise ConfigError(f"unknown backend kind: {config.backend.kind}")


__all__ = [
    "ABERRATION_DEFAULTS",
    "ACEM_CAMERAS",
    "ACEM_DETECTORS",
    "ANALYTIC_SAMPLES",
    "ATOMIC_SAMPLES",
    "AUTOFOCUS_DEFAULTS",
    "DRIFT_DEFAULTS",
    "AberrationMeasureConfig",
    "AutoScriptBackendConfig",
    "AutofocusConfig",
    "BackendConfig",
    "CameraGeometry",
    "CeosRpcConfig",
    "CetaDiffractionConfig",
    "ComputeConfig",
    "ContaminationSpec",
    "CorrectorPolicyConfig",
    "DataConfig",
    "DetectorGeometry",
    "DriftMeasureConfig",
    "GoldFilmSpec",
    "GuiMcpConfig",
    "GuiNamesConfig",
    "HybridBackendConfig",
    "IlluminationSpread",
    "KindConfig",
    "PhysicalProbeConfig",
    "RingGeometry",
    "SampleKind",
    "SampleSpec",
    "SegmentGeometry",
    "SiteConfig",
    "TMDName",
    "TemBoundsConfig",
    "TemSurfaceConfig",
    "TiltCompConfig",
    "TrialConfig",
    "TrialHeightConfig",
    "TrialImageConfig",
    "TrialToolConfig",
    "TwinBackendConfig",
    "TwinClockConfig",
    "TwinContaminationConfig",
    "TwinNoiseConfig",
    "TwinTemConfig",
    "VncObserverConfig",
    "create_microscope",
    "find_segment",
    "load_config",
]
