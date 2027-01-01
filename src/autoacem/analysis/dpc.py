"""Differential phase contrast: four quadrants in, a field and its integral out.

Pure numpy, no instrument knowledge, no side effects — these run inside
``Compute`` plan steps like everything else in this package. What they know
about a detector comes from a :class:`~autoacem.config.DetectorGeometry`
argument, which means the quadrant azimuth and the numbering sense are
CONFIG: both belong to one installed detector, and once they are measured the
fix is one edit to ``ACEM_DETECTORS`` and no change here.

The chain is Lazic, Bosch and Lazar (2016): a four-quadrant bright-field
detector measures a proxy for the centre of mass of the diffraction pattern,
which for a thin specimen is proportional to the gradient of the projected
potential; integrating that field recovers the potential (iDPC) and
differentiating it recovers the projected charge (dDPC). Light atoms survive
the integration where Z-contrast loses them, which is the reason to do it.

One warning about the ring these are handed, because the arithmetic below is
right whichever ring it is and the picture is not. A detector inside the
bright-field disc reports a spatial frequency ``g`` only from the part of the
disc where ONE diffracted order overlaps the direct beam: where both orders
overlap, their contributions cancel at zero defocus. A segment reaching out
to ``k_det`` inside an aperture of radius ``R`` (both as angle over
wavelength, 1/length) is therefore blind below::

    g = R - k_det

That rule is portable; the angles it is fed are not. BF-S's outer edge is
9.81 mrad at 140 mm in the detector table, so with the twin's 30 mrad probe
at 80 kV, ``R`` is 0.719 1/Å and the whole of BF-S (0.235 1/Å)
comes out blind below 0.484 1/Å: it misses the {100} row of MoS2 at 2.74 Å
altogether and draws a phantom column on the honeycomb's empty site.
({100} and {110} are the three-index names of {10-10} and {11-20}; DESIGN §3.13
fixes that spelling for the whole repo.) DF-S straddles the disc edge, where one
order always overlaps the direct beam alone, sees that row and puts a hole on
the empty site, so it is the one to integrate. Reach past about 15 mrad inside
the disc — or narrow the aperture — and a bright-field blind spot closes.
Choosing the ring is choosing the experiment; ``tests/test_dpc.py`` measures
both detectors.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from ..config import DetectorGeometry, RingGeometry


def dpc_components(
    frames: Mapping[str, np.ndarray],
    geometry: DetectorGeometry,
    ring: str | Sequence[str],
) -> tuple[np.ndarray, np.ndarray]:
    """The centre-of-mass proxy ``(dx, dy)`` of one segmented ring, or several.

    ``frames`` maps segment names to equal-shaped images — a ``Frame``'s
    counts or a noise-free render, either way. Keys may be the full
    ``BF-S/Inner1`` or the bare ``Inner1``.

    Several rings of one detector read as one: every segment's signal is
    weighted by its own sector centre and the sum is normalised by the total
    over all of them, so ``("Inner", "Outer")`` is BF-S's whole cut disc as one
    quadrant detector. Because each segment brings its own centre, that holds
    whether or not the two rings' quadrants line up.

    Each segment's signal is weighted by the unit vector of its own sector
    centre and the sum is normalised by the ring's total, so the result is
    dimensionless and independent of probe current, dwell and detector gain
    — the three things that differ between the twin and the column. Where
    the ring reads nothing at all (a blanked frame, a dead segment set) the
    components are 0.0 rather than a division by zero.

    That weighted sum is a projection, not a sector average, so the vector's
    DIRECTION does not depend on how finely the ring is cut but its LENGTH
    does: the same deflection through rings of 4, 6, 8 and 12 segments reads
    1.00, 1.17, 1.21 and 1.23. This is deliberate and must stay — dividing
    by the segment count would trade a known scale factor for a filter whose
    shape changes with the cut. A DPC magnitude is comparable across scans of
    ONE ring, never across two rings cut differently.

    The sign convention is the detector's own: ``dx > 0`` means the
    bright-field disc moved toward ``+x`` ON THE DETECTOR, which is what an
    attractive column standing off the probe in ``+x`` does to it. So
    ``(dx, dy)`` points from the probe back at the column and is ``+`` the
    gradient of the projected potential, not its negative — which is why
    :func:`idpc` integrates it into an image with the columns bright.
    """
    rings = (ring,) if isinstance(ring, str) else tuple(ring)
    if not rings:
        raise ValueError(f"{geometry.name}: no ring named; DPC needs at least one")
    return segment_components(frames, [(geometry, name) for name in rings], weighting="unit")


#: How each segment is weighted: ``unit`` by its sector centre's direction
#: alone (the classic quadrant DPC), ``com`` by the centroid of its sector —
#: direction times the sector's own lever arm — which is the first moment a
#: uniformly lit segment contributes, and so the segmented approximation to
#: the centre of mass of the WHOLE pattern.
Weighting = Literal["unit", "com"]


def _sector_lever(ring: RingGeometry) -> float:
    """The centroid distance of one sector of ``ring``, in the ring's angle units.

    A uniformly lit annular sector ``r1..r2`` of width ``w`` has its centroid
    at ``(2/3)(r2^3 - r1^3)/(r2^2 - r1^2)`` from the axis, pulled in by
    ``sin(w/2)/(w/2)`` towards the sector's centre line: 0.900 for a quadrant.
    Rings at different radii then weigh as the first moment says they should —
    a DF segment's electron counts for more deflection than a BF one's.
    """
    r1, r2 = float(ring.inner_rad), float(ring.outer_rad)
    radial = (2.0 / 3.0) * (r2**3 - r1**3) / (r2**2 - r1**2)
    half = ring.sector_width_rad / 2.0
    return radial * math.sin(half) / half


def segment_components(
    frames: Mapping[str, np.ndarray],
    selection: Sequence[tuple[DetectorGeometry, str]],
    *,
    weighting: Weighting = "unit",
) -> tuple[np.ndarray, np.ndarray]:
    """``(dx, dy)`` over any set of cut rings, of one detector or several.

    ``selection`` pairs each ring with its detector. Under ``unit`` weighting
    this is :func:`dpc_components` — dimensionless, and the right thing for
    rings of one detector. Under ``com`` every segment is weighted by
    :func:`_sector_lever` as well, so the result is an ANGLE (the table's
    units) and the rings of BF-S and DF-S add as parts of one pattern: with
    all sixteen Panther segments it is the segmented estimate of the pattern's
    centre of mass (DESIGN §3.22). The declared ring radii enter as weights,
    so a wrong radius is a wrong weight, not only a wrong label.
    """
    if not selection:
        raise ValueError("no ring named; DPC needs at least one")
    images: list[np.ndarray] = []
    centres: list[float] = []
    levers: list[float] = []
    first = ""
    for geometry, name in selection:
        found = geometry.ring(name)
        if found is None:
            raise ValueError(f"{geometry.name}: no ring named {name!r}")
        if found.segments < 2:
            raise ValueError(f"{geometry.name}/{name} has one segment; DPC needs at least two")
        lever = 1.0 if weighting == "unit" else _sector_lever(found)
        for local in found.segment_names():
            full = f"{geometry.name}/{local}"
            image = frames.get(full)
            if image is None and len({g.name for g, _ in selection}) == 1:
                image = frames.get(local)
            if image is None:
                raise KeyError(f"no frame for segment {full!r}")
            image = np.asarray(image, dtype=np.float64)
            if images and image.shape != images[0].shape:
                raise ValueError(
                    f"segment {full!r} is {image.shape} but {first!r} is {images[0].shape}; "
                    "the segments combined must be one raster and one shape"
                )
            if not images:
                first = full
            images.append(image)
            segment = geometry.segment(full)
            if segment is None:  # pragma: no cover — segment_names() built the name
                raise KeyError(f"{full!r} is not a segment of {geometry.name}")
            centres.append(segment.azimuth_centre_rad)
            levers.append(lever)
    stack = np.stack(images, axis=0)
    total = stack.sum(axis=0)
    safe = np.where(total > 0.0, total, 1.0)
    shape = (-1,) + (1,) * (stack.ndim - 1)
    angle = np.asarray(centres, dtype=np.float64).reshape(shape)
    weight = np.asarray(levers, dtype=np.float64).reshape(shape)
    dx = (stack * weight * np.cos(angle)).sum(axis=0) / safe
    dy = (stack * weight * np.sin(angle)).sum(axis=0) / safe
    dark = total <= 0.0
    dx[dark] = 0.0
    dy[dark] = 0.0
    return dx, dy


def _field_pair(dx: np.ndarray, dy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``(dx, dy)`` as two float64 frames of one shape, or a ValueError saying why."""
    field_x = np.asarray(dx, dtype=np.float64)
    field_y = np.asarray(dy, dtype=np.float64)
    if field_x.shape != field_y.shape:
        raise ValueError(f"dx {field_x.shape} and dy {field_y.shape} must match")
    if field_x.ndim != 2:
        raise ValueError(f"dx and dy must be 2-D frames, got {field_x.ndim}-D {field_x.shape}")
    return field_x, field_y


def _angular_frequencies(
    shape: tuple[int, int], pixel_size_m: float
) -> tuple[np.ndarray, np.ndarray]:
    """``(kx, ky)`` in radians per metre for a frame on a square pixel."""
    size = float(pixel_size_m)
    if not math.isfinite(size) or size <= 0.0:
        raise ValueError(f"pixel size must be a positive number of metres, got {pixel_size_m!r}")
    ny, nx = int(shape[0]), int(shape[1])
    ky = 2.0 * np.pi * np.fft.fftfreq(ny, d=size)[:, None]
    kx = 2.0 * np.pi * np.fft.fftfreq(nx, d=size)[None, :]
    return kx, ky


def _without_nyquist(spectrum: np.ndarray) -> np.ndarray:
    """Zero the Nyquist row and column, in place, and hand the spectrum back.

    On an even grid the Nyquist bin is its own negative, so an operator odd
    in ``k`` — every first derivative here — cannot be Hermitian across that
    row and column: an alternating ripple has no sign of travel, and asking
    it which way it points gets a term whose imaginary half ``np.real``
    discards without saying so while the rest stays in the picture. On the
    twin's MoS2 frame the discarded half was 0.4% of the iDPC peak and 2% of
    the dDPC peak, and what it left standing moved the image itself by 0.04%
    and 0.24%. Dropping the whole row and column instead costs a frequency
    that carried nothing and returns an inverse transform that is real.
    """
    ny, nx = spectrum.shape
    if ny % 2 == 0:
        spectrum[ny // 2, :] = 0.0
    if nx % 2 == 0:
        spectrum[:, nx // 2] = 0.0
    return spectrum


def idpc(
    dx: np.ndarray,
    dy: np.ndarray,
    pixel_size_m: float,
    *,
    high_pass_rad_per_m: float,
) -> np.ndarray:
    """The integrated DPC image — Lazic et al. (2016) Fourier integration.

    The measured field is proportional to the gradient of the projected
    potential, so the potential is its line integral, and in Fourier space
    that is one division::

        Phi(k) = (kx DX(k) + ky DY(k)) / (1j |k|^2)

    with ``k`` in radians per metre and ``Phi(0)`` dropped — an integration
    constant nobody measured, which is why the result has zero mean. The
    Nyquist row and column go with it (see :func:`_without_nyquist`), so the
    inverse transform is real rather than nearly real.

    ``1 / |k|^2`` amplifies every low frequency, so scan noise and a slow
    illumination gradient run away into a bowl across the frame. The
    high-pass ``|k|^2 / (|k|^2 + k_hp^2)`` suppresses that, and
    ``high_pass_rad_per_m`` is its corner. It has NO default on purpose:
    the useful value depends on the field of view, and a fixed one would be
    a site constant hiding in a signature. ``2*pi / field_of_view`` — one
    cycle across the frame — is the usual choice; 0.0 turns the
    regularisation off and integrates raw.

    SI throughout: ``pixel_size_m`` in metres, ``high_pass_rad_per_m`` in
    radians per metre, and the result carries the field's own units times a
    metre. ``tests/test_dpc.py`` pins that against an analytic Gaussian.
    """
    field_x, field_y = _field_pair(dx, dy)
    corner = float(high_pass_rad_per_m)
    if not math.isfinite(corner) or corner < 0.0:
        raise ValueError(
            f"high-pass corner must be a finite, non-negative rad/m, got {high_pass_rad_per_m!r}"
        )
    kx, ky = _angular_frequencies(field_x.shape, pixel_size_m)
    k_squared = kx * kx + ky * ky
    numerator = kx * np.fft.fft2(field_x) + ky * np.fft.fft2(field_y)
    nonzero = k_squared > 0.0
    # Both divisions are guarded the same way: k = 0 is the one bin where the
    # integration has nothing to say, and at corner 0.0 the high pass would
    # be 0/0 there. Never evaluated, rather than evaluated and discarded.
    safe = np.where(nonzero, k_squared, 1.0)
    high_pass = np.where(nonzero, k_squared / (safe + corner * corner), 0.0)
    spectrum = np.where(nonzero, numerator / (1j * safe), 0.0) * high_pass
    return np.real(np.fft.ifft2(_without_nyquist(spectrum)))


def ddpc(dx: np.ndarray, dy: np.ndarray, pixel_size_m: float) -> np.ndarray:
    """The differentiated DPC image: minus the divergence of the DPC field.

    ``-(d dx/dx + d dy/dy)``, evaluated in Fourier space on the same
    periodic grid :func:`idpc` integrates on, with the same Nyquist row and
    column dropped (:func:`_without_nyquist`). Up to a constant it is the
    Laplacian of the projected potential and therefore, by Poisson's
    equation, the projected charge density.

    A divergence carries a per-length unit, so the numbers that come back
    scale as ``1 / pixel_size_m`` and run to 1e9 on an atomic-resolution
    frame; read them against the field's own spread, never absolutely. The
    sign is chosen so that an atomic column — where the beam's centre of
    mass converges — is a PEAK and not a pit. Measured on the twin's
    monolayer MoS2 through BF-S/Inner: the four
    columns of a cell read +1.9 to +2.8 standard deviations of the frame,
    and the Mo-Mo bridge site between two columns reads -0.3 of one.
    """
    field_x, field_y = _field_pair(dx, dy)
    kx, ky = _angular_frequencies(field_x.shape, pixel_size_m)
    spectrum = 1j * (kx * np.fft.fft2(field_x) + ky * np.fft.fft2(field_y))
    return -np.real(np.fft.ifft2(_without_nyquist(spectrum)))


# -- orientation: the detector's frame against the scan's ----------------------
#
# ``dpc_components`` answers in the frame the detector table DECLARES: the
# segments' azimuths and numbering sense. The integration needs the field in
# the SCAN's frame, rows and columns. On the twin the two are one frame by
# construction. On a real column the azimuth origin and the sense are unknown
# until somebody measures them, and the angle between them also moves with
# the scan rotation and with whatever the projector does at a camera length —
# so the angle is read off each dataset rather than declared once.


def rotate_dpc(
    dx: np.ndarray, dy: np.ndarray, angle_rad: float, *, flip: bool = False
) -> tuple[np.ndarray, np.ndarray]:
    """The field turned from the declared detector frame into the scan's.

    ``flip`` reverses the declared numbering sense first — ``dy`` changes sign,
    a reflection about the detector's x axis — and then the vector is turned
    counter-clockwise by ``angle_rad``. Every orientation a four-quadrant
    detector can have against a raster is one of these.
    """
    field_x, field_y = _field_pair(dx, dy)
    if flip:
        field_y = -field_y
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    return c * field_x - s * field_y, s * field_x + c * field_y


def _curl_div_blocks(dx: np.ndarray, dy: np.ndarray, blocks: int) -> np.ndarray:
    """``[[<curl,curl>, <curl,div>], [<curl,div>, <div,div>]]``, one per block.

    The reason this is enough: turning a field by ``t`` gives it the curl
    ``cos(t) * curl + sin(t) * div`` of the unturned one, so the curl energy at
    every angle is a quadratic form in ``(cos t, sin t)`` over the sum of these
    matrices, and its smallest eigenvector IS the least-curl angle — no
    search. The frame is cut into ``blocks x blocks`` tiles so the same sums,
    left out one tile at a time, say how far the answer would move on another
    patch of the same specimen (:func:`_jackknife_sigma`).

    Differences are central (``np.gradient``) and read on the frame's
    interior, so a frame that is not periodic does not contribute its own
    edge; each map loses its mean, because a curl or a divergence that is the
    same everywhere is a descan ramp, not structure.
    """
    field_x, field_y = _field_pair(dx, dy)
    if min(field_x.shape) < 2 * blocks + 2:
        raise ValueError(
            f"a {field_x.shape} field is too small to cut into {blocks} x {blocks} tiles "
            "with an interior to take a curl on"
        )
    dfx_dy, dfx_dx = np.gradient(field_x)
    dfy_dy, dfy_dx = np.gradient(field_y)
    curl = (dfy_dx - dfx_dy)[1:-1, 1:-1]
    div = (dfx_dx + dfy_dy)[1:-1, 1:-1]
    curl = curl - curl.mean()
    div = div - div.mean()
    out = []
    for rows in np.array_split(np.arange(curl.shape[0]), blocks):
        for cols in np.array_split(np.arange(curl.shape[1]), blocks):
            c = curl[rows[0] : rows[-1] + 1, cols[0] : cols[-1] + 1]
            d = div[rows[0] : rows[-1] + 1, cols[0] : cols[-1] + 1]
            cross = float(np.vdot(c, d))
            out.append([[float(np.vdot(c, c)), cross], [cross, float(np.vdot(d, d))]])
    return np.asarray(out)


def _least_curl(moments: np.ndarray) -> tuple[float, float]:
    """``(angle in (-pi/2, pi/2], curl ratio)`` of one 2 x 2 moment matrix."""
    values, vectors = np.linalg.eigh(moments)
    if values[1] <= 0.0:
        return 0.0, 1.0
    angle = math.atan2(float(vectors[1, 0]), float(vectors[0, 0]))
    return _half_turn(angle), max(float(values[0]), 0.0) / float(values[1])


def _half_turn(angle: float) -> float:
    """``angle`` folded into ``(-pi/2, pi/2]``: the least-curl angle's own range."""
    folded = math.remainder(angle, math.pi)
    return math.pi / 2.0 if folded == -math.pi / 2.0 else folded


def _jackknife_sigma(
    full: float, leave_one_out: Sequence[float], *, period: float | None = None
) -> float:
    """The leave-one-tile-out standard error of a statistic.

    ``period`` wraps each difference first, for an angle that is only defined
    modulo a half-turn.
    """
    n = len(leave_one_out)
    deltas = np.asarray([v - full for v in leave_one_out], dtype=np.float64)
    if period is not None:
        deltas = np.asarray([math.remainder(d, period) for d in deltas])
    return float(math.sqrt((n - 1) / n * float(np.sum((deltas - deltas.mean()) ** 2))))


def least_curl_angle(dx: np.ndarray, dy: np.ndarray) -> tuple[float, float]:
    """``(angle, curl ratio)``: the turn that leaves the field most nearly curl-free.

    A thin specimen's DPC field is the gradient of its projected potential, and
    a gradient has no curl; turned by the wrong angle it acquires one. The
    angle comes back in ``(-pi/2, pi/2]`` because ``t`` and ``t + pi`` leave the
    same curl — the half-turn is a sign, and :func:`orient_dpc` decides it.

    The ratio is the curl energy left at that angle over the most any angle
    leaves: near 0 for a clean gradient, near 1 for pure noise, which curls
    equally at every angle. It is NOT a confidence: at the same ratio a 256 px
    frame pins the angle ten times better than a 64 px one, because noise
    averages over pixels and the ratio does not count them. The standard error
    :func:`orient_dpc` reports does.
    """
    return _least_curl(_curl_div_blocks(dx, dy, 1).sum(axis=0))


def _curl_ratio_at(moments: np.ndarray, angle_rad: float) -> float:
    """The curl energy one given turn leaves, on the scale of :func:`least_curl_angle`."""
    worst = float(np.linalg.eigvalsh(moments)[1])
    if worst <= 0.0:
        return 1.0
    v = np.array([math.cos(angle_rad), math.sin(angle_rad)])
    return max(float(v @ moments @ v), 0.0) / worst


def _skewness_blocks(image: np.ndarray, blocks: int) -> tuple[float, list[float]]:
    """The image's skewness, and its value with each tile left out."""
    tiles = []
    for rows in np.array_split(np.arange(image.shape[0]), blocks):
        for cols in np.array_split(np.arange(image.shape[1]), blocks):
            tile = image[rows[0] : rows[-1] + 1, cols[0] : cols[-1] + 1].astype(np.float64)
            tiles.append([tile.size, tile.sum(), (tile**2).sum(), (tile**3).sum()])
    sums = np.asarray(tiles)

    def skew(n: float, s1: float, s2: float, s3: float) -> float:
        mean = s1 / n
        variance = s2 / n - mean * mean
        if variance <= 0.0:
            return 0.0
        third = s3 / n - 3.0 * mean * s2 / n + 2.0 * mean**3
        return float(third / variance**1.5)

    total = sums.sum(axis=0)
    return skew(*total), [skew(*(total - row)) for row in sums]


@dataclass(frozen=True)
class DpcOrientation:
    """How the declared detector frame was turned into the scan's, and how sure.

    ``source`` is ``"auto"`` (read off this dataset), ``"manual"`` (the
    caller's angle and sense, taken as given) or ``"declared"`` (auto was
    asked and could not pin the angle, so the detector table's own frame
    stands, unturned). The three ``*_decided`` flags say which parts of an
    auto answer rest on the data rather than on a fallback; a manual answer
    decides all three by fiat.

    The three sigmas are leave-one-tile-out standard errors over a 4 x 4 cut
    of the frame, so each says how far its number would move on another
    patch of the same specimen at the same dose.
    """

    angle_rad: float
    flip: bool
    source: str
    angle_sigma_rad: float
    #: Curl left at the chosen orientation, 0 (a gradient) .. 1 (no structure).
    curl_ratio: float
    #: The same for the best angle of the OTHER numbering sense; None when manual.
    curl_ratio_other_sense: float | None
    #: How many standard errors separate the two senses' curl ratios.
    flip_significance: float | None
    #: Skewness of the iDPC at the chosen orientation: positive when the
    #: potential reads as bright peaks on a darker ground.
    skewness: float
    skewness_sigma: float
    rotation_decided: bool
    flip_decided: bool
    polarity_decided: bool

    def record(self) -> dict[str, Any]:
        """The orientation as plain values, for a run summary and a frame's metadata."""
        return {
            "angle_rad": self.angle_rad,
            "angle_deg": math.degrees(self.angle_rad),
            "angle_sigma_deg": math.degrees(self.angle_sigma_rad),
            "flip": self.flip,
            "source": self.source,
            "curl_ratio": self.curl_ratio,
            "curl_ratio_other_sense": self.curl_ratio_other_sense,
            "flip_significance": self.flip_significance,
            "skewness": self.skewness,
            "skewness_sigma": self.skewness_sigma,
            "rotation_decided": self.rotation_decided,
            "flip_decided": self.flip_decided,
            "polarity_decided": self.polarity_decided,
        }


#: Tiles per side for the leave-one-out errors: sixteen tiles, enough for a
#: standard error to mean something and few enough that each one still holds
#: several unit cells at an atomic-resolution field.
_JACKKNIFE_BLOCKS = 4
#: Two curl ratios closer than this are equal: round-off, not a preference.
_RATIO_TIE = 1e-9


def orient_dpc(
    dx: np.ndarray,
    dy: np.ndarray,
    pixel_size_m: float,
    *,
    high_pass_rad_per_m: float,
    rotation_rad: float | None = None,
    flip: bool | None = None,
    max_angle_sigma_rad: float = math.radians(5.0),
    min_significance: float = 3.0,
) -> tuple[np.ndarray, np.ndarray, DpcOrientation]:
    """The field in the scan's frame, and the orientation that put it there.

    With ``rotation_rad`` given the caller's angle (and ``flip``, default no
    flip) is applied as it stands. Without it the orientation is read off the
    data in three decisions, each of which can fail to decide:

    1. **The angle, modulo a half-turn**, by the least-curl fit. Decided when
       its standard error is under ``max_angle_sigma_rad``; otherwise nothing
       else is attempted and the declared frame stands (``source="declared"``).
       The bar is loose on purpose, because the integration forgives the
       angle: a field turned by an error ``d`` is ``cos(d)`` of the right one
       plus a divergence-free part that :func:`idpc` and :func:`ddpc` both
       project out, so 5 degrees costs the images 0.4 % of their contrast. The
       DPC-x/-y maps are where an angle error shows as itself.
    2. **The numbering sense**: the same fit on the field with ``dy``
       reflected. Decided when the two senses' curl ratios differ by
       ``min_significance`` standard errors; otherwise the DECLARED sense is
       kept at its own best angle. The sense is a discrete error the
       integration does not forgive, and a lattice whose every reflection lies
       along or across one mirror line — a square lattice's first order — is
       curl-free in both senses, so a flip read off one is not a measurement.
       The sense is a property of the detector, not of the run: measure it
       once on a sample without that symmetry and declare it in the table.
    3. **The half-turn**, which flips the images' sign and which no curl can
       see: the branch whose iDPC has POSITIVE skewness is taken, i.e. the
       potential reads as bright columns (or bright particles) on a darker
       ground, decided at ``min_significance`` standard errors. It is a prior
       about the specimen, not a measurement, and it is wrong for a field
       whose potential is mostly high with sparse holes.
    """
    field_x, field_y = _field_pair(dx, dy)
    blocks = _JACKKNIFE_BLOCKS
    per_tile = {
        False: _curl_div_blocks(field_x, field_y, blocks),
        True: _curl_div_blocks(field_x, -field_y, blocks),
    }
    total = {sense: tiles.sum(axis=0) for sense, tiles in per_tile.items()}

    def fit(sense: bool) -> tuple[float, float, float, list[float]]:
        angle, ratio = _least_curl(total[sense])
        out = [_least_curl(total[sense] - tile) for tile in per_tile[sense]]
        sigma = _jackknife_sigma(angle, [a for a, _ in out], period=math.pi)
        return angle, ratio, sigma, [r for _, r in out]

    def oriented_skew(gx: np.ndarray, gy: np.ndarray) -> tuple[float, float]:
        image = idpc(gx, gy, pixel_size_m, high_pass_rad_per_m=high_pass_rad_per_m)
        skew, loo = _skewness_blocks(image, blocks)
        return skew, _jackknife_sigma(skew, loo)

    if rotation_rad is not None:
        sense = bool(flip)
        gx, gy = rotate_dpc(field_x, field_y, rotation_rad, flip=sense)
        skew, skew_sigma = oriented_skew(gx, gy)
        return gx, gy, DpcOrientation(
            angle_rad=float(rotation_rad),
            flip=sense,
            source="manual",
            angle_sigma_rad=0.0,
            curl_ratio=_curl_ratio_at(total[sense], rotation_rad),
            curl_ratio_other_sense=None,
            flip_significance=None,
            skewness=skew,
            skewness_sigma=skew_sigma,
            rotation_decided=True,
            flip_decided=True,
            polarity_decided=True,
        )

    declared = fit(False)
    flipped = fit(True)
    # The two senses' ratios, tile by tile, so the flip is judged by the spread
    # of their DIFFERENCE — the two are read off the same pixels and move
    # together.
    difference = declared[1] - flipped[1]
    difference_loo = [a - b for a, b in zip(declared[3], flipped[3], strict=True)]
    difference_sigma = _jackknife_sigma(difference, difference_loo)
    # Ratios live in [0, 1], so a difference at round-off is a tie — two
    # senses that are BOTH curl-free, the square-lattice case — and not an
    # infinitely significant preference for whichever rounded lower.
    if abs(difference) <= _RATIO_TIE:
        significance = 0.0
    elif difference_sigma == 0.0:
        significance = math.inf
    else:
        significance = abs(difference) / difference_sigma
    flip_decided = significance >= min_significance
    sense = flip_decided and difference > 0.0
    angle, ratio, angle_sigma, _ = flipped if sense else declared
    other_ratio = declared[1] if sense else flipped[1]
    # A ratio of exactly 1 is a field with no preferred angle at all — zero
    # everywhere, or perfectly isotropic — whose every tile agrees on the
    # arbitrary answer and so reports no spread; it decides nothing.
    rotation_decided = ratio < 1.0 and angle_sigma <= max_angle_sigma_rad
    polarity_decided = False
    if not rotation_decided:
        angle, sense, flip_decided = 0.0, False, False
        ratio, other_ratio = declared[1], flipped[1]
    gx, gy = rotate_dpc(field_x, field_y, angle, flip=sense)
    skew, skew_sigma = oriented_skew(gx, gy)
    if rotation_decided:
        polarity_decided = skew_sigma > 0.0 and abs(skew) >= min_significance * skew_sigma
        if polarity_decided and skew < 0.0:
            angle = angle + math.pi if angle <= 0.0 else angle - math.pi
            gx, gy, skew = -gx, -gy, -skew
    return gx, gy, DpcOrientation(
        angle_rad=angle,
        flip=sense,
        source="auto" if rotation_decided else "declared",
        angle_sigma_rad=angle_sigma,
        curl_ratio=ratio,
        curl_ratio_other_sense=other_ratio,
        flip_significance=significance,
        skewness=skew,
        skewness_sigma=skew_sigma,
        rotation_decided=rotation_decided,
        flip_decided=flip_decided,
        polarity_decided=polarity_decided,
    )


# -- the whole reduction: segments in, images out ----------------------------


@dataclass(frozen=True)
class SegmentedDpc:
    """What a segmented acquisition reduces to, every image in the scan's frame.

    ``ring_sums`` holds each cut ring's dark-subtracted total — the virtual
    annular images the same scan paid for (BF-S's outer ring is an ABF-like
    view, DF-S's are ADF). ``ring_signal`` is the DPC rings' mean
    dark-subtracted total. ``beam_signal`` is the same over EVERY segment
    given, and ``signal_to_dark`` is it in units of the dark frames' per-pixel
    spread of that total. It is judged on all the segments, not on the DPC
    rings: a dark-field ring sees under one electron a pixel at an ordinary
    dose. It is a PER-PIXEL signal-to-noise hint, not a beam test: at a
    low dose a lit scan can carry a lattice in its power spectrum and still
    read 0.0 of them, and the dark and lit scans are separate acquisitions whose
    baselines differ by several counts, so no mean comparison between them can
    prove a beam either. ``None`` without a dark frame, and ``None`` when the
    dark frames are all exact zeros (``dark_all_zero``): there is no spread to
    measure against.

    ``baseline_unmeasured`` is the dark frame that failed: all zeros, while
    every lit segment sits on a floor above zero — a baseline the dark scan
    did not see, left in the images by subtracting nothing. A detector with
    no readout floor — the default twin — reads zero darks too, and its pixels
    cannot say so: on the rings of the detector table every segment holds part
    of a 30 mrad disc, so at an ordinary dose no segment has an empty pixel left
    to show the floor is zero. So the floor is the one the source DECLARES where
    it declares one (``declared_floors``; the twin stamps the floor it added on
    every segment frame), and a declared zero is a baseline measured at zero,
    not a missed one. Where nothing is declared — a real column's frames — the
    floor is guessed from the pixels (each segment's 1st percentile), and the
    guess errs on the real detector's side, where every segment has a floor.
    """

    rings: tuple[str, ...]
    idpc: np.ndarray
    ddpc: np.ndarray
    dpc_x: np.ndarray
    dpc_y: np.ndarray
    ring_sums: dict[str, np.ndarray]
    orientation: DpcOrientation
    dark_levels: dict[str, float] | None
    ring_signal: float
    beam_signal: float
    signal_to_dark: float | None
    dark_all_zero: bool = False
    baseline_unmeasured: bool = False


#: The ring spec that reads every cut ring of every detector given, as one
#: centre-of-mass estimate: all sixteen Panther segments.
ALL_RINGS = "All"


def ring_selection(
    geometries: Sequence[DetectorGeometry], spec: str
) -> tuple[tuple[DetectorGeometry, str], ...]:
    """What a ring spec names, as (detector, ring) pairs.

    ``"All"`` → every cut ring of every detector; ``"BF-S"`` → every cut ring
    of BF-S; ``"BF-S/Outer"`` → that one ring.
    """
    if spec == ALL_RINGS:
        pairs = tuple(
            (geometry, ring.name)
            for geometry in geometries
            for ring in geometry.rings
            if ring.segments >= 2
        )
        if not pairs:
            raise ValueError("no detector in the table has a ring cut into segments")
        return pairs
    detector, _, ring = spec.partition("/")
    geometry = next((g for g in geometries if g.name == detector), None)
    if geometry is None:
        raise ValueError(
            f"no detector named {detector!r} in the table; have {[g.name for g in geometries]}"
        )
    if ring:
        return ((geometry, ring),)
    cut = tuple((geometry, r.name) for r in geometry.rings if r.segments >= 2)
    if not cut:
        raise ValueError(f"{detector} has no ring cut into segments; DPC needs one")
    return cut


def _segment_frame(frames: Mapping[str, np.ndarray], full: str) -> np.ndarray | None:
    image = frames.get(full)
    return None if image is None else np.asarray(image, dtype=np.float64)


def dpc_from_segments(
    lit: Mapping[str, np.ndarray],
    geometries: Sequence[DetectorGeometry],
    rings: str,
    pixel_size_m: float,
    *,
    high_pass_rad_per_m: float,
    dark: Mapping[str, np.ndarray] | None = None,
    rotation_rad: float | None = None,
    flip: bool | None = None,
    weighting: Weighting | None = None,
    declared_floors: Mapping[str, float] | None = None,
) -> SegmentedDpc:
    """Segments in, iDPC out: dark subtraction, the field, its orientation, the images.

    ``lit`` and ``dark`` map full segment names (``"BF-S/Inner1"``) to frames;
    the dark frames may be a smaller scan, because only each one's MEAN is
    used — an electronic baseline, which on a real detector is a different
    level on every segment. Subtracting it matters more than it looks:
    ``dpc_components`` divides by the ring's total, and a baseline in that total
    both shrinks the field and makes its size depend on the local intensity.
    ``rings`` is a :func:`ring_selection` spec; ``weighting`` defaults to
    ``com`` for ``"All"``, where rings of two detectors must add as one pattern,
    and to ``unit`` otherwise. ``declared_floors`` maps segment names to the
    readout floor, in counts, that the frames' source says it added; it decides
    only ``baseline_unmeasured`` (:class:`SegmentedDpc`), and a segment it
    leaves out has its floor guessed from its pixels.

    Pure: nothing here knows an instrument, and the same call reprocesses a
    stored acquisition with another ring, corner or orientation.
    """
    levels: dict[str, float] | None = None
    if dark is not None:
        levels = {
            name: float(np.asarray(frame, dtype=np.float64).mean()) for name, frame in dark.items()
        }
    corrected: dict[str, np.ndarray] = {}
    for name, frame in lit.items():
        image = np.asarray(frame, dtype=np.float64)
        corrected[name] = image - levels[name] if levels and name in levels else image

    selection = ring_selection(geometries, rings)
    if weighting is None:
        weighting = "com" if rings == ALL_RINGS else "unit"
    dx, dy = segment_components(corrected, selection, weighting=weighting)
    gx, gy, orientation = orient_dpc(
        dx,
        dy,
        pixel_size_m,
        high_pass_rad_per_m=high_pass_rad_per_m,
        rotation_rad=rotation_rad,
        flip=flip,
    )

    sums: dict[str, np.ndarray] = {}
    for table in geometries:
        for ring in table.rings:
            if ring.segments < 2:
                continue
            names = [f"{table.name}/{local}" for local in ring.segment_names()]
            images = [corrected.get(name) for name in names]
            if all(image is not None for image in images):
                sums[f"{table.name}/{ring.name}"] = np.sum(images, axis=0)
    dpc_names = [
        f"{geometry.name}/{local}"
        for geometry, ring_name in selection
        for local in (geometry.ring(ring_name).segment_names())  # type: ignore[union-attr]
    ]
    ring_signal = float(np.sum([corrected[name] for name in dpc_names], axis=0).mean())
    beam_signal = float(np.sum(list(corrected.values()), axis=0).mean())
    signal_to_dark: float | None = None
    dark_all_zero = dark is not None and not any(
        np.any(np.asarray(frame)) for frame in dark.values()
    )
    # Zeros subtracted are nothing subtracted: the numbers above are the same
    # either way, and only the record says whether a baseline was measured.
    # A declared floor is knowledge; a 1st percentile is a guess at one.
    floors = declared_floors or {}
    baseline_unmeasured = dark_all_zero and all(
        floors[name] > 0.0
        if name in floors
        else float(np.percentile(np.asarray(frame, dtype=np.float64), 1.0)) > 0.0
        for name, frame in lit.items()
    )
    if dark is not None and not dark_all_zero:
        dark_frames = [_segment_frame(dark, name) for name in corrected]
        if all(frame is not None for frame in dark_frames):
            spread = float(np.sum(dark_frames, axis=0).std())
            if spread > 0.0:
                signal_to_dark = beam_signal / spread
    return SegmentedDpc(
        rings=tuple(f"{geometry.name}/{name}" for geometry, name in selection),
        idpc=idpc(gx, gy, pixel_size_m, high_pass_rad_per_m=high_pass_rad_per_m),
        ddpc=ddpc(gx, gy, pixel_size_m),
        dpc_x=gx,
        dpc_y=gy,
        ring_sums=sums,
        orientation=orientation,
        dark_levels=levels,
        ring_signal=ring_signal,
        beam_signal=beam_signal,
        signal_to_dark=signal_to_dark,
        dark_all_zero=dark_all_zero,
        baseline_unmeasured=baseline_unmeasured,
    )


__all__ = [
    "ALL_RINGS",
    "DpcOrientation",
    "SegmentedDpc",
    "Weighting",
    "ddpc",
    "dpc_components",
    "dpc_from_segments",
    "idpc",
    "least_curl_angle",
    "orient_dpc",
    "ring_selection",
    "rotate_dpc",
    "segment_components",
]
