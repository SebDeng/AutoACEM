"""iDPC on the twin's MoS2: light atoms as bright as heavy ones, and no bias in vacuum."""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from autoacem.adapters.twin import TwinMicroscope
from autoacem.analysis.dpc import ddpc, dpc_components, idpc
from autoacem.config import ACEM_DETECTORS, DetectorGeometry, RingGeometry, TwinBackendConfig
from autoacem.instrument.types import ScanSettings

_SIZE = 64
_FOV_M = 2e-9
_PIXEL_M = _FOV_M / _SIZE
#: One cycle across the field: the lowest frequency this frame can carry, and
#: the corner below which the 1/|k|^2 integration runs away into a bowl.
_HIGH_PASS = 2.0 * np.pi / _FOV_M
#: Crystal-frame column positions in the twin's un-rotated MoS2 cell, in
#: metres of world coordinate. Mo at the origin, S2 a third of a cell up.
_MO = [(0.0, 0.0), (1.58e-10, 2.73664e-10)]
_S2 = [(0.0, 1.82443e-10), (1.58e-10, 4.56107e-10)]
#: The honeycomb's empty site, (a1 + a2) / 3.
_HOLLOW = (1.58e-10, 0.91221e-10)


def _wave_config(**updates: object) -> TwinBackendConfig:
    values: dict[str, object] = {
        "physics": "wave",
        "sample": "mos2",
        "seed": 42,
        "supercell": (3, 2),
        "rotation_rad": 0.0,
        "vacancy_fraction": 0.0,
        "ht_v": 80e3,
        "aperture_rad": 30e-3,
        "smatrix_interpolation": 2,
        "smatrix_cache_dir": None,
    }
    values.update(updates)
    return TwinBackendConfig(**values)  # type: ignore[arg-type]


#: The twin's DPC reads DF-S, both rings as one quadrant detector, as Velox's
#: "DPC DF" reads the column. Its band is measured,
#: 10.13-51.71 mrad at 140 mm, and straddles the 30 mrad disc edge,
#: so a disc shift moves signal between its quadrants. BF-S lies wholly
#: inside the disc and barely sees a shift. The split between DF-S's rings
#: is a stand-in, and a test of the whole detector does not lean on it.
_RINGS = ("Inner", "Outer")


def _segments(twin: TwinMicroscope, detector: str = "DF-S") -> dict[str, np.ndarray]:
    settings = ScanSettings(size_px=_SIZE, dwell_time_s=10e-6)
    names = [f"{detector}/{ring}{i}" for ring in _RINGS for i in range(1, 5)]
    return {name: twin.render_ideal(settings, detector=name) for name in names}


def _bf_s(detectors=ACEM_DETECTORS) -> DetectorGeometry:
    return next(d for d in detectors if d.name == "BF-S")


def _df_s(detectors=ACEM_DETECTORS) -> DetectorGeometry:
    return next(d for d in detectors if d.name == "DF-S")


@pytest.fixture(scope="module")
def twin() -> TwinMicroscope:
    scope = TwinMicroscope(_wave_config())
    scope.set_defocus(0.0)
    scope.set_field_of_view(_FOV_M)
    return scope


def _at(image: np.ndarray, x_m: float, y_m: float) -> float:
    """The frame value at a world position: the frame spans +/- FOV/2 about 0."""
    axis = (np.arange(_SIZE) + 0.5) * _PIXEL_M - _FOV_M / 2.0
    return float(image[int(np.argmin(np.abs(axis - y_m))), int(np.argmin(np.abs(axis - x_m)))])


def test_a_vacuum_ring_has_no_differential_signal(twin: TwinMicroscope) -> None:
    """The origin pixel's even split, end to end: a blank field must not point."""
    equal = {f"BF-S/Inner{i}": np.full((8, 8), 0.25) for i in range(1, 5)}
    dx, dy = dpc_components(equal, _bf_s(), "Inner")
    assert dx.shape == (8, 8) and dy.shape == (8, 8)
    assert np.abs(dx).max() < 1e-12 and np.abs(dy).max() < 1e-12
    # A ring reading nothing at all is zero, not a division by zero.
    dead = {f"BF-S/Inner{i}": np.zeros((4, 4)) for i in range(1, 5)}
    zero_x, zero_y = dpc_components(dead, _bf_s(), "Inner")
    assert np.array_equal(zero_x, np.zeros((4, 4)))
    assert np.array_equal(zero_y, np.zeros((4, 4)))


def test_a_column_deflects_the_beam_toward_itself(twin: TwinMicroscope) -> None:
    """The dipole: dx flips sign across a column in x, dy across it in y."""
    dx, dy = dpc_components(_segments(twin), _df_s(), _RINGS)
    assert dx.shape == (_SIZE, _SIZE)
    # World (0, 0) is a Mo column, and a 64-pixel frame straddles it between
    # columns 31 and 32 (pixel centres at -0.156 and +0.156 A).
    left, right = float(dx[31, 31]), float(dx[31, 32])
    assert left > 0.0 > right
    # The lattice has a mirror through the Mo column at x = 0, so the two
    # sides are not merely opposite in sign but equal in size.
    assert left == pytest.approx(-right, rel=1e-3)
    assert float(dx[31, 30]) > 0.0 > float(dx[31, 33])
    # Rows run with +y, so row 31 is the pixel below the column and row 32
    # the one above it, and each points back at the metal.
    below, above = float(dy[31, 31]), float(dy[32, 31])
    assert below > 0.0 > above  # y is not a mirror axis, so only the signs
    assert 0.01 < abs(left) < 0.1


def test_idpc_shows_the_light_column_as_brightly_as_the_heavy_one(
    twin: TwinMicroscope,
) -> None:
    """The whole point of iDPC: sulphur is not half a molybdenum here."""
    settings = ScanSettings(size_px=_SIZE, dwell_time_s=10e-6)
    dx, dy = dpc_components(_segments(twin), _df_s(), _RINGS)
    phase = idpc(dx, dy, _PIXEL_M, high_pass_rad_per_m=_HIGH_PASS)
    haadf = twin.render_ideal(settings, detector="HAADF")
    assert phase.shape == (_SIZE, _SIZE) and phase.dtype == np.float64
    # No k = 0 term, stated against the frame's own scale: the integrated
    # phase of an atomic frame is ~1e-12, so a fixed 1e-12 would pass on
    # any image at all. Measured 1.3e-18 of the peak.
    assert abs(float(phase.mean())) < 1e-12 * float(np.abs(phase).max())
    columns = [_at(phase, x, y) for x, y in _MO + _S2]
    # Every column is in the top tenth of the integrated field, and the
    # honeycomb's empty site, a third of the way along the cell diagonal, is
    # a hole: -0.45 of the mean Mo peak. On BF-S, blind to the {100} row
    # (see below), the same site reads +0.46, the phantom column the module
    # docstring warns about.
    assert min(columns) > float(np.percentile(phase, 90))
    mo = float(np.mean([_at(phase, x, y) for x, y in _MO]))
    assert _at(phase, *_HOLLOW) < -0.2 * mo
    s2 = float(np.mean([_at(phase, x, y) for x, y in _S2]))
    haadf_mo = float(np.mean([_at(haadf, x, y) for x, y in _MO]))
    haadf_s2 = float(np.mean([_at(haadf, x, y) for x, y in _S2]))
    # Measured: iDPC 1.26, HAADF 0.552. Z-contrast
    # halves the S2 column; the integrated phase does not.
    assert s2 / mo > 0.9
    assert haadf_s2 / haadf_mo < 0.7


def test_the_lattice_period_survives_the_integration(twin: TwinMicroscope) -> None:
    """The row the detector can see comes back — and which row that is is the detector's.

    A detector inside the bright-field disc reports a spatial frequency ``g``
    only from the part of the disc where one diffracted order overlaps the
    direct beam; where both orders overlap they cancel at zero defocus. So a
    segment reaching to ``k_det`` inside an aperture of radius ``R`` is blind
    below ``g = R - k_det``. Here R = 30 mrad / lambda(80 kV) = 0.719 1/A and
    BF-S reaches 9.81 mrad, 0.235 1/A, so it cannot see anything below
    0.484 1/A: the {100} row of MoS2 at 2.737 A (0.365 1/A) is inside that
    hole and the {110} row at a/2 = 1.580 A is not: BF-S shows no
    {100} spots. DF-S holds the disc edge, sees both and leads with the {100}.
    Neither choice is the integration's doing, which is the point of measuring both here:
    iDPC hands back the periodicity its detector collected, and no other.
    """

    def strongest_row_bins(detector: str) -> int:
        geometry = _bf_s() if detector == "BF-S" else _df_s()
        dx, dy = dpc_components(_segments(twin, detector), geometry, _RINGS)
        phase = idpc(dx, dy, _PIXEL_M, high_pass_rad_per_m=_HIGH_PASS)
        power = np.abs(np.fft.fftshift(np.fft.fft2(phase - phase.mean()))) ** 2
        fy, fx = np.mgrid[0:_SIZE, 0:_SIZE]
        radius = np.hypot(fx - _SIZE // 2, fy - _SIZE // 2).astype(int).ravel()
        profile = np.bincount(radius, power.ravel()) / np.maximum(np.bincount(radius), 1)
        return 3 + int(np.argmax(profile[3 : _SIZE // 2]))

    assert abs(strongest_row_bins("BF-S") - _FOV_M / (0.3160e-9 / 2.0)) <= 1.0
    assert abs(strongest_row_bins("DF-S") - _FOV_M / (0.3160e-9 * np.sqrt(3.0) / 2.0)) <= 1.0


def test_ddpc_puts_the_columns_on_top(twin: TwinMicroscope) -> None:
    dx, dy = dpc_components(_segments(twin), _df_s(), _RINGS)
    charge = ddpc(dx, dy, _PIXEL_M)
    assert charge.shape == (_SIZE, _SIZE)
    # A divergence carries a per-length unit: these values run to 1e9, and
    # the dropped k = 0 bin shows up as a mean 1e-18 of the peak.
    assert abs(float(charge.mean())) < 1e-12 * float(np.abs(charge).max())
    columns = [_at(charge, x, y) for x, y in _MO + _S2]
    assert min(columns) > float(np.percentile(charge, 90))
    assert _at(charge, 4.74e-10, 0.0) < 0.0


#: The detector signals are single precision, and a matrix product may round its rows differently by where
#: they stand: 5e-8 with OpenBLAS's Haswell and Zen kernels, nothing with its AVX-512 ones. The field reaches 0.12.
_RELABEL_ATOL = 1e-6


def test_turning_the_quadrant_numbering_in_config_leaves_the_field_alone() -> None:
    """The azimuth and the sense are the geometry's, so a relabel changes nothing.

    This is the test that says a different quadrant numbering on the column
    is a config edit and not a code change: rotating the ring's azimuth by a
    whole sector renames the segments without moving the metal, and the
    recovered vector field has to be the same one. An implementation with
    45/135/225/315 degrees written into it would rotate the field instead.
    """
    turned = tuple(
        d
        if d.name != "DF-S"
        else DetectorGeometry(
            name="DF-S",
            rings=tuple(
                RingGeometry(
                    name=r.name,
                    inner_rad=r.inner_rad,
                    outer_rad=r.outer_rad,
                    segments=r.segments,
                    azimuth_rad=np.pi / 2,
                )
                for r in d.rings
            ),
        )
        for d in ACEM_DETECTORS
    )
    straight = TwinMicroscope(_wave_config(seed=11))
    rotated = TwinMicroscope(_wave_config(seed=11, detectors=turned))
    for scope in (straight, rotated):
        scope.set_defocus(0.0)
        scope.set_field_of_view(_FOV_M)
    a = dpc_components(_segments(straight), _df_s(), _RINGS)
    b = dpc_components(_segments(rotated), _df_s(turned), _RINGS)
    for one, other in zip(a, b, strict=True):
        assert np.corrcoef(one.ravel(), other.ravel())[0, 1] > 0.9999
        assert np.abs(one - other).max() < _RELABEL_ATOL
    # And the naive reading — the same frames with the UNROTATED centres —
    # is a different field entirely, which is what gives this test its teeth.
    naive = dpc_components(_segments(rotated), _df_s(), _RINGS)
    assert abs(np.corrcoef(a[0].ravel(), naive[0].ravel())[0, 1]) < 0.2


def test_turning_the_numbering_sense_in_config_leaves_the_field_alone() -> None:
    """The other half of the assumption about the segment numbering.

    Two questions are open — where segment 1 starts, and which way the
    numbers run. The test above answers the first; this one answers the
    second. Reversing the sense relabels the sectors (2 and 4 swap) without
    moving the metal, so the recovered field has to be the same one, and the
    naive reading with the unreversed centres is not.
    """
    turned = tuple(
        d
        if d.name != "DF-S"
        else DetectorGeometry(
            name="DF-S",
            rings=tuple(
                RingGeometry(
                    name=r.name,
                    inner_rad=r.inner_rad,
                    outer_rad=r.outer_rad,
                    segments=r.segments,
                    clockwise=True,
                )
                for r in d.rings
            ),
        )
        for d in ACEM_DETECTORS
    )
    straight = TwinMicroscope(_wave_config(seed=11))
    reversed_sense = TwinMicroscope(_wave_config(seed=11, detectors=turned))
    for scope in (straight, reversed_sense):
        scope.set_defocus(0.0)
        scope.set_field_of_view(_FOV_M)
    a = dpc_components(_segments(straight), _df_s(), _RINGS)
    b = dpc_components(_segments(reversed_sense), _df_s(turned), _RINGS)
    for one, other in zip(a, b, strict=True):
        assert np.corrcoef(one.ravel(), other.ravel())[0, 1] > 0.9999
        assert np.abs(one - other).max() < _RELABEL_ATOL
    # Reading the reversed frames with the COUNTER-CLOCKWISE centres mirrors
    # the field about the x axis: dy flips sign, which is exactly the kind of
    # silent error an unmeasured sense would cause on the column.
    naive = dpc_components(_segments(reversed_sense), _df_s(), _RINGS)
    assert np.corrcoef(a[1].ravel(), naive[1].ravel())[0, 1] < -0.9999


def test_dpc_refuses_a_ring_it_cannot_read() -> None:
    frames = {f"BF-S/Inner{i}": np.zeros((4, 4)) for i in range(1, 5)}
    with pytest.raises(ValueError, match="no ring named"):
        dpc_components(frames, _bf_s(), "Middle")
    with pytest.raises(ValueError, match="at least two"):
        dpc_components({"HAADF/Single": np.zeros((4, 4))}, ACEM_DETECTORS[0], "Single")
    with pytest.raises(KeyError, match="BF-S/Inner4"):
        dpc_components({k: v for k, v in frames.items() if "4" not in k}, _bf_s(), "Inner")


# --- The analytic half. Everything above measures the twin, which is
# scale-free: it would read the same if pixel_size_m were angstroms and if
# 2*pi had been left out of the frequencies. These pin the SI contract.


def _gaussian_field(
    n: int, pixel_m: float, sigma_m: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """A periodised Gaussian with its ANALYTIC gradient and Laplacian, in SI.

    Summed over the eight neighbouring images, so the sampled function is
    periodic to rounding; at sigma = 6 pixels it is also band-limited to
    rounding (its transform at Nyquist is e^-178). The spectral derivative
    of these samples is therefore the analytic derivative, which is what
    lets the round trip below be asserted to 1e-10 without ever building the
    k grid the module builds.
    """
    period = n * pixel_m
    axis = (np.arange(n) - n / 2.0) * pixel_m
    y, x = np.meshgrid(axis, axis, indexing="ij")
    phi = np.zeros((n, n))
    grad_x = np.zeros((n, n))
    grad_y = np.zeros((n, n))
    laplacian = np.zeros((n, n))
    for image_y in (-1, 0, 1):
        for image_x in (-1, 0, 1):
            ux = x + image_x * period
            uy = y + image_y * period
            term = np.exp(-(ux**2 + uy**2) / (2.0 * sigma_m**2))
            phi += term
            grad_x += -ux / sigma_m**2 * term
            grad_y += -uy / sigma_m**2 * term
            laplacian += ((ux**2 + uy**2) / sigma_m**4 - 2.0 / sigma_m**2) * term
    return phi, grad_x, grad_y, laplacian


def test_idpc_inverts_an_analytic_gradient_in_si() -> None:
    """grad(phi) in, phi back: the integration is right, and it is right in metres.

    A 0.2 A pixel written as 2e-11 m. Read the same number as angstroms and
    the recovered image is off by 1e10; drop the 2*pi from the angular
    frequencies and it is off by 2*pi. Neither survives 1e-10.
    """
    n, pixel_m = 64, 2e-11
    phi, grad_x, grad_y, _ = _gaussian_field(n, pixel_m, 6.0 * pixel_m)
    recovered = idpc(grad_x, grad_y, pixel_m, high_pass_rad_per_m=0.0)
    reference = phi - phi.mean()
    assert np.abs(recovered - reference).max() < 1e-10 * np.abs(reference).max()


def test_a_zero_corner_integrates_raw_and_warns_about_nothing() -> None:
    """The documented ``high_pass_rad_per_m=0.0`` path, with warnings fatal.

    ``k^2 / (k^2 + k_hp^2)`` is 0/0 at k = 0 when the corner is 0, and numpy
    would evaluate it inside ``np.where`` before the branch chose the other
    value. Guarded, so the path the docstring offers is warning-free.
    """
    n, pixel_m = 32, 2e-11
    phi, grad_x, grad_y, _ = _gaussian_field(n, pixel_m, 4.0 * pixel_m)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        raw = idpc(grad_x, grad_y, pixel_m, high_pass_rad_per_m=0.0)
    reference = phi - phi.mean()
    assert np.abs(raw - reference).max() < 1e-10 * np.abs(reference).max()


def test_the_high_pass_is_the_butterworth_the_docstring_writes() -> None:
    """Not a stand-in for 1.0: the corner shapes the image by the stated formula."""
    n, pixel_m = 64, 2e-11
    phi, grad_x, grad_y, _ = _gaussian_field(n, pixel_m, 6.0 * pixel_m)
    corner = 4.0 * 2.0 * np.pi / (n * pixel_m)  # four cycles across the frame
    ky = 2.0 * np.pi * np.fft.fftfreq(n, d=pixel_m)[:, None]
    kx = 2.0 * np.pi * np.fft.fftfreq(n, d=pixel_m)[None, :]
    k_squared = kx * kx + ky * ky
    shaped = np.real(
        np.fft.ifft2(
            np.fft.fft2(phi) * np.where(k_squared > 0.0, k_squared / (k_squared + corner**2), 0.0)
        )
    )
    got = idpc(grad_x, grad_y, pixel_m, high_pass_rad_per_m=corner)
    assert np.abs(got - shaped).max() < 1e-10 * np.abs(shaped).max()
    # And the filter is doing something, or the assertion above is vacuous.
    unfiltered = phi - phi.mean()
    assert np.abs(shaped - unfiltered).max() > 0.05 * np.abs(unfiltered).max()


def test_a_high_corner_suppresses_a_ramp_by_the_factor_it_promises() -> None:
    """One cycle across the frame, cut by exactly k^2 / (k^2 + k_hp^2)."""
    n, pixel_m = 64, 2e-11
    period = n * pixel_m
    wave = 2.0 * np.pi / period
    x = (np.arange(n) - n / 2.0)[None, :] * pixel_m
    phi = np.cos(wave * x) * np.ones((n, 1))
    grad_x = -wave * np.sin(wave * x) * np.ones((n, 1))
    grad_y = np.zeros((n, n))
    for corner in (0.0, wave, 3.0 * wave):
        got = idpc(grad_x, grad_y, pixel_m, high_pass_rad_per_m=corner)
        expected = wave**2 / (wave**2 + corner**2)
        assert np.abs(got).max() == pytest.approx(expected, rel=1e-12)
        assert np.abs(got - phi * expected).max() < 1e-12


def test_ddpc_is_minus_the_laplacian_in_si() -> None:
    """div(grad(phi)) per metre squared, to 1e-9 — the unit is in the answer."""
    n, pixel_m = 64, 2e-11
    _phi, grad_x, grad_y, laplacian = _gaussian_field(n, pixel_m, 6.0 * pixel_m)
    got = ddpc(grad_x, grad_y, pixel_m)
    assert np.abs(got + laplacian).max() < 1e-9 * np.abs(laplacian).max()
    # 1/sigma^2 with sigma = 1.2 A is 7e19 per metre squared; an angstrom
    # read as a metre would be twenty orders out, and this says so.
    assert np.abs(got).max() > 1e19


def test_a_nyquist_ripple_carries_no_direction_and_no_signal() -> None:
    """The Nyquist row and column are dropped, not silently half-discarded.

    An alternating +/-1 ripple has no sign of travel, so no derivative may
    read a direction out of it. On an even grid that bin is its own negative,
    an operator odd in k puts a non-Hermitian term there, and ``np.real``
    then throws away the imaginary half of it while leaving the rest in the
    image: on the twin's MoS2 frame that was 0.04% of the iDPC peak and 0.24%
    of the dDPC peak standing on a frequency that carried nothing.
    """
    n, pixel_m = 64, 2e-11
    rows = np.arange(n)
    # Nyquist in y, one cycle in x: bins in the Nyquist ROW, whose partners
    # across the origin are other bins, so the pair cannot be Hermitian.
    ripple = ((-1.0) ** rows)[:, None] * np.cos(2.0 * np.pi * rows / n)[None, :]
    blank = np.zeros((n, n))
    assert np.array_equal(idpc(ripple, blank, pixel_m, high_pass_rad_per_m=0.0), blank)
    assert np.array_equal(ddpc(ripple, blank, pixel_m), blank)
    # And the transpose, which is the Nyquist COLUMN, through the y field.
    assert np.array_equal(idpc(blank, ripple.T, pixel_m, high_pass_rad_per_m=0.0), blank)
    assert np.array_equal(ddpc(blank, ripple.T, pixel_m), blank)
    # Riding on a real field it changes nothing there either — to rounding
    # rather than exactly, because it moves every other bin's last bit.
    _phi, grad_x, grad_y, _lap = _gaussian_field(n, pixel_m, 6.0 * pixel_m)
    clean = idpc(grad_x, grad_y, pixel_m, high_pass_rad_per_m=0.0)
    rippled = idpc(grad_x + ripple, grad_y, pixel_m, high_pass_rad_per_m=0.0)
    assert np.abs(rippled - clean).max() < 1e-12 * np.abs(clean).max()
    clean_charge = ddpc(grad_x, grad_y, pixel_m)
    rippled_charge = ddpc(grad_x + ripple, grad_y, pixel_m)
    assert np.abs(rippled_charge - clean_charge).max() < 1e-12 * np.abs(clean_charge).max()


def test_the_analysis_says_what_it_will_not_take() -> None:
    field = np.zeros((8, 8))
    with pytest.raises(ValueError, match="must match"):
        idpc(field, np.zeros((8, 9)), 2e-11, high_pass_rad_per_m=0.0)
    with pytest.raises(ValueError, match="2-D"):
        ddpc(np.zeros(8), np.zeros(8), 2e-11)
    with pytest.raises(ValueError, match="positive number of metres"):
        idpc(field, field, 0.0, high_pass_rad_per_m=0.0)
    with pytest.raises(ValueError, match="positive number of metres"):
        ddpc(field, field, float("nan"))
    with pytest.raises(ValueError, match="non-negative"):
        idpc(field, field, 2e-11, high_pass_rad_per_m=-1.0)
    with pytest.raises(ValueError, match="non-negative"):
        idpc(field, field, 2e-11, high_pass_rad_per_m=float("inf"))
    # One ring is one scan, so one shape; the odd segment out names itself.
    ragged = {f"BF-S/Inner{i}": np.zeros((4, 4)) for i in range(1, 5)}
    ragged["BF-S/Inner3"] = np.zeros((4, 5))
    with pytest.raises(ValueError, match=r"'BF-S/Inner3' is \(4, 5\)"):
        dpc_components(ragged, _bf_s(), "Inner")
