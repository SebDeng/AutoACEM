"""The ``idpc`` workflow: dark subtraction, an orientation read off the data, a beam that is on.

Two halves. The analysis half is synthetic and exact: a potential whose
gradient is known, turned into a detector frame by a known angle and sense,
must come back turned out of it. The workflow half is the wave twin end to
end, including a detector table the twin renders with an azimuth and a sense
the recipe was never told about, as on a real column.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from autoacem.adapters.twin import TwinMicroscope
from autoacem.analysis.dpc import (
    dpc_components,
    dpc_from_segments,
    least_curl_angle,
    orient_dpc,
    rotate_dpc,
)
from autoacem.config import (
    ACEM_DETECTORS,
    DetectorGeometry,
    TwinBackendConfig,
    TwinNoiseConfig,
)
from autoacem.data.panther import (
    LOW_SIGNAL_TO_DARK,
    declared_floors,
    rebuild_idpc,
    reduction_warnings,
)
from autoacem.errors import RecipeError
from autoacem.events import EventBus
from autoacem.instrument.types import Frame, ScanSettings
from autoacem.recipes import RECIPES, Engine, Idpc
from autoacem.session import Session

_SEGMENTS = [
    f"{d}/{r}{i}" for d in ("BF-S", "DF-S") for r in ("Inner", "Outer") for i in range(1, 5)
]


def _bf_s() -> DetectorGeometry:
    return next(d for d in ACEM_DETECTORS if d.name == "BF-S")


# -- synthetic: a potential, its gradient, and a detector that is turned ------


def _potential(size: int = 96, seed: int = 3) -> np.ndarray:
    """Gaussian blobs at random sites: no mirror line for a flip to hide behind."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:size, 0:size].astype(np.float64)
    out = np.zeros((size, size))
    for cy, cx, weight in zip(
        rng.uniform(8, size - 8, 40), rng.uniform(8, size - 8, 40), rng.uniform(0.5, 1.5, 40),
        strict=True,
    ):
        out += weight * np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2 * 2.5**2))
    return out


def _in_detector_frame(
    gx: np.ndarray, gy: np.ndarray, angle: float, flip: bool
) -> tuple[np.ndarray, np.ndarray]:
    """The inverse of ``rotate_dpc``: what a detector turned by ``angle`` reports."""
    hx, hy = rotate_dpc(gx, gy, -angle)
    return (hx, -hy) if flip else (hx, hy)


def _gradient(potential: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    gy, gx = np.gradient(potential)
    return gx, gy


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.corrcoef(a.ravel(), b.ravel())[0, 1])


@pytest.mark.parametrize(
    ("angle_deg", "flip"), [(0.0, False), (37.0, False), (-120.0, True), (170.0, True)]
)
def test_orientation_is_recovered_angle_sense_and_sign(angle_deg: float, flip: bool) -> None:
    potential = _potential()
    angle = math.radians(angle_deg)
    dx, dy = _in_detector_frame(*_gradient(potential), angle, flip)
    gx, gy, found = orient_dpc(dx, dy, 1e-10, high_pass_rad_per_m=0.0)
    assert found.source == "auto"
    assert found.rotation_decided and found.flip_decided and found.polarity_decided
    assert found.flip is flip
    assert abs(math.remainder(found.angle_rad - angle, 2 * math.pi)) < math.radians(1.0)
    assert found.angle_sigma_rad < math.radians(1.0)
    # The half-turn was taken so the potential reads as bright peaks.
    assert found.skewness > 0.0
    true_gx, true_gy = _gradient(potential)
    assert _corr(gx, true_gx) > 0.99 and _corr(gy, true_gy) > 0.99


def test_least_curl_angle_is_modulo_a_half_turn() -> None:
    gx, gy = _gradient(_potential())
    turned = _in_detector_frame(gx, gy, math.radians(150.0), False)
    angle, ratio = least_curl_angle(*turned)
    assert angle == pytest.approx(math.radians(-30.0), abs=math.radians(1.0))
    assert ratio < 0.05


def test_a_field_with_no_structure_keeps_the_declared_frame() -> None:
    rng = np.random.default_rng(0)
    dx, dy = rng.normal(size=(2, 96, 96))
    gx, gy, found = orient_dpc(dx, dy, 1e-10, high_pass_rad_per_m=0.0)
    assert found.source == "declared"
    assert not (found.rotation_decided or found.flip_decided or found.polarity_decided)
    assert (found.angle_rad, found.flip) == (0.0, False)
    assert np.array_equal(gx, dx) and np.array_equal(gy, dy)


def test_a_first_order_square_lattice_cannot_tell_the_sense() -> None:
    """The documented limit: both senses of cos x + cos y are gradients."""
    y, x = np.mgrid[0:96, 0:96] * (2 * math.pi / 12.0)
    potential = np.cos(x) + np.cos(y)
    dx, dy = _in_detector_frame(*_gradient(potential), 0.0, True)
    _, _, found = orient_dpc(dx, dy, 1e-10, high_pass_rad_per_m=0.0)
    assert found.rotation_decided
    assert not found.flip_decided
    assert found.flip is False  # the declared sense stands; the record says it was not read


def test_manual_orientation_is_applied_as_given() -> None:
    gx, gy = _gradient(_potential())
    dx, dy = _in_detector_frame(gx, gy, math.radians(25.0), True)
    out_x, out_y, found = orient_dpc(
        dx, dy, 1e-10, high_pass_rad_per_m=0.0, rotation_rad=math.radians(25.0), flip=True
    )
    assert found.source == "manual" and found.flip is True
    assert found.curl_ratio < 0.05
    assert np.allclose(out_x, gx) and np.allclose(out_y, gy)


def test_two_rings_read_as_one_detector() -> None:
    """Each segment brings its own centre, so the combination is exact."""
    rng = np.random.default_rng(1)
    frames = {name: rng.uniform(1.0, 2.0, size=(8, 8)) for name in _bf_s().segment_names()}
    both = dpc_components(frames, _bf_s(), ("Inner", "Outer"))
    inner = dpc_components(frames, _bf_s(), "Inner")
    outer = dpc_components(frames, _bf_s(), "Outer")
    total_in = sum(frames[f"BF-S/Inner{i}"] for i in range(1, 5))
    total_out = sum(frames[f"BF-S/Outer{i}"] for i in range(1, 5))
    for k in range(2):
        weighted = (inner[k] * total_in + outer[k] * total_out) / (total_in + total_out)
        assert np.allclose(both[k], weighted)
    assert np.array_equal(dpc_components(frames, _bf_s(), ("Inner",))[0], inner[0])


def test_dark_levels_come_out_before_the_division() -> None:
    """A per-segment baseline left in shrinks the field; subtracted, it is gone."""
    potential = _potential(64)
    gx, gy = _gradient(potential)
    # Four quadrants that read a disc displaced by (gx, gy): 1 + g . n.
    bf = _bf_s()
    lit, clean, dark = {}, {}, {}
    rng = np.random.default_rng(2)
    for name in bf.segment_names():
        segment = bf.segment(name)
        assert segment is not None
        c = segment.azimuth_centre_rad
        signal = 100.0 * (1.0 + 0.3 * (gx * math.cos(c) + gy * math.sin(c)))
        level = 5500.0 + 100.0 * rng.uniform()
        clean[name] = signal
        lit[name] = signal + level
        dark[name] = level + rng.normal(0.0, 5.0, size=(16, 16))
    reference = dpc_from_segments(clean, ACEM_DETECTORS, "BF-S", 1e-10, high_pass_rad_per_m=0.0)
    corrected = dpc_from_segments(
        lit, ACEM_DETECTORS, "BF-S", 1e-10, high_pass_rad_per_m=0.0, dark=dark
    )
    raw = dpc_from_segments(lit, ACEM_DETECTORS, "BF-S", 1e-10, high_pass_rad_per_m=0.0)
    # To within what a 16 x 16 dark frame's mean knows about each level.
    assert np.allclose(corrected.idpc, reference.idpc, atol=1e-2 * np.abs(reference.idpc).max())
    # Left in, the baseline divides the field by ~57: the same picture, a tiny number.
    assert np.abs(raw.idpc).max() < 0.05 * np.abs(reference.idpc).max()
    assert corrected.dark_levels is not None and set(corrected.dark_levels) == set(dark)
    # 800 counts over eight segments against sqrt(8) * 5 of dark spread: ~57.
    assert corrected.signal_to_dark == pytest.approx(800.0 / (math.sqrt(8) * 5.0), rel=0.1)
    assert set(corrected.ring_sums) == {"BF-S/Inner", "BF-S/Outer"}


def test_zeros_lit_and_dark_read_as_no_beam() -> None:
    """Exact zeros both ways is no signal, not 0/0 waved through."""
    zeros = {name: np.zeros((16, 16)) for name in _bf_s().segment_names()}
    reduced = dpc_from_segments(
        zeros, ACEM_DETECTORS, "BF-S", 1e-10, high_pass_rad_per_m=0.0, dark=zeros
    )
    assert reduced.signal_to_dark is None and reduced.beam_signal == 0.0
    assert reduced.dark_all_zero and not reduced.baseline_unmeasured
    assert reduced.orientation.source == "declared"


def test_a_zero_dark_under_a_baseline_is_a_baseline_nobody_measured() -> None:
    """A blanked dark scan reads 0 and the lit segments ~5 500: a readout baseline.

    It used to pass as "any signal is unambiguous" — an infinite ratio made
    of the baseline itself. Now there is no ratio, and a warning says why.
    """
    rng = np.random.default_rng(5)
    names = _bf_s().segment_names()
    lit = {name: 5500.0 + rng.normal(0.0, 55.0, size=(32, 32)) for name in names}
    zeros = {name: np.zeros((8, 8)) for name in names}
    reduced = dpc_from_segments(
        lit, ACEM_DETECTORS, "BF-S", 1e-10, high_pass_rad_per_m=0.0, dark=zeros
    )
    assert reduced.signal_to_dark is None and reduced.dark_all_zero
    assert reduced.baseline_unmeasured
    warnings = reduction_warnings(reduced, "panther-segments-x")
    assert len(warnings) == 1 and "baseline was not measured" in warnings[0]
    assert "panther-segments-x" in warnings[0]


def test_a_declared_floor_replaces_the_guess_from_the_pixels() -> None:
    """Where the source says what floor it added, the flag reads that, not a percentile."""
    rng = np.random.default_rng(5)
    names = _bf_s().segment_names()
    lit = {name: 5500.0 + rng.normal(0.0, 55.0, size=(32, 32)) for name in names}
    zeros = {name: np.zeros((8, 8)) for name in names}

    def flagged(floors: dict[str, float] | None) -> bool:
        return dpc_from_segments(
            lit,
            ACEM_DETECTORS,
            "BF-S",
            1e-10,
            high_pass_rad_per_m=0.0,
            dark=zeros,
            declared_floors=floors,
        ).baseline_unmeasured

    assert flagged(None)  # nothing declared: the column's frames, guessed as before
    assert not flagged(dict.fromkeys(names, 0.0))  # no floor added: zeros ARE the baseline
    assert flagged(dict.fromkeys(names, 5500.0))  # a floor added, and the dark missed it
    # A segment left out is guessed from its pixels, and these sit on 5 500.
    assert flagged(dict.fromkeys(names[:4], 5500.0))


def test_a_weak_signal_is_a_warning_with_its_number() -> None:
    names = _bf_s().segment_names()
    rng = np.random.default_rng(6)
    dark = {name: 5500.0 + rng.normal(0.0, 35.0, size=(32, 32)) for name in names}
    # One count a segment over a 35-count readout: eight counts against ~99.
    lit = {name: 5501.0 + rng.normal(0.0, 35.0, size=(64, 64)) for name in names}
    reduced = dpc_from_segments(
        lit, ACEM_DETECTORS, "BF-S", 1e-10, high_pass_rad_per_m=0.0, dark=dark
    )
    assert reduced.signal_to_dark is not None and reduced.signal_to_dark < LOW_SIGNAL_TO_DARK
    assert not reduced.baseline_unmeasured
    (warning,) = reduction_warnings(reduced)
    assert warning.startswith("Low signal:") and f"{reduced.signal_to_dark:.1f}" in warning


# -- the twin: per-segment dark levels ----------------------------------------


def _wave(**updates: object) -> TwinBackendConfig:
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


def _column_darks() -> dict[str, float]:
    """An invented dark level per segment: a few thousand counts, each one different."""
    return {
        f"{detector}/{ring}{i}": base + 120.0 * i
        for detector, ring, base in (
            ("BF-S", "Inner", 5000.0),
            ("BF-S", "Outer", 5400.0),
            ("DF-S", "Inner", 5200.0),
            ("DF-S", "Outer", 5600.0),
        )
        for i in range(1, 5)
    }


def test_the_twin_adds_each_segments_own_dark_level() -> None:
    darks = {"BF-S/Inner1": 5000.0, "DF-S/Outer4": 3000.0}
    twin = TwinMicroscope(_wave(noise=TwinNoiseConfig(segment_dark_counts=darks)))
    twin.set_field_of_view(2e-9)
    settings = ScanSettings(size_px=16, dwell_time_s=1e-6)
    names = ["BF-S/Inner1", "BF-S/Inner2", "DF-S/Outer4"]
    twin.blank_beam()
    blanked = {f.metadata.detector: f.data for f in twin.acquire_stem_frames(settings, names)}
    # A blanked twin reads its one-count baseline, plus the channel's own level.
    assert blanked["BF-S/Inner1"].mean() == pytest.approx(5001.0, abs=1.0)
    assert blanked["DF-S/Outer4"].mean() == pytest.approx(3001.0, abs=1.0)
    assert blanked["BF-S/Inner2"].mean() == pytest.approx(1.0, abs=1.0)
    twin.unblank_beam()
    plain = TwinMicroscope(_wave())
    plain.set_field_of_view(2e-9)
    offset = TwinMicroscope(_wave(noise=TwinNoiseConfig(segment_dark_counts=darks)))
    offset.set_field_of_view(2e-9)
    a = {f.metadata.detector: f.data for f in plain.acquire_stem_frames(settings, names)}
    b = {f.metadata.detector: f.data for f in offset.acquire_stem_frames(settings, names)}
    # The level is added after the draw, so the lit frames differ by exactly it.
    assert np.array_equal(b["BF-S/Inner1"].astype(int) - a["BF-S/Inner1"], np.full((16, 16), 5000))
    assert np.array_equal(b["BF-S/Inner2"], a["BF-S/Inner2"])


def test_a_segment_frame_declares_the_floor_the_twin_added() -> None:
    """The shared offset plus the segment's own dark level, on lit and blanked frames."""
    noise = TwinNoiseConfig(
        segment_dark_counts={"BF-S/Inner1": 5000.0}, detector_offset_counts=12.0
    )
    twin = TwinMicroscope(_wave(noise=noise))
    twin.set_field_of_view(2e-9)
    settings = ScanSettings(size_px=16, dwell_time_s=1e-6)
    names = ["BF-S/Inner1", "BF-S/Inner2", "HAADF"]
    twin.blank_beam()
    blanked = twin.acquire_stem_frames(settings, names)
    twin.unblank_beam()
    lit = twin.acquire_stem_frames(settings, names)
    for frames in (blanked, lit):
        # A whole detector is not a segment and declares nothing.
        assert declared_floors(names, frames) == {"BF-S/Inner1": 5012.0, "BF-S/Inner2": 12.0}
    # The declaration is what a blanked segment reads: no electrons, only the floor.
    for frame in blanked[:2]:
        assert np.all(frame.data == frame.metadata.extra["segment"]["readout_floor_counts"])
    plain = TwinMicroscope(_wave())
    plain.set_field_of_view(2e-9)
    frames = plain.acquire_stem_frames(settings, names)
    assert declared_floors(names, frames) == {"BF-S/Inner1": 0.0, "BF-S/Inner2": 0.0}


def test_an_empty_dark_table_changes_nothing() -> None:
    settings = ScanSettings(size_px=16, dwell_time_s=1e-6)
    a = TwinMicroscope(_wave())
    b = TwinMicroscope(_wave(noise=TwinNoiseConfig(segment_dark_counts={})))
    for twin in (a, b):
        twin.set_field_of_view(2e-9)
    assert TwinNoiseConfig().is_off
    assert not TwinNoiseConfig(segment_dark_counts={"HAADF": 1.0}).is_off
    fa = a.acquire_stem_frames(settings, ["BF-S/Outer2", "HAADF"])
    fb = b.acquire_stem_frames(settings, ["BF-S/Outer2", "HAADF"])
    for x, y in zip(fa, fb, strict=True):
        assert np.array_equal(x.data, y.data)


# -- the workflow on the wave twin --------------------------------------------


def _run(
    tmp_path: Path, config: TwinBackendConfig, params: dict | None = None, *, blanked: bool = False
):
    twin = TwinMicroscope(config)
    twin.set_field_of_view(3e-9)
    twin.set_defocus(0.0)
    if blanked:
        twin.blank_beam()
    session = Session.scratch(tmp_path / "outputs")
    engine = Engine(twin, session.datastore, EventBus())
    run_params = {"size_px": 96, "dwell_time_s": 4e-6, "dark_size_px": 32}
    run_params.update(params or {})
    return twin, session, engine.run(Idpc(), run_params)


def test_the_workflow_is_registered() -> None:
    assert RECIPES["idpc"] is Idpc
    assert Idpc.optical_mode.value == "stem"


def test_idpc_on_the_twin_stores_segments_dark_and_images(tmp_path: Path) -> None:
    twin, session, result = _run(tmp_path, _wave(), blanked=True)
    assert result.succeeded
    segments_key, dark_key, idpc_key = result.data_keys
    assert (segments_key, dark_key, idpc_key) == (
        result.summary["segments_key"],
        result.summary["dark_key"],
        result.summary["idpc_key"],
    )
    segments = session.datastore.read_frames(segments_key)
    assert [f.metadata.detector for f in segments] == _SEGMENTS
    # Found blanked: opened for the lit scan, blanked again after it.
    assert not any(f.metadata.is_beam_blanked for f in segments)
    assert all(f.metadata.is_beam_blanked for f in session.datastore.read_frames(dark_key))
    assert twin.is_beam_blanked()
    assert result.summary["beam_was_blanked"] is True

    derived = session.datastore.read_frames(idpc_key)
    assert [f.metadata.detector for f in derived] == [
        "iDPC DF-S",
        "dDPC DF-S",
        "DPC-x DF-S",
        "DPC-y DF-S",
        "BF-S/Inner sum",
        "BF-S/Outer sum",
        "DF-S/Inner sum",
        "DF-S/Outer sum",
    ]
    assert all(f.data.dtype == np.float32 and f.data.shape == (96, 96) for f in derived)
    extra = derived[0].metadata.extra
    assert extra["derived"] == "idpc" and extra["rings"] == ["DF-S/Inner", "DF-S/Outer"]
    assert "segment" not in extra

    orientation = result.summary["orientation"]
    assert orientation["source"] == "auto" and orientation["flip"] is False
    assert orientation["polarity_decided"] and orientation["flip_decided"]
    assert abs(orientation["angle_deg"]) < max(3 * orientation["angle_sigma_deg"], 1.0)
    # The default twin has no readout noise, so its dark frames are exact zeros:
    # no spread to hold a signal against, so no ratio. Nor a warning: every
    # segment frame declares the floor the twin added, zero, so zero darks are
    # a baseline measured at zero. The pixels alone could not say so — on the
    # measured rings every segment holds part of the 30 mrad disc, and at this
    # dose even a BF-S/Inner quadrant (0.7 % of the beam) has no empty pixel
    # (test_a_declared_floor_decides_what_the_twins_pixels_cannot).
    assert result.summary["signal_to_dark"] is None and result.summary["beam_signal"] > 0.0
    assert set(result.summary["dark_levels"].values()) == {0.0}
    assert result.summary["baseline_unmeasured"] is False
    assert result.summary["warnings"] == []
    session.close()


def test_a_declared_floor_decides_what_the_twins_pixels_cannot(tmp_path: Path) -> None:
    """Zero darks under a noise-free twin's segments: guessed a missed floor, declared none."""
    _, session, result = _run(tmp_path, _wave())
    frames = session.datastore.read_frames(result.summary["segments_key"])
    names = [f.metadata.detector for f in frames]
    lit = {name: f.data for name, f in zip(names, frames, strict=True)}
    zeros = {name: np.zeros((8, 8)) for name in names}
    floors = declared_floors(names, frames)
    assert floors == dict.fromkeys(names, 0.0)  # and it survived the store

    def reduce(floors: dict[str, float] | None):
        return dpc_from_segments(
            lit,
            ACEM_DETECTORS,
            "DF-S",
            1e-10,
            high_pass_rad_per_m=0.0,
            dark=zeros,
            declared_floors=floors,
        )

    # Every segment lit: from the pixels this is the column's missed baseline.
    assert reduce(None).baseline_unmeasured
    assert not reduce(floors).baseline_unmeasured
    session.close()


def test_a_twin_with_segment_darks_under_a_zero_dark_scan_is_still_flagged(
    tmp_path: Path,
) -> None:
    """A dark scan of exact zeros, on frames that declare their floors."""
    noise = TwinNoiseConfig(segment_dark_counts=_column_darks())
    _, session, result = _run(tmp_path, _wave(noise=noise))
    store = session.datastore
    # Its own dark scan read the floors, so the run itself is not flagged.
    assert result.summary["baseline_unmeasured"] is False
    frames = store.read_frames(result.summary["segments_key"])
    names = [f.metadata.detector for f in frames]
    assert declared_floors(names, frames) == pytest.approx(_column_darks())
    # A dark scan that read zeros instead, as the column's did.
    zeroed = [
        Frame(data=np.zeros_like(f.data), metadata=f.metadata)
        for f in store.read_frames(result.summary["dark_key"])
    ]
    dark_key = store.put_frames("panther-dark", zeroed)
    rebuild = rebuild_idpc(store, result.summary["segments_key"], dark=dark_key, save=False)
    assert rebuild.reduced.dark_all_zero and rebuild.reduced.baseline_unmeasured
    (warning,) = reduction_warnings(rebuild.reduced)
    assert "baseline was not measured" in warning
    session.close()


def test_idpc_finds_a_detector_it_was_never_told_about(tmp_path: Path) -> None:
    """The column's case: the twin renders with an azimuth and a sense the table lacks."""
    offset = math.radians(40.0)
    turned = tuple(
        d.model_copy(
            update={
                "rings": tuple(
                    r.model_copy(update={"azimuth_rad": offset, "clockwise": True})
                    for r in d.rings
                )
            }
        )
        if d.name in ("BF-S", "DF-S")
        else d
        for d in ACEM_DETECTORS
    )
    noise = TwinNoiseConfig(
        segment_dark_counts=_column_darks(), detector_gain=20.0, readout_noise_counts=78.0
    )
    # The draw this test was measured on: one shared stream (keyed_noise off, DESIGN §3.44).
    shared = {"keyed_noise": False}
    _, reference_session, reference = _run(tmp_path / "a", _wave(models=shared))
    _, control_session, control = _run(tmp_path / "c", _wave(noise=noise, models=shared))
    _, session, result = _run(
        tmp_path / "b", _wave(detectors=turned, noise=noise, models=shared)
    )
    orientation = result.summary["orientation"]
    assert orientation["source"] == "auto"
    assert orientation["flip"] is True and orientation["flip_decided"]
    error = math.remainder(orientation["angle_rad"] - offset, 2 * math.pi)
    assert abs(error) < max(3 * math.radians(orientation["angle_sigma_deg"]), math.radians(1.0))
    # The segment's own electronic level, and nothing else: a blanked segment
    # draws no electrons (the whole detectors' one-count baseline is not theirs).
    assert result.summary["dark_levels"]["BF-S/Outer3"] == pytest.approx(
        _column_darks()["BF-S/Outer3"], abs=10.0
    )
    assert result.summary["signal_to_dark"] > 10.0
    # Against a clean run, the turned detector's image is as good as a detector
    # the table describes correctly under the same noise: the control's own
    # agreement with the clean run is the bar, not a number from nowhere.
    def idpc_of(store_session: Session, run) -> np.ndarray:
        return store_session.datastore.read_frames(run.summary["idpc_key"], 0)[0].data

    truth = idpc_of(reference_session, reference)
    bar = _corr(idpc_of(control_session, control), truth)
    assert bar > 0.6
    assert _corr(idpc_of(session, result), truth) > bar - 0.05
    for opened in (session, control_session, reference_session):
        opened.close()


def test_manual_orientation_skips_the_fit(tmp_path: Path) -> None:
    _, session, result = _run(
        tmp_path, _wave(), {"orientation": "manual", "rotation_rad": 0.5, "flip": True}
    )
    orientation = result.summary["orientation"]
    assert orientation["source"] == "manual"
    assert orientation["angle_rad"] == pytest.approx(0.5) and orientation["flip"] is True
    session.close()


def test_without_a_dark_frame_one_scan_and_no_blanker_writes(tmp_path: Path) -> None:
    twin, session, result = _run(tmp_path, _wave(), {"dark_frame": False})
    assert len(result.data_keys) == 2 and result.summary["dark_key"] is None
    assert result.summary["dark_levels"] is None and result.summary["signal_to_dark"] is None
    assert not twin.is_beam_blanked()
    session.close()


def test_a_scan_that_recorded_nothing_is_refused_and_its_segments_are_kept(
    tmp_path: Path,
) -> None:
    # 1e-30 A: no electron in any pixel, and no readout floor — exact zeros.
    twin = TwinMicroscope(_wave(probe_current_a=1e-30))
    twin.set_field_of_view(3e-9)
    session = Session.scratch(tmp_path / "outputs")
    engine = Engine(twin, session.datastore, EventBus())
    with pytest.raises(RecipeError, match="no beam reached the detector"):
        engine.run(Idpc(), {"size_px": 64, "dwell_time_s": 1e-6, "dark_size_px": 32})
    keys = session.datastore.list_keys()
    assert any(k.startswith("panther-segments-") for k in keys)
    assert not any(k.startswith("idpc-") for k in keys)
    session.close()


def test_a_weak_scan_is_reconstructed_with_a_warning_not_refused(tmp_path: Path) -> None:
    """1 pA through this readout is ~1.2 dark spreads a pixel: low, not nothing.

    So the run reconstructs, warns, and keeps its segments.
    """
    noise = TwinNoiseConfig(
        segment_dark_counts=_column_darks(), detector_gain=20.0, readout_noise_counts=78.0
    )
    _, session, result = _run(
        tmp_path, _wave(noise=noise, probe_current_a=1e-12), {"ring": "DF-S"}
    )
    summary = result.summary
    assert summary["signal_to_dark"] < LOW_SIGNAL_TO_DARK
    assert summary["idpc_key"].startswith("idpc-df-s-")
    assert len(summary["warnings"]) == 1 and summary["warnings"][0].startswith("Low signal:")
    assert summary["segments_key"] in summary["warnings"][0]
    session.close()


def test_the_analytic_twin_refuses_by_name(tmp_path: Path) -> None:
    twin = TwinMicroscope(TwinBackendConfig())
    session = Session.scratch(tmp_path / "outputs")
    engine = Engine(twin, session.datastore, EventBus())
    with pytest.raises(RecipeError, match="physics: wave"):
        engine.run(Idpc(), {"size_px": 32})
    session.close()


def test_the_outline_touches_nothing(tmp_path: Path) -> None:
    twin = TwinMicroscope(_wave())
    twin.blank_beam()
    session = Session.scratch(tmp_path / "outputs")
    engine = Engine(twin, session.datastore, EventBus())
    outline = engine.outline(Idpc(), {"size_px": 64})
    assert outline["acquisitions"] == 2
    # Zeros for pixels decide nothing, so the preview stops before the reduction.
    assert outline["approximate"] is False
    assert [step["label"] for step in outline["steps"]] == [
        "dark reference, beam blanked",
        "scan all sixteen segments",
    ]
    assert twin.is_beam_blanked()
    assert session.datastore.list_keys() == []
    session.close()


# -- all sixteen: the segmented centre of mass ------------------------------------


def test_one_lit_segment_reads_its_own_sector_centroid() -> None:
    """Under ``com`` a lone segment's field IS its centroid: radius, pull-in and direction."""
    from autoacem.analysis.dpc import ring_selection, segment_components

    names = [n for g in ACEM_DETECTORS for n in g.segment_names() if "/" in n and "Single" not in n]
    frames = {name: np.zeros((4, 4)) for name in names}
    frames["DF-S/Outer3"] = np.ones((4, 4))
    cx, cy = segment_components(frames, ring_selection(ACEM_DETECTORS, "All"), weighting="com")
    df = next(g for g in ACEM_DETECTORS if g.name == "DF-S")
    segment = df.segment("DF-S/Outer3")
    assert segment is not None
    r1, r2 = segment.inner_rad, segment.outer_rad
    lever = (2 / 3) * (r2**3 - r1**3) / (r2**2 - r1**2) * math.sin(math.pi / 4) / (math.pi / 4)
    assert np.allclose(cx, lever * math.cos(segment.azimuth_centre_rad))
    assert np.allclose(cy, lever * math.sin(segment.azimuth_centre_rad))


def test_all_reads_sixteen_segments_and_unit_weighting_is_unchanged() -> None:
    from autoacem.analysis.dpc import ring_selection, segment_components

    selection = ring_selection(ACEM_DETECTORS, "All")
    assert [f"{g.name}/{r}" for g, r in selection] == [
        "BF-S/Inner", "BF-S/Outer", "DF-S/Inner", "DF-S/Outer"
    ]
    rng = np.random.default_rng(5)
    frames = {n: rng.uniform(1, 2, (6, 6)) for n in _SEGMENTS}
    unit = segment_components(frames, [(_bf_s(), "Inner"), (_bf_s(), "Outer")], weighting="unit")
    classic = dpc_components(frames, _bf_s(), ("Inner", "Outer"))
    assert np.array_equal(unit[0], classic[0]) and np.array_equal(unit[1], classic[1])
    missing = {k: v for k, v in frames.items() if k.startswith("BF-S")}
    with pytest.raises(KeyError, match="DF-S/Inner1"):
        dpc_from_segments(missing, ACEM_DETECTORS, "All", 1e-10, high_pass_rad_per_m=0.0)


def test_idpc_runs_on_all_sixteen(tmp_path: Path) -> None:
    _, session, result = _run(tmp_path, _wave(), {"ring": "All"})
    assert result.summary["rings"] == ["BF-S/Inner", "BF-S/Outer", "DF-S/Inner", "DF-S/Outer"]
    assert result.summary["idpc_key"].startswith("idpc-all-")
    assert result.summary["orientation"]["source"] == "auto"
    derived = session.datastore.read_frames(result.summary["idpc_key"])
    assert derived[0].metadata.detector == "iDPC All"
    session.close()


def test_a_dark_field_only_dpc_is_not_refused_as_no_beam(tmp_path: Path) -> None:
    """The beam is judged on all sixteen, not on the DPC rings.

    A DF segment sees under one electron a pixel at 30 pA and 2 us; judged on
    DF-S alone, with the twin's old one-count blanked baseline subtracted, a
    lit scan read -1.4 dark standard deviations and was refused.
    """
    noise = TwinNoiseConfig(
        segment_dark_counts=_column_darks(), detector_gain=20.0, readout_noise_counts=78.0
    )
    _, session, result = _run(
        tmp_path, _wave(noise=noise), {"ring": "DF-S", "dwell_time_s": 2e-6}
    )
    assert result.summary["rings"] == ["DF-S/Inner", "DF-S/Outer"]
    assert result.summary["signal_to_dark"] > 3.0
    session.close()
