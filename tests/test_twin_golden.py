"""Eleven routes, hashed: proof that a refactor moved code and nothing else.

A change to the twin's code has to argue with a number instead of with
somebody's memory of a picture.

The first five all run down the quiet middle of the twin: no drift, no scan
noise, no source blur, no detector response, an untilted stage, an empty dose
ledger, no blanking, no segment, no camera. Six deliberate faults put into the
code leave all five hashes as they are — an axis swap in ``foreshorten``, a
changed clip in ``removal``, a 1 % wider crater blur, a wider drift pad, twice
the electrons in a diffraction exposure, and a ``resolve_camera`` that always
answers with the first camera. Routes 6 and 7 exist to close exactly that gap:
route 6 is the analytic path with all of it switched on at once, route 7 is the
diffraction plane, a 4D scan and a segment on the wave path. Route 8 covers
`beam_tilt_headroom_rad` (DESIGN §3.18): routes 1-7 all run at headroom 0,
where a beam tilt is phase-only, so none of them can see a fault in the code
that MOVES the lit aperture. Route 9 covers the two raster knobs
(``scan_distortion`` and ``flyback_s``): routes 1-8 all leave both off, so none
of them enters the warp or the lengthened row period, and a fault there would
move no hash of theirs.

Routes 10 and 11 cover TEM image physics (DESIGN §3.29): an LM image and a
selected-area pattern on the transfer grid. Routes 1-9 never leave STEM, so
none of them enters that code. The two TEM frames are float32 counts after a
Gaussian blur by FFT, so they are rounded to 0.01 counts before hashing, enough
to absorb a different FFT's last bit. Both pin the twin's model
``flucam_diffraction_scale`` off (DESIGN §3.41's rule): the pattern keeps the
FluCam's stand-in scale it was recorded with.

Each route builds its own twin, so the seeded stream starts where the
constructor puts it and the hash is a pure function of the code. uint16
frames hash their exact bytes; ``render_ideal`` is float64, so it is rounded
to nine decimals first — enough to survive a different BLAS and far tighter
than any change to the physics could hide in.

A mismatch is never fixed by regenerating. Read the diff first: if the change
is deliberate, ``--update-golden "<why>"`` records the reason in the file
beside the new hash, and the reason is what the next reader gets.
"""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pytest

from autoacem.adapters.twin import TwinMicroscope
from autoacem.config import TransferGridSpec, TwinBackendConfig, TwinNoiseConfig
from autoacem.instrument.types import (
    BeamShift,
    CameraSettings,
    DiffractionSettings,
    FourDSettings,
    OpticalMode,
    ScanRegion,
    ScanSettings,
    StagePosition,
)

_GOLDEN = Path(__file__).parent / "data" / "twin_golden.json"

#: Every noise source at once, none of them at a default. Routes 1-5 leave
#: the whole stage switched off, which is what let a wider drift pad and a
#: 1 % wider crater blur survive a mutation test of the split.
_ALL_NOISE = TwinNoiseConfig(
    drift_velocity_m_per_s=(2e-11, -1e-11),
    drift_settle_amplitude_m=4e-11,
    drift_settle_time_s=0.4,
    scan_noise_rms_m=3e-11,
    source_fwhm_m=8e-10,
    detector_gain=1.3,
    detector_offset_counts=12.0,
    readout_noise_counts=2.5,
)


def _digest(*arrays: np.ndarray) -> str:
    """SHA-256 over dtype, shape and bytes of each array, in order."""
    h = hashlib.sha256()
    for array in arrays:
        data = np.ascontiguousarray(array)
        h.update(str(data.dtype).encode("utf-8"))
        h.update(str(data.shape).encode("utf-8"))
        h.update(data.tobytes())
    return h.hexdigest()


def _twin(**updates: object) -> TwinMicroscope:
    # The worlds as recorded: the column's action times (DESIGN §3.43) would move the tilted
    # and the moved routes' drift, the keyed streams (§3.44) every noisy route's draws, and the
    # cold FEG's fall (§3.46) a long route's counts, so all three are pinned off, as a golden
    # pins a new model.
    pinned = {"action_time": False, "keyed_noise": False, "cold_feg": False}
    models = {**pinned, **(updates.pop("models", None) or {})}  # type: ignore[dict-item]
    return TwinMicroscope(TwinBackendConfig(models=models, **updates))  # type: ignore[arg-type]


def _route_three_detectors() -> str:
    """One analytic raster read out by all three whole detectors."""
    twin = _twin(seed=7)
    twin.set_defocus(0.0)
    twin.set_field_of_view(2e-6)
    frames = twin.acquire_stem_frames(
        ScanSettings(size_px=64, dwell_time_s=1e-6), ["HAADF", "DF-S", "BF-S"]
    )
    return _digest(*[frame.data for frame in frames])


def _route_region_crop() -> str:
    """A region scan: the crop of the frame the same scan without one would give."""
    twin = _twin(seed=7)
    twin.set_defocus(0.0)
    twin.set_field_of_view(2e-6)
    settings = ScanSettings(
        size_px=64,
        dwell_time_s=1e-6,
        region=ScanRegion(left=0.25, top=0.125, width=0.5, height=0.25),
    )
    (frame,) = twin.acquire_stem_frames(settings, ["HAADF"])
    return _digest(frame.data)


def _route_mos2_after_a_stage_move() -> str:
    """The analytic MoS2 lattice, at an atomic field, after the stage has moved."""
    twin = _twin(seed=3, sample="mos2", vacancy_fraction=0.01)
    twin.set_defocus(0.0)
    twin.set_field_of_view(5e-9)
    twin.move_stage(StagePosition(x=1e-9, y=-2e-9))
    (frame,) = twin.acquire_stem_frames(ScanSettings(size_px=48, dwell_time_s=1e-6), ["HAADF"])
    return _digest(frame.data)


def _route_render_ideal() -> str:
    """The noise-free pipeline on the holey-carbon world, float64."""
    twin = _twin(seed=5, sample="au_holey")
    twin.set_defocus(0.0)
    twin.set_field_of_view(1e-7)
    image = twin.render_ideal(ScanSettings(size_px=48, dwell_time_s=1e-6), "HAADF")
    return _digest(np.round(image, 9))


def _route_wave_haadf() -> str:
    """The wave path: a real multislice frame through the S-matrix."""
    twin = _twin(
        physics="wave",
        sample="mos2",
        seed=42,
        supercell=(2, 2),
        rotation_rad=0.0,
        vacancy_fraction=0.0,
        smatrix_interpolation=2,
    )
    twin.set_defocus(0.0)
    twin.set_field_of_view(1.5e-9)
    (frame,) = twin.acquire_stem_frames(ScanSettings(size_px=32, dwell_time_s=1e-5), ["HAADF"])
    return _digest(frame.data)


def _route_dosed_tilted_noisy() -> str:
    """Everything routes 1-5 leave switched off, on one analytic twin.

    A tilted stage (alpha != beta, so an axis swap is visible), every noise
    source on, and a dose ledger that is already populated when the first
    canvas renders: the park deposits a crater the render has to thin the
    sample by, at a field fine enough (0.42 nm pixels against a 0.5 nm
    crater) that the crater blurs rather than being counted as an area
    fraction. Then a blanked pass, which renders nothing and reads the
    baseline, and a second live pass, which sees the first pass's scan
    rectangle on the ledger as well as the park's point.
    """
    twin = _twin(seed=11, sample="au_holey", noise=_ALL_NOISE, dose_from_imaging=True)
    twin.set_defocus(0.0)
    twin.set_field_of_view(2e-8)
    twin.move_stage(StagePosition(x=3e-9, y=-2e-9, alpha=0.35, beta=-0.2))
    twin.park_beam(BeamShift(x=1e-9, y=-1.5e-9), dwell_s=0.2)
    twin.unpark_beam()
    settings = ScanSettings(size_px=48, dwell_time_s=1e-6)
    first = twin.acquire_stem_frames(settings, ["HAADF", "DF-S"])
    twin.blank_beam()
    dark = twin.acquire_stem_frames(settings, ["HAADF"])
    twin.unblank_beam()
    second = twin.acquire_stem_frames(settings, ["HAADF"])
    return _digest(*[frame.data for frame in (*first, *dark, *second)])


def _route_diffraction_4d_and_a_segment() -> str:
    """The diffraction plane, a 4D scan and one segment, on a tilted wave twin.

    Two exposures on two different cameras, because a camera lookup that always
    answers with the first row of the table is invisible to a test that only
    ever asks for the first row. The stage is tilted and off centre, so a tilt
    scaled about the stage's origin rather than about the stage position moves
    this hash, and the drift carries the probe off the tilt axis, so the
    probe's foreshortening is a real division on both axes. The 4D scan is the
    smallest one the settings allow.
    """
    twin = _twin(
        physics="wave",
        sample="mos2",
        seed=17,
        supercell=(2, 2),
        rotation_rad=0.0,
        vacancy_fraction=0.0,
        smatrix_interpolation=2,
        noise=_ALL_NOISE,
    )
    twin.set_defocus(0.0)
    twin.set_field_of_view(1.5e-9)
    twin.move_stage(StagePosition(x=2e-10, y=-3e-10, alpha=0.3, beta=-0.15))
    empad = twin.acquire_diffraction(DiffractionSettings(camera="EMPAD", exposure_s=1e-3))
    flucam = twin.acquire_diffraction(DiffractionSettings(camera="Flucam", exposure_s=5e-4))
    series = twin.acquire_4d(FourDSettings(camera="EMPAD", size_px=2, dwell_time_s=1e-5)).collect()
    segment = twin.acquire_stem_frames(
        ScanSettings(size_px=16, dwell_time_s=1e-5), ["BF-S/Inner1", "HAADF"]
    )
    return _digest(
        empad.data,
        flucam.data,
        *[frame.data for frame in series.frames],
        *[frame.data for frame in segment],
    )


def _route_wave_tilted_disc() -> str:
    """The wave path with the aperture actually MOVING: a scan and a Ronchigram
    at one beam tilt, on a twin with tilt headroom.

    Routes 5 and 7 both run at ``beam_tilt_headroom_rad = 0``, where a tilt is
    phase-only, so neither of them can see a fault in the code that moves the
    disc: a residual counted twice in ``reduce``, a lit mask that quietly opens
    the aperture to alpha + headroom, or a quantum taken from the wrong grid
    all leave those two hashes exactly where they are. This route is the one
    that changes. The tilt is chosen so BOTH halves of the split are nonzero on
    this cell — 8 mrad in x quantises to 13.214 with -5.214 left in chi, -4 in
    y to -7.629 with +3.629 left — because a tilt landing on a lattice point
    would hide a double-counted residual behind a zero. The scanned frames run
    at f = 2 and the exposure at f = 1, so the two planes' quanta are both in
    the hash.

    Three details are load-bearing, all three found by mutation (the fault
    injected: a ``reduce`` that hands its tilt to ``probe_coefficients`` as
    well as to ``at_tilt``, so the residual is counted twice). **The defocus is
    not zero**, because the residual lives in ``chi(omega + tau)`` and at
    ``C1 = 0`` with no residual aberrations chi is identically zero. **``c3_m`` is
    not zero**, because under C1 alone ``chi`` is quadratic and a change in tau
    is then a pure TRANSLATION of the probe — invisible in any supercell mean;
    the quartic term is what makes a wrong residual a different image rather
    than a shifted one. **And the scan resolves the lattice** (0.31 A pixels
    against the 0.35 A Nyquist pitch), so a translation moves the frame instead
    of being averaged away by ``render``'s unresolved-pitch branch. With any
    one of the three left out the fault above leaves this hash exactly where it
    was.
    """
    twin = _twin(
        physics="wave",
        sample="mos2",
        seed=23,
        supercell=(2, 2),
        rotation_rad=0.0,
        vacancy_fraction=0.0,
        smatrix_interpolation=2,
        c3_m=1e-6,
        beam_tilt_headroom_rad=0.020,
    )
    twin.set_defocus(20e-9)
    twin.set_field_of_view(1.0e-9)
    twin.set_control_value("beam_tilt.x", 8e-3)
    twin.set_control_value("beam_tilt.y", -4e-3)
    frames = twin.acquire_stem_frames(
        ScanSettings(size_px=32, dwell_time_s=1e-5), ["HAADF", "BF-S/Outer1"]
    )
    empad = twin.acquire_diffraction(DiffractionSettings(camera="EMPAD", exposure_s=1e-3))
    return _digest(*[frame.data for frame in frames], empad.data)


def _route_distorted_flyback_raster() -> str:
    """The two raster knobs, on the analytic lattice, with drift under them.

    Routes 1-8 all run with `scan_distortion = None` and `flyback_s = 0`, so
    none of them enters the warp or the lengthened row period: a mutation
    there would move no hash. This one does both at once.
    """
    twin = _twin(
        seed=3,
        sample="mos2",
        vacancy_fraction=0.01,
        noise=TwinNoiseConfig(
            drift_velocity_m_per_s=(2e-10, -1e-10),
            scan_distortion=((1.03, 0.015), (-0.01, 0.99)),
            flyback_s=5e-4,
        ),
    )
    twin.set_defocus(0.0)
    twin.set_field_of_view(5e-9)
    (frame,) = twin.acquire_stem_frames(ScanSettings(size_px=64, dwell_time_s=2e-6), ["HAADF"])
    return _digest(frame.data)


def _tem_twin() -> TwinMicroscope:
    # The FluCam's measured diffraction scale (DESIGN §3.29) is pinned off: route 11
    # pins the stand-in geometry the hash was recorded with.
    twin = _twin(
        sample="transfer_grid",
        seed=5,
        ht_v=300e3,
        transfer_grid=TransferGridSpec(flake_count=10, film="holey"),
        models={"flucam_diffraction_scale": False},
    )
    twin.set_optical_mode(OpticalMode.TEM)
    twin.set_column_valves(True)
    twin.set_screen_inserted(True)
    return twin


def _route_tem_lm_image() -> str:
    """An LM frame of the transfer grid on the FluCam: bars, film, flakes."""
    twin = _tem_twin()
    twin.set_magnification("LM 460 x")
    twin.set_beam_diameter(3.42e-3)
    frame = twin.acquire_camera(CameraSettings(camera="Flucam", exposure_s=0.5, binning=4))
    return _digest(np.round(frame.data.astype(np.float64), 2))


def _route_tem_saed() -> str:
    """A selected-area pattern on the FluCam through SA 40, the beam stop half in."""
    twin = _tem_twin()
    region = next(r for r in twin._sample.regions() if r.kind == "bilayer")
    cx, cy = region.inside[-1].center
    twin.move_stage(StagePosition(x=cx, y=cy, z=0.0, alpha=0.0, beta=0.0))
    twin.set_magnification("SA 2150 x")
    twin.set_beam_diameter(5e-6)
    twin.set_aperture("SA", "40")
    twin.set_projector_mode("diffraction")
    twin.set_camera_length(0.34)
    twin.set_beam_stop("half")
    frame = twin.acquire_camera(CameraSettings(camera="Flucam", exposure_s=1.0, binning=4))
    return _digest(np.round(frame.data.astype(np.float64), 2))


_ROUTES = {
    "analytic_three_detectors": _route_three_detectors,
    "analytic_region_crop": _route_region_crop,
    "analytic_mos2_after_a_stage_move": _route_mos2_after_a_stage_move,
    "analytic_render_ideal": _route_render_ideal,
    "wave_haadf_frame": _route_wave_haadf,
    "analytic_dosed_tilted_noisy": _route_dosed_tilted_noisy,
    "wave_diffraction_4d_and_a_segment": _route_diffraction_4d_and_a_segment,
    "wave_tilted_disc": _route_wave_tilted_disc,
    "analytic_distorted_flyback_raster": _route_distorted_flyback_raster,
    "tem_lm_image": _route_tem_lm_image,
    "tem_saed": _route_tem_saed,
}


def _write(measured: dict[str, str], reason: str) -> None:
    _GOLDEN.parent.mkdir(parents=True, exist_ok=True)
    previous: dict[str, dict[str, str]] = {}
    if _GOLDEN.is_file():
        previous = json.loads(_GOLDEN.read_text(encoding="utf-8"))
    payload = {
        name: {
            "sha256": digest,
            "recorded": str(datetime.now(UTC).date()),
            "reason": reason,
        }
        if previous.get(name, {}).get("sha256") != digest
        else previous[name]
        for name, digest in measured.items()
    }
    _GOLDEN.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def test_every_scan_route_is_byte_for_byte_what_it_was(
    request: pytest.FixtureRequest,
) -> None:
    measured = {name: route() for name, route in _ROUTES.items()}
    reason = request.config.getoption("--update-golden")
    if reason:
        _write(measured, str(reason))
        pytest.fail(
            f"golden hashes rewritten with reason {reason!r}; "
            "drop --update-golden and run again to check them"
        )
    recorded = json.loads(_GOLDEN.read_text(encoding="utf-8"))
    unrecorded = sorted(set(measured) - set(recorded))
    assert not unrecorded, (
        f"route(s) {unrecorded} have no recorded hash — a new route is recorded, never "
        f'inferred: run --update-golden "<why this route was added>". Record it against '
        f"the tree the route is meant to pin, not against the change you are making."
    )
    moved = {
        name: (recorded[name]["sha256"], digest)
        for name, digest in measured.items()
        if recorded[name]["sha256"] != digest
    }
    assert not moved, (
        f"these scan routes changed: {sorted(moved)}. Read the diff before doing anything "
        f"else; if the change is deliberate, re-record with "
        f'--update-golden "<why the frames moved>". Recorded vs measured: {moved}'
    )


def test_the_golden_file_says_when_and_why_each_hash_was_recorded() -> None:
    """A hash with no reason is a hash nobody can check."""
    recorded = json.loads(_GOLDEN.read_text(encoding="utf-8"))
    assert set(recorded) == set(_ROUTES)
    for name, entry in recorded.items():
        assert len(entry["sha256"]) == 64, name
        assert entry["recorded"], name
        assert len(entry["reason"]) > 20, f"{name}: say why, not what"
