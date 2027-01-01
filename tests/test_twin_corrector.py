"""The corrector as part of the twin's probe (DESIGN §3.35, piece 3): the optics' higher orders,
the twin's state, a reload, a write and its kick, and what a frame shows of it."""

from __future__ import annotations

import cmath
import json
import math
from pathlib import Path

import numpy as np
import pytest

from autoacem.adapters.gui_twin import TwinGuiServer
from autoacem.adapters.twin import TwinMicroscope
from autoacem.config import TwinBackendConfig, create_microscope, load_config
from autoacem.corrector.fake import FakeGateway
from autoacem.errors import NotSupportedError
from autoacem.instrument.types import ScanSettings, StagePosition
from autoacem.physics import Aberrations
from autoacem.physics.aberrations import chi, probe_psf, rotate_aberrations, wavelength_m

TRIAL = Path(__file__).resolve().parents[1] / "configs" / "twin-trial.yaml"
UM = 1e-6
#: probetune's reload scenario: the first Standard after a reload, and where the tunes left it.
START = {
    "C1": (13.988e-9, 0.0), "A1": (18.350e-9, -2.233e-9), "B2": (-101.045e-9, -126.135e-9),
    "A2": (164.933e-9, -32.249e-9), "C3": (-3.744e-6, 0.0), "S3": (-0.184e-6, 0.166e-6),
    "A3": (-0.130e-6, 0.127e-6), "D4": (0.430e-6, 0.510e-6), "B4": (1.614e-6, 4.269e-6),
    "A4": (1.556e-6, 0.622e-6),
}
TUNED = {
    "C1": (0.0, 0.0), "A1": (0.2e-9, 0.1e-9), "B2": (4e-9, -3e-9), "A2": (20e-9, 10e-9),
    "C3": (-0.956e-6, 0.0), "S3": (-0.314e-6, 0.026e-6), "A3": (-0.196e-6, -0.011e-6),
    "D4": (-1.356e-6, 1.232e-6), "B4": (-1.065e-6, -2.034e-6), "A4": (0.662e-6, 0.359e-6),
}


def _aberrations(state: dict[str, tuple[float, float]]) -> Aberrations:
    c = {k: complex(*v) for k, v in state.items()}
    return Aberrations(
        c1_m=c["C1"].real, a1_m=c["A1"], b2_m=c["B2"], a2_m=c["A2"], c3_m=c["C3"].real,
        s3_m=c["S3"], a3_m=c["A3"], b4_m=c["B4"], d4_m=c["D4"], a4_m=c["A4"],
    )


def _d50_pm(ab: Aberrations, *, kv: float = 300.0, alpha: float = 0.030, n: int = 512) -> float:
    """The diameter about the centroid that holds half the probe, from the optics' own PSF."""
    lam = wavelength_m(kv * 1e3)
    px = lam / (2 * 0.12)  # the sampling probetune's ProbeModel uses: 120 mrad of band
    psf = probe_psf(ab, wavelength_m=lam, aperture_rad=alpha, pixel_size_m=px, size_px=n)
    yy, xx = np.indices(psf.shape)
    cy, cx = float((psf * yy).sum()), float((psf * xx).sum())
    r = np.hypot(yy - cy, xx - cx).ravel()
    order = np.argsort(r)
    half = r[order][np.searchsorted(np.cumsum(psf.ravel()[order]), 0.5)]
    return float(2 * half * px * 1e12)


# -- the optics' third and fourth orders ------------------------------------------------------


def test_the_low_order_probe_is_what_it_was() -> None:
    w = np.linspace(-0.03, 0.03, 9)
    low = Aberrations(c1_m=5e-9, a1_m=3e-9 + 1e-9j, b2_m=40e-9j, a2_m=60e-9, c3_m=-1e-6)
    written_out = (2 * np.pi / 2e-12) * np.real(
        0.5 * 5e-9 * (w * w)
        + 0.5 * (3e-9 + 1e-9j) * w**2
        + 40e-9j * w**3
        + (60e-9 / 3) * w**3
        + 0.25 * -1e-6 * w**4
    )
    assert chi(w, 0.0, low, 2e-12) == pytest.approx(written_out, rel=1e-12, abs=1e-12)
    assert low.high_orders == (0j, 0j, 0j, 0j, 0j)


def test_each_higher_order_enters_with_its_power_of_the_angle() -> None:
    lam = 2e-12
    for name, order, factor in (("s3_m", 4, 1.0), ("a3_m", 4, 0.25), ("b4_m", 5, 1.0),
                                ("d4_m", 5, 1.0), ("a4_m", 5, 0.2)):
        ab = Aberrations(**{name: 1e-6})
        small, large = float(chi(0.01, 0.0, ab, lam)), float(chi(0.02, 0.0, ab, lam))
        assert small == pytest.approx(2 * math.pi / lam * factor * 1e-6 * 0.01**order), name
        assert large / small == pytest.approx(2.0**order), name


def test_a_turned_frame_sees_the_same_probe() -> None:
    ab = _aberrations(START)
    theta = 0.4
    wx, wy = 0.021, -0.008
    turned = complex(wx, wy) * cmath.exp(-1j * theta)
    assert float(chi(turned.real, turned.imag, rotate_aberrations(ab, theta), 2e-12)) == (
        pytest.approx(float(chi(wx, wy, ab, 2e-12)), rel=1e-9)
    )


def test_the_optics_agrees_with_probetune_s_probe_on_the_column_s_states() -> None:
    # Two kernels written apart must give one probe.
    probe = pytest.importorskip("probetune.probe")
    model = probe.ProbeModel(alpha_rad=0.030, kv=300.0)
    for state in (START, TUNED):
        theirs = model.coherent_d50_pm({k: list(v) for k, v in state.items()})
        assert _d50_pm(_aberrations(state)) == pytest.approx(theirs, rel=0.03)
    assert _d50_pm(_aberrations(START)) > 600  # the reload's coarse state
    assert _d50_pm(_aberrations(TUNED)) < 90  # and a tune's


# -- the twin's corrector ---------------------------------------------------------------------


def _twin(**backend) -> TwinMicroscope:
    return TwinMicroscope(TwinBackendConfig(seed=3, **backend), events=None)


def test_a_twin_without_a_corrector_is_what_it_was() -> None:
    mic = _twin()
    assert mic.corrector_state() is None
    assert mic._current_aberrations() == Aberrations(c1_m=mic.get_defocus())
    mic.reload_alignment()  # nothing to reload, and no complaint
    with pytest.raises(NotSupportedError, match="no corrector"):
        mic.correct_aberration("A1", 1e-9)
    with pytest.raises(ValueError, match="no corrector"):
        FakeGateway(twin=mic)


def test_the_probe_is_the_corrector_s_state_and_the_focus() -> None:
    mic = _twin(corrector={"start": START})
    mic.set_defocus(0.0)
    assert mic._current_aberrations() == _aberrations(START)
    mic.set_defocus(-13.988e-9)  # the objective takes the corrector's C1 out
    assert mic._current_aberrations().c1_m == pytest.approx(0.0, abs=1e-18)
    mic.set_control_value("A1.x", 2e-9)  # the three controls add to it
    assert mic._current_aberrations().a1_m == pytest.approx(complex(20.350e-9, -2.233e-9))


def test_a_control_reads_what_was_set_and_not_the_corrector_s_hold() -> None:
    """DESIGN §3.42: an operator reads a control's setting, as on the column; the corrector's
    hold after a reload is a scorer's truth (corrector_state), found by an operator only through
    a tableau."""
    mic = _twin(corrector={"start": START})
    mic.set_defocus(0.0)
    mic.set_control_value("A1.x", 2e-9)
    assert mic.get_control_value("A1.x") == pytest.approx(2e-9)
    assert mic.get_control_value("A1.y") == pytest.approx(0.0)
    assert mic.get_control_value("B2.x") == pytest.approx(0.0)
    assert mic.get_control_value("C1") == pytest.approx(0.0)  # the objective's setting
    assert mic._current_aberrations().a1_m == pytest.approx(complex(20.350e-9, -2.233e-9))


def test_a_restore_and_a_read_written_back_leave_the_probe_where_it_was() -> None:
    """Before §3.42 a snapshot carried the stigmator plus the corrector and a restore wrote the
    sum back into the stigmator: A1 18.35 -> 36.70 -> 55.05 nm over two restores on the trial's
    world. AutoACEM's restore never touches the corrector on the column."""
    mic = create_microscope(load_config(TRIAL))
    assert isinstance(mic, TwinMicroscope)
    probe = mic._current_aberrations()
    held = mic.corrector_state()
    for _ in range(3):
        mic.restore(mic.snapshot())
    for name in ("A1.x", "A1.y", "B2.x", "B2.y", "A2.x", "A2.y", "C1"):
        mic.set_control_value(name, mic.get_control_value(name))
    after = mic._current_aberrations()
    assert after.a1_m == pytest.approx(probe.a1_m, abs=1e-15)
    assert after.b2_m == pytest.approx(probe.b2_m, abs=1e-15)
    assert after.a2_m == pytest.approx(probe.a2_m, abs=1e-15)
    assert after.c1_m == pytest.approx(probe.c1_m, abs=1e-15)
    assert mic.corrector_state() == held


def test_a_frame_says_the_settings_and_its_truth_says_the_rest() -> None:
    """A STEM frame's metadata carries the controls' settings; what drew its counts is the
    twin's truth (DESIGN §3.42)."""
    mic = create_microscope(load_config(TRIAL))
    assert isinstance(mic, TwinMicroscope)
    mic.set_column_valves(True)
    frame = mic.acquire_stem_frames(ScanSettings(size_px=64, dwell_time_s=1e-6), ["HAADF"])[0]
    assert frame.metadata.extra["aberrations"]["A1.x"] == pytest.approx(0.0)
    assert "detector_levels" not in frame.metadata.extra
    assert "counts_per_electron" in mic.frame_truth(frame)["detector_levels"]
    # The probe that drew it is the twin's truth, the corrector's hold in it.
    assert complex(*mic.probe_truth()["A1"]) == pytest.approx(complex(18.350e-9, -2.233e-9))
    # Another twin of the same world, at the same instrument time, does not read this frame.
    other = create_microscope(load_config(TRIAL))
    assert isinstance(other, TwinMicroscope)
    other.set_column_valves(True)
    other.acquire_stem_frames(ScanSettings(size_px=64, dwell_time_s=1e-6), ["HAADF"])
    assert other.frame_truth(frame) == {}


def test_a_write_takes_out_what_it_is_given_and_the_first_one_is_kicked() -> None:
    kick = {"A1": (4.819e-9, -5.943e-9), "B2": (9.766e-9, 56.366e-9)}
    mic = _twin(corrector={"start": START, "first_write_kick": kick})
    mic.correct_aberration("A1", 18.350e-9, -2.233e-9)  # what the first Standard read
    after = mic.corrector_state()
    assert after["A1"] == pytest.approx(kick["A1"])  # it did not land at zero
    assert after["B2"] == pytest.approx((-101.045e-9 + 9.766e-9, -126.135e-9 + 56.366e-9))
    mic.correct_aberration("A1", *after["A1"])  # the second write lands
    assert mic.corrector_state()["A1"] == pytest.approx((0.0, 0.0), abs=1e-18)
    assert mic.corrector_state()["B2"] == pytest.approx(after["B2"])
    with pytest.raises(Exception, match="no corrector term"):
        mic.correct_aberration("Q9", 1e-9)


def test_a_reload_goes_back_to_the_start_and_arms_the_kick_again() -> None:
    mic = _twin(corrector={"start": START, "first_write_kick": {"C1": (2.024e-9, 0.0)}})
    mic.correct_aberration("C1", 13.988e-9)
    assert mic.corrector_state()["C1"] == pytest.approx((2.024e-9, 0.0))
    mic.reload_alignment()
    assert mic.corrector_state() == START
    mic.correct_aberration("C1", 0.0)
    assert mic.corrector_state()["C1"] == pytest.approx((13.988e-9 + 2.024e-9, 0.0))


def test_the_gui_s_alignment_reload_reloads_the_twin_s_corrector() -> None:
    mic = _twin(corrector={"start": START})
    mic.correct_aberration("A1", 18.350e-9, -2.233e-9)
    gui = TwinGuiServer(mic, steps=1)
    reply = json.loads(gui("load_alignment_file", {"alignment_file": "300kV-routine", "go": True}))
    assert reply["status"] == "success" and mic.corrector_state() == START


def test_the_fake_gateway_on_a_twin_reads_and_corrects_the_twin_s_own_state() -> None:
    mic = _twin(corrector={"start": START, "first_write_kick": {"A1": (4.819e-9, -5.943e-9)}})
    gateway = FakeGateway(twin=mic)
    read = gateway("measureC1A1", None, 5.0)["aberrations"]
    assert read["C1"] == pytest.approx(13.988e-9) and read["A1"] == pytest.approx(START["A1"])
    gateway("correctAberration", {"name": "A1", "value": list(START["A1"])}, 5.0)
    assert mic.corrector_state()["A1"] == pytest.approx((4.819e-9, -5.943e-9))  # kicked
    tableau = gateway("acquireTableau", None, 5.0)["aberrations"]
    assert tableau["A1"] == pytest.approx([4.819e-9, -5.943e-9]) and "B4" in tableau
    saved = mic.corrector_state()
    mic.reload_alignment()
    gateway.load(saved)
    assert mic.corrector_state()["A1"] == pytest.approx((4.819e-9, -5.943e-9))


def test_the_fake_gateway_on_a_twin_refuses_every_call_while_the_gateway_is_down() -> None:
    mic = _twin(corrector={"start": START})
    gateway = FakeGateway(twin=mic)
    mic.set_gateway(False)
    for method, params in (("getInfo", None), ("measureC1A1", None), ("acquireTableau", None),
                           ("correctAberration", {"name": "A1", "value": [1e-9, 0.0]})):  # fmt: skip
        with pytest.raises(ConnectionRefusedError):
            gateway(method, params, 5.0)
    assert mic.corrector_state()["A1"] == pytest.approx(START["A1"])
    mic.set_gateway(True)
    assert gateway("getInfo", None, 5.0)["host"] == "fake"


def test_the_config_refuses_a_term_the_twin_does_not_hold() -> None:
    with pytest.raises(ValueError, match="unknown corrector term"):
        TwinBackendConfig(corrector={"start": {"Q7": (1e-9, 0.0)}})


# -- what a frame shows -----------------------------------------------------------------------


def _sharpness(image: np.ndarray) -> float:
    gy, gx = np.gradient(image)
    return float(np.mean(gx * gx + gy * gy) / float(np.mean(image)) ** 2)


def test_the_cap_sharpens_as_the_corrector_is_tuned_and_blurs_again_on_a_reload() -> None:
    mic = create_microscope(load_config(TRIAL))
    assert mic.corrector_state()["A1"] == pytest.approx(START["A1"])  # the config's start
    cap = mic._sample.lamella_parts()[0]["cap"]
    x, y = (cap[0] + cap[2]) / 2, (cap[1] + cap[3]) / 2
    mic.move_stage(StagePosition(x=x - 3 * UM, y=y - 3 * UM))
    mic.move_stage(StagePosition(x=x, y=y))
    mic.move_stage(StagePosition(z=mic.eucentric_z() - 3 * UM))
    mic.move_stage(StagePosition(z=mic.eucentric_z()))
    mic.set_column_valves(True)
    mic.set_defocus(0.0)
    mic.set_field_of_view(60e-9)

    def frame() -> float:
        frames = mic.acquire_stem_frames(ScanSettings(size_px=256, dwell_time_s=2e-5), ["HAADF"])
        return _sharpness(np.asarray(frames[0].data, dtype=float))

    coarse = frame()
    mic.set_corrector_state(TUNED)
    tuned = frame()
    assert tuned > 2 * coarse
    mic.reload_alignment()
    assert frame() == pytest.approx(coarse, rel=0.15)
