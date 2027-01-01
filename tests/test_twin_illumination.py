"""The beam current follows the spot, the gun lens and the C2 aperture (DESIGN §3.45, the model
``illumination_current``), by the column's table, from the state a world starts in; and
the probe's semi-angle follows C2 (the model ``illumination_alpha``)."""

from __future__ import annotations

import numpy as np
import pytest

from autoacem.adapters import twin_facts, twin_illumination, twin_raster
from autoacem.adapters.gui_twin import TwinGuiServer
from autoacem.adapters.twin import TwinMicroscope
from autoacem.config import TwinBackendConfig
from autoacem.errors import AdapterError
from autoacem.instrument.types import CameraSettings, DiffractionSettings, OpticalMode, ScanSettings
from twin_world import centre, mid, trial_twin

FACTS = twin_facts.resolve(twin_facts.DEFAULT_PRESET)
PA = 1e-12


def test_the_trial_world_starts_where_the_table_says_its_current_is() -> None:
    twin = trial_twin()
    assert twin.current_probe_current() == pytest.approx(87.5 * PA)
    # The table at the 300kV-STEM register's spot 5, gun lens 2, C2 70: the same 87.5 pA.
    start = twin_illumination.Illumination(5, 2.0, 70.0)
    assert twin_illumination.table_current_a(FACTS, start) == pytest.approx(87.46 * PA, rel=1e-3)


def test_a_spot_a_gun_lens_and_c2_change_the_probe_current_as_the_column_does() -> None:
    twin = trial_twin()
    twin.set_spot_size_index(6)  # spots 1-6 halve it, near enough
    assert twin.current_probe_current() == pytest.approx(87.5 * PA * 18.2 / 36.1, rel=1e-6)
    twin.set_spot_size_index(5)
    twin.set_gun_lens(4.0)  # the table's own row: 36.1 pA, from 87.46 at gun lens 2
    assert twin.current_probe_current() == pytest.approx(87.5 * PA * 36.1 / 87.46, rel=1e-3)
    twin.set_gun_lens(2.0)
    twin.set_aperture("C2", "50")  # the aperture's area
    assert twin.current_probe_current() == pytest.approx(87.5 * PA * (50 / 70) ** 2, rel=1e-9)
    with pytest.raises(AdapterError):
        twin.set_gun_lens(9.0)


def test_the_dose_a_scan_books_follows_the_current() -> None:
    twin = trial_twin()
    twin.set_column_valves(True)
    settings = ScanSettings(size_px=16, dwell_time_s=1e-6)
    twin.acquire_stem_frames(settings, ["HAADF"])
    at_5 = twin.dose_account()[-1].electrons
    twin.set_spot_size_index(7)
    twin.acquire_stem_frames(settings, ["HAADF"])
    at_7 = twin.dose_account()[-1].electrons
    # At gun lens 2 the table's spots 7 and 5 (each extended from gun lenses 4 and 6).
    spot = [twin_illumination.Illumination(n, 2.0, 70.0) for n in (7, 5)]
    expected = twin_illumination.factor(FACTS, *spot)
    assert expected == pytest.approx((9.25**2 / 3.81) / (36.1**2 / 14.9), rel=1e-9)
    assert at_7 / at_5 == pytest.approx(expected, rel=1e-6)


def test_the_tem_beam_and_the_screen_read_follow_it_too() -> None:
    twin = TwinMicroscope(TwinBackendConfig(seed=1))
    twin.set_optical_mode(OpticalMode.TEM)
    twin.set_column_valves(True)
    twin.set_screen_inserted(True)
    before = twin.measure_screen_current()
    assert before == pytest.approx(twin._config.tem.optics.beam_current_a)
    twin.set_spot_size_index(7)  # from the default spot 5
    assert twin.measure_screen_current() == pytest.approx(before * 9.25 / 36.1, rel=1e-6)


def test_the_declared_current_holds_where_the_door_set_it() -> None:
    twin = trial_twin()
    twin.set_spot_size_index(6)
    twin.set_probe_current(50 * PA)
    assert twin.current_probe_current() == pytest.approx(50 * PA)
    twin.set_spot_size_index(5)  # from there, the table's step back
    assert twin.current_probe_current() == pytest.approx(50 * PA * 36.1 / 18.2, rel=1e-6)


def test_a_register_set_puts_its_spot_and_c2_on() -> None:
    twin = trial_twin()
    gui = TwinGuiServer(microscope=twin, steps=1)
    gui("load_feg_register", {"register": "80kV-STEM", "go": True})
    assert twin.get_spot_size_index() == 5 and twin.get_aperture("C2").selected == "50"
    assert twin.current_probe_current() == pytest.approx(87.5 * PA * (50 / 70) ** 2, rel=1e-9)
    gui("load_feg_register", {"register": "300kV-STEM", "go": True})
    assert twin.current_probe_current() == pytest.approx(87.5 * PA)


def test_with_the_model_off_the_declared_current_whatever_the_condenser() -> None:
    twin = TwinMicroscope(TwinBackendConfig(seed=1, models={"illumination_current": False}))
    declared = twin.current_probe_current()
    twin.set_spot_size_index(9)
    twin.set_aperture("C2", "50")
    assert twin.current_probe_current() == declared


# -- the probe's semi-angle follows C2 (the model illumination_alpha) ---------------------------


def test_the_probe_semi_angle_follows_the_c2_aperture() -> None:
    twin = trial_twin()
    assert twin.current_alpha_rad() == pytest.approx(30e-3)  # C2 70, the world's declared
    for c2, mrad in (("50", 21.43), ("150", 64.29), ("20", 8.57), ("70", 30.0)):
        twin.set_aperture("C2", c2)
        assert twin.current_alpha_rad() * 1e3 == pytest.approx(mrad, abs=0.01)
        assert twin_raster.probe_optics(twin._probe_config())[1] == twin.current_alpha_rad()
    off = TwinMicroscope(TwinBackendConfig(seed=1, models={"illumination_alpha": False}))
    off.set_aperture("C2", "50")
    assert off.current_alpha_rad() == off._config.aperture_rad


def test_the_looks_disc_shrinks_with_the_semi_angle_and_keeps_its_scale() -> None:
    twin = trial_twin()
    centre(twin, *mid(twin._sample.lamella_parts()[0]["window"]))
    twin.set_screen_inserted(True)
    twin.set_detector_inserted("HAADF", False)
    twin.set_column_valves(True)
    twin.unblank_beam()
    look = CameraSettings(camera="Flucam", exposure_s=1.0)
    lit = {}
    for c2 in ("70", "50"):
        twin.set_aperture("C2", c2)
        data = np.asarray(twin.acquire_camera(look).data, dtype=float)
        lit[c2] = int((data > 0.5 * np.percentile(data, 99.5)).sum())
    assert lit["50"] / lit["70"] == pytest.approx((50 / 70) ** 2, rel=0.03)


def test_the_wave_paths_renderer_takes_the_semi_angle_and_records_it() -> None:
    twin = TwinMicroscope(
        TwinBackendConfig(
            physics="wave", sample="mos2", seed=42, supercell=(3, 2), rotation_rad=0.0,
            vacancy_fraction=0.0, ht_v=80e3, aperture_rad=30e-3, smatrix_interpolation=2,
            camera_length_m=0.270,
        )
    )  # fmt: skip
    twin.set_column_valves(True)
    twin.set_aperture("C2", "70")  # from the default world's C2 150
    frame = twin.acquire_diffraction(DiffractionSettings(camera="EMPAD", exposure_s=1e-4))
    alpha = 30e-3 * 70 / 150
    assert frame.metadata.extra["aperture_rad"] == pytest.approx(alpha)
    assert twin._wave is not None and twin._wave._config.aperture_rad == pytest.approx(alpha)


def test_the_gun_lens_is_a_named_control_as_autoscript_has_it() -> None:
    # AutoScript's source.field_emission_gun.gun_lens_value.
    twin = trial_twin()
    assert "gun_lens" in twin._available_controls()
    assert twin.get_control_value("gun_lens") == 2.0
    twin.set_control_value("gun_lens", 1.0)
    assert twin.get_gun_lens() == 1.0
    # Lower is more current: the table's GL 4-6 segment extended to GL 1.
    assert twin.current_probe_current() == pytest.approx(87.5 * PA * 136.14 / 87.46, rel=1e-3)
    with pytest.raises(AdapterError):
        twin.set_control_value("gun_lens", 0.5)
