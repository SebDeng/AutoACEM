"""Frozen phonons on the twin's diffraction plane: the knob, the record, the 4D gate."""

from __future__ import annotations

import numpy as np
import pytest
from pydantic import ValidationError

from autoacem.adapters.twin import TwinMicroscope
from autoacem.config import PhononConfig, TwinBackendConfig
from autoacem.errors import AdapterError
from autoacem.instrument.types import DiffractionSettings, FourDSettings

_BASE: dict[str, object] = {
    "physics": "wave",
    "sample": "mos2",
    "seed": 42,
    "supercell": (3, 2),
    "rotation_rad": 0.0,
    "vacancy_fraction": 0.0,
    "ht_v": 80e3,
    "aperture_rad": 21.3e-3,
    "camera_length_m": 0.270,
    "smatrix_interpolation": 2,
}


def _twin(**updates: object) -> TwinMicroscope:
    twin = TwinMicroscope(TwinBackendConfig(**{**_BASE, **updates}))  # type: ignore[arg-type]
    twin.set_field_of_view(1e-9)
    twin.set_defocus(0.0)
    return twin


def test_the_knob_is_off_by_default_and_refuses_what_it_cannot_name() -> None:
    assert TwinBackendConfig().phonons.is_still
    assert TwinBackendConfig().phonons.provisional
    assert PhononConfig(rms_pm={"Mo": 0.0}).is_still
    with pytest.raises(ValidationError, match="element symbol"):
        PhononConfig(rms_pm={"Xx": 5.0})
    with pytest.raises(ValidationError, match="0 <= u < 100"):
        PhononConfig(rms_pm={"W": 500.0})
    model = PhononConfig(rms_pm={"W": 5.5, "Se": 6.32}, configurations=4, seed=2).kernel()
    assert model.rms_a == {74: pytest.approx(0.055), 34: pytest.approx(0.0632)}
    assert model.configurations == 4 and model.seed == 2


def test_an_exposure_averages_over_the_configurations_and_says_so() -> None:
    still = _twin()
    warm = _twin(phonons=PhononConfig(rms_pm={"Mo": 6.0, "S": 8.0}, configurations=8, seed=3))
    settings = DiffractionSettings(camera="EMPAD", exposure_s=1.0)
    a = still.acquire_diffraction(settings)
    b = warm.acquire_diffraction(settings)
    # How the renderer summed it is the twin's truth, not the frame's (DESIGN §3.42).
    assert "phonons" not in a.metadata.extra
    assert still.frame_truth(a)["phonons"] == {"configurations": 1, "rms_pm": {}, "seed": 0}
    assert warm.frame_truth(b)["phonons"] == {
        "configurations": 8,
        "rms_pm": {"Mo": 6.0, "S": 8.0},
        "seed": 3,
    }
    yy, xx = np.indices((128, 128))
    corners = np.hypot(yy - 63.5, xx - 63.5) > 64
    # The diffuse background where the still lattice is nearly dark rises; the
    # total is the same beam.
    assert float(b.data[corners].sum()) > 1.02 * float(a.data[corners].sum())
    assert float(b.data.sum()) == pytest.approx(float(a.data.sum()), rel=5e-3)


def test_a_4d_scan_refuses_the_bill_unless_told_to_pay_it() -> None:
    warm = _twin(phonons=PhononConfig(rms_pm={"Mo": 6.0, "S": 8.0}, configurations=4))
    with pytest.raises(AdapterError, match="apply_to_4d"):
        warm.acquire_4d(FourDSettings(camera="EMPAD", size_px=2, dwell_time_s=1e-5))
    paying = _twin(
        phonons=PhononConfig(rms_pm={"Mo": 6.0, "S": 8.0}, configurations=4, apply_to_4d=True)
    )
    series = paying.acquire_4d(
        FourDSettings(camera="EMPAD", size_px=2, dwell_time_s=1e-5)
    ).collect()
    assert len(series) == 4
    assert paying.frame_truth(series.frames[0])["phonons"]["configurations"] == 4
    stream = paying.acquire_4d(FourDSettings(camera="EMPAD", size_px=2, dwell_time_s=1e-5))
    assert "phonon_configurations" not in stream.record  # the truth's, not the series'
    stream.close()
