"""A spot change moves the probe's focus and astigmatism (DESIGN §3.48, ``twin_spot``)."""

from __future__ import annotations

import pytest

from autoacem.adapters import twin_facts, twin_spot
from autoacem.adapters.twin import TwinMicroscope
from autoacem.config import TwinBackendConfig

_FACTS = twin_facts.resolve(twin_facts.DEFAULT_PRESET)


def _probe(twin: TwinMicroscope) -> tuple[float, complex]:
    truth = twin.probe_truth()
    return truth["C1"][0], complex(*truth["A1"])


def test_a_spot_change_moves_the_probes_focus_and_going_back_restores_it() -> None:
    twin = TwinMicroscope(TwinBackendConfig(seed=1))
    assert twin.get_spot_size_index() == 5
    c1, a1 = _probe(twin)
    focus = twin.get_defocus()
    twin.set_spot_size_index(8)
    c1_8, a1_8 = _probe(twin)
    step = (c1_8 - c1) / 3
    lo, hi = _FACTS.value("spot.c1_shift_nm_per_step")
    assert lo * 1e-9 <= step <= hi * 1e-9
    assert 0.0 < abs(a1_8 - a1) <= 2 * _FACTS.value("spot.a1_scatter_nm") * 1e-9
    assert twin.get_defocus() == focus  # the objective reads its setting: the probe moved under it
    twin.set_spot_size_index(5)
    assert _probe(twin) == pytest.approx((c1, a1), abs=1e-15)


def test_the_gun_lens_moves_the_current_and_nothing_in_the_probe() -> None:
    twin = TwinMicroscope(TwinBackendConfig(seed=1))
    probe, current = _probe(twin), twin.current_probe_current()
    twin.set_gun_lens(1.0)
    assert twin.current_probe_current() > current
    assert _probe(twin) == probe
    twin.set_gun_lens(4.0)
    assert twin.current_probe_current() < current
    assert _probe(twin) == probe


def test_each_world_draws_its_own_slope_and_a_world_repeats_its_own() -> None:
    slopes = {
        seed: TwinMicroscope(TwinBackendConfig(seed=seed))._spot_optics.c1_m_per_step  # type: ignore[union-attr]
        for seed in range(4)
    }
    assert len(set(slopes.values())) == 4
    again = TwinMicroscope(TwinBackendConfig(seed=2))._spot_optics
    assert again == TwinMicroscope(TwinBackendConfig(seed=2))._spot_optics


def test_with_the_model_off_a_spot_change_moves_nothing_in_the_probe() -> None:
    twin = TwinMicroscope(TwinBackendConfig(seed=1, models={twin_spot.MODEL: False}))
    probe = _probe(twin)
    twin.set_spot_size_index(9)
    assert _probe(twin) == probe


def test_a_spot_outside_the_columns_range_is_refused() -> None:
    optics = twin_spot.draw(_FACTS, seed=0)
    assert twin_spot.shift(optics, 5, 5) == (0.0, 0j)
    with pytest.raises(ValueError, match="no spot 12"):
        twin_spot.shift(optics, 12, 5)
