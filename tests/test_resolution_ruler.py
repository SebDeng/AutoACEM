"""The resolution ruler: an untwisted bilayer whose top layer is shifted by a known vector."""

from __future__ import annotations

import numpy as np
import pytest
from pydantic import ValidationError

from autoacem.adapters.twin_samples import AtomicSample
from autoacem.config import SampleSpec, TwinBackendConfig
from autoacem.physics.wave.structure import twisted_bilayer


def test_the_untwisted_cell_stacks_every_column_on_its_partner() -> None:
    crystal = twisted_bilayer("mos2", "ws2", 1, 0)
    assert len(crystal.numbers) == 12 and crystal.metadata["moire_cells"] == 1
    assert crystal.metadata["twist_rad"] == 0.0 and crystal.metadata["family"] == "R"
    assert crystal.cell_a == pytest.approx((3.16, 3.16 * np.sqrt(3.0)))
    mid = 0.5 * (crystal.z_min_a + crystal.z_max_a)
    top = crystal.positions_a[:, 2] > mid
    bottom_xy = np.round(crystal.positions_a[~top][:, :2], 6)
    top_xy = np.round(crystal.positions_a[top][:, :2], 6)
    assert {tuple(p) for p in top_xy} == {tuple(p) for p in bottom_xy}
    assert crystal.metadata["interlayer_shift_a"] == (0.0, 0.0)


def test_a_shift_moves_the_top_layer_rigidly_and_is_recorded() -> None:
    plain = twisted_bilayer("mos2", "ws2", 1, 0)
    ruler = twisted_bilayer("mos2", "ws2", 1, 0, interlayer_shift_a=(0.13, 0.0))
    mid = 0.5 * (plain.z_min_a + plain.z_max_a)
    top = plain.positions_a[:, 2] > mid
    cell = np.asarray(plain.cell_a)
    shift = (ruler.positions_a[top][:, :2] - plain.positions_a[top][:, :2] + cell / 2) % cell - cell / 2
    np.testing.assert_allclose(shift, np.tile([0.13, 0.0], (top.sum(), 1)), atol=1e-9)
    np.testing.assert_allclose(ruler.positions_a[~top], plain.positions_a[~top])
    assert ruler.metadata["interlayer_shift_a"] == (0.13, 0.0)
    # A twisted cell takes the shift too.
    twisted = twisted_bilayer("mos2", "ws2", 3, 2, interlayer_shift_a=(0.0, 0.05))
    assert twisted.metadata["interlayer_shift_a"] == (0.0, 0.05)
    assert len(twisted.numbers) == len(twisted_bilayer("mos2", "ws2", 3, 2).numbers)
    with pytest.raises(ValueError, match="finite"):
        twisted_bilayer("mos2", "ws2", 1, 0, interlayer_shift_a=(float("nan"), 0.0))
    with pytest.raises(ValueError, match="coprime"):
        twisted_bilayer("mos2", "ws2", 2, 0)



def test_the_spec_and_the_backend_carry_the_ruler() -> None:
    spec = SampleSpec(kind="bilayer", twist=(1, 0), interlayer_shift_pm=(13.0, 0.0), seed=1)
    sample = AtomicSample.from_spec(spec)
    assert sample.crystal.metadata["interlayer_shift_a"] == pytest.approx((0.13, 0.0))
    assert sample.crystal.metadata["twist_rad"] == 0.0
    config = TwinBackendConfig(
        physics="wave", sample="bilayer", twist=(1, 0), interlayer_shift_pm=(20.0, 5.0)
    )
    assert config.sample_spec().interlayer_shift_pm == (20.0, 5.0)
    with pytest.raises(ValidationError, match="bilayer"):
        SampleSpec(kind="mos2", interlayer_shift_pm=(13.0, 0.0))
    with pytest.raises(ValidationError, match="400"):
        SampleSpec(kind="bilayer", twist=(1, 0), interlayer_shift_pm=(500.0, 0.0))
    with pytest.raises(ValidationError, match="coprime"):
        SampleSpec(kind="bilayer", twist=(2, 0))
    with pytest.raises(ValidationError):
        SampleSpec(kind="bilayer", twist=(0, 0))
