"""A moiré-periodic lattice distortion with a known amplitude."""

from __future__ import annotations

import math

import numpy as np
import pytest
from pydantic import ValidationError

from autoacem.adapters.twin_samples import AtomicSample
from autoacem.config import DisplacementSpec, SampleSpec, TwinBackendConfig
from autoacem.physics.wave.structure import (
    Crystal,
    periodic_lattice_distortion,
    structure_hash,
    tmd_monolayer,
    twisted_bilayer,
)

_PERIOD = 17.0
_INTERLAYER = 6.5


def _sheet(xy: np.ndarray, z: float = 0.0, period: float = _PERIOD) -> Crystal:
    """A fake single layer at height ``z`` on a commensurate cell's metadata — a probe of the field."""
    positions = np.column_stack([xy, np.full(len(xy), z)])
    return Crystal(
        np.full(len(xy), 42, dtype=np.int64),
        positions,
        (period, period * math.sqrt(3.0)),
        {"period_a": period, "interlayer_a": _INTERLAYER},
    )


def _field(xy: np.ndarray, **kwargs: object) -> np.ndarray:
    """``u(r)`` for the bottom layer's sign flipped back: what the top layer moves by."""
    sheet = _sheet(xy)
    moved = periodic_lattice_distortion(sheet, **kwargs)  # type: ignore[arg-type]
    return -_unwrapped(moved.positions_a[:, :2] - sheet.positions_a[:, :2], sheet.cell_a)


def _unwrapped(shift: np.ndarray, cell_a: tuple[float, float]) -> np.ndarray:
    """A displacement across the cell's edge comes back wrapped by a period: take it off."""
    cell = np.asarray(cell_a)
    return (shift + cell / 2.0) % cell - cell / 2.0


def test_the_field_is_periodic_with_the_commensurate_cell() -> None:
    rng = np.random.default_rng(5)
    xy = rng.uniform(0.0, _PERIOD, size=(40, 2))
    here = _field(xy, amplitude_a=0.02)
    for shift in ((_PERIOD, 0.0), (0.0, _PERIOD * math.sqrt(3.0)), (_PERIOD, _PERIOD * math.sqrt(3.0))):
        assert _field(xy + np.array(shift), amplitude_a=0.02) == pytest.approx(here, abs=1e-12)
    # and it is not periodic with anything shorter: half a cell moves the field.
    assert not np.allclose(_field(xy + np.array([_PERIOD / 2.0, 0.0]), amplitude_a=0.02), here)


def test_torsional_is_divergence_free_and_longitudinal_is_curl_free() -> None:
    n = 96
    hx, hy = _PERIOD / n, _PERIOD * math.sqrt(3.0) / n
    gx, gy = np.meshgrid(np.arange(n) * hx, np.arange(n) * hy, indexing="ij")
    xy = np.column_stack([gx.ravel(), gy.ravel()])
    for polarisation, vanishing in (("torsional", "div"), ("longitudinal", "curl")):
        u = _field(xy, amplitude_a=1.0, polarisation=polarisation).reshape(n, n, 2)
        # Periodic central differences on the cell — the field is exactly periodic.
        dux_dx = (np.roll(u[..., 0], -1, 0) - np.roll(u[..., 0], 1, 0)) / (2 * hx)
        duy_dy = (np.roll(u[..., 1], -1, 1) - np.roll(u[..., 1], 1, 1)) / (2 * hy)
        duy_dx = (np.roll(u[..., 1], -1, 0) - np.roll(u[..., 1], 1, 0)) / (2 * hx)
        dux_dy = (np.roll(u[..., 0], -1, 1) - np.roll(u[..., 0], 1, 1)) / (2 * hy)
        div = dux_dx + duy_dy
        curl = duy_dx - dux_dy
        scale = max(np.abs(div).max(), np.abs(curl).max())
        assert scale > 0.0
        small, large = (div, curl) if vanishing == "div" else (curl, div)
        assert np.abs(small).max() < 1e-9 * scale
        assert np.abs(large).max() == pytest.approx(scale)


def test_the_amplitude_bounds_the_displacement_and_the_phase_moves_it() -> None:
    rng = np.random.default_rng(9)
    xy = rng.uniform(0.0, _PERIOD, size=(500, 2))
    u = _field(xy, amplitude_a=0.01)
    norms = np.linalg.norm(u, axis=1)
    assert norms.max() <= 3 * 0.01 + 1e-12  # three unit sines
    assert norms.max() > 0.01
    assert not np.allclose(_field(xy, amplitude_a=0.01, phase_rad=1.0), u)
    assert _field(xy, amplitude_a=0.02) == pytest.approx(2.0 * u)


def test_the_top_layer_moves_by_plus_u_and_the_bottom_by_minus_u() -> None:
    crystal = twisted_bilayer("mos2", "ws2", 3, 2)
    moved = periodic_lattice_distortion(crystal, amplitude_a=0.01)
    shift = _unwrapped(moved.positions_a[:, :2] - crystal.positions_a[:, :2], crystal.cell_a)
    assert np.array_equal(moved.positions_a[:, 2], crystal.positions_a[:, 2])
    assert np.array_equal(moved.numbers, crystal.numbers)
    assert moved.cell_a == crystal.cell_a
    # The same field, probed at each atom's own (x, y), as the sheet function gives it.
    probe = _sheet(crystal.positions_a[:, :2], period=crystal.metadata["period_a"])
    probed = -_unwrapped(
        periodic_lattice_distortion(probe, amplitude_a=0.01).positions_a[:, :2]
        - probe.positions_a[:, :2],
        probe.cell_a,
    )
    top = crystal.positions_a[:, 2] > 0.5 * (crystal.z_min_a + crystal.z_max_a)
    assert top.sum() == (~top).sum() == len(crystal.numbers) // 2
    assert shift[top] == pytest.approx(probed[top], abs=1e-12)
    assert shift[~top] == pytest.approx(-probed[~top], abs=1e-12)
    assert structure_hash(moved) != structure_hash(crystal)
    assert moved.metadata["displacement"] == {
        "amplitude_a": 0.01,
        "polarisation": "torsional",
        "phase_rad": 0.0,
        "wavevectors_inv_a": moved.metadata["displacement"]["wavevectors_inv_a"],
    }
    q = np.array(moved.metadata["displacement"]["wavevectors_inv_a"])
    assert q.shape == (3, 2)
    # Three wavevectors of one length — the coincidence lattice's own {100}.
    assert np.linalg.norm(q, axis=1) == pytest.approx(
        np.full(3, 2.0 / (crystal.metadata["period_a"] * math.sqrt(3.0)))
    )
    assert moved.metadata["twist_index"] == (3, 2)


def test_zero_amplitude_is_the_same_object_and_the_refusals_are_by_name() -> None:
    crystal = twisted_bilayer("mos2", "mos2", 3, 2)
    assert periodic_lattice_distortion(crystal, amplitude_a=0.0) is crystal
    with pytest.raises(ValueError, match="polarisation"):
        periodic_lattice_distortion(crystal, amplitude_a=0.01, polarisation="radial")
    with pytest.raises(ValueError, match="amplitude_a"):
        periodic_lattice_distortion(crystal, amplitude_a=-0.01)
    with pytest.raises(ValueError, match="commensurate bilayer"):
        periodic_lattice_distortion(tmd_monolayer("mos2"), amplitude_a=0.01)


def test_the_spec_puts_a_one_picometre_field_on_the_stage_bilayer() -> None:
    plain = SampleSpec(kind="bilayer", layers=("mos2", "ws2"), twist=(3, 2), seed=4)
    displaced = plain.model_copy(update={"displacement": DisplacementSpec(amplitude_pm=1.0)})
    a = AtomicSample.from_spec(plain).crystal
    b = AtomicSample.from_spec(displaced).crystal
    assert b.metadata["displacement"]["amplitude_a"] == pytest.approx(0.01)
    assert b.metadata["displacement"]["polarisation"] == "torsional"
    shift = np.linalg.norm(_unwrapped(b.positions_a[:, :2] - a.positions_a[:, :2], a.cell_a), axis=1)
    assert 0.01 < shift.max() <= 0.03 + 1e-12
    assert structure_hash(a) != structure_hash(b)
    assert "displacement" not in a.metadata
    # The backend config carries it beside the twist, and the default is off.
    config = TwinBackendConfig(
        physics="wave", sample="bilayer", displacement={"amplitude_pm": 1.0}
    )
    assert config.sample_spec().displacement == DisplacementSpec(amplitude_pm=1.0)
    assert TwinBackendConfig(physics="wave", sample="bilayer").sample_spec().displacement is None
    with pytest.raises(ValidationError, match="bilayer"):
        SampleSpec(kind="mos2", displacement=DisplacementSpec(amplitude_pm=1.0))
    with pytest.raises(ValidationError):
        DisplacementSpec(amplitude_pm=-1.0)
    with pytest.raises(ValidationError):
        DisplacementSpec(amplitude_pm=1.0, polarisation="radial")
