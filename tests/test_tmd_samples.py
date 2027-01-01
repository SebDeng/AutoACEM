"""The dichalcogenide table: four materials, one builder, and Z contrast that follows Z."""

from __future__ import annotations

import math
from typing import get_args

import numpy as np
import pytest
from pydantic import ValidationError

from autoacem.adapters.twin_samples import AtomicSample
from autoacem.config import ATOMIC_SAMPLES, SampleKind, SampleSpec, TwinBackendConfig
from autoacem.physics import Aberrations
from autoacem.physics.wave.detectors import Annular
from autoacem.physics.wave.grid import Grid
from autoacem.physics.wave.lobato import parameters
from autoacem.physics.wave.scan import scan_signal
from autoacem.physics.wave.smatrix import build_smatrix
from autoacem.physics.wave.structure import (
    TMD,
    Crystal,
    mos2_monolayer,
    structure_hash,
    tmd_monolayer,
    with_vacancies,
)
from autoacem.physics.wave.units import wavelength_a

_HT_V = 80e3
_APERTURE_RAD = 30e-3
_BAND_RAD = 0.240
_HAADF = (0.061, 0.200)
_NYQUIST_A = wavelength_a(_HT_V) / (4.0 * _APERTURE_RAD)  # lambda / 4 alpha, the imaging pitch


def _supercell_haadf(crystal: Crystal) -> tuple[np.ndarray, tuple[float, float]]:
    """The whole supercell's HAADF fraction at the Nyquist pitch, and its cell.

    The renderer's own arithmetic, run here directly: a 3 x 2 cell at f = 2 is
    ~0.8 s, which is what keeps this file inside the suite's budget.
    """
    grid = Grid.for_structure(crystal, _HT_V, _BAND_RAD, multiple_of=2)
    smatrix = build_smatrix(crystal, grid, _HT_V, _APERTURE_RAD, interpolation=2)
    lx, ly = crystal.cell_a
    npx = max(4, math.ceil(lx / _NYQUIST_A))
    npy = max(4, math.ceil(ly / _NYQUIST_A))
    xs = np.arange(npx) * (lx / npx)
    ys = np.arange(npy) * (ly / npy)
    positions = np.stack(np.meshgrid(xs, ys, indexing="xy"), axis=-1).reshape(-1, 2)
    signal = scan_signal(smatrix, positions, Aberrations(), Annular(*_HAADF))
    return np.asarray(signal, dtype=np.float64).reshape(npy, npx), (lx, ly)


@pytest.fixture(scope="module")
def haadf() -> dict[str, tuple[np.ndarray, tuple[float, float]]]:
    return {m: _supercell_haadf(tmd_monolayer(m, (3, 2))) for m in ("mos2", "ws2", "mose2", "wse2")}


def test_mos2_monolayer_is_one_row_of_the_table_bit_for_bit() -> None:
    """The name the twin has always used must keep its atoms and their order.

    Not "equivalent": identical. Every S-matrix on disk is keyed by
    structure_hash, and every analytic frame the golden test pins was rendered
    from these coordinates in this sequence.
    """
    for repeats in ((1, 1), (3, 2), (8, 5)):
        built = tmd_monolayer("mos2", repeats)
        legacy = mos2_monolayer(repeats)
        assert np.array_equal(built.numbers, legacy.numbers)
        assert built.positions_a.tobytes() == legacy.positions_a.tobytes()
        assert built.cell_a == legacy.cell_a
        assert structure_hash(built) == structure_hash(legacy)
    # The explicit overrides the old signature carried still reach the builder.
    stretched = mos2_monolayer((1, 1), a_a=3.20, sulfur_height_a=1.70)
    assert stretched.cell_a[0] == pytest.approx(3.20)
    assert stretched.positions_a[:, 2].max() == pytest.approx(1.70)


def test_the_table_carries_the_literature_constants_and_the_kernel_can_scatter_them() -> None:
    assert sorted(TMD) == ["mos2", "mose2", "ws2", "wse2"]
    assert (TMD["mos2"].a_a, TMD["mos2"].metal_z, TMD["mos2"].chalcogen_z) == (3.160, 42, 16)
    assert (TMD["ws2"].a_a, TMD["ws2"].metal_z, TMD["ws2"].chalcogen_z) == (3.153, 74, 16)
    assert (TMD["mose2"].a_a, TMD["mose2"].metal_z, TMD["mose2"].chalcogen_z) == (3.290, 42, 34)
    assert (TMD["wse2"].a_a, TMD["wse2"].metal_z, TMD["wse2"].chalcogen_z) == (3.282, 74, 34)
    assert TMD["mos2"].chalcogen_height_a == 1.59
    assert TMD["ws2"].chalcogen_height_a == 1.57
    assert TMD["mose2"].chalcogen_height_a == 1.67
    assert TMD["wse2"].chalcogen_height_a == 1.67
    # Lobato & Van Dyck cover Z = 1..103, so W and Se need no new data file.
    for z in (16, 34, 42, 74):
        a, b = parameters(z)
        assert len(a) == len(b) == 5


def test_every_material_builds_the_same_orthogonal_cell() -> None:
    for name, tmd in TMD.items():
        crystal = tmd_monolayer(name)
        assert crystal.cell_a == pytest.approx((tmd.a_a, tmd.a_a * math.sqrt(3.0)))
        assert sorted(crystal.numbers.tolist()) == sorted([tmd.metal_z] * 2 + [tmd.chalcogen_z] * 4)
        metal = crystal.positions_a[crystal.numbers == tmd.metal_z]
        chalcogen = crystal.positions_a[crystal.numbers == tmd.chalcogen_z]
        assert np.allclose(metal[:, 2], 0.0)
        assert sorted(np.round(chalcogen[:, 2], 6).tolist()) == pytest.approx(
            [-tmd.chalcogen_height_a] * 2 + [tmd.chalcogen_height_a] * 2
        )
        # Every chalcogen column sits one bond length a/sqrt(3) from a metal column.
        for x, y, _ in chalcogen:
            assert min(np.hypot(metal[:, 0] - x, metal[:, 1] - y)) == pytest.approx(
                tmd.a_a / math.sqrt(3.0), rel=1e-6
            )


def test_an_unknown_material_is_refused_by_name() -> None:
    with pytest.raises(ValueError, match="nbse2"):
        tmd_monolayer("nbse2")


def test_a_heavier_atom_scatters_more_into_the_haadf(
    haadf: dict[str, tuple[np.ndarray, tuple[float, float]]],
) -> None:
    """Rutherford, through the kernel: same structure, heavier atoms, more dark field.

    Measured (3 x 2 cell, 80 kV, 30 mrad, f = 2, a 240 mrad band, HAADF 61-200
    mrad): MoS2 0.004279, WS2 0.006995, MoSe2 0.007651, WSe2 0.010219. Each
    assertion below swaps one site of the table and leaves the other fixed, and
    every threshold sits well inside the measured margin so a PRISM window
    change cannot flip it, and well outside 1.0 so a table typo cannot pass.

    The one ordering deliberately not asserted is MoSe2 > WS2 (measured x 1.09,
    a 9 % gap). It swaps both sites at once, and its sign is not something the
    table implies: per atom and per unit area a Z^1.7 estimate puts WS2 ahead,
    and MoSe2 only wins here because the 200 mrad outer cut clips how much of
    tungsten's wide-angle tail the band actually collects. Pinning it would
    pin the detector band, not the material.
    """
    means = {name: float(image.mean()) for name, (image, _) in haadf.items()}
    assert means["ws2"] > 1.3 * means["mos2"]  # W for Mo, same S2 column (x 1.63)
    assert means["wse2"] > 1.2 * means["ws2"]  # Se2 for S2, same W column (x 1.46)
    assert means["mose2"] > 1.3 * means["mos2"]  # Se2 for S2, same Mo column (x 1.79)
    assert means["wse2"] > 1.15 * means["mose2"]  # W for Mo, same Se2 column (x 1.34)
    assert all(0.0 < value < 0.05 for value in means.values())  # a monolayer, not a foil


def test_the_tables_lattice_constant_is_the_one_in_the_frames_fft(
    haadf: dict[str, tuple[np.ndarray, tuple[float, float]]],
) -> None:
    """The image's dominant low-order periodicity is the {100} rows, not some other bin.

    d = a*sqrt(3)/2, so g = 2/(a*sqrt(3)) — 0.3654 1/A for MoS2 and 0.3518 for
    WSe2. Both sides of the comparison come from the same TMD[name].a_a, so
    this does not check a against an outside standard; what it checks is that
    the rendered frame's strongest reflection is the in-cell honeycomb one and
    lands in the right bin out of the ~65 the cut leaves. The absolute part is
    the cut: 0.45 1/A keeps the second shell (g = 2/a, from 0.609 upward) out,
    so a frame carrying contrast from anything but the lattice — a gradient, a
    single bright column, the supercell edge — would put the peak elsewhere
    and fail.
    """
    for name, (image, (lx, ly)) in haadf.items():
        power = np.abs(np.fft.fft2(image - image.mean()))
        gx = np.fft.fftfreq(image.shape[1], d=lx / image.shape[1])
        gy = np.fft.fftfreq(image.shape[0], d=ly / image.shape[0])
        g = np.hypot(gy[:, None], gx[None, :])
        first_shell = np.where((g > 1e-9) & (g < 0.45), power, 0.0)
        iy, ix = np.unravel_index(int(np.argmax(first_shell)), first_shell.shape)
        assert float(g[iy, ix]) == pytest.approx(
            2.0 / (TMD[name].a_a * math.sqrt(3.0)), rel=1e-6
        ), name


def test_the_config_and_the_stage_reach_the_new_kinds() -> None:
    assert {"ws2", "mose2", "wse2"} <= ATOMIC_SAMPLES
    assert SampleSpec(kind="wse2").is_atomic
    assert TwinBackendConfig(physics="wave", sample="ws2").sample_spec().kind == "ws2"
    with pytest.raises(ValidationError, match="analytic"):
        TwinBackendConfig(physics="analytic", sample="ws2")

    sample = AtomicSample.from_spec(SampleSpec(kind="wse2", seed=1, repeats=(2, 2)))
    assert set(sample.crystal.numbers.tolist()) == {34, 74}
    assert sample.crystal.cell_a[0] == pytest.approx(2 * TMD["wse2"].a_a)


def test_vacancies_take_the_named_chalcogen_not_a_hardcoded_sulfur() -> None:
    """A Se2 column must be removable on WSe2, which a hardcoded Z = 16 could not do."""
    spec = SampleSpec(kind="wse2", seed=3, repeats=(8, 5), vacancy_fraction=0.1)
    sample = AtomicSample.from_spec(spec)
    full = tmd_monolayer("wse2", (8, 5))
    removed = len(full.numbers) - len(sample.crystal.numbers)
    assert removed > 0 and removed % 2 == 0  # a column is both its chalcogens
    assert (sample.crystal.numbers == 74).sum() == (full.numbers == 74).sum()
    # And MoS2 keeps exactly the pattern it had, since S is its own chalcogen.
    assert np.array_equal(
        AtomicSample.from_spec(
            SampleSpec(kind="mos2", seed=3, repeats=(8, 5), vacancy_fraction=0.1)
        ).crystal.positions_a,
        with_vacancies(mos2_monolayer((8, 5)), 0.1, 3).positions_a,
    )


def test_the_table_the_atomic_set_and_the_config_literal_stay_in_step() -> None:
    """AtomicSample.from_spec branches on ``spec.kind in TMD``.

    So a name added to the SampleKind literal and to ATOMIC_SAMPLES but to
    neither TMD nor the graphene/file branches would pass config validation and
    then die on the stage at load time, and a TMD row with no SampleKind member
    could never be asked for at all. One chain keeps all three honest.
    """
    assert set(TMD) <= ATOMIC_SAMPLES <= set(get_args(SampleKind))
