"""One S-matrix per structure/HT/aperture/grid/interpolation, on disk and in memory."""

from __future__ import annotations

import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from autoacem_optics.aberrations import Aberrations
from autoacem_optics.wave import cache as cache_module
from autoacem_optics.wave.cache import SMatrixCache, smatrix_key
from autoacem_optics.wave.grid import Grid
from autoacem_optics.wave.smatrix import SMatrix, build_smatrix, reduce
from autoacem_optics.wave.structure import mos2_monolayer, structure_hash


def test_key_is_stable_and_distinguishes_every_input() -> None:
    crystal = mos2_monolayer((2, 2))
    grid = Grid.for_structure(crystal, 80e3, 0.120, multiple_of=2)
    h = structure_hash(crystal)
    k = smatrix_key(h, 80e3, 0.030, grid, 2, 1.0)
    assert len(k) == 24 and k == smatrix_key(h, 80e3, 0.030, grid, 2, 1.0)
    assert k != smatrix_key(h, 200e3, 0.030, grid, 2, 1.0)
    assert k != smatrix_key(h, 80e3, 0.025, grid, 2, 1.0)
    assert k != smatrix_key(h, 80e3, 0.030, grid, 1, 1.0)
    assert k != smatrix_key(
        h, 80e3, 0.030, Grid(grid.nx * 2, grid.ny * 2, grid.lx_a, grid.ly_a), 2, 1.0
    )


def test_the_key_carries_the_layout_version(monkeypatch: pytest.MonkeyPatch) -> None:
    """Version 2 was beams-last, version 3 the headroom band: a revert of either
    would answer a key with waves that no longer mean what it asked for."""
    assert cache_module._CACHE_VERSION == 3
    crystal = mos2_monolayer((2, 2))
    grid = Grid.for_structure(crystal, 80e3, 0.120, multiple_of=2)
    h = structure_hash(crystal)
    key = smatrix_key(h, 80e3, 0.030, grid, 2, 1.0)
    monkeypatch.setattr(cache_module, "_CACHE_VERSION", 1)
    assert smatrix_key(h, 80e3, 0.030, grid, 2, 1.0) != key


def test_cache_round_trips_through_disk_and_memory(tmp_path: Path) -> None:
    crystal = mos2_monolayer((2, 2))
    grid = Grid.for_structure(crystal, 80e3, 0.120, multiple_of=2)
    cache = SMatrixCache(tmp_path / "smatrix", memory_entries=2)
    first = cache.get_or_build(crystal, grid, 80e3, 0.030, interpolation=2)
    assert isinstance(first, SMatrix)
    files = list((tmp_path / "smatrix").glob("*.npz"))
    assert len(files) == 1
    assert cache.get_or_build(crystal, grid, 80e3, 0.030, interpolation=2) is first  # memory hit
    cache.clear_memory()
    again = cache.get_or_build(crystal, grid, 80e3, 0.030, interpolation=2)
    assert again is not first
    assert np.array_equal(again.waves, first.waves)
    assert again.beams.count == first.beams.count and again.window_shape == first.window_shape
    assert again.structure_hash == first.structure_hash and again.aperture_rad == 0.030
    reference = build_smatrix(crystal, grid, 80e3, 0.030, interpolation=2)
    assert np.allclose(again.waves, reference.waves)


def test_memory_only_cache_never_touches_disk(tmp_path: Path) -> None:
    crystal = mos2_monolayer((2, 1))
    grid = Grid.for_structure(crystal, 80e3, 0.120, multiple_of=2)
    cache = SMatrixCache(None)
    sm = cache.get_or_build(crystal, grid, 80e3, 0.030, interpolation=2)
    assert cache.get_or_build(crystal, grid, 80e3, 0.030, interpolation=2) is sm
    assert not list(tmp_path.iterdir())
    with pytest.raises(ValueError, match="memory-only"):
        cache.path_for("x")


def test_a_half_copied_cache_file_is_rebuilt_and_overwritten(tmp_path: Path) -> None:
    crystal = mos2_monolayer((2, 1))
    grid = Grid.for_structure(crystal, 80e3, 0.120, multiple_of=2)
    cache = SMatrixCache(tmp_path)
    first = cache.get_or_build(crystal, grid, 80e3, 0.030, interpolation=2)
    path = cache.path_for(smatrix_key(structure_hash(crystal), 80e3, 0.030, grid, 2, 1.0))
    whole = path.read_bytes()
    path.write_bytes(whole[: len(whole) // 2])  # an S-matrix copied in from HPC, partially
    cache.clear_memory()
    with pytest.warns(RuntimeWarning, match="could not be read"):
        rebuilt = cache.get_or_build(crystal, grid, 80e3, 0.030, interpolation=2)
    reference = build_smatrix(crystal, grid, 80e3, 0.030, interpolation=2)
    assert np.allclose(rebuilt.waves, reference.waves)
    assert np.array_equal(rebuilt.waves, first.waves)
    # The bad file is replaced by a whole one, and no temp is left beside it.
    # (Not a byte comparison: a zip carries the time it was written.)
    assert list(tmp_path.iterdir()) == [path]
    assert path.stat().st_size == len(whole)
    cache.clear_memory()
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # the file on disk must now load without a rebuild
        reloaded = cache.get_or_build(crystal, grid, 80e3, 0.030, interpolation=2)
    assert np.array_equal(reloaded.waves, rebuilt.waves)


def test_the_memory_key_separates_array_backends(tmp_path: Path) -> None:
    crystal = mos2_monolayer((2, 1))
    grid = Grid.for_structure(crystal, 80e3, 0.120, multiple_of=2)
    cache = SMatrixCache(tmp_path)
    on_numpy = cache.get_or_build(crystal, grid, 80e3, 0.030, interpolation=2)
    # A second backend shares the disk file but must not be handed numpy's arrays.
    other = SimpleNamespace(__name__="not_numpy", asarray=np.asarray)
    on_other = cache.get_or_build(crystal, grid, 80e3, 0.030, interpolation=2, xp=other)
    assert on_other is not on_numpy
    assert np.array_equal(on_other.waves, on_numpy.waves)
    assert cache.get_or_build(crystal, grid, 80e3, 0.030, interpolation=2) is on_numpy
    assert len(list(tmp_path.glob("*.npz"))) == 1


def test_the_key_and_the_stored_beams_carry_the_tilt_headroom(tmp_path: Path) -> None:
    """A key that answered for a 30 mrad beam set must not answer for a 50 mrad
    one, and a loaded S-matrix has to know how far its disc may move."""
    crystal = mos2_monolayer((2, 2))
    grid = Grid.for_structure(crystal, 80e3, 0.120, multiple_of=2)
    h = structure_hash(crystal)
    assert smatrix_key(h, 80e3, 0.030, grid, 2, 1.0) == smatrix_key(
        h, 80e3, 0.030, grid, 2, 1.0, 0.0
    )
    assert smatrix_key(h, 80e3, 0.030, grid, 2, 1.0) != smatrix_key(
        h, 80e3, 0.030, grid, 2, 1.0, 0.020
    )
    cache = SMatrixCache(tmp_path)
    built = cache.get_or_build(crystal, grid, 80e3, 0.030, interpolation=2, tilt_headroom_rad=0.020)
    cache.clear_memory()
    loaded = cache.get_or_build(
        crystal, grid, 80e3, 0.030, interpolation=2, tilt_headroom_rad=0.020
    )
    assert loaded.tilt_headroom_rad == 0.020
    assert loaded.beams.headroom_rad == 0.020
    assert loaded.beams.aperture_rad == pytest.approx(0.030)
    assert loaded.beams.tilt_quantum_rad == pytest.approx(built.beams.tilt_quantum_rad)
    # One quantum is 13.2 mrad on this 2 x 2 cell at f = 2, so it is the
    # smallest tilt that moves the disc at all and it is inside the headroom.
    step = built.beams.tilt_quantum_rad[0]
    assert loaded.beams.at_tilt((step, 0.0)).tilt_rad == pytest.approx((step, 0.0))
    # Which is the point of storing them: a warm cache has to be as tiltable as
    # a fresh build, and the windows it reduces have to be the same windows.
    positions = np.array([[0.0, 0.0], [1.1, 2.3]])
    fresh, _ = reduce(built, positions, Aberrations(c1_m=20e-9), tilt_rad=(step, 0.0))
    warm, _ = reduce(loaded, positions, Aberrations(c1_m=20e-9), tilt_rad=(step, 0.0))
    assert np.array_equal(np.asarray(fresh), np.asarray(warm))
