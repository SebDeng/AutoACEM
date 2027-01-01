"""The contract every world's MaterialMap keeps (worlds.base), as one reusable check."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np

from autoacem_scene.types import MaterialMap


def check_map(
    mm: MaterialMap, phases: Iterable[str], classes: Iterable[str], signed: Iterable[str] = ()
) -> None:
    """Amounts float32 of the grid's shape, finite, >= 0, all-zero arrays omitted, of the
    world's phases; opaque in [0, 1]; instances with unique 31-bit ids, parents before
    children, unique in-view pixels and weights in (0, 1] (negative only for ``signed``
    classes); footprints (when the map has them) on unique pixels, covering at most
    the open part of a pixel together, holding no more than the map's amounts; an
    instance's own material and a layer's amounts within the map's too."""
    g = mm.grid
    assert mm.opaque.dtype == np.float32 and mm.opaque.shape == g.shape
    assert mm.opaque.min() >= 0.0 and mm.opaque.max() <= 1.0
    assert set(mm.amounts) <= set(phases)
    for key, a in mm.amounts.items():
        assert a.dtype == np.float32 and a.shape == g.shape, key
        assert np.all(np.isfinite(a)), key
        assert a.min() >= -1e-6, key
        assert np.any(a != 0), f"{key}: all-zero arrays must be omitted"
    ids = [i.id for i in mm.instances]
    assert len(ids) == len(set(ids)), "instance ids repeat within a view"
    classes, signed = set(classes), set(signed)
    seen: set[int] = set()
    for inst in mm.instances:
        assert inst.cls in classes, inst.cls
        assert inst.parent_id == 0 or inst.parent_id in seen, (inst.cls, inst.parent_id)
        assert 0 < inst.id < 2**31
        assert inst.pixels.dtype == np.int64 and inst.weights.dtype == np.float32
        assert inst.pixels.size == inst.weights.size > 0
        assert inst.pixels.min() >= 0 and inst.pixels.max() < g.nx * g.ny
        assert np.unique(inst.pixels).size == inst.pixels.size, inst.cls
        assert np.all(inst.weights != 0.0) and np.abs(inst.weights).max() <= 1.0
        assert inst.weights.min() > 0.0 or inst.cls in signed
        seen.add(inst.id)
    footprints = getattr(mm, "footprints", [])
    total = np.zeros(g.nx * g.ny)
    held: dict[str, np.ndarray] = {k: np.zeros(g.nx * g.ny) for k in mm.amounts}
    for fp in footprints:
        assert fp.pixels.dtype == np.int64 and fp.pixels.size == fp.coverage.size
        assert np.unique(fp.pixels).size == fp.pixels.size
        assert fp.coverage.min() > 0.0 and fp.coverage.max() <= 1.0
        for key, a in fp.amounts.items():
            assert key in mm.amounts, key
            assert a.shape == fp.pixels.shape and a.min() >= 0.0
            held[key][fp.pixels] += a
        total[fp.pixels] += fp.coverage
    assert total.max(initial=0.0) <= 1.0 + 1e-4, "footprints overlap within a pixel"
    for key, h in held.items():
        flat = mm.amounts[key].ravel().astype(np.float64)
        assert np.all(h <= flat * (1 + 1e-4) + 1e-3), f"{key}: footprints hold more than the map"
    # an instance's own material (types.Instance.own): one value per pixel, within the map's
    for inst in mm.instances:
        for key, a in (getattr(inst, "own", None) or {}).items():
            assert key in mm.amounts, (inst.cls, key)
            a = np.asarray(a, dtype=np.float64)
            assert a.shape == inst.pixels.shape and np.all(np.isfinite(a)) and a.min() >= 0.0
            flat = mm.amounts[key].ravel().astype(np.float64)[inst.pixels]
            assert np.all(a <= flat * (1 + 1e-4) + 1e-3), f"{inst.cls}: own {key} beyond the map"
    # layers out of the focal plane (worlds.base.Layer): unique pixels, the map's phases,
    # no more than the map holds, valid footprint indices
    for layer in getattr(mm, "layers", []):
        assert np.unique(layer.pixels).size == layer.pixels.size
        assert layer.pixels.min() >= 0 and layer.pixels.max() < g.nx * g.ny
        assert layer.dz_m != 0.0
        for key, a in layer.amounts.items():
            assert key in mm.amounts and a.shape == layer.pixels.shape and a.min() >= 0.0
            flat = mm.amounts[key].ravel().astype(np.float64)[layer.pixels]
            assert np.all(a <= flat * (1 + 1e-4) + 1e-3), f"layer {key} beyond the map"
        assert all(0 <= i < len(footprints) for i in layer.footprints)
