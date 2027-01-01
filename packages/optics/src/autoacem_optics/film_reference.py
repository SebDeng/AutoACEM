"""Empirical low-mag Au geometry, separated from screenshot intensity/noise.

These finite fields are independent observations, not a stitched specimen.
The signed distances locate a threshold contour of a screen image; they are
not atomic coordinates, thickness or a deconvolution of the original probe.
"""

import hashlib
import io
import json
from functools import lru_cache
from importlib.resources import files

import numpy as np


@lru_cache(maxsize=3)
def _field(name: str) -> tuple[np.ndarray, float, float]:
    if name not in {"reference_a", "reference_b", "reference_c"}:
        raise ValueError(f"unknown Au morphology {name!r}")
    path = files("autoacem_optics").joinpath("data", f"gold_film_{name}.npz")
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != reference_provenance(name)["fixture_sha256"]:
        raise ValueError(f"{name} geometry digest disagrees with its provenance")
    with np.load(io.BytesIO(payload), allow_pickle=False) as data:
        field = data["signed_distance_nm"].astype(np.float64) * 1e-9
        width, height = data["extent_nm"].astype(float) * 1e-9
    field.setflags(write=False)
    return field, float(width), float(height)


def reference_distance(
    xs: np.ndarray,
    ys: np.ndarray,
    name: str,
    padding_m: float,
) -> np.ndarray:
    """Bilinear signed distance, positive inside Au; bounded reflected halo.

    Reflection only supplies a declared numerical halo around the finite
    reference. Queries beyond that margin fail, preventing a screen-sized
    observation from being silently tiled across an unlimited stage.
    """
    field, width, height = _field(name)
    return sample_distance(field, width, height, xs, ys, padding_m, name)


def sample_distance(field, width, height, xs, ys, padding_m, name):
    """Sample a fixed physical field; shared by observed and synthesized contours."""
    if np.max(np.abs(xs)) > width / 2 + padding_m or np.max(np.abs(ys)) > height / 2 + padding_m:
        raise ValueError(
            f"{name} is a finite {width * 1e9:g} x {height * 1e9:g} nm field "
            f"with {padding_m * 1e9:g} nm reflected padding; reduce the FOV/offset "
            "or choose morphology='procedural' for an unbounded specimen"
        )

    def axis(points: np.ndarray, extent: float, count: int):
        # Reflect about the outer pixel centres, then interpolate. The
        # coordinate arithmetic is independent of the requested viewport.
        coordinate = (points / extent + 0.5) * count - 0.5
        coordinate = np.abs((coordinate + count - 1) % (2 * (count - 1)) - (count - 1))
        index = np.minimum(np.floor(coordinate).astype(int), count - 2)
        return index, coordinate - index

    ix, tx = axis(np.asarray(xs), width, field.shape[1])
    iy, ty = axis(np.asarray(ys), height, field.shape[0])
    top = field[iy[:, None], ix] * (1 - tx) + field[iy[:, None], ix + 1] * tx
    bottom = field[iy[:, None] + 1, ix] * (1 - tx) + field[iy[:, None] + 1, ix + 1] * tx
    return top * (1 - ty[:, None]) + bottom * ty[:, None]


@lru_cache(maxsize=3)
def reference_observed(name: str) -> np.ndarray:
    """Pixels with observed geometry, excluding annotations and infilled borders."""
    _field(name)  # Verify the same resource digest used by reference_distance.
    path = files("autoacem_optics").joinpath("data", f"gold_film_{name}.npz")
    with path.open("rb") as stream, np.load(stream, allow_pickle=False) as data:
        observed = data["observed"].copy()
    observed.setflags(write=False)
    return observed


@lru_cache(maxsize=3)
def reference_provenance(name: str) -> dict:
    """Provenance to archive with each acquired frame (callers must not mutate)."""
    path = files("autoacem_optics").joinpath("data", "gold_film_references.json")
    record = next(r for r in json.loads(path.read_text())["records"] if r["name"] == name)
    return {
        **record,
        "boundary_extension": "reflected numerical halo; not observed specimen",
        "grain_texture": "hypothetical; not recovered from the low-mag screenshot",
    }


__all__ = ["reference_distance", "reference_provenance"]
