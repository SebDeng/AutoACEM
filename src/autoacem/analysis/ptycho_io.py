"""Read a PtyRAD reconstruction back into numpy.

PtyRAD 1.0 writes ``model_iter{N}.hdf5`` with the object as amplitude and
phase tensors ``(object modes, layers, ny, nx)``, the probe as complex modes
``(pmode, npix, npix)``, the nominal probe-window origins ``crop_pos`` and the
refined sub-pixel shifts ``probe_pos_shifts``, both in object pixels, and the
calibration it ran with (``dx`` in Å per object pixel, ``dk`` in 1/Å per
detector pixel). This module reads exactly that, as it is stored, and
interprets nothing: the scoring functions decide what a position or a phase
means. The layout is pinned by ``tests/test_empad_export.py``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np

_TENSORS = "optimizable_tensors"
_ATTRIBUTES = "model_attributes"
#: How PtyRAD stores a parameter that was ``None``: a scalar bytes dataset.
_NONE_SENTINEL = b"__NONE__"


@dataclass(frozen=True)
class PtyradResult:
    """One PtyRAD model file, as stored."""

    path: Path
    niter: int
    #: The final total loss: the sum of PtyRAD's averaged loss terms. A run under the
    #: Poisson loss keeps ``loss_single`` at zero and carries the objective in
    #: ``loss_poissn``, so one term is not the figure of merit.
    loss: float
    object_amplitude: np.ndarray
    object_phase: np.ndarray
    probe: np.ndarray
    #: Object pixel, ångström; detector pixel, 1/ångström; wavelength, ångström.
    dx_a: float
    dk_inv_a: float
    wavelength_a: float
    scan_shape: tuple[int, int]
    #: Each probe window's origin in object pixels, nominal, as PtyRAD stores it.
    crop_positions_px: np.ndarray
    #: The refined sub-pixel position shifts in object pixels, as PtyRAD stores them.
    position_shifts_px: np.ndarray
    scan_affine: np.ndarray
    slice_thickness_a: float

    @property
    def phase(self) -> np.ndarray:
        """The first object mode's phase summed over its layers: the 2-D image."""
        return np.asarray(self.object_phase[0], dtype=np.float64).sum(axis=0)

    @property
    def positions_px(self) -> np.ndarray:
        """Nominal origins plus refined shifts, in object pixels."""
        return self.crop_positions_px.astype(np.float64) + self.position_shifts_px.astype(
            np.float64
        )


def _dataset(fh: h5py.File, name: str) -> np.ndarray:
    if name not in fh:
        raise ValueError(f"{fh.filename}: no {name!r} — not a PtyRAD 1.0 model file?")
    return np.asarray(fh[name][()])


def _is_none(value: object) -> bool:
    """PtyRAD writes a ``None`` parameter as the bytes ``__NONE__``."""
    if isinstance(value, bytes):
        return value == _NONE_SENTINEL
    if isinstance(value, np.ndarray) and value.dtype.kind in "OS":
        return value.ndim == 0 and bytes(value.item()) == _NONE_SENTINEL
    return False


def _optional_floats(fh: h5py.File, name: str, default: np.ndarray) -> np.ndarray:
    """A float array that may be absent or PtyRAD's ``None`` sentinel."""
    if name not in fh:
        return default
    raw = fh[name][()]
    if _is_none(raw):
        return default
    return np.asarray(raw, dtype=np.float64)



def _total_loss(fh: h5py.File) -> float:
    """The final total loss: every ``avg_losses`` term summed, else the last ``loss_iters`` total, else NaN."""
    if "avg_losses" in fh:
        group = fh["avg_losses"]
        terms = [float(group[key][()]) for key in group]
        if terms:
            return float(sum(terms))
    if "loss_iters" in fh:
        arr = np.asarray(fh["loss_iters"][()])
        if arr.ndim == 2 and arr.shape[0] and arr.shape[1] >= 2:
            return float(arr[-1, 1])
    return float("nan")

def read_ptyrad_model(path: Path | str) -> PtyradResult:
    """Read a ``model_iter*.hdf5`` PtyRAD writes into a :class:`PtyradResult`."""
    path = Path(path)
    with h5py.File(path, "r") as fh:
        amplitude = _dataset(fh, f"{_TENSORS}/obja")
        phase = _dataset(fh, f"{_TENSORS}/objp")
        probe = _dataset(fh, f"{_TENSORS}/probe")
        shifts = _dataset(fh, f"{_TENSORS}/probe_pos_shifts")
        crop = _dataset(fh, f"{_ATTRIBUTES}/crop_pos")
        rows = int(_dataset(fh, f"{_ATTRIBUTES}/N_scan_slow"))
        cols = int(_dataset(fh, f"{_ATTRIBUTES}/N_scan_fast"))
        loss = _total_loss(fh)
        niter = int(fh["niter"][()]) if "niter" in fh else 0
        # ``pos_scan_affine: null`` in the parameters is stored as the sentinel,
        # and means the identity: no scale, asymmetry, rotation or shear.
        affine = _optional_floats(fh, f"{_ATTRIBUTES}/scan_affine", np.array([1.0, 0.0, 0.0, 0.0]))
        return PtyradResult(
            path=path,
            niter=niter,
            loss=loss,
            object_amplitude=amplitude,
            object_phase=phase,
            probe=probe,
            dx_a=float(_dataset(fh, f"{_ATTRIBUTES}/dx")),
            dk_inv_a=float(_dataset(fh, f"{_ATTRIBUTES}/dk")),
            wavelength_a=float(_dataset(fh, f"{_ATTRIBUTES}/lambd")),
            scan_shape=(rows, cols),
            crop_positions_px=crop,
            position_shifts_px=shifts,
            scan_affine=affine,
            slice_thickness_a=float(_dataset(fh, f"{_ATTRIBUTES}/slice_thickness")),
        )


__all__ = ["PtyradResult", "read_ptyrad_model"]
