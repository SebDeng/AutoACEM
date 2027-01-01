"""One reconstruction, read from a PtyRAD model file or from arrays."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

EMPAD_FRAME = (130, 128)  # the EMPAD writes two rows of metadata under each 128 x 128 frame


@dataclass(frozen=True)
class Recon:
    """Positions are the top-left corners of the probe windows, (y, x) in object px, in scan
    order: the slow index first, the fast index running."""

    phase: np.ndarray
    dx_a: float
    positions: np.ndarray | None = None
    start: np.ndarray | None = None
    scan_shape: tuple[int, int] | None = None
    window_px: int | None = None
    probe: np.ndarray | None = None

    def scan(self) -> tuple[np.ndarray, tuple[int, int], int]:
        """The positions, the scan's shape and the window; a ValueError if the file had none."""
        if self.positions is None or self.scan_shape is None or self.window_px is None:
            raise ValueError("this check needs the scan: positions, scan_shape and window_px")
        if len(self.positions) != self.scan_shape[0] * self.scan_shape[1]:
            raise ValueError(
                f"{len(self.positions)} positions do not fill a scan of {self.scan_shape}"
            )
        return self.positions, self.scan_shape, self.window_px


def flat_phase(obj: np.ndarray) -> np.ndarray:
    """The projected phase: the first object mode, its slices summed."""
    obj = np.asarray(obj, float)
    while obj.ndim > 3:
        obj = obj[0]
    return obj.sum(axis=0) if obj.ndim == 3 else obj


def _from_ptyrad(path: Path) -> Recon:
    import h5py

    with h5py.File(path, "r") as f:

        def get(name: str) -> np.ndarray | None:
            return np.asarray(f[name]) if name in f else None

        phase, dx = get("optimizable_tensors/objp"), get("model_attributes/dx")
        if phase is None or dx is None:
            raise ValueError(f"{path}: no objp or dx, so not a PtyRAD model file")
        start, moved = get("model_attributes/crop_pos"), get("optimizable_tensors/probe_pos_shifts")
        slow, fast = get("model_attributes/N_scan_slow"), get("model_attributes/N_scan_fast")
        window, probe = get("model_attributes/meas_Npix"), get("optimizable_tensors/probe")
    if probe is not None and not np.iscomplexobj(probe):
        probe = probe[..., 0] + 1j * probe[..., 1]
    return Recon(
        phase=flat_phase(phase),
        dx_a=float(dx),
        positions=None
        if start is None
        else start + (0.0 if moved is None else moved.astype(float)),
        start=None if start is None else start.astype(float),
        scan_shape=None if slow is None or fast is None else (int(slow), int(fast)),
        window_px=None if window is None else int(window),
        probe=None if probe is None else probe.reshape(-1, *probe.shape[-2:]),
    )


def _from_npz(path: Path) -> Recon:
    with np.load(path) as z:
        if "phase" not in z or "dx_a" not in z:
            raise ValueError(f"{path}: an .npz needs at least `phase` and `dx_a`")
        get = {k: z[k] for k in z.files}
    shape, window, probe = (get.get(k) for k in ("scan_shape", "window_px", "probe"))
    return Recon(
        phase=flat_phase(get["phase"]),
        dx_a=float(get["dx_a"]),
        positions=get.get("positions"),
        start=get.get("start"),
        scan_shape=None if shape is None else (int(shape[0]), int(shape[1])),
        window_px=None if window is None else int(window),
        probe=None if probe is None else probe.reshape(-1, *probe.shape[-2:]),
    )


def load(path: str | Path, dx_a: float | None = None) -> Recon:
    """A PtyRAD .hdf5, an .npz with the fields of `Recon`, or a bare phase .npy with `dx_a`."""
    path = Path(path)
    if path.suffix == ".npy":
        if dx_a is None:
            raise ValueError(f"{path}: a bare array does not say its pixel; give it (--dx, in A)")
        return Recon(flat_phase(np.load(path)), dx_a)
    return _from_npz(path) if path.suffix == ".npz" else _from_ptyrad(path)


def load_patterns(path: str | Path, scan_shape: tuple[int, int]) -> np.ndarray:
    """The diffraction patterns as (positions, rows, columns), mapped from disk.

    A .npy of three or four axes, or an EMPAD .raw (float32, 130 x 128 a frame).
    """
    path, count = Path(path), scan_shape[0] * scan_shape[1]
    if path.suffix == ".npy":
        data = np.load(path, mmap_mode="r")
        data = data.reshape(-1, *data.shape[-2:])
    else:
        flat = np.memmap(path, dtype=np.float32, mode="r")
        frame = EMPAD_FRAME[0] * EMPAD_FRAME[1]
        if flat.size % frame:
            raise ValueError(f"{path}: not a whole number of EMPAD frames")
        data = flat.reshape(-1, *EMPAD_FRAME)[:, : EMPAD_FRAME[1], :]
    if len(data) != count:
        raise ValueError(f"{path}: {len(data)} patterns, but the scan has {count} positions")
    return data
