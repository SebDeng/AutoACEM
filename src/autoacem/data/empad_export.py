"""Export a 4D series in the EMPAD's own on-disk layout, with what a reconstruction needs.

A twin 4D set goes through the same PtyRAD reconstruction as real EMPAD data,
unchanged: the raw layout the EMPAD software writes (float32 frames, each
followed by its two metadata rows), an xml with the fields a reader of the
EMPAD's own metadata looks for, a vendor-style annular-dark-field
tif for calibrating on the lattice, a PtyRAD parameter file
built from the twin's KNOWN calibration, and a truth record for scoring what
comes back. Everything here is a pure function over arrays and paths; the CLI
and the scripts compose them.

Two conventions, stated once. **Mirror**: the real EMPAD's camera frame is
mirrored relative to the scan frame (PtyRAD ``meas_flipT = [1, 0, 0]``);
the twin's is not, so ``mirror=True`` flips every pattern top to
bottom on the way out and the parameter file says so, and ``mirror=False``
exports the twin's own frame so the pipeline's orientation stage can be
tested on a set that is deliberately unmirrored. **Defocus**: PtyRAD's ``C10``
is in ångström with positive C10 = overfocus (its ``init_params`` docstring,
"C10 = -df ... following Kirkland/abtem convention"), and the twin's ``C1 > 0``
is overfocus too (DESIGN §3.13), so ``C10 = c1_m * 1e10`` with no sign flip.
"""

from __future__ import annotations

import json
import struct
import xml.etree.ElementTree as ET
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import h5py
import numpy as np
import yaml

from ..physics.wave.units import wavelength_a

if TYPE_CHECKING:
    from .store import DataStore

#: The EMPAD's active pixels per side, and the rows it actually writes per frame:
#: 128 of pattern and 2 of metadata, which the pipeline treats as a 1024-byte gap.
EMPAD_NPIX = 128
EMPAD_ROWS = 130
EMPAD_GAP_BYTES = (EMPAD_ROWS - EMPAD_NPIX) * EMPAD_NPIX * 4
#: The vendor's default annular dark-field readout (roi 0): centre pixel (64, 64),
#: 23 to 63 px, as the EMPAD software names the file.
ADF_TIF_NAME = "scan_roi0_sum_annulus_x64_y64_ri23_ro63.tif"
ADF_INNER_PX = 23.0
ADF_OUTER_PX = 63.0
ADF_CENTRE_PX = (64.0, 64.0)

_TIFF_SHORT = 3
_TIFF_LONG = 4
_TIFF_FLOAT_SAMPLE = 3


# ---------------------------------------------------------------- raw


def write_empad_raw(path: Path, patterns: Iterable[np.ndarray], *, mirror: bool = False) -> int:
    """Write float32 patterns in scan order, each followed by the EMPAD's two metadata rows.

    The layout the EMPAD software writes and the pipeline memory-maps as
    ``(ny, nx, 130, 128)`` float32: pattern, then 1024 bytes of metadata rows,
    which are zeros here. ``mirror`` flips each pattern top to bottom, the
    real camera's frame relative to the scan (module docstring). Returns the
    number of patterns written.
    """
    gap = np.zeros((EMPAD_ROWS - EMPAD_NPIX, EMPAD_NPIX), dtype=np.float32).tobytes()
    count = 0
    with Path(path).open("wb") as fh:
        for pattern in patterns:
            data = np.asarray(pattern, dtype=np.float32)
            if data.shape != (EMPAD_NPIX, EMPAD_NPIX):
                raise ValueError(
                    f"an EMPAD pattern is {EMPAD_NPIX}x{EMPAD_NPIX}; pattern {count} is {data.shape}"
                )
            if mirror:
                data = data[::-1, :]
            fh.write(np.ascontiguousarray(data).tobytes(order="C"))
            fh.write(gap)
            count += 1
    return count


def read_empad_raw(path: Path, scan_shape: tuple[int, int]) -> np.memmap:
    """Memory-map an EMPAD raw as ``(ny, nx, 130, 128)`` float32, refusing the wrong size."""
    ny, nx = int(scan_shape[0]), int(scan_shape[1])
    expected = ny * nx * EMPAD_ROWS * EMPAD_NPIX * 4
    actual = Path(path).stat().st_size
    if actual != expected:
        raise ValueError(
            f"{path} is {actual} bytes; {ny}x{nx} EMPAD frames of {EMPAD_ROWS}x{EMPAD_NPIX} "
            f"float32 would be {expected}"
        )
    return np.memmap(path, dtype=np.float32, mode="r", shape=(ny, nx, EMPAD_ROWS, EMPAD_NPIX))


# ---------------------------------------------------------------- xml


def empad_xml(
    *,
    name: str,
    raw_file: str,
    high_voltage_v: float,
    nominal_camera_length_m: float,
    exposure_ms: float,
    scan_shape: tuple[int, int],
    fov_m: float,
    timestamp: datetime,
    scan_rotation_deg: float = 0.0,
    spot_size_index: int = 0,
    software_version: str = "AutoACEM twin export",
) -> str:
    """The EMPAD metadata xml, with the fields a reader of the real file looks for.

    Written with the elements the real file has and the values the twin knows;
    ``scale_factor`` is 1.0 and the field of view is the real one, where the
    EMPAD software writes a scaled field and a factor to divide it by.
    """
    ny, nx = int(scan_shape[0]), int(scan_shape[1])
    root = ET.Element("root", name=name)
    ET.SubElement(
        root,
        "timestamp",
        timestamp=f"{timestamp.timestamp():.6f}",
        isoformat=timestamp.replace(tzinfo=None).isoformat(),
    )
    ET.SubElement(root, "software_version").text = software_version
    ET.SubElement(root, "raw_file", filename=raw_file)
    ET.SubElement(root, "exposure_time").text = f"{exposure_ms:g}"
    ET.SubElement(root, "post_exposure_time").text = "0"
    for mode, (res_y, res_x) in (("search", (64, 64)), ("acquire", (ny, nx))):
        scan = ET.SubElement(root, "scan_parameters", mode=mode)
        ET.SubElement(scan, "scan_center_y").text = "0.5"
        ET.SubElement(scan, "scan_center_x").text = "0.5"
        ET.SubElement(scan, "scan_size").text = "1.0"
        ET.SubElement(scan, "scan_resolution_x").text = str(res_x)
        ET.SubElement(scan, "scan_resolution_y").text = str(res_y)
    iom = ET.SubElement(root, "iom_measurements")
    ET.SubElement(iom, "scan_rotation").text = f"{scan_rotation_deg:g}"
    ET.SubElement(iom, "is_column_in_stem_mode").text = "True"
    ET.SubElement(iom, "spot_size_index").text = str(int(spot_size_index))
    fov = ET.SubElement(iom, "full_scan_field_of_view")
    ET.SubElement(fov, "scale_factor").text = "1.0"
    ET.SubElement(fov, "x").text = repr(float(fov_m))
    ET.SubElement(fov, "y").text = repr(float(fov_m))
    ET.SubElement(iom, "nominal_camera_length").text = f"{nominal_camera_length_m:g}"
    ET.SubElement(iom, "high_voltage_state").text = "True"
    ET.SubElement(iom, "high_voltage").text = f"{float(high_voltage_v):.1f}"
    ET.SubElement(iom, "vacuum_state").text = "Ready"
    return ET.tostring(root, encoding="unicode")


# ---------------------------------------------------------------- tiff


def write_float_tiff(path: Path, image: np.ndarray) -> None:
    """A minimal single-strip float32 TIFF: what the vendor writes, without a library.

    Little-endian, uncompressed, one sample per pixel, ``SampleFormat`` IEEE
    float — the ten tags a reader needs, in ascending order as the format
    demands. PIL opens it as mode ``F``; :func:`read_float_tiff` reads it back.
    """
    data = np.ascontiguousarray(np.asarray(image, dtype="<f4"))
    if data.ndim != 2:
        raise ValueError(f"a tif image is 2-D; got shape {data.shape}")
    height, width = data.shape
    entries = [
        (256, _TIFF_LONG, 1, width),
        (257, _TIFF_LONG, 1, height),
        (258, _TIFF_SHORT, 1, 32),
        (259, _TIFF_SHORT, 1, 1),
        (262, _TIFF_SHORT, 1, 1),
        (273, _TIFF_LONG, 1, 0),  # strip offset, patched below
        (277, _TIFF_SHORT, 1, 1),
        (278, _TIFF_LONG, 1, height),
        (279, _TIFF_LONG, 1, data.nbytes),
        (339, _TIFF_SHORT, 1, _TIFF_FLOAT_SAMPLE),
    ]
    ifd_offset = 8
    data_offset = ifd_offset + 2 + 12 * len(entries) + 4
    entries[5] = (273, _TIFF_LONG, 1, data_offset)
    out = bytearray(b"II" + struct.pack("<HI", 42, ifd_offset))
    out += struct.pack("<H", len(entries))
    for tag, kind, count, value in entries:
        if kind == _TIFF_SHORT:
            out += struct.pack("<HHIHH", tag, kind, count, value, 0)
        else:
            out += struct.pack("<HHII", tag, kind, count, value)
    out += struct.pack("<I", 0)
    assert len(out) == data_offset
    out += data.tobytes(order="C")
    Path(path).write_bytes(bytes(out))


def read_float_tiff(path: Path) -> np.ndarray:
    """Read an uncompressed single-sample float32 TIFF (ours, or the vendor's strips)."""
    blob = Path(path).read_bytes()
    if blob[:2] != b"II":
        raise ValueError(f"{path}: only little-endian TIFF is read here")
    magic, ifd = struct.unpack_from("<HI", blob, 2)
    if magic != 42:
        raise ValueError(f"{path}: not a TIFF (magic {magic})")
    (count,) = struct.unpack_from("<H", blob, ifd)
    tags: dict[int, Any] = {}
    for i in range(count):
        tag, kind, n, raw = struct.unpack_from("<HHI4s", blob, ifd + 2 + 12 * i)
        size = 2 if kind == _TIFF_SHORT else 4
        fmt = "<H" if kind == _TIFF_SHORT else "<I"
        if n * size <= 4:
            values = [struct.unpack_from(fmt, raw, size * k)[0] for k in range(n)]
        else:
            (offset,) = struct.unpack_from("<I", raw)
            values = [struct.unpack_from(fmt, blob, offset + size * k)[0] for k in range(n)]
        tags[tag] = values
    width, height = tags[256][0], tags[257][0]
    if tags.get(258, [32])[0] != 32 or tags.get(339, [_TIFF_FLOAT_SAMPLE])[0] != _TIFF_FLOAT_SAMPLE:
        raise ValueError(f"{path}: not a float32 TIFF")
    if tags.get(259, [1])[0] != 1:
        raise ValueError(f"{path}: compressed TIFF is not read here")
    strips = b"".join(
        blob[offset : offset + nbytes] for offset, nbytes in zip(tags[273], tags[279], strict=True)
    )
    return np.frombuffer(strips, dtype="<f4").reshape(height, width).copy()


# ---------------------------------------------------------------- virtual detectors


def annular_mask(
    inner_px: float = ADF_INNER_PX,
    outer_px: float = ADF_OUTER_PX,
    centre_px: tuple[float, float] = ADF_CENTRE_PX,
) -> np.ndarray:
    """The vendor's annulus on the 128 x 128 camera, as a float32 weight."""
    yy, xx = np.indices((EMPAD_NPIX, EMPAD_NPIX))
    radius = np.hypot(yy - centre_px[0], xx - centre_px[1])
    return ((radius >= inner_px) & (radius <= outer_px)).astype(np.float32)


def virtual_adf(
    patterns: Iterable[np.ndarray], *, scan_shape: tuple[int, int], mask: np.ndarray | None = None
) -> np.ndarray:
    """The annular sum of every pattern, laid out as the ``(ny, nx)`` scan image."""
    weight = annular_mask() if mask is None else np.asarray(mask, dtype=np.float32)
    ny, nx = int(scan_shape[0]), int(scan_shape[1])
    out = np.zeros(ny * nx, dtype=np.float64)
    for index, pattern in enumerate(patterns):
        if index >= out.size:
            raise ValueError(f"more patterns than a {ny}x{nx} scan holds")
        out[index] = float(np.sum(np.asarray(pattern, dtype=np.float64) * weight))
    return out.reshape(ny, nx).astype(np.float32)


# ---------------------------------------------------------------- PtyRAD parameters


def save_interval(niter: int, target: int = 50) -> int:
    """The largest divisor of ``niter`` no greater than ``target``.

    PtyRAD writes ``model_iter{N}.hdf5`` only at multiples of ``SAVE_ITERS``
    and not at the end: a 30-iteration run that saves every 50 writes no
    model at all, and a 120-iteration run at 50 would keep iteration
    100 as its last. A divisor makes the
    final iteration a save point whatever ``niter`` is.
    """
    niter = max(1, int(niter))
    for divisor in range(min(max(1, int(target)), niter), 0, -1):
        if niter % divisor == 0:
            return divisor
    return 1


def ptyrad_params(
    *,
    raw_path: str,
    scan_shape: tuple[int, int],
    ht_v: float,
    aperture_rad: float,
    angular_pixel_rad: float,
    c1_m: float,
    scan_step_m: float,
    mirror: bool,
    output_dir: str,
    prefix: str,
    probe_modes: int = 10,
    layers: int = 1,
    slice_thickness_a: float = 12.0,
    niter: int = 600,
    batch: int = 32,
    save_iters: int = 50,
    crop: list[int] | None = None,
    scan_affine: list[float] | None = None,
    compile_model: bool = True,
    positions_file: str | None = None,
) -> dict[str, Any]:
    """A PtyRAD 1.0 parameter set from the twin's known calibration.

    ``positions_file`` names a py4DSTEM-style HDF5 of probe positions
    (:func:`write_py4dstem_positions`); PtyRAD then reads its positions from
    the file instead of simulating a raster, which is how several scans of
    one region become one reconstruction.

    The shape a pipeline generates from a MEASURED calibration, with the
    numbers the twin knows instead: the bright-field radius in pixels is
    ``aperture / angular pixel`` and the scan step is the twin's pitch. The
    file is what lets PtyRAD reconstruct a twin set with no calibration stage
    in between, and what the calibration stage's own answer is checked against.
    """
    ny, nx = int(scan_shape[0]), int(scan_shape[1])
    params: dict[str, Any] = {
        "init_params": {
            "probe_illum_type": "electron",
            "probe_kv": float(ht_v) / 1e3,
            "probe_conv_angle": float(aperture_rad) * 1e3,
            "probe_aberrations": {"C10": float(c1_m) * 1e10},
            "meas_Npix": EMPAD_NPIX,
            "pos_N_scan_slow": ny,
            "pos_N_scan_fast": nx,
            "pos_scan_step_size": round(float(scan_step_m) * 1e10, 4),
            "meas_calibration": {
                "mode": "RBF",
                "value": round(float(aperture_rad) / float(angular_pixel_rad), 2),
            },
            "probe_pmode_max": int(probe_modes),
            "probe_pmode_init_pows": [0.02],
            "obj_Nlayer": int(layers),
            "obj_slice_thickness": float(slice_thickness_a),
            "meas_permute": None,
            "meas_reshape": None,
            "meas_flipT": [1, 0, 0] if mirror else [0, 0, 0],
            "meas_crop": crop,
            "meas_remove_neg_values": {"mode": "clip_neg"},
            "pos_scan_affine": scan_affine,
            **({"pos_source": "py4DSTEM", "pos_params": positions_file} if positions_file else {}),
            "meas_source": "file",
            "meas_params": {
                "path": raw_path,
                "shape": [ny * nx, EMPAD_NPIX, EMPAD_NPIX],
                "offset": 0,
                "gap": EMPAD_GAP_BYTES,
            },
        },
        "model_params": {"detector_blur_std": None},
        "loss_params": {
            "loss_single": {"state": True, "weight": 1.0, "dp_pow": 0.5},
            "loss_sparse": {"state": False, "weight": 0.1, "ln_order": 1},
        },
        "constraint_params": {
            "ortho_pmode": {"start_iter": 1, "step": 1, "end_iter": None},
            "fix_probe_int": {"start_iter": 1, "step": 1, "end_iter": None},
            "obja_thresh": {
                "start_iter": 1,
                "step": 1,
                "end_iter": None,
                "relax": 0,
                "thresh": [0.96, 1.04],
            },
            "objp_postiv": {"start_iter": None, "step": 1, "end_iter": None, "relax": 0},
        },
        "recon_params": {
            "NITER": int(niter),
            "BATCH_SIZE": {"size": int(batch), "grad_accumulation": 1},
            "SAVE_ITERS": save_interval(int(niter), int(save_iters)),
            "output_dir": output_dir,
            "recon_dir_affixes": ["minimal"],
            "prefix_time": False,
            "prefix": prefix,
            "postfix": "",
            "save_result": ["model", "obja", "objp", "probe"],
            "result_modes": {"obj_dim": [2, 3], "FOV": ["crop", "full"], "bit": ["8", "raw"]},
            "selected_figs": ["convergence", "forward", "probe_r_amp", "pos"],
            "copy_params": True,
            "compiler_configs": {"enable": bool(compile_model)},
        },
    }
    if layers > 1:
        params["constraint_params"]["obj_zblur"] = {
            "start_iter": 1,
            "step": 1,
            "end_iter": None,
            "obj_type": "both",
            "kernel_size": 5,
            "std": round(min(1.0, 3.0 / float(slice_thickness_a)), 2),
        }
    return params


def ptyrad_object_pixel_a(ht_v: float, angular_pixel_rad: float) -> float:
    """The object pixel PtyRAD derives from the camera: ``lambda / (N_pix * angular pixel)``, Å."""
    return wavelength_a(ht_v) / (EMPAD_NPIX * float(angular_pixel_rad))


def write_py4dstem_positions(
    path: Path, positions_px: np.ndarray, probe_shape: tuple[int, int] = (EMPAD_NPIX, EMPAD_NPIX)
) -> None:
    """Probe positions as PtyRAD's py4DSTEM loader reads them.

    ``positions_px`` is ``(N, 2)`` in ``(y, x)`` object pixels, probe CENTRES;
    the loader subtracts half the probe window it finds under ``probe``, so a
    placeholder probe of the pattern's shape goes beside them.
    """
    pos = np.asarray(positions_px, dtype=np.float64)
    if pos.ndim != 2 or pos.shape[1] != 2:
        raise ValueError(f"positions_px must be (N, 2), got {pos.shape}")
    with h5py.File(path, "w") as fh:
        fh.create_dataset("positions_px", data=pos.astype(np.float32))
        fh.create_dataset("probe", data=np.zeros((1, *probe_shape), dtype=np.float32))


def dump_ptyrad_params(
    path: Path,
    params: Mapping[str, Any],
    *,
    header: str = "Generated by autoacem.data.empad_export from the twin's known calibration.",
) -> None:
    """Write a parameter set as YAML under a one-line comment saying where its numbers came from."""
    Path(path).write_text(
        f"# {header}\n" + yaml.safe_dump(dict(params), sort_keys=False, default_flow_style=None, width=120)
    )


# ---------------------------------------------------------------- the export


@dataclass(frozen=True)
class ExportReport:
    """Where an exported set went, and what it is."""

    folder: str
    raw: str
    xml: str
    adf: str
    params: str
    truth: str
    positions: str
    scan_shape: tuple[int, int]
    patterns: int
    mirror: bool
    electrons_per_pattern: float
    #: How many scans of the region the raw holds, one after the other.
    scans: int = 1

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def _scan_shape_from_attrs(attrs: Mapping[str, str], count: int) -> tuple[int, int]:
    text = attrs.get("scan_shape")
    if text and "x" in text:
        rows, cols = (int(part) for part in text.split("x"))
        if rows * cols != count:
            raise ValueError(f"the series' scan_shape {text} does not hold its {count} frames")
        return rows, cols
    side = round(count**0.5)
    if side * side != count:
        raise ValueError(f"a series of {count} frames with no scan_shape attribute is not square")
    return side, side


def export_series(
    store: DataStore,
    key: str,
    out_dir: Path,
    *,
    name: str,
    ht_v: float,
    mirror: bool = False,
    probe_modes: int = 10,
    layers: int = 1,
    slice_thickness_a: float = 12.0,
    niter: int = 600,
    ptyrad_output_dir: str | None = None,
    ptyrad_raw_path: str | None = None,
    cluster_folder: str | None = None,
    chunk: int = 64,
    count_electrons: bool = False,
) -> ExportReport:
    """Write one stored 4D series as an EMPAD dataset folder the pipeline can open.

    ``count_electrons`` writes whole electrons instead of the camera's counts:
    ``round((counts - offset) / gain)`` with the frame's own recorded response,
    floored at zero. What an event-driven camera records, and what a low-dose
    set NEEDS before an iterative reconstruction: the twin's EMPAD model clips
    its readout noise at zero, which leaves about 2.5 ADU on every one of the
    16384 pixels — 41 000 ADU per pattern, three times the 14 000 ADU that
    90 real electrons make at 1000 e/Å² — and PtyRAD's forward model has no
    flat pedestal to fit it with, so a low-dose set exported in ADU comes back
    as noise although its counted patterns hold the lattice. At 2.5 × 10⁵
    electrons per pattern the same pedestal is 0.1 % and does not matter. A
    real EMPAD frame carries a dark level of its own, which is for the
    pipeline's dark handling.

    ``out_dir/<name>/`` receives ``scan_x{nx}_y{ny}.raw``, ``<name>.xml``, the
    vendor-named ADF tif, ``ptyrad_params.yaml``, ``truth.json`` and
    ``scan_positions_m.npy`` (the frames' probe positions: the raster as
    commanded, as a column's scan generator knows it; on the twin, where the
    probe really landed is the truth's, ``frame_truth``). ``ht_v`` comes from the caller because a frame does not
    carry the high tension; everything else is read off the series and its
    frames. ``cluster_folder`` is where this dataset folder will live where
    PtyRAD runs: the parameter file then names the raw under it and puts the
    output beside it, unless ``ptyrad_raw_path`` / ``ptyrad_output_dir`` say
    otherwise; with neither, the local paths stand.
    """
    info = store.describe_series(key)
    attrs = store.file_attrs(key)
    if info.count == 0:
        raise ValueError(f"series {key!r} holds no frames")
    if tuple(info.frame_shape) != (EMPAD_NPIX, EMPAD_NPIX):
        raise ValueError(
            f"series {key!r} holds {info.frame_shape} frames; the EMPAD layout is "
            f"{EMPAD_NPIX}x{EMPAD_NPIX}"
        )
    scan_shape = _scan_shape_from_attrs(attrs, info.count)
    ny, nx = scan_shape
    first = store.read_frames(key, 0)[0]
    meta = first.metadata
    extra = meta.extra
    response = dict(extra.get("camera_response", {}))
    if count_electrons and "gain_counts_per_e" not in response:
        raise ValueError(f"series {key!r} records no camera response; cannot count electrons")
    gain = float(response.get("gain_counts_per_e", 1.0))
    offset = float(response.get("offset_counts", 0.0))
    angular_pixel = float(extra["angular_pixel_rad"][1])
    aperture_rad = float(extra["aperture_rad"])
    scan_step_m = float(extra.get("scan_pixel_size_m", meta.field_of_view_m / nx))
    probe_current_a = float(extra.get("probe_current_a", attrs.get("probe_current_a", 0.0)))
    electrons = float(
        attrs.get("electrons_per_pattern", probe_current_a / 1.602176634e-19 * meta.dwell_time_s)
    )

    folder = Path(out_dir) / name
    folder.mkdir(parents=True, exist_ok=True)
    raw_name = f"scan_x{nx}_y{ny}.raw"
    raw_path = folder / raw_name
    if cluster_folder is not None:
        remote = cluster_folder.rstrip("/")
        ptyrad_raw_path = ptyrad_raw_path or f"{remote}/{raw_name}"
        ptyrad_output_dir = ptyrad_output_dir or f"{remote}/output/"

    positions = np.zeros((info.count, 2), dtype=np.float64)
    adf = np.zeros(info.count, dtype=np.float64)
    weight = annular_mask()
    gap = np.zeros((EMPAD_ROWS - EMPAD_NPIX, EMPAD_NPIX), dtype=np.float32).tobytes()
    written = 0
    with raw_path.open("wb") as fh:
        for start in range(0, info.count, max(1, int(chunk))):
            stop = min(info.count, start + max(1, int(chunk)))
            for offset, frame in enumerate(store.read_frames(key, slice(start, stop))):
                index = start + offset
                data = np.asarray(frame.data, dtype=np.float32)
                if count_electrons:
                    data = np.maximum(np.rint((data - offset) / gain), 0.0).astype(np.float32)
                adf[index] = float(np.sum(data.astype(np.float64) * weight))
                position = frame.metadata.extra.get("scan_position_m")
                if position is not None:
                    positions[index] = (float(position[0]), float(position[1]))
                if mirror:
                    data = data[::-1, :]
                fh.write(np.ascontiguousarray(data).tobytes(order="C"))
                fh.write(gap)
                written += 1
    if written != info.count:
        raise ValueError(f"wrote {written} patterns of {info.count}")

    xml_path = folder / f"{name}.xml"
    xml_path.write_text(
        empad_xml(
            name=name,
            raw_file=raw_name,
            high_voltage_v=ht_v,
            nominal_camera_length_m=float(meta.camera_length_m or 0.0),
            exposure_ms=meta.dwell_time_s * 1e3,
            scan_shape=scan_shape,
            fov_m=scan_step_m * nx,
            timestamp=meta.acquired_at
            if meta.acquired_at.tzinfo is not None
            else meta.acquired_at.replace(tzinfo=UTC),
        )
    )
    adf_path = folder / ADF_TIF_NAME
    write_float_tiff(adf_path, adf.reshape(ny, nx).astype(np.float32))

    params_path = folder / "ptyrad_params.yaml"
    dump_ptyrad_params(
        params_path,
        ptyrad_params(
            raw_path=ptyrad_raw_path or str(raw_path),
            scan_shape=scan_shape,
            ht_v=ht_v,
            aperture_rad=aperture_rad,
            angular_pixel_rad=angular_pixel,
            c1_m=float(meta.defocus_m),
            scan_step_m=scan_step_m,
            mirror=mirror,
            output_dir=ptyrad_output_dir or f"output/{name}/",
            prefix=name,
            probe_modes=probe_modes,
            layers=layers,
            slice_thickness_a=slice_thickness_a,
            niter=niter,
        ),
    )
    positions_path = folder / "scan_positions_m.npy"
    np.save(positions_path, positions)

    truth: dict[str, Any] = {
        "name": name,
        "source_series": key,
        "exported_at": datetime.now(UTC).isoformat(),
        "scan_shape": [ny, nx],
        "pattern_shape": [EMPAD_NPIX, EMPAD_NPIX],
        "mirror": mirror,
        "ht_v": float(ht_v),
        "aperture_rad": aperture_rad,
        "angular_pixel_rad": list(extra["angular_pixel_rad"]),
        "max_angle_rad": float(extra["max_angle_rad"]),
        "camera_length_m": meta.camera_length_m,
        "dwell_time_s": meta.dwell_time_s,
        "probe_current_a": probe_current_a,
        "electrons_per_pattern": electrons,
        "scan_step_m": scan_step_m,
        "fov_m": scan_step_m * nx,
        "defocus_c1_m": float(meta.defocus_m),
        # The settings the frames record (DESIGN §3.42): the probe the scan really had is the
        # twin's truth (probe_truth, frame_truth), not the frames'.
        "aberration_settings": dict(extra.get("aberrations", {})),
        "beam_tilt_rad": list(extra.get("beam_tilt_rad", (0.0, 0.0))),
        "camera_response": dict(extra.get("camera_response", {})),
        "counted_electrons": bool(count_electrons),
        "illumination": dict(extra.get("illumination", {})),
        "twin_time_s": extra.get("twin_time_s"),
        # The crystal's turn is the twin's truth; an older series carries it.
        "sample_rotation_rad": (
            None if "sample_rotation_rad" not in attrs else float(attrs["sample_rotation_rad"])
        ),
        "series_attrs": dict(attrs),
        "conventions": {
            "C10": "PtyRAD C10 in angstrom, positive = overfocus, equal to the twin's C1",
            "positions": "scan_positions_m.npy: (x, y) metres per pattern in scan order, the raster as commanded",
            "raw": (
                "float32 patterns in scan order, each followed by 1024 bytes of zero metadata rows"
                + ("; values are whole electrons, counted from the camera's ADU" if count_electrons else "")
            ),
        },
    }
    truth_path = folder / "truth.json"
    truth_path.write_text(json.dumps(truth, indent=2, default=str))
    return ExportReport(
        folder=str(folder),
        raw=str(raw_path),
        xml=str(xml_path),
        adf=str(adf_path),
        params=str(params_path),
        truth=str(truth_path),
        positions=str(positions_path),
        scan_shape=scan_shape,
        patterns=written,
        mirror=mirror,
        electrons_per_pattern=electrons,
    )


def export_joint(
    store: DataStore,
    keys: Sequence[str],
    out_dir: Path,
    *,
    name: str,
    ht_v: float,
    mirror: bool = False,
    probe_modes: int = 10,
    layers: int = 1,
    slice_thickness_a: float = 12.0,
    niter: int = 600,
    ptyrad_output_dir: str | None = None,
    ptyrad_raw_path: str | None = None,
    cluster_folder: str | None = None,
    chunk: int = 64,
    scan_offsets_m: Sequence[tuple[float, float]] | None = None,
) -> ExportReport:
    """Write several stored 4D scans of ONE region as one dataset for a joint reconstruction.

    The scans' patterns go into one raw one after the other, and PtyRAD is
    handed the nominal raster positions of each scan as a positions file, so
    it reconstructs one object and one probe from all of them and refines
    every position: N scans of a drifting region become one set of N times
    the dose whose drift is N independent transients. Every scan must
    share the camera, the scan shape and the pitch. The xml and the ADF tif describe the raw as one
    ``(N * ny) x nx`` scan, which is what the pipeline's readers expect of a
    raw of that size; ``truth.json`` says how many scans there really are.

    ``scan_offsets_m`` is the drift accumulated between the scans, ``(x, y)``
    metres of each scan against the first, as the caller measured it: on a
    column by aligning the scans' ADF images. A frame's ``scan_position_m``
    is the raster as commanded, so without it each scan starts where it was
    commanded to (DESIGN §3.42), and the refinement must find the whole drift.
    """
    if len(keys) == 0:
        raise ValueError("export_joint needs at least one series key")
    infos = [store.describe_series(k) for k in keys]
    attrs0 = store.file_attrs(keys[0])
    shapes = {_scan_shape_from_attrs(store.file_attrs(k), i.count) for k, i in zip(keys, infos, strict=True)}
    if len(shapes) != 1:
        raise ValueError(f"the scans have different shapes {sorted(shapes)}; a joint set needs one")
    (scan_shape,) = shapes
    ny, nx = scan_shape
    for k, i in zip(keys, infos, strict=True):
        if tuple(i.frame_shape) != (EMPAD_NPIX, EMPAD_NPIX):
            raise ValueError(f"series {k!r} holds {i.frame_shape} frames; the EMPAD layout is 128x128")
    first = store.read_frames(keys[0], 0)[0]
    meta = first.metadata
    extra = meta.extra
    angular_pixel = float(extra["angular_pixel_rad"][1])
    aperture_rad = float(extra["aperture_rad"])
    scan_step_m = float(extra.get("scan_pixel_size_m", meta.field_of_view_m / nx))
    probe_current_a = float(extra.get("probe_current_a", attrs0.get("probe_current_a", 0.0)))
    electrons = float(
        attrs0.get("electrons_per_pattern", probe_current_a / 1.602176634e-19 * meta.dwell_time_s)
    )
    scans = len(keys)
    total = scans * ny * nx

    folder = Path(out_dir) / name
    folder.mkdir(parents=True, exist_ok=True)
    raw_name = f"scan_x{nx}_y{scans * ny}.raw"
    raw_path = folder / raw_name
    positions_name = "ptyrad_positions.hdf5"
    ptyrad_positions_path: str | None = None
    if cluster_folder is not None:
        remote = cluster_folder.rstrip("/")
        ptyrad_raw_path = ptyrad_raw_path or f"{remote}/{raw_name}"
        ptyrad_output_dir = ptyrad_output_dir or f"{remote}/output/"
        ptyrad_positions_path = f"{remote}/{positions_name}"

    positions = np.zeros((total, 2), dtype=np.float64)
    adf = np.zeros(total, dtype=np.float64)
    weight = annular_mask()
    gap = np.zeros((EMPAD_ROWS - EMPAD_NPIX, EMPAD_NPIX), dtype=np.float32).tobytes()
    written = 0
    with raw_path.open("wb") as fh:
        for scan, key in enumerate(keys):
            count = ny * nx
            for start in range(0, count, max(1, int(chunk))):
                stop = min(count, start + max(1, int(chunk)))
                for offset, frame in enumerate(store.read_frames(key, slice(start, stop))):
                    index = scan * count + start + offset
                    data = np.asarray(frame.data, dtype=np.float32)
                    adf[index] = float(np.sum(data.astype(np.float64) * weight))
                    position = frame.metadata.extra.get("scan_position_m")
                    if position is not None:
                        positions[index] = (float(position[0]), float(position[1]))
                    if mirror:
                        data = data[::-1, :]
                    fh.write(np.ascontiguousarray(data).tobytes(order="C"))
                    fh.write(gap)
                    written += 1
    if written != total:
        raise ValueError(f"wrote {written} patterns of {total}")

    # The nominal raster of one scan in object pixels, repeated per scan: PtyRAD's
    # initial positions. The drift each scan carried is what the refinement finds.
    dx_a = ptyrad_object_pixel_a(ht_v, angular_pixel)
    step_px = float(scan_step_m) * 1e10 / dx_a
    iy, ix = np.divmod(np.arange(ny * nx), nx)
    raster = np.column_stack([iy * step_px, ix * step_px])  # (y, x)
    # Each scan's raster is offset by where that scan's probe positions sat on
    # average relative to the first scan's, plus the drift ACCUMULATED between
    # scans as the caller measured it (``scan_offsets_m``; on a column from
    # aligning the scans' ADF images). Within a scan the raster is nominal,
    # and the drift inside it is the refinement's to find. Without the
    # between-scan drift a later scan starts pixels away from where its
    # patterns were taken and the refinement never catches up.
    count = ny * nx
    scan_means_m = positions.reshape(scans, count, 2).mean(axis=1)
    if scan_offsets_m is not None:
        measured = np.asarray(scan_offsets_m, dtype=np.float64)
        if measured.shape != (scans, 2):
            raise ValueError(
                f"scan_offsets_m holds {measured.shape}; one (x, y) per scan is ({scans}, 2)"
            )
        scan_means_m = scan_means_m + measured
    offsets_px = (scan_means_m - scan_means_m[0]) * 1e10 / dx_a  # (x, y) metres -> px
    nominal = np.vstack(
        [raster + np.array([offsets_px[k, 1], offsets_px[k, 0]]) for k in range(scans)]
    )
    # PtyRAD does not recentre loaded positions: it sizes its object canvas as
    # 1.2 x (range + probe window) and requires every probe window to lie inside
    # it with its corner at or past zero. Probe CENTRES at the window's half plus
    # a tenth of the canvas margin put the raster in the middle of that canvas.
    span = nominal.max(axis=0) - nominal.min(axis=0)
    margin = 0.1 * (span + EMPAD_NPIX)
    nominal = nominal - nominal.min(axis=0) + EMPAD_NPIX / 2.0 + margin
    write_py4dstem_positions(folder / positions_name, nominal)

    xml_path = folder / f"{name}.xml"
    xml_path.write_text(
        empad_xml(
            name=name,
            raw_file=raw_name,
            high_voltage_v=ht_v,
            nominal_camera_length_m=float(meta.camera_length_m or 0.0),
            exposure_ms=meta.dwell_time_s * 1e3,
            scan_shape=(scans * ny, nx),
            fov_m=scan_step_m * nx,
            timestamp=meta.acquired_at
            if meta.acquired_at.tzinfo is not None
            else meta.acquired_at.replace(tzinfo=UTC),
        )
    )
    write_float_tiff(folder / ADF_TIF_NAME, adf.reshape(scans * ny, nx).astype(np.float32))
    params_path = folder / "ptyrad_params.yaml"
    dump_ptyrad_params(
        params_path,
        ptyrad_params(
            raw_path=ptyrad_raw_path or str(raw_path),
            scan_shape=(scans * ny, nx),
            ht_v=ht_v,
            aperture_rad=aperture_rad,
            angular_pixel_rad=angular_pixel,
            c1_m=float(meta.defocus_m),
            scan_step_m=scan_step_m,
            mirror=mirror,
            output_dir=ptyrad_output_dir or f"output/{name}/",
            prefix=name,
            probe_modes=probe_modes,
            layers=layers,
            slice_thickness_a=slice_thickness_a,
            niter=niter,
            positions_file=ptyrad_positions_path or str(folder / positions_name),
        ),
    )
    positions_path = folder / "scan_positions_m.npy"
    np.save(positions_path, positions)
    truth: dict[str, Any] = {
        "name": name,
        "source_series": list(keys),
        "scans": scans,
        "exported_at": datetime.now(UTC).isoformat(),
        "scan_shape": [ny, nx],
        "pattern_shape": [EMPAD_NPIX, EMPAD_NPIX],
        "mirror": mirror,
        "ht_v": float(ht_v),
        "aperture_rad": aperture_rad,
        "angular_pixel_rad": list(extra["angular_pixel_rad"]),
        "max_angle_rad": float(extra["max_angle_rad"]),
        "camera_length_m": meta.camera_length_m,
        "dwell_time_s": meta.dwell_time_s,
        "probe_current_a": probe_current_a,
        "electrons_per_pattern": electrons,
        "scan_step_m": scan_step_m,
        "fov_m": scan_step_m * nx,
        "defocus_c1_m": float(meta.defocus_m),
        "object_pixel_a": dx_a,
        "positions_file": positions_name,
        "scan_offsets_px_yx": [[float(offsets_px[k, 1]), float(offsets_px[k, 0])] for k in range(scans)],
        "conventions": {
            "raw": "scans one after the other, each in scan order, each pattern followed by the EMPAD's 1024-byte gap",
            "positions_file": "py4DSTEM layout: positions_px (N, 2) as (y, x) probe centres in object pixels, a placeholder probe of the pattern shape",
            "scan_positions_m": "the frames' probe positions, the raster as commanded, in stage-frame metres, all scans concatenated",
            "scan_offsets_px_yx": "each scan's raster against the first: the commanded rasters' difference plus the caller's scan_offsets_m",
        },
    }
    (folder / "truth.json").write_text(json.dumps(truth, indent=2, default=str))
    return ExportReport(
        folder=str(folder),
        raw=str(raw_path),
        xml=str(xml_path),
        adf=str(folder / ADF_TIF_NAME),
        params=str(params_path),
        truth=str(folder / "truth.json"),
        positions=str(positions_path),
        scan_shape=scan_shape,
        patterns=total,
        mirror=mirror,
        electrons_per_pattern=electrons,
        scans=scans,
    )



__all__ = [
    "ADF_TIF_NAME",
    "EMPAD_GAP_BYTES",
    "EMPAD_NPIX",
    "EMPAD_ROWS",
    "ExportReport",
    "annular_mask",
    "dump_ptyrad_params",
    "empad_xml",
    "export_joint",
    "export_series",
    "ptyrad_object_pixel_a",
    "ptyrad_params",
    "read_empad_raw",
    "read_float_tiff",
    "save_interval",
    "virtual_adf",
    "write_empad_raw",
    "write_float_tiff",
    "write_py4dstem_positions",
]
