"""Task kinds: what a session may ask the GPU for, by name, never by command line.

A kind knows how to stage its input from the session (``stage``), what the
worker runs on the cluster (``script``, from the site config's template for
that kind), what to bring back (``collect``) and how a finished task becomes
session artifacts (``import_``). The API and the console name a kind and
validate its ``Params``; the command that runs on the node is assembled here
from the site's ``compute.kinds`` block — the same lock the ``Compute``
escape hatch must get before MCP exposure (DESIGN §4.0), applied from day one
because this plane leaves the machine.
"""

from __future__ import annotations

import os
import re
import shutil
from abc import ABC, abstractmethod
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np
import yaml
from pydantic import BaseModel, Field

from ..errors import ComputeError
from ..instrument.types import Frame, FrameMetadata, OpticalMode, StagePosition, utc_now
from .config import KindConfig
from .protocol import INPUT_DIR, OUTPUT_DIR, TaskRecord

if TYPE_CHECKING:
    from ..session import Session

#: The folder name a staged dataset takes under ``input/``.
DATASET = "dataset"
#: PtyRAD 1.0's per-iteration line, as its log writes it:
#: ``Iter: 12, Total Loss: 0.3657, loss_single: …``.
PTYRAD_PROGRESS_REGEX = r"Iter:\s*(?P<iteration>\d+),\s*Total Loss:\s*(?P<loss>[-+0-9.eE]+)"
_MODEL_ITER = re.compile(r"model_iter(\d+)\.hdf5$")


class Kind(ABC):
    name: ClassVar[str]
    title: ClassVar[str]
    Params: ClassVar[type[BaseModel]]
    #: Glob patterns under the task's ``output/`` the client brings back.
    collect: ClassVar[tuple[str, ...]] = ()
    default_progress_regex: ClassVar[str | None] = None

    def niter(self, params: BaseModel) -> int | None:
        return None

    @abstractmethod
    def stage(
        self, params: BaseModel, *, session: Session, task_dir: Path, remote_task_dir: str
    ) -> dict[str, Any]:
        """Write the task's ``input/`` from the session; returns a staging report."""

    def script(
        self,
        params: BaseModel,
        *,
        cfg: KindConfig,
        remote_task_dir: str,
        gpu_index: int = 0,
        n: int = 0,
    ) -> list[str]:
        """The lines the worker runs, from the site's template for this kind."""
        return [
            *cfg.setup,
            cfg.command.format(
                **self.placeholders(params, remote_task_dir=remote_task_dir),
                input=f"{remote_task_dir}/{INPUT_DIR}",
                output=f"{remote_task_dir}/{OUTPUT_DIR}",
                gpu=gpu_index,
                n=n,
            ),
        ]

    def placeholders(self, params: BaseModel, *, remote_task_dir: str) -> dict[str, str]:
        """Kind-specific template fields (``{params}`` for a parameter file)."""
        return {}

    @abstractmethod
    def import_(self, record: TaskRecord, *, session: Session, task_dir: Path) -> dict[str, Any]:
        """Turn the collected ``output/`` into session artifacts; returns the result summary."""


class PtyradKind(Kind):
    """Reconstruct one of the session's 4D series with PtyRAD on the cluster."""

    name = "ptyrad"
    title = "PtyRAD reconstruction"
    collect = ("*model_iter*.hdf5", "*ptyrad_log.txt", "*.log", "*.txt")
    default_progress_regex = PTYRAD_PROGRESS_REGEX

    class Params(BaseModel):
        #: The 4D series in the session's store.
        key: str
        #: Declared, as the scan recipe declares it: a frame does not carry the
        #: high tension and PtyRAD needs it in its parameter file.
        ht_v: float = Field(default=80e3, gt=0.0, json_schema_extra={"unit": "V"})
        #: The real EMPAD's frame is mirrored relative to the scan.
        mirror: bool = True
        probe_modes: int = Field(default=10, ge=1, le=64)
        layers: int = Field(default=1, ge=1)
        slice_thickness_a: float = Field(default=12.0, gt=0.0)
        niter: int = Field(default=600, ge=1)
        count_electrons: bool = False

    def niter(self, params: BaseModel) -> int | None:
        return int(params.niter)  # type: ignore[attr-defined]

    def stage(
        self, params: BaseModel, *, session: Session, task_dir: Path, remote_task_dir: str
    ) -> dict[str, Any]:
        from ..data.empad_export import export_series

        p: PtyradKind.Params = params  # type: ignore[assignment]
        report = export_series(
            session.datastore,
            p.key,
            task_dir / INPUT_DIR,
            name=DATASET,
            ht_v=p.ht_v,
            mirror=p.mirror,
            probe_modes=p.probe_modes,
            layers=p.layers,
            slice_thickness_a=p.slice_thickness_a,
            niter=p.niter,
            cluster_folder=f"{remote_task_dir}/{INPUT_DIR}/{DATASET}",
            ptyrad_output_dir=f"{remote_task_dir}/{OUTPUT_DIR}/",
            count_electrons=p.count_electrons,
        )
        return report.as_dict()

    def placeholders(self, params: BaseModel, *, remote_task_dir: str) -> dict[str, str]:
        return {"params": f"{remote_task_dir}/{INPUT_DIR}/{DATASET}/ptyrad_params.yaml"}

    def source_of(self, record: TaskRecord) -> str | None:
        """What the reconstruction is attributed to: the series key it was staged from."""
        return record.params.get("key")

    def import_(self, record: TaskRecord, *, session: Session, task_dir: Path) -> dict[str, Any]:
        from ..analysis.ptycho_io import read_ptyrad_model

        models = [
            (int(m.group(1)), path)
            for path in (task_dir / OUTPUT_DIR).rglob("model_iter*.hdf5")
            if (m := _MODEL_ITER.search(path.name)) is not None
        ]
        if not models:
            raise ComputeError(f"task {record.task_id}: PtyRAD wrote no model_iter*.hdf5 to collect")
        _niter, model_path = max(models)
        model = read_ptyrad_model(model_path)
        phase = np.asarray(model.phase, dtype=np.float32)
        amplitude = np.asarray(model.object_amplitude[0], dtype=np.float64).prod(axis=0)
        amplitude = np.asarray(amplitude, dtype=np.float32)
        pixel_m = float(model.dx_a) * 1e-10
        ny, nx = phase.shape
        extra: dict[str, Any] = {
            "plane": "reconstruction",
            "kind": self.name,
            "task_id": record.task_id,
            "source_key": self.source_of(record),
            "niter": int(model.niter),
            "loss": float(model.loss),
            "dx_a": float(model.dx_a),
            "dk_inv_a": float(model.dk_inv_a),
            "layers": int(np.asarray(model.object_phase).shape[1]),
            "scan_shape": list(model.scan_shape),
            "model_file": model_path.relative_to(task_dir).as_posix(),
        }

        def frame(data: np.ndarray, detector: str) -> Frame:
            return Frame(
                data=data,
                metadata=FrameMetadata(
                    acquired_at=utc_now(),
                    detector=detector,
                    optical_mode=OpticalMode.STEM,
                    field_of_view_m=pixel_m * nx,
                    pixel_size_m=pixel_m,
                    defocus_m=0.0,
                    dwell_time_s=0.0,
                    stage=StagePosition(),
                    is_beam_blanked=False,
                    extra=dict(extra, component=detector),
                ),
            )

        attrs = {
            "plane": "reconstruction",
            "kind": self.name,
            "task_id": record.task_id,
            "source_key": str(self.source_of(record)),
            "niter": str(int(model.niter)),
            "loss": f"{float(model.loss):.6g}",
            "dx_a": f"{float(model.dx_a):.6g}",
        }
        with session.datastore.open_series("recon", attrs=attrs) as writer:
            writer.append(frame(phase, "ptyrad-phase"))
            writer.append(frame(amplitude, "ptyrad-amplitude"))
            key = writer.key
        return {
            "series_key": key,
            "model_file": extra["model_file"],
            "niter": extra["niter"],
            "loss": extra["loss"],
            "dx_a": extra["dx_a"],
            "shape": [int(ny), int(nx)],
            "layers": extra["layers"],
        }


def _link_or_copy(source: Path, target: Path) -> None:
    """Stage a dataset file: a hard link where the filesystem allows, else a copy.

    Two tasks on one 4.4 GB raw (the two defocus signs) would otherwise hold two
    local copies of it besides the original; the raw is only ever read.
    """
    try:
        os.link(source, target)
    except OSError:
        shutil.copy2(source, target)


class PtyradFolderKind(PtyradKind):
    """Reconstruct a dataset folder as it sits on disk: a real EMPAD set with its parameter file.

    The ``ptyrad`` kind stages a series of the session's store through the
    exporter; a real scan arrives as the EMPAD's own folder, and its
    parameter file is the one ``scripts/reconstruct_empad.py`` wrote from the
    calibration read off the data. Staging copies the folder's files and
    rewrites exactly two things in the parameter file — the raw's path and
    the output folder, which must point at the task on the cluster — plus
    ``SAVE_ITERS``, kept a divisor of ``NITER`` so the final iteration is a
    save point (``data.empad_export.save_interval``). Everything else the
    operator set stays as they set it. The result comes back as a series of
    the session like any ``ptyrad`` task, attributed to the folder's name.
    """

    name = "ptyrad-folder"
    title = "PtyRAD reconstruction of a dataset folder"

    class Params(BaseModel):
        #: A local folder holding the raw and the parameter file.
        folder: str
        #: The parameter file's name inside the folder.
        params: str = "ptyrad_params.yaml"
        #: Overrides the file's ``NITER``; ``SAVE_ITERS`` follows it.
        niter: int | None = Field(default=None, ge=1)

    def _read(self, params: BaseModel) -> tuple[Path, dict[str, Any]]:
        p: PtyradFolderKind.Params = params  # type: ignore[assignment]
        folder = Path(p.folder).expanduser()
        if not folder.is_dir():
            raise ComputeError(f"{folder} is not a folder")
        params_path = folder / p.params
        if not params_path.is_file():
            raise ComputeError(f"{folder} holds no parameter file {p.params!r}")
        doc = yaml.safe_load(params_path.read_text())
        if not isinstance(doc, dict) or "init_params" not in doc or "recon_params" not in doc:
            raise ComputeError(f"{params_path} is not a PtyRAD parameter file (no init_params/recon_params)")
        return folder, doc

    def niter(self, params: BaseModel) -> int | None:
        p: PtyradFolderKind.Params = params  # type: ignore[assignment]
        if p.niter is not None:
            return int(p.niter)
        try:
            _folder, doc = self._read(params)
        except ComputeError:
            return None
        value = doc["recon_params"].get("NITER")
        return int(value) if value is not None else None

    def stage(
        self, params: BaseModel, *, session: Session, task_dir: Path, remote_task_dir: str
    ) -> dict[str, Any]:
        from ..data.empad_export import dump_ptyrad_params, save_interval

        p: PtyradFolderKind.Params = params  # type: ignore[assignment]
        folder, doc = self._read(params)
        init = doc["init_params"]
        recon = doc["recon_params"]
        meas = init.get("meas_params") or {}
        raw_name = Path(str(meas.get("path", ""))).name
        if not raw_name or not (folder / raw_name).is_file():
            raise ComputeError(
                f"{folder / p.params} names the raw {meas.get('path')!r}, which is not a file in {folder}"
            )
        remote_dataset = f"{remote_task_dir}/{INPUT_DIR}/{DATASET}"
        dest = task_dir / INPUT_DIR / DATASET
        dest.mkdir(parents=True, exist_ok=True)
        total = 0
        copied: list[str] = []
        for item in sorted(folder.iterdir()):
            if item.is_file() and item.name != p.params:
                _link_or_copy(item, dest / item.name)
                total += item.stat().st_size
                copied.append(item.name)
        meas["path"] = f"{remote_dataset}/{raw_name}"
        init["meas_params"] = meas
        positions = init.get("pos_params")
        if isinstance(positions, str) and (folder / Path(positions).name).is_file():
            init["pos_params"] = f"{remote_dataset}/{Path(positions).name}"
        recon["output_dir"] = f"{remote_task_dir}/{OUTPUT_DIR}/"
        if p.niter is not None:
            recon["NITER"] = int(p.niter)
        niter = int(recon.get("NITER", 600))
        recon["NITER"] = niter
        recon["SAVE_ITERS"] = save_interval(niter, int(recon.get("SAVE_ITERS") or 50))
        dump_ptyrad_params(
            dest / p.params,
            doc,
            header=f"Staged by autoacem.compute from {folder}: the raw path, the output folder and "
            "SAVE_ITERS point at the task; everything else is as the operator set it.",
        )
        return {
            "folder": str(folder),
            "raw": raw_name,
            "files": copied,
            "bytes": total,
            "niter": niter,
            "save_iters": recon["SAVE_ITERS"],
        }

    def placeholders(self, params: BaseModel, *, remote_task_dir: str) -> dict[str, str]:
        p: PtyradFolderKind.Params = params  # type: ignore[assignment]
        return {"params": f"{remote_task_dir}/{INPUT_DIR}/{DATASET}/{p.params}"}

    def source_of(self, record: TaskRecord) -> str | None:
        folder = record.params.get("folder")
        return Path(str(folder)).name if folder else None


class PtyradRemoteKind(PtyradFolderKind):
    """Reconstruct a dataset that already sits on the cluster: only the parameter file travels.

    A batch of multi-gigabyte EMPAD scans reaches the cluster by rclone or
    straight from the machine that holds it, never through the laptop that
    submits them. The operator's parameter file is local, as for
    ``ptyrad-folder``; staging writes it under the task with the raw left at the
    cluster path it names — or ``raw`` overriding it — the output folder pointing
    at the task and ``SAVE_ITERS`` a divisor of ``NITER``. Nothing else is
    uploaded, so a submission takes seconds whatever the raw's size, and the
    worker reads the raw where it lies.
    """

    name = "ptyrad-remote"
    title = "PtyRAD reconstruction of a dataset on the cluster"

    class Params(BaseModel):
        #: A local PtyRAD parameter file.
        params: str
        #: The raw's absolute path on the cluster; by default the one the file names.
        raw: str | None = None
        #: Overrides the file's ``NITER``; ``SAVE_ITERS`` follows it.
        niter: int | None = Field(default=None, ge=1)

    def _read(self, params: BaseModel) -> tuple[Path, dict[str, Any]]:
        p: PtyradRemoteKind.Params = params  # type: ignore[assignment]
        params_path = Path(p.params).expanduser()
        if not params_path.is_file():
            raise ComputeError(f"{params_path} is not a parameter file")
        doc = yaml.safe_load(params_path.read_text())
        if not isinstance(doc, dict) or "init_params" not in doc or "recon_params" not in doc:
            raise ComputeError(f"{params_path} is not a PtyRAD parameter file (no init_params/recon_params)")
        return params_path.parent, doc

    def stage(
        self, params: BaseModel, *, session: Session, task_dir: Path, remote_task_dir: str
    ) -> dict[str, Any]:
        from ..data.empad_export import dump_ptyrad_params, save_interval

        p: PtyradRemoteKind.Params = params  # type: ignore[assignment]
        params_path = Path(p.params).expanduser()
        _folder, doc = self._read(params)
        init = doc["init_params"]
        recon = doc["recon_params"]
        meas = init.get("meas_params") or {}
        raw = p.raw or meas.get("path")
        if not raw or not str(raw).startswith("/"):
            raise ComputeError(
                f"{params_path}: the raw needs an absolute path on the cluster, got {raw!r}"
            )
        meas["path"] = str(raw)
        init["meas_params"] = meas
        recon["output_dir"] = f"{remote_task_dir}/{OUTPUT_DIR}/"
        if p.niter is not None:
            recon["NITER"] = int(p.niter)
        niter = int(recon.get("NITER", 600))
        recon["NITER"] = niter
        recon["SAVE_ITERS"] = save_interval(niter, int(recon.get("SAVE_ITERS") or 50))
        dest = task_dir / INPUT_DIR / DATASET
        dest.mkdir(parents=True, exist_ok=True)
        dump_ptyrad_params(
            dest / params_path.name,
            doc,
            header=f"Staged by autoacem.compute from {params_path}: the raw stays on the cluster at "
            "the path named here, the output folder and SAVE_ITERS point at the task; everything "
            "else is as the operator set it.",
        )
        return {
            "params": str(params_path),
            "raw": str(raw),
            "niter": niter,
            "save_iters": recon["SAVE_ITERS"],
        }

    def placeholders(self, params: BaseModel, *, remote_task_dir: str) -> dict[str, str]:
        p: PtyradRemoteKind.Params = params  # type: ignore[assignment]
        return {"params": f"{remote_task_dir}/{INPUT_DIR}/{DATASET}/{Path(p.params).name}"}

    def source_of(self, record: TaskRecord) -> str | None:
        """The dataset's folder name on the cluster, or the parameter file's folder when the raw is implied."""
        raw = record.params.get("raw")
        if raw:
            return Path(str(raw)).parent.name or None
        params = record.params.get("params")
        return Path(str(params)).parent.name if params else None


KINDS: dict[str, Kind] = {
    PtyradKind.name: PtyradKind(),
    PtyradFolderKind.name: PtyradFolderKind(),
    PtyradRemoteKind.name: PtyradRemoteKind(),
}


__all__ = [
    "DATASET",
    "KINDS",
    "PTYRAD_PROGRESS_REGEX",
    "Kind",
    "PtyradFolderKind",
    "PtyradKind",
    "PtyradRemoteKind",
]
