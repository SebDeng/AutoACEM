"""Shared pieces of the compute-plane tests: a twin 4D set, a fake PtyRAD, a local config.

Not a test module (no ``test_`` prefix); imported by the compute tests, which
pytest makes possible by putting ``tests/`` on ``sys.path``.
"""

from __future__ import annotations

import sys
from pathlib import Path

from autoacem.adapters.twin import TwinMicroscope
from autoacem.compute.config import ComputeConfig, KindConfig
from autoacem.config import TwinBackendConfig
from autoacem.events import EventBus
from autoacem.instrument.types import FourDSettings
from autoacem.plans import Acquire4D
from autoacem.plans.driver import PlanDriver
from autoacem.recipes.engine import RecipeContext
from autoacem.session import Session

PY = sys.executable.replace("\\", "/")

#: A stand-in for ``ptyrad run <params>``: reads the exporter's YAML, prints
#: PtyRAD's own progress lines and writes a ``model_iter*.hdf5`` in the layout
#: ``tests/test_empad_export.py`` pins. ``--fail`` exits 7 after one line.
FAKE_PTYRAD = '''
import sys, os, yaml, numpy as np, h5py
params = yaml.safe_load(open(sys.argv[1]))
init = params["init_params"]
n_scan = init["meas_params"]["shape"][0]
side = int(round(n_scan ** 0.5))
niter = int(params["recon_params"].get("NITER", 10))
out = params["recon_params"]["output_dir"]
if "--fail" in sys.argv:
    print("Iter: 1, Total Loss: 0.9, loss_single: 0.9")
    sys.exit(7)
for i in range(1, niter + 1):
    print(f"Iter: {i}, Total Loss: {1.0 / i:.4f}, loss_single: {1.0 / i:.4f}, in 0.01 sec", flush=True)
run = os.path.join(out, "fake_run")
os.makedirs(run, exist_ok=True)
rng = np.random.default_rng(1)
ny = nx = side * 4
with h5py.File(os.path.join(run, f"model_iter{niter:04d}.hdf5"), "w") as fh:
    fh["optimizable_tensors/obja"] = rng.random((1, 1, ny, nx), dtype=np.float32)
    fh["optimizable_tensors/objp"] = rng.random((1, 1, ny, nx), dtype=np.float32)
    fh["optimizable_tensors/probe"] = (rng.random((2, 8, 8)) + 1j * rng.random((2, 8, 8))).astype(np.complex64)
    fh["optimizable_tensors/probe_pos_shifts"] = np.zeros((n_scan, 2), dtype=np.float32)
    fh["model_attributes/crop_pos"] = np.zeros((n_scan, 2), dtype=np.int32)
    fh["model_attributes/N_scan_slow"] = np.int32(side)
    fh["model_attributes/N_scan_fast"] = np.int32(side)
    fh["model_attributes/dx"] = np.float32(0.25)
    fh["model_attributes/dk"] = np.float32(0.04)
    fh["model_attributes/lambd"] = np.float32(0.04176)
    fh["model_attributes/scan_affine"] = np.bytes_(b"__NONE__")
    fh["model_attributes/slice_thickness"] = np.float32(12.0)
    fh["avg_losses/loss_single"] = np.float64(1.0 / niter)
    fh["niter"] = np.int64(niter)
open(os.path.join(run, "20260101_ptyrad_log.txt"), "w").write("fake log\\n")
print(f"### Finished {niter} iterations ###")
'''


def wave_config() -> TwinBackendConfig:
    return TwinBackendConfig(
        physics="wave",
        sample="mos2",
        seed=42,
        supercell=(3, 2),
        rotation_rad=0.0,
        vacancy_fraction=0.0,
        ht_v=80e3,
        aperture_rad=21.3e-3,
        camera_length_m=0.270,
        smatrix_interpolation=2,
    )  # type: ignore[arg-type]


def store_fourd(root: Path, *, events: EventBus | None = None) -> tuple[Session, str]:
    """A scratch session at ``root`` holding one 4x4 twin 4D set; returns it and the key."""
    bus = events or EventBus()
    session = Session.scratch(root, events=bus)
    twin = TwinMicroscope(wave_config())
    twin.set_field_of_view(4 * 0.5396e-10)
    twin.set_defocus(-7.5e-9)
    ctx = RecipeContext(
        microscope=twin, datastore=session.datastore, events=bus, data_keys=[], recipe_name="t"
    )

    def plan():
        return (
            yield Acquire4D(settings=FourDSettings(camera="EMPAD", size_px=4, dwell_time_s=1e-3))
        )

    result = PlanDriver(ctx).drive(plan())
    return session, result.key


def local_compute_config(tmp_path: Path, *, fail: bool = False, poll_s: float = 0.2) -> ComputeConfig:
    """A ``kind: local`` compute block whose ``ptyrad`` command is the fake above."""
    fake = tmp_path / "fake_ptyrad.py"
    fake.parent.mkdir(parents=True, exist_ok=True)
    fake.write_text(FAKE_PTYRAD)
    extra = " --fail" if fail else ""
    return ComputeConfig(
        kind="local",
        remote_root=str(tmp_path / "cluster"),
        poll_s=poll_s,
        kinds={
            "ptyrad": KindConfig(
                command=f'"{PY}" "{fake.as_posix()}" {{params}}{extra}', walltime_minutes=5
            )
        },
    )
