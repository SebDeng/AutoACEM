"""Command-line interface: ``doctor``, ``run``, ``serve``, ``app``, ``console``,
``session``, ``twin``, ``search-lab``, ``launcher``, ``flank-inspector``,
``bench-search``, ``look``, ``trial``.

``doctor`` is the self-check of an installation: it must
never raise, only print "[ OK ]/[FAIL]" lines and return an exit code, so it
stays usable on a half-broken install. Sibling modules are therefore imported
lazily inside each check, never at module import time.
"""

from __future__ import annotations

import argparse
import contextlib
import importlib
import json
import math
import platform
import subprocess
import sys
import tempfile
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, get_args

from .errors import AutoAcemError, ConfigError

if TYPE_CHECKING:
    from .config import SampleSpec, SiteConfig
    from .events import EventBus
    from .session import Session

#: Where the service listens, and where every client-side subcommand looks for
#: it. One constant, because a ``twin sample`` default that drifts from the port
#: ``serve`` binds is a subcommand that never works without ``--url``.
DEFAULT_SERVICE_PORT = 8340
DEFAULT_SERVICE_URL = f"http://127.0.0.1:{DEFAULT_SERVICE_PORT}"

# ---------------------------------------------------------------------------
# doctor
# ---------------------------------------------------------------------------


def _printable(text: str) -> str:
    """Text the active console can actually encode.

    A failing check reports the exception's message, and on a localized Windows
    the OS writes those in the system language, which a cp1252 stdout may not
    encode. The UnicodeEncodeError from ``print`` would escape ``_run_check`` and
    abort the whole doctor run, losing every check after it. The self-check tool has to survive the
    machine it is diagnosing.
    """
    encoding = getattr(sys.stdout, "encoding", None) or "ascii"
    return text.encode(encoding, errors="replace").decode(encoding, errors="replace")


def _report(ok: bool, label: str, detail: str) -> None:
    status = "[ OK ]" if ok else "[FAIL]"
    print(_printable(f"{status} {label} — {detail}"))


def _run_check(label: str, check: Callable[[], str]) -> bool:
    """Run one check; the check returns a detail string or raises."""
    try:
        detail = check()
    except Exception as exc:  # noqa: BLE001 — doctor reports failures, never raises
        _report(False, label, f"{type(exc).__name__}: {exc}")
        return False
    _report(True, label, detail)
    return True


def _check_python() -> str:
    version = platform.python_version()
    # Deliberate runtime check: doctor may run under an un-vetted interpreter
    # (bypassing pip's requires-python), so the version block is live code there.
    if sys.version_info < (3, 11):  # noqa: UP036
        raise RuntimeError(f"found {version}, need >= 3.11")
    return version


def _check_import(module: str) -> Callable[[], str]:
    def check() -> str:
        mod = importlib.import_module(module)
        return f"version {getattr(mod, '__version__', 'unknown')}"

    return check


def _check_config(path: str) -> Callable[[], str]:
    def check() -> str:
        from .config import load_config

        cfg = load_config(path)
        return f"site {cfg.name!r}, backend {cfg.backend.kind!r}, data root {cfg.data.root}"

    return check


def _check_datastore() -> str:
    import numpy as np

    from .data.store import DataStore
    from .instrument.types import Frame, FrameMetadata, OpticalMode, StagePosition, utc_now

    metadata = FrameMetadata(
        acquired_at=utc_now(),
        detector="HAADF",
        optical_mode=OpticalMode.STEM,
        field_of_view_m=2e-6,
        pixel_size_m=2e-6 / 32,
        defocus_m=0.0,
        dwell_time_s=1e-6,
        stage=StagePosition(x=0.0, y=0.0, z=0.0, alpha=0.0, beta=0.0),
        is_beam_blanked=False,
    )
    data = np.arange(32 * 32, dtype=np.uint16).reshape(32, 32)
    frame = Frame(data=data, metadata=metadata)
    # ignore_cleanup_errors: Windows may briefly hold the HDF5 file handle.
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        root = Path(tmp)
        key = DataStore(root).put_frames("doctor", [frame], archival=True)
        # A fresh DataStore has an empty ephemeral tier, forcing the HDF5 read path.
        back = DataStore(root).get_frames(key)
    if len(back) != 1:
        raise RuntimeError(f"stored 1 frame, got {len(back)} back")
    got = back[0]
    if got.data.dtype != data.dtype or not np.array_equal(got.data, data):
        raise RuntimeError("frame data did not survive the HDF5 round trip")
    if got.metadata != metadata:
        raise RuntimeError("frame metadata did not survive the HDF5 round trip")
    return "HDF5 round trip preserved dtype, data, and metadata"


def _check_twin() -> str:
    from .adapters.twin import TwinMicroscope
    from .config import TwinBackendConfig
    from .instrument.types import ScanSettings

    scope = TwinMicroscope(TwinBackendConfig())
    try:
        frames = scope.acquire_stem_frames(ScanSettings(size_px=64, dwell_time_s=1e-6), ["HAADF"])
    finally:
        scope.close()
    if len(frames) != 1:
        raise RuntimeError(f"requested 1 detector, got {len(frames)} frames")
    shape = frames[0].data.shape
    if shape != (64, 64):
        raise RuntimeError(f"expected a (64, 64) frame, got {shape}")
    return f"acquired 64 px HAADF frame, mean {float(frames[0].data.mean()):.1f} counts"


def _check_wave_kernel() -> str:
    """Build a tiny S-matrix and scan it: the kernel imports, runs, and says how fast.

    The numbers are the smallest that still exercise every stage — a 2x2 MoS2
    supercell, a 100 mrad band, interpolation 2, sixteen probe positions — so
    this stays a self-check and not a simulation. What it reports is the one
    fact a fresh machine cannot be told in advance: how long a probe position
    costs here (DESIGN §3.13; a laptop reads 0.07 ms at this size, and a
    real frame is that times its pixel count on a much larger S-matrix).
    """
    import time

    import numpy as np

    from .config import ACEM_DETECTORS
    from .physics import Aberrations
    from .physics.wave.detectors import Annular
    from .physics.wave.grid import Grid
    from .physics.wave.scan import scan_signal
    from .physics.wave.smatrix import build_smatrix
    from .physics.wave.structure import mos2_monolayer

    # The inner angle is the site's own HAADF row rather than a second copy of
    # it here; the outer is the fixture's band, which is all this tiny grid
    # reaches, so it is a property of the check and not of the column.
    haadf = next((d for d in ACEM_DETECTORS if d.name == "HAADF"), None)
    if haadf is None:
        raise RuntimeError("no HAADF row in ACEM_DETECTORS to take an inner angle from")
    crystal = mos2_monolayer((2, 2))
    grid = Grid.for_structure(crystal, 80e3, theta_max_rad=0.100, multiple_of=2)
    smatrix = build_smatrix(crystal, grid, 80e3, 0.030, interpolation=2)
    positions = np.array(
        [
            (x, y)
            for y in np.linspace(0, crystal.cell_a[1], 4, endpoint=False)
            for x in np.linspace(0, crystal.cell_a[0], 4, endpoint=False)
        ]
    )
    started = time.perf_counter()
    inner_rad, _ = haadf.angles_at(haadf.reference_camera_length_m)
    signal = scan_signal(smatrix, positions, Aberrations(), Annular(inner_rad, 0.100))
    per_position_ms = (time.perf_counter() - started) / len(positions) * 1e3
    if signal.shape != (16,) or not np.all(np.isfinite(signal)) or float(signal.max()) <= 0.0:
        raise RuntimeError(f"unexpected HAADF signal {signal!r}")
    return (
        f"{smatrix.beams.count} beams on a {grid.nx}x{grid.ny} grid, "
        f"{per_position_ms:.2f} ms per probe position"
    )


def _check_detector_segments(config_path: str | None = None) -> Callable[[], str]:
    """Print the segment table this run will address, and which rows are guesses.

    A segment name is a detector name (DESIGN §3.15), so this is the list of
    strings a recipe on this machine may write, and the ``provisional`` flags
    are the list of numbers still to be measured on a real column.
    Read like the camera row beside it: with a config
    it is that config's own ``backend.detectors``, because a site file may
    already have replaced the stand-ins, and the line says which table it
    read. Cheap and read-only: no instrument, no S-matrix.
    """

    def check() -> str:
        from .config import ACEM_DETECTORS

        detectors = ACEM_DETECTORS
        source = "shipped default"
        if config_path is not None:
            try:
                from .config import load_config

                backend: object | None = load_config(config_path).backend
            except Exception:  # noqa: BLE001 — an unloadable config is the config check's failure
                backend = None
                # Say WHY this row fell back: a bare "shipped default" beside
                # a --config would read as "your config ships these names",
                # which is the one thing it does not mean.
                source = "shipped default (the given config did not load)"
            configured = getattr(backend, "detectors", None)
            if configured is not None:
                detectors = configured
                source = "this config's"
        names = [name for d in detectors for name in d.segment_names()]
        if not names:
            raise RuntimeError(f"{source}: no detector has a segment to address")
        per_detector = ", ".join(f"{d.name} {len(d.segment_names())}" for d in detectors)
        provisional = [d.name for d in detectors if d.provisional]
        return (
            f"{source}: {len(names)} segment{'' if len(names) == 1 else 's'} "
            f"({per_detector}); "
            f"provisional: {', '.join(provisional) if provisional else 'none'}"
        )

    return check


def _check_cameras(config_path: str | None = None) -> Callable[[], str]:
    """List the camera table this run would use, and say which rows are guesses.

    The angle calibration of every Ronchigram and every 4D pattern the twin
    produces comes from that table, so a fresh machine prints it rather than
    assuming it (DESIGN §3.14). With a config it is that config's own
    ``backend.cameras``, because a site file may already have replaced the
    stand-ins; without one — or on a backend that has no cameras — it is the
    shipped ``ACEM_CAMERAS``, and the line says which. Nothing here is a
    constant in this file. The EMPAD's row is measured and prints its angular
    pixel and response; the Flucam's and BM-Ceta's maximum angles are
    provisional stand-ins, and a camera without a response of its own takes
    the shared noise block's, unmarked here because it is not the camera's
    claim.
    """

    def check() -> str:
        from .config import ACEM_CAMERAS

        cameras = ACEM_CAMERAS
        source = "shipped default"
        if config_path is not None:
            try:
                from .config import load_config

                backend: object | None = load_config(config_path).backend
            except Exception:  # noqa: BLE001 — an unloadable config is the config check's failure
                backend = None
                # Say WHY this row fell back, or the reader takes the shipped
                # table for the one their config names. The config check
                # reports the failure itself; this row must not imply the
                # angles below came from anywhere but the defaults.
                source = "shipped default (the given config did not load)"
            configured = getattr(backend, "cameras", None)
            if configured is not None:
                cameras = configured
                source = "this config's"
        if not cameras:
            # An honest empty is not the shipped table: say the diffraction
            # plane has no camera rather than print rows this run cannot use.
            return f"{source}: no cameras configured, so there is no diffraction plane"
        rows = []
        for camera in cameras:
            _, pixel_x = camera.angular_pixel_at(camera.reference_camera_length_m)
            row = (
                f"{camera.name} {camera.shape[0]}x{camera.shape[1]} to "
                f"{camera.max_angle_rad * 1e3:.1f} mrad at "
                f"{camera.reference_camera_length_m * 1e3:.0f} mm, "
                f"{pixel_x * 1e3:.3f} mrad/px"
                + (" [provisional]" if camera.provisional else "")
            )
            if camera.has_response:
                row += (
                    f", {camera.gain_counts_per_e:.2f} counts/e, offset "
                    f"{camera.offset_counts:.2f}, readout {camera.readout_sigma_counts:.2f}"
                    + (" [response provisional]" if camera.response_provisional else "")
                )
            rows.append(row)
        return f"{source}: " + "; ".join(rows)

    return check


def _check_samples(config_path: str | None = None) -> Callable[[], str]:
    """List the worlds this build can put on the stage, and the film that grows on them.

    Read off ``SampleKind`` and the two frozen sets rather than hand-copied, so
    a world added to the config reaches this row, the console's sample dialog
    and the twin on the same commit. ``mos2`` appears under both headings
    because it genuinely is two worlds — a projected-density grain on the
    analytic path and a multislice lattice on the wave one — and a reader
    choosing a sample needs to know that before ``physics:`` decides it for
    them. The dichalcogenide constants come from the kernel's own table,
    because a lattice constant is where every ring in a diffraction pattern
    lands and the twin must not be printing a second copy of it.

    The contamination growth rate comes from the run's own config when it
    names a twin, because a zero there is a claim about THIS run and not about
    the shipped default (DESIGN §3.16) — the same reading the camera and
    segment rows above make of their tables — and it carries the
    ``provisional`` flag until it has been measured. Cheap and
    read-only: a table lookup, no instrument and no S-matrix.

    The illumination spread and the beam-tilt headroom ride the same reading,
    because they are the two switches that change what the diffraction plane
    MEANS — whether a pattern is one coherent probe or a sum over probe
    states, and whether a tilt moves the disc or only the wavefront (DESIGN
    §3.18) — and an operator reading ``doctor`` should not have to open a YAML
    to find out whether either is on.
    """

    def check() -> str:
        from .config import (
            ANALYTIC_SAMPLES,
            ATOMIC_SAMPLES,
            IlluminationSpread,
            SampleKind,
            TwinContaminationConfig,
            TwinNoiseConfig,
        )
        from .physics.wave.structure import TMD

        kinds = list(get_args(SampleKind))
        wave = [kind for kind in kinds if kind in ATOMIC_SAMPLES]
        analytic = [kind for kind in kinds if kind in ANALYTIC_SAMPLES]
        if not wave or not analytic:
            raise RuntimeError(f"no sample kind reaches one of the two paths: {kinds}")
        # A kind in neither set builds nothing: both config validators refuse
        # it, whichever ``physics`` is asked for, so it is a name the console
        # would offer and the twin would then decline. Loud and red here rather
        # than at the first load_sample.
        stray = [kind for kind in kinds if kind not in (ATOMIC_SAMPLES | ANALYTIC_SAMPLES)]
        if stray:
            raise RuntimeError(
                f"sample kind(s) in neither ATOMIC_SAMPLES nor ANALYTIC_SAMPLES, "
                f"so no world builds them: {', '.join(stray)}"
            )
        growth = TwinContaminationConfig()
        backend_illumination = IlluminationSpread()
        backend_noise = TwinNoiseConfig()
        backend_headroom = 0.0
        source = "shipped default"
        if config_path is not None:
            try:
                from .config import load_config

                backend: object | None = load_config(config_path).backend
            except Exception:  # noqa: BLE001 — an unloadable config is the config check's failure
                backend = None
                # Say WHY this row fell back: a bare "shipped default" beside a
                # --config would read as "your config ships this rate", which
                # is the one thing it does not mean.
                source = "shipped default (the given config did not load)"
            configured = getattr(backend, "contamination", None)
            if configured is not None:
                growth = configured
                source = "this config's"
            # Off the same backend object, and defaulting the same way: a
            # config that names no twin reports the shipped switches.
            backend_illumination = getattr(backend, "illumination", backend_illumination)
            backend_noise = getattr(backend, "noise", backend_noise)
            backend_headroom = float(getattr(backend, "beam_tilt_headroom_rad", 0.0))
        # What ONE EXPOSURE actually sums, which is not `sample_count()`'s
        # default: the smear axis costs `points` when the shutter is open over
        # a sample that is moving, and nothing at all when it is not — so a
        # smear-only illumination on a still stage really is one coherent
        # probe, and on a drifting one it is not. Reading the default here
        # printed "1 probe state(s)" for a config that sums `points`.
        smears = backend_illumination.exposure_smear and backend_noise.drifts_the_sample
        states = backend_illumination.sample_count(smear=smears)
        table = ", ".join(f"{name} {tmd.a_a:g} A" for name, tmd in TMD.items())
        return (
            f"wave: {', '.join(wave)}; analytic: {', '.join(analytic)}; "
            f"TMD a: {table}; "
            f"{source}: contamination growth {growth.growth_a_per_e_per_a2:g} A per e/A^2"
            + (" [provisional]" if growth.provisional else "")
            + f"; illumination {states} probe state(s)"
            + (" [provisional]" if backend_illumination.provisional else "")
            + f"; beam tilt headroom {backend_headroom * 1e3:g} mrad"
        )

    return check


def _check_projected_probe(config_path: str | None) -> Callable[[], str]:
    """Exercise the configured projected probe without opening an instrument."""
    def check() -> str:
        from .config import HybridBackendConfig, TwinBackendConfig, load_config
        from .physics import Aberrations, wavelength_m
        from .physics.gold_film import GoldFilm
        from .physics.physical_probe import physical_probe_kernel

        backend = load_config(config_path).backend if config_path else TwinBackendConfig()
        if not isinstance(backend, (TwinBackendConfig, HybridBackendConfig)):
            return "not a simulated backend"
        physical = backend.physics == "analytic" and (
            backend.projected_probe == "physical"
            or (backend.projected_probe == "auto" and backend.sample == "au_film")
        )
        if not physical:
            return "legacy projected probe or wave optics; physical projected probe not selected"
        # Constructor/schema parity and finite, normalized probes at both
        # reference scales. No microscope, count draw, state write or archive.
        film = GoldFilm(seed=backend.seed, **backend.gold_film.model_dump())
        # Empirical presets need their packaged finite-field resource too;
        # a successful probe calculation alone cannot prove it was installed.
        if film.morphology != "procedural":
            import numpy as np

            film.coverage(np.array([-1e-9, 1e-9]), np.array([-1e-9, 1e-9]))
        options = backend.physical_probe
        for fov, c1 in ((600e-9, 573e-9), (20e-9, 0.0)):
            p = physical_probe_kernel(
                Aberrations(c1_m=c1, c3_m=backend.c3_m, c5_m=backend.c5_m),
                ht_v=backend.ht_v, aperture_rad=backend.aperture_rad,
                pixel_size_m=fov / 512 / options.specimen_supersampling,
                source_fwhm_m=backend.noise.source_fwhm_m,
                defocus_sigma_m=backend.illumination.defocus_spread_m,
                defocus_points=backend.illumination.points,
                tail_radii=options.tail_radii, sampling_factor=options.sampling_factor,
                max_grid_px=options.max_grid_px, support_radius_m=options.support_radius_m,
            )
            if not abs(float(p.sum()) - 1) < 1e-10:
                raise RuntimeError("physical projected probe is not normalized")
        return (
            f"physical wavelength {wavelength_m(backend.ht_v) * 1e12:.4f} pm; "
            f"{backend.aperture_rad * 1e3:g} mrad; survey/fine probe checks pass; "
            "projected specimen and fringe amplitudes remain provisional"
        )

    return check


def _check_measurement_defaults() -> str:
    """Print the two recipe tables nobody has measured on this column.

    ``AutofocusConfig`` and ``AberrationMeasureConfig`` are the same
    ``<Name>Config`` / ``<NAME>_DEFAULTS`` shape as the camera and detector
    tables above, and they carry the same table-level ``provisional`` flag —
    so they belong on the same roster. Neither is read out of a config file
    today: a recipe reads its ``Params`` defaults off the shipped table, and a
    site overrides a run through ``--param``, so this row prints what the
    package ships and says it is provisional until it has been measured.

    Two fields per table, chosen as the ones an operator is most likely to be
    wrong about rather than the ones most likely to be edited.
    ``pattern_rotation_rad`` is the one that matters most: **every aberration
    azimuth this platform reports is in the CAMERA's frame** until it is
    measured, and 0.0 means "nobody has measured it", never "the camera and
    the corrector are aligned" — on the twin the two frames are 0.8105 rad
    apart, which puts ``A2`` out by 84 nm (DESIGN §3.19 table 6).
    ``ring_g_inv_m`` is the other: it is the SAMPLE's number rather than the
    column's, and setting it to 0 does not disable a nicety — it turns off the
    cross-check on which keeping a focus at all depends. ``ht_v`` rides along
    because the accelerating voltage reaches no plan any other way and nothing
    verifies it. A doctor that lists every unmeasured number except the one
    that turns every azimuth is a doctor with a blind spot. Cheap and
    read-only: two model constructions, no instrument and no S-matrix.
    """
    from .config import ABERRATION_DEFAULTS, AUTOFOCUS_DEFAULTS

    focus = AUTOFOCUS_DEFAULTS
    ab = ABERRATION_DEFAULTS
    ring = (
        f"{focus.ring_g_inv_m / 1e9:.3f} 1/nm"
        if focus.ring_g_inv_m > 0.0
        else "0 (cross-check OFF, so nothing is kept)"
    )
    return (
        "shipped default: "
        f"AutofocusConfig step {focus.step_m * 1e9:g} nm, ring g {ring}"
        + (" [provisional]" if focus.provisional else "")
        + "; AberrationMeasureConfig camera-to-corrector rotation "
        f"{ab.pattern_rotation_rad:.4f} rad, HT {ab.ht_v / 1e3:g} kV"
        + (" [provisional]" if ab.provisional else "")
    )


def _check_qt() -> str:
    """Import Qt the way the console does.

    The console is the operator's whole surface, so "PySide6 is in the venv" is
    not the question — whether ``Qt6Core.dll`` actually loads is. On Windows a
    conda-based interpreter puts its own ICU on the DLL search path ahead of
    System32, and Qt >= 6.11 fails there with WinError 127.

    Which is why this imports ``autoacem.qtui`` first: that package preloads
    the System32 ICU, and it is the shipped fix. A bare
    ``from PySide6 import QtCore`` fails on machines where the console opens
    perfectly (a venv built on a conda base is one),
    so testing the bare import reports a fault the product does not have. The bare import is
    still probed, but only to *describe* the machine, never to fail the check.

    The base interpreter is reported either way, because that is the fact that
    identifies the hazard.
    """
    # isort: off
    # ORDER IS LOAD-BEARING and isort will happily undo it: autoacem.qtui
    # preloads the System32 ICU, and Qt must not be imported before that
    # happens.
    import autoacem.qtui  # noqa: F401 — preloads System32 ICU before Qt loads

    from PySide6 import QtCore

    # isort: on

    # Import the actual navigation surface as well as QtCore: missing Widgets
    # or a broken recipe registry must be caught before the operator opens it.
    # Building entries is metadata-only; no QApplication or adapter is created.
    from .qtui.navigation import workflow_entries
    from .recipes import RECIPES

    workflows = workflow_entries(RECIPES, lambda _name: None)
    note = ""
    if sys.platform == "win32":
        probe = subprocess.run(
            [sys.executable, "-c", "from PySide6 import QtCore"],
            capture_output=True,
            timeout=60,
            check=False,
        )
        if probe.returncode != 0:
            note = " (bare import needs the ICU preload — conda base, as expected)"
    return (
        f"Qt {QtCore.qVersion()}, base interpreter {sys.base_prefix}{note}; "
        f"workflow navigator: {len(workflows)} entries"
    )


def _check_autoscript() -> str:
    """Import the Thermo AutoScript client.

    Only meaningful when a real/hybrid backend is configured: the client is
    licensed vendor software, installed from the vendor and
    deliberately absent from this repo and from uv.lock.
    """
    import autoscript_core
    from autoscript_tem_microscope_client import TemMicroscopeClient  # noqa: F401

    return (
        f"autoscript_core {getattr(autoscript_core, '__version__', 'unknown')}, client importable"
    )


_MPC_TCP_TIMEOUT_S = 3.0


def _check_mpc_tcp(host: str, port: int | None) -> Callable[[], str]:
    """Open a bare TCP connection to the AutoScript server and close it.

    Deliberately no vendor library: this separates "the network path exists"
    from "AutoScript is willing to talk to us", which are different faults with
    different owners. Uses TCP, never ICMP: a host may drop ping while it serves
    the port, so a ping-based check reports a false negative.
    """
    target_port = 7521 if port is None else port

    def check() -> str:
        import socket
        import time

        started = time.monotonic()
        with socket.create_connection((host, target_port), timeout=_MPC_TCP_TIMEOUT_S):
            elapsed_ms = (time.monotonic() - started) * 1000
        return f"{host}:{target_port} accepted a connection in {elapsed_ms:.0f} ms"

    return check


def _check_mpc_readonly(host: str, port: int | None) -> Callable[[], str]:
    """Connect via AutoScript and read identity — nothing else.

    **Read only** by construction: it reads the system name and vacuum state,
    writes nothing, and moves nothing. Anything more is not a doctor's business.
    """

    def check() -> str:
        from autoscript_tem_microscope_client import TemMicroscopeClient

        client = TemMicroscopeClient()
        if port is None:
            client.connect(host)
        else:
            client.connect(host, port)
        try:
            name = client.service.system.name
            version = getattr(client.service.system, "version", "unknown")
            vacuum = client.vacuum.state
        finally:
            # Never leave a session open on the column because a read failed.
            with contextlib.suppress(Exception):
                client.disconnect()
        return f"system {name!r} (AutoScript server {version}), vacuum {vacuum}"

    return check


def _check_stem_defocus(host: str, port: int | None) -> Callable[[], str]:
    """Report the defocus channel we drive, and check intensity is still parked.

    AutoACEM defines STEM defocus as ``optics.focusing.stem.objective.defocus``
    — the channel the operator's console knob moves — and
    never touches ``intensity``. That reporting is exact only while intensity
    sits at its 0.0 reference. If something else has moved it, every defocus we
    report is offset by that amount, so this fails rather than letting a run
    start on a silently wrong number.
    """

    def check() -> str:
        from autoscript_tem_microscope_client import TemMicroscopeClient

        client = TemMicroscopeClient()
        if port is None:
            client.connect(host)
        else:
            client.connect(host, port)
        try:
            mode = str(client.optics.optical_mode)
            if mode.lower() != "stem":
                tem = float(client.optics.focusing.tem.defocus)
                return f"optical mode {mode}, focusing.tem.defocus {tem:.3e} m"
            objective = float(client.optics.focusing.stem.objective.defocus)
            intensity = float(client.optics.focusing.stem.intensity.defocus)
        finally:
            with contextlib.suppress(Exception):
                client.disconnect()

        if intensity != 0.0:
            raise RuntimeError(
                f"focusing.stem.intensity.defocus is {intensity:.3e} m, not parked at 0. "
                "AutoACEM reports the objective channel as defocus and never writes "
                "intensity, so every reported defocus is offset by this amount. "
                "Something outside AutoACEM set it; park it before running recipes."
            )
        return f"objective {objective:.3e} m (the operator's knob), intensity parked at 0"

    return check


def _check_detector_insertion(host: str, port: int | None) -> Callable[[], str]:
    """Which STEM detectors are in the beam, and which can move — read only.

    ``insertion_state`` and ``is_insertable`` per scanning detector, the two
    reads the console's Detectors rows and the snapshot rest on. Nothing is
    inserted or retracted here; that is the Instrument dock's, one click each
    (several detectors may be in at once).
    """

    def check() -> str:
        from autoscript_tem_microscope_client import TemMicroscopeClient

        client = TemMicroscopeClient()
        if port is None:
            client.connect(host)
        else:
            client.connect(host, port)
        try:
            parts = []
            for name in list(client.detectors.scanning_detectors):
                handle = client.detectors.get_scanning_detector(name)
                state = getattr(handle.insertion_state, "value", handle.insertion_state)
                insertable = getattr(handle, "is_insertable", "unknown")
                parts.append(f"{name} {state} (insertable: {insertable})")
        finally:
            with contextlib.suppress(Exception):
                client.disconnect()
        return "; ".join(parts) if parts else "no scanning detectors listed"

    return check


def _check_piezo(host: str, port: int | None) -> Callable[[], str]:
    """The piezo stage, read only: enabled, where it is, moving, its x travel.

    DESIGN §3.24: continuous drift tracking jogs this stage. Nothing here
    moves it.
    """

    def check() -> str:
        from autoscript_tem_microscope_client import TemMicroscopeClient

        client = TemMicroscopeClient()
        if port is None:
            client.connect(host)
        else:
            client.connect(host, port)
        try:
            piezo = client.specimen.piezo_stage
            position = piezo.position
            limits = piezo.get_axis_limits("x")
            text = (
                f"enabled {piezo.is_enabled}, at ({getattr(position, 'x', None)}, "
                f"{getattr(position, 'y', None)}) m, moving {piezo.is_moving}, "
                f"x travel {getattr(limits, 'min', None)}..{getattr(limits, 'max', None)} m"
            )
        finally:
            with contextlib.suppress(Exception):
                client.disconnect()
        return text

    return check


def _check_scan_generator(host: str, port: int | None) -> Callable[[], str]:
    """Report who holds the scan generator — read-only, stops nothing.

    The generator is exclusive, and a continuous acquisition can outlive the
    client that started it: while such an orphan runs, every
    acquisition on the column — Velox's included — fails with the vendor's
    "another scantask is already active". Doctor only reports, because a
    listed task may equally be another client's living session; the console
    reclaims orphans on start, which is the documented recovery.
    """

    def check() -> str:
        from autoscript_tem_microscope_client import TemMicroscopeClient

        client = TemMicroscopeClient()
        if port is None:
            client.connect(host)
        else:
            client.connect(host, port)
        try:
            tasks = list(client.acquisition.continuous_stem_acquisitions)
            states = [str(task.state) for task in tasks]
        finally:
            with contextlib.suppress(Exception):
                client.disconnect()
        if not tasks:
            return "free — no continuous acquisition is registered on the server"
        raise RuntimeError(
            f"{len(tasks)} continuous acquisition(s) active ({', '.join(states)}) — "
            "no other acquisition can run until released; start the console "
            "(it reclaims orphans) or stop the owning session"
        )

    return check


def _check_beam_control(host: str, port: int | None, mode: str) -> Callable[[], str]:
    """Read the beam-shift deflector and say whether patterning is enabled.

    Read-only. Beam patterning (DESIGN §3.12) drives
    ``optics.deflectors.beam_shift`` and relies on the probe resting at the
    shifted scan centre while the scan generator is idle, which each column has
    to confirm by measurement. Doctor reports the deflector reading and the
    config gate so that measurement has its
    starting numbers, and so a config that enables patterning is visible at
    a glance.
    """

    def check() -> str:
        from autoscript_tem_microscope_client import TemMicroscopeClient

        client = TemMicroscopeClient()
        if port is None:
            client.connect(host)
        else:
            client.connect(host, port)
        try:
            shift = client.optics.deflectors.beam_shift
            reading = f"beam_shift reads ({float(shift.x) * 1e9:.1f}, {float(shift.y) * 1e9:.1f}) nm"
        finally:
            with contextlib.suppress(Exception):
                client.disconnect()
        if mode == "off":
            return (
                f"{reading}; patterning is OFF (beam_control: off); test a short burn on a "
                "specimen you can lose before enabling it"
            )
        if mode == "region_scan":
            return (
                f"{reading} (not driven); patterning ENABLED via region_scan — the probe is "
                "held by a scan-generator sub-rectangle"
            )
        return f"{reading}; patterning ENABLED via {mode} — measure where the idle probe rests first"

    return check


def _check_ceos_rpc(host: str, port: int, timeout_s: float) -> Callable[[], str]:
    """``getInfo`` on the CEOS remote-scripting gateway — its one read-only method.

    Netstring-framed JSON-RPC 2.0. Reads the corrector's identity and current
    setting; measures nothing, writes nothing. A closed port is
    "the gateway is not up" and a JSON-RPC error is "it is up and is not the
    CEOS gateway we know" — different faults, both worth their own words.
    """

    def check() -> str:
        from .adapters.ceos_rpc import CeosRpcError, get_info

        try:
            info = get_info(host, port, timeout_s=timeout_s)
        except CeosRpcError as exc:
            raise RuntimeError(f"{host}:{port} speaks JSON-RPC but refused getInfo: {exc}") from exc
        ranges = ", ".join(f"{k} {v:.3g} m" for k, v in sorted(info.measurement_range_m.items()))
        return f"{info.summary()}; measurement range {ranges or 'not reported'}"

    return check


def _ceos_rpc_target(config_path: str | None) -> tuple[str, int, float] | None:
    """(host, port, timeout) when the config names a corrector gateway, else None."""
    if config_path is None:
        return None
    try:
        from .config import load_config

        corrector = load_config(config_path).corrector
    except Exception:  # noqa: BLE001 — an unloadable config is the config check's failure
        return None
    if corrector is None or corrector.kind == "fake":
        return None
    return corrector.host, corrector.port, corrector.timeout_s


def _check_session_opens(path: str) -> Callable[[], str]:
    def check() -> str:
        from .session import Session

        manifest = Session.peek(Path(path).expanduser())
        return f"{manifest.name!r} by {manifest.operator}, format {manifest.format_version}"

    return check


def _check_session_writable(path: str) -> Callable[[], str]:
    def check() -> str:
        import os

        from .session import Session

        session = Session.open(Path(path).expanduser())
        try:
            probe = session.internal / f".doctor-{os.getpid()}"
            probe.write_bytes(b"ok")
            probe.unlink()
            return f"{session.internal} (write/delete round trip)"
        finally:
            session.close()

    return check


def _check_session_hidden(path: str) -> Callable[[], str]:
    """Separate from writability, and never a failure on its own.

    A share that refuses the HIDDEN attribute is a cosmetic loss — the user
    sees the `.autoacem` tree beside the door — not a broken session, and
    failing the whole self-check over it would send the operator hunting for a
    problem that is not there.
    """

    def check() -> str:
        from .session import Session, is_hidden

        session = Session.open(Path(path).expanduser())
        try:
            if is_hidden(session.internal):
                return "hidden"
            return (
                "NOT hidden — the share refused the attribute; "
                "the session works, it is just visible"
            )
        finally:
            session.close()

    return check


def _check_session_stamps(path: str) -> Callable[[], str]:
    def check() -> str:
        from .session import ATTR_SESSION_ID, Session

        session = Session.open(Path(path).expanduser())
        try:
            keys = session.datastore.list_keys(archival_only=True)
            foreign = unstamped = 0
            for key in keys:
                stamp = session.datastore.file_attrs(key).get(ATTR_SESSION_ID)
                if stamp is None:
                    unstamped += 1
                elif stamp != session.session_id:
                    foreign += 1
            note = f"{len(keys)} series"
            if foreign or unstamped:
                note += f" ({foreign} foreign, {unstamped} unstamped — reported, not failed)"
            return note
        finally:
            session.close()

    return check


def _check_session_refs(path: str) -> Callable[[], str]:
    def check() -> str:
        from .session import Session

        session = Session.open(Path(path).expanduser())
        try:
            missing: list[str] = []
            for position in session.positions.list():
                if position.data_key and not session.datastore.exists(position.data_key):
                    missing.append(f"position {position.label!r} -> {position.data_key}")
            # A layout key that is gone is not damage: the console records the
            # panel's key whatever its lifetime, ephemeral series live in RAM,
            # and _load_panel_state already leaves such a panel empty. Count
            # them; only a banked position pointing at nothing is a failure.
            stale_layout = 0
            if session.layout_path.is_file():
                layout = json.loads(session.layout_path.read_text(encoding="utf-8"))
                stale_layout = sum(
                    1 for key in _layout_keys(layout) if not session.datastore.exists(key)
                )
            if missing:
                raise RuntimeError("; ".join(missing))
            if stale_layout:
                plural = "" if stale_layout == 1 else "s"
                return (
                    f"positions resolve; {stale_layout} layout key{plural} not on disk "
                    "(ephemeral probe frames are expected)"
                )
            return "positions and layout keys all resolve"
        finally:
            session.close()

    return check


def _layout_keys(node: object) -> list[str]:
    """Every ``key`` value anywhere in a serialized workspace layout."""
    found: list[str] = []
    if isinstance(node, dict):
        key = node.get("key")
        if isinstance(key, str) and key:
            found.append(key)
        for value in node.values():
            found.extend(_layout_keys(value))
    elif isinstance(node, list):
        for value in node:
            found.extend(_layout_keys(value))
    return found


def _autoscript_target(config_path: str | None) -> tuple[str, int | None] | None:
    """(host, port) when the configured backend talks to AutoScript, else None."""
    if config_path is None:
        return None
    try:
        from .config import load_config

        backend = load_config(config_path).backend
    except Exception:  # noqa: BLE001 — an unloadable config is the config check's failure, not ours
        return None
    if backend.kind not in ("autoscript", "autoscript-hybrid"):
        return None
    return backend.host, backend.port


def _autoscript_beam_control(config_path: str | None) -> str:
    """The configured beam_control gate, or "off" when the config cannot say."""
    if config_path is None:
        return "off"
    try:
        from .config import load_config

        backend = load_config(config_path).backend
    except Exception:  # noqa: BLE001 — the config check reports an unloadable config
        return "off"
    return str(getattr(backend, "beam_control", "off"))


def _check_claude_panel(config_path: str | None) -> Callable[[], str]:
    """The console's Claude panel (DESIGN §3.26): can this machine draw it and run it?

    Red for what is AutoACEM's own to provide — QtWebEngine drawing the terminal,
    a pseudo-terminal (pywinpty's ConPTY on Windows), the vendored page — and for
    a ``claude.command`` the config names that resolves to nothing, which is a
    typo. A machine with no Claude Code at all stays green and says so: the CLI
    is an outside tool, and the panel itself tells the operator how to get it.
    The CLI found is asked for its version, so a broken install is red too.
    """

    def check() -> str:
        import autoacem.qtui  # noqa: F401 — preloads System32 ICU before Qt loads

        from .qtui.terminal_view import terminal_unavailable_reason
        from .terminal.claude import find_claude
        from .terminal.pty_process import pty_unavailable_reason

        reason = terminal_unavailable_reason()
        if reason is not None:
            raise RuntimeError(f"the terminal cannot be drawn: {reason}")
        reason = pty_unavailable_reason()
        if reason is not None:
            raise RuntimeError(f"no pseudo-terminal: {reason}")
        if sys.platform == "win32":
            import winpty

            pty = f"ConPTY via pywinpty {getattr(winpty, '__version__', '?')}"
        else:
            pty = "POSIX pty"
        command = None
        if config_path is not None:
            from .config import load_config

            with contextlib.suppress(ConfigError):  # the config row reports that
                command = load_config(config_path).claude.command
        executable = find_claude(command)
        if executable is None:
            if command:
                raise ConfigError(f"claude.command {command!r} is not a program on this machine")
            return (
                f"terminal ready ({pty}); Claude Code CLI not found on PATH or in the "
                "install locations — install it, or set claude.command in the site config"
            )
        completed = subprocess.run(
            [str(executable), "--version"],
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            stdin=subprocess.DEVNULL,
            timeout=60,
            check=False,
        )
        if completed.returncode != 0:
            detail = (completed.stderr or completed.stdout).strip()[:200]
            raise RuntimeError(
                f"{executable} --version exited {completed.returncode}: {detail}"
            )
        version = (completed.stdout.strip().splitlines() or ["version unknown"])[0]
        return f"{version} at {executable}; {pty}; /voice needs a claude.ai login (/login)"

    return check


def _check_git_hooks() -> str:
    """The repository's git hooks: active in this checkout?

    Informational, never red: the row reports whether ``core.hooksPath`` is
    ``.githooks`` and, if not, the one ``git config`` that fixes it. Doctor
    answers whether the column can be driven, and a checkout without hooks
    can drive it; Claude Code sets the hooks at session start anyway, and
    the branch rules on GitHub are the real gate. Outside a source checkout
    an installed package has no hooks to run.
    """
    root = Path(__file__).resolve().parents[2]
    if not (root / ".githooks" / "pre-push").is_file():
        return "not a source checkout; nothing to install"
    completed = subprocess.run(
        ["git", "-C", str(root), "config", "--get", "core.hooksPath"],
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        stdin=subprocess.DEVNULL,
        timeout=30,
        check=False,
    )
    if completed.stdout.strip() != ".githooks":
        return (
            "NOT active here, so commits on main and pushes to it go unchecked; "
            f"run: git -C {root} config core.hooksPath .githooks"
        )
    return "pre-commit and pre-push active (core.hooksPath .githooks)"


def _check_compute(config_path: str) -> Callable[[], str]:
    """The ``compute:`` block, read back the way the plane will use it.

    Read-only and offline: it says which cluster, partition and account a
    session's GPU work would go to, which kinds have a command here, and
    what the idle policy is — and it turns red on a kind named in the config
    that this build does not know, which is the typo that would otherwise
    surface as a refused submit in the middle of a session.
    """

    def check() -> str:
        import os

        from .compute.kinds import KINDS
        from .config import load_config

        cfg = load_config(config_path)
        compute = cfg.compute
        if compute is None:
            return "not configured (no compute: block); a session's GPU work stays manual"
        unknown = sorted(set(compute.kinds) - set(KINDS))
        if unknown:
            raise ConfigError(
                f"compute.kinds names {unknown}, which this build does not know; "
                f"known kinds: {sorted(KINDS)}"
            )
        if compute.kind == "local":
            root = compute.local_root()
            where = f"local cluster under {root}" if root is not None else "local cluster (temporary root)"
            if root is not None:
                root.mkdir(parents=True, exist_ok=True)
                probe = root / f".doctor-{os.getpid()}"
                probe.write_text("ok", encoding="utf-8")
                probe.unlink()
        else:
            from .compute.slurm import SlurmOverSsh

            account = f" account {compute.account}" if compute.account else ""
            cluster = SlurmOverSsh(compute)
            cluster.connect()  # never a prompt: a lapsed login is a sentence naming the fix
            estimates = []
            for gpu_type in compute.gpu_types:
                when = cluster.estimate_start(gpu_type=gpu_type, gpus=compute.gpus, hours=compute.default_lease_hours)
                estimates.append(f"{gpu_type} {'?' if when is None else when.astimezone().strftime('%H:%M')}")
            where = (
                f"{compute.kind} to {compute.user}@{compute.host} over {cluster.transport.describe()}, "
                f"partition {compute.partition}{account}, login ok; a {compute.default_lease_hours:g} h lease would start: "
                + ", ".join(estimates)
            )
        kinds = ", ".join(sorted(compute.kinds)) or "none"
        idle = f"idle release after {compute.idle_minutes} min"
        if compute.idle_rule_exemption:
            idle += " [exemption asserted]"
        return f"{where}; kinds with a command: {kinds}; {idle}; poll every {compute.poll_s:g} s"

    return check


def _run_tem_preflight(config_path: str | None) -> bool:
    """The TEM surface's preflight (``autoacem tem preflight``), one doctor line per check.

    Read-only, like every doctor check; a check that cannot tell (``--``)
    does not fail the doctor.
    """
    if config_path is None:
        _report(False, "TEM preflight", "needs --config")
        return False
    from .config import load_config
    from .tem.preflight import gather
    from .tem.runner import TemSession

    session = TemSession(load_config(config_path), hard_exit=False)
    try:
        checks, _state = gather(session)
    finally:
        session.close()
    all_ok = True
    for check in checks:
        label = f"TEM preflight: {check['name']}"
        if check["ok"] is None:
            print(_printable(f"[ -- ] {label} — {check['detail']}"))
            continue
        _report(bool(check["ok"]), label, str(check["detail"]))
        all_ok = all_ok and bool(check["ok"])
    return all_ok


def _cmd_doctor(
    config_path: str | None, session_path: str | None = None, *, tem: bool = False
) -> int:
    try:
        checks: list[tuple[str, Callable[[], str]]] = [
            ("python >= 3.11", _check_python),
            ("import numpy", _check_import("numpy")),
            ("import h5py", _check_import("h5py")),
            ("import yaml", _check_import("yaml")),
            ("import pydantic", _check_import("pydantic")),
        ]
        checks.append(("import PySide6 (Qt console)", _check_qt))
        checks.append(("Claude panel", _check_claude_panel(config_path)))
        checks.append(("git hooks (collaboration)", _check_git_hooks))
        if config_path is not None:
            checks.append((f"config loads ({config_path})", _check_config(config_path)))
        if session_path is not None:
            checks.append(("session opens", _check_session_opens(session_path)))
            checks.append(("session folder writable", _check_session_writable(session_path)))
            checks.append(("session tree hidden", _check_session_hidden(session_path)))
            checks.append(("session series stamped", _check_session_stamps(session_path)))
            checks.append(("session references resolve", _check_session_refs(session_path)))
        checks.append(("DataStore round trip", _check_datastore))
        checks.append(("TwinMicroscope acquire", _check_twin))
        checks.append(("wave kernel", _check_wave_kernel))
        checks.append(("STEM detector segments", _check_detector_segments(config_path)))
        checks.append(("camera table", _check_cameras(config_path)))
        checks.append(("sample kinds", _check_samples(config_path)))
        checks.append(("projected probe", _check_projected_probe(config_path)))
        checks.append(("recipe measurement defaults", _check_measurement_defaults))
        target = _autoscript_target(config_path)
        if target is not None:
            host, port = target
            checks.append(("import AutoScript client", _check_autoscript))
            checks.append((f"MPC reachable ({host})", _check_mpc_tcp(host, port)))
            checks.append(("AutoScript read-only probe", _check_mpc_readonly(host, port)))
            checks.append(("STEM defocus channel", _check_stem_defocus(host, port)))
            checks.append(("scan generator", _check_scan_generator(host, port)))
            checks.append(("detector insertion", _check_detector_insertion(host, port)))
            checks.append(("piezo stage", _check_piezo(host, port)))
            checks.append(
                (
                    "beam control (patterning)",
                    _check_beam_control(host, port, _autoscript_beam_control(config_path)),
                )
            )
        corrector = _ceos_rpc_target(config_path)
        if corrector is not None:
            chost, cport, ctimeout = corrector
            checks.append(
                (f"CEOS RPC gateway ({chost}:{cport})", _check_ceos_rpc(chost, cport, ctimeout))
            )
        if config_path is not None:
            checks.append(("compute plane", _check_compute(config_path)))

        all_ok = True
        for label, check in checks:
            all_ok = _run_check(label, check) and all_ok
        if tem:
            try:
                all_ok = _run_tem_preflight(config_path) and all_ok
            except Exception as exc:  # noqa: BLE001 — doctor reports failures, never raises
                _report(False, "TEM preflight", f"{type(exc).__name__}: {exc}")
                all_ok = False
        return 0 if all_ok else 1
    except Exception as exc:  # noqa: BLE001 — belt and braces: doctor never raises
        try:
            print(f"[FAIL] doctor — internal error: {type(exc).__name__}: {exc}", file=sys.stderr)
        except Exception:  # noqa: BLE001, S110 — even a broken stderr must not raise
            pass
        return 1


# ---------------------------------------------------------------------------
# run
# ---------------------------------------------------------------------------


def _parse_params(pairs: list[str]) -> dict[str, Any]:
    """Parse repeated ``--param key=value``; values are JSON, falling back to string."""
    params: dict[str, Any] = {}
    for pair in pairs:
        key, sep, value = pair.partition("=")
        if not sep or not key:
            raise ConfigError(f"--param expects key=value, got: {pair!r}")
        try:
            params[key] = json.loads(value)
        except json.JSONDecodeError:
            params[key] = value
    return params


def _open_session(cfg: SiteConfig, session_path: str | None, events: EventBus) -> Session:
    """The store trio for a command: the named session, else scratch on the data root.

    Sessions own their event sinks (their own log plus the central one), so
    commands subscribe no JsonlSink themselves.
    """
    from .session import Session

    if session_path is None:
        return Session.scratch(cfg.data.root, events=events)
    return Session.open(session_path, events=events, central_root=cfg.data.root)


def _cmd_status(config_path: str, as_markdown: bool) -> int:
    """Read the column once and print what came back.

    Deliberately available without opening the console: on the first
    connect the useful question is "what is this instrument", and answering it
    should not require a working Qt stack — the GUI import is the one with the
    ICU hazard on a conda-based Windows interpreter (``_check_qt``). Read-only
    throughout, and the command disconnects in a finally.

    `--markdown` prints the same reading as markdown, for pasting into notes.
    """
    from .config import create_microscope, load_config
    from .status import format_markdown, format_table, read_column_status

    try:
        cfg = load_config(config_path)
        # create_microscope is inside the handler on purpose: the most
        # likely first failure of this command is a missing client wheel or an
        # unreachable server, and it should print one line like every other
        # subcommand, not a traceback.
        mic = create_microscope(cfg)
    except AutoAcemError as exc:
        print(f"error: {_printable(str(exc))}", file=sys.stderr)
        return 1
    except Exception as exc:  # noqa: BLE001 — a config error is a user error
        print(f"error: {_printable(str(exc))}", file=sys.stderr)
        return 1

    try:
        try:
            info = mic.describe()
            identity = f"{info.vendor} {info.model} ({info.backend})"
            identity_ok = True
        except AutoAcemError as exc:
            identity = f"identity unavailable ({exc})"
            identity_ok = False
        status = read_column_status(
            mic,
            backend=cfg.backend.kind,
            identity=identity,
            identity_ok=identity_ok,
            stage_limits=_STAGE_LIMITS_SI,
        )
    finally:
        # A failed disconnect must not throw away a reading we already have.
        with contextlib.suppress(AutoAcemError):
            mic.close()

    # Through _printable for doctor's reason: a Windows console may be
    # cp1252, and one unencodable character in a vendor string or a
    # unit symbol turns the whole report into a traceback.
    print(_printable(format_markdown(status) if as_markdown else format_table(status)))
    # Exit 0 even when an indicator is amber: this command reports, it does not
    # judge. A non-zero code here would make it useless in a shell pipeline
    # that just wants the reading.
    return 0


def _cmd_run(
    config_path: str, recipe_name: str, param_pairs: list[str], session_path: str | None = None
) -> int:
    from .config import create_microscope, load_config
    from .events import EventBus
    from .recipes import RECIPES
    from .recipes.engine import Engine

    try:
        cfg = load_config(config_path)
        try:
            recipe_cls = RECIPES[recipe_name]
        except KeyError:
            available = ", ".join(sorted(RECIPES))
            print(
                f"error: unknown recipe {recipe_name!r} (available: {available})", file=sys.stderr
            )
            return 1
        params = _parse_params(param_pairs)

        events = EventBus()
        session = _open_session(cfg, session_path, events)
        try:
            microscope = create_microscope(cfg)
            try:
                engine = Engine(
                    microscope,
                    session.datastore,
                    events,
                    survey_contract=cfg.survey,
                    session=session.observation_ref(),
                )
                result = engine.run(recipe_cls(), params)
            finally:
                microscope.close()
        finally:
            session.close()
        print(result.model_dump_json(indent=2))
        return 0
    except AutoAcemError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


# ---------------------------------------------------------------------------
# session
# ---------------------------------------------------------------------------


def _cmd_session_new(
    folder: str, config_path: str, name: str, operator: str, sample: str, notes: str
) -> int:
    from .config import load_config
    from .session import Session

    try:
        cfg = load_config(config_path)
        session = Session.create(
            Path(folder).expanduser(),
            name=name,
            operator=operator,
            sample=sample,
            notes=notes,
            site=cfg.name,
        )
        session.close()
        # Through _printable throughout this block for doctor's reason: a
        # session name, an operator or a share path can carry
        # characters a cp1252 console cannot encode, and
        # the UnicodeEncodeError from print would be the whole command's
        # only output.
        print(_printable(f"session created: {session.door}"))
        print("double-click it, or pass it as --session to run/serve/console")
        return 0
    except AutoAcemError as exc:
        print(f"error: {_printable(str(exc))}", file=sys.stderr)
        return 1


def _cmd_session_info(path: str) -> int:
    from .session import Session

    try:
        session = Session.open(Path(path).expanduser())
        try:
            manifest = session.manifest
            assert manifest is not None  # open() never yields scratch
            print(_printable(f"session:  {manifest.name}"))
            print(_printable(f"operator: {manifest.operator}"))
            print(_printable(f"sample:   {manifest.sample or '-'}"))
            if manifest.twin_sample is not None:
                spec = json.dumps(manifest.twin_sample, sort_keys=True)
                print(_printable(f"twin sample: {spec}"))
            print(_printable(f"site:     {manifest.site}"))
            print(f"created:  {manifest.created_at.isoformat()}")
            print(f"id:       {manifest.session_id}")
            print(_printable(f"folder:   {session.folder}"))
            print(f"series: {len(session.datastore.list_keys(archival_only=True))}")
            print(f"positions: {len(session.positions.list())}")
            print(f"engineering records: {len(session.engineering.list())}")
        finally:
            session.close()
        return 0
    except AutoAcemError as exc:
        print(f"error: {_printable(str(exc))}", file=sys.stderr)
        return 1


def _cmd_session_repair(folder: str, config_path: str) -> int:
    from .config import load_config
    from .session import Session

    try:
        cfg = load_config(config_path)
        door = Session.repair(Path(folder).expanduser(), site=cfg.name)
        print(_printable(f"door written: {door}"))
        return 0
    except AutoAcemError as exc:
        print(f"error: {_printable(str(exc))}", file=sys.stderr)
        return 1


# ---------------------------------------------------------------------------
# twin
# ---------------------------------------------------------------------------


def _cmd_twin_sample(url: str, spec: SampleSpec, opener: Callable[..., Any] | None = None) -> int:
    """Load a sample on a running twin/hybrid through its service (POST /api/twin/sample).

    urllib, not a client library: this is one request, and the CLI must keep
    working on a bare interpreter. ``opener`` is the test seam.
    """
    import urllib.request

    open_url = urllib.request.urlopen if opener is None else opener
    request = urllib.request.Request(
        url.rstrip("/") + "/api/twin/sample",
        data=spec.model_dump_json().encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with open_url(request, timeout=30) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except OSError as exc:  # HTTPError and URLError are OSErrors
        detail = ""
        body = getattr(exc, "read", None)
        if body is not None:
            with contextlib.suppress(Exception):
                detail = json.loads(body().decode("utf-8")).get("detail", "")
        print(f"error: {_printable(detail or str(exc))}", file=sys.stderr)
        return 1
    sample = payload.get("sample", {})
    print(_printable(f"sample loaded: {sample.get('kind')}"))
    # Every field, as the service normalised it: --rotation-deg is degrees here
    # and radians there, --repeats is a pair, and a spec that was silently not
    # what the operator meant is worth one screen of lines to rule out.
    for name, value in sample.items():
        if name != "kind":
            print(_printable(f"  {name}: {value}"))
    warning = payload.get("warning")
    if warning:
        print(f"warning: {_printable(str(warning))}", file=sys.stderr)
    return 0


def _cmd_twin_current(
    url: str, picoamps: float | None, opener: Callable[..., Any] | None = None
) -> int:
    """Read, or declare, the running twin's probe current (``/api/twin/probe-current``).

    ``picoamps`` None reads; a value posts it. Picoamps at the command line
    because that is the unit an operator reads off the screen; amperes on the
    wire because that is the unit every config field and frame record uses.
    urllib for ``_cmd_twin_sample``'s reason; ``opener`` is the test seam.
    """
    import urllib.request

    open_url = urllib.request.urlopen if opener is None else opener
    endpoint = url.rstrip("/") + "/api/twin/probe-current"
    if picoamps is None:
        request = urllib.request.Request(endpoint, method="GET")
    else:
        if picoamps <= 0.0:
            print("error: the probe current must be positive picoamps", file=sys.stderr)
            return 1
        request = urllib.request.Request(
            endpoint,
            data=json.dumps({"probe_current_a": picoamps * 1e-12}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
    try:
        with open_url(request, timeout=30) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except OSError as exc:  # HTTPError and URLError are OSErrors
        detail = ""
        body = getattr(exc, "read", None)
        if body is not None:
            with contextlib.suppress(Exception):
                detail = json.loads(body().decode("utf-8")).get("detail", "")
        print(f"error: {_printable(detail or str(exc))}", file=sys.stderr)
        return 1
    amps = float(payload.get("probe_current_a", 0.0))
    verb = "probe current" if picoamps is None else "probe current set"
    print(_printable(f"{verb}: {amps * 1e12:.3f} pA"))
    return 0


def _twin_worlds(config_paths: list[str]) -> dict[str, Any]:
    """Each config's twin backend, keyed by the config's stem: the worlds a release holds."""
    from .config import load_config

    worlds: dict[str, Any] = {}
    for path in config_paths:
        config = load_config(path)
        if config.backend.kind != "twin":
            raise ConfigError(f"{path}: a release holds twin worlds; this backend is {config.backend.kind}")
        worlds[Path(path).stem] = config.backend
    return worlds


def _cmd_twin_fingerprint(config_paths: list[str]) -> int:
    """Print the twin's fingerprint and each world's (DESIGN §3.39)."""
    from .adapters import twin_release

    try:
        worlds = _twin_worlds(config_paths)
    except ConfigError as exc:
        print(f"error: {_printable(str(exc))}", file=sys.stderr)
        return 1
    out = {
        "twin": twin_release.twin_fingerprint(),
        "worlds": {key: twin_release.world_fingerprint(b) for key, b in worlds.items()},
        **twin_release.environment(),
    }
    print(json.dumps(out, indent=2))
    return 0


def _cmd_twin_freeze(name: str, config_paths: list[str], out: str | None) -> int:
    """Freeze a release of the twin as it is now, holding the configs' worlds (DESIGN §3.39).
    The held-out salt, if one is found outside the repository, is recorded by its SHA-256."""
    from .adapters import twin_release

    try:
        worlds = _twin_worlds(config_paths)
        release = twin_release.freeze(name, worlds, salt=twin_release.find_salt())
    except (ConfigError, ValueError) as exc:
        print(f"error: {_printable(str(exc))}", file=sys.stderr)
        return 1
    path = release.save(Path(out) if out else Path(f"{name}.json"))
    salt = "a held-out salt" if release.salt_sha256 else "no held-out salt (public seeds only)"
    print(_printable(f"froze {name}: twin {release.twin[:16]}, {len(worlds)} world(s), {salt} -> {path}"))
    return 0


def _cmd_twin_check(release_path: str, config_paths: list[str]) -> int:
    """Whether the twin here, and the configs' worlds, are a frozen release's. Exit 1 if not."""
    from .adapters import twin_release

    try:
        release = twin_release.Release.load(Path(release_path))
        worlds = _twin_worlds(config_paths)
    except (ConfigError, OSError, ValueError, TypeError) as exc:
        print(f"error: {_printable(str(exc))}", file=sys.stderr)
        return 1
    problems, notes = twin_release.check(release, worlds, salt=twin_release.find_salt())
    for line in problems:
        print(_printable(f"NOT {release.name}: {line}"))
    for line in notes:
        print(_printable(f"note: {line}"))
    if not problems:
        print(_printable(f"this is release {release.name}: twin {release.twin[:16]}, {len(worlds)} world(s) checked"))
    return 1 if problems else 0


def _cmd_export_4d(
    session_path: str,
    key: str,
    out: str,
    *,
    name: str | None,
    ht_kv: float,
    mirror: bool,
    probe_modes: int,
    layers: int,
    slice_thickness_a: float,
    niter: int,
    cluster_dir: str | None,
) -> int:
    """Export one 4D series of a session in the EMPAD's layout.

    ``session_path`` is a session folder (its ``.acem`` door) or a scratch data
    root. ``cluster_dir`` is where the exported folder will live where PtyRAD
    runs; the parameter file names the raw and the output under it.
    """
    from .data.empad_export import export_series
    from .session import Session

    path = Path(session_path).expanduser()
    try:
        session = Session.open(path)
        print(_printable(f"session: {session.name}"))
    except AutoAcemError:
        # A scratch data root has no door; the site layout is the store.
        session = Session.scratch(path)
        print(_printable(f"scratch data root: {path}"))
    label = name or key
    cluster_folder = None if cluster_dir is None else cluster_dir.rstrip("/") + "/" + label
    try:
        report = export_series(
            session.datastore,
            key,
            Path(out).expanduser(),
            name=label,
            ht_v=ht_kv * 1e3,
            mirror=mirror,
            probe_modes=probe_modes,
            layers=layers,
            slice_thickness_a=slice_thickness_a,
            niter=niter,
            cluster_folder=cluster_folder,
        )
    except (KeyError, ValueError, OSError, AutoAcemError) as exc:
        print(f"error: {_printable(str(exc))}", file=sys.stderr)
        return 1
    for field, value in report.as_dict().items():
        print(_printable(f"{field}: {value}"))
    return 0


def _cmd_look(
    key: str | None,
    *,
    frame: int,
    session_path: str | None,
    list_series: bool,
    limit: int = 30,
) -> int:
    """Render a stored frame to a PNG Claude can Read (DESIGN §3.26).

    Meant for the console's Claude: it runs with ``AUTOACEM_SESSION_FOLDER`` set,
    so no session needs naming, and the console shows every image Claude reads.
    Read-only: the store is opened without event sinks and nothing in it changes.
    Archival series only — an ephemeral one lives in the console's memory.
    """
    import os

    from .session import Session
    from .terminal.views import caption, frame_info, looks_dir, render, write_picture

    raw = session_path or os.environ.get("AUTOACEM_SESSION_FOLDER")
    if not raw:
        print(
            "error: name a session with --session (the console's Claude has it set)",
            file=sys.stderr,
        )
        return 2
    path = Path(raw).expanduser()
    if not path.exists():
        print(f"error: no such session folder: {_printable(str(path))}", file=sys.stderr)
        return 2
    try:
        session = Session.open(path)
    except AutoAcemError:
        session = Session.scratch(path)  # a scratch data root has no door
    store = session.datastore
    if list_series or not key:
        keys = store.list_keys(archival_only=True)

        def modified(name: str) -> float:
            found = store.series_path(name)
            return found.stat().st_mtime if found is not None else 0.0

        newest = sorted(keys, key=modified, reverse=True)
        if not newest:
            print("no stored series in this session")
            return 0
        for name in newest[:limit]:
            try:
                series = store.describe_series(name)
                shape = "×".join(str(n) for n in series.frame_shape)
                print(_printable(f"{name}  {series.count} frame(s) of {shape}"))
            except (KeyError, OSError, ValueError) as exc:
                print(_printable(f"{name}  (unreadable: {exc})"))
        if len(newest) > limit:
            print(f"... and {len(newest) - limit} older")
        return 0
    try:
        series = store.describe_series(key)
        index = frame if frame >= 0 else series.count + frame
        if not 0 <= index < series.count:
            raise ValueError(f"frame {frame} is outside 0..{series.count - 1}")
        (picked,) = store.read_frames(key, index)
        data = picked.data
        note = ""
        if data.ndim > 2:
            note = f" (first plane of {'×'.join(str(n) for n in data.shape)})"
            data = data.reshape(-1, *data.shape[-2:])[0]
        rendered = render(data)
    except (KeyError, OSError, ValueError, AutoAcemError) as exc:
        print(f"error: {_printable(str(exc))}", file=sys.stderr)
        return 1
    info = frame_info(
        picked.metadata, key=key, frame=index, count=series.count, shape=tuple(data.shape)
    )
    info["source"] = "look"
    png = write_picture(looks_dir(session.internal), f"{key}-f{index}", rendered, info)
    print(_printable(str(png)))
    print(_printable(caption({**info, "binning": rendered.binning}) + note))
    return 0


def _cmd_idpc(
    session_path: str,
    key: str | None,
    *,
    ring: str,
    high_pass_cycles: float,
    rotation_deg: float | None,
    flip: bool,
    dark: str | None,
    no_dark: bool,
    export: str | None,
    save: bool,
    list_only: bool,
) -> int:
    """Rebuild iDPC from a session's stored Panther segments (DESIGN §3.22).

    The segments are the record; this is the reconstruction made again —
    another ring, corner or orientation, or the measured detector table — on
    any machine the session folder has been carried to. ``key`` defaults to
    the newest segment series.
    """
    import math as _math

    from .data.panther import (
        ReductionParams,
        export_npz,
        rebuild_idpc,
        reduction_warnings,
        segment_keys,
    )

    session = _open_session_or_scratch(session_path)
    store = session.datastore
    keys = segment_keys(store)
    if list_only or not keys:
        if not keys:
            print("no Panther segment series in this store", file=sys.stderr)
            return 1
        for name in keys:
            print(name)
        return 0
    chosen = key or keys[-1]
    if chosen not in keys:
        print(f"error: no segment series {chosen!r}; have {keys}", file=sys.stderr)
        return 1
    params = ReductionParams(
        ring=ring,  # type: ignore[arg-type]
        high_pass_cycles=high_pass_cycles,
        orientation="auto" if rotation_deg is None else "manual",
        rotation_rad=0.0 if rotation_deg is None else _math.radians(rotation_deg),
        flip=flip,
    )
    try:
        rebuild = rebuild_idpc(
            store, chosen, params, dark=None if no_dark else (dark or "auto"), save=save
        )
    except (KeyError, ValueError, OSError, AutoAcemError) as exc:
        print(f"error: {_printable(str(exc))}", file=sys.stderr)
        return 1
    orientation = rebuild.reduced.orientation
    print(_printable(f"segments: {rebuild.segments_key}"))
    print(_printable(f"dark: {rebuild.dark_key or '-'} ({rebuild.dark_match})"))
    print(f"rings: {', '.join(rebuild.reduced.rings)}")
    print(
        f"orientation: {_math.degrees(orientation.angle_rad):.2f} deg "
        f"+/- {_math.degrees(orientation.angle_sigma_rad):.2f}, flip {orientation.flip}, "
        f"source {orientation.source} (angle/sense/sign decided: {orientation.rotation_decided}/"
        f"{orientation.flip_decided}/{orientation.polarity_decided})"
    )
    for warning in reduction_warnings(rebuild.reduced):
        print(_printable(f"warning: {warning}"))
    if rebuild.key is not None:
        print(_printable(f"stored: {rebuild.key}"))
    if export is not None:
        written = export_npz(store, rebuild, Path(export).expanduser())
        print(_printable(f"exported: {written}"))
    return 0


# ---------------------------------------------------------------------------
# compute
# ---------------------------------------------------------------------------


def _open_session_or_scratch(session_path: str, events: Any = None):
    """A session folder (its ``.acem`` door) or a scratch data root."""
    from .session import Session

    path = Path(session_path).expanduser()
    try:
        session = Session.open(path, events=events)
        print(_printable(f"session: {session.name}"))
    except AutoAcemError:
        session = Session.scratch(path, events=events)
        print(_printable(f"scratch data root: {path}"))
    return session


def _compute_manager(config_path: str, session_path: str):
    from .compute import create_manager
    from .config import load_config

    cfg = load_config(config_path)
    if cfg.compute is None:
        raise ConfigError(f"{config_path} has no compute: block; the compute plane is not configured")
    session = _open_session_or_scratch(session_path)
    return create_manager(cfg.compute, session), session


def _parse_params(items: list[str]) -> dict[str, Any]:
    """``key=value`` pairs; values parse as JSON when they can, else stay strings."""
    params: dict[str, Any] = {}
    for item in items:
        if "=" not in item:
            raise ConfigError(f"parameter {item!r} is not key=value")
        key, value = item.split("=", 1)
        try:
            params[key] = json.loads(value)
        except ValueError:
            params[key] = value
    return params


def _print_task(record: Any) -> None:
    progress = record.progress
    done = f"{progress.iteration}/{progress.niter}" if progress.iteration is not None else "-"
    loss = f"{progress.loss:.4g}" if progress.loss is not None else "-"
    where = record.host or record.job_id or "-"
    print(_printable(f"{record.task_id}  {record.state:<9} {done:>9}  loss {loss:<8} {where}"))
    if record.error:
        print(_printable("  " + record.error.splitlines()[0]))
    if record.result:
        print(_printable(f"  result: {json.dumps(record.result, sort_keys=True)}"))


def _cmd_ptycho_lookup(args: argparse.Namespace) -> int:
    """Print the 4D-STEM lookup table for one setting (analysis.ptycho_lookup), or open it."""
    from .analysis.ptycho_lookup import Column, column_aperture_rad, lookup

    steps = tuple(args.step_a or ())
    doses = tuple(args.dose or ())
    if args.gui:
        # isort: off
        # ORDER IS LOAD-BEARING: autoacem.qtui preloads the System32 ICU.
        from .qtui import ptycho_lookup_dialog

        from PySide6.QtWidgets import QApplication

        # isort: on
        from .qtui.theme import apply_theme, load_theme_preference

        app = QApplication.instance() or QApplication(sys.argv[:1])
        dark = load_theme_preference()
        apply_theme(app, dark)
        dialog = ptycho_lookup_dialog.PtychoLookupDialog(
            ht_kv=args.ht_kv,
            aperture_mrad=args.aperture_mrad,
            camera_length_mm=args.camera_length_mm,
            currents_pa=tuple(args.current_pa),
            frame_ms=args.frame_ms,
            size=args.size,
            steps_a=steps,
            doses=doses,
            overlap=args.overlap,
            drift_pm_s=args.drift_pm_s,
            material=args.material,
        )
        dialog.show()
        return int(app.exec())
    try:
        aperture_rad = (
            column_aperture_rad(args.ht_kv * 1e3)
            if args.aperture_mrad is None
            else args.aperture_mrad * 1e-3
        )
        col = Column(
            ht_v=args.ht_kv * 1e3,
            aperture_rad=aperture_rad,
            camera_length_m=args.camera_length_mm * 1e-3,
            current_a=args.current_pa[0] * 1e-12,
            frame_s=args.frame_ms * 1e-3,
            scan_size=args.size,
            overlap=args.overlap,
        )
        if not steps and not doses:
            steps = (0.3, 0.4, 0.5, 1.0, 2.0)
        text = lookup(
            col,
            currents_a=tuple(pa * 1e-12 for pa in args.current_pa),
            steps_a=steps,
            doses=doses,
            drift_m_per_s=None if args.drift_pm_s <= 0.0 else args.drift_pm_s * 1e-12,
            material=args.material,
            markdown=args.markdown,
        )
    except ValueError as exc:
        print(f"error: {_printable(str(exc))}", file=sys.stderr)
        return 1
    print(_printable(text))
    return 0


def _cmd_compute_submit(config_path: str, session_path: str, kind: str, params: list[str]) -> int:
    try:
        manager, session = _compute_manager(config_path, session_path)
    except AutoAcemError as exc:
        print(f"error: {_printable(str(exc))}", file=sys.stderr)
        return 1
    try:
        record = manager.submit(kind, _parse_params(params))
        print(_printable(f"submitted {record.task_id} as job {record.job_id} -> {record.remote_dir}"))
        return 0
    except AutoAcemError as exc:
        print(f"error: {_printable(str(exc))}", file=sys.stderr)
        return 1
    finally:
        manager.stop()  # the CLI never blocks on the queue; `status` and `collect` come back for it
        session.close()


def _cmd_compute_status(config_path: str, session_path: str, *, collect: bool, wait: bool) -> int:
    """List the session's tasks; ``--collect`` polls the cluster first, ``--wait`` until they end."""
    import time

    try:
        manager, session = _compute_manager(config_path, session_path)
    except AutoAcemError as exc:
        print(f"error: {_printable(str(exc))}", file=sys.stderr)
        return 1
    try:
        if collect or wait:
            while True:
                manager.poll()
                pending = [r for r in manager.tasks() if not r.is_terminal]
                if not wait or not pending:
                    break
                time.sleep(manager.config.poll_s)
        state = manager.describe()
        print(_printable(f"cluster: {state['cluster']}  remote: {state['remote_session_dir']}"))
        print(_printable(f"kinds: {', '.join(state['kinds']) or '-'}"))
        lease = manager.lease()
        if lease.is_held:
            print(
                _printable(
                    f"lease: {lease.state} {lease.gpu_type} x{lease.gpus} job {lease.job_id}"
                    + (f" on {lease.host}" if lease.host else "")
                    + f" ({lease.tasks_run} task(s) served)"
                )
            )
        else:
            print(f"lease: {lease.state}" + (f" ({lease.reason})" if lease.reason else ""))
        records = manager.tasks()
        if not records:
            print("no tasks")
        for record in records:
            _print_task(record)
        return 0
    finally:
        manager.close()
        session.close()


def _cmd_compute_log(config_path: str, session_path: str, task_id: str) -> int:
    try:
        manager, session = _compute_manager(config_path, session_path)
    except AutoAcemError as exc:
        print(f"error: {_printable(str(exc))}", file=sys.stderr)
        return 1
    try:
        if manager.task(task_id) is None:
            print(f"error: no such task: {task_id}", file=sys.stderr)
            return 1
        manager.poll()
        data, _next = manager.log_tail(task_id, limit=1 << 20)
        sys.stdout.write(_printable(data.decode("utf-8", "replace")))
        return 0
    finally:
        manager.close()
        session.close()


def _cmd_compute_lease(config_path: str, session_path: str, *, gpu: str | None, hours: float | None) -> int:
    """Hold a GPU for the session, after printing the scheduler's estimate per type."""
    try:
        manager, session = _compute_manager(config_path, session_path)
    except AutoAcemError as exc:
        print(f"error: {_printable(str(exc))}", file=sys.stderr)
        return 1
    try:
        try:
            free = manager.free_gpus() or {}
        except AutoAcemError as exc:
            print(f"  (free GPUs unknown: {_printable(str(exc))})")
            free = {}
        for gpu_type, estimate in manager.estimate_starts(hours).items():
            when = "no estimate" if estimate is None else estimate.astimezone().strftime("%H:%M")
            now = f"{free[gpu_type][0]:>3} free of {free[gpu_type][1]:<3}  " if gpu_type in free else ""
            print(f"  {gpu_type:<26} {now}estimated start {when}")
        lease = manager.request_lease(gpu_type=gpu, hours=hours)
        print(_printable(f"requested {lease.gpu_type} x{lease.gpus} for {lease.hours:g} h as job {lease.job_id}"))
        return 0
    except AutoAcemError as exc:
        print(f"error: {_printable(str(exc))}", file=sys.stderr)
        return 1
    finally:
        manager.stop()
        session.close()


def _cmd_compute_gpus(config_path: str, session_path: str) -> int:
    """GPUs free now on the partition, per acceptable type: what a lease could start on at once."""
    try:
        manager, session = _compute_manager(config_path, session_path)
    except AutoAcemError as exc:
        print(f"error: {_printable(str(exc))}", file=sys.stderr)
        return 1
    try:
        free = manager.free_gpus()
        if free is None:
            print("this cluster does not count GPUs (the local stand-in runs a subprocess)")
            return 0
        for gpu_type, (available, total) in free.items():
            print(f"  {gpu_type:<26} {available:>3} free of {total}")
        return 0
    except AutoAcemError as exc:
        print(f"error: {_printable(str(exc))}", file=sys.stderr)
        return 1
    finally:
        manager.stop()
        session.close()


def _cmd_compute_release(config_path: str, session_path: str) -> int:
    try:
        manager, session = _compute_manager(config_path, session_path)
    except AutoAcemError as exc:
        print(f"error: {_printable(str(exc))}", file=sys.stderr)
        return 1
    try:
        lease = manager.release_lease()
        print(f"lease {lease.state}" + (f" ({lease.reason})" if lease.reason else ""))
        return 0
    finally:
        manager.stop()
        session.close()


def _compute_block(config_path: str):
    from .config import load_config

    cfg = load_config(config_path)
    if cfg.compute is None:
        raise ConfigError(f"{config_path} has no compute: block; the compute plane is not configured")
    if cfg.compute.kind != "slurm-ssh":
        raise ConfigError(f"the compute block's kind is {cfg.compute.kind!r}; only a slurm-ssh cluster has a login")
    return cfg.compute


def _terminal_ask(name: str, instructions: str, prompt: str, echo: bool) -> str:
    """One keyboard-interactive prompt at the terminal (Duo's options, then its question)."""
    import getpass

    for block in (name, instructions):
        if block.strip():
            print(_printable(block.strip()))
    return input(_printable(prompt)) if echo else getpass.getpass(_printable(prompt))


def _cmd_compute_login(config_path: str, *, hours: float | None, duo_answer: str | None) -> int:
    """Log in once (Duo) and hold the connection for every compute command on this machine."""
    import asyncio

    from .compute.config import DUO_ANSWER
    from .compute.login import hold_login

    try:
        compute = _compute_block(config_path)
        if duo_answer is not None and not DUO_ANSWER.fullmatch(duo_answer):
            raise ConfigError(f"--duo-answer {duo_answer!r} is not a Duo option (1, push, phone)")
        if compute.resolved_transport() != "asyncssh":
            print(
                _printable(
                    f"note: this machine's transport is openssh, which rides `ssh {compute.host}`'s own "
                    "ControlMaster; the held login serves only transport: asyncssh"
                )
            )
        ask = _terminal_ask if sys.stdin is not None and sys.stdin.isatty() else None
        return asyncio.run(
            hold_login(compute, hours=hours, duo_answer=duo_answer, ask=ask, say=lambda text: print(_printable(text), flush=True))
        )
    except KeyboardInterrupt:
        print("login ended (Ctrl-C)")
        return 0
    except AutoAcemError as exc:
        print(f"error: {_printable(str(exc))}", file=sys.stderr)
        return 1


def _cmd_compute_logout(config_path: str) -> int:
    from .compute.login import HeldTransport

    try:
        compute = _compute_block(config_path)
        transport = HeldTransport(compute.host, user=compute.user)
        status = transport.status()
        transport.logout()
    except AutoAcemError as exc:
        print(f"error: {_printable(str(exc))}", file=sys.stderr)
        return 1
    print(_printable(f"logged out of {status['target']} (held since {status['since']})"))
    return 0


def _cmd_compute_cancel(config_path: str, session_path: str, task_id: str) -> int:
    try:
        manager, session = _compute_manager(config_path, session_path)
    except AutoAcemError as exc:
        print(f"error: {_printable(str(exc))}", file=sys.stderr)
        return 1
    try:
        _print_task(manager.cancel(task_id))
        return 0
    except AutoAcemError as exc:
        print(f"error: {_printable(str(exc))}", file=sys.stderr)
        return 1
    finally:
        manager.close()
        session.close()


# ---------------------------------------------------------------------------
# bench-search
# ---------------------------------------------------------------------------


def _cmd_bench_search(
    config_path: str | None,
    legacy_unbounded: bool,
    trials: int,
    patterns: list[str],
    step_um: float,
    rays: int,
    max_frames: int | None,
    detector: str,
    dwell_us: float,
    park_um: float,
    rotation_deg: float,
    seed: int,
    carrier: str,
) -> int:
    """Score the carrier-edge search patterns against the twin.

    The configured survey contract governs every normal twin trial. The
    explicit legacy mode exists only to reproduce historical unbounded tables.
    """
    from .analysis import PATTERN_NAMES
    from .config import load_config
    from .sim.edge_search import default_scenarios, format_table, sweep
    from .survey_contract import contract_digest

    survey_contract = None
    if legacy_unbounded:
        print(
            "warning: legacy-unbounded benchmark is non-operational historical evidence",
            file=sys.stderr,
        )
        print("provenance: legacy-unbounded=true; operational=false")
    else:
        try:
            cfg = load_config(config_path or "")
        except ConfigError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
        survey_contract = cfg.survey
        if survey_contract is None:
            print(
                "error: bench-search requires a survey contract in the site config",
                file=sys.stderr,
            )
            return 1
        print(
            f"survey contract: revision={survey_contract.revision}; "
            f"digest={contract_digest(survey_contract)}"
        )
    if max_frames is None:
        max_frames = 80 if survey_contract is None else survey_contract.budget.default_total_frames

    unknown = [p for p in patterns if p not in PATTERN_NAMES]
    if unknown:
        print(
            f"error: unknown pattern(s) {unknown}; available: {', '.join(PATTERN_NAMES)}",
            file=sys.stderr,
        )
        return 1
    # The twin's config bounds the seating to +/-pi; caught here so a typo
    # reads as an error message, not a pydantic traceback mid-sweep.
    if abs(rotation_deg) > 180.0:
        print(
            f"error: --rotation-deg must be within +/-180 (got {rotation_deg:g}) — "
            "a carrier seating is an angle, not a turn count",
            file=sys.stderr,
        )
        return 1
    scenarios = [
        replace(
            scenario,
            detector=detector,
            dwell_time_s=dwell_us * 1e-6,
            rotation_rad=math.radians(rotation_deg),
            carrier=carrier,
        )
        for scenario in default_scenarios(trials, seed=seed, detector=detector)
    ]
    if park_um != _DEFAULT_PARK_UM:
        scale = park_um / _DEFAULT_PARK_UM
        scenarios = [
            replace(s, park_x_m=s.park_x_m * scale, park_y_m=s.park_y_m * scale) for s in scenarios
        ]
    print(
        f"{len(scenarios)} parks within {park_um:.0f} um, {detector} at "
        f"{dwell_us:.0f} us, {rays} rays, {step_um:.0f} um step, "
        f"{max_frames}-frame budget, {carrier} carrier at {rotation_deg:.0f} deg"
    )
    rows = sweep(
        scenarios,
        patterns,
        step_m=step_um * 1e-6,
        max_frames=max_frames,
        rays=rays,
        survey_contract=survey_contract,
        legacy_unbounded=legacy_unbounded,
    )
    for line in format_table(rows):
        print(line)
    misses = {name: row.trials - row.hits for name, row in rows.items() if row.hits < row.trials}
    for name, count in misses.items():
        print(f"note: {name} missed {count}/{rows[name].trials} - e.g. {rows[name].errors[0][:90]}")
    return 0


_DEFAULT_PARK_UM = 600.0


def _cmd_search_lab(config_path: str) -> int:
    """Open the twin search lab as a standalone window.

    The Lab creates its own twin and never opens a hardware backend, but it
    still loads the selected configuration's immutable survey contract. This
    is the standalone entry point — the console's Twin menu opens the same
    contract-bound window.
    """
    # isort: off
    # ORDER IS LOAD-BEARING: autoacem.qtui preloads the System32 ICU, and Qt
    # must not be imported before that happens (see _check_qt).
    from .qtui import search_lab

    from PySide6.QtWidgets import QApplication

    # isort: on
    from .config import TwinBackendConfig, load_config
    from .qtui.theme import apply_theme, load_theme_preference

    try:
        config = load_config(config_path)
    except AutoAcemError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    if config.survey is None:
        print(
            "error: Search Lab requires a survey contract in the selected config",
            file=sys.stderr,
        )
        return 1
    if not isinstance(config.backend, TwinBackendConfig):
        print("error: Search Lab requires a twin backend configuration", file=sys.stderr)
        return 1
    if config.backend.sample != "half_grid":
        print("error: Search Lab requires a twin half-grid configuration", file=sys.stderr)
        return 1

    app = QApplication.instance() or QApplication(sys.argv[:1])
    dark = load_theme_preference()
    apply_theme(app, dark)
    window = search_lab.SearchLabWindow(
        dark=dark,
        survey_contract=config.survey,
        twin_config=config.backend,
    )
    window.show()
    return int(app.exec())


def _cmd_launcher(dest: str, config_path: str) -> int:
    """Write the macOS double-click launcher for this checkout."""
    from pathlib import Path

    from .launchers import write_macos_app

    config = Path(config_path)
    if not config.is_file():
        print(f"error: config not found: {config}", file=sys.stderr)
        return 1
    app = write_macos_app(
        Path(dest).expanduser(),
        repo_root=Path.cwd(),
        config=config,
    )
    print(f"launcher written: {app}")
    print("drag it into the Dock; on Windows use scripts/make_windows_shortcut.ps1")
    return 0


def _cmd_flank_inspector() -> int:
    """Open the flank inspector as a standalone window (twin only)."""
    # isort: off
    # ORDER IS LOAD-BEARING: autoacem.qtui preloads the System32 ICU.
    from .qtui import flank_inspector

    from PySide6.QtWidgets import QApplication

    # isort: on
    from .qtui.theme import apply_theme, load_theme_preference

    app = QApplication.instance() or QApplication(sys.argv[:1])
    dark = load_theme_preference()
    apply_theme(app, dark)
    window = flank_inspector.FlankInspectorWindow(dark=dark)
    window.show()
    return int(app.exec())


# ---------------------------------------------------------------------------
# serve
# ---------------------------------------------------------------------------


def _cmd_serve(config_path: str, host: str, port: int, session_path: str | None = None) -> int:
    try:
        from .service import build_app_from_path

        app = build_app_from_path(config_path, session_path)
    except AutoAcemError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    if host not in ("127.0.0.1", "localhost", "::1"):
        print(
            "warning: the service has no authentication yet — binding to "
            f"{host!r} exposes instrument control to that network. "
            "Keep it on a trusted, isolated network.",
            file=sys.stderr,
        )
    import uvicorn  # lazy: only the serve path needs the server

    uvicorn.run(app, host=host, port=port, log_level="info")
    return 0


# ---------------------------------------------------------------------------
# app
# ---------------------------------------------------------------------------


def _cmd_app(config_path: str, width: int, height: int, session_path: str | None = None) -> int:
    try:
        from .app import run_app

        return run_app(config_path, width=width, height=height, session_path=session_path)
    except AutoAcemError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


# ---------------------------------------------------------------------------
# console
# ---------------------------------------------------------------------------


def _cmd_console(config_path: str, session_path: str | None = None, scratch: bool = False) -> int:
    try:
        from .qtui.console import run_console

        return run_console(config_path, session_path, scratch=scratch)
    except AutoAcemError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


# ---------------------------------------------------------------------------
# entry point
# ---------------------------------------------------------------------------


#: The console's own declared stage travel, in SI, mirrored here so the CLI
#: judges the stage by the same numbers the manual dock enforces. Keep them in
#: step with the dock's table.
_STAGE_LIMITS_SI: dict[str, tuple[float, float]] = {
    "x": (-1e-3, 1e-3),
    "y": (-1e-3, 1e-3),
    "z": (-3.75e-4, 3.75e-4),
    "alpha": (-0.6108652381980153, 0.6108652381980153),  # ±35°
    "beta": (-0.5235987755982988, 0.5235987755982988),  # ±30°
}


def _sample_kind_help() -> str:
    """The ``--kind`` list, read off ``config.SampleKind`` so it cannot go stale.

    Imported here rather than at module scope for the reason the module
    docstring gives: ``main`` builds the parser before it dispatches, and
    ``doctor`` has to run — and report "[FAIL] import pydantic" — on the very
    install where pydantic is what is broken. The fallback names the source of
    truth instead of repeating it, so there is still no second copy of the list.
    """
    try:
        from .config import SampleKind
    except Exception:  # noqa: BLE001 — doctor outranks a help string
        return "see autoacem.config.SampleKind"
    return ", ".join(get_args(SampleKind))


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="autoacem",
        description="AutoACEM electron-microscope automation platform",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    doctor = sub.add_parser("doctor", help="self-check the installation")
    doctor.add_argument("--config", default=None, metavar="PATH", help="also validate this config")
    doctor.add_argument("--session", default=None, metavar="PATH", help="also check this session")
    doctor.add_argument(
        "--tem",
        action="store_true",
        help="also run the TEM surface's preflight (read-only; needs --config)",
    )

    from .tem.cli import add_parser as add_tem_parser

    add_tem_parser(sub)

    from .corrector.cli import add_parser as add_corrector_parser

    add_corrector_parser(sub)

    from .trial.cli import add_parser as add_trial_parser

    add_trial_parser(sub)

    status = sub.add_parser("status", help="read the column's state once (read-only) and print it")
    status.add_argument("--config", required=True, metavar="PATH", help="site config YAML")
    status.add_argument(
        "--markdown",
        action="store_true",
        help="print as markdown, for pasting into notes",
    )

    run = sub.add_parser("run", help="run a recipe")
    run.add_argument("--config", required=True, metavar="PATH", help="site config YAML")
    run.add_argument("--recipe", required=True, metavar="NAME", help="registered recipe name")
    run.add_argument(
        "--param",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="recipe parameter override (repeatable); value parsed as JSON, else string",
    )
    run.add_argument(
        "--session",
        default=None,
        metavar="PATH",
        help="session .acem file or folder (default: scratch under the data root)",
    )

    session = sub.add_parser("session", help="create, inspect or repair a work session")
    session_sub = session.add_subparsers(dest="session_command", required=True)
    new = session_sub.add_parser("new", help="create a session folder with its .acem door")
    new.add_argument("folder", help="new, empty folder for the session (created if missing)")
    new.add_argument("--config", required=True, metavar="PATH", help="site config YAML")
    new.add_argument("--name", required=True, help="experiment name (the door is named after it)")
    new.add_argument("--operator", required=True, help="who is running it")
    new.add_argument("--sample", default="", help="what is on the grid")
    new.add_argument("--notes", default="")
    info = session_sub.add_parser("info", help="print a session's manifest and counts")
    info.add_argument("path", help=".acem file or session folder")
    repair = session_sub.add_parser("repair", help="rewrite a missing door from the series stamps")
    repair.add_argument("folder")
    repair.add_argument("--config", required=True, metavar="PATH", help="site config YAML")

    export_4d = sub.add_parser(
        "export-4d", help="write a session's 4D series in the EMPAD's layout, for PtyRAD"
    )
    export_4d.add_argument("session", help="a session folder (with its .acem door) or a scratch data root")
    export_4d.add_argument("key", help="the 4D series' key in the session's store")
    export_4d.add_argument("out", help="the folder to write the dataset folder into")
    export_4d.add_argument("--name", default=None, help="the dataset folder's name (default: the key)")
    export_4d.add_argument(
        "--ht-kv", type=float, required=True, help="high tension in kV, which a frame does not carry"
    )
    export_4d.add_argument(
        "--mirror",
        action="store_true",
        help="flip each pattern top to bottom: the real EMPAD's frame relative to the scan",
    )
    export_4d.add_argument("--probe-modes", type=int, default=10)
    export_4d.add_argument("--layers", type=int, default=1)
    export_4d.add_argument("--slice-thickness-a", type=float, default=12.0)
    export_4d.add_argument("--niter", type=int, default=600)
    export_4d.add_argument(
        "--cluster-dir",
        default=None,
        help="where the dataset folder will live where PtyRAD runs; the params name paths under it",
    )

    look = sub.add_parser(
        "look",
        help="render a stored frame to a PNG for Claude to read (the console shows what it reads)",
    )
    look.add_argument("key", nargs="?", default=None, help="the series' key; omit to list them")
    look.add_argument(
        "--frame", type=int, default=0, help="frame index in the series (negative counts from the end)"
    )
    look.add_argument(
        "--session",
        default=None,
        help="a session folder or door, or a scratch data root (default: $AUTOACEM_SESSION_FOLDER)",
    )
    look.add_argument("--list", action="store_true", help="list the stored series, newest first")

    idpc = sub.add_parser(
        "idpc", help="rebuild iDPC from a session's stored Panther segments, and export them"
    )
    idpc.add_argument(
        "session", help="a session folder (with its .acem door) or a scratch data root"
    )
    idpc.add_argument(
        "key", nargs="?", default=None, help="the segment series (default: the newest)"
    )
    idpc.add_argument(
        "--ring",
        default="DF-S",
        choices=["BF-S", "BF-S/Inner", "BF-S/Outer", "DF-S", "DF-S/Inner", "DF-S/Outer", "All"],
    )
    idpc.add_argument("--high-pass-cycles", type=float, default=1.0)
    idpc.add_argument(
        "--rotation-deg",
        type=float,
        default=None,
        help="apply this detector-to-scan angle instead of reading it off the data",
    )
    idpc.add_argument("--flip", action="store_true", help="with --rotation-deg: reverse the sense")
    idpc.add_argument("--dark", default=None, help="the dark series (default: the one recorded)")
    idpc.add_argument("--no-dark", action="store_true", help="do not subtract a dark level")
    idpc.add_argument(
        "--export", default=None, help="also write one self-contained .npz (raw segments included)"
    )
    idpc.add_argument(
        "--no-save", action="store_true", help="do not store the images in the session"
    )
    idpc.add_argument("--list", action="store_true", help="list the segment series and exit")

    ptycho = sub.add_parser(
        "ptycho-lookup",
        help="dose, step, defocus and window arithmetic for a 4D-STEM scan on this column",
    )
    ptycho.add_argument("--ht-kv", type=float, default=300.0)
    ptycho.add_argument(
        "--aperture-mrad",
        type=float,
        default=None,
        help="convergence semi-angle; default: the configured column's value at that HT",
    )
    ptycho.add_argument("--camera-length-mm", type=float, default=270.0)
    ptycho.add_argument(
        "--current-pa", type=float, nargs="+", default=[5.0, 10.0], help="one row set per current"
    )
    ptycho.add_argument(
        "--frame-ms", type=float, default=1000.0 / 1100.0, help="per pattern; the EMPAD's floor is 0.91"
    )
    ptycho.add_argument("--size", type=int, default=96, help="scan edge in positions")
    ptycho.add_argument("--step-a", type=float, nargs="+", default=None, help="probe steps, angstrom")
    ptycho.add_argument(
        "--dose", type=float, nargs="+", default=None, help="target e/A^2 per scan; the step follows"
    )
    ptycho.add_argument(
        "--overlap", type=float, default=3.0, help="probe diameter the defocus must reach, in steps"
    )
    ptycho.add_argument(
        "--drift-pm-s", type=float, default=4.6, help="drift rate for the drift column; 0 hides it"
    )
    ptycho.add_argument("--material", choices=("mapbi3", "tmd", "none"), default="none")
    ptycho.add_argument("--markdown", action="store_true", help="a Markdown table instead of aligned text")
    ptycho.add_argument(
        "--gui", action="store_true", help="open the table as a window that recomputes on every edit"
    )

    compute = sub.add_parser("compute", help="a session's GPU work on the cluster")
    compute_sub = compute.add_subparsers(dest="compute_command", required=True)
    for name, help_text in (
        ("submit", "stage a session series and queue a task of a kind"),
        ("status", "list the session's tasks and the held GPU"),
        ("log", "print a task's log as collected so far"),
        ("cancel", "cancel a task and its job"),
        ("gpus", "count the GPUs free now on the partition, per acceptable type"),
        ("lease", "hold a GPU for the session (a worker job serving its queue)"),
        ("release", "let the held GPU go"),
    ):
        sp = compute_sub.add_parser(name, help=help_text)
        sp.add_argument("--config", required=True, metavar="PATH", help="site config YAML with a compute: block")
        sp.add_argument("--session", required=True, help="a session folder (its .acem door) or a scratch data root")
        if name == "submit":
            sp.add_argument("kind", help="the task kind, e.g. ptyrad")
            sp.add_argument("param", nargs="*", help="key=value parameters of the kind (values parse as JSON)")
        elif name == "status":
            sp.add_argument("--collect", action="store_true", help="poll the cluster once before listing")
            sp.add_argument("--wait", action="store_true", help="keep polling until every task has ended")
        elif name == "lease":
            sp.add_argument("--gpu", default=None, help="GPU type from the site's acceptable set (default: the first)")
            sp.add_argument("--hours", type=float, default=None, help="how long to hold it (default: the site's)")
        elif name in ("release", "gpus"):
            pass
        else:
            sp.add_argument("task_id")
    login = compute_sub.add_parser(
        "login", help="log in once (Duo) and hold the connection for this machine (Windows: no ControlMaster)"
    )
    login.add_argument("--config", required=True, metavar="PATH", help="site config YAML with a compute: block")
    login.add_argument("--hours", type=float, default=None, help="how long to hold it (default: the site's login_hours)")
    login.add_argument(
        "--duo-answer",
        default=None,
        metavar="OPTION",
        help="answer Duo with this option without asking (1 or push: a push to the first device)",
    )
    logout = compute_sub.add_parser("logout", help="end the held login")
    logout.add_argument("--config", required=True, metavar="PATH", help="site config YAML with a compute: block")

    twin = sub.add_parser("twin", help="talk to a running twin, or fingerprint and freeze it")
    twin_sub = twin.add_subparsers(dest="twin_command", required=True)
    current = twin_sub.add_parser(
        "current", help="read, or declare, the running twin's probe current in picoamps"
    )
    current.add_argument(
        "--url",
        default=DEFAULT_SERVICE_URL,
        help=f"the service's base URL (default {DEFAULT_SERVICE_URL}, where serve listens)",
    )
    current.add_argument(
        "picoamps",
        nargs="?",
        type=float,
        default=None,
        help="the current to declare, in pA; omit to read the current one",
    )
    fingerprint = twin_sub.add_parser(
        "fingerprint", help="print the twin's fingerprint and each world's (DESIGN §3.39)"
    )
    fingerprint.add_argument("configs", nargs="*", help="twin site configs whose worlds to fingerprint")
    freeze = twin_sub.add_parser("freeze", help="freeze a release of the twin and its worlds")
    freeze.add_argument("name", help="the release's name, e.g. release-0")
    freeze.add_argument("configs", nargs="+", help="the twin site configs whose worlds it holds")
    freeze.add_argument("--out", default=None, help="where to write it (default <name>.json)")
    check = twin_sub.add_parser("check", help="whether this twin and these worlds are a release's")
    check.add_argument("release", help="a frozen release's JSON")
    check.add_argument("configs", nargs="*", help="twin site configs whose worlds to check")
    sample = twin_sub.add_parser("sample", help="load a different sample on the running twin")
    sample.add_argument(
        "--url",
        default=DEFAULT_SERVICE_URL,
        help=f"the service's base URL (default {DEFAULT_SERVICE_URL}, where serve listens)",
    )
    sample.add_argument("--kind", required=True, help=_sample_kind_help())
    sample.add_argument("--seed", type=int, default=0)
    sample.add_argument(
        "--rotation-deg",
        type=float,
        default=None,
        help="grain rotation; omit to draw from the seed",
    )
    sample.add_argument(
        "--vacancy",
        type=float,
        default=0.005,
        help="fraction of chalcogen columns (S2 or Se2) missing, for the four TMD kinds",
    )
    sample.add_argument("--repeats", type=int, nargs=2, default=(8, 5), metavar=("NX", "NY"))
    sample.add_argument("--path", default=None, help="extended-XYZ file for --kind file")
    sample.add_argument(
        "--layers",
        nargs=2,
        default=("mos2", "mos2"),
        metavar=("BOTTOM", "TOP"),
        help="bilayer only: the two dichalcogenides (default mos2 mos2)",
    )
    sample.add_argument(
        "--twist",
        type=int,
        nargs=2,
        default=(3, 2),
        metavar=("M", "N"),
        help=(
            "bilayer only: the commensurate (m, n) cell, coprime with m > n >= 1 — the "
            "angle is not free (default 3 2, 13.17 deg; 2 1 is 21.79, 5 1 is 42.10)"
        ),
    )
    sample.add_argument(
        "--stacking",
        choices=("AA", "AB"),
        default="AA",
        help="bilayer only: how the top layer sits on the bottom",
    )

    serve = sub.add_parser("serve", help="run the HTTP service and web UI")
    serve.add_argument("--config", required=True, metavar="PATH", help="site config YAML")
    serve.add_argument("--host", default="127.0.0.1", help="bind address (default 127.0.0.1)")
    serve.add_argument(
        "--port",
        type=int,
        default=DEFAULT_SERVICE_PORT,
        help=f"bind port (default {DEFAULT_SERVICE_PORT})",
    )
    serve.add_argument(
        "--session",
        default=None,
        metavar="PATH",
        help="session .acem file or folder (default: scratch under the data root)",
    )

    app = sub.add_parser("app", help="open the console in a native window")
    app.add_argument("--config", required=True, metavar="PATH", help="site config YAML")
    app.add_argument("--width", type=int, default=1380, help="window width (default 1380)")
    app.add_argument("--height", type=int, default=880, help="window height (default 880)")
    app.add_argument(
        "--session",
        default=None,
        metavar="PATH",
        help="session .acem file or folder (default: scratch under the data root)",
    )

    console = sub.add_parser("console", help="open the Qt operator console")
    console.add_argument("--config", required=True, metavar="PATH", help="site config YAML")
    console.add_argument(
        "--session", default=None, metavar="PATH", help="open this session (.acem file or folder)"
    )
    console.add_argument(
        "--scratch",
        action="store_true",
        help="skip the session chooser; write to the data root",
    )

    bench = sub.add_parser(
        "bench-search",
        help="score the carrier-edge search patterns against the twin (no column)",
    )
    safety = bench.add_mutually_exclusive_group(required=True)
    safety.add_argument("--config", metavar="PATH", help="site config YAML")
    safety.add_argument(
        "--legacy-unbounded",
        action="store_true",
        help="reproduce historical unbounded results (non-operational)",
    )
    bench.add_argument("--trials", type=int, default=24, help="parked positions (default 24)")
    bench.add_argument(
        "--pattern",
        action="append",
        default=[],
        metavar="NAME",
        help="pattern to score (repeatable; default: all)",
    )
    bench.add_argument("--step-um", type=float, default=200.0, help="innermost radius / grid step")
    bench.add_argument("--rays", type=int, default=4, help="directions in the star (default 4)")
    bench.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="frame budget (default: survey contract policy)",
    )
    bench.add_argument("--detector", default="DF-S", help="detector to search on (default DF-S)")
    bench.add_argument("--dwell-us", type=float, default=1.0, help="survey dwell (default 1 us)")
    bench.add_argument(
        "--park-um",
        type=float,
        default=_DEFAULT_PARK_UM,
        help=f"how far the parks scatter from the edge (default {_DEFAULT_PARK_UM:.0f})",
    )
    bench.add_argument(
        "--rotation-deg",
        type=float,
        default=0.0,
        help="how the carrier is seated (default 0)",
    )
    bench.add_argument("--seed", type=int, default=20260819, help="scenario seed")
    bench.add_argument(
        "--carrier",
        choices=("vendor", "measured-10gm04"),
        default="vendor",
        help=(
            "which morphology to search (default vendor, the drawn stand-in; "
            "measured-10gm04 is measured off a real grid)"
        ),
    )

    search_lab = sub.add_parser(
        "search-lab",
        help="open the twin search lab: park a start, watch the carrier search run",
    )
    search_lab.add_argument(
        "--config",
        default="configs/twin-half-grid.yaml",
        metavar="PATH",
        help="twin half-grid survey config (default: configs/twin-half-grid.yaml)",
    )

    launcher = sub.add_parser(
        "launcher",
        help="write the macOS double-click app for this checkout (Windows: scripts/)",
    )
    launcher.add_argument(
        "--dest",
        default="~/Applications",
        metavar="DIR",
        help="where to write the macOS app (default: ~/Applications)",
    )
    launcher.add_argument(
        "--config",
        default="configs/twin-half-grid.yaml",
        metavar="PATH",
        help="site config the launcher opens the console with",
    )
    sub.add_parser(
        "flank-inspector",
        help="open the flank inspector: one frame, its silhouette, the lamella verdict",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.command == "tem":
        from .tem.cli import run as run_tem

        return run_tem(args)
    if args.command == "corrector":
        from .corrector.cli import run as run_corrector

        return run_corrector(args)
    if args.command == "trial":
        from .trial.cli import run as run_trial

        return run_trial(args)
    if args.command == "doctor":
        return _cmd_doctor(args.config, args.session, tem=args.tem)
    if args.command == "status":
        return _cmd_status(args.config, args.markdown)
    if args.command == "run":
        return _cmd_run(args.config, args.recipe, args.param, args.session)
    if args.command == "session":
        if args.session_command == "new":
            return _cmd_session_new(
                args.folder, args.config, args.name, args.operator, args.sample, args.notes
            )
        if args.session_command == "info":
            return _cmd_session_info(args.path)
        if args.session_command == "repair":
            return _cmd_session_repair(args.folder, args.config)
    if args.command == "look":
        return _cmd_look(
            args.key, frame=args.frame, session_path=args.session, list_series=args.list
        )
    if args.command == "export-4d":
        return _cmd_export_4d(
            args.session,
            args.key,
            args.out,
            name=args.name,
            ht_kv=args.ht_kv,
            mirror=args.mirror,
            probe_modes=args.probe_modes,
            layers=args.layers,
            slice_thickness_a=args.slice_thickness_a,
            niter=args.niter,
            cluster_dir=args.cluster_dir,
        )
    if args.command == "idpc":
        return _cmd_idpc(
            args.session,
            args.key,
            ring=args.ring,
            high_pass_cycles=args.high_pass_cycles,
            rotation_deg=args.rotation_deg,
            flip=args.flip,
            dark=args.dark,
            no_dark=args.no_dark,
            export=args.export,
            save=not args.no_save,
            list_only=args.list,
        )
    if args.command == "ptycho-lookup":
        return _cmd_ptycho_lookup(args)
    if args.command == "compute":
        if args.compute_command == "submit":
            return _cmd_compute_submit(args.config, args.session, args.kind, args.param)
        if args.compute_command == "status":
            return _cmd_compute_status(args.config, args.session, collect=args.collect, wait=args.wait)
        if args.compute_command == "log":
            return _cmd_compute_log(args.config, args.session, args.task_id)
        if args.compute_command == "cancel":
            return _cmd_compute_cancel(args.config, args.session, args.task_id)
        if args.compute_command == "lease":
            return _cmd_compute_lease(args.config, args.session, gpu=args.gpu, hours=args.hours)
        if args.compute_command == "gpus":
            return _cmd_compute_gpus(args.config, args.session)
        if args.compute_command == "release":
            return _cmd_compute_release(args.config, args.session)
        if args.compute_command == "login":
            return _cmd_compute_login(args.config, hours=args.hours, duo_answer=args.duo_answer)
        if args.compute_command == "logout":
            return _cmd_compute_logout(args.config)
    if args.command == "twin" and args.twin_command == "current":
        return _cmd_twin_current(args.url, args.picoamps)
    if args.command == "twin" and args.twin_command == "fingerprint":
        return _cmd_twin_fingerprint(args.configs)
    if args.command == "twin" and args.twin_command == "freeze":
        return _cmd_twin_freeze(args.name, args.configs, args.out)
    if args.command == "twin" and args.twin_command == "check":
        return _cmd_twin_check(args.release, args.configs)
    if args.command == "twin" and args.twin_command == "sample":
        from .config import SampleSpec

        try:
            spec = SampleSpec(
                kind=args.kind,
                seed=args.seed,
                rotation_rad=None if args.rotation_deg is None else math.radians(args.rotation_deg),
                vacancy_fraction=args.vacancy,
                repeats=tuple(args.repeats),
                path=None if args.path is None else Path(args.path).expanduser(),
                layers=tuple(args.layers),
                twist=tuple(args.twist),
                stacking=args.stacking,
            )
        except ValueError as exc:
            print(f"error: {_printable(str(exc))}", file=sys.stderr)
            return 1
        return _cmd_twin_sample(args.url, spec)
    if args.command == "serve":
        return _cmd_serve(args.config, args.host, args.port, args.session)
    if args.command == "app":
        return _cmd_app(args.config, args.width, args.height, args.session)
    if args.command == "console":
        return _cmd_console(args.config, args.session, args.scratch)
    if args.command == "search-lab":
        return _cmd_search_lab(args.config)
    if args.command == "launcher":
        return _cmd_launcher(args.dest, args.config)
    if args.command == "flank-inspector":
        return _cmd_flank_inspector()
    if args.command == "bench-search":
        from .analysis import PATTERN_NAMES

        return _cmd_bench_search(
            args.config,
            args.legacy_unbounded,
            args.trials,
            args.pattern or list(PATTERN_NAMES),
            args.step_um,
            args.rays,
            args.max_frames,
            args.detector,
            args.dwell_us,
            args.park_um,
            args.rotation_deg,
            args.seed,
            args.carrier,
        )
    return 2  # unreachable: subparsers are required


if __name__ == "__main__":
    raise SystemExit(main())
