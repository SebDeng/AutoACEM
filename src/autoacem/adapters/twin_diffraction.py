"""The twin's two diffraction acquisitions: one stationary probe, and a small 4D scan.

Split out of ``adapters.twin``. Both bodies are the
twin's own transaction — they advance the virtual clock, draw from the seeded
stream, append to the dose ledger, pace real sleeps and emit events — so they
take the microscope itself rather than a value object: copying that state
would change the behaviour the golden hashes pin. What is genuinely pure has
been lifted out beside them (:func:`resolve_camera`,
:func:`refuse_past_the_memory_bound`), and those two are callable from a test
with a config and a shape.

Reaching into a twin's privates from outside the class is a debt, so the debt
is written down. These names are the contract between this module and
``TwinMicroscope``; renaming one of them here without renaming it there is a
compile-clean break, and this list is what a reader checks against.

State read: ``_beam_shift``, ``_beam_tilt_rad``, ``_blanked``,
``_camera_length_m``, ``_config``, ``_defocus_m``, ``_fov_m``,
``_last_stage_move``, ``_mode``, ``_noise_set_at_s``, ``_park_origin``,
``_rng``, ``_stage``, ``_wave``.

Ledgers appended to: ``_dose_points`` (the exposure's point),
``_dose_rects`` (the 4D scan's rectangle).

Methods called: ``_advance_clock``, ``_camera_counts_from``, ``_corrector_state``,
``_probe_aberrations``, ``_emit``, ``_ensure_open``, ``_foreshorten``,
``_grow_contamination``, ``_reported_stage``, ``_settle``,
``_validate_shift``, and the one public one, ``is_live_view_running``.

``_grow_contamination``: contamination grows after each dose-ledger append, so
both acquisitions below fire it on the entry they just appended.

For the damage (DESIGN §3.38, "What 4D and iDPC see of the damage"):
``_bring_damage_up``, called before either acquisition reads the renderer,
because a damaged window is a renderer of its own; and ``_book_dose`` with
``_tilt_cosines`` and the public ``current_probe_current``, which put both
acquisitions on the dose account (the 4D scan as a raster, the exposure as a
park) so that they damage what they hit.

For the beam (DESIGN §3.37, "One rule for whether the beam reaches the
specimen"): ``_beam_reaches_specimen``, which both acquisitions ask in place
of the blanker alone. The exposure is its ``"exposure"`` row, the 4D scan its
``"4d"`` row. ``_blanked`` is still read, for what the frames record the
blanker read.

For the tilt (a stage tilt turns the specimen about the beam): ``_on_specimen``,
which puts a point on the tilted specimen as the probe and the raster sample it
(``twin_raster.specimen_coordinates``, foreshortened about the stage position), for
where damage is brought up and where the account books a dose. ``_foreshorten``
stays, for the drift a probe walks during an exposure, which is a displacement.

For the switch (DESIGN §3.38, "One switch for imaging damage"):
``_dose_damages``, which both acquisitions ask before they write the sputter
and contamination ledgers. The exposure, a probe at rest, always damages; the
4D scan, imaging, only with ``dose_from_imaging``. The account books both
either way.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import TYPE_CHECKING, Any

import numpy as np

from ..config import CameraGeometry, TwinBackendConfig
from ..errors import AdapterError, NotSupportedError
from ..instrument.types import (
    DiffractionSettings,
    FourDSettings,
    FourDStream,
    Frame,
    FrameMetadata,
    OpticalMode,
)
from ..physics.wave.coherence import COHERENT
from ..physics.wave.phonons import STILL
from . import twin_dose
from .twin_raster import (
    BLANKED_MEAN_COUNTS,
    ELECTRON_CHARGE_C,
    camera_response,
    specimen_coordinates,
)

#: What a diffraction frame's metadata does not carry and the twin's truth does (DESIGN §3.42):
#: how the renderer summed it (the illumination's quadrature and drift path, the frozen phonons),
#: its pattern grid, and the beam tilt split into the beam grid's quanta. The tilt as set stays.
DIFFRACTION_TRUTH_KEYS = (
    "pattern_pixel_rad",
    "phonons",
    "beam_tilt_aperture_rad",
    "beam_tilt_residual_rad",
    "beam_tilt_quantum_rad",
    "illumination",
)

if TYPE_CHECKING:
    from .twin import TwinMicroscope

#: Probe positions per multislice batch in a 4D scan. The batch is what makes
#: the potential slices worth computing once (5.0 ms -> 2.9 ms per position on
#: a 192 x 180 grid, on a laptop); the whole batch's exit waves are
#: in memory at once, so it stays small.
_FOURD_CHUNK = 16


def resolve_camera(config: TwinBackendConfig, name: str) -> CameraGeometry:
    """The configured camera called ``name``, or an AdapterError that lists them.

    The whole of the twin's camera lookup, in one place: an unknown camera is
    a typo in a recipe far more often than it is a missing site row, so the
    message names what is there rather than what is not.
    """
    for camera in config.cameras:
        if camera.name == name:
            return camera
    raise AdapterError(f"unknown camera {name!r}; available: {[c.name for c in config.cameras]}")


def refuse_past_the_memory_bound(
    shape: tuple[int, int], camera: CameraGeometry, budget_bytes: int
) -> None:
    """Refuse a 4D scan that would not fit, before the first probe position.

    Counts PATTERN bytes only, four per pixel — a camera frame is float32
    (``CameraGeometry``); the per-position ``FrameMetadata`` is ~4 % on top
    at the EMPAD's shape and a larger share the smaller the camera (DESIGN
    §3.14). Raising here, rather than after the allocation, is the whole
    point of the check.
    """
    ny, nx = camera.shape
    needed = shape[0] * shape[1] * ny * nx * 4
    budget = int(budget_bytes)
    if needed > budget:
        raise AdapterError(
            f"a {shape[0]}x{shape[1]} scan on {camera.name} is "
            f"{needed / 1024**2:.0f} MiB of {ny}x{nx} float32 patterns, past the "
            f"{budget / 1024**2:.0f} MiB max_4d_bytes budget — refused before the "
            f"first probe position"
        )


def acquire_diffraction(twin: TwinMicroscope, settings: DiffractionSettings) -> Frame:
    """One stationary probe, one camera, one frame.

    Direct multislice, not the S-matrix: a Ronchigram wants the whole
    diffraction plane at the supercell's own angular pixel lambda/L, and
    PRISM's L/f window would sample it f times more coarsely. The pattern
    is cropped to the camera's maximum angle at the current camera length,
    resampled onto the camera's pixel grid, turned into electrons by
    probe current times exposure, drawn from Poisson, and put through the
    detector response.

    ``TwinNoiseConfig.source_fwhm_m`` — the RASTER path's source blur — is
    still deliberately not applied here: it is an image effect, a blur of
    what a detector integrated over a scan, and a diffraction pattern is
    not an image of the specimen. The diffraction plane's own partial
    coherence comes from a different config, ``TwinBackendConfig.
    illumination``, and is applied as an incoherent sum over probe states
    rather than a convolution (DESIGN §3.18): a finite source, a chromatic
    defocus spread, and — with ``exposure_smear`` — the drift the probe
    walks WHILE the shutter is open, sampled by the midpoint rule so the
    pattern's effective moment is ``t0 + T/2``. All three default to off,
    and a DARK exposure (no beam reaches the specimen: blanked, the high
    tension away, the valves closed where the world needs them; the
    ``"exposure"`` row of ``twin_states.BEAM_RULES``) runs none of them: a
    dark frame has no diffraction plane, so nothing is summed and its record says zero
    samples rather than the count an open shutter would have paid.
    The drift offset at the moment the exposure starts IS applied whatever
    the illumination says, because the sample really has moved. The stage
    tilt is applied too, through the same ``specimen_coordinates`` a scan and
    a 4D raster use (about the stage position, where the tilt axis crosses
    the beam), so the probe lands where the 4D scan of the same field
    would put it. And the exposure is dose: a lit one leaves a
    point on the ledger exactly as a park of the same seconds does.

    The beam tilt is on the record in three parts — what the column was
    asked for, what the lit aperture actually moved by, and what stayed in
    ``chi`` — at the quantum of THIS plane, which is the ``f = 1`` one
    (DESIGN §3.18). The split is pure and it can refuse, so it is taken
    before the clock moves: a tilt past ``beam_tilt_headroom_rad`` leaves
    the clock and the dose ledger where they were. The quadrature's static
    axes are validated in the same place and for the same reason, so a
    ``points`` too short for the configured source or defocus spread costs
    nothing either; only the smear axis, which cannot be sized before the
    exposure has a start time, is left to refuse late.
    """
    twin._ensure_open()
    if twin._mode is not OpticalMode.STEM:
        raise NotSupportedError("the twin backend acquires in STEM mode only")
    twin._sync_probe()  # the renderer at the semi-angle C2 gives now (DESIGN §3.45)
    if twin._wave is None:
        raise NotSupportedError(
            "this twin renders with physics 'analytic', whose worlds are projected "
            "densities and have no diffraction plane; use physics 'wave' with an "
            "atomic sample (configs/twin-mos2-wave.yaml)"
        )
    if twin.is_live_view_running():
        raise AdapterError(
            "a live view holds the scan generator; stop it before a diffraction exposure"
        )
    camera = resolve_camera(twin._config, settings.camera)
    if settings.position is not None and twin._park_origin is not None:
        raise AdapterError("the beam is parked; unpark it before pointing the probe somewhere else")
    shift = (
        twin._beam_shift if settings.position is None else twin._validate_shift(settings.position)
    )
    # What earlier dose knocked out where the probe rests (DESIGN §3.38): before the renderer
    # is read below, since the damaged window is a renderer of its own.
    twin._bring_damage_up(
        twin._on_specimen(float(twin._stage.x) + shift.x, float(twin._stage.y) + shift.y)
    )
    max_angle = camera.max_angle_at(twin._camera_length_m)
    # PURE, and it can REFUSE (a tilt past the headroom), so it runs before
    # anything is spent — the same discipline as refuse_past_the_memory_bound.
    # The diffraction plane runs at interpolation 1, so this is the f = 1
    # quantum and not the S-matrix's.
    aperture_tilt, residual_tilt, tilt_quantum = twin._wave.beam_tilt_split(
        twin._beam_tilt_rad, twin._camera_length_m
    )
    illumination = twin._config.illumination
    # Whether the beam reaches the specimen (the "exposure" row of ``twin_states.BEAM_RULES``):
    # the high tension, the valves where the world needs them, and the blanker. A dark exposure
    # is what a blanked one always was.
    dark = not twin._beam_reaches_specimen("exposure")
    if not dark:
        # The static axes of the quadrature, validated HERE and their result
        # thrown away: a source or a defocus spread too wide for
        # `illumination.points` is a CONFIG error, and a config error may not
        # cost a second of clock or leave a phantom point on the dose ledger
        # for `twin_raster.removal` to read later as a crater nobody
        # deposited. Only the smear axis is late-bound (it needs a start
        # time), and it is the one axis a user cannot get wrong by typing.
        # A dark exposure is skipped for the reason the build below is:
        # a dark frame has no pattern for a short quadrature to get wrong.
        twin._wave.illumination_spread(illumination)
    started = twin._advance_clock(settings.exposure_s + twin._config.clock.acquire_overhead_s)
    # The exposure is real beam time, so it is paced like a park's dwell
    # (instant at the time_scale of 0 every test runs at).
    twin._settle(settings.exposure_s)
    # And it is real dose: a stationary probe resting on the sample for
    # the exposure is exactly what a park deposits, so the ledger gets the
    # same point under the same guard: a dark frame is a dry exposure. A
    # probe at rest always damages (``_dose_damages``, DESIGN §3.38).
    deposited: tuple[float, float, float] | None = None
    damages = twin._dose_damages("exposure")
    if settings.exposure_s > 0.0 and not dark:
        deposited = (
            float(twin._stage.x) + shift.x,
            float(twin._stage.y) + shift.y,
            float(settings.exposure_s),
        )
        if damages:
            twin._dose_points.append(deposited)
    # Where the sample is at the instant the shutter opens. DRIFT ONLY:
    # scan noise is a property of the scan generator sweeping a raster
    # (Jones & Nellist), and nothing sweeps a stationary probe — so the
    # scan-noise term is switched off rather than drawn and discarded,
    # which also leaves a scan-noise-only twin's random stream exactly
    # where a noiseless one's is. Skipped entirely when the sample is not
    # drifting, mirroring the scan path's `moves_the_raster` guard.
    noise = twin._config.noise
    # The piezo moves the field under a stationary probe as it does under a
    # raster (DESIGN §3.24), so a jogging stage is a moving sample here too.
    moves = noise.drifts_the_sample or twin._piezo_displaced()
    offset = (0.0, 0.0)
    if moves:
        offset = twin._sample_offsets_m(1, settings.exposure_s, started, scan_noise=False)[0]
    drift_path_m = (0.0, 0.0)
    spread = COHERENT
    samples = 0  # a dark exposure renders nothing, so it sums nothing
    if not dark:
        # The probe walks while the shutter is open. The sample moves by +d,
        # so the probe walks -d across the specimen (`x_m` below subtracts the
        # offset); `offset` above is where it starts, and this is how far it
        # gets. Foreshortened like the position itself, because it is a
        # displacement on the same tilted specimen.
        if illumination.exposure_smear and moves:
            ends = twin._sample_offsets_m(2, settings.exposure_s, started, scan_noise=False)
            walk = np.array([offset[0] - ends[1][0], offset[1] - ends[1][1]])
            walk = walk / twin._foreshorten()
            drift_path_m = (float(walk[0]), float(walk[1]))
        # Built HERE — after the clock has advanced AND after the dose point
        # is on the ledger — because the drift path is not knowable until the
        # exposure has a start time. The axes that CAN refuse without one were
        # already validated above the clock, so this build refuses only for a
        # smear too long for `illumination.points`, which needs the walk this
        # exposure actually took. A dark exposure skips it entirely: there
        # is no pattern for a short quadrature to get wrong.
        spread = twin._wave.illumination_spread(illumination, drift_path_m=drift_path_m)
        samples = spread.samples
    # World metres first, then the tilt: the probe is foreshortened about the
    # stage position exactly as `acquire_4d`'s raster and `_render_canvas`'s
    # are, through the one helper, so a stationary probe and the 4D scan of
    # the same field land on the same crystal-frame point. The drift is a
    # world-axis displacement, so it is subtracted before the projection.
    x_m = float(twin._stage.x) + shift.x - offset[0]
    y_m = float(twin._stage.y) + shift.y - offset[1]
    position = np.stack(
        specimen_coordinates(np.array([x_m]), np.array([y_m]), twin._stage), axis=-1
    )
    pattern_pixel, camera_pixel = twin._wave.diffraction_pixels(
        twin._camera_length_m, camera.shape, max_angle
    )
    if dark:
        # A dark exposure is a dark frame: no beam and no pattern, at
        # the same baseline a blanked scan reads, because a camera's dark
        # frame is not zero either — the camera's own gain, offset and
        # readout are then applied on top in _camera_counts_from.
        expected = np.full(camera.shape, BLANKED_MEAN_COUNTS, dtype=np.float64)
    else:
        electrons = twin.current_probe_current() / ELECTRON_CHARGE_C * settings.exposure_s
        (block,) = twin._wave.diffraction(
            position,
            aberrations=twin._probe_aberrations(),
            tilt_rad=twin._beam_tilt_rad,
            camera_length_m=twin._camera_length_m,
            max_angle_rad=max_angle,
            shape=camera.shape,
            spread=spread,
            phonons=twin._wave.phonon_model(),
        )
        expected = (
            np.asarray(block[0], dtype=np.float64) * electrons * twin._config.detector_efficiency
        )
    data = twin._camera_counts_from(camera, expected)
    acquired_at = twin._stamp(started)
    extra: dict[str, Any] = {
        "source": "twin",
        "plane": "diffraction",
        "aberrations": twin._corrector_state(),
        "twin_time_s": started,
        "angular_pixel_rad": camera_pixel,
        "pattern_pixel_rad": pattern_pixel,
        "max_angle_rad": max_angle,
        "aperture_rad": twin.current_alpha_rad(),
        # The gain, offset and readout these float32 counts went through,
        # so a reader can take the frame back to electrons.
        "camera_response": camera_response(twin._config, camera).as_record(),
        # The current the counts were made from: with the exposure, the
        # electrons this pattern is a picture of.
        "probe_current_a": twin.current_probe_current(),
        # The vibration the pattern was averaged over: 1 configuration is
        # the still lattice; more is the frozen-phonon mean (DESIGN §3.13's
        # missing thermal diffuse scattering, PhononConfig).
        "phonons": twin._config.phonons.record(),
        "beam_tilt_rad": twin._beam_tilt_rad,
        "beam_tilt_aperture_rad": aperture_tilt,
        "beam_tilt_residual_rad": residual_tilt,
        "beam_tilt_quantum_rad": tilt_quantum,
        "position": {"x": shift.x, "y": shift.y},
        # What the exposure actually paid for partial coherence, and the
        # path it smeared along, so a consumer never has to rebuild the
        # config to learn whether this pattern is a sum.
        "illumination": {
            "samples": samples,
            "source_fwhm_m": illumination.source_fwhm_m,
            "defocus_spread_m": illumination.defocus_spread_m,
            "exposure_smear": illumination.exposure_smear,
            "drift_path_m": drift_path_m,
        },
    }
    # What the column's metadata does not carry goes to the twin's truth (§3.42).
    extra = twin._split_truth(camera.name, started, extra, DIFFRACTION_TRUTH_KEYS, acquired_at)
    metadata = FrameMetadata(
        acquired_at=acquired_at,
        detector=camera.name,
        optical_mode=twin._mode,
        field_of_view_m=twin._fov_m,
        # A diffraction frame's pixels are angles. The field is required,
        # so it carries the honest "not a real-space pixel" zero and the
        # angular pixels below carry the geometry that does mean something.
        pixel_size_m=0.0,
        defocus_m=twin._defocus_m,
        dwell_time_s=settings.exposure_s,
        stage=twin._reported_stage(),
        is_beam_blanked=twin._blanked,
        scan_rotation_rad=0.0,
        beam_shift=shift,
        camera_length_m=twin._camera_length_m,
        collection_angles_rad=(0.0, max_angle),
        extra=extra,
    )
    # The exposure's own dose grows the film only once the pattern exists,
    # exactly as a raster's does: one acquisition is one picture of one sample.
    if deposited is not None:
        if damages:
            twin._grow_contamination(point=deposited)
        # And the account (DESIGN §3.35) gets it as a park's: the probe rested on one spot.
        spot = twin._config.resting_probe_diameter_m
        twin._book_dose(
            "exposure",
            *twin._on_specimen(deposited[0], deposited[1]),
            spot,
            spot,
            twin_dose.electrons(twin.current_probe_current(), settings.exposure_s),
            round=True,
        )
    twin._emit(
        "acquire_diffraction",
        camera=camera.name,
        exposure_s=settings.exposure_s,
        max_angle_rad=max_angle,
    )
    return Frame(data=data, metadata=metadata)


def acquire_4d(twin: TwinMicroscope, settings: FourDSettings) -> FourDStream:
    """A small scan that keeps the whole diffraction pattern.

    One direct multislice per probe position — the same reasoning as the
    Ronchigram: the diffraction plane deserves the supercell's own angular
    pixel, not PRISM's window grid. At ~3.6 ms per position on a 3 x 2
    cell and ~28 ms on the shipped 8 x 5 default, a 64 x 64 scan is 15 s
    and 2 minutes respectively (on a laptop). The scan comes
    back as a :class:`FourDStream` — one row of frames at a time, so a
    256 x 256 EMPAD scan never sits in memory, and
    the memory bound applies to ``collect()``, the materialised convenience,
    counting PATTERN bytes only. Every refusal below fires at the call,
    before a row exists; the clock and the dose follow the rows as they are
    taken, and a stream closed early charges only the rows it swept.
    Each position also carries a ``FrameMetadata``: ~2.4 kB beside a
    128 x 128 float32 pattern's 64 kB, so ~4 % on top at the EMPAD's shape
    and a larger share the smaller the camera.
    Nor is the scan paced by ``time_scale`` the way a park's dwell is:
    the multislice already runs orders of magnitude slower than the real
    20 us dwell it stands for, so sleeping on top would model nothing.

    Drift and scan noise apply per row, on the positions themselves — the
    positions are the twin's to move. ``TwinNoiseConfig.source_fwhm_m`` does
    not: it is an image effect, and a diffraction pattern is not an image
    of the specimen. ``TwinBackendConfig.illumination`` — the diffraction
    plane's own partial coherence — is refused rather than applied unless
    ``apply_to_4d`` says its cost is accepted, because a scan pays it PER
    PROBE POSITION and N x a two-minute scan is not a thing to discover
    after starting one. There is no exposure smear here: a 4D scan's drift
    is already in its raster, per position. And a DARK scan (the ``"4d"``
    row of ``twin_states.BEAM_RULES``) renders no patterns, so it
    sums none: its record says zero samples, the same single-exposure rule ``acquire_diffraction`` applies, because a dark
    frame has no diffraction plane to average over.
    Every position also carries the beam tilt in three parts — asked for,
    moved by, left in ``chi`` — at this plane's ``f = 1`` quantum
    (DESIGN §3.18); the split is pure and can refuse, so it is taken with
    the memory bound, before the first probe position.
    Shot noise and the camera's response do, through ``_camera_counts_from``:
    float32 counts in the camera's own gain, with no 16-bit well.
    A scan is dose: the swept rectangle joins the ledger exactly as
    ``acquire_stem_frames``'s does.
    """
    twin._ensure_open()
    if twin._mode is not OpticalMode.STEM:
        raise NotSupportedError("the twin backend acquires in STEM mode only")
    twin._sync_probe()  # the renderer at the semi-angle C2 gives now (DESIGN §3.45)
    if twin._wave is None:
        raise NotSupportedError(
            "this twin renders with physics 'analytic', whose worlds are projected "
            "densities and have no diffraction plane; use physics 'wave' with an "
            "atomic sample (configs/twin-mos2-wave.yaml)"
        )
    if twin.is_live_view_running():
        raise AdapterError("a live view holds the scan generator; stop it before a 4D scan")
    if twin._park_origin is not None:
        raise AdapterError("the beam is parked; unpark it before scanning")
    camera = resolve_camera(twin._config, settings.camera)
    # What earlier dose knocked out in this field (DESIGN §3.38), before the renderer is read:
    # the scan's own dose is booked when it ends, so the next acquisition sees it.
    twin._bring_damage_up()
    cos_a, cos_b = twin._tilt_cosines()
    region = settings.region
    if region is None:
        rows = cols = slice(0, settings.size_px)
    else:
        rows, cols = region.pixel_slice(settings.size_px)
    shape = (rows.stop - rows.start, cols.stop - cols.start)
    ny, nx = camera.shape
    # The same kind of guard, and eager for the same reason: a scan that would
    # run N multislices per position must be refused with the arithmetic
    # BEFORE the first one, not discovered N times slower than expected. No
    # drift path is passed — a 4D scan's drift is in its raster already.
    illumination = twin._config.illumination
    spread = twin._wave.illumination_spread(illumination)
    if spread.samples > 1 and not illumination.apply_to_4d:
        raise AdapterError(
            f"illumination is partially coherent ({spread.samples} probe states per "
            f"position) and this scan is {shape[0]}x{shape[1]} = "
            f"{shape[0] * shape[1]} positions, so it would run "
            f"{spread.samples * shape[0] * shape[1]} multislices instead of "
            f"{shape[0] * shape[1]}. Set illumination.apply_to_4d if that is what you "
            f"want, or leave illumination coherent for 4D — refused before the first "
            f"probe position."
        )
    if not illumination.apply_to_4d:
        spread = COHERENT
    # The same gate for frozen phonons: N configurations per pattern is N
    # multislices per position, refused with the arithmetic before the first
    # one unless the config says the bill is accepted; otherwise the scan is
    # taken on the still lattice, and its record says so.
    phonon_config = twin._config.phonons
    if not phonon_config.is_still and not phonon_config.apply_to_4d:
        raise AdapterError(
            f"phonons are configured ({phonon_config.configurations} frozen configurations "
            f"per pattern) and this scan is {shape[0]}x{shape[1]} = {shape[0] * shape[1]} "
            f"positions, so it would run {phonon_config.configurations * shape[0] * shape[1]} "
            f"multislices instead of {shape[0] * shape[1]}. Set phonons.apply_to_4d if that "
            f"is what you want, or leave phonons still for 4D — refused before the first "
            f"probe position."
        )
    phonons = twin._wave.phonon_model() if phonon_config.apply_to_4d else STILL
    # PURE, and it can REFUSE (a tilt past the headroom), so it belongs with
    # the memory bound above and not below the line where the clock starts
    # spending. Interpolation 1: every position here is a direct multislice on
    # the diffraction plane's own grid, so this is the f = 1 quantum.
    aperture_tilt, residual_tilt, tilt_quantum = twin._wave.beam_tilt_split(
        twin._beam_tilt_rad, twin._camera_length_m
    )
    max_angle = camera.max_angle_at(twin._camera_length_m)
    pixel_size_m = twin._fov_m / settings.size_px
    pattern_pixel, camera_pixel = twin._wave.diffraction_pixels(
        twin._camera_length_m, camera.shape, max_angle
    )
    # The raster, on the same pixel centres a STEM scan of the same field
    # would have swept — displaced by the drift, because a sample that
    # moved by +d shows what was at x - d, and then foreshortened by the
    # tilt about the stage position exactly as _render_canvas foreshortens
    # its own coordinates. The drift is a world-axis displacement, so it is
    # projected with the raster rather than after it.
    cx = float(twin._stage.x) + twin._beam_shift.x - twin._fov_m / 2.0
    cy = float(twin._stage.y) + twin._beam_shift.y - twin._fov_m / 2.0
    xs = cx + (np.arange(cols.start, cols.stop) + 0.5) * pixel_size_m
    ys = cy + (np.arange(rows.start, rows.stop) + 0.5) * pixel_size_m
    stage_now = twin._stage

    def _raster(offsets: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(world metres, the renderer's foreshortened coordinates).

        World metres first, so the truth's ``scan_position_m`` is the place
        on the specimen the probe actually landed on, tilt or no tilt.
        """
        world_x = xs[None, :] - offsets[:, 0][:, None]
        world_y = (ys - offsets[:, 1])[:, None] + np.zeros((1, shape[1]))
        world = np.stack([world_x.ravel(), world_y.ravel()], axis=-1)
        specimen = specimen_coordinates(world[:, 0], world[:, 1], stage_now)
        return world, np.stack(specimen, axis=-1)

    wave = twin._wave  # bound once: the None check above is this method's

    def _patterns(probe_positions: np.ndarray) -> Iterator[np.ndarray]:
        """The renderer's camera-grid patterns. Validates at THIS call."""
        return wave.diffraction(
            probe_positions,
            aberrations=twin._probe_aberrations(),
            tilt_rad=twin._beam_tilt_rad,
            camera_length_m=twin._camera_length_m,
            max_angle_rad=max_angle,
            shape=camera.shape,
            chunk=_FOURD_CHUNK,
            spread=spread,
            phonons=phonons,
        )

    def _dark() -> Iterator[np.ndarray]:
        """A dark scan: no beam, no patterns, and no multislice either.

        The blocks carry the same baseline a dark exposure reads
        rather than fractions of a beam there is none of, because a
        camera's dark frame is not zero — the detector's own offset and
        readout are then applied on top in ``_camera_counts_from``.
        """
        total = shape[0] * shape[1]
        for start in range(0, total, _FOURD_CHUNK):
            yield np.full(
                (min(_FOURD_CHUNK, total - start), ny, nx),
                BLANKED_MEAN_COUNTS,
                dtype=np.float32,
            )

    # The still raster, and the renderer's band check on it, BEFORE a
    # single thing is spent: `diffraction` validates eagerly and hands
    # back a generator, so a camera outside the band it builds is refused
    # here — with the clock where it was and the seeded stream where it
    # was, exactly as the memory bound above is. Constructing a generator
    # runs no multislice, so probing costs one coordinate transform.
    world, positions = _raster(np.zeros((shape[0], 2), dtype=np.float64))
    # Where the scan generator was told to put the probe: what a frame's ``scan_position_m``
    # says, as the column's would. Where it really landed, drift and all, is the truth's.
    nominal = world
    # Whether the beam reaches the specimen (the "4d" row of ``twin_states.BEAM_RULES``): the
    # high tension, the valves where the world needs them, and the blanker. What a 4D
    # scan does with the blanker in is not measured, so the blanker stops it on every
    # world. ``blanked`` stays what the blanker read.
    dark = not twin._beam_reaches_specimen("4d")
    blanked = twin._blanked
    blocks = _dark() if dark else _patterns(positions)

    # -- everything below here spends: the clock moves, the seeded
    # -- stream is drawn from, and the sample remembers the dose. The scan
    # -- is delivered ROW BY ROW: the clock advances
    # -- as each row is taken, and the dose of the rows actually swept is
    # -- charged when the scan ends — finished, stopped or abandoned.
    n_rows, n_cols = shape
    row_time = settings.dwell_time_s * n_cols
    started = twin._twin_time_s
    twin._advance_clock(twin._config.clock.acquire_overhead_s)
    # Where the sample is as each row of probe positions is visited. A
    # dark scan renders nothing, so it jitters nothing and draws
    # nothing from the stream — exactly as the raster path reasons, and
    # exactly why the guard is here rather than inside row_offsets_m,
    # which would otherwise be handed no generator to draw scan noise
    # from. Drawn NOW, at the call, so the seeded stream is consumed in the
    # order it always was: every row's offset, then every pattern's counts.
    if twin._sample_moves() and not dark:
        world, positions = _raster(
            twin._sample_offsets_m(
                n_rows, row_time, started, rng=twin._stream("scan_noise/4d", twin._rng)
            )
        )
        blocks = _patterns(positions)
    if dark:
        electrons = 1.0  # the dark blocks ARE the expectation
    else:
        electrons = twin.current_probe_current() / ELECTRON_CHARGE_C * settings.dwell_time_s
        electrons *= twin._config.detector_efficiency
    # The state the frames record, read once at the call: a row taken later
    # is still a row of THIS scan, at the defocus and shift it was commanded at.
    acquired_at = twin._stamp(started)
    corrector = twin._corrector_state()
    stage = twin._reported_stage()
    mode = twin._mode
    fov = twin._fov_m
    defocus_m = twin._defocus_m
    beam_shift = twin._beam_shift
    beam_tilt = twin._beam_tilt_rad
    camera_length_m = twin._camera_length_m
    aperture_rad = twin.current_alpha_rad()
    probe_current_a = twin.current_probe_current()
    # Hoisted: one pydantic dump for the scan, not one per probe
    # position. The dict itself is still copied per frame, below.
    region_dump = None if region is None else region.model_dump()
    # Hoisted for the same reason, and copied per frame for the same one.
    response_record = camera_response(twin._config, camera).as_record()
    phonon_record = (
        phonon_config.record()
        if (phonon_config.apply_to_4d and not dark)
        else {"configurations": 1, "rms_pm": {}, "seed": int(phonon_config.seed)}
    )
    illumination_record = {
        # A dark scan renders no patterns, so it sums none — the same rule
        # a dark exposure already applies, said once per scan here.
        "samples": 0 if dark else spread.samples,
        "source_fwhm_m": illumination.source_fwhm_m,
        "defocus_spread_m": illumination.defocus_spread_m,
        "exposure_smear": illumination.exposure_smear,
        # A 4D scan's drift is in its raster, per position — not in a smear.
        "drift_path_m": (0.0, 0.0),
    }
    # A 4D scan is a scan: the same beam over the same rectangle for the
    # same dwell, whatever is read out at the other end. The rectangle is
    # the rows actually swept, settled when the scan ends.
    charges_dose = twin._dose_damages("4d") and not dark
    dose_per_pixel = settings.dwell_time_s / pixel_size_m**2
    half = fov / 2.0
    sx = float(twin._stage.x) + beam_shift.x
    sy = float(twin._stage.y) + beam_shift.y
    x0 = sx - half + cols.start * pixel_size_m
    x1 = x0 + n_cols * pixel_size_m
    y0 = sy - half + rows.start * pixel_size_m

    # What the frames' metadata does not carry (DESIGN §3.42), kept once for the scan: its frames
    # share one key, so ``frame_truth`` picks a frame's own true position by its scan index.
    twin._keep_truth(
        camera.name,
        started,
        {
            "pattern_pixel_rad": pattern_pixel,
            "phonons": dict(phonon_record),
            "beam_tilt_aperture_rad": aperture_tilt,
            "beam_tilt_residual_rad": residual_tilt,
            "beam_tilt_quantum_rad": tilt_quantum,
            "illumination": dict(illumination_record),
            "sample_rotation_rad": float(getattr(twin._sample, "rotation_rad", 0.0)),
            "scan_positions_m": np.array(world, dtype=np.float64),
        },
        acquired_at,
    )
    # One stream for the scan's camera counts (DESIGN §3.44): its patterns are one draw.
    counts_rng = twin._stream(f"4d/{camera.name}", twin._rng)

    def _frame(index: int, pattern: np.ndarray) -> Frame:
        iy, ix = divmod(index, n_cols)
        data = twin._camera_counts_from(
            camera, np.asarray(pattern, dtype=np.float64) * electrons, counts_rng
        )
        return Frame(
            data=data,
            metadata=FrameMetadata(
                acquired_at=acquired_at,
                detector=camera.name,
                optical_mode=mode,
                field_of_view_m=fov,
                # Angles, not metres: the scan pitch is in extra, where it
                # cannot be mistaken for this frame's own pixel (an angle).
                pixel_size_m=0.0,
                defocus_m=defocus_m,
                dwell_time_s=settings.dwell_time_s,
                stage=stage,
                is_beam_blanked=blanked,
                scan_rotation_rad=0.0,
                beam_shift=beam_shift,
                camera_length_m=camera_length_m,
                collection_angles_rad=(0.0, max_angle),
                extra={
                    "source": "twin",
                    "plane": "diffraction",
                    # A copy per frame: one shared dict would make every
                    # frame's record the same object, so a consumer editing
                    # one would edit all.
                    "aberrations": dict(corrector),
                    "twin_time_s": started,
                    "angular_pixel_rad": camera_pixel,
                    "max_angle_rad": max_angle,
                    "aperture_rad": aperture_rad,
                    "camera_response": dict(response_record),
                    "probe_current_a": probe_current_a,
                    "beam_tilt_rad": beam_tilt,
                    "scan_index": (iy, ix),
                    "scan_shape": shape,
                    # The raster as commanded; the true landing is frame_truth's.
                    "scan_position_m": (float(nominal[index, 0]), float(nominal[index, 1])),
                    "scan_pixel_size_m": pixel_size_m,
                    **({} if region_dump is None else {"region": dict(region_dump)}),
                },
            ),
        )

    def _rows() -> Iterator[tuple[int, tuple[Frame, ...]]]:
        """One row of frames at a time; settle the scan however it ends."""
        rows_done = 0
        row: list[Frame] = []
        index = 0
        try:
            for block in blocks:
                for pattern in block:
                    row.append(_frame(index, pattern))
                    index += 1
                    if len(row) == n_cols:
                        # The row's dwell has elapsed once its last position
                        # is read out; the frames' own time stays the scan's.
                        twin._advance_clock(row_time)
                        rows_done += 1
                        taken, row = tuple(row), []
                        yield rows_done - 1, taken
        finally:
            # The scan is over — finished, stopped between rows, or dropped.
            # What it swept is dose, and only that: a stop after two rows of
            # 256 charges two rows, and grows the film by two rows' worth.
            if charges_dose and rows_done > 0:
                deposited = (x0, y0, x1, y0 + rows_done * pixel_size_m, dose_per_pixel)
                twin._dose_rects.append(deposited)
                twin._grow_contamination(rect=deposited)
            if not dark and rows_done > 0:
                # The account (DESIGN §3.35) takes a 4D scan as it takes a raster: its electrons
                # over the rows it swept, whatever read them out, so it damages as a scan does.
                swept = rows_done * pixel_size_m
                twin._book_dose(
                    "4d",
                    *twin._on_specimen((x0 + x1) / 2.0, y0 + swept / 2.0),
                    (x1 - x0) / cos_b,
                    swept / cos_a,
                    twin_dose.electrons(
                        twin.current_probe_current(), settings.dwell_time_s * rows_done * n_cols
                    ),
                    round=False,
                )
            twin._emit(
                "acquire_4d",
                camera=camera.name,
                size_px=settings.size_px,
                dwell_time_s=settings.dwell_time_s,
                positions=rows_done * n_cols,
                complete=rows_done == n_rows,
            )

    electrons_per_pattern = (
        0.0 if dark else probe_current_a / ELECTRON_CHARGE_C * settings.dwell_time_s
    )
    record: dict[str, object] = {
        "plane": "diffraction",
        "camera": camera.name,
        "scan_shape": shape,
        "pattern_shape": (ny, nx),
        "dwell_time_s": settings.dwell_time_s,
        "scan_pixel_size_m": pixel_size_m,
        "angular_pixel_rad": camera_pixel,
        "max_angle_rad": max_angle,
        "camera_length_m": camera_length_m,
        "probe_current_a": probe_current_a,
        "electrons_per_pattern": electrons_per_pattern,
        "dose_e_per_m2": 0.0 if dark else electrons_per_pattern / pixel_size_m**2,
        "twin_time_s": started,
        "blanked": blanked,
        # The crystal's rotation about the optic axis, the pattern grid and the phonons are the
        # truth's (frame_truth of any of the scan's frames), not the series' (DESIGN §3.42).
        **({} if region_dump is None else {"region": dict(region_dump)}),
    }
    return FourDStream(
        scan_shape=shape,
        pattern_shape=(ny, nx),
        camera=camera.name,
        record=record,
        rows=_rows(),
        # The bound applies to holding the set, not to streaming it: collect()
        # asks this before the first row, with the numbers.
        collect_guard=lambda: refuse_past_the_memory_bound(
            shape, camera, twin._config.max_4d_bytes
        ),
    )


__all__ = [
    "acquire_4d",
    "acquire_diffraction",
    "refuse_past_the_memory_bound",
    "resolve_camera",
]
