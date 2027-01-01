"""Digital-twin Microscope adapter — a synthetic STEM world, no hardware needed.

The twin renders a seeded sample world (``adapters.twin_samples``: gaussian
nanoparticles by default, or Au particles on holey carbon with lattice
fringes via ``config.sample``) analytically over a low-amplitude amorphous
background texture (multi-octave 2-D value noise hashed in world
coordinates, so it tracks stage moves and rescales with the field of view),
models alpha/beta stage tilt as a projection (the sampled window foreshortens
by 1/cos about the stage position, where the tilt axis crosses the beam, and
the image brightens by the mass-thickness factor
1/(cos(alpha)*cos(beta))), convolves with the aberrated probe PSF
(``physics.aberrations``: CEOS low-order C1/A1/B2/A2 plus beam tilt, C1
being the defocus), and draws Poisson shot noise, so recipes exercise the
exact code paths they will use on the real instrument. Aberration and
beam-tilt state is driven through the generic string-control seam
(``set_control_value`` with CEOS names) and rides in ``snapshot().extra``
["aberrations"] so the engine's state discipline covers it.

That analytic path is one of two. Under ``config.physics == "wave"`` the
stage carries an ``AtomicSample`` instead of a density, and every frame is a
wave-optical calculation — multislice through a cached S-matrix, each
detector an integration of the diffraction plane at the collection angles
the configured camera length puts it at, counts from probe current × dwell
(``adapters.wave_renderer``). The analytic path is
untouched by it and stays bit-for-bit. The wave path's damage is MoS2's, put into
its atoms (``twin_wave_damage``). On every path one switch decides whether imaging
damages: ``dose_from_imaging``, off by default, while a park or an exposure always
does (``_dose_damages``, DESIGN §3.38).

Beam shift is
the typed ``BeamShift`` seam (``set_beam_shift`` / ``park_beam``, also
reachable as the ``beam_shift.x/.y`` controls) and rides in
``snapshot().beam_shift``; it displaces the probe, and therefore the whole
sampled field, at the specimen plane — which is what makes a park land
somewhere real, and a park sputters (DESIGN §3.12). The noise-free
pipeline is deterministic for a given seed and state; only the Poisson draw
varies between acquisitions.
"""

from __future__ import annotations

import contextlib
import dataclasses
import datetime as _dt
import math
import threading
import time
import zlib
from collections.abc import Callable, Iterator, Mapping, Sequence
from typing import Any

import numpy as np

from ..config import (
    ANALYTIC_SAMPLES,
    CORRECTOR_TERMS,
    CameraGeometry,
    CetaDiffractionConfig,
    DetectorGeometry,
    SampleSpec,
    SegmentGeometry,
    TwinBackendConfig,
    TwinNoiseConfig,
    find_segment,
)
from ..errors import (
    AdapterError,
    ConfigError,
    NotSupportedError,
    SafetyError,
    SurveySafetyViolation,
)
from ..events import EventBus
from ..instrument.microscope import (
    BEAM_SHIFT_CONTROLS,
    DETECTOR_INSERTED,
    DETECTOR_RETRACTED,
    CetaPermit,
    Microscope,
    offer_completed_frames,
)
from ..instrument.types import (
    BeamShift,
    DiffractionSettings,
    FourDSettings,
    FourDStream,
    Frame,
    FrameMetadata,
    InstrumentInfo,
    OpticalMode,
    PiezoState,
    ScanSettings,
    StagePosition,
    StateSnapshot,
    TimingOverheads,
    utc_now,
)
from ..physics import Aberrations
from ..physics.gold_film import GoldFilm
from ..physics.wave.cache import SMatrixCache
from ..physics.wave.structure import structure_hash
from ..survey_contract import MotionPolicy, SurveyContract
from . import (
    twin_actions,
    twin_crystals,
    twin_damage,
    twin_diffraction,
    twin_dose,
    twin_emission,
    twin_facts,
    twin_illumination,
    twin_kikuchi,
    twin_levels,
    twin_models,
    twin_noise,
    twin_raster,
    twin_release,
    twin_spot,
    twin_stage,
    twin_wave_damage,
    twin_weather,
)
from .twin_lamella import LamellaHalfGrid
from .twin_raster import (
    BLANKED_MEAN_COUNTS as _BLANKED_MEAN_COUNTS,
)
from .twin_raster import (
    ELECTRON_CHARGE_C as _ELECTRON_CHARGE_C,
)
from .twin_raster import (
    TILT_ABS_MAX_RAD as _TILT_ABS_MAX_RAD,
)
from .twin_raster import RasterState
from .twin_samples import (
    METRE_TO_ANGSTROM,
    AtomicSample,
    AuHoleySample,
    HalfGridSample,
    MoS2Sample,
    NanoparticleSample,
    SampleModel,
    grid_profile,
)
from .twin_scene import SceneHalfGrid
from .twin_states import TwinStatesMixin
from .twin_tem import TwinTemMixin
from .twin_transfer_grid import TransferGridSample
from .wave_renderer import WaveRenderer

# Twin world model constants (fixed by the module contract, not site constants).
# The sample worlds themselves (particle layouts, holey carbon, lattice
# fringes, background texture) live in ``twin_samples``.
_DOSE_RATE_COUNTS_PER_S = 2e9
_BEAM_TILT_ABS_MAX_RAD = 50e-3  # |tau| clamp per axis, radians
# The deflector reach for beam shift / park (radius from the unshifted
# centre) is config: ``TwinBackendConfig.beam_shift_max_m``, mirroring the
# AutoScript default. A twin without a reach could not reproduce the
# refusal the driver's pre-write bound exists for — and it is refused, never
# clamped: a park is positional intent, and a silent clamp would hold the
# beam somewhere the caller did not choose, possibly on the very region it
# was dodging.
# The corrector's low-order coefficients: real/imag Cartesian split of the
# complex CEOS values (see physics.aberrations), settable via the generic
# string-control seam. C1 is deliberately absent: it aliases defocus_m.
_ABERRATION_PARTS = {
    "A1.x": ("_a1_m", "real"),
    "A1.y": ("_a1_m", "imag"),
    "B2.x": ("_b2_m", "real"),
    "B2.y": ("_b2_m", "imag"),
    "A2.x": ("_a2_m", "real"),
    "A2.y": ("_a2_m", "imag"),
}

# The twin's field-of-view execution range, metres. The floor was 10 nm while
# every world was an analytic density; the wave path (config ``physics:
# wave``) images single unit cells, where a 1-2 nm field is the working
# magnification, so it is now one ångström. It bounds what the scan geometry
# may express, and says nothing about resolution: what a given magnification
# actually resolves is the renderer's own guard against the Nyquist pitch
# (``wave_renderer._UNRESOLVED_PITCHES``), which hands back the flat film
# when the pixels are too coarse. Raising the ceiling is a separate question.
_FOV_MIN_M = 1e-10
_FOV_MAX_M = 1e-4
_DEFOCUS_ABS_MAX_M = 1e-4

# The twin's camera-length execution range, metres (an execution range like
# _FOV_MIN_M, not a site fact — the site's values live in the config table).
_CAMERA_LENGTH_MIN_M = 0.02
_CAMERA_LENGTH_MAX_M = 2.0

# Temporal fidelity constants, from recorded real-world numbers: a 512² @ 2 µs
# frame is ~0.52 s of
# physical scan and the per-call framework/setup overhead is the same order.
# All are multiplied by ``config.time_scale`` (0 = instant, 1 = realistic),
# so the default test/CI behavior is unchanged.
_ACQUIRE_OVERHEAD_S = 0.4  # per-acquisition setup/readout overhead
_STAGE_SETTLE_S = 0.3  # stage move settle
# Matches the AutoScript adapter: how long stop_live_view waits for its pump.
_LIVE_VIEW_JOIN_S = 5.0

_OPTICS_SETTLE_S = 0.05  # defocus / field-of-view settle
# Live-scan reveal: row bands per frame. Short scans use proportionally fewer
# bands (never fewer than 2 when a sink is installed, so an observer always
# sees at least one genuine partial before the complete frame).
_SCAN_BANDS_MAX = 24
_SCAN_BANDS_FULL_AT_S = 0.5  # durations >= this get the full band count

_INITIAL_FOV_M = 2e-6
_INITIAL_DEFOCUS_M = 1e-6  # deliberately off-focus so autofocus has work to do

# The usable STEM set is exactly BF-S / DF-S / HAADF, the three scanning
# detectors of a Spectra Ultra; the twin speaks the same names so recipe
# defaults work unchanged on both.
# Polarity follows a MEASURED column, not textbook geometry: at the
# 22.4 µm survey setting DF-S read vacuum bright and grid dark, so the twin
# inverts it like the BF pair. The twin's job is to behave like a column.
_DETECTORS = ["HAADF", "BF-S", "DF-S"]
#: A detector's offset as a named control: ``detector_offset.HAADF`` (DESIGN §3.14.1).
_OFFSET_CONTROL = "detector_offset."
#: The gun lens as a named control (DESIGN §3.45): AutoScript's
#: ``source.field_emission_gun.gun_lens_value``, 1-8.
_GUN_LENS_CONTROL = "gun_lens"
#: How many frames' truth ``frame_truth`` keeps, oldest dropped first: a session's worth, not
#: a live view's whole history.
_FRAME_TRUTH_KEPT = 4096
#: What a STEM frame's metadata does not carry because the column's does not: the twin's own
#: knowledge of the frame, kept for ``frame_truth`` instead (DESIGN §3.42).
STEM_TRUTH_KEYS = (
    "detector_levels",
    "sample",
    "specimen_evidence",
    "projected_imaging",
    # The wave path's beam tilt split into the beam grid's quanta: the tilt as set stays.
    "beam_tilt_aperture_rad",
    "beam_tilt_residual_rad",
    "beam_tilt_quantum_rad",
)
_INVERTED_DETECTORS = ("BF-S", "DF-S")
_EVENT_SOURCE = "adapter.twin"


def validate_twin_field_of_view(meters: float) -> float:
    """Validate and normalize a field of view against the twin's execution range."""
    meters = float(meters)
    if not (_FOV_MIN_M <= meters <= _FOV_MAX_M):
        raise AdapterError(f"field of view {meters} m outside [{_FOV_MIN_M}, {_FOV_MAX_M}] m")
    return meters

# -- measured carrier response (half_grid world only) -------------------------
# On a FIB lift-out grid the three detectors do NOT differ by a sign: they
# differ by how much contrast they carry at all, and that is the whole
# difficulty of the edge search. Measured on a 300 kV probe-corrected column at
# the 22.4 um survey setting:
#
#   DF-S   ~4:1 vacuum/grid, vacuum bright        -> the edge finder
#   BF-S   6000 vs 5740 counts, ~5% contrast      -> real signal, nearly blind
#   HAADF  bulk as dark as vacuum, thin rims glow -> cannot separate grid/hole
#
# Modelling them as one shared inversion (which is what "idealized" does)
# makes BF-S look exactly as easy as DF-S, so a search tuned on the twin
# would never meet the regime that defeats a real run. These
# transfers map the sample's rendered field -- 0 vacuum, ~0.35 an
# electron-transparent window, 1 bulk 25 um Cu -- onto each detector's
# normalized signal.
_DF_S_VACUUM_TO_GRID_RATIO = 4.0  # measured
_BF_S_CONTRAST = 0.043  # measured: (6000 - 5740) / 6000
# HAADF as mass-thickness scattering with beam extinction, s ~ f * exp(-f/a).
# The shape is physics; ``a`` is fitted to the qualitative measurement (bulk
# indistinguishable from vacuum, windows bright) rather than measured -- the
# real curve needs a thickness series to pin down.
_HAADF_EXTINCTION_F = 0.15


def carrier_detector_signal(ideal: np.ndarray, detector: str) -> np.ndarray:
    """Normalized detector signal for the carrier world, per the measurement.

    Public because it is also how to draw the carrier *as a given detector
    would see it* - the search lab renders its whole-grid map through this,
    so the map and the frames acquired on it share one polarity instead of
    contradicting each other.
    """
    if detector == "DF-S":
        return 1.0 - (1.0 - 1.0 / _DF_S_VACUUM_TO_GRID_RATIO) * ideal
    if detector == "BF-S":
        return 1.0 - _BF_S_CONTRAST * ideal
    # HAADF: rises with thickness, then the beam stops getting through.
    peak = _HAADF_EXTINCTION_F * np.exp(-1.0)
    return ideal * np.exp(-ideal / _HAADF_EXTINCTION_F) / peak


#: The measured HAADF response on its rising branch, as a table to read backwards.
_HAADF_RISING_FIELD = np.linspace(0.0, _HAADF_EXTINCTION_F, 513)
_HAADF_RISING_SIGNAL = carrier_detector_signal(_HAADF_RISING_FIELD, "HAADF")


def _haadf_carrier_field(signal: np.ndarray) -> np.ndarray:
    """The level of the carrier's rendered field that the measured HAADF reads as ``signal``.

    A lamella says what the detector reads of it (``twin_lamella``); the carrier world's
    frames go through the measured response, which rises and then falls, so the lamella's
    levels are put on its rising branch.
    """
    return np.interp(np.clip(signal, 0.0, 1.0), _HAADF_RISING_SIGNAL, _HAADF_RISING_FIELD)


class TwinMicroscope(TwinTemMixin, TwinStatesMixin, Microscope):
    """Synthetic STEM column over a seeded sample world (``twin_samples``)."""

    def __init__(
        self,
        config: TwinBackendConfig,
        events: EventBus | None = None,
        *,
        survey_contract: SurveyContract | None = None,
        ceta_diffraction: CetaDiffractionConfig | None = None,
    ) -> None:
        self._config = config
        #: The config the twin was built with: its world (``twin_release``). ``_config`` may move
        #: on (a declared probe current, a start's reload state); the world it was built as does not.
        self._built_config = config
        self._events = events
        # Before anything emits: every write the twin reports passes through it. Its
        # clock is the twin's own, as an exposure's is.
        self._ceta = CetaPermit(ceta_diffraction, clock=lambda: self._twin_time_s)
        self._motion_policy = (
            None if survey_contract is None else MotionPolicy(survey_contract)
        )
        self._closed = False
        # The states the column can be in, healthy to start, and the truth's logs (DESIGN
        # §3.37): before anything emits, since every write is logged.
        self._init_states()
        # The column's measured facts this world is built with (DESIGN §3.41), checked here:
        # config.py may not import the twin.
        try:
            self.facts = twin_facts.resolve(config.facts, config.facts_overrides)
            #: Which of the twin's newer models this world runs (DESIGN §3.41).
            self.models = twin_models.resolve(config.models)
        except ValueError as exc:
            raise ConfigError(f"backend.{exc}") from exc
        # A world that draws its lamella's crystal from its seed (DESIGN §3.40, the model
        # ``crystal_from_seed``): the crystal, the zone, the turn and the cut, before the sample
        # is built. ``_built_config`` stays the world as configured, the switch and seed in it.
        self._crystal_draw: twin_crystals.CrystalDraw | None = None
        if self.models.on(twin_crystals.MODEL) and config.lamella is not None:
            self._crystal_draw = twin_crystals.draw(config.seed)
            config = twin_crystals.apply(config, self._crystal_draw)
            self._config = config

        # The seeded stream is created before the sample so the nanoparticle
        # world draws from it first and the shot noise continues where that
        # left off: the golden hashes pin both.
        self._rng = np.random.default_rng(config.seed)
        # The keyed streams' seed and how many times each kind has drawn (DESIGN §3.44, model
        # keyed_noise): reset with the stream above, by load_sample.
        self._stream_seed = int(config.seed)
        self._stream_calls: dict[str, int] = {}
        self._smatrix_cache = SMatrixCache(config.smatrix_cache_dir)
        self._sample_spec = config.sample_spec()
        self._wave: WaveRenderer | None = None
        self._sample = self._build_sample(self._sample_spec)

        self._mode = OpticalMode.STEM
        self._fov_m = _INITIAL_FOV_M
        self._defocus_m = _INITIAL_DEFOCUS_M
        #: The corrector's state, each term complex (DESIGN §3.35); ``None`` without one.
        #: ``_corrector_kicked`` says the first write since the last reload has landed.
        #: Every time the beam was on the specimen, in electrons (``twin_dose``, DESIGN §3.35).
        self._dose_events: list[twin_dose.DoseEvent] = []
        self._corrector: dict[str, complex] | None = None
        self._corrector_kicked = False
        if config.corrector is not None:
            self._corrector = {k: complex(*v) for k, v in config.corrector.start.items()}
        #: The column's weather (DESIGN §3.36): the probe's drift, by the clock alone.
        self._weather = (
            None if config.weather is None else twin_weather.ProbeDrift(config.weather, config.seed)
        )
        self._camera_length_m = float(config.camera_length_m)
        # The virtual clock: instrument time spent, not
        # wall time. Starts at zero with the twin and never goes back.
        self._twin_time_s = 0.0
        # The session's start on the wall clock: a frame is stamped this plus the twin's time
        # (DESIGN §3.43, model action_time), so two frames' stamps differ by the instrument time
        # between them, and two twins' frames never share a stamp.
        self._epoch = utc_now()
        # Until when (time.monotonic) a paced stage move is still under way: what
        # is_stage_moving reads at a time_scale above 0.
        self._stage_busy_until = 0.0
        # When the noise block was last set, on that clock: the start of a
        # relaxing drift's transient (0.0 for the block the config loaded).
        self._noise_set_at_s = 0.0
        # (twin time, unit x, unit y) of the last stage move that actually
        # travelled laterally — what the drift settle rings along.
        self._last_stage_move: tuple[float, float, float] | None = None
        #: The stage twice (DESIGN §3.35). ``_drive`` is the read-back: what was commanded,
        #: and all the outside ever sees. ``_stage`` is the stage as the optics see the
        #: specimen, which every renderer reads: the same object on the flat stage with no
        #: play, and otherwise what the goniometer makes of the drives' true positions.
        self._drive = StagePosition(x=0.0, y=0.0, z=0.0, alpha=0.0, beta=0.0)
        self._stage = self._drive
        self._play = twin_stage.Play(config.stage)
        self._pose: twin_stage.Pose | None = None
        self._update_stage(self._drive)
        self._blanked = False
        #: Detectors pulled out of the beam, by whole-detector name. Absent
        #: means inserted: the twin has always imaged through every detector,
        #: and that stays its default.
        self._retracted: set[str] = set()
        #: Gains set since the twin opened, by whole-detector name; the others
        #: read the configured ``detector_gain``.
        self._gains: dict[str, float] = {}
        #: Offsets set since the twin opened, by whole-detector name (the named control
        #: ``detector_offset.<name>``); the others read the preset's (DESIGN §3.14.1).
        self._offsets: dict[str, float] = {}
        #: What the twin knows of each frame it made beyond what the column writes in a
        #: frame's metadata, by (detector, instrument time at its start), with the frame's
        #: acquisition time to tell it from another twin's: ``frame_truth``.
        self._frame_truth: dict[tuple[str, float], tuple[Any, dict[str, Any]]] = {}
        self._frame_truth_lock = threading.Lock()
        #: Where the paused probe rests, frame fractions: the field's centre.
        self._paused_probe: tuple[float, float] = (0.5, 0.5)
        #: The piezo stage (DESIGN §3.24): its displacement at `_piezo_since_s`
        #: and the velocity it has moved at since, stage axes. At rest, zero,
        #: and then no path below changes by a bit.
        self._piezo_origin: tuple[float, float] = (0.0, 0.0)
        self._piezo_velocity: tuple[float, float] = (0.0, 0.0)
        self._piezo_since_s = 0.0
        #: A live-frame tool jogs from the GUI thread while the live pump reads
        #: the piezo from its own: the three fields above change as one.
        self._piezo_lock = threading.Lock()
        self._live_sink: Callable[[np.ndarray, dict], None] | None = None
        self._live_thread: threading.Thread | None = None
        # While a live view runs, the per-frame row-band reveal is muted:
        # the column streams whole frames only, and a twin
        # that also emitted partials would not behave like it.
        self._suppress_partials = False
        self._live_stop = threading.Event()
        # Corrector + deflector state: perfectly tuned by default (C1 lives in
        # _defocus_m — the single source; the twin starts off-focus, not
        # off-stig). Complex values per physics.aberrations conventions.
        self._a1_m: complex = 0j
        self._b2_m: complex = 0j
        self._a2_m: complex = 0j
        self._beam_tilt_rad: tuple[float, float] = (0.0, 0.0)
        self._psf_cache: dict[tuple, np.ndarray] = {}
        # Beam positioning (DESIGN §3.12): where the scan frame is centred,
        # and — while parked — where the probe rests. ``_park_origin`` is the
        # shift the first park of an episode found, which unpark restores.
        self._beam_shift = BeamShift()
        self._park_origin: BeamShift | None = None
        # The damage ledger, in WORLD coordinates so it survives stage moves
        # and rescales with the field of view like the sample itself. Points:
        # (x, y, seconds) from parks and exposures. Rects: (x0, y0, x1, y1,
        # seconds per m²) from scans and 4D scans, when ``dose_from_imaging``
        # is on (``_dose_damages``). Never cleared: the sample remembers, which
        # is the whole point of patterning.
        self._dose_points: list[tuple[float, float, float]] = []
        self._dose_rects: list[tuple[float, float, float, float, float]] = []
        # The contamination map's mean thickness at the last time the sample
        # was re-atomised, and how many times that has happened. Both are
        # written by _build_sample, which runs before either is read.
        self._contamination_built_a = 0.0
        self._contamination_rebuilds = 0
        # The TEM-mode surface's state (twin_tem): bookkeeping, no physics.
        self._init_tem()
        # The gun lens (DESIGN §3.45): no control on the column's interface, so it moves with a
        # register's Set or the twin-only door set_gun_lens. And the state the world's declared
        # currents hold at, which the beam's current is reckoned from.
        self._gun_lens = (
            float(self.facts.value("beam.start_gun_lens"))
            if "beam.start_gun_lens" in self.facts
            else twin_illumination.GUN_LENS_RANGE[0]  # a preset without it: the current stays put
        )
        self._illumination_anchor = self._illumination()
        # The probe's semi-angle holds at the C2 the world starts with (DESIGN §3.45), and the
        # config it renders with at another one, kept while neither changes.
        self._alpha_start_c2_um = self._illumination().c2_um
        self._alpha_config: tuple[TwinBackendConfig, float, TwinBackendConfig] | None = None
        # The cold FEG (DESIGN §3.46): flashed some hours before the world began, falling
        # since; the declared currents hold at the beam current it shows now.
        self._gun = (
            twin_emission.start(self.facts, config.seed)
            if twin_emission.NEEDS in self.facts
            else None  # a preset without the gun's facts: the current does not fall
        )
        self._beam_anchor_na = self._gun_beam_na()
        # A spot change moves the probe (DESIGN §3.48): each spot's C1 and A1 against the spot
        # the world declares, where its alignment holds; a random start's other spot is off it.
        self._spot_anchor = int(self._tem.spot_size_index)
        self._spot_optics = (
            twin_spot.draw(self.facts, config.seed)
            if twin_spot.NEEDS in self.facts
            else None  # a preset without the fact: the probe whatever the spot
        )

    # -- internals ----------------------------------------------------------

    def _ensure_open(self) -> None:
        if self._closed:
            raise AdapterError("twin adapter is closed")

    def _emit(self, name: str, **args: Any) -> None:
        self._ceta.saw(name)
        self._record_write(name, args)
        if self._events is not None and self._operator_writes():
            self._events.emit(_EVENT_SOURCE, "command", {"name": name, **args})

    def _build_sample(self, spec: SampleSpec) -> SampleModel | AtomicSample:
        """Put ``spec`` on the stage; the seeded rng and the wave renderer follow it.

        Analytic worlds are built exactly as before — the nanoparticle world
        draws from the twin's own generator so its render and shot-noise
        stream stay what the golden hashes pin. An atomic world under
        ``physics: wave`` gets a renderer over the S-matrix cache.

        The measured per-detector transfers were taken on a FIB grid, so they
        apply to the carrier world and nowhere else: the nanoparticle and
        holey-carbon worlds keep the shared inversion they were built
        against, bit-identical.
        """
        config = self._config
        self._carrier_response = spec.kind == "half_grid" and config.carrier_response == "measured"
        self._wave = None
        # An analytic world has no thickness map, so it clears the pair too:
        # a twin that burned a wave sample and then loaded a nanoparticle one
        # must not report the old film's build count.
        self._contamination_built_a = 0.0
        self._contamination_rebuilds = 0
        self._wave_damage: twin_wave_damage.WaveDamage | None = None
        self._damage_rebuilds = 0
        if config.physics == "wave":
            sample = AtomicSample.from_spec(spec, contamination_map=config.contamination.grows)
            self._contamination_built_a = (
                0.0 if sample.contamination is None else sample.contamination.mean_a
            )
            self._wave = WaveRenderer(sample, config, self._smatrix_cache)
            if spec.kind in twin_wave_damage.DAMAGED:
                # The dose account knocks out its sulfur as atoms the kernel images (DESIGN §3.38).
                self._wave_damage = twin_wave_damage.WaveDamage(sample)
            return sample
        if spec.kind == "au_holey":
            return AuHoleySample(spec.seed, spec.particle_count)
        if spec.kind == "au_film":
            return GoldFilm(seed=spec.seed, **spec.gold_film.model_dump())
        if spec.kind == "mos2":
            mos2 = MoS2Sample(spec.seed, spec.vacancy_fraction)
            # The dose that damages knocks out its sulfur (``twin_damage``), at the twin's
            # tension: a park's always, a frame's only with ``dose_from_imaging`` (DESIGN §3.38).
            mos2.dose_e_a2 = self._damaging_map_e_a2
            mos2.ht_v = config.ht_v
            return mos2
        if spec.kind == "transfer_grid":
            return TransferGridSample(spec.seed, spec.transfer_grid)
        if spec.kind == "scene_half_grid":
            # A seeded world from autoacem_scene (DESIGN §3.38): each detector's share of the
            # beam, as on the wave path, and its labels as truth.
            scene = SceneHalfGrid(
                spec.seed,
                spec.scene,
                ht_v=config.ht_v,
                alpha_rad=config.aperture_rad,
                mount_m=(spec.mount_offset_x_m, spec.mount_offset_y_m),
                rotation_rad=spec.carrier_rotation_rad,
            )
            # The dose that damages each place (``twin_damage``), by the one rule of DESIGN
            # §3.38; the truth reports the dose the account booked there, damaging or not.
            scene.dose_e_a2 = self._damaging_map_e_a2
            scene.account_e_a2 = self._dose_map_e_a2
            return scene
        if spec.kind == "half_grid" and config.lamella is not None:
            half_grid = LamellaHalfGrid(
                spec.seed,
                spec.lamella_count,
                spec.carrier_rotation_rad,
                profile=grid_profile(spec.carrier),
                mount_offset_x_m=spec.mount_offset_x_m,
                mount_offset_y_m=spec.mount_offset_y_m,
                lamella=config.lamella,
                field_of=_haadf_carrier_field if self._carrier_response else None,
                first_axis=twin_kikuchi.first_axis(config.zone_look),
                probe=(float(config.ht_v), float(config.aperture_rad)),
            )
            if self.models.on(twin_levels.MODEL) and config.haadf_full_scale_counts is not None:
                # The frames carry a dark level (DESIGN §3.14.1), so the cap's grain is drawn
                # at its own contrast: the spectrum's frames sat on a dark offset, and their
                # contrast was taken about a mean that included it.
                mean = float(self.facts.value("lamella.cap_psd_mean_counts"))
                dark = float(self.facts.value("lamella.cap_psd_dark_counts"))
                half_grid.set_cap_contrast_gain(mean / (mean - dark))
            return half_grid
        if spec.kind == "half_grid":
            return HalfGridSample(
                spec.seed,
                spec.lamella_count,
                spec.carrier_rotation_rad,
                profile=grid_profile(spec.carrier),
                mount_offset_x_m=spec.mount_offset_x_m,
                mount_offset_y_m=spec.mount_offset_y_m,
            )
        return NanoparticleSample(spec.seed, spec.particle_count, rng=self._rng)

    def current_sample(self) -> SampleSpec:
        """What is on the stage, as a value — the same spec the twin was built with."""
        return self._sample_spec

    def _settle(self, seconds: float) -> None:
        """Sleep a settle time scaled by ``time_scale`` (0 = instant)."""
        delay = seconds * self._config.time_scale
        if delay > 0.0:
            time.sleep(delay)

    # -- the virtual clock ----------------------------------------------------

    @property
    def twin_time_s(self) -> float:
        """Seconds of instrument time this twin has spent since it was built.

        Monotonic, and deliberately not wall clock: it advances by what the
        column would have spent — pixels times dwell, a park's dwell, an
        exposure, plus the configured overheads — so anything that depends on
        *when* a row was scanned (drift, above all) is deterministic at
        ``time_scale = 0``.

        It is recorded, never restored: ``snapshot`` carries it in
        ``extra["twin_time_s"]`` so a record says when it was taken, and
        ``restore`` leaves it alone, because a column cannot go back to
        Tuesday. ``load_sample`` does not reset it either — a new sample on
        the same stage, at a later time.
        """
        return self._twin_time_s

    def _advance_clock(self, seconds: float) -> float:
        """Advance the clock by ``seconds``; return the time BEFORE the advance.

        The return value is what an acquisition records: the moment it
        started, from which every row's time follows as
        ``started + row * row_time``.

        Like ``_rng`` and the dose ledger, this is a non-atomic
        read-modify-write on state the live-view pump thread also drives, so a
        pump running beside a caller can interleave two advances and lose one:
        the twin is single-owner by contract, and the clock is not the place
        that contract starts being enforced.
        """
        started = self._twin_time_s
        self._twin_time_s = started + max(0.0, float(seconds))
        return started

    def _times_actions(self) -> bool:
        """Whether this world charges the column's time for its actions (DESIGN §3.43)."""
        models = getattr(self, "models", None)
        facts = getattr(self, "facts", None)
        # A preset with no action times (a test's) cannot time them.
        return (
            models is not None and models.on(twin_actions.MODEL)
            and facts is not None and "time.stage.noop_s" in facts
        )  # fmt: skip

    def _spend_action(self, seconds: float) -> float:
        """An action the column takes ``seconds`` for: paced by ``time_scale`` like any settle,
        and charged to the clock. Returns the time before it, as ``_advance_clock`` does."""
        seconds = twin_actions.finite_seconds(seconds)
        self._settle(seconds)
        return self._advance_clock(seconds)

    def _stamp(self, twin_s: float | None = None) -> _dt.datetime:
        """When a frame or a snapshot was taken, as its metadata says it: the session's start
        plus the twin's time with ``action_time`` on (DESIGN §3.43), the wall clock with it
        off."""
        if not self._times_actions():
            return utc_now()
        at = self._twin_time_s if twin_s is None else float(twin_s)
        return self._epoch + _dt.timedelta(seconds=at)

    @contextlib.contextmanager
    def hold_clock(self) -> Iterator[None]:
        """Apply writes without spending instrument time.

        For the one caller whose writes are not the instrument doing anything:
        the hybrid re-syncing this twin from the column it shadows. Those
        writes command nothing — the column is already in that state — so
        charging them ``optics_settle_s`` and ``stage_settle_s`` would invent
        seconds a re-read never spent. The clock is restored on the way out,
        including on the way out through an exception.
        """
        held = self._twin_time_s
        try:
            yield
        finally:
            self._twin_time_s = held

    def _stream(self, kind: str, shared: np.random.Generator) -> np.random.Generator:
        """The random stream one draw of ``kind`` takes (DESIGN §3.44). With ``keyed_noise`` on,
        its own: seeded by the world's seed, the kind and how many times the kind has drawn, so a
        draw of another kind, or of another detector, never moves it. Off, ``shared``."""
        models = getattr(self, "models", None)
        if models is None or not models.on("keyed_noise"):
            return shared
        calls = self._stream_calls.get(kind, 0)
        self._stream_calls[kind] = calls + 1
        key = [self._stream_seed % 2**63, zlib.crc32(kind.encode("utf-8")), calls]
        return np.random.default_rng(key)

    def _counts_from(
        self,
        expected: np.ndarray,
        detector: str | None = None,
        scale: float = 1.0,
        levels: twin_levels.Levels | None = None,
    ) -> np.ndarray:
        rng = self._stream(f"stem/{detector or 'any'}", self._rng)
        return twin_raster.counts_from(self._config, rng, expected, detector, scale, levels)

    # -- the detectors' levels (DESIGN §3.14.1) -------------------------------------------

    def _declared_counts_per_electron(self, dwell_s: float) -> float | None:
        """Counts per detected electron at the reference gain on a world that declares its
        level (``haadf_full_scale_counts``): the full scale is what a whole beam reads at the
        world's own probe current (the one it was built with), so the level follows the current
        and the counts per electron the dwell (an analogue detector reads a level). ``None`` on a
        world that counts electrons (the wave path, or no full scale)."""
        full_scale = self._config.haadf_full_scale_counts
        if full_scale is None or self._wave is not None:
            return None
        efficiency = (
            self._config.detector_efficiency if isinstance(self._sample, SceneHalfGrid) else 1.0
        )
        electrons = self._built_config.probe_current_a / _ELECTRON_CHARGE_C * dwell_s
        return full_scale / (electrons * efficiency)

    def _detector_offset(self, detector: str) -> float:
        whole = twin_levels.whole_detector(detector)
        return self._offsets.get(whole, twin_levels.channel(self.facts, whole).default_offset)

    def _detector_levels(
        self, detector: str, dwell_s: float, per_electron: float | None
    ) -> twin_levels.Levels:
        """How ``detector``'s frame turns electrons into counts at its gain and offset now."""
        ch = twin_levels.channel(self.facts, detector)
        whole = twin_levels.whole_detector(detector)
        reference = float(self._config.detector_gain)
        gain = self._gains.get(whole, reference)
        factor = twin_levels.gain_factor(
            gain, reference, float(self.facts.value("detector.gain_exponent"))
        )
        offset = self._detector_offset(whole)
        if per_electron is not None:
            return twin_levels.Levels(
                analogue=True,
                gain_factor=factor,
                counts_per_electron=factor * per_electron,
                shift_counts=twin_levels.dark_counts(ch, offset),
                read_noise_counts=twin_levels.read_noise_counts(ch, dwell_s),
                lag1=ch.lag1,
            )
        # A world that counts electrons: a change of offset moves its counts by what it moves
        # the column's level, in the column's electrons at this dwell.
        shift = 0.0
        key = twin_levels.FACT_KEYS.get(whole)
        per_e_key = f"detector.{key}.counts_per_electron"
        if offset != ch.default_offset and per_e_key in self.facts:
            column_per_e = float(self.facts.value(per_e_key)) * (
                twin_levels.REFERENCE_DWELL_S / dwell_s
            )
            shift = (twin_levels.dark_counts(ch, offset) - ch.dark_counts) / column_per_e
        return twin_levels.Levels(
            analogue=False,
            gain_factor=factor,
            counts_per_electron=1.0,
            shift_counts=shift,
            read_noise_counts=0.0,
            lag1=0.0,
        )

    def _probe_place(self) -> tuple[float, float]:
        """Where the resting probe is on the specimen, in the specimen's own coordinates."""
        u, v = self._paused_probe
        x = float(self._stage.x) + self._beam_shift.x + (u - 0.5) * self._fov_m
        y = float(self._stage.y) + self._beam_shift.y + (v - 0.5) * self._fov_m
        return self._on_specimen(x, y)

    def _probe_transmission(self) -> float:
        """The share of the resting probe that the specimen lets through to the screen."""
        transmission = getattr(self._sample, "transmission", None)
        if transmission is None:
            return 1.0
        return float(transmission(*self._probe_place()))

    def zone_truth(self) -> tuple[float, float] | None:
        """Truth: how far the crystal under the resting probe is off its zone, degrees of
        (alpha, beta); ``None`` off any crystal. A twin-only door."""
        self._ensure_open()
        return twin_kikuchi.off_zone_deg(self)

    def _camera_counts_from(
        self,
        camera: CameraGeometry,
        expected: np.ndarray,
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        """A camera frame's counts: float32 in the camera's own response, no 16-bit well. A 4D
        scan passes one stream for all its patterns; an exposure takes its own."""
        if rng is None:
            rng = self._stream(f"exposure/{camera.name}", self._rng)
        return twin_raster.camera_counts_from(self._config, rng, camera, expected)

    def _paced_reveal(self, data: np.ndarray, detector: str, settings: ScanSettings) -> None:
        """Pace one detector's scan and feed the live sink row band by row band.

        The frame is already fully rendered; this only *reveals* it over the
        realistic scan duration (dwell × pixels + acquisition overhead, both
        scaled by ``time_scale``), sleeping between bands and handing the sink
        partial copies whose unscanned rows are zeros. The final call always
        carries the complete frame (fraction 1.0). Pacing consumes no RNG and
        sink exceptions are swallowed — observation must not perturb control.

        The pixels are the ones actually swept — ``data``'s own shape, which
        for a ``ScanSettings.region`` is the crop, not the full raster. A
        region is a *shorter* scan at the same magnification (the whole point
        of it, DESIGN §3.12): pricing one as a full frame made a twenty-pass
        patterning region take twenty minutes where its own estimate said
        seconds.
        """
        sink = None if self._suppress_partials else self._live_sink
        if self._config.time_scale == 0.0 and sink is None:
            return  # exactly today's instant behavior
        swept = int(data.shape[0]) * int(data.shape[1])
        duration = self._config.time_scale * (
            settings.dwell_time_s * swept + _ACQUIRE_OVERHEAD_S
        )
        bands = _SCAN_BANDS_MAX
        if duration < _SCAN_BANDS_FULL_AT_S:
            bands = int(_SCAN_BANDS_MAX * duration / _SCAN_BANDS_FULL_AT_S)
        bands = max(2 if sink is not None else 1, min(bands, data.shape[0]))
        step = duration / bands
        for band in range(1, bands + 1):
            if step > 0.0:
                time.sleep(step)
            if sink is None:
                continue
            rows_done = data.shape[0] * band // bands
            if band < bands:
                partial = np.zeros_like(data)
                partial[:rows_done] = data[:rows_done]
            else:
                partial = data.copy()  # complete frame, always delivered last
            info = {
                "detector": detector,
                "rows_done": rows_done,
                "rows_total": data.shape[0],
                "fraction": rows_done / data.shape[0],
            }
            with contextlib.suppress(Exception):  # observation must not perturb control
                sink(partial, info)

    def _raster_state(self) -> RasterState:
        """The render pipeline's view of this twin, rebuilt per acquisition.

        Cheap (twelve attribute reads) and deliberately not cached: the twin's
        optical state changes under it constantly, and a stale canvas is the
        one bug this seam could introduce.
        """
        return RasterState(
            config=self._sync_probe(),
            sample=self._sample,
            wave=self._wave,
            fov_m=self._fov_m,
            stage=self._stage,
            beam_shift=self._beam_shift,
            camera_length_m=self._camera_length_m,
            aberrations=self._probe_aberrations(),
            beam_tilt_rad=self._beam_tilt_rad,
            dose_points=self._dose_points,
            dose_rects=self._dose_rects,
            psf_cache=self._psf_cache,
        )

    def _drift_geometry(
        self, offsets_px: np.ndarray | None, size_px: int | None = None
    ) -> tuple[np.ndarray | None, np.ndarray | None, tuple[int, int]]:
        noise = self._config.noise
        return twin_raster.drift_geometry(
            offsets_px,
            distortion=noise.scan_distortion if noise.distorts_the_raster else None,
            size_px=size_px,
        )

    def _tilt_cosines(self) -> tuple[float, float]:
        return twin_raster.tilt_cosines(self._stage)

    def _foreshorten(self) -> np.ndarray:
        return twin_raster.foreshorten(self._stage)

    def _on_specimen(self, x_m: float, y_m: float) -> tuple[float, float]:
        """A world point (the stage plus a beam shift or an offset, metres) in the tilted
        specimen's own coordinates, foreshortened about the stage position as every renderer
        samples it (``twin_raster.specimen_coordinates``)."""
        xs, ys = twin_raster.specimen_coordinates(
            np.array([x_m], dtype=np.float64), np.array([y_m], dtype=np.float64), self._stage
        )
        return float(xs[0]), float(ys[0])

    def _refuse_unreachable_detectors(self, names: Sequence[str]) -> None:
        """Refuse detector names this twin cannot render, saying WHICH failure it is.

        Two different failures wear the same shape. A segment name the
        detector TABLE knows but this physics cannot produce is a one-line
        config fix; a name nobody has heard of is a typo. Both paths that
        take a detector name — the acquisition and the bare render — ask
        here, so a segment asked of the analytic twin is refused wherever it
        is asked rather than answered with the plain field and no signal
        that anything was ignored.
        """
        available = self.list_stem_detectors()
        segments = self.list_stem_segments()
        unknown = [d for d in names if d not in available and d not in segments]
        if not unknown:
            return
        if self._wave is None:
            in_table = [d for d in unknown if find_segment(self._config.detectors, d)]
            if in_table:
                raise NotSupportedError(
                    f"segment(s) {in_table} need the wave physics: the analytic twin "
                    f"renders one field per detector and has no diffraction plane to "
                    f"divide into sectors. Set physics: wave on the twin backend."
                )
        raise NotSupportedError(
            f"unknown STEM detector(s) {unknown}; available: {available + segments}"
        )

    def _render_canvas(
        self,
        settings: ScanSettings,
        detector: str | None = None,
        *,
        base_px: np.ndarray | None = None,
        pads: tuple[int, int] = (0, 0),
    ) -> np.ndarray:
        # Both branches, not just the wave one: the analytic renderer draws a
        # single field and would otherwise answer a segment name with it,
        # byte-identical to the whole detector's and silently wrong. The
        # refusal stayed on this side of the seam because telling a segment
        # the physics cannot produce from a name nobody has heard of means
        # reading the configured roster and this twin's physics — the
        # instrument's question, not the raster's. Nothing between here and
        # the pipeline can raise or draw, so the frame does not depend on
        # where it is asked.
        self._refuse_unreachable_detectors([detector or "HAADF"])
        self._bring_damage_up()
        return twin_raster.render_canvas(
            self._raster_state(), settings, detector, base_px=base_px, pads=pads
        )

    def _read_raster(
        self,
        canvas: np.ndarray,
        settings: ScanSettings,
        residual_px: np.ndarray | None,
        pads: tuple[int, int],
    ) -> np.ndarray:
        noise = self._config.noise
        return twin_raster.read_raster(
            canvas,
            settings,
            residual_px,
            pads,
            distortion=noise.scan_distortion if noise.distorts_the_raster else None,
        )

    def _ideal_image(
        self,
        settings: ScanSettings,
        detector: str | None = None,
        *,
        offsets_px: np.ndarray | None = None,
    ) -> np.ndarray:
        """The noise-free frame this state renders: a canvas, and the raster read off it.

        ``offsets_px`` is the drifted raster, ``None``
        the un-drifted one. The finite-source blur is deliberately NOT here:
        it acts on what a detector would have integrated, so it belongs
        between the per-detector conversion and this read-back — which is
        why ``acquire_stem_frames`` calls the three pieces itself rather
        than this convenience.
        """
        base, residual, pads = self._drift_geometry(offsets_px, settings.size_px)
        canvas = self._render_canvas(settings, detector, base_px=base, pads=pads)
        return self._read_raster(canvas, settings, residual, pads)

    def _removal(self, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
        return twin_raster.removal(self._config, self._dose_points, self._dose_rects, xs, ys)

    def _current_aberrations(self) -> Aberrations:
        """The live low-order aberration state; C1 is sourced from defocus_m.

        The round residuals C3/C5 ride along from the config: nothing drives
        them (they are not controls), but they shape the probe's tails, and
        without this they were unreachable on the twin at all.
        """
        state = self._corrector
        if state is None:
            return Aberrations(
                c1_m=self._probe_defocus_m(),
                a1_m=self._a1_m,
                b2_m=self._b2_m,
                a2_m=self._a2_m,
                c3_m=self._config.c3_m,
                c5_m=self._config.c5_m,
            )
        # With a corrector the probe is all of it: the focus and the height, the three
        # controls, and every term the corrector holds. WD is the beam's tilt off the axis,
        # which the measured terms are already about, so it shapes nothing here.
        return Aberrations(
            c1_m=self._probe_defocus_m() + state.get("C1", 0j).real,
            a1_m=self._a1_m + state.get("A1", 0j),
            b2_m=self._b2_m + state.get("B2", 0j),
            a2_m=self._a2_m + state.get("A2", 0j),
            c3_m=self._config.c3_m + state.get("C3", 0j).real,
            c5_m=self._config.c5_m,
            s3_m=state.get("S3", 0j),
            a3_m=state.get("A3", 0j),
            b4_m=state.get("B4", 0j),
            d4_m=state.get("D4", 0j),
            a4_m=state.get("A4", 0j),
        )

    def _spot_shift(self) -> tuple[float, complex]:
        """What the spot adds to the probe against the world's own (DESIGN §3.48): C1 and A1,
        metres; nothing with the model off or a preset without its facts."""
        if self._spot_optics is None or not self.models.on(twin_spot.MODEL):
            return 0.0, 0j
        return twin_spot.shift(self._spot_optics, self._tem.spot_size_index, self._spot_anchor)

    def _probe_aberrations(self) -> Aberrations:
        """The probe the specimen meets: the live state above, plus the spot's shift (DESIGN
        §3.48) and the weather (DESIGN §3.36).

        Every renderer and every measurement of the probe reads this one. A read of a control
        does not (``_control_values``): a stigmator reads what was set on it, on the column as
        here, while the probe under it drifts.
        """
        probe = self._current_aberrations()
        spot_c1, spot_a1 = self._spot_shift()
        if spot_c1 != 0.0 or spot_a1 != 0j:
            probe = dataclasses.replace(
                probe, c1_m=probe.c1_m + spot_c1, a1_m=probe.a1_m + spot_a1
            )
        weather = self._config.weather
        if weather is None or self._weather is None:
            return probe
        drift = self._weather.at(self._twin_time_s)
        c1 = drift.get("C1", 0j).real + twin_weather.focus_settle_m(
            weather, self._twin_time_s, self._last_stage_move
        )
        if not drift and c1 == 0.0:
            return probe
        return dataclasses.replace(
            probe,
            c1_m=probe.c1_m + c1,
            a1_m=probe.a1_m + drift.get("A1", 0j),
            b2_m=probe.b2_m + drift.get("B2", 0j),
            a2_m=probe.a2_m + drift.get("A2", 0j),
            c3_m=probe.c3_m + drift.get("C3", 0j).real,
            s3_m=probe.s3_m + drift.get("S3", 0j),
            a3_m=probe.a3_m + drift.get("A3", 0j),
            b4_m=probe.b4_m + drift.get("B4", 0j),
            d4_m=probe.d4_m + drift.get("D4", 0j),
            a4_m=probe.a4_m + drift.get("A4", 0j),
        )

    def scene_instances(self, px: int = 256) -> list[dict[str, Any]]:
        """Truth: the labelled objects in the current field of a scene world (DESIGN §3.38).

        Each is a dict: ``cls`` (carrier, post, lamella, thin_window, pt_cap, weld, redeposition,
        contamination, ...), ``id`` and ``parent_id`` (the hierarchy), ``box_m`` in the specimen
        frame, and its attributes. Empty for any other sample. A scorer reads it; an operator never
        does.
        """
        self._ensure_open()
        if not isinstance(self._sample, SceneHalfGrid):
            return []
        cx, cy = self._on_specimen(
            float(self._stage.x) + self._beam_shift.x, float(self._stage.y) + self._beam_shift.y
        )
        return self._sample.instances((cx, cy), float(self._fov_m), px=px)

    def weather_state(self) -> dict[str, tuple[float, float]]:
        """Truth: what the weather adds to the probe now, ``(x, y)`` metres; empty without it.

        ``C1`` is the probe's own drift and the focus's creep after the last move together.
        """
        self._ensure_open()
        weather = self._config.weather
        if weather is None or self._weather is None:
            return {}
        drift = self._weather.at(self._twin_time_s)
        settle = twin_weather.focus_settle_m(weather, self._twin_time_s, self._last_stage_move)
        if settle != 0.0 or "C1" in drift:
            drift["C1"] = drift.get("C1", 0j) + settle
        return {term: (value.real, value.imag) for term, value in drift.items()}

    def _keep_truth(
        self, detector: str, started: float, truth: Mapping[str, Any], acquired_at: Any
    ) -> None:
        """Keep what the twin knows of one frame beyond its metadata, for ``frame_truth``.

        A live view's frames are not kept: no caller ever holds them as frames, and an hour of
        them would push out the truth of the frames a session acquired."""
        if not truth or self._suppress_partials:
            return
        with self._frame_truth_lock:
            self._frame_truth[(detector, float(started))] = (acquired_at, dict(truth))
            while len(self._frame_truth) > _FRAME_TRUTH_KEPT:
                del self._frame_truth[next(iter(self._frame_truth))]

    def _split_truth(
        self,
        detector: str,
        started: float,
        extra: dict[str, Any],
        keys: Sequence[str],
        acquired_at: Any,
    ) -> dict[str, Any]:
        """Move ``keys`` out of a frame's ``extra`` into the twin's truth; return the extra."""
        truth = {key: extra.pop(key) for key in keys if key in extra}
        self._keep_truth(detector, started, truth, acquired_at)
        return extra

    def crystal_truth(self) -> dict[str, Any] | None:
        """Truth: the lamella's crystal as this world drew it from its seed (DESIGN §3.40): the
        crystal, the zone, the turn about the beam, the cut and the HAADF scale. ``None`` for a
        world that does not draw one (the model ``crystal_from_seed`` off, or no lamella)."""
        self._ensure_open()
        return None if self._crystal_draw is None else self._crystal_draw.truth()

    def probe_truth(self) -> dict[str, tuple[float, float]]:
        """Truth: the probe the specimen meets now, ``(x, y)`` metres per term (DESIGN §3.42).

        The controls' settings, the corrector's hold, the spot's shift, the weather, and for C1
        the objective's scale and the specimen's height: what every renderer draws with. A
        control reads only its setting; a scorer reads this."""
        self._ensure_open()
        probe = self._probe_aberrations()
        terms = {
            "C1": complex(probe.c1_m), "A1": probe.a1_m, "B2": probe.b2_m, "A2": probe.a2_m,
            "C3": complex(probe.c3_m), "S3": probe.s3_m, "A3": probe.a3_m, "B4": probe.b4_m,
            "D4": probe.d4_m, "A4": probe.a4_m, "C5": complex(probe.c5_m),
        }  # fmt: skip
        return {k: (v.real, v.imag) for k, v in terms.items()}

    def frame_truth(self, frame: Frame) -> dict[str, Any]:
        """Truth: what the twin knows of a frame it made that the column's metadata does not say.

        A twin frame's metadata carries what the column writes in its own, or what the operator
        set (DESIGN §3.42): the rest of what the twin knows when it draws a frame is kept here,
        by the frame's detector and its instrument time. For a STEM frame: the detector levels
        that drew its counts (counts per electron, dark level, read noise), the sample's spec
        and, on the projected path, the imaging model. For a TEM exposure: whether the beam was
        on the specimen, the beam's true current, size and centre, the apertures' true
        geometry, the true camera length and angular pixel, the phases and the crystal under
        the selected area. For the STEM-mode FluCam look: whether it was lit and what made the
        pattern. For a diffraction exposure or a 4D scan: how the renderer summed it (the
        illumination and its drift path, the phonons), its pattern grid, the beam tilt's quanta,
        and for a 4D frame where its probe really landed (``scan_position_m``, drift and stage
        error included; the metadata's is the raster as commanded) and the
        crystal's turn. A scorer reads it; an operator never does. Empty for a frame this twin
        did not make (its detector, instrument time and acquisition time must all match one it kept), for
        a live view's frame, or for one too old to be kept.
        """
        self._ensure_open()
        started = frame.metadata.extra.get("twin_time_s")
        if started is None:
            return {}
        with self._frame_truth_lock:
            kept = self._frame_truth.get((frame.metadata.detector, float(started)))
        if kept is None or kept[0] != frame.metadata.acquired_at:
            return {}
        truth = dict(kept[1])
        positions = truth.pop("scan_positions_m", None)
        index = frame.metadata.extra.get("scan_index")
        shape = frame.metadata.extra.get("scan_shape")
        if positions is not None and index is not None and shape is not None:
            # A 4D scan's frames share one key: each reads its own true landing.
            row = int(index[0]) * int(shape[1]) + int(index[1])
            truth["scan_position_m"] = (float(positions[row, 0]), float(positions[row, 1]))
        return truth

    # -- the corrector (twin-only doors, DESIGN §3.35) ------------------------------------

    def corrector_state(self) -> dict[str, tuple[float, float]] | None:
        """Truth: what the corrector holds now, ``(x, y)`` metres; ``None`` without one."""
        self._ensure_open()
        if self._corrector is None:
            return None
        return {k: (v.real, v.imag) for k, v in self._corrector.items()}

    def set_corrector_state(self, state: Mapping[str, tuple[float, float]]) -> None:
        """Put a whole state in, as loading a saved alignment does: nothing is kicked."""
        self._ensure_open()
        if self._corrector is None:
            raise NotSupportedError("this twin has no corrector (backend.corrector is unset)")
        unknown = set(state) - set(CORRECTOR_TERMS)
        if unknown:
            raise AdapterError(f"unknown corrector term(s) {sorted(unknown)}")
        self._corrector = {k: complex(float(v[0]), float(v[1])) for k, v in state.items()}
        self._emit("set_corrector_state", terms=sorted(state))

    def correct_aberration(self, name: str, x: float, y: float = 0.0) -> None:
        """The corrector takes ``(x, y)`` of ``name`` out, as CEOS's ``correctAberration``
        does (compensate). The first write after a reload lands with the measured kick.

        The write goes through the CEOS gateway, so with the gateway not running (the door
        ``set_gateway``, DESIGN §3.37) it is refused as AutoACEM's own client is refused: the
        socket's ``ConnectionRefusedError``, the corrector unchanged.
        """
        self._ensure_open()
        if self._corrector is None or self._config.corrector is None:
            raise NotSupportedError("this twin has no corrector (backend.corrector is unset)")
        self._refuse_if_gateway_down()
        if name not in CORRECTOR_TERMS:
            raise AdapterError(f"no corrector term {name!r}; the twin holds {CORRECTOR_TERMS}")
        value = complex(float(x), float(y))
        if not (math.isfinite(value.real) and math.isfinite(value.imag)):
            raise AdapterError(f"correct_aberration {name}: {x}, {y} is not finite")
        if not self._corrector_kicked:
            self._corrector_kicked = True
            for term, kick in self._config.corrector.first_write_kick.items():
                self._corrector[term] = self._corrector.get(term, 0j) + complex(*kick)
        self._corrector[name] = self._corrector.get(name, 0j) - value
        self._settle(_OPTICS_SETTLE_S)
        self._advance_clock(self._config.clock.optics_settle_s)
        self._emit("correct_aberration", term=name, x=value.real, y=value.imag)

    def reload_alignment(self) -> None:
        """What reloading the alignment file does to the corrector: back to its coarse
        start, with the first write's kick to come again. A twin without one does nothing."""
        self._ensure_open()
        if self._corrector is None or self._config.corrector is None:
            return
        self._corrector = {k: complex(*v) for k, v in self._config.corrector.start.items()}
        self._corrector_kicked = False
        self._emit("reload_alignment")

    def _probe_defocus_m(self) -> float:
        """The probe's defocus at the specimen: the objective's setting, less the height.

        On the flat stage that is the setting itself. On the goniometer a specimen above the
        eucentric plane is above the probe's crossover, one for one (DESIGN §3.35).
        """
        if self._pose is None:
            return self._defocus_m
        return self._config.stage.defocus_scale * self._defocus_m - self._pose.lab_height_m

    def _psf_blur(self, image: np.ndarray, px: float) -> np.ndarray:
        return twin_raster.psf_blur(
            self._psf_cache, self._probe_aberrations(), self._beam_tilt_rad, image, px,
            twin_raster.probe_optics(self._probe_config()),
        )

    def _psf_transfer(self, px: float, shape: tuple[int, int]) -> np.ndarray:
        return twin_raster.psf_transfer(
            self._psf_cache, self._probe_aberrations(), self._beam_tilt_rad, px, shape,
            twin_raster.probe_optics(self._probe_config()),
        )

    # -- identity / capabilities -------------------------------------------

    def describe(self) -> InstrumentInfo:
        self._ensure_open()
        return InstrumentInfo(
            vendor="AutoACEM",
            model="Digital Twin",
            backend="twin",
            serial_number=None,
        )

    def list_stem_detectors(self) -> list[str]:
        self._ensure_open()
        # On the wave path a detector is its configured geometry, so the
        # reachable set is exactly the table's; the analytic path renders one
        # field and names the transfers it knows.
        if self._wave is not None or isinstance(self._sample, SceneHalfGrid):
            return [g.name for g in self._config.detectors]
        return list(_DETECTORS)

    def list_stem_segments(self) -> list[str]:
        """Every addressable segment of the configured detectors, in table order.

        Empty on the analytic path: that renderer produces one field per
        detector and has no diffraction plane to divide into sectors, so a
        segment there would be a number with nothing behind it.
        """
        self._ensure_open()
        if self._wave is None:
            return []
        return [name for geometry in self._config.detectors for name in geometry.segment_names()]

    def timing_overheads(self) -> TimingOverheads:
        """What a park and a scan cost this twin beyond their beam time.

        Nothing has to move, so a park is free — but an acquisition is not:
        the twin charges every scan the same ``_ACQUIRE_OVERHEAD_S`` its
        pacing sleeps for, scaled by ``time_scale``. Reporting zero while the
        pacing charged 0.4 s a pass is what made a twenty-pass region take
        minutes against an estimate that said seconds. A config that names
        ``scan_overhead_s`` outright still wins: an explicit number is a
        measurement, and a measurement is never overruled.
        """
        if "scan_overhead_s" in self._config.model_fields_set and self._config.scan_overhead_s > 0:
            # (A zero is what a config rebuilt from its own dump carries, not a measurement.)
            scan_s = self._config.scan_overhead_s
        elif self._config.clock.acquire_overhead_s > 0.0:
            # What the clock itself charges a frame beyond its pixels (DESIGN §3.43): a plan
            # that budgets against drift budgets in instrument time. The per-pixel readout
            # (``acquire_per_pixel_s``) grows with the frame and is not an overhead per scan.
            scan_s = self._config.clock.acquire_overhead_s
        else:
            scan_s = _ACQUIRE_OVERHEAD_S * self._config.time_scale
        return TimingOverheads(park_s=self._config.park_overhead_s, scan_s=scan_s)

    # -- optical mode -------------------------------------------------------

    def get_optical_mode(self) -> OpticalMode:
        self._ensure_open()
        return self._mode

    def set_optical_mode(self, mode: OpticalMode) -> None:
        self._ensure_open()
        try:
            mode = OpticalMode(mode)
        except ValueError as exc:
            raise AdapterError(f"unknown optical mode: {mode!r}") from exc
        self._mode = mode
        self._emit("set_optical_mode", mode=mode.value)

    # -- optics -------------------------------------------------------------

    def get_field_of_view(self) -> float:
        self._ensure_open()
        return self._fov_m

    def set_field_of_view(self, meters: float) -> None:
        self._ensure_open()
        meters = validate_twin_field_of_view(meters)
        self._fov_m = meters
        self._settle(_OPTICS_SETTLE_S)
        self._advance_clock(self._config.clock.optics_settle_s)
        self._emit("set_field_of_view", field_of_view_m=meters)

    def get_defocus(self) -> float:
        self._ensure_open()
        return self._defocus_m

    def set_defocus(self, meters: float) -> None:
        self._ensure_open()
        meters = float(meters)
        if not (abs(meters) <= _DEFOCUS_ABS_MAX_M):
            raise AdapterError(f"defocus {meters} m exceeds +/-{_DEFOCUS_ABS_MAX_M} m")
        self._defocus_m = meters
        self._settle(_OPTICS_SETTLE_S)
        self._advance_clock(self._config.clock.optics_settle_s)
        self._emit("set_defocus", defocus_m=meters)

    # -- camera length --------------------------------------------------------

    def get_camera_length(self) -> float:
        self._ensure_open()
        return self._camera_length_m

    def set_camera_length(self, meters: float) -> None:
        self._ensure_open()
        meters = float(meters)
        self._check_tem_camera_length(meters)
        # In TEM a camera length is one of the column's presets, which the
        # check above has already held it to (they reach 3.4 m). The range
        # below is the STEM detectors' execution range.
        in_tem = self._mode is OpticalMode.TEM
        if not in_tem and not (_CAMERA_LENGTH_MIN_M <= meters <= _CAMERA_LENGTH_MAX_M):
            raise AdapterError(
                f"camera length {meters} m outside "
                f"[{_CAMERA_LENGTH_MIN_M}, {_CAMERA_LENGTH_MAX_M}] m"
            )
        self._camera_length_m = meters
        self._settle(_OPTICS_SETTLE_S)
        self._advance_clock(self._config.clock.optics_settle_s)
        self._emit("set_camera_length", camera_length_m=meters)

    def detector_geometry(self, name: str) -> DetectorGeometry | None:
        """The configured geometry of a named detector, or None if the table lacks it."""
        for geometry in self._config.detectors:
            if geometry.name == name:
                return geometry
        return None

    def segment_geometry(self, name: str) -> SegmentGeometry | None:
        """The configured geometry of a named segment (``BF-S/Inner1``), or None.

        None for a whole detector's name too: a detector is not a segment.
        """
        return find_segment(self._config.detectors, name)

    def camera_geometry(self, name: str) -> CameraGeometry | None:
        """The configured geometry of a named camera, or None if the table lacks it."""
        for camera in self._config.cameras:
            if camera.name == name:
                return camera
        return None

    # -- generic controls (the Nion-style string-control seam) ---------------

    def _control_values(self) -> dict[str, float]:
        """Every named control the twin speaks, in SI units: what was set on each (DESIGN §3.42).

        A control reads what was set on it, on the column as here. C1 is the objective's
        setting, not the probe's defocus at the specimen (which also holds the height); A1, B2
        and A2 are the stigmator's and the twin-only knobs' settings, not what the corrector
        holds after a reload or a kick, and not the weather. The probe the specimen meets is
        ``_probe_aberrations``; a scorer reads it through ``corrector_state`` and
        ``weather_state``, an operator only through a measurement (a tableau). Reading a
        control and writing the value back therefore changes nothing, and neither does a
        snapshot restored: before, both added the corrector's hold a second time.
        """
        values = Aberrations(
            c1_m=self._defocus_m, a1_m=self._a1_m, b2_m=self._b2_m, a2_m=self._a2_m
        ).to_controls()
        values["beam_tilt.x"] = self._beam_tilt_rad[0]
        values["beam_tilt.y"] = self._beam_tilt_rad[1]
        return values

    def _corrector_state(self) -> dict[str, float]:
        """Snapshot carrier: the controls' settings + beam tilt, minus C1 (= defocus_m).

        Beam shift is deliberately not here: it rides in the typed
        ``snapshot().beam_shift`` field, restored once, by every backend that
        has it (the hybrid's AutoScript side included)."""
        values = self._control_values()
        del values["C1"]
        return values

    def _write_corrector(self, name: str, value: float) -> bool:
        """Store one corrector/deflector component; no clamp, settle, or event."""
        if name == "beam_tilt.x":
            self._beam_tilt_rad = (value, self._beam_tilt_rad[1])
        elif name == "beam_tilt.y":
            self._beam_tilt_rad = (self._beam_tilt_rad[0], value)
        elif name in _ABERRATION_PARTS:
            attr, part = _ABERRATION_PARTS[name]
            current: complex = getattr(self, attr)
            if part == "real":
                setattr(self, attr, complex(value, current.imag))
            else:
                setattr(self, attr, complex(current.real, value))
        else:
            return False
        return True

    def _offset_controls(self) -> dict[str, str]:
        """The detectors' offsets as named controls (DESIGN §3.14.1), name to detector: the
        AutoScript adapter does not speak them yet, so the seam is the string one, not a typed
        method."""
        return {f"{_OFFSET_CONTROL}{name}": name for name in self.list_stem_detectors()}

    def _available_controls(self) -> list[str]:
        return sorted([*self._control_values(), *self._offset_controls(), _GUN_LENS_CONTROL])

    def get_control_value(self, name: str) -> float:
        self._ensure_open()
        if name in BEAM_SHIFT_CONTROLS:
            return super().get_control_value(name)  # the typed seam, spelled as strings
        offsets = self._offset_controls()
        if name in offsets:
            return self._detector_offset(offsets[name])
        if name == _GUN_LENS_CONTROL:
            return self._gun_lens
        values = self._control_values()
        if name not in values:
            raise NotSupportedError(
                f"twin has no control named {name!r}; available: {self._available_controls()}"
            )
        return values[name]

    def _set_detector_offset(self, detector: str, offset: float) -> None:
        """A detector's offset, as the column's API takes it: refused outside its range where
        the range is recorded. No settle and no clock, like a gain."""
        try:
            twin_levels.check_offset(detector, twin_levels.channel(self.facts, detector), offset)
        except ValueError as exc:
            raise AdapterError(str(exc)) from exc
        self._offsets[detector] = offset
        self._emit("set_control_value", control=f"{_OFFSET_CONTROL}{detector}", value=offset)

    def set_control_value(self, name: str, value: float) -> None:
        self._ensure_open()
        value = float(value)
        if name in BEAM_SHIFT_CONTROLS:
            # Read-modify-write of the typed shift: the reach check, the
            # parked-probe refusal and the audit event are set_beam_shift's —
            # and so is the clock advance, which is why there is none here.
            super().set_control_value(name, value)
            return
        if name == "C1":
            # C1 IS the defocus — one source of truth, one clamp, one event,
            # one settle on the clock.
            self.set_defocus(value)
            return
        offsets = self._offset_controls()
        if name in offsets:
            self._set_detector_offset(offsets[name], value)
            return
        if name == _GUN_LENS_CONTROL:
            self.set_gun_lens(value)
            return
        if name in ("beam_tilt.x", "beam_tilt.y"):
            value = min(max(value, -_BEAM_TILT_ABS_MAX_RAD), _BEAM_TILT_ABS_MAX_RAD)
        elif name in _ABERRATION_PARTS and not (abs(value) <= _DEFOCUS_ABS_MAX_M):
            raise AdapterError(
                f"control {name!r} value {value} m exceeds +/-{_DEFOCUS_ABS_MAX_M} m"
            )
        if not self._write_corrector(name, value):
            raise NotSupportedError(
                f"twin has no control named {name!r}; "
                f"available: {self._available_controls()}"
            )
        self._settle(_OPTICS_SETTLE_S)
        self._advance_clock(self._config.clock.optics_settle_s)
        self._emit("set_control_value", control=name, value=value)

    # -- the piezo stage (DESIGN §3.24) ----------------------------------------

    def _piezo_at(self, times_s: Any) -> np.ndarray:
        """``(n, 2)`` piezo displacement at twin times, held at the travel's ends.

        A jog is a straight line in twin time from where it started; the travel
        clips it per axis, as a piezo at the end of its range stops there.
        """
        t = np.asarray(times_s, dtype=np.float64).reshape(-1)
        limit = float(self._config.piezo_range_m)
        with self._piezo_lock:
            origin, velocity, since = self._piezo_origin, self._piezo_velocity, self._piezo_since_s
        elapsed = np.clip(t - since, 0.0, None)
        out = np.empty((t.size, 2), dtype=np.float64)
        for axis in range(2):
            out[:, axis] = np.clip(origin[axis] + velocity[axis] * elapsed, -limit, limit)
        return out

    def _piezo_displaced(self) -> bool:
        return self._piezo_origin != (0.0, 0.0) or self._piezo_velocity != (0.0, 0.0)

    def _sample_moves(self) -> bool:
        """Whether the sample moves under the raster: drift, scan noise, or the piezo."""
        return self._config.noise.moves_the_raster or self._piezo_displaced()

    def _sample_offsets_m(
        self,
        rows: int,
        row_time_s: float,
        started_s: float,
        *,
        rng: Any = None,
        scan_noise: bool = True,
    ) -> np.ndarray:
        """Where the sample sits against the field of view as each row is swept.

        ``twin_noise.row_offsets_m`` is where the SAMPLE has drifted to in stage
        axes; the piezo moves the field of view the same way, so what the raster
        sees is the difference. A jog at the drift's own velocity makes it a
        constant — the drift cancelled for every row of every scan. With the
        piezo at rest nothing is subtracted, so the path is the one it was.
        """
        noise = self._config.noise
        if not scan_noise:
            noise = noise.model_copy(update={"scan_noise_rms_m": 0.0})
        offsets = twin_noise.row_offsets_m(
            noise,
            rows,
            row_time_s,
            started_s,
            last_stage_move=self._last_stage_move,
            rng=rng,
            trajectory_start_s=self._noise_set_at_s,
        )
        if self._piezo_displaced() and rows > 0:
            times = float(started_s) + np.arange(int(rows), dtype=np.float64) * float(row_time_s)
            offsets = offsets - self._piezo_at(times)
        return offsets

    def get_piezo_state(self) -> PiezoState:
        self._ensure_open()
        x, y = (float(v) for v in self._piezo_at([self._twin_time_s])[0])
        vx, vy = self._piezo_velocity
        limit = float(self._config.piezo_range_m)
        moving = any(
            v != 0.0 and not (abs(p) >= limit and math.copysign(1.0, v) == math.copysign(1.0, p))
            for v, p in ((vx, x), (vy, y))
        )
        return PiezoState(x=x, y=y, vx=vx, vy=vy, moving=moving)

    def get_piezo_limits(self) -> dict[str, tuple[float, float]]:
        limit = float(self._config.piezo_range_m)
        return {"x": (-limit, limit), "y": (-limit, limit)}

    def _piezo_rebase(self, velocity: tuple[float, float]) -> None:
        now = self._twin_time_s
        x, y = self._piezo_at([now])[0]
        with self._piezo_lock:
            self._piezo_origin = (float(x), float(y))
            self._piezo_since_s = now
            self._piezo_velocity = velocity

    def start_piezo_jog(self, vx_m_per_s: float, vy_m_per_s: float) -> None:
        self._ensure_open()
        velocity = (float(vx_m_per_s), float(vy_m_per_s))
        if not all(math.isfinite(v) for v in velocity):
            raise AdapterError(f"a jog velocity must be finite, got {velocity}")
        self._piezo_rebase(velocity)
        self._emit("start_piezo_jog", vx_m_per_s=velocity[0], vy_m_per_s=velocity[1])

    def stop_piezo_jog(self) -> None:
        self._ensure_open()
        if self._piezo_velocity == (0.0, 0.0):
            return
        self._piezo_rebase((0.0, 0.0))
        self._emit("stop_piezo_jog")

    # -- detector insertion ---------------------------------------------------

    def _check_whole_detector(self, detector: str) -> str:
        if detector not in self.list_stem_detectors():
            hint = (
                "; a segment moves with its detector — name the detector"
                if "/" in detector
                else ""
            )
            raise AdapterError(
                f"no STEM detector named {detector!r}; have "
                f"{self.list_stem_detectors()}{hint}"
            )
        return detector

    def get_detector_insertion(self, detector: str) -> str:
        self._ensure_open()
        self._check_whole_detector(detector)
        return DETECTOR_RETRACTED if detector in self._retracted else DETECTOR_INSERTED

    def set_detector_inserted(self, detector: str, inserted: bool) -> None:
        self._ensure_open()
        self._check_whole_detector(detector)
        if (detector not in self._retracted) == bool(inserted):
            return
        if inserted:
            self._retracted.discard(detector)
        else:
            self._retracted.add(detector)
        if self._times_actions():
            self._spend_action(twin_actions.detector_s(self.facts, detector, bool(inserted)))
        self._emit("insert_detector" if inserted else "retract_detector", detector=detector)

    def get_detector_gain(self, detector: str) -> float:
        self._ensure_open()
        self._check_whole_detector(detector)
        return self._gains.get(detector, float(self._config.detector_gain))

    def set_detector_gain(self, detector: str, gain: float) -> None:
        """The column's API refuses a gain outside its range; so does the twin."""
        self._ensure_open()
        self._check_whole_detector(detector)
        gain = float(gain)
        low, high = self._config.detector_gain_range
        if not low <= gain <= high:  # NaN fails
            raise AdapterError(f"{detector} gain {gain} is outside {low:g}-{high:g}")
        self._gains[detector] = gain
        self._emit("set_detector_gain", detector=detector, gain=gain)

    # -- the paused probe -----------------------------------------------------------

    def get_paused_probe_position(self) -> tuple[float, float]:
        self._ensure_open()
        self._require_stem_scan("the paused probe")
        return self._paused_probe

    def set_paused_probe_position(self, x: float, y: float) -> None:
        self._ensure_open()
        self._require_stem_scan("the paused probe")
        x, y = float(x), float(y)
        if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):  # NaN fails
            raise AdapterError(f"the paused probe at ({x}, {y}) is off the field (0 to 1)")
        self._paused_probe = (x, y)
        self._emit("set_paused_probe_position", x=x, y=y)

    def _require_stem_scan(self, what: str) -> None:
        if self._mode is not OpticalMode.STEM:
            raise AdapterError(
                f"{what} is STEM-only; the twin is in {self._mode.value}: switch to STEM first"
            )

    def _unread_detectors(self, detectors: Sequence[str]) -> set[str]:
        """What a scan of ``detectors`` cannot read, after the column's own inserts.

        The two halves follow what a column does, and one of them
        is only a hypothesis. A SEGMENT of a retracted detector: the server
        inserts the detector to acquire and leaves it in, so the twin does
        too. A WHOLE retracted detector reads exact zeros: whether a column's
        whole-detector call inserts it is not known, and zeros is the stricter
        answer. It lets a recipe's no-signal guard be tested here.
        """
        unread: set[str] = set()
        for name in detectors:
            detector, _, segment = name.partition("/")
            if detector not in self._retracted:
                continue
            if segment:
                self._retracted.discard(detector)
                if self._times_actions():
                    # The server inserts it first, at the insertion's own time.
                    self._spend_action(twin_actions.detector_s(self.facts, detector, True))
                self._emit("insert_detector", detector=detector, by="segment acquisition")
            else:
                unread.add(name)
        return unread

    # -- beam ---------------------------------------------------------------

    def blank_beam(self) -> None:
        self._ensure_open()
        self._blanked = True
        self._emit("blank_beam")

    def unblank_beam(self) -> None:
        self._ensure_open()
        self._blanked = False
        self._emit("unblank_beam")

    def is_beam_blanked(self) -> bool:
        self._ensure_open()
        return self._blanked

    # -- beam position (DESIGN §3.12) ----------------------------------------

    def _validate_shift(self, shift: BeamShift) -> BeamShift:
        shift = BeamShift(x=float(shift.x), y=float(shift.y))
        limit = self._config.beam_shift_max_m
        if not (shift.radius <= limit):
            raise SafetyError(
                f"beam shift of {shift.radius * 1e6:.2f} um exceeds the deflector reach "
                f"of {limit * 1e6:.1f} um (beam_shift_max_m) — refused, not clamped"
            )
        return shift

    def get_beam_shift(self) -> BeamShift:
        self._ensure_open()
        return self._beam_shift

    def set_beam_shift(self, shift: BeamShift) -> None:
        self._ensure_open()
        if self._park_origin is not None:
            raise AdapterError("the beam is parked; unpark it before shifting the scan frame")
        shift = self._validate_shift(shift)
        self._beam_shift = shift
        self._settle(_OPTICS_SETTLE_S)
        self._advance_clock(self._config.clock.optics_settle_s)
        self._emit("set_beam_shift", x_m=shift.x, y_m=shift.y)

    def park_beam(self, shift: BeamShift, dwell_s: float) -> None:
        self._ensure_open()
        dwell_s = float(dwell_s)
        if dwell_s < 0.0:
            raise AdapterError(f"park dwell must be >= 0 s, got {dwell_s}")
        if self.is_live_view_running():
            raise AdapterError("a live view holds the scan generator; stop it before parking")
        shift = self._validate_shift(shift)
        if self._park_origin is None:
            self._park_origin = self._beam_shift
        self._beam_shift = shift
        # Dose lands only if the beam reaches the sample (the "park" row of
        # ``twin_states.BEAM_RULES``). A park is a region scan, and on some columns a
        # scan exposes whatever the blanker reads: on a world with
        # ``scan_ignores_blanker`` a blanked park burns. Elsewhere, and with
        # the high tension away or the valves closed, the park is a dry move.
        if dwell_s > 0.0 and self._beam_reaches_specimen("park"):
            if self._dose_damages("park"):  # always: a probe at rest (DESIGN §3.38)
                self._dose_points.append(
                    (float(self._stage.x) + shift.x, float(self._stage.y) + shift.y, dwell_s)
                )
                self._grow_contamination(point=self._dose_points[-1])
            spot = self._config.resting_probe_diameter_m
            self._book_dose(
                "park",
                *self._on_specimen(float(self._stage.x) + shift.x, float(self._stage.y) + shift.y),
                spot, spot,
                twin_dose.electrons(self.current_probe_current(), dwell_s),
                round=True,
            )
        self._settle(dwell_s)
        # The dwell is beam time, so it is charged whether or not the beam is
        # blanked and whatever time_scale says: the probe really rested there.
        self._advance_clock(dwell_s)
        self._emit("park_beam", x_m=shift.x, y_m=shift.y, dwell_s=dwell_s, blanked=self._blanked)

    def unpark_beam(self) -> None:
        self._ensure_open()
        if self._park_origin is None:
            return
        self._beam_shift, self._park_origin = self._park_origin, None
        self._emit("unpark_beam", x_m=self._beam_shift.x, y_m=self._beam_shift.y)

    def is_beam_parked(self) -> bool:
        return self._park_origin is not None

    def _book_dose(
        self, kind: str, x_m: float, y_m: float, width_m: float, height_m: float,
        electrons: float, *, round: bool,
    ) -> None:
        self._dose_events.append(
            twin_dose.DoseEvent(
                kind=kind, x_m=float(x_m), y_m=float(y_m), width_m=float(width_m),
                height_m=float(height_m), round=round, electrons=float(electrons),
                at_s=self._twin_time_s,
            )
        )

    def _dose_damages(self, kind: str) -> bool:
        """Whether a dose of ``kind`` damages this world's specimen: the one switch every damage
        and mass-change model reads (DESIGN §3.38, "One switch for imaging damage").

        A park and a diffraction exposure always damage (the wave path's standing rule, §3.38);
        imaging (a scan, a FluCam look, a 4D scan, a TEM camera exposure) only with
        ``dose_from_imaging``, off by default. It decides the sputter and
        contamination ledgers' entries and which events of the account the knock-on models read.
        The account itself books every dose.
        """
        return twin_dose.damages(kind, self._config.dose_from_imaging)

    def _damaging_events(self) -> list[twin_dose.DoseEvent]:
        """The account's events that damage, by ``_dose_damages``."""
        return twin_dose.damaging(self._dose_events, self._config.dose_from_imaging)

    def _dose_map_e_a2(self, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
        """The dose the account has put on each place of the specimen frame's separable grid
        ``xs`` x ``ys``, e/A^2, damaging or not: what a scene world's truth reports."""
        return twin_damage.dose_map_e_a2(self._dose_events, xs, ys)

    def _damaging_map_e_a2(self, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
        """The dose that damages each place of the separable grid ``xs`` x ``ys``, e/A^2: what
        knocks out the analytic MoS2's sulfur and damages a scene world (``twin_damage``)."""
        return twin_damage.dose_map_e_a2(self._damaging_events(), xs, ys)

    def _damaging_dose_e_a2(self, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
        """The dose that damages the wave path's atoms at each point (specimen frame, metres),
        e/A^2, by the same rule (``_dose_damages``). It keeps every wave frame taken without
        ``dose_from_imaging`` bit-for-bit what it was."""
        return twin_damage.dose_at_points_e_a2(self._damaging_events(), xs, ys)

    def _bring_damage_up(self, centre_m: tuple[float, float] | None = None) -> None:
        """Put what the dose account has knocked out into the atoms the wave kernel images.

        The window is placed on the lattice around ``centre_m`` (specimen frame, metres; the
        field's centre by default), its sites brought up to their dose, and the renderer
        replaced when the window's atoms changed (``twin_wave_damage``). With no new dose and the
        same window nothing changes, so every detector of one acquisition sees one structure.
        Like a contamination rebuild, the new S-matrix is paid by the next render, and the
        spent structure is evicted unless it is the sample as loaded.
        """
        damage = self._wave_damage
        sample = self._sample
        if damage is None or self._wave is None or not isinstance(sample, AtomicSample):
            return
        if centre_m is None:
            centre_m = self._on_specimen(
                float(self._stage.x) + self._beam_shift.x,
                float(self._stage.y) + self._beam_shift.y,
            )
        damage.bring_up(centre_m, self._damaging_dose_e_a2, self._config.ht_v)
        crystal = damage.crystal(sample.crystal)
        if crystal is sample.crystal and self._wave.sample is sample:
            return  # an undamaged window, imaged by the sample's own renderer
        spent = structure_hash(self._wave.sample.crystal)
        wanted = structure_hash(crystal)
        if wanted == spent:
            return
        self._wave = WaveRenderer(
            AtomicSample(crystal, sample.rotation_rad, sample.spec),
            self._probe_config(),
            self._smatrix_cache,
        )
        self._damage_rebuilds += 1
        if spent not in {structure_hash(sample.base_crystal), structure_hash(sample.crystal), wanted}:
            self._smatrix_cache.evict(spent)

    def provenance(self) -> dict[str, Any]:
        """Truth: which twin this is, which world it was built as, its seed, and the start the
        session began from (DESIGN §3.39). What a score is compared beside."""
        return twin_release.provenance(self._built_config, self.start_state())

    def wave_damage(self) -> dict[str, object] | None:
        """What the beam has done to the wave path's MoS2, in the window last imaged and in the
        whole grain, and how many structures that cost; None for a sample that takes none.

        A twin-only door, as ``dose_account`` is: a column keeps no such book.
        """
        self._ensure_open()
        if self._wave_damage is None:
            return None
        return {**self._wave_damage.state(), "rebuilds": self._damage_rebuilds}

    def dose_account(self) -> list[twin_dose.DoseEvent]:
        """Every time the beam was on this sample, in order: scans, looks, parks and TEM
        exposures, each with its electrons, its place and what it was spread over.

        A twin-only door: a column keeps no such book. The other ledgers (``dose_ledger``)
        feed the sputtering and contamination models and are unchanged.
        """
        self._ensure_open()
        return list(self._dose_events)

    def dose_at(self, x_m: float, y_m: float) -> float:
        """The dose a place on the specimen has had, e/A^2: every event that covers it."""
        return float(sum(e.e_per_a2 for e in self.dose_account() if e.covers(x_m, y_m)))

    def dose_ledger(self) -> dict[str, float | int]:
        """How much the sample remembers: parks and scans, and the film they grew.

        The three contamination entries appear ONLY when the sample carries a
        thickness map. A sample with no film to grow has no thickness to
        report, and every caller comparing this against a literal
        ``{"points": ..., "scans": ...}`` is answered exactly as it was before
        contamination existed.
        """
        ledger: dict[str, float | int] = {
            "points": len(self._dose_points),
            "scans": len(self._dose_rects),
        }
        sample = self._sample
        if isinstance(sample, AtomicSample) and sample.contamination is not None:
            ledger["contamination_mean_a"] = sample.contamination.mean_a
            ledger["contamination_max_a"] = sample.contamination.max_a
            ledger["contamination_rebuilds"] = self._contamination_rebuilds
        # TEM exposures (DESIGN §3.29) appear only once there has been one, so
        # every literal comparison written before TEM still holds.
        exposures = self._tem.exposures
        if exposures:
            ledger["tem_exposures"] = len(exposures)
            ledger["tem_electrons"] = float(sum(e[3] for e in exposures))
        return ledger

    def _grow_contamination(
        self,
        *,
        point: tuple[float, float, float] | None = None,
        rect: tuple[float, float, float, float, float] | None = None,
    ) -> None:
        """Advance the sample's thickness map by one ledger entry's dose.

        Called at the END of the operation that deposited it, on the entry
        that operation added — never on whatever the ledger's tail happens to
        hold, which is why each caller keeps its own entry and fires this only
        inside the guard that appended it: an acquisition that deposits
        nothing (blanked, zero dwell, ``dose_from_imaging`` off) must not
        re-grow the previous one's. So a frame never shows the contamination
        its own dose grew — the next one does, which is also what a real
        column does within a frame's dwell.

        A park's film is grown over ``contamination.deposit_sigma_m``, and
        when that is None over ``crater_radius_m`` — the SPUTTERING crater's
        sigma, doing double duty because it is the same probe. A site that
        measures them apart sets ``deposit_sigma_m`` and this stops sharing.

        Every guard that decides whether dose landed belongs to the ledger, so
        this hook repeats none of them; it only asks whether growth is
        configured and whether there is a map to grow.
        """
        growth = self._config.contamination
        sample = self._sample
        if not growth.grows or not isinstance(sample, AtomicSample):
            return
        film = sample.contamination
        if film is None:
            return
        electrons_per_second = self.current_probe_current() / _ELECTRON_CHARGE_C
        if point is not None:
            x_m, y_m, seconds = point
            xy = sample.points_to_crystal_a(np.array([x_m]), np.array([y_m]))[0]
            sigma_m = growth.deposit_sigma_m
            if sigma_m is None:
                sigma_m = self._config.crater_radius_m
            film.deposit_point(
                float(xy[0]),
                float(xy[1]),
                electrons_per_second * float(seconds),
                sigma_a=sigma_m * METRE_TO_ANGSTROM,
                rate_a_per_e_per_a2=growth.growth_a_per_e_per_a2,
                max_thickness_a=growth.max_thickness_a,
            )
        if rect is not None:
            x0, y0, x1, y1, seconds_per_m2 = rect
            corners = sample.points_to_crystal_a(
                np.array([x0, x1, x1, x0]), np.array([y0, y0, y1, y1])
            )
            film.deposit_rect(
                corners,
                electrons_per_second * float(seconds_per_m2) / METRE_TO_ANGSTROM**2,
                rate_a_per_e_per_a2=growth.growth_a_per_e_per_a2,
                max_thickness_a=growth.max_thickness_a,
            )
        self._rebuild_contamination_if_it_has_moved()

    def _rebuild_contamination_if_it_has_moved(self) -> None:
        """Re-atomise the sample when the map's mean has moved by rebuild_step_a.

        This call itself is milliseconds — it draws the delta volume of carbon
        and swaps the renderer, and that is all it does (0.6-2.5 ms on a 2 x 2
        cell, 38 ms on the shipped 8 x 5, on a laptop). What is
        expensive is that a new structure needs a new S-matrix, and a
        ``WaveRenderer`` builds one only when it is first asked to render: the
        cost lands on the NEXT frame, seconds on a small supercell and minutes
        on a large one. So the policy is a threshold and not a rebuild per
        deposit — a burn of ten frames that adds less than the step costs one
        build, not ten — and the renderer is replaced here rather than kept,
        because its cached supercell images belong to the old atoms.

        A burn is a CHAIN, and each link replaces the last: the S-matrix the
        previous film left behind is evicted once the new sample is on the
        stage. Without that a burn to ``max_thickness_a`` at the default step
        is up to a hundred structures, and one entry is 127 MB on the shipped
        cell — 12.7 GB of films nothing will ever ask for again. Two entries
        are spared: the CLEAN lattice, never evicted, so reloading the bare
        flake stays free; and a film whose structure this rebuild did not
        actually change. A film the SPEC shipped is neither — it is the first
        link of the chain, and the first rebuild evicts it like any other.
        """
        sample = self._sample
        if not isinstance(sample, AtomicSample) or sample.contamination is None:
            return
        thickness = sample.contamination.mean_a
        step = self._config.contamination.rebuild_step_a
        if abs(thickness - self._contamination_built_a) < step:
            return
        previous = sample.crystal
        self._contamination_rebuilds += 1
        self._sample = sample.with_contamination(rebuild_index=self._contamination_rebuilds)
        self._wave = WaveRenderer(self._sample, self._probe_config(), self._smatrix_cache)
        self._contamination_built_a = thickness
        spent = structure_hash(previous)
        keep = {structure_hash(sample.base_crystal), structure_hash(self._sample.crystal)}
        if spent not in keep:
            self._smatrix_cache.evict(spent)

    # -- the sample -----------------------------------------------------------

    def load_sample(self, spec: SampleSpec) -> None:
        """Put a different sample on the stage.

        A twin-only door — a real column has no such command, so the
        ``Microscope`` ABC does not carry it. Refused while a live view holds
        the scan generator or the probe is parked (the single-owner rule, one
        layer down), and refused for a kind the configured ``physics`` has no
        model for; a refusal changes nothing, and neither does a spec that
        turns out to be unbuildable. The new sample has no old damage, so the
        dose ledger is cleared, and every render cache with it.

        The live-view guard is best effort, not a lock: ``stop_live_view``
        gives up on its pump thread after a join timeout and clears the
        handle anyway, so a wedged pump could still be reading ``_sample``
        when this returns. The real guard is the run-level single-owner rule
        at the service layer (DESIGN §4.0); this one only catches the
        ordinary mistake, with a message that says what to do about it.
        """
        self._ensure_open()
        if self.is_live_view_running():
            raise AdapterError(
                "a live view holds the scan generator; stop it before loading a sample"
            )
        if self._park_origin is not None:
            raise AdapterError("the beam is parked; unpark it before loading a sample")
        config = self._config
        if config.physics == "wave" and not spec.is_atomic:
            raise AdapterError(
                f"this twin renders with physics 'wave', which has no model for {spec.kind!r}"
            )
        if config.physics == "analytic" and spec.kind not in ANALYTIC_SAMPLES:
            raise AdapterError(
                f"this twin renders with physics 'analytic', which has no renderer for {spec.kind!r}"
            )
        # The swap is atomic. _build_sample writes _carrier_response and
        # _wave BEFORE it can fail — and it can: a 'file' spec reads a
        # structure off the disk — so everything it touches is captured first
        # and put back if the build raises. Half a sample on the stage would
        # be worse than none: the twin would answer current_sample() with the
        # old spec while rendering through the new world's broken half.
        # The seeded stream is reset before the world is built, exactly as
        # __init__ does it, so a spec reproduces the same sample whenever it
        # is loaded.
        keep = (
            self._rng,
            self._stream_seed,
            dict(self._stream_calls),
            self._sample,
            self._wave,
            self._carrier_response,
            self._contamination_built_a,
            self._contamination_rebuilds,
        )
        self._rng = np.random.default_rng(spec.seed)
        self._stream_seed, self._stream_calls = int(spec.seed), {}
        try:
            self._sample = self._build_sample(spec)
        except Exception as exc:
            (
                self._rng,
                self._stream_seed,
                self._stream_calls,
                self._sample,
                self._wave,
                self._carrier_response,
                self._contamination_built_a,
                self._contamination_rebuilds,
            ) = keep
            raise AdapterError(f"cannot put {spec.kind!r} on the stage: {exc}") from exc
        self._sample_spec = spec
        # The new sample has its own heights: the same drives, another place under the axis.
        self._update_stage(self._drive)
        self._dose_points.clear()
        self._dose_rects.clear()
        self._dose_events.clear()
        # The renderer's supercell images ARE sample content keyed by optical
        # state alone, and go with the renderer _build_sample just replaced.
        # The PSF transfer cache holds no sample, only optics, so this is
        # hygiene rather than correctness: a load starts from a clean slate.
        # The S-matrix cache is keyed by structure and rightly survives —
        # loading a sample back is then free.
        self._psf_cache.clear()
        self._emit("load_sample", **spec.model_dump(mode="json"))

    # -- the noise model: what the world does under the probe ------------------

    def current_noise(self) -> TwinNoiseConfig:
        """The noise block this twin acquires under — drift, settle, scan noise, the rest."""
        return self._config.noise

    def set_noise(self, noise: TwinNoiseConfig) -> None:
        """Change what the world does under the probe: drift, settle, scan noise, and the rest.

        A twin-only door like ``load_sample`` — a column has no drift knob —
        for driving a drift-correction recipe against a drift the operator
        chose rather than the one the site file shipped. The
        block is read afresh at every acquisition (``_raster_state`` is
        rebuilt per frame on purpose), so nothing is cached and the next
        frame, a live view's included, is taken under the new one. Deliberately
        NOT refused while a run owns the instrument: the world is allowed to
        change under a recipe — that is what a real sample does, and a
        recipe that claims to follow drift should be made to prove it.

        The backend config is re-validated as a whole rather than patched,
        so the cross-field rules keep holding: a ``source_fwhm_m`` here that
        disagrees with the diffraction plane's is refused by the same
        validator that refuses it at load time, and the old block stands.
        """
        self._ensure_open()
        try:
            config = TwinBackendConfig.model_validate({**self._config.model_dump(), "noise": noise})
        except ValueError as exc:
            raise AdapterError(f"cannot set the twin's noise: {exc}") from exc
        self._config = config
        # A relaxing drift's clock starts now: the block was set at this
        # moment, and a thermal transient decays from there.
        self._noise_set_at_s = self._twin_time_s
        self._emit("set_noise", **noise.model_dump(mode="json"))

    def _illumination(self) -> twin_illumination.Illumination:
        """What sets the beam's current now: the spot, the gun lens, the C2 aperture's diameter."""
        book = self._tem
        c2 = self._config.tem.apertures.get("C2")
        if c2 is None or not c2.names:
            c2_um = 70.0  # no C2 mechanism on this twin: a constant, so the current never moves
        else:
            selected = book.selected["C2"] if book.inserted.get("C2", False) else None
            c2_um = twin_illumination.aperture_um(selected, c2.names)
        return twin_illumination.Illumination(int(book.spot_size_index), self._gun_lens, c2_um)

    def _beam_factor(self) -> float:
        """How the beam's current now compares with the one the world declares: the column's
        table from the state the world started in (DESIGN §3.45), times the gun's beam current
        against the one it showed then (DESIGN §3.46); 1 with both models off."""
        factor = 1.0
        if self.models.on(twin_illumination.MODEL) and "beam.current_pa" in self.facts:
            factor = twin_illumination.factor(
                self.facts, self._illumination(), self._illumination_anchor
            )
        if self._gun_falls():
            factor *= self._gun_beam_na() / self._beam_anchor_na
        return factor

    # -- the cold FEG (DESIGN §3.46) ----------------------------------------------------------

    def _gun_falls(self) -> bool:
        """Whether this world's gun falls after a flash: the model on, and a preset with the
        gun's facts."""
        return self._gun is not None and self.models.on(twin_emission.MODEL)

    def _gun_beam_na(self) -> float:
        """The gun's beam current now, nA; 1 where the gun does not fall (a ratio's unit)."""
        if not self._gun_falls():
            return 1.0
        assert self._gun is not None
        return twin_emission.beam_current_na(self.facts, self._gun, self._twin_time_s)

    def gun_reading(self) -> dict[str, float | bool] | None:
        """Truth, and what the gun panel shows: the beam current, the emission, the extractor,
        whether a Low T flash is advised, the hours since the last flash. ``None`` where the gun
        does not fall (the model off, or a preset without the gun's facts)."""
        self._ensure_open()
        if not self._gun_falls():
            return None
        assert self._gun is not None
        return twin_emission.reading(self.facts, self._gun, self._twin_time_s)

    def flash_gun(self) -> None:
        """The flash itself, once the GUI's gun_flash has passed its checks and spent its time
        (``gui_twin``): the beam current and the emission come back to what this flash gives,
        and the advice goes. The column's interface has no flash a recipe may call;
        the GUI is the way in. A world whose gun does not fall records the flash only."""
        self._ensure_open()
        if self._gun_falls():
            assert self._gun is not None
            self._gun = twin_emission.flashed(
                self.facts, self._gun, int(self._config.seed), self._twin_time_s
            )
        self._emit("flash_gun")

    def _show_gun(self, *, emission_ua: float | None = None, advised: bool | None = None) -> bool:
        """A door's or a start's gun (``twin_states.set_gun``, ``twin_start``): the hour since
        the flash that shows ``emission_ua``, and an advice put on. False where the gun does not
        fall, and the caller keeps the panel's words instead."""
        if not self._gun_falls():
            return False
        assert self._gun is not None
        gun = self._gun
        if emission_ua is not None:
            try:
                gun = twin_emission.showing(gun, emission_ua, self._twin_time_s)
            except ValueError as exc:
                raise AdapterError(str(exc)) from exc
        if advised is not None:
            gun = dataclasses.replace(gun, advised=bool(advised))
        self._gun = gun
        return True

    # -- the probe's semi-angle (DESIGN §3.45) -----------------------------------------------

    def current_alpha_rad(self) -> float:
        """Truth: the probe's convergence semi-angle now, radians: the world's declared one at
        the C2 it started with, in proportion to the C2 aperture in now."""
        declared = float(self._config.aperture_rad)
        if not self.models.on(twin_illumination.ALPHA_MODEL):
            return declared
        return twin_illumination.alpha_rad(
            declared, self._illumination().c2_um, self._alpha_start_c2_um
        )

    def _probe_config(self) -> TwinBackendConfig:
        """The config the probe is rendered with: the world's, at the semi-angle C2 gives now."""
        alpha = self.current_alpha_rad()
        if alpha == float(self._config.aperture_rad):
            return self._config
        kept = self._alpha_config
        if kept is not None and kept[0] is self._config and kept[1] == alpha:
            return kept[2]
        config = self._config.model_copy(update={"aperture_rad": alpha})
        self._alpha_config = (self._config, alpha, config)
        return config

    def _sync_probe(self) -> TwinBackendConfig:
        """Bring what renders the probe to the semi-angle now, and return the config to render
        with: the wave path's renderer (its S-matrix is the angle's; diffraction and 4D use it)
        and a scene's detector shares. A lamella's columns keep their table (DESIGN §3.45)."""
        config = self._probe_config()
        alpha = float(config.aperture_rad)
        wave = self._wave
        if wave is not None and float(wave._config.aperture_rad) != alpha:
            self._wave = WaveRenderer(wave.sample, config, self._smatrix_cache)
        if isinstance(self._sample, SceneHalfGrid):
            self._sample.alpha_rad = alpha
        return config

    def current_probe_current(self) -> float:
        """The probe current this twin turns scattered fractions into counts with, in amperes:
        the world's declared one, followed by the spot, the gun lens and C2 (DESIGN §3.45)."""
        return self._config.probe_current_a * self._beam_factor()

    def _tem_beam_current(self) -> float:
        """The TEM beam's current, amperes: the TEM optics' declared one, followed as the probe's
        is."""
        return float(self._config.tem.optics.beam_current_a) * self._beam_factor()

    def get_gun_lens(self) -> float:
        """The gun lens the beam's current is reckoned at; also the named control
        ``gun_lens``."""
        self._ensure_open()
        return self._gun_lens

    def set_gun_lens(self, value: float) -> None:
        """The gun lens, 1-8 (DESIGN §3.45): lower is more current, and the focus barely
        moves. AutoScript writes it (``source.field_emission_gun.gun_lens_value``);
        on the twin it is the named control ``gun_lens``, which the
        AutoScript adapter does not speak yet, and a FEG
        register's Set puts one on too."""
        self._ensure_open()
        value = float(value)
        low, high = twin_illumination.GUN_LENS_RANGE
        if not low <= value <= high:  # NaN fails
            raise AdapterError(f"gun lens {value!r} is outside {low:g}-{high:g}")
        self._gun_lens = value
        self._emit("set_gun_lens", gun_lens=value)

    def set_probe_current(self, amps: float) -> None:
        """Change the probe current: what turns a fraction of the beam into counts, and dose.

        A twin-only door beside ``set_noise``. On a
        column the beam current is set with the spot size and the C2
        aperture and READ off a screen or a Faraday cup; the twin has no
        optics behind the number, so it is declared here and every
        acquisition reads it afresh — ``electrons = I t / e`` at each frame
        and each diffraction pattern — so the next frame is taken at the new
        current and the ledger's contamination growth follows it. Not refused
        while a run owns the instrument, for ``set_noise``'s reason; the
        service gates the door on an active run instead, because a run's dose
        record assumes the current it was told. Re-validated whole, like the
        noise block, so ``probe_current_a``'s own rule (positive) is the one
        that refuses and the old value stands.
        """
        self._ensure_open()
        try:
            config = TwinBackendConfig.model_validate(
                {**self._config.model_dump(), "probe_current_a": amps}
            )
        except ValueError as exc:
            raise AdapterError(f"cannot set the twin's probe current: {exc}") from exc
        self._config = config
        # The declared current holds at the state the door was used in (DESIGN §3.45), and at
        # the beam current the gun shows now (DESIGN §3.46).
        self._illumination_anchor = self._illumination()
        self._beam_anchor_na = self._gun_beam_na()
        self._emit("set_probe_current", probe_current_a=float(config.probe_current_a))

    def get_vacuum_state(self) -> str:
        self._ensure_open()
        return self._states.vacuum

    # -- stage --------------------------------------------------------------

    def _reported_stage(self) -> StagePosition:
        """The stage as the OUTSIDE sees it.

        With a single-tilt holder the column reports no beta at all — the
        AutoScript adapter fills it with None — so the twin has to as well,
        everywhere: get_stage, the snapshot, and acquired frame metadata. One
        answer, not three, or a single-tilt frame would carry beta=0.0 on the
        twin and beta=None on the column, and every test would see the wrong
        one.

        The INTERNAL beta stays 0.0 on purpose: the renderer dereferences it
        unconditionally (np.cos(float(self._stage.beta)) in the projection), so
        a None there would crash acquisition rather than model a holder.

        The holder is the one a door put in, else the config's (``_single_tilt``). Under a
        single tilt the internal beta is held at 0.0 for every path: ``move_stage`` refuses a
        beta other than 0, ``restore`` carries none, and the door brings it to 0.
        """
        if self._single_tilt():
            return self._drive.model_copy(update={"beta": None})
        return self._drive

    def _update_stage(self, previous: StagePosition) -> None:
        """Work out where the specimen is now that the read-back went from ``previous``.

        The flat stage with no play is the read-back itself, the very object, so no path
        that existed before the goniometer changes by a bit.
        """
        stage = self._config.stage
        if stage.kinematics == "flat" and not stage.has_play:
            self._stage, self._pose = self._drive, None
        else:
            true = self._play.follow(previous, self._drive)
            if stage.kinematics == "flat":
                self._stage, self._pose = true, None
            else:
                self._pose = twin_stage.pose(stage, true, self._height_at())
                self._stage = self._pose.optical_stage(float(true.z or 0.0))
        # A crystal shows its lattice by how it is turned to the beam: tell a sample that asks.
        told = getattr(self._sample, "set_stage_tilt", None)
        if told is not None:
            told(float(self._stage.alpha or 0.0), float(self._stage.beta or 0.0))

    def _height_at(self) -> Callable[[float, float], float] | None:
        """The sample's own height map as ``(x, y) -> metres``, if it has one."""
        height = getattr(self._sample, "height_m", None)
        if height is None:
            return None
        return lambda x, y: float(np.asarray(height(np.array([x]), np.array([y]))).ravel()[0])

    def stage_pose(self) -> twin_stage.Pose | None:
        """Truth, for a test or a scorer: the specimen point on the axis and its height.

        A twin-only door, like ``load_sample``: no column can say this. ``None`` on the flat
        stage, where the read-back is the truth.
        """
        self._ensure_open()
        return self._pose

    def eucentric_z(self) -> float | None:
        """Truth: the Z read-back that puts this place on alpha's axis, reached from below.

        From below, so that Z's play is taken up and the specimen is where the read-back
        says. Reached from above it sits higher by up to the play.
        """
        self._ensure_open()
        if self._pose is None:
            return None
        return float(self._stage.z or 0.0) - self._pose.height_error_m / self._config.stage.z_scale

    def get_stage_limits(self) -> dict[str, tuple[float, float]]:
        """The twin's stage ends, because real ones do.

        A twin with infinite travel cannot reproduce the failure this guard
        exists for — a search whose arithmetic proposes a coordinate the
        column cannot reach. The linear range is a config value, not a
        constant here, because it is a property of the instrument being
        modelled.
        """
        half = self._config.stage_travel_m
        return {
            "x": (-half, half),
            "y": (-half, half),
            "z": (-half / 2.0, half / 2.0),
            "alpha": (-_TILT_ABS_MAX_RAD, _TILT_ABS_MAX_RAD),
            # A single-tilt holder has no beta: the door's (DESIGN §3.37), else the config's.
            "beta": (0.0, 0.0) if self._single_tilt() else (-_TILT_ABS_MAX_RAD, _TILT_ABS_MAX_RAD),
        }

    def get_stage(self) -> StagePosition:
        self._ensure_open()
        return self._reported_stage()

    def move_stage(self, position: StagePosition, *, relative: bool = False) -> None:
        self._ensure_open()
        if self._motion_policy is not None:
            decision = self._motion_policy.decide(
                position,
                relative=relative,
                current=self._reported_stage(),
                axis_limits=self.get_stage_limits(),
            )
            if not decision.allowed:
                raise SurveySafetyViolation(decision)
        base = self._drive
        if self._single_tilt() and position.beta is not None:
            # A single-tilt holder has no beta axis (the column reads ``b`` as None). What a
            # column does with a beta sent to one is not known;
            # the twin refuses it, so no tilt hides behind a beta that reads None.
            target = float(base.beta or 0.0) + position.beta if relative else position.beta
            if target != 0.0:
                raise AdapterError(
                    f"the holder in is a single tilt: it has no beta to move to {target!r} rad"
                )
        if relative:
            self._drive = StagePosition(
                x=base.x + position.x if position.x is not None else base.x,
                y=base.y + position.y if position.y is not None else base.y,
                z=base.z + position.z if position.z is not None else base.z,
                alpha=base.alpha + position.alpha if position.alpha is not None else base.alpha,
                beta=base.beta + position.beta if position.beta is not None else base.beta,
            )
        else:
            self._drive = position.merged_over(base)
        # What was sent: the move's time is the command's, whether every axis arrives or not.
        commanded = self._drive
        if self._states.stuck:
            # An axis that does not arrive (DESIGN §3.37) stays where it was.
            self._drive = self._drive.model_copy(
                update={axis: getattr(base, axis) for axis in self._states.stuck}
            )
        carry = self._config.stage.z_to_y * (float(self._drive.z) - float(base.z))
        if carry and position.y is None:
            # A Z move carries y with it, and the read-back shows it.
            self._drive = self._drive.model_copy(update={"y": float(self._drive.y) + carry})
        self._update_stage(base)
        requested = {k: v for k, v in position.model_dump().items() if v is not None}
        self._spend_stage_move(base, commanded)
        # The settle rings along the direction the stage travelled, from the
        # moment it ARRIVES — the clock is already past the move — because a
        # settle is what the mechanics do once the motion stops, and starting
        # it at the command instant would decay it by exp(-settle/tau) before
        # any frame could see it. A z or tilt move leaves the previous
        # lateral ring alone rather than inventing a direction.
        self._record_lateral_travel(base)
        self._emit("move_stage", relative=relative, **requested)

    def _spend_stage_move(self, before: StagePosition, commanded: StagePosition) -> None:
        """What a stage move costs the clock. With ``action_time`` on, its time by how far it goes
        (``twin_actions.stage_move_s``, the column's records; DESIGN §3.43), during which a paced
        twin reads the stage as moving. Off, the clock block's settles, as before."""
        if self._times_actions():
            seconds = twin_actions.stage_move_s(self.facts, before, commanded)
            delay = seconds * self._config.time_scale
            if delay > 0.0:
                self._stage_busy_until = time.monotonic() + delay
            self._spend_action(seconds)
            return
        self._settle(_STAGE_SETTLE_S)
        tilted = commanded.alpha != before.alpha or commanded.beta != before.beta
        self._advance_clock(
            self._config.clock.stage_settle_s + (self._config.clock.tilt_settle_s if tilted else 0.0)
        )

    def _record_lateral_travel(self, previous: StagePosition) -> None:
        """Ring the drift settle along a stage move, if it travelled in x/y at all.

        Called at the twin time the stage arrives: ``move_stage`` has already
        charged the clock for the settle, and ``restore`` charges nothing at
        all (a column cannot go back to Tuesday), but
        both of them really do drive the stage, so both ring.
        """
        travel_x = float(self._drive.x) - float(previous.x)
        travel_y = float(self._drive.y) - float(previous.y)
        distance = float(np.hypot(travel_x, travel_y))
        if distance > 0.0:
            # The direction, scaled by the share of the settle a move this short rings
            # (``drift_settle_reach_m``; a unit vector when it is unset).
            reach = self._config.noise.drift_settle_reach_m
            share = 1.0 if reach <= 0.0 else min(1.0, distance / reach)
            self._last_stage_move = (
                self._twin_time_s,
                share * travel_x / distance,
                share * travel_y / distance,
            )

    # -- acquisition --------------------------------------------------------

    def set_live_sink(self, sink: Callable[[np.ndarray, dict], None] | None) -> None:
        """Store the live partial-frame sink (see ``Microscope.set_live_sink``).

        Deliberately not gated on ``_ensure_open``: installing or clearing an
        observation hook is always safe and must never raise.
        """
        self._live_sink = sink

    # -- live view -----------------------------------------------------------
    #
    # The column streams whole frames through AutoScript's continuous
    # acquisition. The twin must behave the same way or the
    # two stop agreeing, so it runs the same loop over its own renderer.

    def is_live_view_running(self) -> bool:
        return self._live_thread is not None and self._live_thread.is_alive()

    def start_live_view(self, settings: ScanSettings, detector: str) -> None:
        self._ensure_open()
        if self.is_live_view_running():
            raise AdapterError("a live view is already running; stop it first")
        if self._mode is not OpticalMode.STEM:
            raise NotSupportedError("the twin backend acquires in STEM mode only")
        if detector not in self.list_stem_detectors() + self.list_stem_segments():
            raise AdapterError(f"unknown detector {detector!r}")
        self._live_stop.clear()
        thread = threading.Thread(
            target=self._live_pump,
            args=(settings, detector),
            name="autoacem-twin-live-view",
            daemon=True,
        )
        self._live_thread = thread
        thread.start()
        self._emit(
            "start_live_view",
            size_px=settings.size_px,
            dwell_time_s=settings.dwell_time_s,
            detector=detector,
        )

    def _live_pump(self, settings: ScanSettings, detector: str) -> None:
        """Render frames until stopped, feeding whole frames to the sink."""
        self._suppress_partials = True
        try:
            self._pump_loop(settings, detector)
        finally:
            self._suppress_partials = False

    def _pump_loop(self, settings: ScanSettings, detector: str) -> None:
        while not self._live_stop.is_set():
            wall_started, twin_started = time.monotonic(), self._twin_time_s
            try:
                frames = self.acquire_stem_frames(settings, [detector])
            except Exception:  # noqa: BLE001 — a dead stream ends the pump, it does not crash
                break
            # A live view runs at least at the column's pace, whatever
            # time_scale says: it is watched in real time and fed to tools
            # that work in real time. Unpaced (time_scale 0), a 1024 px wave
            # frame took 0.15 s of wall clock for 2.6 s of instrument time,
            # the drift ran 17x faster than the clock, and the drift tracker
            # (DESIGN §3.25), at 0.5 s a frame, saw one frame in four and
            # aliased on the lattice between them. Waited on the stop event,
            # so stopping never waits out a frame.
            behind = (self._twin_time_s - twin_started) - (time.monotonic() - wall_started)
            if behind > 0.0 and self._live_stop.wait(behind):
                break
            if self._live_stop.is_set():
                break
            sink = self._live_sink
            if sink is None:
                continue
            data = frames[0].data
            metadata = frames[0].metadata
            info = {
                "detector": detector,
                "rows_done": int(data.shape[0]),
                "rows_total": int(data.shape[0]),
                "fraction": 1.0,  # whole frames, matching the column
                "live_view": True,
                # The twin's own clock, which is what its drift runs on: a
                # live-frame tool measures rates in it (DESIGN §3.25).
                "time_s": float(metadata.extra.get("twin_time_s", self._twin_time_s)),
                "pixel_size_m": float(metadata.pixel_size_m),
                "fov_m": float(metadata.field_of_view_m),
            }
            with contextlib.suppress(Exception):
                sink(data, info)

    def stop_live_view(self) -> None:
        """Stop the live view. Idempotent."""
        self._live_stop.set()
        thread, self._live_thread = self._live_thread, None
        if thread is not None:
            if thread.is_alive():
                thread.join(timeout=_LIVE_VIEW_JOIN_S)
            self._emit("stop_live_view")

    def acquire_stem_frames(
        self, settings: ScanSettings, detectors: Sequence[str]
    ) -> list[Frame]:
        self._ensure_open()
        if self._mode != OpticalMode.STEM:
            raise NotSupportedError("the twin backend acquires in STEM mode only")
        if not detectors:
            raise AdapterError("at least one detector must be requested")
        self._refuse_unreachable_detectors(detectors)
        if self._park_origin is not None:
            # Spot mode and the raster are the same deflectors: a column
            # cannot scan while its probe is being held at a point.
            raise AdapterError("the beam is parked; unpark it before scanning")
        self._sync_probe()  # the wave path's renderer at the semi-angle C2 gives now
        unread = self._unread_detectors(detectors)
        # Dark: no beam reaches the specimen during this scan (the "frame" row of
        # ``twin_states.BEAM_RULES``). On a column whose scans expose whatever the blanker reads
        # (``scan_ignores_blanker``) a blanked scan is lit; the blanker still
        # reads what it read.
        dark = not self._beam_reaches_specimen("frame")

        region = settings.region
        if region is None:
            shape = (settings.size_px, settings.size_px)
        else:
            rows, cols = region.pixel_slice(settings.size_px)
            shape = (rows.stop - rows.start, cols.stop - cols.start)
        # The pitch of the raster, region or not: a region shortens the scan,
        # it does not change the magnification.
        pixel_size_m = self._fov_m / settings.size_px
        # A line costs its pixels plus the flyback, and the flyback costs time
        # and no dose: the beam is blanked or parked during it on the column.
        # A pure read, like the split below and for the same reason: nothing
        # it needs is computed later, and both the clock and the row period
        # are built from it.
        noise_flyback = self._config.noise.flyback_s
        # The tilt this scan was taken at, split into what the lit aperture
        # moved by and what stayed in chi — at the SCANNED plane's own quantum,
        # lambda*f/L at smatrix_interpolation, which is not the diffraction
        # path's f = 1 one (DESIGN §3.18). One split for the whole scan, and
        # ABOVE the clock: it is PURE and it can REFUSE (a tilt past the
        # headroom), so it runs before a second of instrument time is spent
        # and before the seeded stream is drawn from for the row offsets —
        # the same discipline the two diffraction acquisitions keep. A caller
        # who raises the headroom and retries then gets the frame a first-try
        # scan would have produced. Nothing it reads is computed below.
        tilt_split = (
            None
            if self._wave is None
            else self._wave.beam_tilt_split(
                self._beam_tilt_rad,
                self._camera_length_m,
                interpolation=self._config.smatrix_interpolation,
            )
        )
        if not dark:
            # Refuse an oversized physical-probe calculation before the
            # virtual clock or the noise generator advances.
            twin_raster.preflight_physical(self._raster_state(), settings)
        # The virtual clock advances once for the whole scan, however many
        # detectors read it out: one raster is one stop of instrument time,
        # exactly as it is one dose. ``started`` is the moment the scan began
        # — what the frame records, and what row times are measured from.
        # ``T_line = columns * dwell + flyback``: the flyback lengthens both
        # the row period the drift is sampled over and the scan's own cost in
        # instrument time, and charges the dose ledger below nothing.
        row_time_s = settings.dwell_time_s * shape[1] + noise_flyback
        started = self._advance_clock(
            settings.dwell_time_s * shape[0] * shape[1]
            + shape[0] * noise_flyback
            + self._config.clock.acquire_overhead_s
            + self._config.clock.acquire_per_pixel_s * shape[0] * shape[1]
        )
        # Where the sample is as each row is swept. One
        # raster, one set of offsets: every detector reads the same jittered
        # scan, exactly as one raster is one dose. A blanked scan renders
        # nothing, so it jitters nothing and draws nothing from the stream.
        noise = self._config.noise
        offsets_px = None
        if self._sample_moves() and not dark:
            offsets_px = (
                self._sample_offsets_m(
                    shape[0], row_time_s, started, rng=self._stream("scan_noise/stem", self._rng)
                )
                / pixel_size_m
            )
        # What the origin absorbs, what the pad has to cover, and the residual
        # each row is read at — computed once, used by every detector.
        base_px, residual_px, pads = self._drift_geometry(offsets_px, settings.size_px)
        # On the wave path the canvas is per detector — each one is its own
        # integration of the diffraction plane — so it is rendered inside the
        # loop instead of once for the whole acquisition. The SCAN behind
        # them is still one: the renderer integrates every configured segment
        # in a single pass and caches the stack, so the loop below costs one
        # supercell scan between all of its detectors, not one each.
        canvas = (
            None
            if (dark or self._wave is not None or isinstance(self._sample, SceneHalfGrid))
            else self._render_canvas(settings, base_px=base_px, pads=pads)
        )
        acquired_at = self._stamp(started)
        deposited: tuple[float, float, float, float, float] | None = None
        if self._dose_damages("scan") and not dark:
            # One scan is one dose, however many detectors read it out — and
            # only over the rectangle the beam actually swept.
            cx = float(self._stage.x) + self._beam_shift.x
            cy = float(self._stage.y) + self._beam_shift.y
            fov = self._fov_m
            half = fov / 2.0
            if region is None:
                x0, y0, x1, y1 = cx - half, cy - half, cx + half, cy + half
            else:
                x0 = cx - half + region.left * fov
                x1 = cx - half + (region.left + region.width) * fov
                y0 = cy - half + region.top * fov
                y1 = cy - half + (region.top + region.height) * fov
            deposited = (x0, y0, x1, y1, settings.dwell_time_s / pixel_size_m**2)
            self._dose_rects.append(deposited)
        if not dark:
            # The account (DESIGN §3.35): one scan, its electrons over the rectangle it swept.
            cos_a, cos_b = self._tilt_cosines()
            fov = self._fov_m
            left, top, wide, high = (
                (0.0, 0.0, 1.0, 1.0)
                if region is None
                else (region.left, region.top, region.width, region.height)
            )
            x_mid = float(self._stage.x) + self._beam_shift.x + (left + wide / 2.0 - 0.5) * fov
            y_mid = float(self._stage.y) + self._beam_shift.y + (top + high / 2.0 - 0.5) * fov
            self._book_dose(
                "scan", *self._on_specimen(x_mid, y_mid), wide * fov / cos_b, high * fov / cos_a,
                twin_dose.electrons(
                    self.current_probe_current(),
                    settings.dwell_time_s * shape[0] * shape[1],
                ),
                round=False,
            )

        frames: list[Frame] = []
        # The detectors' levels (DESIGN §3.14.1): with the model on, the gain and offset act,
        # the electrons follow the probe current, and a world that declares its level counts
        # through the analogue chain at ``per_electron`` counts per detected electron.
        levels_on = self.models.on(twin_levels.MODEL)
        per_electron = (
            self._declared_counts_per_electron(settings.dwell_time_s) if levels_on else None
        )
        current_a = self.current_probe_current()
        # The analytic path's signal rate, electrons a second for a signal of 1, as it is used
        # (and recorded in ``projected_imaging``): the fixed rate with the model off; with it on,
        # the probe's electrons on a world that declares its level and the fixed rate at the
        # world's own current, followed from there, on one that does not.
        rate = (
            self._config.projected_signal_rate_per_s
            if twin_raster.uses_physical_probe(self._raster_state())
            else _DOSE_RATE_COUNTS_PER_S
        )
        if levels_on and per_electron is not None:
            rate = current_a / _ELECTRON_CHARGE_C
        elif levels_on:
            rate *= current_a / self._built_config.probe_current_a
        for detector in detectors:
            analogue = 1.0
            if detector in unread:
                # Retracted: the metal is not in the beam (see _unread_detectors).
                expected = np.zeros(shape, dtype=np.float64)
            elif dark and per_electron is not None:
                # No electrons: the analogue chain reads its dark level and its read noise.
                expected = np.zeros(shape, dtype=np.float64)
            elif dark:
                # Nothing was rendered, so there is no image to blur and no
                # raster to read: a blanked column reads its own baseline.
                # A Panther SEGMENT's baseline is its electronics alone
                # (segment_dark_counts, added below to lit and blanked frames
                # alike), so a blanked segment draws no electrons. The whole
                # detectors keep their historical one-count mean, which a lit
                # frame does not carry: subtracted as a "dark level" from a DF
                # segment that sees under one electron a pixel, it read a lit
                # scan as no beam.
                expected = (
                    np.zeros(shape, dtype=np.float64)
                    if "/" in detector
                    else np.full(shape, _BLANKED_MEAN_COUNTS, dtype=np.float64)
                )
            else:
                if self._wave is not None or isinstance(self._sample, SceneHalfGrid):
                    # Counts are electrons: the detector's fraction of the
                    # beam, times the electrons one dwell delivers.
                    fraction = self._render_canvas(
                        settings, detector, base_px=base_px, pads=pads
                    )
                    electrons = (
                        current_a if levels_on else self._config.probe_current_a
                    ) / _ELECTRON_CHARGE_C
                    electrons *= settings.dwell_time_s
                    expected = fraction * electrons * self._config.detector_efficiency
                    full_scale = self._config.haadf_full_scale_counts
                    if (
                        not levels_on
                        and isinstance(self._sample, SceneHalfGrid)
                        and full_scale is not None
                    ):
                        # An analogue detector, as on the column (DESIGN §3.38): the share's
                        # level whatever the dwell, the electrons' shot noise kept; the
                        # offset and the saturation follow in _counts_from.
                        analogue = full_scale / (electrons * self._config.detector_efficiency)
                else:
                    assert canvas is not None
                    if self._carrier_response:
                        signal = np.clip(carrier_detector_signal(canvas, detector), 0.0, None)
                    else:
                        signal = (
                            np.clip(1.0 - canvas, 0.0, None)
                            if detector in _INVERTED_DETECTORS
                            else canvas
                        )
                    expected = signal * settings.dwell_time_s * rate
                    geometry_now = self.detector_geometry(detector)
                    if geometry_now is not None and self._camera_length_m != float(
                        self._config.camera_length_m
                    ):
                        # An annular detector collects other angles at another camera length.
                        expected = expected * twin_kikuchi.annulus_factor(
                            self,
                            geometry_now.angles_at(float(self._config.camera_length_m)),
                            geometry_now.angles_at(self._camera_length_m),
                        )
                    if not levels_on and self._config.haadf_full_scale_counts is not None:
                        # An analogue detector: the level, whatever the dwell.
                        analogue = self._config.haadf_full_scale_counts / (
                            settings.dwell_time_s * rate
                        )
                # The rest of the noise stage, in its
                # fixed order. The source blur acts on what this detector
                # would have integrated — after its conversion, which on the
                # carrier world is nonlinear — and still on the padded
                # canvas, because the convolution is circular and a band
                # cropped first would wrap its own edges into each other.
                # Then the raster is read back at its per-row offsets, and
                # the Poisson draw and the detector response follow in
                # _counts_from. Every source is off by default and its module
                # is not even called then, which is what keeps the analytic
                # path bit-for-bit.
                if noise.blurs_the_image and not twin_raster.uses_physical_probe(
                    self._raster_state()
                ):
                    expected = twin_noise.source_blur(
                        expected, noise.source_fwhm_m / pixel_size_m
                    )
                expected = self._read_raster(expected, settings, residual_px, pads)
            levels = (
                self._detector_levels(detector, settings.dwell_time_s, per_electron)
                if levels_on
                else None
            )
            data = self._counts_from(expected, detector, analogue, levels)
            if detector in unread:
                data = np.zeros(shape, dtype=np.uint16)
            self._paced_reveal(data, detector, settings)
            geometry = self.detector_geometry(detector)
            segment = self.segment_geometry(detector)
            if segment is not None:
                collection_angles = segment.angles_at(self._camera_length_m)
            elif geometry is not None:
                collection_angles = geometry.angles_at(self._camera_length_m)
            else:
                collection_angles = None
            extra: dict[str, Any] = {
                "source": "twin",
                "aberrations": self._corrector_state(),
                # Instrument time at the START of this scan; every row's
                # time follows as started + row * cols * dwell.
                "twin_time_s": started,
                **({} if region is None else {"region": region.model_dump()}),
            }
            if levels is not None:
                extra["detector_levels"] = levels.record()
            physical_projected = twin_raster.uses_physical_probe(self._raster_state())
            if self._sample_spec.kind == "au_film" or physical_projected:
                extra["sample"] = self._sample_spec.model_dump(mode="json")
            if isinstance(self._sample, GoldFilm) and self._sample.morphology != "procedural":
                extra["specimen_evidence"] = self._sample.morphology_provenance()
            if physical_projected:
                extra["projected_imaging"] = {
                    "probe": "physical",
                    "ht_v": self._config.ht_v
                    if self._states.high_tension_v is None
                    else self._states.high_tension_v,
                    "aperture_rad": self.current_alpha_rad(),
                    "numerics": self._config.physical_probe.model_dump(),
                    "source_fwhm_m": noise.source_fwhm_m,
                    "defocus_sigma_m": self._config.illumination.defocus_spread_m,
                    "defocus_points": self._config.illumination.points,
                    "signal": "relative projected signal, uncalibrated counts",
                    # The rate this frame used: the configured one, or with detector levels
                    # on, the one that follows the probe current (DESIGN §3.14.1).
                    "signal_rate_per_s": rate,
                    "configured_signal_rate_per_s": self._config.projected_signal_rate_per_s,
                    "scattering": "procedural specimen; no dynamical scattering",
                    "sampling": "binned probe; specimen quadrature set by numerics",
                }
            elif self._sample_spec.kind == "au_film":
                extra["projected_imaging"] = {
                    "probe": "legacy",
                    "calibration": "legacy sampling wavelength and fixed 200 kV / 30 mrad",
                }
            if segment is not None:
                extra["segment"] = {
                    "detector": segment.detector,
                    # ``Inner1`` — the column's own half of the name. With
                    # ``detector`` above it is the pair EVERY backend's
                    # segment dict carries (ABC acquire_stem_frames); the
                    # ring, index and azimuth below are the twin's geometry
                    # on top of it, which a column that has not been measured
                    # cannot honestly add.
                    "segment": segment.name.split("/", 1)[1],
                    "ring": segment.ring,
                    "index": segment.index,
                    "azimuth_range_rad": list(segment.azimuth_range_rad),
                    # The floor this frame's counts sit on because the twin
                    # put it there: a DPC reduction reads it instead of
                    # guessing a floor from the pixels (analysis/dpc.py).
                    # On the analogue chain its dark level is the floor, and the noise
                    # block draws nothing on top (twin_raster.counts_from).
                    "readout_floor_counts": (
                        levels.shift_counts
                        if levels is not None and levels.analogue
                        else twin_raster.readout_floor_counts(self._config, detector)
                        + (0.0 if levels is None else levels.shift_counts)
                    ),
                }
            elif geometry is not None and self._wave is not None:
                # The twin DEFINES a whole detector as the sum of its
                # segments and records the definition on every frame it
                # draws; whether a column agrees has to be measured there.
                # The analytic path never sums anything, so it says nothing.
                extra["segments_summed"] = list(geometry.segment_names())
            if tilt_split is not None:
                # Gated on the wave path for the same reason the line above is:
                # the analytic path has no beam grid to quantise a tilt against,
                # so it says nothing rather than reporting a quantum of zero.
                aperture_tilt, residual_tilt, tilt_quantum = tilt_split
                extra["beam_tilt_rad"] = self._beam_tilt_rad
                extra["beam_tilt_aperture_rad"] = aperture_tilt
                extra["beam_tilt_residual_rad"] = residual_tilt
                extra["beam_tilt_quantum_rad"] = tilt_quantum
            # What the column's metadata does not carry goes to the twin's truth (§3.42).
            extra = self._split_truth(detector, started, extra, STEM_TRUTH_KEYS, acquired_at)
            metadata = FrameMetadata(
                acquired_at=acquired_at,
                detector=detector,
                optical_mode=self._mode,
                field_of_view_m=self._fov_m,
                pixel_size_m=pixel_size_m,
                defocus_m=self._defocus_m,
                dwell_time_s=settings.dwell_time_s,
                stage=self._reported_stage(),
                is_beam_blanked=self._blanked,
                scan_rotation_rad=0.0,
                beam_shift=self._beam_shift,
                camera_length_m=self._camera_length_m,
                collection_angles_rad=collection_angles,
                # The controls' settings complete the pair label (DESIGN §3.42):
                # the probe that drew the frame is the twin's truth (probe_truth,
                # frame_truth), not the frame's. A cropped frame carries the crop
                # it is, so the full field and its place in it are recoverable.
                extra=extra,
            )
            frames.append(Frame(data=data, metadata=metadata))

        # This raster's own dose grows the film AFTER its frames exist, so one
        # acquisition is one picture of one sample.
        if deposited is not None:
            self._grow_contamination(rect=deposited)

        # Muted while a live view runs for the same reason the partial reveal
        # is: the live pump renders through this path, and its whole frames
        # already reach the sink as live_view frames — a second, completed-
        # flagged copy would double every stream frame.
        offer_completed_frames(
            None if self._suppress_partials else self._live_sink, frames
        )
        self._emit(
            "acquire_stem_frames",
            size_px=settings.size_px,
            dwell_time_s=settings.dwell_time_s,
            detectors=list(detectors),
        )
        return frames

    def acquire_diffraction(self, settings: DiffractionSettings) -> Frame:
        """One stationary probe, one camera, one frame — see ``twin_diffraction``."""
        return twin_diffraction.acquire_diffraction(self, settings)

    def acquire_4d(self, settings: FourDSettings) -> FourDStream:
        """A scan that keeps the whole diffraction pattern, row by row — see ``twin_diffraction``."""
        return twin_diffraction.acquire_4d(self, settings)

    def render_ideal(self, settings: ScanSettings, detector: str | None = None) -> np.ndarray:
        """Deterministic noise-free image for the current state (float64).

        Public handle on the private rendering pipeline for determinism tests,
        and the un-drifted reference a drift test measures a frame against.
        Honors ``settings.region``: the crop, exactly as the scan returns it.
        On the ``wave`` path the image *is* a detector's signal, so ``detector``
        selects which metal integrates the diffraction plane (HAADF by
        default) — a whole detector's name, or one segment's (``BF-S/Inner1``),
        which reads that sector alone. The analytic path renders one field for
        every detector and ignores it.
        """
        self._ensure_open()
        return self._ideal_image(settings, detector)

    # -- state discipline ---------------------------------------------------

    def snapshot(self) -> StateSnapshot:
        self._ensure_open()
        return StateSnapshot(
            taken_at=self._stamp(),
            optical_mode=self._mode,
            field_of_view_m=self._fov_m,
            defocus_m=self._defocus_m,
            stage=self._reported_stage(),
            is_beam_blanked=self._blanked,
            # A parked probe snapshots as the shift it will return to: the
            # driver always unparks before the engine restores, so the
            # snapshot never has to know about the episode.
            beam_shift=self._park_origin if self._park_origin is not None else self._beam_shift,
            camera_length_m=self._camera_length_m,
            detectors={
                name: self.get_detector_insertion(name) for name in self.list_stem_detectors()
            },
            # The controls' settings + beam tilt ride in extra so the engine's
            # save->operate->restore discipline covers them (C1 = defocus_m);
            # the corrector's hold is not a setting and is not restored (§3.42).
            # The virtual clock rides there too, and is the one entry restore
            # deliberately ignores: time is recorded, not restored.
            extra={
                "aberrations": self._corrector_state(),
                "twin_time_s": self._twin_time_s,
            },
        )

    def restore(self, snap: StateSnapshot, *, allow_mode_switch: bool = False) -> None:
        self._ensure_open()
        if snap.optical_mode != self._mode and not allow_mode_switch:
            raise SafetyError(
                f"snapshot mode {snap.optical_mode.value} differs from live mode "
                f"{self._mode.value}; pass allow_mode_switch=True to acknowledge "
                "the tuned correction state is already lost"
            )
        self._mode = snap.optical_mode
        self._fov_m = snap.field_of_view_m
        self._defocus_m = snap.defocus_m
        if snap.camera_length_m is not None:  # absent in foreign snapshots: leave untouched
            self._camera_length_m = float(snap.camera_length_m)
        previous = self._drive
        stage = snap.stage
        if self._single_tilt():
            # A snapshot taken with another holder in: a single tilt has no beta to restore.
            stage = stage.model_copy(update={"beta": None})
        commanded = stage.merged_over(self._drive)
        self._drive = commanded
        if self._states.stuck:
            # A restore drives the stage as a move does (DESIGN §3.43): an axis that does not
            # arrive (§3.37) stays where it was, rather than teleporting back.
            self._drive = self._drive.model_copy(
                update={axis: getattr(previous, axis) for axis in self._states.stuck}
            )
        self._update_stage(previous)
        if self._times_actions():
            # ... and takes a move's time; off, a restore spends nothing, as before.
            self._spend_stage_move(previous, commanded)
        # A restore drives the stage like any other move, so a lateral one rings from when it
        # arrives.
        self._record_lateral_travel(previous)
        self._blanked = snap.is_beam_blanked
        if snap.detectors is not None:  # absent in foreign snapshots: leave untouched
            known = set(self.list_stem_detectors())
            for name, word in snap.detectors.items():
                # A name this table lacks (a hybrid's column roster) or a word
                # that is neither state is not the twin's to act on.
                if name in known and word in (DETECTOR_INSERTED, DETECTOR_RETRACTED):
                    inserted = word == DETECTOR_INSERTED
                    if (name not in self._retracted) != inserted and self._times_actions():
                        self._spend_action(twin_actions.detector_s(self.facts, name, inserted))
                    if inserted:
                        self._retracted.discard(name)
                    else:
                        self._retracted.add(name)
        if snap.beam_shift is not None:  # absent in foreign snapshots: leave untouched
            self._park_origin = None
            self._beam_shift = self._validate_shift(snap.beam_shift)
        aberrations = snap.extra.get("aberrations")
        if aberrations is not None:  # absent in foreign snapshots: leave untouched
            for name, value in aberrations.items():
                if not self._write_corrector(name, float(value)):
                    raise AdapterError(
                        f"snapshot carries unknown corrector state {name!r}"
                    )
        self._emit(
            "restore",
            optical_mode=snap.optical_mode.value,
            field_of_view_m=snap.field_of_view_m,
            defocus_m=snap.defocus_m,
            is_beam_blanked=snap.is_beam_blanked,
        )

    # -- lifecycle ----------------------------------------------------------

    def close(self) -> None:
        if self._closed:
            return
        # Stop the pump before closing, matching the AutoScript adapter: a live
        # view outliving its adapter is a thread rendering frames for nobody.
        with contextlib.suppress(Exception):
            self.stop_live_view()
        self._closed = True
        self._emit("close")


__all__ = ["TwinMicroscope", "validate_twin_field_of_view"]
