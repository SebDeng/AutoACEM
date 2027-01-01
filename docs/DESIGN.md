# AutoACEM design

This document says how AutoACEM is built and why. Code, tests and configs cite it as "DESIGN §x.y". Section numbers are
stable for that reason, so the sequence has gaps.

Each section says what a part is, the decision behind it and the reason, and what it does not do. Numbers are of two
kinds. Numbers about the digital twin were computed on the twin and can be recomputed with the tests or scripts named
beside them. Numbers about hardware are defaults and twin parameters for one 300 kV probe-corrected STEM. They are a
starting point for another microscope, not a specification of it.

Three companion documents go deeper: [SEARCH-STRATEGY.md](SEARCH-STRATEGY.md) on finding the edge of a carrier,
[GOLD-FILM-TWIN.md](GOLD-FILM-TWIN.md) on the gold-film specimen, and [UI-NAVIGATION.md](UI-NAVIGATION.md) on the
operator console.

§1 and §2 say where the design comes from and the rules it keeps. §3 goes through the system part by part. §4 is the
architecture with its standing rules, §5 the status, §6 the references.

## 1. Ideas kept from asyncroscopy

AutoACEM began as a migration of the architecture of
[pycroscopy/asyncroscopy](https://github.com/pycroscopy/asyncroscopy) to another kind of instrument. Five of its ideas
are kept, each in this project's own form.

1. **One command surface, independent of the hardware.** `Microscope` in `instrument/` is an abstract class. The digital
   twin, the AutoScript adapter and the hybrid of the two implement it, so moving from simulation to a column is a
   change of config and not of code.
2. **Parameters are typed and have one source of truth.** asyncroscopy gives each group of settings a device of its own.
   Here they are pydantic models: one definition gives validation, the console's form, the HTTP schema and the record in
   the file.
3. **Data takes the side path.** A command returns a key. Arrays never travel on the control channel. Short-lived frames
   stay in memory with a bounded cache. Frames worth keeping are streamed to chunked HDF5: `DataStore.open_series()`
   appends one frame at a time, so the peak memory is one frame, and an interrupted series is kept with
   `complete=False`. Reading is as selective as writing: `read_frames`, `read_array` and `describe_series` touch only
   the chunks they need.
4. **The control commands are what an agent sees.** A tool interface for agents is meant to be derived from the same
   typed signatures, with an allowlist, and not written by hand beside them.
5. **Develop on the twin first, and let the twin model time as well.** An acquisition, a stage move and a lens change
   each cost time on the twin, scaled by `time_scale` (0 in tests, 1 for real speed). A live view reveals a frame in
   bands of rows through `Microscope.set_live_sink`. That sink is best effort, draws no random numbers, and never goes
   through the event bus, because pixels do not belong there.

## 2. Engineering rules

These hold for every change.

- **No site constants in code.** Addresses, limits, detector names and calibrations live in a config that pydantic
  validates. Another microscope is another config file. A site's own files go in `configs/local/`, which git ignores.
- **Twin first.** The whole command surface is tested on the twin, and no test needs hardware. A path to real hardware
  counts as supported only after a smoke test on that hardware with a person watching. Until then it ships switched off.
- **Recipes, not notebooks.** What a user runs is a recipe with a typed form. A notebook is a demo.
- **No vendor software in the repository.** AutoScript and similar clients are installed by the site. The adapters
  import them lazily, so the package works without them.
- **Save, operate, restore.** A run takes a snapshot of the state it may change and puts it back, whether it succeeds,
  fails or is stopped (§3.5).
- **No second copy of a number or a rule.** A limit is read from where it is defined. The console's warning and the
  run's refusal come from one function, so they cannot disagree.
- **Checks before merging.** `ruff` and `pytest` pass, and the main branch changes only through pull requests.

## 3. The system, part by part

There is one command surface and three ways to use it. A person fills in a form in the console. A program uses the
Python classes. An agent calls typed tools. All three are generated from a recipe's `Params`, so a parameter that exists
in one exists in all.

Someone who images now and then needs a form with good defaults. Someone who develops methods composes recipes and tests
them on the twin. An agent gets the same recipes and the same refusals as a person, never a wider door.

### 3.1 The scenes the design serves

Four situations decided most of what follows.

1. **The user's experiment should begin with a tuned probe.** Focus and low-order aberrations are measured and corrected
   by built-in strategies, and a user can supply a different one.
2. **An atlas of a lamella grid in STEM.** The lamella hangs on one of the posts of a lift-out grid, and nobody knows
   which. Changing the optical mode disturbs a tuned corrector, so the run stays in STEM from start to end. The largest
   STEM field is about 22 µm across while the grid is millimetres wide, so tiling everything is hopeless. The run
   navigates by landmarks: classify a frame as vacuum, bulk, thin or edge, bisect to the edge of the carrier, find the
   posts, and spend the dense tiles only on the flanks where a lamella can hang (§3.6 to §3.10).
3. **Operation leaves a record worth learning from.** Every frame and the state it was taken in are archived, a search's
   included, because a search is exactly the telemetry that later calibrates the twin. If a user prefers the vendor's
   own software, the platform only observes, and only when asked to.
4. **Users bring their own programs.** A tuning strategy or an acquisition is written against the twin, scored there,
   and moved to the column by changing the config.

### 3.2 Three planes

- **Control.** Recipes, the plan driver, the adapters and their bounds. One run at a time.
- **Observation.** Reads only. State and frames are archived with their own time stamps and the session they belong to.
  Reading is throttled and off unless a site enables it.
- **Research.** Strategies and estimators compete on the twin and then on hardware through the same interface.

The optics are shared by all three, so they live in one NumPy package, `packages/optics` (imported as
`autoacem_optics`): aberrations, probes, scattering factors, multislice and Bloch waves. It knows nothing of microscopes
or recipes. `autoacem.physics` is an alias kept for older imports. The seeded specimen worlds are a second package,
`packages/scene` (§3.38).

### 3.3 The living twin

The twin is meant to improve as the microscope is used. Two pieces make that possible.

- **The hybrid backend** (`adapters/hybrid.py`) sends commands through the real AutoScript client in its offline mode
  and takes the physics from the twin. The client code is exercised without a column.
- **The observation bank.** The recipe engine writes an `ObservationRecord` for each saved frame to
  `outputs/observations/` as JSON lines: what was asked, the state read back, where the frame is, and when each was
  taken. `iter_observations()` and `load_frame()` read it, and the service offers it at `GET /api/observations`.

What this buys: beam time saved by testing first, a seat to train in, a check of the column against what the twin
predicts, and data to calibrate the twin.

Limits: work done in a vendor's own interface cannot be observed while it happens. It can only be read afterwards from
saved files. State and images run on different clocks, so each record carries its own times and nothing assumes they are
equal.

### 3.4 Aberrations and the first tuning strategy

The twin's probe is an aperture with a phase. The low orders (C1, A1, B2, A2, and beam tilt) follow the Uhlemann-Haider
notation that CEOS correctors use. Everything is NumPy.

- **One seam for every knob.** `get_control_value(name)` and `set_control_value(name, value)` take names such as `"C1"`,
  `"A1.x"`, `"beam_tilt.x"` or `"beam_shift.y"`. The abstract class refuses all of them by default, so a backend offers
  only what it can do. New knobs need no new method.
- **State rides the snapshot.** Corrector controls are in `snapshot().extra["aberrations"]`. Beam shift has a typed
  field of its own. A recipe may name either in `keep_on_success`.
- **The strategy.** `stigmate_hill_climb` climbs an image metric one control at a time and reverts a rejected step. It
  is simple on purpose: it is the baseline that other strategies are compared with.

Specimens come through one seam, `SampleModel` in `adapters/twin_samples.py`. `nanoparticles` is the default. `au_holey`
has faceted gold particles 1.8 to 10 nm in size whose {111} and {200} fringes (0.2355 and 0.2039 nm) are drawn only when
the pixel can carry them. `au_film` is a connected gold film for tuning at low magnification, described in
[GOLD-FILM-TWIN.md](GOLD-FILM-TWIN.md).

### 3.5 The plan protocol

**A workflow yields what it wants. A driver does it.** A plan is a Python generator,
`(Params) -> Generator[Msg, Any, dict]`. It holds no microscope, no store and no event bus. It yields a message, and the
driver in `plans/driver.py` carries it out and sends the answer back.

Every workflow therefore gets the following without writing it:
- stop at the next step, and progress with a running count;
- bounds checked before a write reaches the instrument;
- nested save and restore;
- a record of every step, and a dry run that touches nothing.

**The messages** (`plans/messages.py`) cover reading (`Read`, `ReadStage`, `ReadBeam`, `ReadPiezo`, `ReadDetector`,
`ReadTem`), writing (`Set`, `Move`, `Shift`, `Blank`, `InsertDetector`, `SetTem`, `Deflect`), the parked beam (`Park`,
`Unpark`), the jog (`Jog`, `StopJog`), acquisition (`Acquire`, `AcquireDiffraction`, `Acquire4D`, `AcquireCamera`), data
(`Stash`, `StashFrame`, `Fetch`) and control (`Compute`, `Guard`, `Earn`, `Mark`, `Intent`, `Wait`, `Scope`). One `Move`
may write several axes, so a diagonal move is one command.

**Composition is `yield from`.** The shared steps in `plans/steps.py` are plans themselves: measure, hill climb, sweep,
tile, guard, commit, acquire and stash. A workflow made of workflows nests its children's `Params` and does not declare
their fields again. `recipes/survey_tune_atlas.py` shows the whole pattern in four statements.

**A stop is its own ending**, beside success, failure and refusal. What a run may leave changed is the intersection of
two sets: what the recipe declared in `keep_on_success`, and what it earned. Only `commit`, after its guards pass, emits
`Earn`. A failure or a stop puts back everything not yet earned.

**Why a generator and not a tree of nodes.** A climb decides its next step from what it just measured. A fixed tree
cannot say that without becoming a language of its own. The price: a plan is code and cannot be stored and edited as
data, so an agent can run workflows but not assemble them from parts.

**Limits.** A stop takes effect at the next message, so its latency is one acquisition. Rewind and undo are not built. A
recipe may override `run()`, but it then gives up every guarantee above.

The console's library of workflows (`qtui/navigation.py`) prepares a form and never starts a run by itself. See
[UI-NAVIGATION.md](UI-NAVIGATION.md).

### 3.6 Tuning a search on the twin

`autoacem.sim.edge_search` and `autoacem bench-search` score a search strategy on a population of starting places
against the twin's truth. The scores are the hit rate, the number of frames and the distance travelled.

**The geometry sets the cost.** A spiral pays for area: `(2d/s + 1)^2` frames to reach distance `d` at step `s`. A star
of rays pays for distance. With a doubling radius it pays `log2(d/s)` in each direction. From 700 µm out at a 120 µm
step and 80 frames, the spiral reached the edge in 0 of 16 starts and the star in 16 of 16. The star is the default.

| Directions, first step | Found, near starts | Median frames | Found, far starts |
|---|---|---|---|
| 8, 120 µm | 28/28 | 24 | |
| 8, 200 µm | 28/28 | 19 | |
| 4, 200 µm (default) | 28/28 | 12 | 15/20 |
| 4, 300 µm | 28/28 | 9 | 9/20 |

**Limits.**
- A carrier is a disc 3.05 mm wide, so a doubling step can jump past its far side. On a mesh grid bars and holes
  alternate; use `pattern="ray"` there.
- Finding an edge is not the same as reaching a post. That needs the next stage of the survey.
- Frames are not the real cost. A stop costs about 0.7 s of overhead against a few milliseconds of scan.
  [SEARCH-STRATEGY.md](SEARCH-STRATEGY.md) therefore counts time over a realistic population of starts, and its
  conclusions are the ones to use.
- A single number from one seed is not a result. Every claim needs a population and its spread.

### 3.7 `map_carrier_edge`

This recipe turns one point on the carrier's edge into a map of its posts. It sweeps the field across the band of posts
at half their height and returns the two flanks of each post and the pitch between posts.

- The sweep runs 95 µm into posts that are 190 µm tall, where a line crosses every post and misses both the carrier's
  body and the posts' tips. Steps are 50 µm because the narrowest post is 60 µm wide, so no post can fall between two
  frames.
- `analysis.boundary_offset` locates a flank inside a frame, to 0.1 µm on the twin. The pitch of a 450 µm grid reads
  450.0 µm.
- It owns its sweep geometry. It takes the edge it was handed as a starting point and does not trust its direction more
  than that.

**It refuses rather than guesses:** when a gap is close to a multiple of the smallest gap (a post was missed), when the
step is wider than the narrowest post, when the sweep never saw vacuum (it ran too deep), and when it never saw metal
(it ran past the tips). A post cut by the end of the sweep is flagged and left out of the pitch.

Limit: the numbers here and in §3.6 to §3.8 were taken with the carrier square to the stage. §3.9 handles a carrier that
is seated at an angle.

### 3.8 `inspect_flanks`

This recipe walks the flanks of the mapped posts and says where a lamella hangs. On a flank a lamella is a narrow square
bump on an otherwise straight line.

- Three tests decide: how far the bump reaches out and how long it is, whether its corners are square, and whether it is
  thin. The straight line is a Theil-Sen fit, so the bump does not bend its own baseline.
- It asks for two detectors in one `Acquire`, `("DF-S", "HAADF")`, so the second signal costs no dose and no time.
- It takes two reference frames first, one of vacuum and one of metal. A walk along a flank never sees either extreme
  cleanly and could not set its own levels.
- It accepts the rotation-aware inputs of §3.9, `carrier_line` and `teeth`, or the older scalar inputs, and refuses a
  mixture of the two.

On the twin both lamellae are found with no false positive over 8 flanks, in 158 frames where a dense tiling takes about
4000.

Limit: a broken or folded lamella is not a square bump and can be missed.

### 3.9 The search lab

`autoacem search-lab` opens a window that shows a search as it runs: the frames, the decisions and the map it believes.
It is a viewer of the real recipe and not a second implementation. It reads the recipe's own `Mark` and `Compute`
messages. It builds its own twin, so it cannot reach a column.

It scores two things apart, because they fail apart: did the search find the carrier (the anchor), and did it find a
post. In messages, R1 is the search for the carrier's edge, R2 the search for its posts, and R3 the walk along their
flanks.

**Finding posts on a turned carrier.** `FindCarrierTeeth` searches sparsely and needs no seating angle in advance. From
the anchor it looks at pairs of places 190 µm to either side along the tangent:
- metal on one side and vacuum on the other means a flank;
- edges on both sides mean the main edge of the carrier;
- an edge and vacuum need one more frame to decide.

Two crossings count as one post when their normals agree within 35 degrees and their separation passes a minimum set by
the field and the gap. A topology check rejects a pair that spans two posts. On the twin it finds all four posts at each
of eight seating angles in 72 to 91 frames. The dense boundary trace, `TraceCarrierBoundary`, is a fallback that has to
be asked for.

**The detector matters.** With the twin's detector response, DF-S finds the anchor in 24 of 24 starts at 1 µs a pixel,
BF-S in none up to 10 µs and in 22 of 24 at 20 µs, and HAADF in none. Survey recipes default to DF-S.

### 3.10 The landmark store

`autoacem.positions` keeps places that were found, so a later step can return to them. A `PositionStore` holds
`SavedPosition` records in one JSON file per session: a name, a stage position, a kind, and the run it came from.

- `positions_from_result` harvests anchors, posts and lamellae from the result of a survey recipe.
- The Positions dock offers Go to, Bank here and Rename. Go to is an ordinary guarded stage move, with the same bounds
  as any other.

Limits: the travel check is a box while the reachable region is a circle, so a far corner passes the check and is
refused by the stage. A record holds a place and not the optics it was seen with. Recipes do not yet read their inputs
from the store.

### 3.11 Work sessions

A session is a folder that holds one person's work. Its only visible file is the manifest, `*.acem`, which opens the
session. Everything else is under `.autoacem/`. Without a folder there is a scratch session.

`Session.open` and `Session.scratch` in `autoacem.session` are the only places where stores are built. Every store then
agrees on where it is, and no run can write to a stray path.

Three rules keep the format usable for years:
- **Growth is bounded by design.** A run writes one file, or appends to a log. No file is rewritten whole as it grows.
  There is no index of runs; the folder is scanned. Anything cached can be rebuilt.
- **Identity lives in the artifacts.** Each series carries `session_id`, `session_name` and `operator`. Records refer to
  keys and not to absolute paths, so a folder can be moved. `autoacem session repair` rebuilds a lost manifest from the
  stamps.
- **Changing session is a relaunch.** One process serves one session.

Not built: exporting a session, changing session inside a running console, and a lock that stops two consoles from
opening one session.

### 3.12 Beam patterning

Patterning uses the vocabulary of focused ion beams: points, lines and regions, each with a dwell, a pitch, a number of
passes and a scan order. What reaches the specimen is a stream of `(dwell, x, y)`.

**There is no pattern generator in this path.** The beam is steered in one of two ways:
- `beam_control: beam_shift` parks the probe with the beam-shift deflectors, and software times the dwell. That suits
  milliseconds and longer.
- `beam_control: region_scan` uses the scan generator. A park is a scan of a small box of `park_box_px` pixels inside a
  raster of `park_raster_px`, with a dwell of at most 1 s a pixel. Regions aligned with the frame are ordinary hardware
  scans of a region (`ScanSettings.region`).

`beam_control: off` is the default on a real column.

**Exposure is explicit.** The driver unparks on every way out of a plan. A parked state is never part of a snapshot, so
a restore cannot start an exposure. The blanker is a message of its own (`Blank`, `ReadBlanker`), and `expose` blanks
between places.

**Coordinates are fractions of a frame**, from -0.5 to 0.5, and are turned into metres with that frame's own field of
view (`FrameGeometry.of`). A shape drawn on an image therefore stays on what it was drawn on. Frames taken with a scan
rotation are refused.

**The record.** An `EngineeringRecord` (`engineering.py`) is one JSON file that holds the reference frame, the shapes,
the exposure, the run and the witness frame. It is locked once it has run. Editing it makes a new draft.

- `compile_programme` turns shapes into passes and an `Estimate`: stops, pixels, beam time and wall time. The recipe and
  the console use the same function, so what the operator is shown is what the run checks.
- A turned region is exposed as parks on a pixel grid aligned with the frame. More than 1,000,000 candidate cells, a
  region outside the frame, and a dwell above 1 s are refused.
- The driver enforces `Reach`, `max_dwell_s` and a total `exposure_budget_s`.

**The twin sputters.** A dose removes material as `1 - exp(-density * area / tau)`, with the crater's radius
(`crater_radius_m`) and the time constant (`sputter_dwell_s`) as stand-ins. They show whether a pattern landed where it
should. They do not predict a milling rate. An analytic MoS2 monolayer (lattice constant 0.3160 nm) gives the twin a
lattice to pattern.

**Limits.** Drift is not registered between the drawing and the exposure. Bitmaps, polygons and stream files are not
read. Dose is in seconds and not in electrons. Nothing closes the loop on a detected atom, and dwells under a
millisecond need other hardware.

### 3.13 The wave-optical twin

`physics: wave` renders a real wave through real atoms. `physics: analytic`, the default, blurs a projected density with
a probe. Both stay: the analytic path is fast and serves navigation, and the wave path serves everything that depends on
angles, such as detector segments, iDPC, 4D-STEM and Ronchigrams.

**How it is computed** (`packages/optics`, package `wave`). Potentials use the Lobato and Van Dyck scattering factors.
Slices are 1 Å by default. The probe is built from a scattering matrix (the PRISM algorithm), so a change of focus or
aberration reuses the propagation: about 2 ms a probe position against 18 ms for plain multislice on a development
machine. S-matrices are cached in memory and, with `smatrix_cache_dir`, on disk under a digest of everything they depend
on.

**Written here, checked against another code.** [abTEM](https://github.com/abTEM/abTEM) is under the GPL, so it is not a
dependency. It is the reference that the validation tests compare with (`packages/optics/tests/validation/`). The
projected potential agrees to 1.6e-4, HAADF images correlate at 0.99999 and diffraction patterns at 1 - 3e-8.

**Detectors are angles.** Annular, segmented and pixelated detectors are defined in radians. HAADF is 61 to 200 mrad at
a camera length of 140 mm, and the angles follow the camera length. A request whose widest angle does not fit inside the
computed band is refused, and so is a band above 300 mrad.

**Counts are physical.** At 30 pA and 10 µs a pixel receives about 1870 electrons, of which HAADF collects about 8 on an
MoS2 monolayer.

**At run time.** `load_sample(SampleSpec)` replaces the specimen atomically, from the console, the command line or
`POST /api/twin/sample`. `set_noise` changes the noise. Neither exists on a real column, and the mode-locked wrapper
does not forward them.

**Limits.**
- The S-matrix path has no frozen phonons. Absolute HAADF is low by tens of percent, and the dependence on atomic number
  is flatter than in experiment (an exponent of 1.44). Trust ratios and contrast between similar atoms, not absolute
  intensity. The diffraction plane has an optional `PhononConfig`.
- PRISM interpolation samples the diffraction plane coarsely (6.6 mrad for a 2.5 nm window). Work that needs small
  angles should use interpolation factor 2 or 1.
- Defects repeat with the supercell, and a stage tilt is a projection and not a new structure.

### 3.14 Noise, the virtual clock and the diffraction plane

**The clock.** `twin_time_s` advances by pixels times dwell, by overheads for each acquisition and stage or lens change,
and by parks and exposures. It does not depend on `time_scale`, so drift in a test that runs instantly is the drift of a
real series. A restore does not turn it back.

**Noise** (`TwinNoiseConfig`) has five sources, all off by default: drift with an exponential settling term, scan noise
from row to row, a finite source, counting statistics, and the detector's offset and read noise. With every source off
the code is skipped, and a frame is the same to the bit as before. Positive drift moves the specimen towards positive x.

**The diffraction plane.**
- `acquire_diffraction(DiffractionSettings)` is one exposure with a parked probe, by direct multislice. It costs dose.
  With the blanker in it returns a dark frame.
- `acquire_4d(FourDSettings)` returns a `FourDStream` that yields scan rows, so a large scan is never held in memory and
  can be stopped between rows. `collect()` is for small scans and refuses above `max_4d_bytes`.
- A camera is geometry and a response: pixels, angle at a reference camera length, and counts per electron. An EMPAD
  (128 by 128), a FluCam and a Ceta are described.

**One set of coordinates.** `twin_raster.specimen_coordinates` turns a scan into places on the specimen, foreshortened
by the tilt about the stage's position. Every renderer calls it, so a frame, a parked probe and a 4D scan of the same
place agree.

**Limits.** Blur by motion during an exposure exists only through §3.18. A diffraction frame has no real space pixel,
and its `pixel_size_m` is 0.0 by convention. The analytic path refuses diffraction. The hybrid backend does not forward
every setting of the wave path.

#### 3.14.1 Detector levels

An operator sets a detector's gain and offset, and a frame can be too dark or saturated. The model `detector_levels` (on
by default, `adapters/twin_levels.py`) gives the twin the same problem:

`counts = clip(round(G * c * S + D), 0, 65535)`

where `S` is the signal in electrons, `c` the counts per electron, `G = (gain / reference)^n` and `D` the dark level set
by the offset.

- **Two kinds of world.** A world that declares `haadf_full_scale_counts` has an analogue detector: counting noise, a
  lag along the fast axis, read noise, gain, dark level, rounding and a 16-bit well, in that order
  (`autoacem_scene.detectors.stem_counts`). Other worlds count electrons and are unchanged to the bit at the default
  gain and offset.
- **The numbers are facts of a preset** (§3.41), under `detector.*`: counts per electron, dark levels, lag and read
  noise for HAADF, BF-S and DF-S.
- **The offset is a control**, `detector_offset.<detector>`. The gain is set as on the instrument.

Limits: the gain's power law and the offset's straight line are estimates from few points. On the wave path a whole
detector is the sum of its segments. There is no automatic contrast. The offset is not in the snapshot, so a run that
changes it has to put it back.

### 3.15 Panther segments

A segmented detector is not a new kind of acquisition. **A segment is a detector with a name**, such as `"BF-S/Inner1"`.
A recipe asks for sixteen names in one `Acquire`, and no message had to be added.

- `list_stem_segments()` says which names a backend has. Each frame says which segment it is in `extra["segment"]`.
- `DetectorGeometry` holds rings of segments (`RingGeometry`). The default geometry at 140 mm is BF-S from 0 to 9.81
  mrad, DF-S from 10.13 to 51.71 mrad and HAADF from 61 to 200 mrad. Where a ring is divided, and the turn of the first
  segment, are stand-ins marked `provisional`.
- A whole detector is the sum of its segments before counting noise is drawn, so one scan gives all seventeen signals
  consistently. Edges are weighted by area and not cut at pixel centres.
- The analytic path has no angles and refuses segments.

**From segments to a phase image** (`analysis/dpc.py`): `dpc_components` gives the two components of the beam's
deflection, `idpc` integrates them with a high-pass filter (Lazić et al. 2016), and `ddpc` gives the divergence.

**A ring is blind to some frequencies.** A ring whose outer angle is `k_det`, inside an aperture of semi-angle `R`,
transfers nothing below a spatial frequency of `R - k_det`. With the geometry above only DF-S contains the edge of the
bright-field disc, so DF-S is the ring to use for DPC (§3.22).

On hardware the adapter groups the segments by detector and puts insertion and blanker back afterwards.

Limit: the segments have no gains of their own.

### 3.16 The sample library and contamination

**Crystals.** `tmd_monolayer` builds MoS2, WS2, MoSe2 and WSe2 from published structure refinements. Bilayers are
commensurate: a pair of integers `(m, n)` gives a cell with `m^2 + mn + n^2` units and its twist, in either family of
stacking. An arbitrary twist would need an unbounded cell and is refused. The moiré beat equals the cell's period only
when `n = m - 1`, so a cell is not to be read as the moiré.

**Contamination is atoms.** `ContaminationSpec` adds a seeded film of carbon at 0.10 atoms per Å³ with a minimum
distance of 1.4 Å between atoms. `thickness_a` is its mean. An algorithm that locks onto the lattice alone meets the
amorphous background it will meet on a microscope.

**It can grow with dose.** `growth_a_per_e_per_a2` (0 by default) thickens the film where the dose fell. The structure
is rebuilt once growth passes `rebuild_step_a`. Dose from imaging counts only with `dose_from_imaging` (§3.38, "One
switch for imaging damage").

Limits: the film is not a real network of amorphous carbon. Growth from a park repeats with the supercell. The first
frame after a rebuild pays for a new S-matrix.

**Golden frames.** `tests/test_twin_golden.py` pins hashes of reference frames. A change that moves one has to be
deliberate: `--update-golden "<why>"` records the reason.

### 3.17 Drift from a series

`measure_drift` measures a drift velocity from repeated frames and can correct it. The mathematics is pure and lives in
`analysis/drift.py`. The steps are `drift_series` and `correct_drift`.

**The problem is the lattice.** Two frames of a perfect crystal match equally well at every lattice vector. A shift of
more than half a lattice spacing is then answered wrongly and with confidence. Something aperiodic has to decide: a
vacancy, contamination, an edge.

**How a shift is found.** The cross-power spectrum of two frames is whitened, weighted by a Gaussian band and evaluated
on a grid refined a hundred times near its peak. Against known shifts the error is 0.01 px.

Envelope on the twin: MoS2, 128 px over 4 nm, 16 frames, true drift (+100, -50) pm/s.

| Row | Specimen and dwell | Measured, pm/s |
|---|---|---|
| 1 | clean, 10 µs | +72.2 ± 20.2, -26.3 ± 18.2 |
| 2 | clean, 100 µs | aliased by a lattice vector: -54.3, -13.0 |
| 3 | 5 % vacancies | +103.6 ± 6.0, -48.0 ± 4.8 |
| 4 | contaminated | +97.2 ± 5.8, -49.4 ± 5.0 |
| 5 | contaminated, 100 µs, 6.3 Å low-pass on the spectrum, wide window | +96.1 ± 1.1, -49.7 ± 0.6 |
| 6 | as 5, but the band applied to the frames | aliased |
| 7 | 16 by 10 supercell | +107.7 ± 8.1, -47.9 ± 3.2 |

**The rules that follow.**
- The search radius stays under half the shortest lattice translation that was measured. A larger one is refused and
  never silently reduced.
- To register on landmarks and not on the lattice, a low-pass has to suppress the lattice peaks. It acts on the
  normalised spectrum (row 5 against row 6). Only then may the window widen, by `landmark_radius_fraction`.
- `expected_drift_m_per_s` is an upper bound given by the operator. It is checked before the series and again after the
  fit.
- A component is corrected only when it is significant (`min_significance`). Otherwise that axis is held.
- The correction goes to the beam shift first and to the stage past a threshold, within `max_correction_m`. A witness
  measurement follows. A residual at the edge of its own window counts as not measured, and the run fails.

**Limits.** A frame that takes long is sheared by the drift inside it, and that is not corrected row by row. Landmarks
are not tracked one by one. Landmarks repeat with the supercell, so `configs/twin-mos2-wave-large.yaml` uses a larger
cell. A dry run measures no drift.

#### 3.17.1 Drift from one frame, by the lattice phase

A crystal that drifts while it is scanned is sheared. Each reflection `g` then gains a phase of `-2π T_line (g · v)`
from one scan row to the next. Two reflections that are not collinear give both components of the velocity `v`. One
frame is enough, and no lattice vector can be miscounted.

**It needs a reference.** A phase has to be measured against the undistorted lattice. Demodulating a frame at the
reflections it shows itself returns zero drift always, because the fit has already absorbed the shear. This null is
pinned by a test (4.5e-19 rad a row). `orders=None` is therefore refused. The reference comes from a declared
lattice, or from a second frame at another dwell.

- **Single frame** (`drift_from_frame`). Needs the lattice, the scan's calibration (`ScanCalibration`) and the line's
  flyback time.
- **Dwell pair** (`drift_from_dwell_pair`). Two frames at different dwells. Extrapolating the reflections to zero line
  time gives the reference, so neither the lattice nor the calibration has to be known. It assumes a constant velocity.

Envelope on the twin, true drift (+100, -50) pm/s:

| Row | Frame | Result |
|---|---|---|
| 1 | clean, 512 px, 16 µs | bias under 0.3 pm/s |
| 2 | 5 % vacancies | bias under 0.8 pm/s |
| 3 | contaminated | as row 2 |
| 4 | 1 % anisotropy and 0.5 % skew of the scan, ignored | bias of -4 pm/s in x |
| 5 | the same, calibrated | as row 1 |
| 6 | dwell pair, 16 and 4 µs, nothing declared | (+99.3, -50.4), truth (+99.3, -50.5) |
| 7 | 128 px, 100 µs | (+100.2, -50.5) |
| 8 | 128 px, 10 µs | scatter of 6 to 9 pm/s |
| 9 | a stage still settling | its time constant 2.03 s against 2.0 s |

What matters is a long time per line and not many pixels: compare rows 7 and 8.

**When it refuses.** The residual phase about the fit runs from 0.074 to 0.120 rad over every frame at constant velocity
and is 0.382 rad for a settling stage read as a straight line. The bar, `frame_residual_max_rad`, is 0.3. A pair refuses
when its two frames disagree in a way a constant velocity cannot explain, when its dwells are closer than
`min_dwell_pair_ratio` (1.25), or when its fields differ. Reflections closer than two samples in the spectrum are
refused.

**Choosing the method.** `MeasureDrift.method="auto"` takes a single frame only when the frame is long enough, the
lattice was confirmed in the image, its orders are resolved, and the reference, the calibration and the flyback were all
declared. A flyback that was not measured is `None`, which is not the same as 0.0. A method asked for by name is never
silently replaced, and `method_reason` says why one was chosen.

**Not built, and named.** A dwell pair on a stage that is still settling. The cross-check by two scan rotations.
Correction of a frame row by row. Drift from one frame of a specimen without a lattice, which is impossible without a
reference. Flyback and scan distortion on the twin's 4D raster.

### 3.18 Partial coherence, and a tilt that moves the disc

**Partial coherence** (`illumination`, `IlluminationSpread`). A real probe is a sum over slightly different probes:
points of a finite source, a spread of focus from the chromatic aberration, and the drift during an exposure. The
diffraction plane computes each and adds intensities. It agrees with the analytic envelope `exp(-2π²σ²g²)` within 1.7 %.

The effect is not small. The contrast inside the bright-field disc of MoS2 is 0.065 for a coherent probe, 0.030 with a
source of 1 Å, 0.016 with 1.5 Å and 0.007 with 2 Å, where the fringes are gone. Too few sample points are refused and
not raised silently. A raster image keeps the cheaper `source_fwhm_m` convolution. The two are never applied to the same
signal.

**Beam tilt.** With `beam_tilt_headroom_rad` above zero a tilt moves the lit aperture across the precomputed beams in
whole steps (`λf/L`, 6.6 by 6.1 mrad at interpolation 4, a quarter of that at 1). The sub-quantum remainder stays in the
phase, as `chi(omega + tau)`. The twin's record says how a tilt was divided. A tilt past the headroom is refused before
any dose is spent.

It costs beams: 15 mrad of headroom raises their number from 69 to 191 and the work almost threefold. At the default of
0 every path is unchanged to the bit.

Limits: HAADF is not invariant under tilt (4 % for one step), as on a microscope. A constant correction of the descan
does not restore an iDPC image. All of these ship at zero.

### 3.19 Autofocus and aberrations from disc overlaps

Two recipes measure and do not write to a corrector. `autofocus_parabola` fits a focus series and may keep the focus it
found. `measure_aberrations` reads the aberrations from the interference inside overlapping diffraction discs. The
mathematics is in `analysis/focus.py` and `analysis/aberration.py`, and the settings in `AutofocusConfig` and
`AberrationMeasureConfig`.

**The model.** Where diffracted discs overlap the direct one, the intensity has fringes whose phase is the difference of
the aberration function at two points:

`I(w) = |c0|² + Σ M_g [n_g + b_g cos(χ(w) - χ(w - λg) + φ_g)]`

The linear terms are solved exactly for each trial of the aberrations (variable projection). A coarse search over C1
starts the fit.

**Why a series of patterns.** In one pattern the sign of the whole aberration vector is undetermined. Two known offsets
in focus settle it, so fewer than two distinct offsets are refused.

The tables below are for the twin of `configs/twin-mos2-wave.yaml` (80 kV, 30 mrad, 30 pA, MoS2). The patterns have 1024
by 1024 pixels at 0.195 mrad, three foci (0, +20, +40 nm) and 18 reflections. `scripts/measure_aberration_envelope.py`
recomputes each one: `--list` names the blocks, `--only` runs one and `--spread` repeats it over seeds.

**Table 1, the focus metric.** Normalised variance against defocus:

| Defocus, nm | -8 | -6 | -4 | -2 | 0 | +2 | +4 | +6 | +8 |
|---|---|---|---|---|---|---|---|---|---|
| Metric | 0.030 | 0.084 | 0.503 | 1.351 | 1.768 | 1.182 | 0.376 | 0.059 | 0.030 |

The strength of the {110} ring falls to a minimum near ±6 nm and rises again at ±8 nm, because its transfer crosses zero
at `1/(λg²)` = 5.98 nm. That second maximum is a false focus. The capture range of the autofocus is therefore ±8 nm, and
it keeps a focus only when the ring agrees with the variance.

**Table 2, the fitted vertex.** The vertex depends on the step of the series, because the curve is not a parabola:

| Dwell | Step | Vertex, nm | Spread, nm |
|---|---|---|---|
| 10 µs | ±2 nm | -0.178 | 0.016 |
| 10 µs | ±4 nm | -0.096 | |
| 100 µs | ±2 nm | -0.169 | 0.006 |
| 100 µs | ±4 nm | -0.093 | 0.002 |

The step is reported with the answer, since it moves the answer by more than the noise does.

**Table 3, the pattern.** At 10 ms the disc holds 22.4 counts a pixel and the background 0.18. Overlaps cover 48 % of
the disc. Their contrast is 0.046 at focus and 0.195 at +5 nm.

**Table 4, exposure.** Error and reported sigma of C1:

| Exposure | C1 error, nm | C1 sigma, nm | 1 - R² |
|---|---|---|---|
| 1 ms | +0.08 | 0.117 | 0.96 |
| 10 ms (default) | +0.18 | 0.042 | 0.75 |
| 100 ms | +0.17 | 0.015 | 0.27 |

A1 is within 80 pm from 10 ms. The residual says whether anything fitted at all. It is not a measure of quality.

**Table 4b, C1 near focus.** Over ±2 nm the error is +0.06 to +0.39 nm. It comes from the model and not from noise, so
the reported sigma understates it.

**Table 4c, the capture range.** The coarse search covers ±`c1_search_m`, 4 nm by default. A minimum on the edge of that
grid is refused, since the true one may lie outside. Without this rule a truth of +12 nm is answered as -5.3 nm with an
error bar of 0.1 nm. With a search of ±16 nm every truth up to ±12 nm is found within 0.25 nm. The remedy is to focus
first, not to widen the search: a wrong lattice constant also pushes the minimum to the edge, and a wide search would
answer it.

**Table 5, astigmatism.** |A1| from 0 to 2 nm at eight azimuths. At 1 nm and 10 ms the worst direction is 3.9 degrees
off. The floor of |A1| is 0.16, 0.075 and 0.017 nm at 1, 10 and 100 ms.

**Table 5b, B2 and A2.** Terms of 40 and 100 nm are found within 0.4 to 3.2 nm at 10 ms. A term of 10 nm is not
resolved.

**Table 6, the frame.** The fit answers in the camera's axes. Ignoring a rotation of 0.81 rad between camera and scan
puts A2 out by 84 nm. `pattern_rotation_rad` has to be measured. Until it is, `frame_verified` is false in the result
and `rotate_aberrations` has nothing trustworthy to apply.

**Table 7, C3.** The third order is not usable from these patterns: +1.3 µm at a truth of zero, at 14 sigma. `radial_c3`
is off.

**Table 8, shells.** 3, 4 and 7 shells of reflections (18, 30 and 54 orders) cost 12, 20 and 37 s and agree. Three is
the default. **Table 8b:** the pixels at the edge of the disc bias B2, and a margin of 8 pixels (`edge_margin_px`) is
where the bias is smallest.

**Table 9, stride.** C1 and A1 survive using every fourth pixel. B2 and A2 need every second, the default.

**Table 10, azimuth.** The orientation of the lattice is found by scanning it, and the contrast of the fit peaks at the
truth. **Table 10b, wrong declarations.** A lattice constant 11 % off moves C1 by 3.3 nm, at 72 sigma. A wrong high
tension is answered just as confidently. So the lattice is checked against an image first (`lattice_tolerance`, 5 %),
and `ht_verified` stays false because nothing in the pattern checks the voltage.

**Table 11, partial coherence.** With a source of 1 Å and a focal spread of 5 nm, C1 is wrong by 1.5 to 2.5 nm and the
sigma stays small. The model has no coherence envelope. This is the largest known failure of the method, and on a real
microscope it is to be expected.

**Tables 12 to 15, a check by tilting.** A Zemlin tableau measures the apparent defocus at several beam tilts:
`C1(τ) = C1 + 4 Re(B2 conj(τ)) + 2 C3 |τ|²`. It shares no assumption with the fringe fit.

- Table 12: a B2 of +40 nm reads 51.9 nm. Table 12b: with no B2 the floor is 0.1 to 0.75 nm.
- Table 13: the tilt to divide by is the one that landed, aperture step and remainder together (§3.18). The error is
  then +10 %, against -34 % with the nominal tilt.
- Tables 14 and 15: with the grain turned the error runs from -5 % to +30 %.

It cannot see A2, and it costs ten to fifteen times as much as a series of patterns. It is a check and not a
replacement.

### 3.20 The compute plane

Ptychographic reconstruction and similar work needs a GPU that a microscope's PC does not have. The compute plane sends
such work to a cluster and brings the result back to the session.

**It is separate from the instrument.** `ComputeManager` sits beside the run scheduler and holds no instrument, so a
reconstruction and an acquisition never wait for each other. Each task has a folder under `.autoacem/compute/` with its
inputs, its state and its result.

**Only registered kinds of work run.** `compute/kinds.py` names them (`ptyrad` for a session's own 4D series, and two
kinds for data in a folder). A kind turns typed parameters into files. Nobody can submit a command line, and that holds
for agents too.

**The protocol is files.** The worker (`compute/worker.py`) is one file that needs Python 3.9 and its standard library.
It reads `task.json` and writes `status.json`, a log and `done.json`. Whatever can run a Python file and copy a folder
can be a backend:
- `LocalCluster` runs the worker as a subprocess. The tests use it.
- `compute/slurm.py` submits it through Slurm over SSH. It uses the operator's own OpenSSH session, or a login that
  AutoACEM holds (`autoacem compute login` and `logout`). Prompts for a second factor are answered by the person. No
  passcode is stored.

A lease can hold a GPU between tasks, so a short reconstruction does not queue each time. It ends by itself and can be
released by hand.

The commands are `autoacem compute submit | status | log | cancel | lease | release | gpus`. The console has a Compute
dock and the service has `/api/compute`. Cluster settings are site config.

Limits: a plan cannot yet submit work and wait for it, and the login has no window in the console.

### 3.21 Approaching a region at low dose

`approach_roi` finds a region in a low-magnification survey and brings the probe beside it without spending dose on it.
The order follows a published low-dose protocol (Nature 2025,
[doi:10.1038/s41586-025-09693-6](https://doi.org/10.1038/s41586-025-09693-6), supplementary information): survey,
choose, zoom in, blank, then focus beside the region and not on it.

- `find_rois` (`analysis/roi.py`) thresholds the survey, by Otsu's method or a fraction of the range, and keeps regions
  within an area window, bright or dark.
- `locate_view` finds each zoomed frame inside the survey by normalised cross-correlation. All positions are kept in the
  survey's own coordinates, so errors do not add up from step to step.
- The stage moves first. Within `fine_reach_m` (100 nm) the beam shift takes over. On the twin the distance falls 891,
  257, 72, 3 nm.
- It keeps the stage, beam shift, field and blanker it ends with. The probe can then be pinned with `Park` in short
  chunks, so a stop is never far away.

`notebooks/approach_roi_stepwise.ipynb` runs the steps one at a time.

Limits: the finder returns bright or dark blobs and the largest wins. It does not judge a specimen. Focusing and the 4D
scan that follows are started by the operator.

### 3.22 iDPC

`recipes/idpc.py` acquires the sixteen Panther segments and integrates them to a phase image.

**Order of the acquisition.** A dark scan with the blanker in, then the lit scan, then blank again. The raw segments are
stored before anything is computed from them, so a reduction can be repeated later: `rebuild_idpc` in `data/panther.py`,
or `autoacem idpc`.

**Dark levels are subtracted segment by segment.** An offset that is not removed becomes a false deflection that varies
as one over the total signal, so it follows the thickness of the specimen.

**Which ring.** DF-S by default, read as a quadrant detector. It contains the edge of the bright-field disc (§3.15). On
the twin its image correlates with the true phase at about 0.99, where BF-S gives 0.53 to 0.71 depending on camera
length (`scripts/idpc_ring_comparison.py`).

**Orientation.** The angle between detector and scan is found from the data. The deflection of a phase object has no
curl, and the angle of least curl follows in closed form from second moments, without a search.

- The sense of rotation and the half turn are accepted at three sigma. The half turn comes from the sign of the skew,
  because atoms are bright in a correct iDPC image.
- Otherwise the declared angle is used, and the result says so.
- An error of 5 degrees costs 0.4 % of contrast.

A weak scan is a warning (`signal_to_dark` under 3). Only a scan that recorded nothing is refused.

Limits: a lattice whose first order is mirror-symmetric cannot decide the sense of rotation. Gains per segment are not
calibrated. There is no colour wheel for the deflection's direction.

### 3.23 Detector insertion as state

Whether a detector is in the beam is state like any other. It is read, written, kept in the snapshot and restored.

- `get_detector_insertion` returns `inserted`, `retracted`, or the instrument's own word when it is neither.
  `set_detector_inserted` does nothing if the detector is already where it should be, and reads back after a move.
- Segments cannot be moved, only whole detectors, so a segment's name is refused.
- A restore puts detectors back last, after everything that decides what would fall on them.
- Plans use `ReadDetector` and `InsertDetector`. The console shows insertion on the board and in the Instrument dock. On
  the twin a retracted detector reads zeros.

Limit: a detector above another casts a shadow, and the twin does not model it in STEM frames.

### 3.24 The piezo jog

Holding a drifting specimen needs a continuous slow motion and not a series of steps. The piezo stage gives it:
`start_piezo_jog(vx, vy)` starts a motion that continues until it is replaced or stopped.

- A new jog replaces the running one without a stop between them, so a control loop can change the velocity smoothly.
- The sign convention is simple: a jog at `+v` holds a specimen that drifts at `+v`.
- `get_piezo_state` and `get_piezo_limits` say how much travel is left. The range is about a micrometre.
- In a plan, `Jog`, `StopJog` and `ReadPiezo`. The driver stops the jog on every way out, including a failure. A preview
  never jogs.
- On the adapter it is off until a site allows it (`piezo_jog: off`).

The twin's piezo moves the specimen under the scan and stops at the end of its range.

Limit: a jog runs until something stops it. If AutoACEM dies during one, the operator has to stop it.

### 3.25 Tools, and tracking drift while working

Some functions are neither a recipe nor a setting: they run beside the operator's work until switched off. These are
tools (`autoacem.tools`). A tool is a class without any Qt in it, so it is tested without a window. `ToolManager` runs
it on a thread of its own and hands it the latest live frame through a mailbox that holds one frame: a slow tool drops
frames and never delays the view.

**DriftTracker** (`tools/drift.py`) measures the drift on the live view and cancels it with the piezo jog (§3.24). Two
phases:

1. Measure the drift over the first frames with the jog at rest.
2. Close the loop. With the error `e`: `v += e dt / (T_r T_i)` and `jog = v + e / T_r`. The integral learns the drift,
   and the proportional part recentres the view.

Design points, each found on the twin:
- Registration is not whitened. Live frames are noisy, and whitening gives noise the weight of signal.
- The search window limits the speed that can be followed. The window scales with the time between frames.
- A wrong sign or wrong axes make the field run away in the first seconds. The tracker sees it, stops the jog and says
  so.
- The time constants are kept above four frame periods, or the loop oscillates.
- The axes are turned by `scan_to_stage_rotation_rad`, which a site measures once.

On the twin a drift of 360 pm/s is held to 0.2 pm rms. Only Stop ends a tool. When the live view pauses, the tool waits.

Limits: it holds a translation only. On a clean crystal it can hold the wrong lattice site (§3.17), which does no harm
until the view has to return to the same atom.

### 3.26 The Claude panel

The console can host a terminal with the [Claude Code](https://claude.com/claude-code) command line in it, beside the
images. It is the ordinary program on a pseudo-terminal and not a chat client written here.

- `terminal/pty_process.py` runs it (ConPTY on Windows). xterm.js, which is vendored under its MIT licence, draws it.
  `terminal/claude.py` finds the program, sets the working folder, adds the session's folder, and passes a short note
  about the session.
- It starts only when the panel is shown.
- A picture that Claude opened is shown beside the terminal (`terminal/seen.py`), so the operator sees what the
  conversation is about. `autoacem look` lets it ask for the picture in front of the operator.
- `claude:` in the config sets the command, its arguments and its folder. `autoacem doctor` checks that it can start.

**Know what it is.** The panel is a full terminal with the rights of the person who opened it. It is not the restricted
interface of §3, and AutoACEM's bounds apply only to what goes through AutoACEM. If it controls the microscope by
another client, the console's picture of the state goes stale, because the adapter assumes that it alone writes (§4.0).

### 3.28 The TEM command surface

TEM work needs verbs that STEM recipes never use: column valves, screen, projector mode, lens mode, magnification, beam
diameter, deflectors, apertures, beam stop and camera length. They are typed methods of `Microscope`, refused by
default, and `TemState` is their state.

- **In plans:** `ReadTem`, `SetTem` and `Deflect`, with `Intent` for a step that must say beforehand what it is for. A
  `StageBound` keeps a stage move inside a region.
- **For operators and agents:** `autoacem tem`, one action a call. Each call reads the state, checks the stop flag,
  acts, reads back and writes a line to the step log. The log is made from the driver's own provenance, so it cannot
  differ from what was done.
- **Labels, not numbers.** Magnifications and camera lengths are chosen by the instrument's own labels. A label that
  does not exist is refused with the list of those that do.
- **Policy in one place.** `tem/commands.py` holds what an action may do and `tem.bounds` in the config holds the caps.
  `tem_controls: off` is the default on a real column.

**Rules for the beam.** The valves open only when the vacuum reads ready. The optical mode is not changed while the
valves are open, and the beam is blanked around a change. The TEM beam shift is a control of its own, separate from the
STEM beam shift.

**Around STEM** there are a few actions of the same kind: insert a detector, set its gain, park the probe inside a
margin of the field, and set the field of view.

Limit: one action a call is safe and slow. Sequences belong in a recipe or in `autoacem trial` (§3.34).

### 3.29 TEM images and diffraction on the twin

`acquire_camera(CameraSettings)` takes an image or a diffraction pattern on a camera. On the twin it is computed from
what the specimen is made of.

**Protecting the camera comes first.** A sensitive camera in diffraction can be damaged by the direct beam. A
diffraction exposure on the Ceta is refused. A site can allow it with `tem.ceta_diffraction`, and then only under a
current cap and with a recent reading of the current. Changing the camera length with the camera exposed is refused.

**Images** (`adapters/tem_optics.py`). Intensity falls with mass-thickness: elastic scattering from the Lobato factors,
inelastic from Lenz's model, and only what passes the objective aperture arrives. At 300 kV a mean free path is 247 nm
in amorphous carbon and 11.6 nm in gold.

**Diffraction of thin specimens** is kinematic: spots of two-dimensional crystals, rings of polycrystals, and the
unscattered beam. Results on the twin: a bilayer built with a twist of 7 degrees reads 7.0 ± 0.1. The ratio of the inner
to the outer ring separates a monolayer (1.13) from an AB bilayer (0.28). Strong spots agree with multislice within a
tenth.

**SAED of a 3D crystal** (`adapters/twin_saed.py`, model `saed_crystals`, on by default). A crystal tens of nanometres
thick scatters many times, so it is solved with Bloch waves: at least 150 beams out to 1.8 1/Å, in whole shells.
Forbidden reflections appear by double diffraction. Diffuse scattering carries the Kikuchi bands. Energy loss follows
the log-ratio rule (Malis, Cheng and Egerton 1988), and each spot gets a halo of the electrons that lost it. With
`flucam_diffraction_scale` the camera's scale is a few percent off its nominal camera length, so a distance in a pattern
has to be calibrated.

**The transfer grid** (`twin_transfer_grid.py`) is a world of flakes on a holey film, for finding a flake and measuring
its twist.

**Not modelled.** Phase contrast and lattice fringes in TEM images, convergent beams in TEM mode, defocus and height in
TEM images, and damage. The sign of a tilt is a convention.

### 3.31 The corrector

`autoacem.corrector` measures and, if a site allows it, corrects aberrations through the gateway of a CEOS corrector. It
is a small client over a transport that is passed in, so the same client runs against the twin's `FakeGateway`.

- **Before every call** the stop flag is checked. A measurement also needs the microscope to be in STEM.
- **Every permission is off by default** (`CorrectorPolicyConfig`). `measure` allows readings. `writes` goes from `off`
  through `sign_test`, one small step that proves the direction, to `on`. Each aberration needs its own cap for a step
  (`max_step_m`) and for the total (`max_total_m`). An aberration without caps cannot be written.
- **The meaning of a write is declared** (`semantics`). A request may name the change wanted or the error to remove, and
  a sign that is wrong makes things worse, which is why the sign test exists.
- **A ledger** books each write before it is sent. If the reply is lost, the record still says what may have happened.
  `undo` goes back through the ledger.
- **Replies are kept whole** beside the numbers read from them.

The commands are `autoacem corrector info | measure | tableau | nudge | undo | ledger`. Focus and stigmator writes
through the microscope itself, `autoacem tem stem-focus` and `stem-stig`, have small caps of their own.

Limits: a correction is not available as a message in a plan. Tuning as a closed loop is the job of `probetune` (§3.32).

### 3.32 The standalone tools

Four tools do one job each, can be used without AutoACEM, and are written for agents. They depend on NumPy only and
import nothing from `autoacem`. AutoACEM may use them, never the reverse.

| Package | Job |
|---|---|
| `packages/stemfocus` | near focus on amorphous or nanocrystalline material, from the defocus rings and a short sweep |
| `packages/probetune` | tune a corrected probe: measure, plan, write, check. `fine` tunes it from a crystal's image |
| `packages/zonewalk` | tilt to a zone axis, walk the probe to the patch on the zone and centre it, within a dose budget |
| `packages/stemnav` | point at a place in a frame and bring it to the centre, each move checked by registration |

They share habits:
- **No default backend.** A call has to say `--backend`, so a tool never reaches a column by accident.
- **Refuse before spending dose.** Policy, limits and the stop file are checked first.
- **`--json` for programs**, and exit code 0 or 2.
- **Closed loops.** A move that went the wrong way ends the run and is not repeated. On a turned scan the direction of a
  stage move is easy to get wrong by hand, which is why `stemnav` registers every frame against its reference.
- **A profile** (TOML) holds everything about one microscope, with permissions off.
- **A record** in JSON lines of every reading and write.

Each has a simulator and a `TOOL-CARD.md` that says when the tool is wrong. Read the card before using the tool.

### 3.33 A GUI as a control path

Some actions of a microscope exist only in a vendor's windows. `adapters/gui.py` is an optional client for a site that
has a GUI-automation server of its own, reached by the Model Context Protocol over HTTP. No server is part of this
repository. The `gui:` block in the config is empty by default, and nothing is called without it.

- The stop flag is checked before every call.
- A reply that asks for a person's confirmation raises `GuiNeedsPerson`. The client never confirms for a person.
- Every call is recorded as one that observes, one that changes a view, or one that acts.
- The server's version can be pinned, and another version is refused.
- `adapters/gui_twin.py` (`gui: {kind: twin}`) answers the same actions from the twin: the gun's panel, alignments and
  dialogs.

Limit: a GUI changes with a software update. Prefer a typed command wherever the instrument offers one.

### 3.34 `autoacem trial`

A trial is the whole way from a loaded lamella to a judged atomic image. It has about twenty steps and a person or an
agent decides between them. `autoacem trial` (`src/autoacem/trial/`) makes each step one command, so the operator
decides and the code acts.

**The record** (`record.py`) is a file of JSON lines in the session, `.autoacem/trials/`. Each step appends what was
asked, what was read and how it ended. An exception becomes a failed step with a reason and not a traceback.

**The phases** (`phases.py`) are seven: start, lamella, pt, tune, zone, image, close. Each allows only its steps, and a
trial moves through them one way. Going back needs `--override` with a reason, which is recorded. `close` is always
allowed, because leaving the instrument safe may not depend on a phase.

**The steps.**
- *Of AutoACEM itself:* reset, flash, start, looks at low magnification, centring, magnification, choosing the lamella,
  the change to STEM, parking the probe, and close. Each goes through the same door as `autoacem tem`.
- *Of the tools:* frames and moves (`stemnav`), focus (`stemfocus`), tuning (`probetune`), and the zone (`zonewalk`).
  Each calls the tool's own command line in this process (`tools.py`), so the trial and the tool used alone behave
  alike. The stop file and the backend are checked to be the same for all of them.
- *Height:* looks at +10 and -10 degrees of alpha. A specimen `dz` off the eucentric plane moves `2 dz sin(alpha)`
  between them.
- *The image* (`trial/image`): search the focus within ±500 nm, take a stack, align it, and judge it. The judge measures
  the lattice, the roundness of the columns and the orders present, and says pass or fail with numbers.

Each step prints its result as one line of JSON at the end. Values that belong to a site are in `TrialConfig`.

Limits: the judge knows a square lattice only (§3.40). `start` opens the valves only when the vacuum reads ready.

### 3.35 One world for a whole trial

**The problem.** Each tool of §3.32 has its own simulator. Running a trial through four simulators tests each step
alone: no choice made in one step can spoil a later one. On a microscope that is the usual way to fail.

**The decision.** One specimen, one stage, one probe and one dose account, computed from physics, that every step reads.
`configs/twin-trial.yaml` is that world.

**Piece 1, the goniometer** (`twin_stage.py`, `kinematics: goniometer`). A rigid body with one assumption: the x, y and
z drives and the beta cup ride on the alpha tilt, and alpha's axis crosses the optical axis at the eucentric height. The
rest follows:
- a specimen `dz` off the axis moves `2 dz sin(A)` between alpha +A and -A;
- beta raises a specimen by `x tan(beta)`, with `x` from beta's axis, so Z has to be found again after a beta step;
- the probe's defocus is the objective's setting less the specimen's height, so a Z move focuses;
- a drive that reverses first takes up its play, and the read-back does not show it.

`kinematics: flat` is the default and tilts only foreshorten the picture there. `stage_pose()` and `eucentric_z()` are
the truth. Limits: the height is constant across one field, the two tilts foreshorten independently, and TEM looks do
not blur with height.

**Piece 2, the lamella** (`twin_lamella.py`, `LamellaSpec`). A thin window that tapers from the cap to its bottom edge,
a thick rim beside the weld and at the far end, a Pt cap with a grainy texture, and a thin bright band along the
window's bottom edge. The rim and the band are there to be mistaken for the cap, since an operator has to learn the
difference. The cap's grain is shaped noise, so a defocused frame shows the rings that `stemfocus` reads. The window
bends by about a degree a micrometre. The grey levels are ratios to the cap and the thicknesses are estimates.

**Piece 3, the probe and the corrector as one state** (`TwinCorrectorConfig`). The probe that images is made of the
objective's focus, the specimen's height and every term the corrector holds, up to fourth order. What a tune leaves
behind is what the next frame is taken with. `start` is the untuned state after an alignment is loaded, and
`reload_alignment()` returns to it. A write removes what it is given. Limit: a reading at the twin's own door is the
true state. The errors of a real tableau come from `probetune`'s model of them.

**Piece 4, the crystal's orientation** (`twin_kikuchi.py`, `zone_look`). With the probe at rest on thin crystal and the
annular detector out, the fluorescent camera shows the bright-field disc, a halo and a star of Kikuchi bands that meet
at the zone's pole. All three are computed:
- *the bands* by reciprocity, from a Bloch-wave solution for each direction (`autoacem_optics.wave.bloch` and
  `wave.kikuchi`), with absorption, tabled for 26 degrees about the zone and five thicknesses;
- *the discs* by summing the diffracted beams over the cone of the probe;
- *the halo* from the diffuse scattering of the atoms under the probe.

In SrTiO3 down [001] the narrow strong bands are {110}. The 100 reflection nearly vanishes, so the cube planes show as
200 bands, which are wider. In a TEM look at low magnification the same Bloch waves give bend contours (`wave.rocking`),
which move as the stage tilts. Limits: discs add as intensities, so the lattice fringes inside their overlaps are
missing. The halo does not know which atomic column the probe is on. Atoms are neutral.

**Piece 5, the lattice** (`twin_lattice.py`, `wave.columns`). At high magnification the window's signal carries the
atomic columns, from a Bloch-wave calculation of a focused probe in the crystal. Contrast falls with thickness. A tilt
removes the fringes of the planes it tilts away from and leaves the others, so a degree or two off the zone a frame
shows lines. The table holds the object, and the frame is the object convolved with the probe the twin has now. On the
trial's twin a tuned probe on the zone gives a contrast of 0.36, and the untuned probe, or 40 nm of defocus, gives shot
noise. Limits: how aberrations change the channelling is not followed, and one table serves one crystal, voltage and
aperture.

**Piece 6, one dose account** (`twin_dose.py`). Every exposure is booked once: kind, electrons, place on the specimen
and area. `dose_at(x, y)` adds them in e/Å². An overview at 5.56 µm costs about 0.4, an atomic frame about 10^4, and a
resting probe more than 10^5 on its own spot. That is why the image is taken on a fresh field beside the place that was
looked at.

**Piece 7, the tools on the twin** (`trial/twin_tools.py`, `trial/rehearse.py`). For the length of one call the twin
takes the place of a tool's simulator. The tool's code is unchanged and its record says `twin`. Each opening of a tool
draws its own noise from the world's seed, so measuring twice is worth something and a run can still be repeated. A
tableau needs something amorphous in the field and is refused elsewhere. Its beam time is booked as dose.

`autoacem trial --config configs/twin-trial.yaml rehearse --session <folder>` runs every step in one process in about a
minute and a half. Its operator reads the twin's truth and looks at no picture, so a rehearsal tests the steps, the
tools and the world, and nobody's judgement. A person or a model can take the same seat and should be told it is a twin.

**To the judge.** A rehearsal ends with `image-field` and its verdict, on both lamellae. The judge passes only if the
world has:
- scans that expose the specimen whatever the blanker reads, on a world that says so (`scan_ignores_blanker`);
- a rim placed beside the window and not along its bottom edge, where it would leave the field during a Z scan and move
  the scan's maximum;
- a texture in the window that stays put between frames, since a stack is aligned on it before the lattice can be used.

`zonewalk` takes two rules from it: skip a Z scan by the height a step predicts and not by its angle, and score
sharpness only on the part of the field that every frame holds.

Tables for another crystal come from `python -m autoacem_optics.wave.kikuchi --out ...`, and likewise `rocking` and
`columns` (§3.40).

Limits: nothing here tests finding the lamella or the cap in a picture. The twin's HAADF noise is counting noise and
lag, which is cleaner than a real stack. The focus a tableau can work at is not modelled. `tests/test_trial_on_twin.py`
holds the rehearsal.

### 3.36 The column's weather

A tuned probe does not stay tuned. Astigmatism wanders, focus creeps after a stage move, and the specimen settles. The
twin has all three, so a trial that dawdles fails on the twin as well.

**What moves** (`twin_weather.py`, `TwinWeatherConfig`).

- *The probe.* A1, B2 and a small C1 follow a velocity that keeps its direction for a while and then turns (an
  integrated Ornstein-Uhlenbeck process). A1 moves about 1 nm in ten minutes and 2.6 nm in half an hour.
- *The focus after a move.* A few nanometres off at arrival, relaxing over about three minutes, in proportion to the
  move.
- *The specimen.* It settles along each move and then drifts at about 1.5 nm a minute.

All of it is a function of the twin's clock and the seed, drawn in blocks that do not depend on what was asked before.
The same world at the same time has the same weather.

**Where it acts.** On the probe the specimen meets. A control still reads what was set on it, as on a microscope. A
write changes what the corrector holds and never the drift. `weather_state()` is the truth.

**The clock has to run.** Drift is fair only if actions cost time, so the trial's world charges readout for each frame
and time for each move (§3.43). `configs/twin-trial.yaml` has weather. `configs/twin-weather.yaml` lays it on any other
twin, and `twin_weather.still(config)` removes it for a test that pins a picture.

**When the height is off.** A probe far out of focus spreads beyond the kernel a frame is convolved with. Folded onto
that kernel, it can show lattice fringes that no real probe would pass: a phantom focus, which a search then reports. So
wherever the kernel cannot hold the probe, the lattice is imaged by the probe itself, on a grid large enough for its
geometric disc (`twin_raster.lattice_transfer`). A probe too wide for the largest grid passes only the mean of the
lattice. For a tuned probe in focus nothing changes.

**Limits.** The statistics are first estimates: how often the drift turns, and how the creep depends on the specimen.
The rest of a frame, such as the window's texture, is still blurred by the folded kernel, which blurs and does not
invent. The gun's fall is a model of its own (§3.46).

### 3.37 States the column can be in

**The twin has no faults.** It has states, healthy and not, and a door to set each one. Left alone it is a healthy
microscope. A test, a person who practises, or a benchmark calls the door at a moment of its own choice. Nothing goes wrong
at random.

| Door (`twin_states.py`) | What the twin then shows |
|---|---|
| `set_vacuum(word, close_valves=)` | the vacuum reads the word; closed valves make frames dark |
| `set_high_tension(volts)` | no beam reaches the specimen unless it is the config's voltage |
| `set_gun(emission_ua=, advised=, flash_fails=)` | the gun's panel; a flash that does not succeed |
| `set_gateway(up)` | the corrector's gateway refuses connections |
| `set_gui(...)` | the GUI server's health, open dialogs, a confirmation asked for |
| `set_holder(name)` | a single-tilt holder has no beta |
| `set_stage_stuck(axis)` | a move on that axis is accepted and does not arrive |
| `move_as_someone_else(position)` | the stage moved and the operator did not move it |
| `pass_time(seconds)` | time passes, and the weather with it |

**The truth.** `column_states()` is what the doors have set, `door_log()` is when, and `write_log()` is every write the
twin received. A scorer reads them. An operator does not.

**One rule for whether the beam reaches the specimen.** `_beam_reaches_specimen(kind)` decides for every path, by one
row of `BEAM_RULES` for each kind of exposure. A high tension that is not the config's stops all of them. Dose is booked
only when the answer is yes.

| Kind | Closed valves stop it | The blanker |
|---|---|---|
| `frame`, `park` | where the world says so (`beam_needs_valves`) | ignored where `scan_ignores_blanker` |
| `4d`, `exposure` | where the world says so | stops it |
| `look`, `tem_camera`, `screen`, `tableau` | always | stops it |

No acquisition on the twin changes what the blanker reads.

**Limits.** What a microscope reads in an unusual state is often a guess here: the words for a bad vacuum, the text of a
dialog, the reason a flash fails. There is no reading of the high tension in the interface, so a tripped one shows only
as missing beam. Whether a scan from a blanked start is lit differs between instruments and settings, so it is a switch
of the world and not a rule. `tests/test_twin_beam_gate.py` holds the table.

### 3.38 Specimen worlds

The atomic samples of §3.13 are a few nanometres wide. Navigation, search and judgement need whole specimens: a grid
with its bars, films with folds and residue, lamellae with welds and broken windows. `packages/scene` (imported as
`autoacem_scene`) draws them from a seed, with a label for every object. It depends on NumPy and `autoacem_optics` only.

It has the signal (about a hundred materials, multiple scattering by Monte Carlo in tables, detectors, diffraction
contours), the geometry (area-averaged rasters, textures, the bending of a plate), the labels, and the worlds below.

**A scene in the twin** (`twin_scene.py`). `sample: scene_half_grid` puts a world on the twin's stage. The
config's `scene:` names the world and any of its parameters. Counts are each detector's share of the beam at the twin's
voltage, aperture and camera length, times the electrons of the dwell. `scene_instances()` lists what is in the field
with its boxes, and that is what a perception task is scored against. Nothing is drawn finer than 0.5 nm a pixel,
because these worlds have no atoms. A finer frame is the right place and size and no sharper.

**Lamellae from a FIB process** (`thinning_model: fib`). A lamella drawn from boxes is too regular. A real
one is irregular for one reason: the ion beam tapers what it mills and nothing is placed exactly. So the process is
drawn and the shape follows from it: the taper of the milled faces, the tilt that compensates it with its error, the
stopping error, the beam's tail that rounds corners, curtaining, redeposition, and the turn with which the lamella was
welded on. The thickness at depth `z` from where the beam entered is

`t(z) = t_start - 2 z tan(error)`

Where it reaches zero the window has broken through. Between window and post the unthinned end of the chunk remains,
with the weld over it. It is thick enough to scatter strongly and still transmits, so it can be the brightest thing in
HAADF.

**What AutoTEM does** sets the ranges. Tsurusawa et al. (Sci. Rep. 11, 21599, 2021) publish the recipe and its results:
30 kV thinning, 5 and 2 kV polishing, windows from about 80 nm down to 40 nm at the bottom edge, faces closing in by
about one degree, and 95 to 100 % of runs finished. With the default ranges about 4 % of the windows break through.

**The trial's lamella on that geometry** (`twin_scene_lamella.py`, `LamellaSpec.geometry: scene`). The
trial's lamella (§3.35, piece 2) can take its shape from one fixed draw of the process: walls along the ion beam, the
bottom edge worn back, the unthinned end at the post. Grey levels, textures, columns and bend stay the trial's. The
default is `drawn`. A whole rehearsal passes on both.

**Grids, films and particles.** `worlds.films_on_grid` has mesh and finder grids with holey, lacey or
continuous support, and graphene and TMD films with folds, scrolls, wrinkles, bubbles, tears and residue.
`worlds.particles_on_film` has particles of nine habits, aggregates, core-shell particles, nanosheets, salt and dust.
SiN chips are not included: a films world refuses the `window_grid` carrier.

**TEM on these worlds** is mass-thickness only: bars are black, films transmit, and a hole is a little brighter than the
film. A scene's crystals do not diffract in TEM.

**Damage at dose** (`twin_damage.py`). The dose account (§3.35, piece 6) says how many electrons fell where.

- *Knock-on* uses the McKinley-Feshbach cross-section averaged over the lattice's vibration. Graphene follows Meyer et
  al. (PRL 108, 196102, 2012) with a threshold of 21.14 eV. The sulfur of MoS2 follows the ionisation model of Speckmann
  et al. (arXiv:2302.10529).

| Beam energy | MoS2 sulfur | Graphene carbon |
|---|---|---|
| 55 to 80 kV | 10 to 7.7 barn | none at 80 kV |
| 100 kV | | 0.17 barn |
| 200 kV | 149 barn | 14.5 barn |
| 300 kV | 159 barn | 16 barn |

- *Beam-sensitive crystals* keep `exp(-D / D_c)` of their order at a published critical dose.
- Atoms that leave take their signal with them, and the truth gives each object its dose and its state.

**Where vacancies land** (`twin_vacancies.py`). In MoS2 they do not land at random. They gather into lines along the
zigzag directions (Komsa et al., PRB 88, 035301, 2013; Speckmann et al., arXiv:2411.03200), the lines move under the
beam, and pores open at their ends with molybdenum piled at the edge (Chen et al., ACS Nano 12, 7721, 2018). The model
reproduces the result by rule: a site in line with vacancies is likelier to go, a line may shift a row, a line six long
opens a pore. Cross-sections are from the literature. The gains and thresholds of these rules are the model's own.

**What 4D and iDPC see of the damage** (`twin_wave_damage.py`). The same vacancies, pores and piled atoms are written
into the atoms of the wave path, so HAADF, every segment, iDPC and every 4D pattern see one structure. The supercell is
a window onto an infinite grain: move away and the lattice is fresh, come back and the damage is there. A changed
structure needs a new S-matrix, which takes seconds at 80 kV and minutes at 300 kV.

**Which dose damages the wave path's atoms.** A probe at rest always does. Imaging does only where the world says so.
The same rule holds for every model of the twin:

#### One switch for imaging damage

`dose_from_imaging` decides, and every model of damage or growth reads it through one function (`twin_dose.damages`).

| Dose | Kinds | Damages |
|---|---|---|
| a probe at rest | `park`, `exposure` | always |
| imaging | `scan`, `4d`, `look`, `tem` | only with `dose_from_imaging: true` |

It is off by default for two reasons. Most tests and many studies need a specimen that does not change between frames.
And whether imaging costs something is part of the question a benchmark asks, so the world states it. The account books
every dose either way, and the truth shows a dose with an unchanged state.

Limits: a look with the fluorescent camera rests the probe on one spot and still counts as imaging. With the switch on,
the sputter stand-in of §3.12 also runs, and its rate is far too fast for a study of knock-on: raise `sputter_dwell_s`
there.

**Not modelled in this section:** etching, healing and heating; molybdenum's own knock-on; other TMDs, which have no
fitted thresholds; and damage inside a single frame on the analytic path.

### 3.39 Where a session begins, and which twin it was

**Starts** (`twin_start.py`). A microscope is never found as a simulator starts it. `twin_start.draw(seed, twin)` draws
the state that the last user left, and `begin_from(start)` lays it down through the twin's own setters, so every bound
still holds. It is allowed only before the session has spent time or written anything.

Drawn: the stage (at the origin, left flat on a specimen, or left tilted on a zone), TEM or STEM, magnification, spot
and C2, the STEM focus (0 to 382 nm), the corrector's state after its alignment was loaded, the gun, the probe current,
and the HAADF's insertion, gain and offset. Always the same: valves closed, screen in, vacuum ready. Not drawn: the
voltage and the holder, which are doors (§3.37). `start_state()` is the truth. A trial has to pass from any of these
starts and not from one fixed state.

**Fingerprints** (`twin_release.py`). A score earned on the twin can be compared only with scores from the same twin in
the same world.

- `twin_fingerprint()` is a SHA-256 over the twin's own modules and the whole of the optics and scene packages with
  their tables. A test fails if the twin imports a module that is not covered.
- `world_fingerprint(backend)` covers the resolved config, with files counted by their content. Cache folders and
  `time_scale` are left out.
- `provenance()` gives both with the seed, the start and the versions of Python and NumPy.

`autoacem twin freeze NAME CONFIG...` writes a release, and `autoacem twin check RELEASE CONFIG...` fails unless the
running twin and worlds are that release's. A release holds hashes and no code. The code is the commit it was frozen at.

**Held-out seeds.** An agent can read this repository, so a seed that it will be scored on must not be in it.
`held_out_seed` derives one from a salt kept outside, and a release records only the salt's hash. Held-out seeds start
at 2^31 and every seed in the repository lies below.

### 3.40 Crystals from structure files

The trial's crystal is SrTiO3 down [001]. The same physics serves any crystal down any zone.

**Any cell, any zone** (`wave/bloch.py`). A `Cell` carries its three vectors. `zone_frame` turns it so that the zone is
along the beam. Sites may be partly occupied. The result for the same crystal on two different cells agrees to one part
in 10^9.

**Symmetry is found and not assumed** (`wave/symmetry.py`). A table on a square grid can use the eight operations of a
square. An operation counts when it leaves the Bloch waves unchanged at random directions, to 1e-6. Silicon down [110]
keeps a half turn and two mirrors. Wurtzite down [11-20] keeps one mirror, because its polarity is real.

**Structure files** (`wave/cif.py`). The reader takes the cell, the symmetry operations, and each atom's place,
occupancy and thermal motion. Coordinates such as 0.333333 are read as the fraction they mean, since a rounded third
breaks a six-fold axis. Seven crystals ship in `data/crystals/` with their sources in the files: SrTiO3, Si, GaN, AlN,
4H-SiC, Al2O3 and MgO. Except for SrTiO3 and Si their thermal factors are assumed.

**Tables on demand** (`wave/tables.py`). A table is named by crystal, zone, voltage and a hash of how it is computed. It
is computed when first asked for and kept in a cache folder. That takes from a minute for the columns to half an hour
for the Kikuchi pattern on four cores, so compute it ahead:
`python -m autoacem_optics.wave.tables all --crystal Si --zone 1 1 0`.

**In the twin.** `LamellaSpec` names its tables as a crystal and a zone (`Si [110]`, or a path to a CIF and a zone). The
HAADF level follows the crystal by `Z^1.7`, and the mass-thickness by its density. With the model `crystal_from_seed`
the twin draws crystal, zone, turn and miscut from its seed (`twin_crystals.py`). `crystal_truth()` says what was drawn.
This one model is off by default, because it decides which world it is and adds no physics.

**Limits.** The trial's judge passes a square lattice only. On silicon down [110] and on GaN a rehearsal runs through
every step and reads the right spacings, and then fails that last rule. The thickness, the texture and the cap remain
those of the SrTiO3 lamella. Only the zero-order Laue zone contributes to the columns.

### 3.41 The twin's facts and models

Two small registries keep numbers and choices out of the code.

**Facts** (`twin_facts.py`) are numbers that describe a microscope: counts per electron, currents by spot, times of
actions. Each has a value, a unit and a source. `facts` in the config names a preset, and `facts_overrides` changes
single ones for a world that differs. An unknown name, a value of another kind and a value that is not finite are
refused when the twin is built, with the nearest names that exist.

**Models** (`twin_models.py`) say which physics a world runs: `detector_levels`, `saed_crystals`, `action_time`,
`keyed_noise`, `illumination_current`, `illumination_alpha`, `cold_feg`, `spot_aberrations`, `flucam_diffraction_scale`
and `crystal_from_seed`. New physics is on by default. A test that needs a world as it was pins a model off by name.

A fact says what a microscope does, and a model says whether this world does it. Both are covered by the fingerprints of
§3.39. `twin.facts.truth()` and `twin.models.truth()` list them.

To describe another microscope, add a preset with its own sources. The preset that ships is an estimate for a cold-FEG,
probe-corrected 300 kV STEM.

### 3.42 What an observation says, and what only the twin knows

**The rule.** A frame's metadata carries what a microscope writes in its own metadata, or what the operator set.
Everything else the twin knows is kept aside. A twin that tells its operator the true aberrations in every frame trains
people and agents on an answer sheet.

**One door to the truth.** `TwinMicroscope.frame_truth(frame)` returns what the twin knew when it drew that frame. A
scorer calls it and an operator never does. Over HTTP every such route is under `/api/twin/truth/`, so one prefix can be
blocked.

- *Controls read what was set.* `get_control_value("C1")` is the objective's setting and not the defocus at the
  specimen. `probe_truth()`, `corrector_state()` and `weather_state()` are the truth.
- *Moved to the truth:* detector levels, the specimen's description, true tilts and camera lengths, true scan positions
  with drift, the crystal's orientation, and whether the beam reached the specimen.
- *A restore writes settings back* and nothing it read from the corrector. Otherwise a restore would add the corrector's
  state to the stigmator.
- *Writes have an author.* `acting_as(name)` marks a write that the operator did not make.

Limits: some geometry stays in the metadata because reductions need it and no calibration source exists yet: the angular
pixel of a diffraction pattern, the segments' angles, and the probe current. On the twin these equal their nominal
values, so they give nothing away today. A world that draws an error on one of them has to move it first.

### 3.43 Every action costs time

Drift, decay and dose rates are fair only if each action takes the time it takes on a microscope. The model
`action_time` (`twin_actions.py`, on by default) charges the twin's clock. The defaults are facts of the preset
(`time.*`):

| Action | Time |
|---|---|
| a stage command that moves nothing | 0.83 s |
| a lateral move | 1.75 s for 0.5 µm, 2.8 s for 10 µm, 5.3 s for 100 µm, 10.5 s for 650 µm |
| a Z move | 0.7 s |
| an alpha or beta tilt | 4.4 s or 6.9 s |
| a detector in or out | 3.6 to 8.8 s |
| a change of the gun and lens registers | 48 to 95 s |
| loading an alignment | 66 s |
| a flash of the gun | 84.5 s |

- Axes that move together cost as much as the slowest.
- A restore is a move and costs what a move costs. An axis that is stuck stays where it is.
- Time stamps on frames are the session's start plus the twin's time, so a drift rate read from two frames is right at
  any `time_scale`.
- `timing_overheads()` tells an estimate what the clock will charge.

Limits: an action without a recorded time costs nothing, such as a change of spot, aperture or screen. A tilt costs the
same at any angle. One consequence is a finding about `measure_drift`: a correction by the stage takes seconds, and the
specimen drifts on meanwhile. The recipe does not lead its correction by that time yet.

### 3.44 Each kind of draw has its own random stream

With one random stream, one more frame changes the noise of every later frame. Two runs of the same world then cannot be
compared. The model `keyed_noise` (on by default) gives each kind of draw its own stream,
`default_rng([seed, crc32(kind), n])`, where `n` counts the draws of that kind.

Kinds are, for example, `stem/<detector>`, `scan_noise/stem`, `exposure/<camera>`, `4d/<camera>`, `tem/<camera>`,
`panel` and `look`. An extra look or one more detector no longer changes the next HAADF frame. An extra HAADF frame
still moves the HAADF frames after it. The weather, the vacancies, the crystals and the starts have keyed streams of
their own.

With the model off there is one shared stream, which is what the golden frames were made with.

### 3.45 The current and the angle follow the condenser

**Current** (model `illumination_current`, `twin_illumination.py`). Spot, gun lens and C2 aperture set the probe
current. The twin reads it from a table of spot against gun lens (`beam.current_pa`), interpolated in the logarithm, and
scales it with the area of the C2 aperture. One step of the gun lens is about 37 %. The current is relative to the state
a world starts in, where the declared `probe_current_a` holds, so a world that nobody retunes is unchanged.

Everything that counts electrons follows: frames, the dose account, parks, looks, tableaux, 4D scans, contamination and
the screen's reading. `gun_lens` is a named control (§3.4). Setting a register sets its spot, gun lens and C2.

**Semi-angle** (model `illumination_alpha`). The probe's semi-angle is proportional to the diameter of the C2 aperture:
30 mrad with 70 µm gives 21.4 mrad with 50 µm. The probe, the wave path, the disc on the camera and every record of the
angle follow.

**Limits.** The atomic columns of a lamella keep the table of their own semi-angle, because a new one takes minutes. The
size of the source does not yet follow the current. Nothing moves when a lens changes, except as §3.48 says.

### 3.46 A cold field emitter falls after a flash

The current of a cold field-emission gun falls over hours, and a flash restores it. The model `cold_feg`
(`twin_emission.py`, on by default) has both.

- The beam current falls as `I0 exp(-(t/T)^2)`: steady at first, then faster. `T` is about a day.
- The emission falls as `E0 exp(-t/tau)`, about a tenth an hour. A flash is advised when it is low.
- `I0` and `E0` are drawn at each flash, `T` and `tau` once per world, from streams of their own. A world starts a few
  hours after a flash.
- Probe current, TEM beam and counts follow. `gun_reading()` is the truth. An operator reads the gun's panel.
- A flash takes its time (§3.43) and changes the current of every later frame. So a count measured before a flash does
  not calibrate a frame after it.

`twin_weather.still` holds the gun still too.

Limits: the constants are first estimates. Flicker and steps of the current are not modelled, and neither is the higher
noise in the hour after a flash.

### 3.47 A tableau's noise follows the current

The noise of an aberration measurement is counting noise, so it falls with the square root of the dose. `probetune`'s
profile gives the noise of each term at one current (`tableau.noise_current_pa`). At another current the twin scales it
by `sqrt(reference / current)`.

This rewards a good habit: tune at a strong gun lens, where a tableau is cleaner, and then weaken it for imaging. The
gun lens changes the current and hardly the probe. A change of spot would move the probe (§3.48).

Limits: the noise does not depend yet on the specimen, the focus or the drift during the tableau.

### 3.48 A change of spot moves the probe

Changing the spot re-excites the condenser, and focus and astigmatism move with it. The model `spot_aberrations`
(`twin_spot.py`, on by default) adds a C1 and an A1 for each spot, measured from the spot the world declares
(`tem.spot_size_index`).

- C1 moves by 1.7 to 3.9 nm a step. The slope is drawn once per world.
- A1 is a stand-in: a draw for each spot within a disc of 2 nm.
- Returning to a spot returns its probe exactly.
- The gun lens moves nothing in the probe.

So a change of spot costs a refocus and a new A1 on the twin, and a change of gun lens costs only current.

Limits: no hysteresis, no shift of the beam, and no change of B2 or higher orders. Spots far from the declared one are
extrapolated.

### 3.49 The camera length on the lamella

The camera length changes two things in STEM, and the twin follows both (`twin_kikuchi.py`).

- **The look.** The disc's radius and the distance of the pole scale with the camera length, and the intensity with its
  inverse square. The shadow of an inserted annular detector stays where it is, so a shorter camera length brings more
  of the Kikuchi star inside its hole.
- **The annulus.** An annular detector collects other angles. `annulus_factor` is the crystal's diffuse scattering over
  the new annulus divided by that over the old, plus the part of the bright-field disc that the annulus reaches.

At the config's own camera length every frame is unchanged. `tests/test_twin_camera_length_look.py` holds these rules.

Limits: the factor is one number for a frame, computed for a typical window. The cap and the rim are not followed
separately. No measurement at a second camera length has been compared with it.

## 4. Architecture

```
  Operators          Programs            Agents
  Qt console         Python API          CLI, typed tools
      |                  |                   |
      +------------------+-------------------+
                         |
  Service layer          v
    recipes and plans -> plan driver: bounds, restore, stop, provenance
    one run at a time    |
    session stores       |        compute plane (§3.20)
    observation bank     |        holds no instrument
                         |
  Instrument layer       v
    Microscope, one abstract class
      AutoScript adapter | digital twin | hybrid of the two
                         |
  Hardware               v
    column, stage, detectors, corrector gateway
```

**Layers point one way.** The instrument layer knows nothing of recipes. `analysis/` is pure: arrays in, numbers out,
with no instrument and no config. `config.py` imports neither the analysis nor the twin. Where a layer needs one number
of a layer above it, the number is written again, and a test holds the two copies together.

**Technology.** Python 3.11 or later, pydantic for config and parameters, NumPy and HDF5 for data, PySide6 with
pyqtgraph for the console, FastAPI for the service, `uv` for environments, `pytest` and `ruff` for checks.

**One process.** The console, the service and the driver share a process with the adapter. Crossing a process boundary
on every read costs more than it gives when one program owns the instrument. Separate processes are kept for what is
separate by nature: the vendor's server, a cluster, a terminal.

### 4.0 Standing rules

**Performance and resources.**
- *Push, do not poll.* Live progress is sent to the client as server-sent events. Acquired frames never change, so they
  carry immutable cache headers. Thumbnails are made by the server.
- *A budget for round trips.* A vendor call crosses the network. The adapter is the only writer, so it remembers what it
  wrote and does not read it again for every frame. Values are read in bulk once per recipe, not once per tile.
- *Everything in memory is bounded.* Event windows, run history, the frame cache and the log on screen all have a cap.
  History belongs on disk. A view that has not changed is not rebuilt.
- *Exposure to the network.* The service has no authentication. Binding it to an address other than loopback prints a
  warning. Some routes take a path on the server from the request, such as loading a structure file into the twin. Do
  not make the service reachable by others until there is authentication in front of it.

**Control of the instrument.**
- *One owner.* The run scheduler in `service.py` admits one run at a time, and every other writer in the process asks it
  first. Beyond the process there is no lock. Another program can use the scan generator, so do not run its live view
  during a recipe. The adapter's memory of the state is only right while nobody else writes.
- *Do not block the vendor's queue.* A long synchronous call holds up every other client, the operator included. The
  interface is synchronous by contract, which keeps the twin and the column alike, so long work is split into steps.
  Calls that can be started and polled are planned for all backends together.
- *A human can take over.* A stop works at every step. Pausing a run, handing over the instrument and resuming from a
  fresh snapshot is planned and not built.
- *`Compute` is an escape hatch and must stay a reviewed one.* It runs any callable, so a plan's author could reach
  around the driver. That is accepted for plans reviewed in this repository. It has to be locked to a registry of pure
  functions before an agent can submit plans.

**The manual dock is a control plane.** It writes to the instrument directly, without a plan, so it has rules of its
own:
- (a) The range of a control is a real limit of the instrument, or marked as provisional. It is never a round number
  that seemed large enough.
- (b) A control that acts on change cannot be changed by an input that was not aimed at it. The mouse wheel needs focus
  first.
- (c) An optional reading never decides whether the window opens.
- (d) A limit that is too tight is a hazard as well. If the real value lies outside the control's range, the control is
  disabled and does not show a clamped value that the next click would write.
- (e) A guard that refuses leaves a way through. It makes the costly path a choice with an explanation, not an
  impossibility.
- (f) A typed value is sent on Enter or when the field is left, and a field with a value that is not yet sent says so.

### 4.1 Deployment

AutoACEM runs on a computer that can reach the microscope's AutoScript server, or on any computer when it uses the twin.

```
  AutoACEM's computer                       microscope's network
  +-------------------------------+         +-------------------------------+
  | console, service, recipes     |  TCP    | AutoScript server -> column   |
  | AutoScript adapter            | ------> | corrector gateway (optional)  |
  | session folders               |         |                               |
  +-------------------------------+         +-------------------------------+
            |  SSH (optional)
            v
       GPU cluster
```

1. Use the vendor's remote scripting setup. Nothing of AutoACEM is installed on the microscope's own computer.
2. Addresses live in `configs/local/`. Whether the two computers can reach each other on the required port is the first
   thing to check. `autoacem doctor` reports it.
3. The whole stack runs on Windows, since most microscope software does, and on Linux and macOS for development.
4. Be a good neighbour. Such a computer often runs other acquisition software too, so AutoACEM does not compete for CPU
   and disk during an acquisition. Frames are written uncompressed for that reason.

## 5. Status and roadmap

**Works on the twin and is covered by tests:** the plan protocol and recipes, the console, sessions, survey and flank
inspection, patterning, the wave path with segments, iDPC and 4D-STEM, drift measurement and tracking, the TEM commands,
the scene worlds, the four standalone tools and a whole trial from a fresh start to a judged image.

**Needs a site's own commissioning before use on hardware:** every path to an instrument. Actions that can move or
expose something are off by default (`beam_control`, `piezo_jog`, `tem_controls`, the corrector's policy). Limits,
rotations between stage, scan and camera, and detector levels have to be measured at each site.

**Planned, in no fixed order:**

- pausing a run and resuming it (§4.0);
- the recipes as typed tools for agents, with an allowlist (§1, item 4);
- submitting a reconstruction from inside a plan (§3.20);
- a judge that takes the lattice it should see from the crystal (§3.40);
- on the twin: phase contrast in TEM images, diffraction of scene crystals, and a source size that follows the current.

## 6. References

Software:
- asyncroscopy, https://github.com/pycroscopy/asyncroscopy
- abTEM, https://github.com/abTEM/abTEM, the reference for the validation tests
- PtyRAD, https://github.com/chiahao3/ptyrad, used by the compute plane for ptychography

Imaging physics:
- E. J. Kirkland, *Advanced Computing in Electron Microscopy*, Springer.
- I. Lobato and D. Van Dyck, Acta Cryst. A70, 636 (2014): scattering factors.
- C. Ophus, Adv. Struct. Chem. Imaging 3, 13 (2017): the PRISM algorithm.
- D. M. Bird and Q. A. King, Acta Cryst. A46, 202 (1990): absorptive form factors.
- S. Uhlemann and M. Haider, Ultramicroscopy 72, 109 (1998): notation of the aberrations.
- F. Zemlin et al., Ultramicroscopy 3, 49 (1978): the tableau of tilted beams.
- I. Lazić, E. G. T. Bosch and S. Lazar, Ultramicroscopy 160, 265 (2016): iDPC.
- T. Malis, S. C. Cheng and R. F. Egerton, J. Electron Microsc. Tech. 8, 193 (1988): thickness by the log-ratio rule.
- R. F. Egerton, *Electron Energy-Loss Spectroscopy in the Electron Microscope*, Springer (2011).

Structures of the sample library:
- B. Schutte, J. L. de Boer and F. Jellinek, J. Solid State Chem. 70, 207 (1987).
- K. D. Bronsema, J. L. de Boer and F. Jellinek, Z. Anorg. Allg. Chem. 540, 15 (1986).
- J. A. Wilson and A. D. Yoffe, Adv. Phys. 18, 193 (1969).

Specimens and damage:
- H. Tsurusawa et al., Sci. Rep. 11, 21599 (2021): automated lamella preparation.
- J. C. Meyer et al., Phys. Rev. Lett. 108, 196102 (2012): knock-on in graphene.
- C. Speckmann et al., arXiv:2302.10529 and arXiv:2411.03200: knock-on and vacancies in MoS2.
- H.-P. Komsa et al., Phys. Rev. B 88, 035301 (2013): vacancy lines in MoS2.
- Chen et al., ACS Nano 12, 7721 (2018): pores at the ends of vacancy lines.
