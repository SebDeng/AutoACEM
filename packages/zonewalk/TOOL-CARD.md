# Tool card: zonewalk

For an agent about to get a crystal on zone with this, or a person checking on one. The numbers were measured on one
Spectra Ultra at 300 kV and 30 mrad, on bent STO lamellae. On another column, measure your own (`README.md`, "On
another column").

`look` and `tilt` have run on that column. **`walk` and `centre`, as this package runs them, have run on the simulator
only:** their methods were tried on the column by separate scripts first. On any other column, every first run is a
watched one: a person at the column, ready to take over. The pure parts are pinned to recorded frames and looks
(`tests/data`).

## What it does

| Command | What it does | Moves | Dose |
|---|---|---|---|
| `status` | What would be refused, and where things stand | nothing | none |
| `look` | Where is the zone from here: the pole's offset, or a star. Velox's SmartCam, or with `camera = "flucam"` the raw FluCam with HAADF out | the HAADF detector, out and back, for the FluCam | one parked look |
| `walk` | Walks the parked probe to the on-zone patch at fixed tilt, and leaves it blanked on a fresh place in it | the probe | about 20 to 30 parked looks on the simulator; about 60 on a column |
| `centre` | Brings the spot under the parked probe to the field's centre, and checks the zone came with it | the stage, in x and y | 2 to 7 frames, and one parked look 40 nm beside the spot |
| `tilt` | Tilts the stage until the Kikuchi pole sits on the disc, by raw FluCam looks with HAADF out; Z and the field found again after each step | the stage: tilt (3 deg a move; alpha to +-35 deg, beta as the column's `get_axis_limits` reads), Z (where the height is, within its travel), x and y; the probe; the HAADF detector | 2 to 6 FluCam looks on the simulator from up to 12 deg off, and 8 to 36 overview frames |
| `pole` | Reads a raw FluCam look kept in a file | nothing | none |

`tilt` comes first, when the zone is degrees away; on a bent crystal `walk` then finds the on-zone patch at fixed tilt,
and `centre` brings it to the field's centre. Each command is its own process. Every one but `pole` names
`--backend sim|column`. The dose commands also name `--current-pa` and `--budget`. `--json` prints exactly one
object. The exit status is 0 if it did what it set out to, and 2 if it was refused, stopped or failed.

## What has been shown, and what has not

**Shown on a column, by these methods:**

- Walking the parked probe to the on-zone patch at fixed tilt, from 57 mrad off to a star in 9 steps, about 0.8 um of
  travel. Then symmetry scans, and the stage brings the spot to the field's centre, to 16 to 30 nm.
- Tilting to a [001] star 9 deg off, read from raw FluCam looks with HAADF retracted. Test tilts of +1 deg moved the
  star (16, 38) px for alpha and (14, -7) px for beta, the latter short after a beta reversal. Two steps, with Z found
  again by overview scans after each, put the star near the disc.

**Not shown:**

- **`walk` and `centre` from this package on a column.** Scripts with the same method ran there.
- **A start with the pole off the screen.** Such a look reads no pole, and the tool refuses to guess.
- **A scanning look,** which would spread the dose. Every look here is a parked probe.

`look` tells you whether the pole is in sight. On a flat crystal, walking the probe does nothing, since there is no
bend to walk along: it runs out of reach or steps, and says so. That is when `tilt` is the tool.

## Before it

1. STEM, at the 5.56 um field, focused near enough to see Kikuchi bands. The tool refuses another field and does not
   set one.
2. Velox up with SmartCam live in panel B, High Contrast, at 140 mm, laid out as `[velox]` in the profile says, with
   the probe parked on the crystal. The camera is a screenshot of that window.
3. The probe current from the screen, for `--current-pa`. AutoScript cannot read it. The dose is only as good as this
   number.
4. A local policy file (`--policy local.toml`) turning on what is allowed and naming the host, with each item
   `status` lists under `open_limits` answered by a person and named in `confirmed`. The shipped policy is off.

For `tilt`, also: the main screen in (the tool reads it and does not move it), the HAADF detector in (each look takes
it out and puts it back), camera length 140 mm (the map's 41 px/deg is for it), and `tilts = "on"` with the `tilt_`
and `flucam_` items of `[open]` confirmed. Beta moves the height about 5 um a degree, and Z goes where the height is,
within the stage's travel.

```toml
[policy]
looks = "on"
parks = "on"
stage_moves = "off"        # on only for a watched first run
tilts = "off"              # on only for a watched first run
camera = "smartcam"        # "flucam": `look` reads the raw FluCam with HAADF out, as `tilt` does
host = "..."               # never in a shipped profile
screenshot_helper = "..."  # for smartcam: the folder holding the site's screenshot helper, mcp_http.py
stop_file = "..."          # optional: a site's E-stop flag
confirmed = ["smartcam_under_parked_disc", "..."]   # each answered by a person, with the answer in a comment
```

## The tilt to the zone

One look where the probe is parked. Then, until the pole is within 0.2 deg of the disc centre by the map: solve the
map for the tilt that puts the pole on the disc, cap it to 3 deg an axis, tilt alpha and then beta (never both at
once), find Z again after a beta step, bring the field back, and look again. The map is corrected after
every step from where the pole went (Broyden). Up to 30 steps.

- **The map** is the pole's motion, FluCam px, per degree of alpha and of beta. A run starts from the one stored for
  the place (`tilt_map.json`, fresh for 12 h and within 20 um), else from the profile's: the measured alpha column
  (16, 38) and the measured beta direction at alpha's length, (37, -18), because the measured (14, -7) came after a
  reversal and was cut short by backlash. So a run spends no looks on test tilts. A first step that lands further than
  0.6 of its move from the prediction has the map measured afresh by a +1 deg tilt of each axis.
- **Refused:** a zone the map puts past alpha +-35 deg, the holder's rating, or past what the column's
  `get_axis_limits` reads for beta; a step over 3 deg; Z past the stage's travel; a field that does not register; a
  map whose columns are not about 41 px/deg or are within 20 deg of each other.
- **Z after beta.** Five 5.56 um overview frames 1.5 um apart about the predicted height (a specimen x um from beta's
  axis rises by -x tan(beta), with the axis at stage x about 21 um), each approached from below (Z backlash 0.8 to 1
  um), the sharpest by a parabola; extended past an end up to ten times, 30 um. A scan runs when the height the beta
  steps since the last one predict reaches 0.25 um (`z_min_height_um`), so a lamella far from the axis is scanned
  after small steps and one near it is not. Sharpness is scored on the part of the specimen every frame of the scan
  holds (each frame registered to the first), so content moving in or out of the field does not count; when the field
  moved past a quarter of itself during a scan, whole frames are scored, and the record's `scored_on` says which. The
  scan's frames are kept, and its peak must beat its least by 1.25.
- **The field.** Each tilt moves it (beta about 0.85 um/deg in TEM). The stage brings it back within 500 nm of the
  frame taken before the first tilt, registered on the window's edges; the parked probe makes up the rest, to a
  pixel, so that every look lands on the same place and no two on the same spot (10 nm apart).
- **On the simulator** (`test_zw_tilt_on_sim.py`): from 9 to 12 deg off, 2 to 6 looks, 8 to 36 frames, 2 to 5 sim
  minutes; a start that needs 7.4 deg of beta moves Z more than 30 um and arrives. The simulator's star moves through a known
  map, so this says the logic holds, not what a column will do.

## The FluCam look, and how short it can be

A look: the probe parked, HAADF retracted and read back, the beam opened, `acquire_camera_image("Flucam", 1024,
exposure)`, the beam closed, HAADF inserted and read back, all on one AutoScript connection. The beam is open for
the exposure and the camera call's own overhead, several seconds in all, measured and booked each time
(`look_open_s_each` in the record).

The default exposure is 1 s (`--exposure-s` sets another, up to 2 s). **Do not shorten it much.** The camera clips low
counts to nothing, so the counts fall much faster than the exposure: at about 90 pA a 1 s look lights every pixel, and a
0.25 s look leaves most of them at zero. Such a look can read a false pole on vacuum and miss the star on crystal. A
look whose median is zero is refused as too dim.

A 1 s look thinned in software does not show this: thinned, it reads the same pole down to about 0.1 s. That says the
reader stands shot noise, not that a real 0.1 s look would do.

The cost: at 74 pA, 1 s of exposure and several seconds of overhead put some 10^7 e/A^2 on the look's 2 nm spot.

## When the pole reader lies

`pole.py` finds the disc as the largest circle inside its saturation, masks it, takes out what depends only on the
distance from it and then a 25 px mean (the smooth halo), finds straight bright bands by a Radon transform, and puts
the pole where the most band strength crosses. It reports the pole, the bands that meet there, their residual, and a
four-fold score about the disc and about the pole.

- **It can disagree with the eye, and overlays side with it.** Two looks that the eye called centred read the pole 28
  and 38 px off the disc's centre (0.7 and 0.9 deg). Lines drawn through the reported pole along the four main bands
  sit on them; the same lines through the disc centre do not. So "centred by eye" on a log stretch is good to about a
  third of the disc's radius.
- **A net of HOLZ lines around the disc** can outvote the wide bands on a thin crystal. A clear star 11.7 deg off read
  no pole at masks of 1.4, 2 and 2.5 disc radii, and read it at 3. So each mask of `INNER_RADII` is tried in turn; the
  record's `inner_radii` says which read it. Near a zone only the narrow masks work. Read such a pole by eye the first
  time on a new specimen.
- **HAADF in:** no bands, and it says so. A look with the detector reading out but in is caught the same way.
- **The halo and the disc's rim.** What is left of the steep fall-off beside the disc can draw the pole onto the
  mask's edge. The radial profile goes first, and the mask's edge is feathered, to prevent that. Look at a reading
  whose pole sits at about 1.4 disc radii with suspicion.
- **A pole off the screen** reads no pole, or a poor one: bands near parallel meet anywhere along them. The search
  goes 1.5 frames out; past that it does not guess.
- **Thick or bent crystal.** Bands blur and curve: fewer meet, and the pole wanders with the place under the probe
  (about 1 deg per um on one lamella). The tilt keeps its looks on one place for that reason.
- **Other zones.** Bands of another zone meet at their own pole. The reader takes the point most band strength
  crosses. Near two zones of similar strength it can choose either, and the four-fold score about the pole says
  whether it is the four-fold one.
- **The disc is not a ruler.** Its saturated radius grows with brightness (84 to 109 px), and the inscribed circle
  is 82 to 85 px except on the zone. Disc radii in the record are a scale, not 30 mrad. Degrees come from the
  profile's 41 px/deg, at 140 mm only.
- **The four-fold score about the disc is near zero unless the pole is within a band's width of it,** about 10 px.
  It is a confirmation of arrival, not a distance.
- **Short exposures:** see above. A dim look loses a far pole first.
- **The simulator's star is drawn lines:** the reader reads it to 2 px, which says nothing about a real crystal.

## The dose: read this before setting a budget

A parked look puts the whole current on one spot: 74 pA for 4 s over 2 nm is **5.9 x 10^6 e/A^2. A parked look spends
its spot.** On STO it leaves a dark dot about 2 nm across.

- `--budget` is the e/A^2 that may land on any one place. It has no default. A budget under one look is refused
  before any dose, with the arithmetic, so a budget of 3000 refuses every look at 74 pA. That is correct.
- **This tool is not for beam-sensitive material as it stands.** Even at 1 pA a parked look is 8 x 10^4 e/A^2 on its
  spot. A spread probe or a scanning look would spread the dose, and neither is here.
- The arithmetic: 74 pA x 1 s over (100 nm)^2 = about 460 e/A^2. (100 nm)^2 is 10^6 A^2. A frame at 5.56 um is about
  0.15 e/A^2 over the whole field.
- The ledger (`dose.jsonl`) outlives a run. A second look at a place counts the first. If a run starts with the stage
  more than 0.5 um or the tilt 0.05 deg from where the ledger last saw it, the old dose is taken to be elsewhere and
  the record says so. It cannot know a new specimen at the same stage reading, or a place reached by another tool. Booked
  times are measured; the current is your word.
- `walk` leaves the probe on the middle of four on-zone looks, off every burn, not on the best look.
  `left.nearest_look_nm` says how far the nearest burn is. After `centre`, compare it with half your field's diagonal
  plus the residual. A 10 nm field centred on the best look itself has the burn at its centre.

## When it lies

- **Four-fold symmetry is all it knows of "on zone".** It says so for a [001] pattern of a cubic crystal. On a
  [110] or a hexagonal zone it never says on zone, and it can walk to a false fan first. It has read one material.
- **A plain disc is four-fold too.** A band-less disc reads four-fold 0.9, so `bands_min` guards against it. That
  threshold rests on crystal frames alone: no vacuum frame was kept. Vacuum has been inferred, not read. Until a
  vacuum frame is read, a walk near a window's edge could call vacuum the zone. It is in `open_limits`.
- **A pole at the centre is not the zone.** A frame can read a pole 1.5 mrad from the centre at four-fold 0.33.
  So the walk arrives only by the four-fold score, and a small pole only ends its steps.
- **The pole's distance is loose while it is far off;** only its direction is sharp. Repeated parks read within 1
  mrad, which is not its accuracy: a walk can go from 45 back up to 54 mrad on the way in.
- **False fans.** Bands of other zones can pass for a fan. Far from any zone it may walk some way and end in "no star".
- **Four-fold below 0.7 may still be the zone.** One spot on the zone read 0.69, and the best of one grid 0.66. Such a
  run ends "no star", with the probe on the best look, and you read the record.
- **The check look can be wrong either way.** After centring it reads a place 40 nm beside the spot, against 0.45.
  On a good spot, 0.49 to 0.75 were read at 40 nm. Off the patch at most 0.41. That is little margin. It is what catches a
  mirror-image error; a failure there leaves stage and probe in place and reports the residual.
- **The bend map in the result is a report, not an aim.** On the real readings, its zero missed the patch by 600 nm after
  4 readings and 144 nm after 11, and its gradients were 21 deg/um early on and 6.4 and 2.0 at the end, or 4.1 and 2.2
  without the test moves. The map is not linear, and the 278 nm park test gave 6.2 and 9.8 deg/um. Do not plan
  on "one look and the map": those readings do not support it.
- **Registration quality can pass on a wrong peak.** A copy of a real 2.5 um jump, binned by 4, read 13, over the
  threshold of 8, at the wrong shift. The full frames read 40. Do not lower the frames' size in a profile.
- **It trusts the park.** A click in Velox moves the probe, and Velox puts its own value back on its next park.
  `centre` centres what is parked *now*; compare `state_at_start.park` in the record with where `walk` left it.
- **Drift is not tracked.** About 2 nm/min when settled, 25 nm/min just after moves. The patch moves with it, and the
  tool's positions do not. Take the time between `walk` and `centre` as a cost.
- **Each number is one column's.** The stage map has backlash in it. Its columns are 0.58 and 0.88, not 1, so the
  first long move overshoots by half or more, and the frames correct that.
- **The simulator's looks are drawn lines.** Its docstring says what it cannot show. It walks about 15 times in 16, which
  says the logic holds, not what a column will do.

## Stopping

- **Stop:** create the stop file `status` names, or press Ctrl-C. The beam blanks at once and nothing more goes out,
  not even a park. A running AutoScript call finishes first, because there is one socket. So the blank can wait for
  the frame in progress, about 1 s. It has not been timed on a column.
- **The HAADF detector goes back in after a stop.** It is a restore, like the blank, and the only thing sent after
  one. A detector that does not read back in ends the run with `THE HAADF DETECTOR MAY BE OUT`: put it in by hand
  before any frame.
- **A stage move or a tilt cannot be stopped.** It finishes, and the record's end says where the stage is.
- **A killed process** leaves the beam as it was, and no end on the record. Check the blanker yourself. The writer lock
  releases by itself.
- A blanker that does not close ends the run with `THE BEAM MAY BE OPEN`. Then use the microscope's own controls.

## What a run leaves

`<state>/<backend>/runs/<date>/<command>_<time>.jsonl`: one event per line, the first holding the whole profile and
the run's settings, the last holding `status`, `reason`, `dose` and `left`: where the stage and the probe were left,
read back, and for a FluCam run whether HAADF reads in. `dose` counts the looks, each look's open seconds and their
dose on their spots. A tilt run also leaves `path` (each look's reading), `tilts` (sent and read), `steps` (the pole's
move against the map's prediction), `z_scans` and `map`, and stores the map in `<state>/<backend>/tilt_map.json`.
Each look's and frame's pixels sit beside it in `<run>_frames/`: `zonewalk pole <file>` reads a kept look again. A
run refused before it began has no record: the refusal is in the JSON it printed. Default `<state>` is `~/.zonewalk`.

## What it will not do

Tilt alpha past +-35 deg, or beta past what the column reads, or more than 3 deg a move, or both axes at once. Move Z
outside a `tilt` run, or past the stage's travel. Move the screen. Read the Ceta, ever: a STEM probe is far more than
it may take. Set the field, focus, or camera length. Touch the corrector. Find the region for you. Image. After `tilt`
the height is right to about a micrometre, for the next frame, not for imaging; after `centre`, the fresh field still
needs its focus: on the bend it moved 21 nm over 15 nm of specimen and 330 nm over 1.5 um.
