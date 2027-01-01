# Tool card: stemnav

For an agent about to move the stage with this, or a person checking on one. The numbers are from one Spectra Ultra at
300 kV, STEM, HAADF, on one lamella with a Pt cap, and were read offline from recorded frames. It has run on that column
only. **On any other, its first run is a watched one:** a person at the column, ready to take over. Measure your own
numbers first (`README.md`, "On another column").

## What it does

It brings a point you picked on a reference frame to the centre of the field, by stage moves. Every move is checked:
a frame is taken after it and registered against the reference, so the tool knows where the point is now and does
not have to believe the map or the stage's read-back. A move that went the wrong way ends the run after that one
move.

| Command | What it does | Frames | Stage |
|---|---|---|---|
| `status` | Reads the column, the policy, the stop file and the stage map in use, and whether that map holds now | 0 | no |
| `frame --fov-nm F` | Sets the field, takes one frame, writes the reference: `.npy`, `.json`, `.png` | 1 | no |
| `goto --ref R --px U V` or `--nm DX DY` | Brings that point of the reference to the field's centre | 1 + one a move | yes |
| `calibrate --fov-nm F [--step-um S]` | Measures the stage map: +S in x and back, +S in y and back, each framed | 5 | yes |
| `report [RECORD]` | What a run's record says, the newest by default | 0 | no |

Every command names its backend (`--backend sim` or `--backend column`); nothing defaults to a column. With `--json`
each prints one JSON object. Exit 0 means it did what it set out to; 2 means refused, stopped or failed.

```console
stemnav frame --backend column --policy local.toml --fov-nm 5560 --json
#   look at the .png it names, pixel for pixel, and pick a point
stemnav goto  --backend column --policy local.toml --ref <.npy> --px 812 240 --json
```

## Pixels and offsets: one convention

AutoACEM's frames, which are AutoScript's with the rows flipped (`scan_flip_y`), as zonewalk's are. `--px U V` counts
from the top left of the reference, U to the right along the columns and V down the rows: pixel (U, V) of the
reference's `.png` is pixel (U, V) of its `.npy`. The field's centre is ((w-1)/2, (h-1)/2), 511.5 on a 1024 px frame,
as AutoACEM's `tem centre-on` takes it. `--nm DX DY` is from that centre, DX to the right and DY **down** the picture.
A frame read straight from AutoScript is upside down to this, and the map would be a mirror image: `calibrate` and
`goto` refuse a mirrored map (its determinant has the other sign).

## A goto, step by step

1. Refusals, before any frame or move: the policy, the stop file, STEM mode, vacuum Ready, column valves open, the
   blanker readable, the scan rotation readable, alpha within +-35 deg and beta within what the column's `get_axis_limits` reads, the stage's travel known. The reference:
   taken by `stemnav frame`, with structure, and **not stale**: a reference is refused once alpha or beta moved more
   than 0.05 deg, the scan rotation more than 0.05 deg, or the field more than 1 % since it was taken, because its
   pixels no longer point where they did. A stage moved since is fine, as long as the reference is still in view. The
   target: within 0.4 of the field from the reference's centre, so that the last frame still shares a good part of
   the reference. The map: one that holds at this scan rotation and field (below).
2. The preload: x and y -1 um and back, so the stage's play is taken up the same way before anything is measured.
3. The first frame, registered against the reference: where the target is now.
4. Each round: the move the map gives, at most 5 um a leg, made in legs that end upward (`d - 1 um`, then `+1 um`;
   no leg under 0.3 um); settle 2 s; a frame; register. The run stops at once if the picture moved more than 60 deg
   from where the map said it would, or the target ended further off than 1.25 x + 50 nm, or the frame does not
   register (quality under 8, or two shifts fit almost as well), or it has no structure (vacuum, valves closed).
5. Done when the target is within 30 nm of the centre (5.5 px at 5.56 um), or failed after 6 moves.

The result says `rounds`, `residual_nm`, `total_move_um`, each move's predicted and seen shift, the map it used and
by how much it was turned, `last_frame` (the frame at the end, the confirmation), and `stands`: the stage, the tilt,
the field, whether the beam was closed and read back, and the focus note below.

## The stage map

Image nm per stage nm, rows picture x and y, columns stage x and y. The shipped one was fitted from three moves at
scan rotation -20 deg, alpha 1 deg, 5.56 um: a -3.0 um x move, a +1.5 um y move, and a 2.78 um frame taken -0.6, +1.1
um away, inside a 5.56 um one.

| | stage x | stage y |
|---|---|---|
| at scan rotation -20 deg (as measured) | (-0.890, +0.024) | (-0.046, -0.955) |
| turned to 0 | (-0.844, -0.282): left, a little up | (+0.284, -0.913): up, a little right |

The -3 um move reversed x and lost 0.39 um to the backlash (fitted, rms 7 nm; 200 to 400 nm is usual). Without that, x
reads 0.78. The columns are 88.8 deg apart. zonewalk's map points its columns within 3 deg of this one at 0.

**The scan rotation turns the map.** The scan rotation turns the raster and nothing else, so the map is turned with
it, by the angle between the rotation it was measured at and the one read now. The sense was measured with overviews
at -20 and at 0: the content turned +20 deg (x toward y, clockwise on the picture), read from the moves and,
independently, from the frames' spectra. Turned the other way, the map predicts one later move 2.1 um wrong. A profile
can set `rotate = false`; then any other rotation is refused until `calibrate` runs at it. After `calibrate`, its map
replaces the profile's on that backend (`stage_map.json` in the state folder; every calibration is also appended to
`stage_maps.jsonl`). A map is refused if it was measured at a field more than 4 times apart from this one.

`calibrate` makes a test move of a quarter of the field (1.39 um at 5.56 um; never under 1 um, which is not much
longer than the backlash; never over 0.4 of the field). Each column is read out and back, and the two must agree
within 20 %; the frame after a move back must land within 300 nm of the start; the map must be right-handed in these
frames, its columns 0.6 to 1.4 long and within 25 deg of square. Anything weak: no map is stored, and the one in use
stays.

## When it lies

- **The map at a tilt.** It was measured at alpha 1 deg. At alpha 6.9 and beta -6.4 deg it predicted a pure x move
  within 90 nm over 1.5 um, but a diagonal move after a reversal 400 nm off over 2.5 um. The frames correct that,
  usually in a second move. Calibrate at the tilt you work at when it costs a round every time.
- **Registration was checked on one specimen at one field.** The 5.56 um overviews of one lamella, edges of Pt,
  crystal and vacuum: right pairs read quality 52 to 171 and ambiguity 0.30 to 0.52. Smaller fields of the same
  lamella (1.39 um) are nearly featureless and would be refused. Navigate on fields of about 0.5 to 6 um that hold
  structure which does not repeat.
- **A change of the detector's gain between the reference and now** turns the edges into other edges (the Pt
  saturates). One such pair read 1.3 um wrong, with ambiguity 0.99, which the tool refuses; two others read right.
  Take a new reference after changing the gain or the contrast.
- **A lattice.** At high magnification a crystal lattice, or the moire it makes with the scan, registers at whole
  periods apart. A strong one is refused (two shifts fit about as well); a weak one beside real structure might not
  be caught. The edge map is smoothed at 5 nm on the specimen, which keeps a lattice out at the fields above.
- **The edge scale.** At 16 to 22 nm the long smooth edges of the saturated Pt took over, and the 2.78 um frame
  read 1.2 um wrong inside the 5.56 um one. The tool uses 5 nm (1 px of a 5.56 um, 1024 px frame).
- **The approach and the preload are a guess at your stage.** In the simulator they make every move land where it was
  sent. On a column they assume a backlash of 0.2 to 0.4 um, and the first watched run checks them
  (`[open] stage_approach_legs`).
- **Focus.** At a tilt a lateral move changes the specimen's height. `stands.height_change_up_to_nm` is
  |dy tan alpha| + |dx tan beta|: at 9 deg, about 160 nm per um of y. Its sign depends on the holder and is not
  known. Nothing here refocuses: check focus (stemfocus) before imaging at high magnification.
- **The field's calibration across magnifications** is not known; the map is used at fields 4 times apart. The
  closed loop absorbs a few percent; more costs rounds.
- **The scan rotation.** This tool never writes the scan rotation and never uses the microscope software's own
  move-to-pixel; it reads the rotation and turns its own map. The sense rests on one change of 20 deg.

## Before it

1. STEM mode, column valves open, vacuum Ready, HAADF inserted, the field showing structure.
2. A local policy file, kept out of version control (in AutoACEM `configs/local/stemnav.toml`):

   ```toml
   [policy]
   frames = "on"                 # `frame` takes frames
   moves = "on"                  # `goto` and `calibrate` move the stage
   host = "..."                  # the AutoScript address
   # stop_file = "..."           # a site's E-stop flag, as well as <state>/column/STOP
   # Each [open] item of the profile, answered in this file's comment:
   confirmed = ["stage_move_cap", "stage_approach_legs", "stage_first_run_watched"]
   [dose]
   # current_pa = ...            # the day's screen current, to book each frame's dose in the record
   ```

   `status` lists what is still open. Until each is confirmed, a command that moves the stage is refused.

## What it will not do

- Tilt, focus, change the gain, open valves, insert a detector, or write the scan rotation.
- Move with the beam open: it closes the beam and reads it back before every leg and after every frame (an AutoScript
  frame leaves the beam open).
- Move to a point it has not seen: a target must be inside the reference, away from its edge.
- Put anything back after a stop or a failure. `stands` says where the stage is.

## Stopping

Create the stop file (`status` prints its path) or press Ctrl-C. A stop file already there refuses every command;
the tool never removes one. One socket carries everything, so a stop during a frame takes effect when the frame ends
(about 2 s at 1024 px and 2 us), and **a stop during a stage move when the move ends: AutoScript cannot stop a stage
move.** Each leg is at most 5 um. If AutoScript stops answering, a run ends after 20 s (a stage move after 120 s)
saying THE BEAM MAY BE OPEN.

## What a run leaves

`<state>/column/runs/<date>/<command>_<time>.jsonl`: one event per line, the first holding the whole profile (without
the address), the last saying what stands. Beside it, `<run>_frames/` holds every frame as `.npy`: keep them, they are
how the first runs get judged. References go to `<state>/column/refs/<date>/` unless `--out` says otherwise. The
simulator keeps its files apart, under `<state>/sim/`, and keeps no frames.

## What the simulator cannot show

Its truth is the shipped map, so it cannot say whether that map is right. Its specimen is texture, blobs, a bright
band and an edge to vacuum; its stage is play (0.39 um), short moves landing at 40 %, and a drift. It has no real
scan, no distortion, no field calibration error, no gain change, no lattice beyond a test pattern, no height change in
its frames, and no real blanker, socket or stage settling. Only `tests/data`, cut from real frames, says anything
about the registration and the map.

## Changing it

The registration, the map and the rotation sense are pinned to real frames (`tests/test_stemnav_real.py`,
`tests/data`). A new calibration goes into the profile's `[map]` with its date and source, and the pin then changes on
purpose.
