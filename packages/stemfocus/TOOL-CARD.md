# Tool card: stemfocus

For an agent about to bring a STEM probe to focus with this, or a person checking on one. The numbers are from
one 300 kV column with a 30 mrad probe, on the Pt cap of one FIB lamella. **How well the rulers read was measured
offline, on recorded frames, and not by closed-loop runs.** On a column it has not driven before, watch its first
run. `README.md` lists what another column has to measure.

## What it does

It brings the probe to near focus on amorphous or nanocrystalline material, which is what `probetune tune`
needs first. Three ring pairs and a sweep, 11 frames, about a minute:

| Step | Axis, field | Frames | From |
|---|---|---|---|
| coarse | Z, 40 kx | 2 | up to about 2 um off (one area only, below) |
| medium | Z, 120 kx | 2 | within about 0.7 um |
| fine | objective, 160 kx | 2 | within +-500 nm |
| sweep | objective, 160 kx, 30 nm steps | 5 | where the pair landed |

It ends with the objective at the sweep's peak, the field at 450 kx and the beam closed. A normal run is 166 e/A^2
at the centre of its fields.

```console
stemfocus focus --backend column --policy local.toml             # the height may be off
stemfocus focus --backend column --policy local.toml --from fine # Z has not moved, as after a reload: 7 frames
stemfocus status --backend column --policy local.toml            # reads only, takes no frame
stemfocus report --backend column                                # the newest run
```

With `--json` each prints one JSON object. Exit 0 means it did what it set out to; 2 means refused, stopped or
failed. `near_focus` is true only when a sweep found a peak with texture at it. Read `stands` for what is left.

## How well the rings read

The route is three pairs, and usually that is enough. On Z it is not always.

| What | Evidence | Result |
|---|---|---|
| Objective, tuned probe, within +-250 nm | 10 areas, 1 290 starts replayed on recorded frames | one pair: 3.2 nm median, 35 nm worst. Two pairs: 9.3 nm worst. **One pair and the sweep: 1.3 nm median, 8.5 nm worst** |
| Objective, right after a reload of the corrector, within +-500 nm | 4 sweeps, 204 starts, frames 8-25 nm apart | one pair lands on texture in 203 of 204: 9 nm median, 39 nm worst |
| Z at 120 kx, within +-0.7 um | 2 sweeps, both directions, 23 pairs | 0.04-0.13 um median, 0.17 um worst, except 0.54 um on a saturated Pt edge beside focus |
| Z at 120 kx, beyond 0.7 um | the same sweeps, 33 pairs | 0.07-0.16 um median, **up to 4 um wrong**: the far tie |
| Z at 40 kx, up to 2.3 um | one area, 43 pairs | 0.04-0.27 um median, 0.57 um worst. No frame in `tests/data` pins these |

So: on the objective, one pair. From within 0.7 um of Z, two pairs. From 2 um, three pairs on the one area measured,
and on another area a far pair can be wrong by microns. Then the tool falls back on a walk, up to 54 frames in all.

The Z numbers are single pairs read from sweeps going one way. The backlash and the stage's settling are in the
simulator only.

## When the rings cannot say

A pair that lands off the texture gets one more pair. When a Z pair's answer is on the end of its search or outside
the window, or the objective finds no texture or no peak, the height is called lost. The run then walks Z upward through its
window once, at 120 kx in 0.25 um steps, scoring sharpness, and stops two frames past a peak. A +-3.5 um window
reaches 2.3 um below where the run started and 3.5 um above. It ends with no claim if that finds nothing or the second
sweep fails, and a new run centres its window where this one left Z. Only a sweep's peak can make a run say near focus,
so a pair that lied costs frames, not a false claim.

## Before it

1. STEM mode, column valves open, vacuum Ready, HAADF inserted. It checks these and refuses, and it opens,
   inserts and changes nothing. A gun flash closes the valves, and every frame after that is detector noise.
2. Pt cap or another granular material in view. See "When it lies" on the 40 kx field.
3. A local policy file with what a shipped profile cannot state for your site:

   ```toml
   [policy]
   drive = "on"
   host = "..."                  # the AutoScript address
   z_window_m = ...              # how far from its start Z may go
   max_run_dose_e_per_a2 = ...   # one run's dose budget; `status` prints what the longest run takes
   # stop_file = "..."           # a site's E-stop flag, as well as <state>/column/STOP
   [dose]
   current_pa = ...              # today's screen current: it changes with the gun
   ```

## When it lies

- **The specimen's numbers are one lamella's.** The texture thresholds are the Pt cap's, at 2 us a pixel. On
  another material the far tie can come back with no sign of it, and the sweep is what catches it.
- **The far tie.** Far from focus two frames look alike, and "focus half way between them" fits as well as the
  truth. The texture prior breaks that tie only if the area's floor sits under the threshold. The floor varied from
  0.4 to 1.05 between areas at 120 kx. A far Z pair can therefore be wrong by microns while reading normally.
  Nothing in the pair says so, not even its margin (valid 1.02-1.22, featureless 1.00-1.09).
- **Coarse is the least checked.** Its numbers come from one area. It may simply cost a walk.
- **It focuses where it looks, and that is not the crystal.** On a bent lamella the focus of the crystal can sit
  hundreds of nanometres from the cap's, 1.5 um away. This tool suits tuning the corrector on the cap. It does not
  replace the crystal's own focus sweep.
- **Its focus is the HAADF's, not the corrector's C1 = 0.** After a sweep at 450 kx the corrector's C1A1 read C1
  about +4 nm, so they are close. The 160 kx ring-and-sweep focus has not been compared back to back. `probetune`
  still checks its own 15-25 px window.
- **A 2.8 um field at 40 kx can see past the cap.** The band of Pt on a lamella may be narrower than that. An edge or
  crystal in the field adds spectrum that is not the specimen's texture. The rings have not been tested on such a
  frame. It may cost a walk, or it may need `--from medium`.
- **The rulers can disagree.** `rulers_differ_m` is how far the sweep's peak is from the pair's answer. The sweep has
  the last word. Over about 40 nm, the pair's worst on Pt, the rings are off on this column or area: look before
  trusting the next run's Z.
- **Z's read-back is the drive's, not the specimen's.** The stage moves about 0.79 um per um it reads, and its
  backlash varies (0.82-0.99 um). The approach is 1.2 um. A backlash above that would break "every move ends upward"
  with nothing to show for it.
- **Z moves shift the view.** About 0.033 um in Y per um of Z, so after a 2 um move the view is 66 nm away. Nothing
  re-centres it. `stands` gives the stage position.
- **Tilt.** Frames at alpha -1.1 deg and -4.2 deg both read well. Beyond that the height changes across a wide field,
  which should wash the rings out. Not measured, and not refused.
- **A saturated frame ends the run**, above 20 %. In focus at 450 kx a few percent is normal. On a bright Pt edge at
  120 kx it reached 45 %, and a pair next to focus read 0.54 um wrong. The rule is about the rings.

## What the simulator cannot show

It tests the tool's logic: refusals, limits, the stop, the beam, the fallback, the record. A frame there is a texture
convolved with a perfect disc, which is the rings' own model, so a pair reads it almost perfectly. So it says nothing
about whether the rings read a real specimen. It has no A1, C3 or soft disc edge, no real far tie, no drift, no Y
shift, no contamination or damage, and no real blanker, scan or socket. Only `tests/data`, cut from real frames, says
anything about the rulers.

## What it will not do

- Open valves, insert a detector, change the gain, or tilt.
- Put anything back after a stop or a failure. Nothing moves after a stop, and a move back in Z would cost the
  backlash anyway. `stands` says where the axes are and where they started. A new run starts over from there, with
  its window around where it now is.
- Keep the objective outside +-500 nm displayed. Beyond that the height is wrong and is corrected by Z, and from
  `--from fine` it refuses and says so.
- Write the corrector, or leave a claim standing that a sweep did not make.

## Stopping

Create the stop file (`status` prints its path) or press Ctrl-C. A stop file already there refuses a run; the tool
never removes one. One socket carries everything, so **a stop during a frame takes effect when the frame ends**, about
2.5 s, and a stop during a stage move when the move ends, because the tool cannot stop a stage move. For an
emergency stop, use the microscope's own controls or a door that kills the process. If AutoScript stops answering, the
run ends after 20 s with "THE BEAM MAY BE OPEN".

## What a run leaves

`<state>/column/runs/<date>/focus_<time>.jsonl`: one event per line, the first holding the whole profile, the last
saying what still stands. A refused run has one too. Beside it, a folder holds every frame as `.npy`, about 2 MB
each. Keep them: they are how the first runs get judged. The simulator keeps its files apart, and no frames.

## Changing it

The rulers are pinned to real frames (`tests/test_stemfocus_real.py`, with the readings in
`tests/data/expected.json`). A deliberate change to a stage's numbers breaks the pin on purpose: record the new
readings, and say why in the profile's comment.
