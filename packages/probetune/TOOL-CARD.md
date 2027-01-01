# Tool card: probetune

For whoever is about to tune a probe with this, agent or person. The numbers are from one 300 kV
probe-corrected column with a 30 mrad probe, unless a line says they are the simulator's. Another column has
to measure its own: `README.md` lists which, and how.

## What it does

From a reload of the alignment to a small probe by the corrector's own reading. Quick: one Standard tableau
and the full planner on it, then Fast tableaux corrected by a stored offset follow the low orders. Full:
Standard tableaux only. Each write is the reading x shrinkage / gain, or a half step for a high order,
split under the per-call cap, and goes into the ledger before it is sent.

| | Quick | Full |
|---|---|---|
| Tune, from focus | 4 to 8 min | 10 to 13 min |
| Dose on the 247 nm field | 2 700 to 6 400 e/A^2 | 10 000 to 12 000 e/A^2 |

The simulator takes about as long by its own clock: 4 to 5 min for a quick tune, 9 to 18 min for a full one.

A high order worth under 5 pm of D50 is not written. A reading that got worse is corrected, not taken as "no
improvement".

## Before it

1. STEM, at the tableau's field. The driver refuses another field, because the corrector's reading at a wrong
   field looks real and is not: at 5.56 um instead of 247 nm a tableau read A2 as 3.1 um.
2. Near focus, on amorphous or nanocrystalline material such as a Pt cap. A reading whose probe is
   outside 15 to 25 px ends the run with "get near focus first". The corrector's measurements break
   next to crystal, so do not tune on the crystal.
3. The S-CORR GUI and Sherpa idle, by your word (`--gui-idle`, or the window's check box).
4. The tableau's exposure set in the S-CORR GUI (`--exposure-set`): the tool cannot set it.
5. After a reload, `probetune rebase "why" --backend ceos ...`, or the ledger's total caps count writes
   the reload undid. Every command names its backend: the simulator keeps its own ledger.
6. A connection to the microscope (`--autoscript-host`). Without it the tool cannot blank or read the
   field, and refuses unless you say `--by-hand`: then a wrong field goes unnoticed, so check it yourself.
7. Enough current for the tableau. Its noise is photon noise: a tableau at a quarter of the current reads
   each term about twice as noisy. Keep the spot size fixed, tune at the gun lens that gives the most current,
   and raise the gun lens afterwards to image at a lower one. The gun lens is AutoScript's
   `source.field_emission_gun.gun_lens_value`; lower is more current, and the focus barely moves. It can move a
   parked probe by about a nanometre, so park after the switch. Do not change the spot instead: that moves the
   tune, and the focus by 5 to 17 nm, so refocus after one.
8. A Standard that returns D4, B4 and A4. This tool asks for the gateway's default fit, so whether the fourth
   orders come back depends on the gateway's own setting. Try it first with `--writes dry`, and read the next
   section if they do not.

## When a Standard lacks the fourth orders

The tune ends at that Standard, status `failed`, with the missing terms named. It plans nothing from the reading,
writes nothing for it, and does not count it as a goal reached, however good the other terms look: a missing term
would read as zero, and the D50 would come out too small. The reading stays on the record, and its dose is spent.
`probetune check` ends the same way. So without the fourth orders there is no tune at all, not a low-order one.
Only the C1A1 rounds of `--c1a1-first`, which come before the first Standard, can have written A1 and C1 by then. The
fine tune on the crystal takes no Standard and is not affected.

If your gateway's default fit does not return the fourth orders, pass the parameters your vendor's documentation
gives, in `[policy.tableau_params.Standard]` of the local policy file (`README.md` has an example). They are sent as
written, beside the tableau's type and angle, which they may not set, and the run's record holds them. The tool
does not know what they mean, so check in the first record that the fourth orders are there.

Do not get round it by taking the fourth orders out of `planner.candidates`. The D50 then counts them as zero, and
the tune can report a goal that the probe has not reached.

## The goal

The default goal is 54.9 pm, which is near the floor of a 30 mrad probe at 300 kV and strict. `--goal-pm 90`
stops at the first Standard at or under 90 pm, which is enough to go on to a lattice image and can take half the
time. The goal belongs to the probe: another voltage or angle has another floor.

## When a tune misses its goal

Run it again. If that one misses too, reload the alignment, `rebase`, get near focus again and tune. Once more if
needed. If it still misses, stop and call a person: several misses in a row mean something a tune cannot mend.
This tool does not reload, so whoever drives it keeps the count. A tune that stopped because S3 and B4 alone miss
the goal skips the second run, which writes neither, and goes to the reload, which sets both back.

## When it lies

The corrector is a black box: its numbers come from fitting 2D images to high-dimensional aberrations,
and several solutions can fit. D50 here is computed from those numbers. It is not a measurement of
the probe.

- **A stored Fast offset assumes the state came from a reload.** It is the unfitted high orders
  aliasing into Fast's low terms (A1 by 8.2 nm per um of S3). After anything else, use
  `--measure-offset` or the window's "Measure". With an unknown high-order state, a stored offset
  makes the tool chase a false reading **while reporting convergence**. On the simulator, with 0.3 um of
  S3 among other high orders: about 130 pm in truth, about 62 pm by its own account
  (`test_a_stored_offset_is_fooled...`). With 1 um of S3 the tune stops at its first Standard,
  because S3 and B4 alone miss the goal. Only the check Standards catch the rest, so never skip them after
  something has disturbed the corrector.
- **One tableau is noisy.** One 0.5 s Standard reads A1 to about 0.5 nm per component, and 1 nm of A1 is
  about 10 pm of D50. So judge by the mean state of three checks, not by a single reading.
- **Near the floor, Fast rounds steer by noise.** A 0.5 s Fast moves about 0.5 nm in A1 between
  readings with no write between them. More rounds do not reliably give a better probe.
- **The final judge is an image.** Run a lattice on a fresh field, close to where the probe was tuned. A field
  imaged many times stops measuring the probe.
- **The first writes may not land as planned.** After a reload the second reading has shown the same residual
  run after run, about 8 nm of A1 and 60 nm of B2. The cause is not separated. The second round takes it out.
- **The gains are measurements, and the one in use may be old.** They live in the profile's response file
  (`profiles/acem_spectra_ultra_300kv.response.toml`), one entry per study, and the file's `use` names the
  entry the tune runs on. Two studies of one corrector disagreed by 30 % on A1, and one found B4 moving by a
  third of what was sent. So measure your own, by pulses and not from a tune's own readings, and again after
  service or a new alignment. `--response ID` runs one tune on another entry.
- **A C1A1 is no reading of a small A1.** Beside Standards, 103 C1A1s read A1 within 13 % of the Standard at 3 nm
  and over, and were off by 128 % under. So a C1A1 round (`--c1a1-first`, `--c1a1-follow`) writes A1 and C1 only
  when it reads A1 at or over 3 nm (`--c1a1-min-a1-nm`); under that it writes nothing, and the next Standard
  decides. Never read A2 from a C1A1: it sat 51 nm from the Standard.

## On the crystal: the fine tune

`probetune fine`, or Fine in the window. Press start, and it tunes A2 by the corrector, then A1 by the
condenser stigmator and C1 by the objective, from the image, and shows the crystal before and after. It needs
no particular crystal: it finds the lattice, and takes the site symmetry from it.

It reads m, how far a column is from round: m = 2 is two-fold, as from A1, and m = 3 three-fold, as from A2. On
SrTiO3 [001] an A2 of (-59.5, +53.5) nm took m = 3 from 0.046 to 0.013. The columns went round; how far the image's
FFT reached did not change.

Before it: the tune on amorphous material done; a **fresh area** of the crystal under the beam, in zone and near
focus; `--gui-idle` as for a tune; `--autoscript-host`, and `knobs = "on"` in the local policy, which the shipped
profile leaves off. `--dry-run` takes one stack and moves nothing. A run gives the centre of the field about
4.1 million e/A^2 at 74 pA, and about 3 million at 11 Mx visibly damaged SrTiO3, so a field gets one run. It takes
about 6 minutes by the simulator's clock.

**If it goes wrong, run it again on a fresh area, and if that does not mend it, reload the alignment.** It
has no way back of its own, because an inverse write is not exact: the undo of a B2 kick has overshot by 11 nm and
stayed there. A stop sends nothing more, so a kick or a held focus stays out, and the end of the run says what
still stands.

What it decides, and why:

- **A2 is judged through focus, because one focus can lie.** On real SrTiO3, with A2 uncorrected and nothing
  else moved, m = 3 read 0.011 at +4 nm of objective and 0.043 at -4 nm. With A2 tuned it stayed near 0.01 at
  every focus. So a rise in m = 3 after a scan does not by itself mean that A2 moved.
- **A write must pass two rulers.** m = 3 must fall and the score must not fall by more than 0.2. A large A2
  reads round, because its three-fold part has gone to tails outside the window, and on the simulator only
  the score showed it. Such a write is taken back, and the last look reads what that left.
- **A fit within the drift is not written.** The two references at the same offset say how far the reading
  moves by itself.
- **A shape that differs across the field is the place, not the probe.** When the probe makes the m = 3, the
  field's patches agree: 0.98 to 1.00 on real frames.
- **Each field reads on its own lattice.** The calibration differs by about 0.4 % between 11 and 3 Mx, and on
  real frames a cell folded by the other field's g read m = 3 of 0.042 as 0.016.

When it lies:

- **The linear fit is an approximation, and it can overshoot.** Even on real SrTiO3 the response to +-40 nm is far
  from straight. If the last line says "A2 is not done", that is the reading, not a failure of the tool.
- **The score and m are relative.** They say better or worse on this field, not how good the probe is.
- **A mistilted crystal stretches the columns.** That reads as m = 2, uniform over the field, like A1, and the
  stigmator will "correct" the tilt. Get the zone first.
- **The shape can be the crystal's own.** m = 3 is zero for a perfect probe only if the site forbids it. On a
  hexagonal lattice A2 is left alone by default; `--site-fold` says what the site really has.
- **A run spends the field it reads.** Damage rounds and blurs columns too.
- **What a stigmator unit does has not been measured.** `max_stig` and `max_focus_m` are chosen bounds, not
  measured margins. Each knob moves in one call, up to 0.004 of stigmator and 24 nm of objective in a run.

It leaves B2 alone. On real frames m = 1 read about 0.6 across the field and never settled, so it does not say
what B2 is.

A frame cannot be cut short, so a stop during one waits for it, at most about 4 s. The beam is closed and
checked after every frame. Frames are kept with the run, in a folder named after its record, as float32
`.npy`, and `probetune report` shows every look, fit and scan.

An option for less dose: real 3 Mx frames read m = 3 nearly as repeatably as 11 Mx stacks, at about a thirtieth
of the dose. Setting `shape_field_m = 3.706e-8`, `shape_frames = 1`, `shape_dwell_s = 4e-6` in `[fine]` reads the
response on those, and took a run on the simulator from 4.1 to under 0.9 million e/A^2. Only the simulator has run
a fit that way.

## What it will not do

- Find focus, reload an alignment, set the gun, or tilt to a zone. Those are other tools.
- Write S3: a write of it kicks A1, so `never_write` holds it. It is in the profile, so a test can
  change it. An S3 that is there therefore stays: on the simulator 64 to 95 pm against about 60 pm without it.
- Write B4. A B4 write moves B4 by only 0.32 of it, and takes A1 with it as B4 squared (30 nm at 15 um), C1 and
  C3 as B4's size squared, and S3 and A3 in proportion. When S3 and B4 alone hold the D50 over the goal, the tune
  stops with "a person decides" rather than fail quietly. A never-written term over its target is said in the
  record each Standard.
- Write a high order worth under 5 pm of D50, even outside its target in the profile. The window marks such a
  term as out of its target. The probe is the judge of it.

## Couplings: what a write moves elsewhere

The response entry may hold couplings: B2 moves B4 (about 43 nm per nm), A2 moves D4 (about 9 per nm, mirrored),
C3 moves C1 (about 0.7 nm per um). `--couplings` plans with them: a step's knock-on is put into the model, so a
term planned later is planned from what the earlier steps leave (a C3 step's focus change goes into the same
plan's C1), and a term's worth counts what its step does elsewhere. It is off by default. It is there to compare,
tune against tune.

## Stopping and going back

- **Stop** (the button, Ctrl-C, or the stop file) blanks the beam at once and sends nothing more. The
  gateway has no cancel, so a running tableau finishes on the blanked beam, up to about 106 s. A killed
  process leaves its write booked in the ledger as sent, the worse case. If AutoScript itself stops
  answering, the run ends after 20 s with "the beam may be open": then use the microscope's own
  controls, or your E-stop.
- **Never kill the process and then write.** A killed tune leaves the gateway finishing its tableau, for
  up to 2 min. An undo sent during that can time out. It is then booked as sent, and may or may not have been
  applied, and the only way out is a reload and a rebase. Stop waits for that call to return.
- **Undo** sends the inverse value, newest first. It is exact only without hysteresis, so measure
  after it. Stop ends an Undo all between writes.
- **Closing the window** is a stop: it waits for the running call, up to one tableau, so that the record
  gets its end.
- A site's E-stop flag goes in the local policy (`stop_file`). While it exists, nothing goes on the wire
  from any command. Without it, an E-stop reaches this tool only by killing the process.
- **The way back** is always to reload the alignment your column starts from. This tool neither loads nor saves
  that file. Keep it unchanged, and decide at your site who may save a new one.

## What a run leaves

`<state>/runs/<date>/<mode>_<time>.jsonl`: one event per line, the first holding the whole profile and
configuration. `probetune report` reads them; `--landing` over many runs finds what repeats. Keep them: a
first-step residual, or a high order aliasing into Fast, shows only when many tunes are read together.

## Changing it

The method is pinned by replaying recorded readings (`tests/test_planner_replay.py`,
`tests/test_engine_replay.py`). A deliberate change to a rule goes in the profile and breaks the replay
on purpose: say why in the commit, and add the new evidence to the profile's comment. Rehearse on the
simulator first, and then run it on the column watched, with Confirm each.
