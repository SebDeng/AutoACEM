# Tool card: empadcal

For an agent or a person about to calibrate a 4D-STEM scan with this. "Real" below means sets taken with one EMPAD
on one 300 kV column at 30.8 mrad, mostly of a gold particle on a carbon film, and read with the scripts this package
was ported from. **The package itself has been run on synthetic data only.** On shared synthetic inputs it
gave the scripts' numbers, except where "Changed" below says otherwise.

## What it does

| Command | It reads | It needs | It gives |
|---|---|---|---|
| `moved` | counts and centre of mass of every frame | 8 rows of 16 positions or more | moved, undecided, no structure, no beam |
| `disc` | the edge of the bright-field disc | the convergence angle, from elsewhere | mrad per pixel; clipping |
| `bragg` | the diffracted discs of a known crystal | its spacings, a rough mrad per pixel | mrad per pixel |
| `lattice` | the spectrum of a STEM frame | one known spacing | the frame's true field |
| `ruler` | the scan's dark field against a STEM frame of the same place | a frame whose scale is right | both steps, shear, mirror |
| `thon` | one defocused scan on amorphous film | the high tension, mrad per pixel, the side of focus | both steps, rotation, mirror, shear, C10, C12 |
| `shadow` | any thin, textured scan | the high tension, mrad per pixel, the scan's real steps | signed C10 and C12; how far the rotation is off |
| `parallax` | the shifts between virtual bright-field images | mrad per pixel, the scan's real steps, a textured field near focus | signed C10 and C12, rotation |

Order: `moved`, `disc` (or `bragg`), then the steps by `ruler` or `thon`, then `shadow` on every set, and
`parallax` on sets near focus.

## What was checked, and with what number

| Method | On real data, by the scripts | On synthetic data, by this package |
|---|---|---|
| `moved` | 173 sets. Those known to have moved scored 4.9 to 383, thin uniform carbon 1.8, parked ones 0.3 or less | moved, parked with a drift, featureless |
| `disc` | two camera frames, not the EMPAD: a round disc of 50.7 px gave an edge scatter of 0.4 px; under a strong halo 3.8 px | radius to 0.1 px; still so with one side cut 7 px short |
| `bragg` | gold 220 at 18.41 px gave 0.7418 mrad/px against 0.7381 in use (0.5 %). Other looks at the same lattice read 18.4 to 19.4 px where 18.2 was expected | 11 to 22 px to 0.6 %. At 500 counts a frame it needed all 128 x 128 frames: 0.3 to 1.4 % low with them, 1 to 5 % low with a ninth of them |
| `lattice` | gold 220 read 0.1448 nm against 0.1442 (0.4 %) | 0.2 % |
| `ruler` | 0.2154 x 0.2159 nm where `thon` read 0.2153 x 0.2194. On a defocused set 4 % low. In focus the correlation was 0.991, and 0.910 at the nominal step | both steps to 1.5 % |
| `thon` | sets with at least 1.5 zeros scattered by about 5 % around the step the other rulers gave. One that passed both rules was 10 % low | step 0.6 % low, ratio 1.1 % high, C10 0.4 % high, on one scan; spectrum and ring fit equal to the script's |
| `shadow` | one film set: C10 +103.5 nm, C12 10.6 nm at -72 deg, where the rings gave +108.1, 11.2 at -73. Near focus on film, 1 to 2 nm from the value aimed at | C10 to 5 %, C12 to 4 nm, rotation to 2 deg |
| `parallax` | the script was used on real sets; this package's version has not been | see "Near focus or far" |

The thresholds for "clipped" and for the phase slope's misfit were set on synthetic data and have met no real set.

## Near focus or far: `parallax` or `shadow`

Synthetic film, 54 000 electrons a frame, 32 x 32 positions (48 x 48 in the first row), C12 5 nm (12 in the third row,
20 in the fourth). "No" means the command said its answer is not trusted.

| Angle, step | True C10 | `parallax` | Phase slope, 5 cycles | Phase slope, up to 12 cycles (the default) |
|---|---|---|---|---|
| 30.8 mrad, 0.215 nm | 20 | 20.1 | -109.5, no | 20.2, no |
| 30.8 mrad, 0.215 nm | -60 | -59.6 | -59.4, no | -58.5 |
| 21.4 mrad, 0.3 nm | 100 | 99.8 | 101.9, no | 95.0 |
| 21.4 mrad, 0.3 nm | 150 | 119.3, no | 156.4, no | 146.3 |
| 30.8 mrad, 0.215 nm | 400 | 3.8, no | 422.2 | 388.2 |

- **Use `parallax` while |C10| x convergence angle is under about 0.3 of the scan's shorter side.** Beyond that the
  images have too little in common. Use the shadow shift there, or `empadtune`.
- `parallax` is trusted when the shifts lie within 0.25 steps rms of a linear map, more than 85 % of the blocks are kept,
  blocks of 4 and 8 pixels agree within 5 nm or 5 %, the 0.3 above holds, and C12 is smaller than C10. Otherwise it
  prints the reasons and exits 2. With 60 nm of C12 at C10 200 nm (0.28 of the field) it read 200.4 and 60.2.
- On one shared synthetic scan (C10 100, C12 12 at 30 deg, rotation 8) it gave 99.8, 12.0 at 29.9, rotation 8.0. The
  script gave 100, 12 at 29.9, 7.99, and `empadtune fit` 99.2, 12.6 at 29.9.

## Changed from the scripts

- The shadow's shift per step is read with the window's own correlation divided out. The script's peak is pulled toward
  zero, so its C10 comes out high, more so the further one step moves the shadow: on synthetic films 4 % at 1.6 px, 15 %
  at 3.4 px, 24 % at 4.6 px. Here films from 2.3 to 5.5 px read 0.2 to 5 % high,
  and at 6.2 and 6.9 px this package refused.
  The step of `thon` was 4.7 % high by the script on one film, and is within 1 % here.
  The real `thon` numbers above carry that error, and have not been read again.
- A shadow peak that is only the slope of that division is refused instead of reported.
- A reflection's centre is refined on the arc's edge. The arc score alone is flat over about 1.5 px and put a
  synthetic disc 3.7 % too far out, the same way the real ones scattered.
- The circle through the disc's edge ignores a clipped minority, and the radius by direction uses every edge point.
- `parallax` divides each frame by its counts. Without that, a beam flickering by 10 % read as C10 0.0 nm, and passed
  every rule. It fits the linear map only: the script's coma, three-fold and third-order terms are left out.
- The phase slope used 5 cycles a field. It now starts at 12 and tries 8 and 5 when the answer is not trusted.
- The scan's rotation error is taken out of C10 and C12 and reported, with one sign for both estimates.

## When it lies

- **`moved` cannot tell a parked beam from an empty field.** Vacuum and uniform film score like a parked beam. A
  structure exactly along the fast axis is missed. Without `--min-counts` only an empty file reads "no beam": a blanked
  scan with readout noise reads "no structure". A scan that was parked for only part of its rows came out
  "undecided". It is a check after the fact: read the scan switch, if there is one, before the scan.
- **`disc` is only as good as the convergence angle it is given.** The column's reported angle is not a measurement.
  The EMPAD's disc in real sets was elliptical by 2.7 %, which reads as about 0.5 px by direction and is not clipping.
  A cut of less than about 2 px, or 4 %, is not flagged.
- **`bragg` finds peaks without a crystal.** The bright disc's own edge scores near 6 px from the centre. Only the
  agreement with `--d-nm` and `--mrad-per-px` (10 %) refuses them. Give one spacing, or few: with many, any peak lies
  near one of them. A real reflection comes as a pair, at g and at -g. On a thick particle the disc's place was good
  to about 1 px only: a check of `disc`, not a finer ruler.
- **`lattice` always has an answer.** Noise and amorphous film have strongest peaks too, at 3 to 6 times their ring on
  synthetic frames, and `--d-nm` takes the first peak whatever it is. Believe one that stands tens of
  times over its ring.
- **`ruler` starts from the brightest feature in each picture.** If the frame holds a brighter particle outside the
  scan, it fits the wrong one. The correlation does not show it: one round particle matches another, and a synthetic
  case read steps a third wrong at a correlation of 0.96. Crop the frame so that the brightest thing is in both, and
  look for smaller features around it. A lone round particle fixes the steps but not the turn or the mirror.
- **`ruler` does not give the detector's rotation.** Its turn is against the STEM frame. `--rotation-deg` comes from
  `thon`, or from `empadtune look`.
- **`thon` cannot know the side of focus.** With the wrong `--focus` the scan turns by 180 deg and C10 changes sign.
  It needs 1.5 ring zeros inside the scan's Nyquist, about `C10 > 6 step^2 / wavelength`, and a score of 0.4. Twelve
  real sets with under one zero scattered from 0.76 to 0.99 of the nominal step. Repeat it, and compare with `ruler`.
- **`shadow` takes the side of focus from `--rotation-deg`.** An error up to 90 deg is found and undone. Past that C10
  comes out with the wrong sign, the error is reported less 180 deg, and the answer is still `trusted`.
- **`shadow` needs a scan step fine enough for the film's texture.** At a 0.25 nm step a synthetic film with 0.1 nm
  texture aliased, and the phase slope read C10 +203 nm for +300 with a misfit of 0.6 (5 cycles: -275 nm, 0.9). At 0.12 nm it read well, with a
  misfit near 0.1. The real sets were at 0.056 to 0.115 nm.
- **The phase slope is noise near focus, its sign included.** With 5 cycles it read -109.5 nm for +20, and with 12
  cycles -22.7 for -60 (21.4 mrad, 0.35 nm step). Its misfit was over 0.8 each time, so it was marked as not trusted.
  The right answers near focus have the same misfit. Do not use one that is not trusted: use `parallax`. `shadow` exits
  0 even then, so read `trusted`.
- **`parallax` needs the scan to resolve the specimen's texture.** At 0.9 nm a step on 0.25 nm texture it read
  41 nm for 60 and 70 for 300, and said so. At small convergence angles it is coarse: at 8.6 mrad and 0.878 nm, 151 and 186 nm by
  the two block sizes for a true 150, also refused. It has not been tried on a crystal, where a shift by one
  lattice spacing looks like no shift.
- **`parallax` takes the rotation to within 90 deg from you.** Beyond that the sign of C10 turns over, and nothing in the
  scan says so. The same holds for `shadow`.
- **Few counts raise the misfit too.** At 30 000 electrons a frame on a synthetic film of 0.05 rad the phase slope's
  misfit was 0.98, with C10 103 nm for 100 and C12 26 nm for 12.
- **A crystal pulls `shadow`.** On a gold particle C12 read 17 nm where the film beside it read about 5. The phase slope
  is exact for a thin film only. On one particle set a reconstruction preferred a C10 3 to 6 nm above the estimate.
- **The shadow's shift fails near focus.** There one step moves the shadow across the patch. It then usually refuses;
  with a larger `--patch-px` it may answer. If the answer falls as the patch grows, do not use it. The phase slope has
  no patch, but see below.
- **A scan taken as mirrored when it is not** (or the reverse) gives C12 larger than C10. That is reported as not
  trusted, and so is a true line focus.
- **Film that has been exposed many times** read C12 of 10 to 12 nm far from focus, where fresh film read 5.4. The
  cause is not known. Take calibration sets on fresh film.
- **C10 belongs to one place.** The film was not level: three places within 72 nm read +13, +20 and +39 nm. Read it from
  the set that is used, not from a set beside it.
- **Dark frames** at the end of a scan, from a blank that fell early, are left out by `thon` and by the shadow's shift.
  `parallax` leaves them out too. The phase slope does not.

## What it does not do

No aberration beyond C12 (that is `empadtune`), no reconstruction, no scan distortion within a frame, no drift, no
descan correction, no detector gain or blur. It writes no file, and it does not correct the data.
