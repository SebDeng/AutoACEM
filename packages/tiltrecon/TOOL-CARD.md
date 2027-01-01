# tiltrecon: tool card

## What it does

**`volume`**, for one particle on a film:

1. The background is taken off each dark field: a plane fitted outside the particle, or the 5th percentile
   when the particle leaves less than 4 % of the picture free.
2. The particle's centre of mass goes to the middle. The projection of a centre of mass is the centre of mass
   of the projection, so this aligns the series in both directions without a marker.
3. Each tilt is scaled to the median projected mass.
4. The dark field's slow part and the detail picture's fast part are added. A phase from a scan window hardly
   larger than the particle holds the lattice, but its slow part is wrong there. The scale between the two
   comes from tilts where their slow parts agree.
5. The axis is given, or scanned for: a small reconstruction every 6 deg, then every 1.5 deg round the best.
6. SIRT with positivity, pixel-driven and linear. Then each picture is shifted onto the reprojection, and it
   runs again.

**`lattice`** finds the shift from the dark fields. It tries whole-degree turns up to +-8 deg on the whole lattice
picture and follows the best four. For each it measures patch shifts outwards from the centre, each within
`--search-a` of what its neighbours predict, and an affine fit of them takes out the rest of the shift, drift and
turn. The one that correlates best is kept. It reports the correlation inside the particle and the patch shifts that
the fit leaves. Drift does not turn the fast scan axis, so the turn of that axis in the fit is the particle's,
positive from x towards y.

**`shape`** blurs both volumes to `--lowpass-nm`, shifts the second onto the first, and compares their
half-maximum masks: volume, principal widths, Dice overlap, correlation, difference.

## What it needs

- One particle of several nm, alone in the picture, with dark-field contrast of at least 2 over the film. The
  lengths in the code (3 A blur for the mask, margins of 2 to 4 A) were chosen for particles of about 8 nm.
- At least 3 tilts, and pixel size and tilt angles that you know: nothing is assumed.
- For `lattice`: one frame, one pixel size, and a fringe spacing above twice `--search-a` (1 A). With the
  default 16 A patches, particles below about 3.5 nm have too few patches to fit.
- For `shape`: one voxel size and one axis direction for both volumes, and a particle that fills most of the
  box.

## What was checked

| What | On | Result |
|---|---|---|
| `volume`, axis found by the scan | synthetic phantom, 15 tilts to +-70 deg, film slope, noise, pictures off by up to 4 px | axis 16.5 to 18.0 for 17 deg; correlation with the phantom 0.92 to 0.95 |
| `volume` | real series of a gold particle on a carbon film | ran, mismatch about 0.1; the axis scan was some degrees off the stage's geometry |
| `lattice` | synthetic twinned disc | ten turns from -6 to 6 deg, with and without a 1 % stretch and a local push of up to 1 A: all within 0.12 deg; a 1 % stretch read 1.1 % |
| `lattice` | real pictures of gold particles | ran. None with a known answer. Two reconstructions of one data set can correlate well below 1 |
| `shape` | synthetic ellipsoids | widths within 0.1 nm; same shape moved: Dice 0.998; a clearly different one: 0.90 |

No volume was ever held against an independently known structure. `shape` **has no floor**: it was never run on two
volumes of a particle known to be unchanged. The methods were first written as scripts that are not published; the
rows on real data come from those, and this package has run on synthetic data only.

`lattice` needs its search over turns: without it the patches can slip by a lattice period from about 2 deg on. On
the synthetic disc, a rigid turn of 4 deg then correlated at 0.51 instead of 0.99.

## When it lies

**`volume`**

- **The hand.** The axis turned by 180 deg gives the mirror image, with the same mismatch. The scan knows the
  axis only modulo 180 deg, so after a scan the hand is a coin toss. Give `--axis-deg` between 0 and 360: the
  direction about which a positive tilt is a right-hand turn.
- **The axis of a round particle or a short series.** The scan's minimum is broad. Tilts on one side of zero only can
  put it tens of degrees off, and a few small tilts do not fix it at all. Look at `axis_curve`, and give the axis if
  the stage's geometry tells you.
- **Lattice in three dimensions.** 15 tilts over 140 deg resolve about 1.6 nm across the axis of a 9 nm
  particle (`resolution_across_a` is diameter times mean tilt step, a best case). Sharp planes appear only
  where they are normal to the axis. This is a shape and a grain layout, not an atomic model.
- **The particle touches the picture's edge** (`touches_edge`): its centre of mass is then wrong, and so are
  its alignment and mass. Cut the pictures wide enough.
- **The missing wedge** stretches the volume along the beam. Positivity hides most of this on a clean
  synthetic ball (1 % at +-70 deg, 5 % at +-45 deg); do not count on that for real data.
- **The mass scaling** hides a real change of mass. Read `mass` per tilt, or use `--no-mass-norm`.
- **A particle that changes during the series** is averaged over its states, and nothing in the mismatch says
  so.
- **Softened fringes.** Each picture is interpolated linearly up to 2 + `rounds` times. Each time costs
  fringes of 6 px up to 13 % of their contrast. Do not bin to fewer than about 6 px per spacing if you want
  the lattice.
- **`--blur-a` is a sigma.** The two channels cross at a period of 5.3 times it: 43 A for the default of 8.

**`lattice`**

- **A correlation is coarse.** Two reconstructions of one data set do not correlate at 1, and two scans that the
  window cuts differently give different values for one state. Measure the floor of both members of each pair,
  and quote it.
- **Low is not zero, and `fitted` is not proof.** Two synthetic particles with different lattices in the same
  outline were fitted and correlated at 0.29. The fit then held a strain of 13 %, which no drift makes. Read
  `strain`: more than 2 or 3 % means that the fit followed something else.
- **A turn over 8 deg is not searched for**, and the patches can slip: turns of 10 to 15 deg of the synthetic disc
  read 0.3 to 0.4 deg short, at a correlation of 0.82 and a strain of 2 %. At 20 deg nothing was fitted.
- **A tilt out of the plane is not a rearrangement.** A rigid particle that leans by a degree or two loses its
  lattice picture with nothing moved inside. Two pictures at one tilt cannot tell the two apart.
- **A local push reads small.** The affine fit takes up part of it: in a synthetic disc of 60 A, a Gaussian
  push of 0.6 A with a sigma of 12 A left 0.24 A, and one of 1 A left 0.4 A.

**`shape`**

- The box cuts a width (`touches_box`): that width is the window's, not the particle's.
- The wedge and the cut are much the same in two series of one kind, so they partly cancel in the difference.
  They do not cancel in the widths along the beam.
- A particle that fills less than about 1.5 % of the box is refused: the level comes from the 99.5th percentile,
  which then lies on its slope. A ball that fills 0.6 % would read a fifth too wide.
- The blur makes a small particle smaller: a ball of 2.4 nm reads 2.3 nm at a low-pass of 0.6 nm.

## What it does not do

It takes no pictures and reconstructs no phases. It corrects no defocus, no dynamical scattering and no
thickness beyond a straight projection. It does not align a field of several particles, and it does not find
atoms.
