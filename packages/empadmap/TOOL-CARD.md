# Tool card: empadmap

For a person or an agent about to read a 4D-STEM scan with this. "Synthetic" below means the tests' model: a shadow
image of a cosine lattice in a flat disc, with counting noise. It has no dynamical diffraction, no aberrations beyond
defocus and no detector flaws. "Real" means EMPAD scans at 300 kV on one microscope. The methods were first written as
scripts that are not published: what is said of real data comes from those scripts, and this package has run on
synthetic data only.

## Before any of it

- **The beam must have moved.** An EMPAD fills its file normally when another system holds the scan. The maps then
  show no features and every pattern is the same spot's.
- **Angles** run from the detector's or the scan's columns towards its rows, modulo 180 deg. Patterns are used as the
  file holds them. On the microscope used here they are mirrored top to bottom against the scan.
- **A disc under about 7 px in radius** is not found by itself. Give `maps --bf-radius-px`.

## maps

Counts in the disc, in the annulus from 1.5 px outside it to 60 px, and over the whole detector. Units are the
file's. Checked on synthetic data: the disc's centre within 0.05 px. The dark-field map shows what diffracts or
scatters, not which of the two.

## crystals

**Needs** a probe out of focus, so the disc is a shadow image: fringes have period d / (|df| x angle per px). It sees
about 4.9 to 35 px by default. The score is the strongest peak of the disc's spectrum, averaged over 3 x 3 positions,
over the median of its ring.

**Checked.** Synthetic, at 4000 counts a pattern: vacuum had a median of 2.5 and never passed 4 in 1400 positions
away from the scan's edge (at the edge, averaged over fewer neighbours, up to 6); a crystal of 0.6 fringe visibility
had medians of about 130 at 16 px down to 45 at 30 px. Real: vacuum and amorphous carbon had a median near 2.5, as in
the synthetic scans. None with a known map of crystals.

**When it lies.**
- **No fringes does not mean no crystal.** Near focus there are none, and off a strong reflection there are none.
- **A straight edge across the disc** (a strand, a particle's rim) passes the default threshold. It is in the tests.
  Look at the disc itself, and raise `--smin` to 6 or more when it matters.
- **One lattice row reads as two directions when its period is long.** With a 40 px disc, over five directions, 0.4 to
  all of the positions did it at 30 px and none to all at 26 px. From 16 to 24 px a very strong row (score over 85)
  still did it at up to 0.44 of them, with a second score of 3 to 4. Believe two directions when the periods are short
  and both scores are high.
- **Thin and crystalline can be the rim of something thick.** The 3 x 3 average mixes vacuum into a particle's outer
  positions, so they pass `--tmin 0.9`. It has not been checked on a crystal known to be thin.
- **No vacuum in the field**: the brightest patterns stand in for it, and the transmission is relative to them.

Memory peaks at about 16 kB a position: 250 MB for 128 x 128 positions, 1 GB for 256 x 256.

## track

The fringes move by one period when the probe moves by d, whatever the defocus. So their phase over the scan gives d,
and then |df| = d / (period x angle per px), with no use of the objective's own scale.

**It gives a list, not an answer.** The scan samples the motion once a step, so many spacings fit the same data.
Each comes with where it would put the fast scan axis on the detector, modulo 180 deg, and the right one puts it where
it is known to lie: `mirrored_turn_deg` when the slow axis lies 90 deg before the fast one on the detector, `turn_deg`
when it lies 90 deg after it. The first is the case `empadtune` and `empadcal` call not mirrored, and the value to
compare is their `--rotation-deg`. Without that knowledge, or another ruler, do not choose.

**Checked.** Synthetic, 11 A at 20 A steps: d within 0.1 %, direction within 0.1 deg, |df| 2.5 % high; the turn in
both hands, at 20 deg; and the turn's sign on a wave-optics scan that `empadcal` reads at the same rotation. Real: on
one scan the spacing and direction agreed within 2 % and 0.1 deg with a ptychographic reconstruction, which had been
started from this defocus and so is no independent check of it.

**When it lies.**
- **Low coherence.** Several spacings then fit equally well.
- **A direction along the scan grid's own.** Aliases can then lie on one line, also at a high coherence, and the known
  turn cannot separate them.
- **The step is the scale of d.** A 3 % error in it is 3 % in d and in |df|, and a slow step that differs from the
  fast one is an error in both unless `--ratio` says so. In the tests a ratio of 0.8 left out turns 40 A into 50.
- **Long periods read badly.** Within 5 % up to 0.6 of the disc's radius on synthetic data, up to 12 % off at 0.75.
- It gives |df|, not its sign.

## focus

One reflection's period at several objective settings gives the setting that focuses the crystal: 1/P is a line that
crosses zero there.

**Checked.** Synthetic: with settings 100 to 160 units from focus it found focus within 7. Real: not clean. Different
groups of positions gave focus settings far apart. Changing the objective can also tilt the beam, which changes the
reflections that light up.

**When it lies.** Settings on both sides of focus do not make a line; look at `misfit`. With two settings the misfit
is zero whatever happened. All settings must show the same reflection, which the 10 deg direction test only suggests.

## thickness

t = -ln(counts kept / vacuum) x mean free path for elastic scattering beyond the detector's edge.

**Needs** the composition, the density, the angle per px, and vacuum in the field. Without `--factors` it uses the
screened Rutherford formula. Against the Lobato and Van Dyck factors at 300 kV, for edges of 8 to 50 mrad, its
cross-section was 0.83 to 1.18 of theirs for H, C, O, Si and Cu, and 0.69 to 1.14 for Au. `--factors` takes a table
in their form.

**Checked.** Synthetic: 50 and 200 nm of carbon read within 8 nm, which tests the arithmetic and not the physics.
Real: with tabulated factors, two camera lengths agreed within 4 % on one specimen. **The absolute scale has never
been checked against a known thickness.** Density and composition alone can be wrong by 1.5 times, and that goes
straight into t.

**When it lies.**
- **Vacuum taken from the scan reads as a film.** Without `--vacuum` the level is the median of the brightest 3 %,
  about 2.2 standard deviations high. At 3600 counts a pattern that is 3.7 % of the mean free path, and the noise
  then looks like thin patches. Give `--vacuum`.
- **With no vacuum in the field** t is measured from the thinnest place.
- **Thin is not crystalline.** Support film can read like a thin flake.
- Inelastic and plural scattering are ignored. Whether thermal diffuse scattering matters was not measured.

## zone

The share of counts in an annulus outside the disc, and how one-sided it is. Checked on synthetic spots only. It ran
on a real scan, but whether a place it chose was on zone was not checked. Anything that scatters strongly and evenly,
such as a thick or amorphous particle, should score well too. Treat it as a list of places to look.

## dose

Repeated scans of one field: `structure` is how much the disc's pattern varies between blocks of positions,
`anisotropy` how uneven the ring just outside the disc is in azimuth, `change` how far the pattern is from the first
scan's. Counting noise is taken out of each.

**Checked.** Synthetic: a crystal left at 0.6 of its contrast reads 0.58 and 0.64. Real: it ran on repeated scans,
none with a known answer. The measures need not fall together or at once, so one scan against the next says little:
look for the fall over the series.

**When it lies.**
- **A crystal that turns looks like one that dies.** Fringes also weaken when a crystal drifts off its orientation.
  A fade gives an upper bound on the damage.
- **Drift**: the scans must cover the same field. The tool does not register them.
- A wrong `--adu-per-e` takes out the wrong noise, which matters most for weak patterns.

`anisotropy` is empty when the ring holds no counts.

Anisotropy is taken against the ring's own radial mean, so a perfectly round pattern reads about 0. The noise of a
block is taken with its share of the whole.

## rings

How sharp the averaged pattern is on the circle where each spacing's Bragg discs would end, by blocks of rows. The
first rows of a scan see material no earlier row has exposed, so the first block against the last shows damage at no
extra dose.

**Checked on synthetic data only.** With 48 directions and 1e8 counts the right spacing stands out more than four
times. **It lies in both directions:** one row's two discs touch their circle at two points and do not show, and at
1e6 counts noise reads sharp at small spacings where there is no lattice.

## noise

The noise power per electron inside the disc: 1 at every frequency on an ideal detector.

**Checked.** Synthetic: an ideal detector reads 1 within 0.08, and a charge spread of 0.40 px reads 0.40 within 0.03.
Real: at 300 kV it fell from 1.16 at low frequency to 0.40 at 0.45 cycles
per px. Frames rounded to whole electrons fell from 1.42 to 0.78 and kept only 82 to 83 % of the electrons. So at 300
kV, keep the analog values.

**When it lies.** Below about 0.1 cycles per px it is the specimen's, not the detector's: a lattice moving from frame
to frame read up to 6 there. The charge spread is therefore fitted with a free level from 0.1 up. The whole curve
scales with 1 / `--adu-per-e`, so its level is only as good as that number.

## What it does not do

- It controls nothing: no microscope, no detector, no transfer of files.
- It does not draw. The arrays are in the `.npz`.
- It does not turn scan positions into stage positions.
- It does not identify a phase, index a pattern or reconstruct an image.
