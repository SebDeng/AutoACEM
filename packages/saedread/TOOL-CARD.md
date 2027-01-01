# Tool card: saedread

For an agent or a person about to read a diffraction pattern with this. Angles on the frame run from the columns'
direction to the rows' direction (right is 0, down is +90 deg).

## What it does

| Command | Method |
|---|---|
| `pattern` | The 000 as the brightest blurred point, refined by a centroid. Spots by a matched blur less a local median, above 5 robust sigmas. The 2D net that indexes the most intensity, tried from pairs of short spots, refined by least squares and reduced. The mistilt from the Laue circle: the circle through the 000 whose band holds the brightest net points, dark points counting too |
| `repeat` | Each frame: column and row medians off, ring mean off, blurred to a spot's width, divided by the ring's own robust noise. A reflection is over 2.5 in **every** frame, and so is its Friedel mate over 1.5. The same test on frames turned or mirrored against each other says how many noise alone makes |
| `zones` | The two shortest reflections of every zone [uvw] of a cell, compared with the measured net by the ratio of their spacings and their angle, which do not depend on the camera constant. It reports the scale each zone would need |
| `pairs` | Every pair of allowed reflections with the two measured spacings and angle at one scale, with more reflections as checks. The cell's own net may be finer than the one seen |
| `beam` | Second moments of the 000 above 5 % of its peak: widths, ellipticity, long axis |
| `stig` | Ellipticities at one line focus, signed by which way the long axis lies, interpolated to zero |
| `hexagonal` | The {100} radius measured near a guess, asking for a partner ring at sqrt(3) times it. Spots on both rings above each 1 px circle's median. Whether each ring is one six-fold set and the two are 30 deg apart |

## What it needs

- The camera constant, d (A) times radius (px), for this camera length and binning, from a standard. It is a required
  argument. A nominal camera length can be far off.
- For `pattern`: the high tension, and one crystal. For `repeat`: two or more frames of one shape, the pattern not
  moving between them; it was used with three to six.
- For `zones` and `pairs`: the cell and its reflection conditions, written as `h0l:h+l=2n`. Without conditions every
  reflection counts as allowed.
- For `beam`: an exposure that does not clip the 000. For `hexagonal`: about where {100} is, within 20 %.

## What was checked

The methods were first written as scripts that are not published. The real-data column below comes from those scripts;
this package has run on synthetic data only.

| Reading | On real data | On synthetic data |
|---|---|---|
| `pattern`, spots and net | **None with a known answer.** | The net of an invented large cell at about 60 counts a spot: ratio and angle give back its zone, scale within 1 % |
| `pattern`, mistilt | **None with a known answer.** A first-moment estimate of the same thing is too noisy with few spots | Reflections of equal strength, mistilts of 60 to 220 px: a circle in 40 of 40 frames, its centre 2 px off at the median and 21 px at worst. **Reflections of uneven strength, as a real cell's are: a circle in only 40 of 104 frames**, its centre typically 6 to 11 % of the mistilt off, up to a fifth, and in one frame half. On zone: no circle in any of 98 frames |
| `repeat` | Ran on low-dose frames. **None with a known answer.** | A weak net among stripes and hits: all 8 reflections. Noise alone: 0 to 3 a set, at z 2.5 to 3, and the chance count says as many |
| `zones`, `pairs` | **None with a known answer.** | Silicon [110], and the zones of an invented large cell |
| `beam`, `stig` | One real tuning: ellipticity 0.6 to 0.7 at the line foci before, 0.01 to 0.09 at every focus after | Ellipticity within 0.03, axis within 1 deg, zero within 0.003 of a 0.05 range |
| `hexagonal` | A hexagonal layer at 80 kV: six {100} spots 60 +- 1.5 deg apart, four {110} spots 30 deg off them; on another the measured radius within 0.5 % of a circle fitted to the spots | One grain, three grains in a halo, an empty hole, a scale 8 % off |

`one_grain`, `found`, `clipped` and the net's `by_chance` were not in the scripts.

## When it lies

**`pattern`**
- **One frame cannot tell a reflection from a hit.** X-rays, cosmic rays and column noise make false spots, and a net
  can be drawn through any few. Take two or more frames and use `repeat` first. It warns when fewer than 6 spots or
  less than half are on the net; `by_chance` is the share that random points would give.
- **The tails of the 000 make spots.** The noise is one number for the whole frame, so the bright ground near the
  000 passes the threshold. Raise `--r-min-px`.
- **Near the zone the mistilt is not read.** Intensities fall with angle, and the best small circle takes that for a
  mistilt: on a synthetic pattern exactly on zone it was 20 px long. `found` is false there, and no mistilt is given.
- **No circle does not mean a small mistilt.** Structure factors differ from spot to spot, and with few net points
  they hide the circle: most synthetic frames with uneven reflections gave none, at any mistilt. Where one is found,
  take its centre as good to a fifth, tilt, and read again.
- The Laue circle assumes one flat crystal. A bent or twisted one lights the same reflections over many degrees of
  tilt and has no one mistilt. Intensities here are kinematic: a thick crystal's were not tried.
- It gives the mistilt's direction on the camera, not on the stage. Calibrate that once by tilting.

**`repeat`**
- **Reflections near z 2.5 to 3 are the noise level** even when the chance count is 0: two trials cannot measure a
  rate under about one. Trust the ones well above.
- A reflection whose mate is dark, far off zone, is left out. So is any within 12 px of the 000 or beyond `--r-px`.
- A frame that is not square is cut to a square around the 000. What lies outside is not searched.
- It cannot tell a hot pixel, which is in every frame too, if another happens to sit at its mate's place.
- **Nothing found is not proof of no crystal**: at low dose on a camera with read noise, a thin crystal can show
  nothing.

**`zones` and `pairs`**
- **With the scale left free, a large cell fits almost any net.** Give `--scale-tol` as soon as the camera constant
  is known, and count how many zones fit: one good match among many is no evidence.
- Zones related by the crystal's symmetry fit alike, and some unrelated ones do too. The list is not reduced by
  symmetry.
- `zones` compares the two shortest reflections, so one weak unseen reflection at larger d breaks it. Use `pairs`.
- Double diffraction lights forbidden reflections. A net that holds one fails against the right cell: try it again
  without that condition.

**`beam` and `stig`**
- **A clipped 000 reads too large**, and is flagged. At least the ellipticity of a smooth spot survives the clip.
- Out of focus the 000 is a shadow image of the lit area, and its shape is the specimen's, not the lens's.
- Take the `stig` frames at one line focus, where the ellipticity answers the stigmator most, one component at a time,
  then repeat the first. At the focus of least confusion the axis means nothing.
- Too short an exposure can miss the beam. An empty frame still has a brightest point.

**`hexagonal`**
- **The {100}/{110} ratio at zero tilt does not count layers.** Kinematically it is nearly the same for one layer and
  for a few. A tilt series is the test.
- **The scale follows the illumination**, not the camera length alone: {100} can move by a tenth when the beam is
  condensed. That is why the radius is measured. With a beam that is not parallel the spots smear, and their counts
  and the ratio mean little.
- A camera that clips its black level loses weak spots: an empty pattern at a short exposure is not vacuum.
- `--least-counts` is in the camera's counts. The default, 20, suits a 16-bit frame that reaches full scale.
- It looks for any ring pair at 1 : sqrt(3) near the guess. It does not say which material.

## What it does not do

It does not calibrate the camera constant, refine a cell, index in three dimensions, read a powder ring, integrate
intensities for a structure, or measure a dose. It drives nothing: `stig` gives a number for somebody to set.
