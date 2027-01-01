# Tool card: stemfind

Six offline readers of saved frames. The methods were first written as scripts that are not published. "On real
frames" below means those scripts: **this package has been run on synthetic frames only.**

All of it needs: a 2D array in a `.npy` file, linear in the signal, not saturated, and the scale you give it. It
carries no scale of its own.

## holes: the same place after the image turned

Dark regions are fitted with circles on their rims, also when the frame cuts them. The holes of the two frames are
paired by every turn, scale and shift that two of them suggest, and the one that pairs the most holes with the least
residual carries the point over.

- **Needs** dark holes in bright film (HAADF), three or more in both frames, taken at the same stage position and
  about the same field. The holes together should cover at least 3 % of the frame, and the film at least half of it.
- **On real frames**: one pair, before and after a change of high tension, with three holes in both: rms about 1 px. A
  closer picture of the marked particle, turned by the angle found, then matched the new frame. Correlating the whole
  field, or matching one hole's rim, does not do this: a round hole correlates at any angle.

**When it lies**

- A regular array of holes looks the same after a quarter turn. Four holes on a square give four equal answers; it
  then says NOT CLEAR and exits 2 (tested).
- If the stage also moved by a pitch or more, the pairing of the most holes is not the true one, and nothing warns.
- Three holes of an isosceles triangle fit a mirrored frame as well. A change of high tension does not mirror the
  image, so the unmirrored answer is the one given, and the mirrored residual is printed.
- Two holes are never called clear.

## follow: one particle through a series

Both frames are filtered to the particles' size (difference of Gaussians, 2 and 7 px by default), a square around the
particle is cut from the last frame, and normalised cross-correlation finds it in the next one.

- **Needs** neighbours: the square must hold a pattern, not one particle. The filter's widths are in pixels, and the
  default suited particles of some 10 nm at 1.5 nm a pixel: set `--blob-px` for another scale.
- **It stops** when the peak is under 0.45, or when the runner-up is over 0.85 of the peak and within 0.08 of it. With
  `--tilts`, the last step predicts the next: a peak within 50 px of it, with the runner-up over 150 px away, is taken
  from 0.2 up. The prediction only confirms the strongest peak, and never picks the runner-up instead. These numbers
  come from a few tilt series of one kind of specimen, not from a study.
- **On real frames**: it followed particles on carbon through tilt series in which whole-frame correlation slid along
  the rim of a hole. A correct peak can have a runner-up nearly as high: that is why a tie asks for a small margin as
  well as a high ratio.

**When it lies**

- High tilt. The picture shortens across the tilt axis, and a tilt step changes it most there: from about 55 deg on the
  peak can fall below 0.45 at the right place. It stops there, or goes on by the prediction alone. It does not undo
  the shortening: stretch the frames back first.
- Look-alike neighbourhoods, such as particles strung along a rim, tie.
- A rim much brighter than the particles pulls the answer along itself. On synthetic frames, with a rim twice as
  strong as the particles the answer was 3 px off, and from three times on it was a tie.
- **It can be sure and wrong.** On synthetic film with holes and no particle, turned between the frames, it was sure
  of a false place in two of four pairs (0.55 over a runner-up of 0.46, and 0.77 over 0.63). It is no tool for a
  turned image: use `holes`.
- It follows whatever was marked. Errors add up over a long series: check the last frame by eye.

## lattice: one particle's spacings and angles

A square around the particle (the brightest place, or `--at`) is Hann-windowed and transformed. Each peak is given
with its spacing, its direction, and its power over the median of its own ring.

- **The null.** In white noise the strongest of N pixels passes a known limit with a known chance. Only peaks past
  the limit for `--chance` (0.01 a crop) are listed. For a 20 nm crop at 0.04 nm a pixel the limit is 22 times the
  ring; a list without a limit shows noise spots of 13 to 17 times. At a chance of 0.1, 200 crops of white noise gave
  17 false hits, and 200 of blurred noise 19.
- **The second look.** The same spot is read in the squares beside the particle. One that is there too is marked: it
  comes from the scan or the film. This needs a field of about 2.5 crops or more; otherwise `elsewhere` is null.
- **On real frames**: gold particles in HAADF. {111} read 0.2351 nm (0.2355 true) in a 30 nm field. The limit and the
  second look were not in the scripts and have not been run on real frames.

**When it lies**

- **The scale.** The same gold {111} read up to 2.5 % large in one size of field and 1.6 % small in another. Gold
  and platinum differ by 4 %: calibrate the field before naming a metal by a spacing.
- Drift shears the picture: an angle that should be 90 deg can read some degrees off.
- The limit is for noise. Edges, a neighbour's lattice, detector lines and the sidelobes of a strong spot are not
  noise, and can pass it.
- A periodic scan or reconstruction artefact is sharp and strong. In a ptychographic reconstruction, spots at the
  harmonics of the scan step can pass for a lattice: they are as strong on the film as on the particle. The second
  look catches that only when film is in the frame.
- No spots means no lattice plane near enough to edge-on, or a blurred probe, or a saturated particle. It cannot say
  which.

## beam: the edge of the TEM beam

What lies above a tenth of the lit level is the beam, since a camera reads next to nothing outside it and even thick
membrane reads more inside it. The region's outline, without the frame's border, is fitted with a circle, and the
radial profile across the edge gives the radius at half height and the 90 to 10 % width. A sharp edge is the
condenser aperture imaged on the specimen: parallel illumination. A soft one is a converging or diverging beam.

- **On real frames**: one beam read within 2 % of the diameter it was set to, with over half of its edge in view.
  Membrane can be darker than half the lit level, so a cut half way would fit the specimen's window instead of the
  beam. That is why the cut is at a tenth.

**When it lies**

- A camera with a dark level over a few per cent of the lit one: subtract the dark frame first.
- An opaque specimen edge in the beam is fitted as if it were the beam's. An outline that is not round is refused
  (tested with a rectangle); part of an arc of something else is not.
- With little of the edge in view the size leans on the edge being a true circle. With 11 % of a perfect one in view
  the radius was right to 0.5 % on synthetic frames; a real edge that is a little out of round was not tried.
- The profile runs 60 px to each side of the edge. A beam under some 40 px in radius gives no width, and a wide edge
  reads too sharp: 46 px as 42, and 72 px as 50.

## windows: thin windows and the holes in them

A window is a region above a quarter of the way from dark to bright. A hole is a patch brighter than half way from
its window's film to its brightest. If one window is fully open, each hole also says how near it comes to that.

- **Needs** a clean low-magnification frame: average several short looks. Windows of 400 px area or more, holes of
  6 px across or more.
- **On real frames**: it ran on one chip and missed some of the holes. None with a known answer.

**When it lies**

- It misses holes whose cover is crumpled: bright on average, but broken up.
- A torn window sets its own scale by the tear, and its real holes drop out (tested).
- "As bright as open" does not mean empty: without an objective aperture a single layer is close to invisible.

## map: from the map's pixels to the stage

`windows --out` gives the holes on the map, and a JSON list `[[x, y], ...]` the stage positions, in um, of holes seen
at high magnification. From the nominal map it pairs them within 2.0, 1.2 and 0.8 um, and fits an affine map. A
window whose holes sit together off that map gets one shift of its own, when it matches two holes and half of them.

- **On real frames**: it ran on one map. None with a known answer.

**When it lies**

- **False sightings pull it.** Folds in a film taken for holes shift the scale and the turn, and the residual does not
  show it (tested). Give it sure sightings only.
- The nominal map must be within 2 um everywhere, and a hole that lies nearer than its error to another one's
  sighting can take it.
- It is as good as the stage's read-back. Check how well the stage comes back to a place after a long move.

## What it does not do

Move a stage, take a frame, or choose a particle. It reads no vendor formats, undoes no distortion, and indexes no
zone: `--fcc-a-nm` names the nearest reflection, nothing more.
