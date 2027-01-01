# Tool card: ptychocheck

For an agent or a person about to believe a ptychographic reconstruction. The real data behind the numbers below
are EMPAD scans at 300 kV, reconstructed with PtyRAD: a gold particle about 11 nm thick on carbon, and thin carbon
film. The methods were first written as scripts that are not published, and the real-data figures come from those.
**This package has run on synthetic data only.**

## Why not the loss

The final loss can be the same to a fraction of a per cent for defoci that differ three times, for the wrong sign of the
defocus and for another astigmatism angle. At low dose it may not change with the scan's rotation or the patterns' flip
either. It falls with more slices whatever their thickness, and with less overlap between probes. It can rank close
variants on one set; it does not prove any of them.

## The order to ask in

1. `raster`, with `--patterns` if they are at hand. Put the raster's own first harmonic (the scan step) inside the band.
2. `overlap` on a thin crystal, if a lattice peak is to be measured or named.
3. `frc --mask-raster` on two independent scans of one field. One scan started twice shares its noise, which proves
   nothing.
4. `halves` only when there is no second scan, for reproducibility.

A rule: **scan step <= half the smallest lattice spacing to be kept.** Above it the lattice can come out displaced by
a raster vector and the raster prints. On thin film a 1.15 A step printed 0.49 of the band, 0.79 and 0.56 A nothing.
On the 11 nm particle a 0.56 A step passed with a single slice; 1.15 A passed with several slices and the right
defocus; 1.6 A and coarser failed.

## raster

Fits the raster to the positions the model ended with, reads the phase's spectrum at every harmonic in the band, lists
the strongest peaks off the raster, and pairs those that differ by a raster vector. `pass` is false when the print is
over 0.05 of the band's rms, when aliased pairs are, when no harmonic lies in the band, or (with patterns) when the
strongest peak has no diffracted disc. `bright_over_dim` says where a peak lives: its amplitude over the top quarter of
the phase against the lower half. A particle's fringes sit on the particle; the print is everywhere.

- Real: separated runs that a person read as artefact (0.1 to 0.8 of the band) from clean ones (0.00 to 0.02) on the
  particle and the film. A harmonic can sit beside a lattice spacing, so the eye and the loss miss it.
- **It sees only the band.** With a 0.80 A step and a band from 0.9 A, a mesh plain to the eye passed. The command
  refuses to pass a band with no harmonic at all. Long, wavy backgrounds (5 to 6.5 A, one of them from
  a wrong step) also passed a band that ended at 4 A.
- **A lone copy passes.** If the whole lattice came out displaced there is no pair to see. Only the patterns
  (`--patterns`, `overlap`) or another raster tell. The tests show this.
- **Pass does not mean right.** Runs seeded with a defocus 29 nm off passed and did not look like the particle at all.
- A lattice spacing that falls on a harmonic reads as the raster. Scan again with another step or rotation.
- On a small field (synthetic, about 50 A) a strong lattice cut off by an edge leaks along a line and can read as up to
  0.08 of print that is not there, and the pairing tolerance (4 Fourier px) can pair true orders.
- Spacings follow the scan step put in: a step 5 % wrong gave a lattice 5 % wrong, and passed.

**The disc check** (`--patterns`) looks for each peak's disc in the mean pattern. On the particle it rejected the
displaced copy and confirmed the true reflection, but its radius is good only to about 1 px, and a repeat set of
the same lattice scored 4.3 against the threshold of 5 and was refused. On synthetic
sets with a 64 px detector and 5 000 electrons a pattern it also refused true peaks (1.6 px out in radius, or a score
of 3). It is a filter, not a ruler: a refusal asks for a look at the patterns. Discs under 8 px or
over 28 px from the centre are not judged (`in_data` null).

## overlap

Takes one scan frequency out of the patterns and asks across which disc edges its amplitude steps.

- Checked on synthetic thin crystals only. The true member won for
  the true peak and for two displaced copies, in four settings (two without noise, two at 20 000 and 50 000
  electrons a pattern), the spacing read within 3 %. With
  the disc only 8 px out and 5 000 electrons the member was still right and the spacing 9 % out.
- **It fails on a thick crystal.** On the 11 nm particle the amplitude shows rocking bands, not disc edges: it gives the
  direction of g, not its length. Compare `best_score` with `runner_up_score` before believing it.

## frc

Detrends, registers by phase correlation, and correlates ring by ring; 1/7 and half-bit crossings are read from a
seven-ring average, and the band means are the thing to read first.

- Real: two scans of thin carbon agreed to 0.83 nm (1/7) when the probe was seeded with its measured
  astigmatism, and to 2.0 nm with a pure defocus. A second pair gave 0.68 and 2.6 nm.
- **Two scans on one raster share its print.** Unrelated films then correlate at the harmonics; `--mask-raster` leaves
  them out. The tests show this. The print can also pull the registration to zero shift (not measured).
- **A wrong registration gives about 0, a searched one gives more than 0.** Searching alone gave 0.03 to 0.09 on
  these films, so compare with a control. Give `--shift` from the virtual images and `--radius` of about 1.5 scan
  steps, and distrust a shift found on the edge of the search. A perfect lattice registers equally well at every
  lattice vector.
- It measures agreement, not truth: both scans reconstructed with one wrong model can agree.

## halves

Compares phases at the lattice peaks with no registration; closures of 0 mean one lattice, about 90 deg on average
means none.

- Halves of one scan can close to a few degrees **at any defocus, the wrong sign included**, while the spacings move
  with it. So it shows reproducibility, never the right model or scale.
- The halves' own raster is twice as coarse, and a peak that closes can be the lattice plus a raster vector: run
  `raster` on each half.
- `common_shift_a` is known only up to a lattice vector, and with few peaks some shift always fits. Read the closures.

## scan

The steps, the angle and the fast direction of an affine fit to the positions, before and after refinement. Checked
on a known affine. It reports what the solver did, not the true step: on film the solver left the scan at its start to
0.5 % whatever the probe. Measure the step independently.

## probe

Fits C1, A1, B2, A2, C3, S3, A3 to the far-field phase of the strongest mode, by phase steps first, so nothing is
unwrapped. `chi = 2 pi / lambda x [C1 t^2/2 + A1 t^2 cos 2(p-p0)/2 + B2 t^3 cos(p-p0) + A2 t^3 cos 3(p-p0)/3 + C3 t^4/4
+ S3 t^4 cos 2(p-p0) + A3 t^4 cos 4(p-p0)/4]`, azimuths in the frame of the patterns as the solver saw them.

- Checked on synthetic probes: known terms came back exactly. On a real probe, none with a known answer.
- **The low orders are mostly the seed's.** PtyRAD seeded at 10, 20 and 30 nm came back with 9.9, 20.1 and 30.2 nm, and
  kept an astigmatism of 11 nm it was given. Reading back C1 and A1 does not measure the microscope.
- The sign is a convention: without `--sign` it is chosen so that C1 is positive.
- `fits` is false when the phase turns by more than pi a pixel or 0.5 rad rms is left over. Believe no number then.

## synth

Writes a film, a thick part and a square lattice as counted patterns with the truth beside them. Reconstruct it at a
high dose and at the real one. One such control recovered a large lattice at well under one electron per
bright-field pixel and at 100 times that; at neither dose did it recover the 2 rad step of the thick part, because 50
iterations did not build the low frequencies. So at low dose judge by a lattice or an FRC, not by the phase against a
bright-field image. The set is a single slice with a known probe and exact positions, so success on it is necessary, not
sufficient.

## What it does not do

It reconstructs nothing, measures neither the scan step nor the camera length, reads no depth (slices are summed), and
does not correct what it finds.
