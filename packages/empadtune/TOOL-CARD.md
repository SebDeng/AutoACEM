# Tool card: empadtune

For a person or an agent about to tune a probe with it.

## What it needs

1. **Thin amorphous film over the whole field.** No hole, no edge, no crystal. The film is the texture
   the patches are followed by.
2. **A defocus that moves the shadow by 1.5 to 9 detector pixels per scan step.** That is
   `|C10| = step / (pixels x mrad per pixel)`. `look` says whether a scan is in range and what to
   change. Patches must stay inside the disc: a patch moves by less than its own size.
3. **The real scan step.** Every coefficient scales with it. A nominal step can be wrong by a factor
   of two or more: measure it on a lattice at the same scan size.
4. **The detector's angle per pixel**, from the disc of a known convergence angle.
5. **The scan's rotation against the detector.** `look` reads it from the scan, up to 180 degrees: an
   over-focused probe and a half-turned scan look the same. Read it once from a probe you know to be
   under focus, and read it again whenever the scan rotation changes.
6. **The slow step over the fast step**, if they differ.

## What the synthetic scans say

A random weak-phase film, Poisson noise, 300 kV, 21.4 mrad. The true probe has terms to third order.
Errors are the distance from the truth.

| Scan | C10 nm | C12 nm | C21 um | C23 um | C30 um | C32 um | C34 um |
|---|---|---|---|---|---|---|---|
| A: 20 x 20, step 0.9 nm, 0.35 mrad/px, 8 px a step | 0.2 | 0.1 | 0.01 | 0.01 | 0.3 | 1.0 | 0.6 |
| B: 24 x 24, step 0.35 nm, 0.70 mrad/px, 1.7 px a step | 0.6 | 0.3 | 0.02 | 0.01 | 0.2 | 2.2 | 0.3 |
| B with the window's pull left in | 9.8 | 1.5 | 0.06 | 0.03 | 1.6 | 1.2 | 1.8 |

C10 was 300 nm in both, with 54 000 electrons a frame. Row B is the worse of two film patterns, the last
row one of them.

Patch shifts read from a windowed correlation are pulled toward whole pixels. Left in, that also moved
C12 by 2 nm and C32 by 7 um on scan A. The tool divides the window's own correlation out.

These scans have a perfect detector, a perfect scan and no drift. They test the arithmetic.

## On a column

An earlier version of this fit, with the pull still in it, has run on one corrected 300 kV column. In
two comparisons with the corrector's own tableau, A1 and B2 agreed. A2 differed by a constant of
about 0.1 um. C3 disagreed, S3 and A3 read high. Used alone for two rounds, it took a badly aligned
probe to one the tableau then called good. **The version here has not been compared with a tableau
yet.** Do that first: see below.

## When it lies

- **A1 and the step ratio look the same.** In one scan, an error `e` in slow/fast reads as a C12 of
  `|C10| e / 2`: 1 % at 400 nm of defocus is 2 nm. `fit` prints this floor. Measure the ratio at the
  same scan size to better than 0.5 %, or use `series`.
- **The detector's distortion looks like aberrations** in proportion to the defocus. A radial one reads
  as C30, an elliptical one as C12. `series` removes it, given two or more scans at least 50 nm apart
  in defocus.
- **The errors printed are statistical.** Patches overlap, so they are also too small:
  on scan B, C32 was off by five times its printed error.
  They know nothing of the step, the ratio, the rotation or the distortion.
- **The third order is weak at small angles.** C30 acts as the cube of the angle. At 21 mrad 1 um of C30
  is at the edge of what a scan of this size shows; at 9 mrad nothing useful is left.
- **Terms above third order are left out** unless `--order` asks for them, and then they lean on the
  lower ones. A probe with large B4 or A4 puts some of them into C21 and C23.
- **A scan rotation wrong by 180 degrees turns the sign of every term.** The sizes stay right and the
  residual stays small, so nothing in the fit shows it. A probe you know to be under focus must read
  C10 > 0.
- **Warnings are part of the answer.** A weak peak, a large residual or many rejected patches mean that
  the field, the step or the geometry is not what you said.

## Calibrating a column

`plan` needs a file such as `calibrations/acem_300kv.toml`, which is one column's. Copy it, and:

1. Measure the same probe with this tool and with the corrector's own tableau.
2. Turn `turn_deg` until B2 agrees in direction. Then A1 and A2 must agree too, in sign and direction.
   If A1 and A2 come out mirrored, set `mirrored = true`. If nothing fits, the rotation or a
   scan flip is wrong: do not go on.
3. Take each term's `gain` and `response_turn_deg` from pulses, with `empadtune response`. Fit, send a
   known value along x, fit, take it back, fit, then the same along y, at even time steps.
   - A response is the pulsed fit minus the mean of the fits on either side, so steady drift cancels. A
     pulse with only one such fit beside it is used, and flagged: drift is in it and not in its error.
   - **x and y are both needed.** Along one line (x and -x too) a turn and a mirror look the same; the
     term is then left out of the file. C3 has no direction and needs one pulse.
   - If the pulses say the mirror is set wrongly, the file has it changed: do step 2 again. If the terms
     disagree about it, a sign or an axis was sent wrongly, and nothing is written.
   - Turns of A1, B2 and A2 that are 2, -1 and 3 times one angle mean `turn_deg` is too large by it.
   - The errors are the fits' own or the scatter of the fits without a pulse, the larger. Three such fits
     give one sample of the scatter; take more. A knock-on is marked when it is over four times its error.
     One that comes with a change of C1 may be the detector's distortion ("When it lies").
4. Put in `max_step` only for terms you have checked. A term without a gain and a bound is never
   planned.

Compare again on another day before you trust a correction to it.

## What it will not do

- Send anything. `plan` prints values; how they reach your corrector, with which caps and which undo, is
  your site's code. `probetune` has a ledger and caps for CEOS correctors.
- Move the defocus, the scan or the stage.
- Judge the probe. After a correction, look at a lattice or run a tableau.
- Correct fourth- and fifth-order terms.
