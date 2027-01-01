# empadtune

Measures the aberrations of a STEM probe from one EMPAD 4D-STEM scan, and works out what to send to
the corrector. It needs no tilted tableau and no corrector software for the measurement: a defocused
scan of thin amorphous film is enough. It reads files and prints numbers. **It never talks to a
microscope.**

Read `TOOL-CARD.md` before you believe a number: it says when the tool lies.

## Try it, with no data

```console
uv run empadtune demo
```

A synthetic probe is scanned, measured and corrected twice. Each round prints the true terms beside
the ones read. It takes about a minute.

## On a real scan

```console
empadtune look scan_x64_y64.raw --step-nm 0.35 --mrad-per-px 0.70
empadtune fit  scan_x64_y64.raw --step-nm 0.35 --mrad-per-px 0.70 --rotation-deg -90 --out a.json
empadtune plan a.json --calibration mycolumn.toml
```

`look` takes seconds: it reads the scan's rotation and the defocus, and says when the defocus must
change before a fit. `fit` gives C10, C12, C21, C23, C30, C32 and C34 with errors. `plan` turns fits
into corrector terms (A1, B2, A2, C3, ...) and the values that would take them out, within the bounds
your calibration file sets. `series` takes two or more fits at different defocus and removes what the
detector, not the probe, puts into each term.

The calibration file is one column's. `response` builds yours from known pulses: fit, send a value, fit,
take it back, fit. It only reads the fits and a list of them, in the order they were taken:

```toml
# pulses.toml
[[fit]]
file = "a.json"
[[fit]]
file = "b.json"
sent = ["A1", 20, 0]   # term, x and y in nm: what stood during this fit only
[[fit]]
file = "c.json"
```

```console
empadtune response pulses.toml --calibration start.toml --out mycolumn.toml
```

`start.toml` needs one line, `turn_deg`. The output holds each pulsed term's gain and turn with errors;
what a pulse did to the other terms is printed. See `TOOL-CARD.md`, "Calibrating a column".

## How it works

Every frame of a defocused scan is a Ronchigram, a shadow image of the specimen. At scan position
`p`, the angle `theta` shows the specimen point `p + grad W(theta)`, where `W` is the aberration
function. Move the probe by one scan step `dp`, and the feature seen at `theta` moves to `theta + u`
with

    grad W(theta + u) - grad W(theta) = dp

The tool follows many patches of the Ronchigram from each scan position to the next, for the fast and
the slow step, averaging over all pairs of neighbouring frames. That gives `u` across the aperture,
and the relation is linear in the aberration coefficients, so a least-squares fit returns them all.

The idea is that of US patent 6,552,340 (Krivanek, Dellby and Lupini), which describes it for a
shifted probe and a camera. Google Patents lists the patent as expired; that is not legal advice. The
related route through virtual bright-field images is Lupini, Chi and Jesse, J. Microsc. 263, 43
(2016); at the small steps and large angles used here those images are undersampled.

## The parts

| File | What it holds |
|---|---|
| `terms.py` | The aberration function, its terms and its gradient |
| `data.py` | The EMPAD raw file and the bright-field disc |
| `geometry.py` | Rotation, handedness and defocus from one central patch |
| `fit.py` | The patch shifts and the fit |
| `series.py` | The probe's terms told apart from the detector's distortion |
| `plan.py` | The corrector's convention, the calibration file, the values to send |
| `response.py` | Gain, turn, mirror and knock-on from fits around known pulses |
| `sim.py` | Synthetic scans, and a column with a corrector that is not what it says |
| `cli.py` | The command line |

Only NumPy is needed. Nothing is imported from `autoacem` or the other tools.

```console
uv run pytest packages/empadtune/tests
```
