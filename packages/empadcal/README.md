# empadcal

Calibrate an EMPAD 4D-STEM scan from its own data, before anything is measured with it: the detector's angle per
pixel, the scan's real steps, rotation, mirror and shear, and the probe's signed C10 and C12. NumPy only, no window,
and nothing here talks to a microscope: it reads files and prints numbers.

Why: every aberration and every ptychographic reconstruction from a 4D scan rests on two numbers that are usually
taken from a table, the scan step and the angle per pixel. An error in them goes straight into the result: C10 and C12
scale as step over angle. On the scan generator this was written for, the real step was 0.85 to 0.89 of the nominal
one.

Read `TOOL-CARD.md` first. It says what each method needs, what it was checked against, and when it lies.

## Use

```console
empadcal moved   scan_x64_y64.raw                                   # did the beam move at all?
empadcal disc    scan_x64_y64.raw --alpha-mrad 30                   # mrad per pixel; is the disc clipped?
empadcal bragg   scan_x64_y64.raw --ht-kv 300 --mrad-per-px 0.74 --d-nm 0.1442     # the same from a crystal
empadcal lattice frame.npy --field-nm 36.4 --d-nm 0.1442            # is the STEM frame's scale right?
empadcal ruler   scan_x64_y64.raw frame.npy --field-nm 36.4 --nominal-step-nm 0.35 # the steps, from a frame
empadcal thon    scan_x64_y64.raw --ht-kv 300 --mrad-per-px 0.74 --focus under     # the steps, from a film
empadcal shadow  scan_x64_y64.raw --ht-kv 300 --mrad-per-px 0.74 --step-nm 0.114 --rotation-deg 0   # C10, C12
empadcal parallax scan_x64_y64.raw --mrad-per-px 0.74 --step-nm 0.114       # C10, C12 and the rotation, near focus
```

The numbers above are examples, not defaults. With `--json` each command prints one JSON object. Exit status 0 means
it has an answer, 2 that it has none; `moved` also exits 2 on "no structure" and "no beam", so a script can stop
there, and `parallax` exits 2 when its answer is not trusted. `thon` and `shadow` also say whether the answer is `trusted`.
A raw file whose name does not say `scan_x<fast>_y<slow>` needs `--shape SLOW FAST`.

## With empadtune

`disc`, `thon` and `ruler` print the arguments `empadtune fit` takes: `--mrad-per-px`, `--step-nm`, `--ratio` and,
from `thon` and `parallax`, `--rotation-deg`. The frame and the signs are the same in both: x right and y down on the detector,
C10 > 0 under focus, C12 as a magnitude and a direction. empadcal does not import empadtune.

## How it is built

| File | What it holds |
|---|---|
| `data.py` | The raw file, the mean pattern, the disc, the dark-field image |
| `edge.py` | A circle through the disc's edge, and its radius by direction |
| `bragg.py` | A known crystal's diffracted discs |
| `lattice.py` | Lattice peaks in a STEM frame |
| `ruler.py` | The scan registered to a STEM frame |
| `shadow.py` | C10 and C12 from the shadow's shift and from the phase slope |
| `parallax.py` | C10, C12 and the rotation from the shifts of virtual bright-field images |
| `thon.py` | The steps and the defocus together, from Thon rings |
| `moved.py` | Did the beam move? |
| `geometry.py` | The scan matrix and the defocus matrix, and how they are read |

Tests: `pytest packages/empadcal/tests`. They run on synthetic scans by wave optics, without any file or hardware.
