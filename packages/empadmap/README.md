# empadmap

Maps and checks from one EMPAD 4D-STEM scan, offline: what was scanned, where the crystals are, their lattice
spacing and the probe's defocus, how thick the specimen is, whether the dose has damaged it, and how noisy the
detector is. It reads raw files and writes files. The only dependency is NumPy.

Read `TOOL-CARD.md` before trusting a number. Each of these methods has a way to be wrong that looks like an answer.

## Use it

```console
empadmap maps      scan_x128_y128.raw --out maps.npz
empadmap crystals  scan_x128_y128.raw --tmin 0.9
empadmap track     scan_x96_y96.raw --step-a 20 --mrad-per-px 0.2
empadmap focus     a_scan_x128_y128.raw b_scan_x128_y128.raw --nominal -500 -600
empadmap thickness scan_x128_y128.raw --mrad-per-px 0.2 --kv 300 --atoms 6:1 --molar-mass 12.011 --density 2.0 \
                   --vacuum 0:20,0:128
empadmap zone      scan_x128_y128.raw
empadmap dose      1_scan_x64_y64.raw 2_scan_x64_y64.raw --dose-per-scan 5 --adu-per-e 500
empadmap rings     scan_x128_y128.raw --mrad-per-px 0.2 --kv 300 --d-a 4.08 2.35 --rows 0:6 6:128
empadmap noise     scan_x128_y128.raw --adu-per-e 500
```

The numbers above are examples, not defaults: the angle per pixel, the scan step and the counts per electron belong
to one microscope at one setting, so they are required where a result depends on them. `--json` prints one JSON
object, `--out` writes the arrays to an `.npz` file, and the exit status is 0 or 2.

A raw file is 130 rows of 128 float32 a frame, the last two rows not image. The scan size is read from a name holding
`scan_x<fast>_y<slow>`, or given as `--shape SLOW FAST`.

From Python:

```python
from empadmap import crystal_map, crystal_regions, load_empad, track

data = load_empad("scan_x96_y96.raw")
found = crystal_map(data)
print(crystal_regions(found))
motion = track(data, found.disc, found.crystalline(6, 0), step_a=20, mrad_per_px=0.2)
print(motion.coherence, motion.aliases)
```

## What is where

| File | What it holds |
|---|---|
| `data.py` | The raw file, the bright-field disc, shared helpers |
| `maps.py` | Bright-field, dark-field and total maps; the pattern of a scan window |
| `crystals.py` | Lattice fringes in defocused discs: where the crystals are, in one direction or two |
| `zone.py` | Where a bent crystal diffracts strongly and evenly |
| `fringes.py` | Lattice spacing, defocus and focus from the fringes' period and motion |
| `thickness.py` | Thickness from the counts kept inside the detector |
| `dose.py` | Diffraction against dose; the edges of Bragg discs in an averaged pattern |
| `noise.py` | The detector's noise power per electron |

```console
pytest packages/empadmap/tests     # synthetic scans with a known answer, no data needed
```
