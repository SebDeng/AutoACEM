# ptychocheck

Is a ptychographic reconstruction real? A solver's loss does not say: it falls with freedom, and it can be the same
for a right and a wrong probe. These checks ask the reconstruction and the data instead. Everything is offline:
files in, numbers out. NumPy, and h5py to read PtyRAD model files.

Read `TOOL-CARD.md` first: it says what each check was held to and when it lies.

| Command | The question |
|---|---|
| `raster` | How much of the phase is the scan raster printed into the object, and which peaks are not? |
| `overlap` | Is this lattice peak the one the patterns hold, or a copy displaced by a raster vector? |
| `frc` | Two independent scans of one field: down to which spacing do they agree? |
| `halves` | Two halves of one scan: do the Fourier phases of their lattice peaks close? |
| `scan` | What did the position refinement do to the scan: steps, angle, direction, what is left? |
| `probe` | The probe's aberrations to third order, from its far-field phase |
| `synth` | A synthetic 4D set at a chosen dose, to learn whether the dose or the data is at fault |

## Try it

```console
ptychocheck synth demo --scan 36 36 --step-a 1.5 --kv 300 --conv-mrad 20 --mrad-per-px 1 \
    --defocus-a 200 --electrons 5000 --lattice-a 2.5 --window 64
ptychocheck raster demo/truth.npz --dmin 1.2 --dmax 6
ptychocheck probe demo/truth.npz --kv 300
```

On a real one:

```console
ptychocheck raster model.hdf5 --dmin 0.9 --dmax 6 --patterns scan.raw --flip-ud yes --json
ptychocheck frc scan_a.hdf5 scan_b.hdf5 --mask-raster
```

With `--json` a command prints one JSON object. Exit status 0 means it gave an answer, good or bad (`raster` puts the
verdict in `pass` and `why`); 2 means it could not.

## Input

- A PtyRAD `.hdf5` model file (object phase, pixel, positions and their shifts, probe).
- An `.npz` with `phase` (rad) and `dx_a`, and for the checks of the scan `positions` (top-left corner of each probe
  window, (y, x) in object px, slow index first), `scan_shape` and `window_px`; `probe` for the probe check.
- A bare phase `.npy` with `--dx`, for `frc` and `halves`.
- Patterns: a `.npy` of (slow, fast, rows, columns), or an EMPAD `.raw` (float32, 130 x 128 a frame). The patterns as
  recorded; `--flip-ud yes` says their rows were reversed for the reconstruction.

Of several object modes the first is used, and its slices are summed.

## From Python

```python
from ptychocheck import disc_check, load, load_patterns, raster_test, verdict

recon = load("model.hdf5")
result = raster_test(recon, dmin=0.9, dmax=6.0)
data = load_patterns("scan.raw", recon.scan_shape)
result = verdict(disc_check(result, data, flip_ud=True))
```
