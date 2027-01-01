# tiltrecon

Offline tools for the tilt series of one small particle on a thin film:

- `tiltrecon volume`: the series to a volume. It aligns the pictures without markers, finds the tilt axis,
  runs SIRT with positivity, and moves the pictures onto the volume's reprojections.
- `tiltrecon lattice`: two lattice pictures of the particle at one tilt. It takes out the window's shift, the
  scan's drift and an in-plane turn, and says what is left.
- `tiltrecon shape`: two volumes of the particle. It says whether the outer shape changed.

It reads and writes files only, and needs only NumPy. Read [TOOL-CARD.md](TOOL-CARD.md) before you believe a
number.

## Try it

```console
tiltrecon demo demo                                                   # writes a synthetic series
tiltrecon volume demo/series.json --blur-a 4 --out demo/volume.npy
tiltrecon shape demo/volume.npy demo/truth.npy --voxel-a 1 --lowpass-nm 0.6
```

With `--json` each command prints one JSON object. Exit status 0 means that it did what it set out to do, 2
that it could not.

## The files

Pictures and volumes are `.npy`. A series is a JSON file, with paths relative to it:

```json
{"pixel_a": 0.2, "tilts": [{"deg": -70.0, "shape": "s00.npy", "detail": "d00.npy"}]}
```

- `shape` is a dark-field picture (HAADF, or a virtual dark field of a 4D-STEM scan): bright where there is
  mass.
- `detail` is optional: a picture in the same frame and pixel that holds the lattice, such as a ptychographic
  phase summed over its slices. Without it use `--channel shape`.

If the dark field has one value per scan position and the phase lives on an object grid,
`tiltrecon.onto_positions` draws the first in the frame of the second.

The volume's axes are: 0 along the tilt axis, 1 along the beam at tilt 0, 2 across the axis. `VOL.json` holds
the axis, the curve of the axis scan, the mismatch and mass of every tilt, and what was left out and why.

## Use it from Python

```python
from tiltrecon import tomogram
volume, record = tomogram(shapes, details, tilts_deg, pixel_a, axis_deg=None)
```

`tiltrecon.change.compare` and `tiltrecon.volumes.compare` are the other two commands.

## Time

One SIRT iteration on 15 pictures of 200 x 200 px takes about 0.8 s on one core, so a run with the defaults
(80 iterations, three times) takes 3 to 4 minutes. It grows with the cube of the picture's side; `--bin 2` is
8 times faster.

## Tests

```console
pytest packages/tiltrecon/tests
```
