# stemfind

Find a place or a feature in saved STEM and TEM frames: files in, numbers out. NumPy only. Nothing in it
talks to a microscope.

| Command | Question |
|---|---|
| `stemfind holes` | Where is this point after the image turned, as after a change of high tension? Read from the holes of a carbon film |
| `stemfind follow` | Where is this particle in the next frame, and the next, through a tilt series? |
| `stemfind lattice` | Which lattice spacings and angles does this particle show, and could noise have made them? |
| `stemfind beam` | Is the TEM beam's edge in the frame, how big is the beam, how sharp is its edge? |
| `stemfind windows` | Where are a membrane chip's thin windows and the holes milled in them? |
| `stemfind map` | Where are those holes on the stage, once some have been seen again at high magnification? |

```console
pip install .
stemfind holes before.npy after.npy --at 512 430
stemfind follow t00.npy t05.npy t10.npy --at 498 530 --tilts 0 5 10
stemfind lattice particle.npy --field-nm 40 --fcc-a-nm 0.4078
stemfind beam flood.npy --nm-per-px 10
stemfind windows look1.npy look2.npy --out windows.json
stemfind map windows.json seen.json --nm-per-px 120 --centre-px 511.5 511.5 --centre-um 20 -15 --stage-y up
```

A frame is a 2D array in a `.npy` file. Pixels are (x, y) = (column, row), y runs down, and an angle is measured
from +x towards +y. With `--json` a command prints one JSON object. The exit status is 0 when it found what was
asked for, and 2 when it did not or cannot say so clearly.

Each command has its function: `match_holes(dark_holes(a), dark_holes(b))`, `locate`, `follow`, `read_lattice`,
`find_beam`, `find_windows`, `fit_map`, `group_shift`.

**Read [TOOL-CARD.md](TOOL-CARD.md) before believing an answer**: it says what was checked, and when each one lies.

Tests, on synthetic frames with known truth: `python -m pytest tests`.
