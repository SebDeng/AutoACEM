# stemfocus

A tool for agents. It brings a STEM probe from wherever it is to near focus on amorphous or nanocrystalline
material such as a Pt cap, in a few steps, by the defocus rings and a short sweep. It is what comes before
`probetune tune`. The core needs only NumPy, it has no window, and it depends on nothing in AutoACEM.

Two frames a known step apart are enough to say where focus is: a defocused probe is a disc, its rings in the
frame's spectrum give the disc's size, and the change between the two frames gives the side. A short sweep then
checks the answer, and only the sweep can make a run say "near focus".

Its method is pinned to frames recorded on one 300 kV probe-corrected column. On a column it has not driven before,
watch its first run. Read [`TOOL-CARD.md`](TOOL-CARD.md) first: it says when the tool is right to use and when it
lies.

## Try it, with no microscope

```console
uv run stemfocus focus --backend sim --json
uv run stemfocus status --backend sim
uv run stemfocus report --backend sim
```

The simulator rehearses the procedure: refusals, limits, the stop, the beam, the record. It cannot say whether the
rings read a real specimen.

## Your own column: what to measure

Copy `src/stemfocus/profiles/acem_spectra_ultra_300kv.toml` and pass yours with `--profile`. Lengths are in metres
along each stage's own axis: the displayed objective, or the Z read-back. Unknown keys are refused.

| In the profile | What it is | How to get it |
|---|---|---|
| `slope` of `[coarse]`, `[medium]` | Disc radius per length of Z | A Z series, below. Near the convergence angle in rad x how far the stage really moves per length it reads (0.79 on the shipped column) |
| `slope` of `[fine]` | Disc radius per length of displayed objective | A focus series, below. Near the convergence angle in rad x physical over displayed defocus (1.37 on the shipped column) |
| `texture_threshold`, `texture_radius_m` | How much texture a frame near focus has, and how near | A focus series on your material: the texture at focus, and far from it, where the floor lies |
| `[sweep] min_contrast`, `min_texture` | What a real peak looks like | The same series, and one on a featureless view |
| `[walk] min_contrast` | The same for a walk in Z | A Z series through focus, upward only |
| `[z] approach_m` | More than the stage's backlash | Approach one height from above and from below, and compare the focus |
| `[dose] current_pa` | The screen current | Measured on the day |
| `[end] field_m` | The field left for the next tool | The field your corrector's tableaux are read at |

A series is ten or more frames through focus along one axis, at the field of the stage it is for. Out of focus, a
frame's power spectrum has its first zero at `k = 0.610 / R`, where `R` is the disc's radius. Fit `R` against the
distance from focus: the line's slope is `slope`, and its offset is `intercept_m`. Then start the tool from several
known distances and compare what it says with the series. The shipped 80 and 60 kV profiles are
provisional: scaled from 300 kV by the convergence angle.

The policy ships off. What a site has to state before a column run (the Z window, the dose budget, the address) is in
the tool card.

## How it is built

| Layer | File | What it holds |
|---|---|---|
| The rulers | `rulers.py` | The rings and the sharpness score: pure, pinned to real frames |
| The method | `plan.py` | A generator that yields intents, and touches nothing |
| The driver | `driver.py` | The stop, the beam, the limits, read-backs, the record |
| The backends | `backends/` | AutoScript, and a simulator |
| The numbers | `profiles/*.toml` | A column's numbers, each with its reason; the shipped policy is off |
| The door | `session.py`, `cli.py` | Refusals before dose; one command, a status, a report |

## Tests

```console
uv run pytest packages/stemfocus/tests
```

They need no hardware. `tests/test_stemfocus_real.py` holds the rulers to crops and spectra of real frames.
