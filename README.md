# AutoACEM

AutoACEM automates an aberration-corrected scanning transmission electron microscope (STEM): imaging, focusing,
surveys, drift measurement, 4D-STEM scans and corrector tuning, from a console, a command line or Python. It comes with
a digital twin, a simulated microscope that answers the same commands, so you can try everything here on a laptop.

AI agents wrote nearly all of it, and some of them ran the microscope. [Who did what](#who-did-what) says which parts.

![The AutoACEM console on the digital twin, after an autofocus run on a simulated gold film](docs/screenshots/console-autofocus-twin.png)

*The console on the twin. The specimen is a simulated gold film. Top left is the frame before autofocus, bottom left one
of the search's frames, right the frame it ended on.*

## What works, and what does not

**On the digital twin**, all of this runs and is tested:

- 19 workflows ("recipes"): single frames, autofocus, stigmation, focal and tilt series, atlases, finding and following
  the edge of a grid, drift, aberrations, iDPC and ptychography scans, and beam patterning.
- The operator console, with sessions, stored frames and a searchable list of workflows.
- TEM mode commands and a corrector client.
- A rehearsal of a whole session, from a fresh start through focus, probe tuning and tilting to an atomic-resolution
  image. Of the twin's two specimens in `configs/twin-trial.yaml`, it finishes on the second. On the first it loses the
  field while tilting, a known hard case.
- The standalone tools below, each on its own simulator too.

**On a real microscope**, it has run on one column: a Thermo Fisher Spectra at Yale, through the vendor's AutoScript
client. Not every part has run there, and many recipes have run only on the twin. As far as we know it has not been
tried on any other column. Expect to measure your own limits, rotations and detector levels first.

**Not there yet:**

- Other vendors. The interface is meant for them, but only the AutoScript adapter exists.
- Pausing a run and resuming it. A run can be stopped at the next step.
- Typed tools for AI agents with an allowlist. Agents use the command line today.
- A lock between programs. Run one AutoACEM process at a time against a real column.
- An installer.

The twin is good for developing and rehearsing. It is not evidence that something will work on your specimen.

## Who did what

AI agents did most of the typing here, and some of the microscope work. This section says which, so you can judge the
rest of the page.

**Written by AI agents: nearly all of it.** The code, the tests and the documents were written by AI coding agents
(Claude, in Claude Code), working for Sebastian Deng. This repository is a cleaned copy of a private one. There, 956 of
the 1,003 commits made in 2026, merges not counted, name an agent as co-author. The other 47 do not say who wrote them.
Agents also picked the files for this copy, removed what was private and wrote this README. We do not claim that a
person has read every line.

**Run by AI agents on the real microscope.** In these sessions an agent sent the commands itself: it moved the stage,
took and judged images, and tuned the corrector. All of them were on one column. Between 2 November and 17 December 2026
agents were driving it for about 127 hours, counted from their own transcripts, and a person was often there too.

| Session | What the agent did | What came out |
|---|---|---|
| 2 to 3 Nov | Recorded a focus data set of 1,600 points on platinum | Finished: 6,400 images. Nobody was at the column from about 01:00 to 08:20 |
| 3 Nov | Measured the corrector for the first time | The first six measurements were all invalid: the probe was too far from focus. Sebastian tuned it by hand, and later ones that day were valid |
| 5 Nov | First run of `probetune` on the column | D50, the corrector's measure of probe size, went from 861 to 54 pm in 4 minutes |
| 5 to 6 Nov, overnight | Compared `probetune` with the vendor's own tuning | Faster and with less dose, but no sharper on a lattice. Its quick mode twice said it had succeeded when it had not |
| 6 to 7 Nov, overnight | 13 timed runs, from a reset column to an atomic-resolution image of SrTiO3 | 5 passed, by a rule the agent had written itself. Of the last five runs, a planned series, 2 passed; a third failed through a bug in the judging code. Median time 37 minutes |
| 7 Nov | Measured how the corrector answers each write, in about 10 hours | Three of the gains in use were wrong |
| 13 Nov | A live demonstration on SrTiO3 | Atomic resolution in 36 minutes. The agent's own judge failed the image by a hair (1.209 against a limit of 1.2); Sebastian accepted it |
| 1 and 9 Dec | Tried 30 kV and 60 kV | No image at 30 kV. At 60 kV no final image: after two mistakes by the agent, Sebastian took over |
| 14 Dec | Tuned the probe from EMPAD scans, with the scripts that became `empadtune` | D50 from about 340 to about 105 pm. The corrector's own measurement was the judge, and in the last round also a correction |
| 15 Dec, after midnight | Took a tilt series | The holder's touch alarm stopped a tilt at -36.9 degrees. The holder is rated to 35. Sebastian had raised the software limit for this tilt series; it is back at 35 |

Not all of this followed what [docs/SAFETY.md](docs/SAFETY.md) recommends now: nobody watched part of the first night,
and the last session's tilt limit was above the holder's rating.

The records behind this table are not in this repository, so you cannot check it from here.

**Done by Sebastian Deng.** Mainly, he made the work possible. He secured the microscope time, with funding from his
advisor, Prof. Cong Su, and got clearance from Dr. Shize Yang, the director of the Yale ACEM core. At the microscope he
stepped in where the table says so.

**Never run on a microscope.** Many of the recipes and the full-session rehearsal have run only on the digital twin. The
offline analysis tools only read files; each tool card says what it was checked against. `empadtune` as published here
fixes an error in the scripts used on 14 December, and has not been compared with the corrector since.

## Quick start

You need [uv](https://docs.astral.sh/uv/) and nothing else: no microscope, no vendor software. Windows, macOS and Linux
work, with Python 3.11 or newer, which uv can install for you.

```bash
git clone <this repository's URL> AutoACEM
cd AutoACEM
uv sync --extra dev

uv run autoacem doctor --config configs/twin.yaml                                # is the installation complete?
uv run autoacem run --config configs/twin.yaml --recipe single_haadf             # take one frame
uv run autoacem run --config configs/twin.yaml --recipe autofocus_hill_climb     # find focus
uv run autoacem console --config configs/twin-au-film-random-300.yaml --scratch  # the console, on a gold film
```

Frames are HDF5 files under `outputs/`. In the console, set the field of view to 150 nm and the defocus to 150 nm,
choose **Workflows**, then **Autofocus**, then **Run**. That gives a picture like the one above.

On a bare Linux machine the console also needs the system libraries that [ci.yml](.github/workflows/ci.yml) installs
and, for a real display, `libxcb-cursor0 libxkbcommon-x11-0 libxcb-icccm4 libxcb-util1 libxcb-image0 libxcb-keysyms1
libxcb-render-util0 libxcb-xkb1`. Run the tests with `uv run pytest -m "not slow"`, and a package's own with
`uv run pytest packages/<name>/tests`.

To watch a whole session run by itself, which takes a few minutes:

```bash
uv run autoacem trial --config configs/twin-trial.yaml rehearse --lamella 1 --session outputs/rehearsal
```

The final image is `outputs/rehearsal/.autoacem/trials/trial_1_image_<time>/mean.png`.

## The standalone tools

Each of these does one job, needs little more than NumPy and works without the rest of AutoACEM. A person or an AI
agent can call them. Each has a tool card that says when to use it and when it is wrong. Read the card first.

| Tool | What it does | Can it move a microscope? | Card |
|---|---|---|---|
| `probetune` | Tunes a CEOS-corrected probe: measure, plan, write, check. Or fine-tunes it from an image of a crystal. | Yes: the corrector, and focus and stigmator in `fine` | [card](packages/probetune/TOOL-CARD.md) |
| `stemfocus` | Brings the probe near focus on amorphous or nanocrystalline material, from the defocus rings and a short sweep. | Yes: focus and stage height | [card](packages/stemfocus/TOOL-CARD.md) |
| `stemnav` | Brings a point you pick in a frame to the centre, and checks every stage move against that frame. | Yes: the stage | [card](packages/stemnav/TOOL-CARD.md) |
| `zonewalk` | Gets a crystal on zone where you image it, within a dose budget. | Yes: stage, tilt, probe and HAADF detector | [card](packages/zonewalk/TOOL-CARD.md) |
| `empadtune` | Measures a probe's aberrations from one EMPAD 4D-STEM scan, and works out the correction. | No: it reads files and prints numbers | [card](packages/empadtune/TOOL-CARD.md) |

These read saved files and never touch a microscope. They were ported from session scripts and checked mostly on
synthetic data; each card says what was checked.

| Tool | What it does | Card |
|---|---|---|
| `empadcal` | Calibrates an EMPAD scan from its own data: angle per pixel, real scan step, rotation, defocus. | [card](packages/empadcal/TOOL-CARD.md) |
| `empadmap` | Makes maps from an EMPAD scan: where the crystals are, lattice spacing, thickness, dose. | [card](packages/empadmap/TOOL-CARD.md) |
| `ptychocheck` | Tests whether a ptychographic reconstruction is real or a print of the scan raster. | [card](packages/ptychocheck/TOOL-CARD.md) |
| `saedread` | Finds and indexes reflections in selected-area patterns, down to very low counts. | [card](packages/saedread/TOOL-CARD.md) |
| `stemfind` | Finds the same place or particle again in another frame, and lattice spacings in one particle. | [card](packages/stemfind/TOOL-CARD.md) |
| `tiltrecon` | Turns a tilt series of one particle into a volume, and compares two results. | [card](packages/tiltrecon/TOOL-CARD.md) |

Try them on their simulators:

```bash
uv run probetune tune --backend sim --fresh --gui-idle
uv run stemfocus focus --backend sim
uv run stemnav frame --backend sim --fov-nm 5560
uv run zonewalk status --backend sim --fresh
uv run empadtune demo
```

## Before you connect a microscope

Read [docs/SAFETY.md](docs/SAFETY.md). In short:

- **You are responsible for your column.** This software comes with no warranty.
- **Writes ship off.** The tools refuse to touch a column until a local policy file allows it. So do AutoACEM's
  corrector, beam patterning, piezo stage and TEM controls. An ordinary recipe has no such switch: once the config names
  a real instrument, a recipe that moves the stage moves it.
- **Limits are your site's to set.** The numbers in this repository come from one column and are not safe values for
  yours.

The AutoScript client is licensed by Thermo Fisher Scientific and is not included. `configs/autoscript-offline.yaml`
and `configs/autoscript-hybrid.yaml` point at an AutoScript server on the same machine, meant for the vendor's offline
simulator. On a microscope's own computer that server is the real column. Your own addresses go in `configs/local/`,
which git ignores.

## What is where

```
src/autoacem/
  instrument/     the Microscope interface every backend implements
  adapters/       the digital twin, AutoScript, and a hybrid of the two
  plans/          how a workflow is written: it yields steps, a driver runs them
  recipes/        the workflows
  analysis/       focus, drift, aberrations, iDPC, grid edges
  qtui/           the console
  tem/ corrector/ trial/ compute/   TEM commands, the corrector, a whole session, GPU jobs
packages/
  optics/         the electron optics the twin renders with
  scene/          simulated specimens with known answers
  probetune/ stemfocus/ stemnav/ zonewalk/              standalone tools that can drive a column
  empadtune/ empadcal/ empadmap/ ptychocheck/ saedread/ stemfind/ tiltrecon/   standalone tools that read files
configs/          one file per microscope or twin
docs/             start with DESIGN.md
tests/            all on the twin, no hardware
```

[docs/DESIGN.md](docs/DESIGN.md) says how it is built and why, [docs/UI-NAVIGATION.md](docs/UI-NAVIGATION.md) how the
console is laid out. To change something, read [CONTRIBUTING.md](CONTRIBUTING.md).

## Citing, licence and thanks

AutoACEM is Sebastian Deng's project, written nearly all by AI agents ([who did what](#who-did-what)). If it helps your
work, please cite it:

> Sebastian Deng. *AutoACEM: automation for aberration-corrected STEM, with a digital twin.* Version 0.1.0, 2026.

Add this repository's address and the commit you used.

The code is under the [MIT licence](LICENSE). The architecture grew from
[pycroscopy/asyncroscopy](https://github.com/pycroscopy/asyncroscopy), and we are grateful to its authors for sharing
it.
