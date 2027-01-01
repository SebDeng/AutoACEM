# Connected gold film: survey to fringes

The twin's `au_film` sample is a thin, connected gold film on carbon, with dark
channels between the gold. It gives a survey view broadband contrast, and it
gives a close view lattice fringes, in one world. It is meant for work on focus
and low-order aberrations.

It is an empirical morphology with separate, hypothetical thickness, texture
and probe physics. It is not a reconstruction of an atomic structure and not a
calibrated quantitative twin.

## What it is for

At survey magnification the film supplies the contrast, and a defocused probe
writes its own shape into the image. The basic experiment is therefore a focus
series: one image in focus, one 573 nm under focus and one 573 nm over focus.
Atomic fringes are not needed for that.

- At 21.4 mrad the defocused probe is about 24.5 nm across at 573 nm of
  defocus. A1 of 17 nm stretches it by about 3 %.
- A C1 error of 1 nm changes the difference between the under-focus and the
  over-focus diameter by less than 0.1 nm. Noise, alignment, calibration and
  numerical convergence all matter at that level.
- A2 and B2 make threefold and lopsided probes. At a 600 nm field they change
  the image by well under 1 % of its mean signal.

The twin knows the true probe. A demo that shows it does not show that an
estimator can recover it.

## Seeded morphology

There are two choices:

| Preset and mode | Effect of changing the seed |
|---|---|
| `twin-au-film.yaml`, `reference_a` | Keeps one traced channel layout. Changes the synthetic texture, the fringes and the noise |
| `twin-au-film-random.yaml`, `synthesized` | Makes a new channel layout, and new texture, fringes and noise |

Use the random preset to look at several seeds:

```bash
uv run python scripts/demo_gold_film_seeds.py --seeds 41 42 43 44
uv run python scripts/demo_gold_film.py --config configs/twin-au-film-random.yaml --show
```

Change `backend.seed` in that preset for another specimen. In the optics
package the same thing is `GoldFilm(morphology="synthesized", seed=123)`.
The same seed and parameters give the same geometry. Changing the field, the
aberrations or the order of acquisition does not. Keep one seed through a focus
or aberration series, and change it between specimens. Draw optical labels
independently of the specimen's seed.

![Four synthesized seeds at fixed imaging settings](figures/gold-film-seeds.png)

The generator recombines patches of a contour-distance map. It uses random
places, rotations and reflections, and cuts the overlaps where they cost least.
The idea is the patch overlap of
[Efros and Freeman's image quilting](https://people.eecs.berkeley.edu/~efros/research/quilting.html),
applied to geometry and not to image intensities. Patches that touch a filled-in
region or a border are left out. The result is a new arrangement of familiar
local shapes, not a rotated or shifted copy.

The default is a finite 900 nm field on a 1 nm grid, made from 100 nm patches of
reference A. `synthesis_extent_m`, `synthesis_pixel_m`, `synthesis_patch_m` and
`synthesis_reference` set those values. Changing one of them changes the world
even at the same seed. A grid that is too large, or a request outside the field,
is refused; nothing is tiled. Each frame records the algorithm version, the
seed, and digests of the source fixture and the generated field.

The four seeds above have 15.2 to 17.2 % dark area and a channel width (2A/P) of
7.97 to 8.35 nm. Between seeds, 26.7 to 28.2 % of the geometry's pixels differ.
These are checks of the generator, not a calibrated distribution of real films.

**Limit for training data:** different seeds still share local motifs from the
same reference. A split by seed alone does not show that a model generalizes to
new material. Keep the family and source identifiers in the splits of a dataset.

## The traced references

The optics package holds three traced outlines: `reference_a` (600 nm),
`reference_b` (444.1 nm) and `reference_c` (314 nm). They are independent fields
of view of a sputtered film, not a registered zoom series. The older
`procedural` option is kept for controlled synthetic tests. Its polygon network
does not look like a real film. See the
[fixture README](../packages/optics/src/autoacem_optics/data/README.md).

Each outline is a threshold contour with a 1 nm regularization, which removes
pixel stairs. Annotated regions and the centre of the picture were filled in
from their neighbours. The fixtures store geometry only, no grey levels, so no
image noise passes through the probe a second time. The blur and contrast of the
source pictures are unknown, and they still bias the contour.

The preset uses an assumed effective edge width of 3.5 nm and twofold sampling
of the specimen. The field has a 50 nm reflected halo (`reference_padding_m`).
The halo and the filled-in pixels are not observed material. A request beyond
the halo is refused before the twin's clock advances. Choose a region away from
the centre for a fine-scale study.

Over thresholds of 60 to 120 out of 255, the references have about 12 to 19 %
dark area and a channel width of 6.5 to 8.9 nm. The model agrees with reference
A by construction, so that agreement is not a validation.

## Run it

From the repository root, after `uv sync --locked --extra dev`:

```bash
uv run autoacem doctor --config configs/twin-au-film.yaml
uv run python scripts/demo_gold_film.py --show
```

The second command opens the console on the film, in focus at a 600 nm field.
Set the field of view, and use the corrector and acquisition controls as usual.
No microscope is needed.

| View | Field | Raster | Pixel | Useful first experiment |
|---|---:|---:|---:|---|
| 115 kx reference scale | 600 nm | 512 x 512 | 1.172 nm | Focus, -573 nm, +573 nm |
| 160 kx reference scale | 444.1 nm | 512 x 512 | 0.867 nm | The same focus series |
| 225 kx reference scale | 314 nm | 512 x 512 | 0.613 nm | The same series with A1, B2 and A2 added |
| Fringe overview | 20 nm | 512 x 512 | 39.1 pm | C1 and A1 changes of a few nm |
| Fine A1 recipe | 10 nm | 256 x 256 | 39.1 pm | Add A1 = (5, -3) nm, then run Stigmate |

The field of view is the input. The kx labels belong to the three references and
are not a general conversion from magnification to field. The model's own zooms
show the same world at the same stage position.

At low magnification the focused probe is mostly unresolved. Use the under-focus
and over-focus images to see its shape. All six Cartesian controls of A1, B2 and
A2 change the defocused survey signal. That does not show that one focus series
can determine all six. The Stigmate recipe, which climbs the normalized
variance, is a check at fine fields and not a low-magnification estimator. Its
limits on the stigmator's excursion stay in force.

To make the gallery and run that recipe:

```bash
uv run python scripts/demo_gold_film.py --tune
```

This writes a dated folder under `outputs/gold-film-demo/` with PNG files, a
manifest, and a session with its `.acem` file. `--output PATH` chooses another
folder. The demo is an acquisition `plan()`. The driver archives the data and
restores the field, the defocus and the corrector at the end, also after the
nested tuning recipe.

![The A1 recipe on the procedural film, before and after](figures/gold-film-tuning.png)

This picture was made on the `procedural` morphology with seed 42. The climb
took A1 from (5, -3) nm to about (0, 0.25) nm in 19 iterations. It is one
specimen and one field, so it is a smoke test and not a success rate.

## What is physical, and what is assumed

`packages/optics/src/autoacem_optics/gold_film.py` is a NumPy-only specimen
model. The chosen outline supplies the gaps and openings; only the procedural
mode uses warped cells. Separate hypothetical grains carry seeded orientations
and phases at the gold spacings 0.2355 and 0.2039 nm. Fringes that the raster
cannot resolve are suppressed before they alias. Every field is a function of
world coordinates, so a crop, a pan or a zoom inside the finite field stays in
register.

The 10 nm thickness is an assumed nominal value. It sets the scale of the
signal, with some variation across the film. It is not a measured height. Grain
size, the fraction of grains on a zone and the fringe contrast are hypotheses
you can change. The procedural feature, gap and channel parameters act only in
the procedural mode.

`physical_probe.py` uses the shared aberration phase and the relativistic
wavelength (4.1757 pm at 80 kV) with the configured aperture. It resolves the
probe on a fine grid, integrates it into specimen bins, and scans by
**correlation** with a real halo of specimen around the view. That keeps the
sign of the odd aberrations and stops one edge of the image from wrapping into
the other. The kernel is normalized, so a constant field keeps its intensity.

The preset takes 64.1 pm as the Gaussian FWHM of the source, and a chromatic
defocus sigma of 3.4 nm with seven quadrature nodes. Both are assumptions. The
source blur and the defocus average act before the coarse binning. Poisson
counts, scan noise, drift and the detector's response use the twin's usual
acquisition path. The conversion from relative scattering to counts is a
setting, and it is not calibrated. The camera length in the metadata does not
make this an angle-resolved scattering model.

The model does **not** compute dynamical scattering in 10 nm of gold, thermal
diffuse scattering, channeling in each grain, or a quantitative carbon
background. Its high-magnification fringes are an effective texture convolved
with the physical probe.

`projected_probe: auto` selects this renderer for `au_film` only. `physical`
turns it on for other analytic samples, and `legacy` keeps the older renderer.
Frame metadata records the sample's parameters, the probe path, the physical
settings and the numerical controls.

## Numerical checks

The kernel has separate controls for the sampling of the fine grid
(`sampling_factor`), its support (`tail_radii` or an explicit
`support_radius_m`) and the quadrature over specimen and scan
(`specimen_supersampling`). Raise them one at a time when you check the error
budget of an algorithm. Use a fixed support for small sweeps of a coefficient,
because the automatic support changes with the ray bound. `max_grid_px` and
`max_canvas_pixels` refuse oversized work and never clip the blur silently. The
presets favour interactive speed over sub-nanometre metrology.

- Seeded crops do not change, the fringe power lies in the declared spacing
  bands, all six low-order controls change a defocused survey image, and
  setting the controls back gives the ideal image again. A probe that is too
  large is refused before the clock advances.
- For an aberrated survey probe at 600 nm and 512 pixels with a fixed 20 nm
  support, doubling the fine sampling changed the normalized kernel's L1 by
  0.0000582. A change of C1 from 573 to 574 nm changed it by 0.00673.
- Widening the support of that probe from 20 to 40 nm changed L1 by 0.00266. At
  39.1 pm pixels and A1 = (5, -3) nm, widening it from 3 to 6 nm changed L1 by
  0.0252. So finer sampling alone is not enough: converge the support too for a
  precision study.

These are differences between approximations, not error bounds against the truth.

## The 300 kV preset

`configs/twin-au-film-random-300.yaml` is the same film at 300 kV:

```bash
uv run autoacem doctor --config configs/twin-au-film-random-300.yaml
```

It uses a 30 mrad aperture, a chromatic sigma of 0.912 nm (from Cc = 1.61 mm and
an energy spread of 0.4 eV FWHM), seven chromatic nodes and a fine grid of up to
4097 pixels. It keeps the 64.1 pm source, which is an assumption at either
voltage. A fixed field of view is not a calibrated magnification at both
voltages, and matching Poisson counts is not matching electron dose.
`tests/test_gold_film_twin.py` runs a focus series on it through
`TwinMicroscope`.
