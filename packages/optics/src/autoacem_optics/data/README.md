# Gold-film geometry fixtures

These are small derived geometry fixtures, not raw microscopy acquisitions.
They were derived from STEM screen images of a sputtered Au film. The film
preset uses the channel layout of reference A.

`gold_film_references.json` gives each fixture's name, field of view and SHA256,
which the loader checks. The three observations are independent; no stage
registration or stitched volume is inferred.

Each NPZ contains:

- `signed_distance_nm`: float32 contour distance, positive in Au, regularized
  with a 1 nm Gaussian to remove screen-pixel staircasing.
- `extent_nm`: the displayed square field of view (600, 444.1 or 314 nm).
- `observed`: pixels retained after excluding border chrome and annotations.
  The excluded regions were infilled from neighbouring mask values.

Extraction uses a provisional threshold of 100/255; thresholds 80--120 give
similar coarse morphology, not identical boundaries. Border strips of 18 pixels,
coloured annotations, and a 32 x 32 central crosshair region are excluded.
The stored intensity values, noise, grain contrast and original probe blur are
not used as a scattering image. A screen-derived contour nevertheless retains
unknown boundary bias from the original imaging/display process. Its nominal
resolution is sub-nanometre screen sampling, not atomic-resolution evidence.

The runtime adds a separate hypothetical scattering/thickness/fringe field and
convolves it with the physical probe. Its configurable reflected halo is only
numerical boundary completion; it is not observed specimen. Large off-field
queries fail. The masks do not establish local thickness, carbon properties,
grain orientations, atomic structure or sub-nanometre aberration accuracy.
