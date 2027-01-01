# AutoACEM Optics

`autoacem-optics` is the standalone, instrument-independent electron-optics
core shared by AutoACEM and microscopy research. Its runtime is NumPy only.
It provides the CEOS/Krivanek aberration model, probe formation, atomic
structures, projected potentials, multislice and PRISM/S-matrix simulation,
detectors, scans, and coherence models.

Install the package and import its canonical namespace directly:

```console
uv pip install autoacem-optics==0.1.0
```

```python
from autoacem_optics import Aberrations, probe_psf
from autoacem_optics.wave.structure import mos2_monolayer
```

The `test` extra provides pytest for the package test suite. The `oracle`
extra adds abTEM and ASE for optional validation; abTEM is GPL software and
is never imported by the runtime package.

From the AutoACEM workspace, run the core tests and build its wheel with:

```console
uv sync --package autoacem-optics --extra test
uv run --package autoacem-optics pytest packages/optics/tests
uv build --package autoacem-optics --wheel
```

AutoACEM continues to accept historical `autoacem.physics` imports. Those
names are aliases of these canonical modules, so there is one implementation
and one module object for caches, monkeypatches, and serialized class lookups.

The source is MIT licensed. See [LICENSE](LICENSE).
