"""Seeded specimen worlds, their labels and the dose-true low-magnification signal (DESIGN §3.38).

The signal (``types``, ``materials``, ``scattering``, ``phasetable``,
``imaging``, ``detectors``, ``crystals``, ``diffraction``, ``contours``), the geometry
(``raster``, ``texture``, ``mechanics``), the labels (``labels``), one view (``render``),
and the FIB worlds (``worlds``: half grids, lamellae, their bend
and their layers).

Grids, films and particles: ``worlds.films_on_grid`` is a
TEM grid (mesh or a catalogue template, ``data/grid_templates.json``) with its support (holey,
lacey, continuous) and 2D films (graphene, TMDs: domains, flakes, stacks, folds, scrolls,
bubbles, crumples, tears, PMMA residue); ``worlds.particles_on_film`` is particles, aggregates,
agglomerates, nanosheets, gratings and burns on a support film; ``finder`` reads a finder grid's
glyphs (``data/hole_fonts.json``). There are no SiN chips: a films world refuses the
``window_grid`` carrier. The electron wavelength and the Lobato factors are ``autoacem_optics``'.

A view is made in four steps (``types``): a world rasterises a grid into a material map; an
imaging mode turns it into expected electrons; a detector model draws the counts; the labels
score what is visible at that dose.
"""

from __future__ import annotations

#: This package's version.
__version__ = "0.1.0"
#: What a record of this package's output names as its source.
SOURCE = f"autoacem_scene {__version__}"

from ._platform import platform_info

__all__ = ["SOURCE", "__version__", "platform_info"]
