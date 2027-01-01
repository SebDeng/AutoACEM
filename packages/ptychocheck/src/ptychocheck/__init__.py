"""ptychocheck: is a ptychographic reconstruction real? Checks that do not use the solver's loss."""

from .frc import frc_pair
from .halves import compare_halves
from .patterns import disc_check, overlap_test
from .probe import fit_probe
from .raster import raster_test, scan_report, verdict
from .recon import Recon, load, load_patterns

__version__ = "0.1.0"

__all__ = [
    "Recon",
    "compare_halves",
    "disc_check",
    "fit_probe",
    "frc_pair",
    "load",
    "load_patterns",
    "overlap_test",
    "raster_test",
    "scan_report",
    "verdict",
]
