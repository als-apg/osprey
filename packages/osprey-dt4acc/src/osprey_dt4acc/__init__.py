"""A dt4acc-lib simulation engine for the OSPREY virtual accelerator.

The engine is registered under the name ``dt4acc`` in the
``osprey_connectors.simulation.engines`` entry-point group. dt4acc-lib (the
``dt4acc_lib`` package) is never imported at module level: every module of
this package imports where ``dt4acc_lib`` is absent, and only the code that
solves a lattice needs it.
"""

from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _dist_version

# The package is not published and has no release tags (see pyproject.toml):
# a built distribution answers from its own metadata, and a bare source tree --
# no dist installed, no build hook run -- answers that it is unbuilt.
try:
    __version__ = _dist_version("osprey-dt4acc")
except PackageNotFoundError:  # pragma: no cover - source tree without an install
    __version__ = "0.0.0+unbuilt"

__all__ = ["__version__"]
