"""Horizontal transfer matrices of a straight linac, multiplied by GSL.

:func:`transfer` is the 2x2 matrix of a run of elements, each a
``(length, k1)`` pair in metres and 1/m^2; :func:`gsl_version` names the GSL
library the compiled kernel runs against.
"""

from linac_kernel._kernel import gsl_version, transfer

__all__ = ["gsl_version", "transfer"]
