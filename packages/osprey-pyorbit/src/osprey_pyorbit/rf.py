"""The RF input for the lattice: the axis field of a TraceWin field map.

Pure numpy; never imports ``orbit``.

``axis_field`` reads a TraceWin 1D ``.edz`` field map: line 1 holds the number
of intervals and the map length in m, line 2 the field norm, and every further
line one Ez sample, the first at the map's entrance. The samples are returned
on a z grid centred on the map's middle and scaled so that the integral of
``|f|`` over z is 1.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from osprey_facility.errors import FacilityBuildError

__all__ = ["axis_field"]


def axis_field(edz_path: str | os.PathLike[str]) -> tuple[np.ndarray, np.ndarray]:
    """Read the ``.edz`` at *edz_path* as ``(z_centred, f)`` with ``∫|f|dz = 1``."""
    path = Path(edz_path)
    try:
        lines = path.read_text().split("\n")
    except (OSError, UnicodeDecodeError) as error:
        raise _stop(
            path, "name an .edz field map that exists", f"the field map cannot be read: {error}"
        ) from error
    rows = [line.split() for line in lines]
    while rows and not rows[-1]:
        rows.pop()
    if len(rows) < 2 or len(rows[0]) != 2 or len(rows[1]) != 1:
        raise _stop(
            path,
            "write line 1 as '<intervals> <length>' and line 2 as the norm",
            "the header is malformed",
        )
    try:
        intervals = int(rows[0][0])
        length = float(rows[0][1])
        norm = float(rows[1][0])
    except ValueError:
        raise _stop(
            path, "write the header as numbers", f"the header {rows[0] + rows[1]} is not numeric"
        ) from None
    samples = rows[2:]
    if (
        intervals < 1
        or not np.isfinite(length)
        or length <= 0.0
        or not np.isfinite(norm)
        or norm == 0.0
    ):
        raise _stop(
            path,
            "state at least one interval, a positive length and a non-zero norm",
            "the header is out of range",
        )
    if len(samples) != intervals + 1 or any(len(row) != 1 for row in samples):
        raise _stop(
            path,
            "write one Ez sample per line, intervals + 1 of them",
            f"the map states {intervals + 1} samples and holds {len(samples)} lines of samples",
        )
    try:
        ez = np.array([float(row[0]) for row in samples]) * norm
    except ValueError:
        raise _stop(
            path, "write every Ez sample as a number", "an Ez sample is not a number"
        ) from None
    z = np.linspace(0.0, length, intervals + 1) - length / 2.0
    integral = float(np.trapezoid(np.abs(ez), z))
    if not np.isfinite(integral) or integral == 0.0:
        raise _stop(
            path, "write a field map with a non-zero, finite field", "the field integrates to zero"
        )
    return z, ez / integral


def _stop(path: Path, remedy: str, detail: str) -> FacilityBuildError:
    return FacilityBuildError(
        "engine-invalid",
        path.name,
        [str(path)],
        remedy,
        record_kind="field_map",
        detail=detail,
    )
