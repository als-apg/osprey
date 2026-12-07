"""The ``.edz`` axis field: small synthetic field maps written into ``tmp_path``."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from osprey_facility.errors import FacilityBuildError
from osprey_pyorbit.rf import axis_field


def _write_edz(path: Path, samples: list[float], length: float, norm: float = 1.0) -> Path:
    head = f"{len(samples) - 1} {length:.6f}\n{norm:.6f}\n"
    path.write_text(head + "".join(f"{value:.6f}\n" for value in samples) + "  \n")
    return path


def test_axis_field_is_centred_and_normalised(tmp_path):
    n, length = 400, 0.8
    z = np.linspace(0.0, length, n + 1)
    ez = np.sin(2.0 * math.pi * z / length) * 3.0 + 0.5
    edz = _write_edz(tmp_path / "cell.edz", list(ez), length, norm=2.0)
    z_centred, f = axis_field(edz)
    assert z_centred.shape == f.shape == (n + 1,)
    assert z_centred[0] == pytest.approx(-length / 2)
    assert z_centred[-1] == pytest.approx(length / 2)
    assert np.trapezoid(np.abs(f), z_centred) == pytest.approx(1.0, abs=1e-12)
    # The shape is the sampled field's, entrance first.
    ratio = f / np.round(ez, 6)
    np.testing.assert_allclose(ratio, ratio[0], rtol=1e-9)


def test_axis_field_accepts_a_str_path(tmp_path):
    edz = _write_edz(tmp_path / "flat.edz", [1.0, 1.0, 1.0], 0.2)
    z, f = axis_field(str(edz))
    np.testing.assert_allclose(z, [-0.1, 0.0, 0.1])
    np.testing.assert_allclose(f, [5.0, 5.0, 5.0])


def test_missing_field_map_is_refused_by_name(tmp_path):
    with pytest.raises(FacilityBuildError, match="absent.edz"):
        axis_field(tmp_path / "absent.edz")


@pytest.mark.parametrize(
    ("name", "text"),
    [
        ("empty.edz", ""),
        ("header.edz", "2\n1.0\n0.1\n0.2\n0.3\n"),
        ("words.edz", "two 0.5\n1.0\n0.1\n0.2\n0.3\n"),
        ("short.edz", "4 0.5\n1.0\n0.1\n0.2\n0.3\n"),
        ("sample.edz", "2 0.5\n1.0\n0.1\nnan-ish\n0.3\n"),
        ("zero.edz", "2 0.5\n1.0\n0.0\n0.0\n0.0\n"),
        ("norm.edz", "2 0.5\n0.0\n0.1\n0.2\n0.3\n"),
        ("length.edz", "2 -0.5\n1.0\n0.1\n0.2\n0.3\n"),
    ],
)
def test_malformed_field_map_is_refused_by_name(tmp_path, name, text):
    edz = tmp_path / name
    edz.write_text(text)
    with pytest.raises(FacilityBuildError, match=name.replace(".", r"\.")) as caught:
        axis_field(edz)
    assert caught.value.record_id == name
