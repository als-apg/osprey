"""The tune and chromaticity response matrices of a periodic model's design optics.

A periodic model whose measurement file allows ``trm`` gets ``trm.json`` and the
tune correction tool that loads it: column ``j`` is ``(+beta_x, -beta_y) / 4pi``
of the quadrupole, averaged over its slices by weight times length. The matrix
is the group step's sizing input, so it is written whenever every member has a
finite column; the correction tool needs a matrix that can drive a two-plane
correction (rank two). A single-pass model has no design optics and no matrix.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml

from osprey.facility.views.pyaml import CONFIGURATION_FILE
from osprey_facility.kinds import TRM_FILE
from tests.facility._pyaml_trees import measured_tree, write_view


def _trm(directory: Path) -> dict[str, Any]:
    loaded: dict[str, Any] = json.loads((directory / "SR" / TRM_FILE).read_text())
    return loaded


def test_the_tune_response_is_the_slice_averaged_beta_over_4pi(tmp_path: Path) -> None:
    import at

    directory, _ = write_view(tmp_path, measured_tree())
    trm = _trm(directory)
    assert trm["type"] == "pyaml.tuning_tools.response_matrix_data"
    assert trm["observable_names"] == ["BETATRON_TUNE.x", "BETATRON_TUNE.y"]
    assert trm["variable_names"] == ["SR_QD", "SR_QF"]

    lattice = at.load_lattice(str(directory / "SR" / "lattice.json")).disable_6d(copy=True)
    _, beta, *_ = at.avlinopt(lattice, refpts=np.arange(len(lattice)))
    index = {element.FamName: i for i, element in enumerate(lattice)}
    qf = [index["QFA"], index["QFB"]]
    expected_qd = (beta[index["QD"], 0], -beta[index["QD"], 1])
    expected_qf = (beta[qf, 0].mean(), -beta[qf, 1].mean())
    matrix = np.asarray(trm["matrix"]) * 4 * math.pi
    assert matrix[:, 0] == pytest.approx(expected_qd, rel=1e-8)
    assert matrix[:, 1] == pytest.approx(expected_qf, rel=1e-8)


def test_the_tune_correction_tool_loads_the_matrix(tmp_path: Path) -> None:
    from pyaml.accelerator import Accelerator

    directory, _ = write_view(tmp_path, measured_tree())
    configuration = yaml.safe_load((directory / "SR" / CONFIGURATION_FILE).read_text())
    (tool,) = [d for d in configuration["devices"] if d["name"] == "DEFAULT_TUNE_CORRECTION"]
    assert tool["response_matrix"] == f"${{path:{TRM_FILE}}}"
    sr = Accelerator.load(str(directory / "SR" / CONFIGURATION_FILE))
    assert sr.design.tool.tune.response_matrix.shape == (2, 2)


def test_a_rank_one_matrix_is_written_without_its_correction_tool(tmp_path: Path) -> None:
    tree = measured_tree()
    tree["records/groups.yaml"] = [
        group if group["id"] != "SR/Q" else {"id": "SR/Q", "members": ["SR/QD"]}
        for group in tree["records/groups.yaml"]
    ]
    directory, written = write_view(tmp_path, tree)
    assert directory / "SR" / TRM_FILE in written
    assert _trm(directory)["variable_names"] == ["SR_QD"]
    configuration = yaml.safe_load((directory / "SR" / CONFIGURATION_FILE).read_text())
    names = [device["name"] for device in configuration["devices"]]
    assert "DEFAULT_TUNE_CORRECTION" not in names
    assert "DEFAULT_TUNE_RESPONSE_MATRIX" in names


def test_a_correction_left_out_is_noted_with_its_rank(tmp_path: Path, monkeypatch) -> None:
    from osprey.facility.views import pyaml as view

    noted: list[str] = []
    monkeypatch.setattr(view, "report_note", lambda inputs, text: noted.append(text))
    tree = measured_tree()
    tree["records/groups.yaml"] = [
        group if group["id"] != "SR/Q" else {"id": "SR/Q", "members": ["SR/QD"]}
        for group in tree["records/groups.yaml"]
    ]

    write_view(tmp_path, tree)

    assert (
        "view pyaml: SR has no tune correction: its response matrix has rank 1, and a "
        "two-plane correction needs rank 2"
    ) in noted


def test_a_view_with_its_corrections_notes_nothing_about_them(tmp_path: Path, monkeypatch) -> None:
    from osprey.facility.views import pyaml as view

    noted: list[str] = []
    monkeypatch.setattr(view, "report_note", lambda inputs, text: noted.append(text))

    write_view(tmp_path, measured_tree())

    assert not [text for text in noted if "tune correction" in text]


def test_a_single_pass_model_has_no_matrix(tmp_path: Path) -> None:
    _, written = write_view(tmp_path, measured_tree())
    assert {path.name for path in written if path.parent.name == "LINE"} == {CONFIGURATION_FILE}
