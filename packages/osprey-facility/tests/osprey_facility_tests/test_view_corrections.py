"""The tune correction a ``trm`` view section writes, and the note when it leaves it out."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import pytest

from osprey_facility import kinds
from osprey_facility.kinds import ViewContext, ViewSection

MATRIX: Mapping[str, Any] = {"matrix": [[1.0, 0.0], [0.0, 1.0]]}


def _context(**matrix_functions: Any) -> ViewContext:
    return ViewContext(
        model="SR",
        kinds=("trm",),
        arrays={"quad": "QUADS"},
        measurement={},
        devices={"tune_monitor": "TUNE"},
        present=frozenset({"tune_monitor"}),
        alphac=None,
        tuning_matrix=lambda role, monitor: MATRIX,
        **matrix_functions,
    )


def _trm(context: ViewContext) -> ViewSection:
    writer = kinds.TRM.view_section
    assert writer is not None
    return writer(context)


def _corrections(section: ViewSection) -> list[str]:
    return [device["name"] for device in section.devices]


def test_a_rank_two_matrix_writes_the_correction_and_no_note() -> None:
    section = _trm(_context(matrix_rank=lambda matrix: 2))

    assert _corrections(section) == ["DEFAULT_TUNE_CORRECTION"]
    assert list(section.notes) == []


def test_a_rank_one_matrix_is_noted_with_its_rank() -> None:
    section = _trm(_context(matrix_rank=lambda matrix: 1))

    assert _corrections(section) == []
    assert list(section.notes) == [
        "no tune correction: its response matrix has rank 1, and a two-plane "
        "correction needs rank 2"
    ]


def test_the_rank_decides_when_a_context_gives_both() -> None:
    section = _trm(
        _context(matrix_rank=lambda matrix: 1, matrix_drives_a_correction=lambda matrix: True)
    )

    assert _corrections(section) == []


@pytest.mark.parametrize(("drives", "written"), [(True, ["DEFAULT_TUNE_CORRECTION"]), (False, [])])
def test_a_context_with_the_former_predicate_still_decides(
    drives: bool, written: list[str]
) -> None:
    section = _trm(_context(matrix_drives_a_correction=lambda matrix: drives))

    assert _corrections(section) == written
    assert bool(section.notes) is not drives


def test_a_view_without_its_tune_monitor_is_noted() -> None:
    context = ViewContext(
        model="SR",
        kinds=("trm",),
        arrays={"quad": "QUADS"},
        measurement={},
        devices={"tune_monitor": "TUNE"},
        present=frozenset(),
        alphac=None,
        tuning_matrix=lambda role, monitor: MATRIX,
        matrix_rank=lambda matrix: 2,
    )

    assert list(_trm(context).notes) == ["no tune correction: the view has no tune monitor"]


def test_a_context_with_neither_matrix_function_is_refused() -> None:
    with pytest.raises(TypeError, match="matrix_rank or matrix_drives_a_correction"):
        _context()
