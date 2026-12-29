"""The flat-name rule for place ids, as one pure function."""

from __future__ import annotations

import subprocess
import sys

import pytest

from osprey_facility.places import resolve_place_name

IDS = {"SR", "SR/S01", "BR", "BR/S01", "SR/S01/RACK1"}


@pytest.mark.parametrize(
    ("name", "ids", "expected"),
    [
        ("RACK1", IDS, "SR/S01/RACK1"),
        ("S01", IDS, ["BR/S01", "SR/S01"]),
        ("SR", IDS, "SR"),
        ("01", IDS, None),
        ("ACK1", IDS, None),
        ("NOWHERE", IDS, None),
        ("SR/S01", IDS, "SR/S01"),
        ("SR/S01/RACK1", IDS, "SR/S01/RACK1"),
        ("S01/RACK1", IDS, None),
        ("SR/S02", IDS, None),
        pytest.param(
            "SR",
            {"SR", "LTB/SR"},
            ["LTB/SR", "SR"],
            id="flat_name_matches_both_the_id_and_a_last_segment",
        ),
        pytest.param(
            "RACK1",
            ["SR/S01/RACK1", "SR/S01/RACK1"],
            "SR/S01/RACK1",
            id="duplicate_ids_count_once",
        ),
        pytest.param("SR", [], None, id="no_ids_resolves_nothing"),
    ],
)
def test_resolves_names(name, ids, expected):
    assert resolve_place_name(name, ids) == expected


def test_accepts_any_iterable_including_a_one_shot_generator():
    assert resolve_place_name("S01", iter(sorted(IDS))) == ["BR/S01", "SR/S01"]
    assert resolve_place_name("SR/S01", (i for i in IDS)) == "SR/S01"


def test_does_not_mutate_the_ids():
    ids = set(IDS)
    resolve_place_name("S01", ids)
    assert ids == IDS


def test_module_does_not_import_the_importer():
    code = (
        "import sys, osprey_facility.places; "
        "bad = [m for m in sys.modules if m.startswith(('osprey_facility.layers', "
        "'osprey_facility.sources', 'osprey_facility.build'))]; "
        "print(bad); sys.exit(1 if bad else 0)"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
