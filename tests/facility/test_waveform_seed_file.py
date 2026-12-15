"""A waveform's seed names a file of its start value: ``nominal_file``.

A waveform channel's seed states ``nominal_file``, a path relative to the
facility tree, in place of an inline ``nominal``. The file is text: numbers
separated by commas or white space, in the order an inline list has, with
``#`` lines skipped. The built facility file keeps the path; the simulator
view carries the numbers as the seed's ``nominal``, so the simulator starts
the channel at them. A file that is absent, outside the tree, no list of
finite numbers or of another length than the channel's ``shape`` stops the
build, as does ``nominal_file`` beside ``nominal`` or on a channel that is no
waveform.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from osprey_connectors.simulation.composite import Composite
from osprey_connectors.simulation.view import SEEDS_FILE, SimulatorView
from osprey_facility.build import build_facility
from osprey_facility.errors import FacilityBuildError
from tests._builds import FRAMEWORK_CHECKS
from tests.facility._synthetic_trees import plain_tree, write_tree
from tests.facility.served_tree import served_tree

TABLE = "T:TABLE"
RELATIVE = "simulation/values/table.csv"
TEXT = "# four samples\n1.5, 2\n\n3e0\n-4\n"
NUMBERS = [1.5, 2.0, 3.0, -4.0]


def _file(facility: Path, text: str = TEXT, relative: str = RELATIVE) -> None:
    path = facility / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _built(tmp_path: Path, *, text: str | None = TEXT, **channel: Any) -> dict[str, Any]:
    """Build the plain tree with one waveform channel seeded from the file; ``channel`` edits it."""
    tree = plain_tree()
    record = {
        "id": TABLE,
        "value_type": "waveform",
        "shape": [4],
        "simulation": {"nominal_file": RELATIVE},
        "on": {"device": "SR/Q1"},
    }
    record.update(channel)
    record = {key: value for key, value in record.items() if value is not None}
    tree["records/channels.yaml"].append(record)
    facility = write_tree(tmp_path / "facility", tree)
    if text is not None:
        _file(facility, text)
    return build_facility(facility, project_name="demo", extra_checks=FRAMEWORK_CHECKS)


def _stop(tmp_path: Path, **changes: Any) -> str:
    with pytest.raises(FacilityBuildError) as stop:
        _built(tmp_path, **changes)
    return str(stop.value)


# --- clean builds ----------------------------------------------------------------


def test_the_facility_file_keeps_the_path(tmp_path: Path) -> None:
    (channel,) = [c for c in _built(tmp_path)["channels"] if c["id"] == TABLE]

    assert channel["simulation"] == {"nominal_file": RELATIVE}


def test_the_view_carries_the_numbers_as_the_nominal(tmp_path: Path) -> None:
    _file(tmp_path / "facility")
    view = served_tree(
        tmp_path,
        readings=[TABLE],
        channels={
            TABLE: {
                "value_type": "waveform",
                "shape": [2, 2],
                "simulation": {"nominal_file": RELATIVE},
            }
        },
    )

    assert SimulatorView(view).document(SEEDS_FILE)["seeds"][TABLE] == {"nominal": tuple(NUMBERS)}
    composite = Composite(SimulatorView(view), state_dir=tmp_path / "state", model_log=False)
    np.testing.assert_array_equal(composite.get(TABLE), np.array(NUMBERS).reshape(2, 2))


# --- stops -----------------------------------------------------------------------


def test_an_absent_file_stops_the_build(tmp_path: Path) -> None:
    assert _stop(tmp_path, text=None) == (
        f"facility: seed-invalid: channel {TABLE} — `nominal_file` names {RELATIVE}, which is "
        f"no file of the facility tree; fix: add {RELATIVE} or correct `nominal_file`"
    )


@pytest.mark.parametrize("outside", ["../table.csv", "/etc/hosts"])
def test_a_path_out_of_the_tree_stops_the_build(tmp_path: Path, outside: str) -> None:
    (tmp_path / "table.csv").write_text(TEXT, encoding="utf-8")

    assert _stop(tmp_path, simulation={"nominal_file": outside}) == (
        f"facility: seed-invalid: channel {TABLE} — `nominal_file` names {outside}, which is "
        "not a path inside the facility tree; fix: name a file by its path relative to the "
        "facility tree"
    )


@pytest.mark.parametrize(
    ("text", "problem"),
    [
        ("1, 2, three, 4\n", "line 1 holds 'three', not a finite number"),
        ("1 2\n3 nan\n", "line 2 holds 'nan', not a finite number"),
        ("1, 2, 3\n", "it holds 3 numbers, and shape [4] takes 4"),
        ("", "it holds 0 numbers, and shape [4] takes 4"),
    ],
)
def test_a_file_that_is_not_the_channels_array_stops_the_build(
    tmp_path: Path, text: str, problem: str
) -> None:
    assert _stop(tmp_path, text=text) == (
        f"facility: value-invalid: channel {TABLE} — `nominal_file` {RELATIVE}: {problem}; fix: "
        "write the file as the channel's numbers, separated by commas or white space"
    )


def test_a_file_beside_an_inline_nominal_stops_the_build(tmp_path: Path) -> None:
    seed = {"nominal_file": RELATIVE, "nominal": NUMBERS}

    assert _stop(tmp_path, simulation=seed) == (
        f"facility: seed-invalid: channel {TABLE} — `nominal_file` beside `nominal`; fix: state "
        "the start value once, inline or in the file"
    )


def test_a_file_on_a_channel_that_is_no_waveform_stops_the_build(tmp_path: Path) -> None:
    assert _stop(tmp_path, value_type="float", shape=None) == (
        f"facility: value-invalid: channel {TABLE} — a float channel carries `nominal_file`; "
        "fix: state `nominal_file` on a waveform channel, and `nominal` on any other"
    )


def test_a_facility_package_from_before_the_slot_refuses_it_and_reads_every_other_seed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The framework runs on an older osprey-facility, which has no ``seed_files``."""
    import sys

    from osprey.facility.views import simulator

    monkeypatch.setitem(sys.modules, "osprey_facility.seed_files", None)  # import raises
    plain = {"channels": [{"id": "A", "simulation": {"nominal": 1.5}}]}
    stated = {"channels": [{"id": "W", "simulation": {"nominal_file": RELATIVE}}]}

    assert simulator._seeds_document(plain, tmp_path)["seeds"] == {"A": {"nominal": 1.5}}
    with pytest.raises(FacilityBuildError) as caught:
        simulator._seeds_document(stated, tmp_path)
    assert caught.value.record_id == "W"
    assert "upgrade osprey-facility" in caught.value.remedy
