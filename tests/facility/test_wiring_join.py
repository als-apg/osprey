"""What an importer's channel entries join into, and what a load does with the models files.

:func:`~osprey_facility.wiring_join.join_channels` makes one record of the
channels that name one quantity of a node, and reports the entries it cannot
join. The records it makes, and those a person writes, are read once per file.
"""

from __future__ import annotations

import copy
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from osprey_facility import source_tree, sources
from osprey_facility.sources import read_yaml
from osprey_facility.wiring_join import join_channels
from osprey_facility.wiring_records import described_channel
from tests.facility._synthetic_trees import SETTING, deck_tree, write_tree

MODELS = source_tree.path("models")
LAYER = source_tree.layer_entry("mml", "models")

CAL = {"curve": {"linear": {"gain": 0.01, "offset": 0.0}}}
QF = {
    "address": "QF:SP",
    "slices": [{"element": "QFA"}, {"element": "QFB"}],
    "engine": dict(SETTING),
}
QF_RB = {**QF, "address": "QF:RB"}
QD = {"address": "QD:SP", "element": "QD", "engine": dict(SETTING)}
QD_RB = {"address": "QD:RB", "element": "QD", "engine": dict(SETTING)}
HALVES = [{"element": "QFA", "weight": 0.5}, {"element": "QFB", "weight": 0.5}]
CHANNELS = {
    "QF:SP": {"role": "setpoint", "on": {"device": "SR/QF"}},
    "QF:RB": {"on": {"device": "SR/QF"}},
    "QD:SP": {"role": "setpoint", "on": {"device": "SR/QD"}},
    "QD:RB": {"on": {"device": "SR/QD"}},
}


# --- a readback whose slices state no weights ----------------------------------------


def test_an_engine_that_served_each_channel_from_its_own_slices_joins_no_bare_readback() -> None:
    entries = [{**QF, "slices": HALVES}, QF_RB]

    paired = join_channels("SR", entries, CHANNELS)
    unpaired = join_channels("SR", entries, CHANNELS, reads_unconverted=True)

    assert paired.problems == []
    assert paired.records[0].record["slices"] == HALVES
    (problem,) = unpaired.problems
    assert "QF:RB and QF:SP name the same elements with different slices" in problem


def test_readbacks_without_a_setpoint_keep_the_refusal_of_different_slices() -> None:
    channels = {"QF:RB": CHANNELS["QF:RB"], "QF:RB2": CHANNELS["QF:RB"]}
    entries = [{**QF_RB, "slices": HALVES}, {**QF_RB, "address": "QF:RB2"}]

    (problem,) = join_channels("SR", entries, channels).problems

    assert "name the same elements with different slices" in problem


def test_a_readback_whose_slices_are_bare_names_joins_no_weighted_setpoint() -> None:
    entries = [{**QF, "slices": HALVES}, {**QF_RB, "slices": ["QFA", "QFB"]}]

    (problem,) = join_channels("SR", entries, CHANNELS).problems

    assert "QF:RB states a `weight` or `factor`" in problem


# --- a readback that states no calibration -------------------------------------------


def _joined_read(*, reads_unconverted: bool) -> dict[str, Any]:
    joining = join_channels(
        "SR", [{**QD, "calibration": CAL}, QD_RB], CHANNELS, reads_unconverted=reads_unconverted
    )
    (joined,) = joining.records
    (read,) = joined.record["reads"]
    assert joined.record["calibration"] == CAL
    return dict(read)


def test_a_bare_readback_takes_the_records_calibration_where_the_engine_paired_it() -> None:
    assert _joined_read(reads_unconverted=False) == {"address": "QD:RB"}


def test_a_bare_readback_converts_nothing_where_the_engine_served_it_unconverted() -> None:
    read = _joined_read(reads_unconverted=True)

    linear = read["calibration"]["curve"]["linear"]
    assert linear["gain"] == pytest.approx(1.0, rel=1e-12)
    assert linear["offset"] == pytest.approx(0.0, abs=1e-12 * linear["gain"])


# --- what an import and a load need --------------------------------------------------


def test_an_import_and_a_build_load_no_second_yaml_library() -> None:
    script = (
        "import sys\n"
        "import osprey_facility.build\n"
        "import osprey_facility.layers.mml.importer\n"
        "import osprey_facility.layers.pyaml.importer\n"
        "print(sorted(m for m in sys.modules if m.split('.')[0] == 'ruamel'))\n"
    )

    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, check=True
    )

    assert result.stdout.strip() == "[]"


def test_a_load_parses_each_models_file_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tree = deck_tree()
    # The layer states the hand-kept file's models and wiring; the hand-kept
    # file states nothing more than one of their names.
    tree[LAYER] = copy.deepcopy(tree[MODELS])
    tree[MODELS] = [{"name": tree[LAYER][0]["name"]}]
    root = write_tree(tmp_path / "facility", tree)
    files = {rel: (root / rel).read_text(encoding="utf-8") for rel in (MODELS, LAYER)}
    parsed: list[str] = []

    def counting(text: str) -> Any:
        parsed.extend(rel for rel, held in files.items() if held == text)
        return read_yaml(text)

    monkeypatch.setattr(sources, "read_yaml", counting)
    result = sources.load_sources(root)

    assert result.errors == []
    assert sorted(parsed) == sorted(files)


# --- one form ------------------------------------------------------------------------


def test_a_record_is_described_and_a_channel_entry_is_refused() -> None:
    record = {"id": "SR/SR/QD/QD.PolynomB[1]", "reads": [{"address": "QD:RB"}], "element": "QD"}

    assert described_channel(record)["address"] == "QD:RB"
    with pytest.raises(ValueError, match="states `address`"):
        described_channel({"id": record["id"], "address": "QD:RB", "direction": "read"})
