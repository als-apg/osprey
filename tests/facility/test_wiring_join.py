"""What an importer's channel entries join into, and what a load does with the models files.

:func:`~osprey_facility.wiring_join.records_by_quantity` makes one record of the
channels that name one quantity of a node, and refuses the entries it cannot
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
from osprey_facility.wiring_join import records_by_quantity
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


def test_a_bare_readback_takes_the_slices_of_its_weighted_setpoint() -> None:
    (record,) = records_by_quantity("SR", [{**QF, "slices": HALVES}, QF_RB], CHANNELS)

    assert record["slices"] == HALVES
    assert record["reads"] == [{"address": "QF:RB"}]


def test_readbacks_without_a_setpoint_keep_the_refusal_of_different_slices() -> None:
    channels = {"QF:RB": CHANNELS["QF:RB"], "QF:RB2": CHANNELS["QF:RB"]}
    entries = [{**QF_RB, "slices": HALVES}, {**QF_RB, "address": "QF:RB2"}]

    with pytest.raises(ValueError, match="name the same elements with different slices"):
        records_by_quantity("SR", entries, channels)


def test_a_readback_whose_slices_are_bare_names_joins_no_weighted_setpoint() -> None:
    entries = [{**QF, "slices": HALVES}, {**QF_RB, "slices": ["QFA", "QFB"]}]

    with pytest.raises(ValueError, match="QF:RB states a `weight` or `factor`"):
        records_by_quantity("SR", entries, CHANNELS)


# --- a readback that states no calibration -------------------------------------------


def test_a_bare_readback_takes_the_records_calibration() -> None:
    (record,) = records_by_quantity("SR", [{**QD, "calibration": CAL}, QD_RB], CHANNELS)

    assert record["calibration"] == CAL
    assert record["reads"] == [{"address": "QD:RB"}]


# --- a channel on no node -------------------------------------------------------------


def test_a_channel_on_no_node_is_refused() -> None:
    channels = {**CHANNELS, "QD:RB": {}}

    with pytest.raises(ValueError) as refusal:
        records_by_quantity("SR", [QF, QD_RB], channels)

    assert str(refusal.value) == "model SR: wired channel QD:RB is on no device or place"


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
