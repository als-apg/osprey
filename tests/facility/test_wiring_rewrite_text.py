"""The wiring rewrite changes the records it rewrites and no other text of a tree.

A hand-kept facility file carries comments, quoting, anchors and a layout its
author chose. The rewrite puts each new record in the place of the old ones
and leaves every other character as it was; a channels or devices file only
gains text. It works every file out before it replaces one, so a tree is
rewritten whole or not at all, and what one file states for an address
another file wires is folded onto that file's record.
"""

from __future__ import annotations

import copy
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from osprey_connectors.simulation.engines import wired_channels
from osprey_facility import source_tree, sources
from osprey_facility.build import build_facility
from osprey_facility.records import FacilityRecords
from osprey_facility.sources import read_yaml
from osprey_facility.wiring_join import join_channels
from osprey_facility.wiring_records import described_channel
from osprey_facility.wiring_rewrite import old_form_files, rewrite_wiring
from tests.facility._synthetic_trees import READING, SETTING, deck_tree, model, write_tree

MODELS = source_tree.path("models")
LAYER = source_tree.layer_entry("mml", "models")
CHANNELS = "records/channels.yaml"
DEVICES = "records/devices.yaml"
FIXES = "provenance/fixes.yaml"

CAL = {"curve": {"linear": {"gain": 0.01, "offset": 0.0}}}
OTHER_CAL = {"curve": {"linear": {"gain": 0.02, "offset": 0.0}}}
QF = {
    "address": "QF:SP",
    "slices": [{"element": "QFA"}, {"element": "QFB"}],
    "engine": dict(SETTING),
}
QD = {"address": "QD:SP", "element": "QD", "engine": dict(SETTING)}
QD_RB = {"address": "QD:RB", "element": "QD", "engine": dict(SETTING)}
BPM = {"address": "BPM1:X", "element": "BPM1", "engine": dict(READING)}
LQ = {"address": "LQ:SP", "element": "Q1", "engine": dict(SETTING)}
RB_CHANNEL = {"id": "QD:RB", "on": {"device": "SR/QD"}}

HAND_MODELS = """\
---
# The ring's model, kept by hand.
- name: SR
  engine: "pyat"   # the shipped engine
  deck: 'simulation/decks/sr.json'
  wiring:
    # The focusing family: one supply, two halves.
    - address: QF:SP
      slices: [{element: QFA}, {element: QFB}]
      engine: {attribute: PolynomB, index: 1}
      calibration: &cal
        curve: {linear: {gain: 1e-3, offset: -9.900000000000001e-05}}
    # The defocusing quadrupole.
    - address: QD:SP   # set by the operator
      element: "QD"
      engine: {attribute: PolynomB, index: 1}   # the gradient
      calibration: *cal
    # Its readback, on the rack.
    - address: QD:RB
      element: QD
      engine: {attribute: PolynomB, index: 1}
      calibration: {curve: {linear: {gain: 1.0E-3, offset: -9.900000000000001e-05}}}
    # The monitor.
    - address: BPM1:X
      element: BPM1
      engine: {attribute: PolynomB, index: 0}
    # A channel nobody placed.
    - address: LOOSE:RB
      element: BPM1
      engine: {attribute: PolynomB, index: 1}
# The transfer line.
- name: LINE
  engine: pyat
  deck: simulation/decks/line.json
  settings:
    pyat:
      solve: single_pass
      twiss_in: {beta: [5.0, 3.0], alpha: [0.0, 0.0], dispersion: [0.0, 0.0, 0.0, 0.0], closed_orbit: [0.0, 0.0, 0.0, 0.0]}
  wiring:
    - address: LQ:SP
      element: Q1
      engine: {attribute: PolynomB, index: 1}
"""

#: ``HAND_MODELS`` rewritten: each new record where the old ones stood, the
#: comment above a joined record above the record it joined.
HAND_MODELS_REWRITTEN = """\
---
# The ring's model, kept by hand.
- name: SR
  engine: "pyat"   # the shipped engine
  deck: 'simulation/decks/sr.json'
  wiring:
    # The focusing family: one supply, two halves.
    - inputs:
        - {address: QF:SP}
      slices: [{element: QFA}, {element: QFB}]
      engine: {attribute: PolynomB, index: 1}
      calibration: &cal
        curve: {linear: {gain: 1e-3, offset: -9.900000000000001e-05}}
    # The defocusing quadrupole.
    # Its readback, on the rack.
    - inputs:
        - {address: QD:SP}   # set by the operator
      reads:
        - {address: QD:RB, calibration: {curve: {linear: {gain: 0.001, offset: -9.900000000000001e-05}}}}
      element: "QD"
      engine: {attribute: PolynomB, index: 1}   # the gradient
      calibration: *cal
    # The monitor.
    - reads:
        - {address: BPM1:X}
      element: BPM1
      engine: {attribute: PolynomB, index: 0}
    # A channel nobody placed.
    - reads:
        - {address: LOOSE:RB}
      element: BPM1
      engine: {attribute: PolynomB, index: 1}
# The transfer line.
- name: LINE
  engine: pyat
  deck: simulation/decks/line.json
  settings:
    pyat:
      solve: single_pass
      twiss_in: {beta: [5.0, 3.0], alpha: [0.0, 0.0], dispersion: [0.0, 0.0, 0.0, 0.0], closed_orbit: [0.0, 0.0, 0.0, 0.0]}
  wiring:
    - inputs:
        - {address: LQ:SP}
      element: Q1
      engine: {attribute: PolynomB, index: 1}
"""

HAND_CHANNELS = """\
# Channels, kept by hand.
- {id: QF:SP, role: setpoint, 'on': {device: SR/QF}}   # focusing
- {id: QD:SP, role: setpoint, 'on': {device: SR/QD}}
- {id: QD:RB, 'on': {device: SR/QD}}
- {id: BPM1:X, 'on': {device: SR/BPM1}}
- {id: LQ:SP, role: setpoint, 'on': {device: LINE/Q1}}
# No one placed this one.
- {id: LOOSE:RB, label: "A loose readback, with a label that is rather long, longer than a line", unit: mm}
- id: OTHER:1
  label: "quoted"
  description: >-
    A folded description that
    spans two lines.
  unit: 'A'
"""

HAND_DEVICES = """\
# Devices.
- {id: SR/QF, class: Quadrupole}
- {id: SR/QD, class: Quadrupole}   # defocusing
- {id: SR/BPM1, class: BeamPositionMonitor}

- {id: LINE/Q1, class: Quadrupole}
"""


def _earlier(*sr: dict[str, Any], channels: tuple[dict[str, Any], ...] = ()) -> dict[str, Any]:
    """The synthetic deck tree with SR's wiring in the earlier form."""
    tree = deck_tree()
    model(tree, "SR")["wiring"] = [copy.deepcopy(record) for record in sr]
    model(tree, "LINE")["wiring"] = [dict(LQ)]
    tree[CHANNELS] += [dict(channel) for channel in channels]
    return tree


def _split(
    layer: tuple[dict[str, Any], ...],
    hand: tuple[dict[str, Any], ...],
    channels: tuple[dict[str, Any], ...] = (),
) -> dict[str, Any]:
    """SR wired by an imported layer, with entries of its own in the hand-kept file."""
    tree = _earlier(*layer, channels=channels)
    sr = model(tree, "SR")
    tree[LAYER] = [copy.deepcopy(sr)]
    tree[MODELS] = [{"name": "SR", "wiring": [copy.deepcopy(r) for r in hand]}] + [
        m for m in tree[MODELS] if m["name"] != "SR"
    ]
    return tree


def _imported(tree: dict[str, Any]) -> dict[str, Any]:
    """SR moved into an imported layer, where fixes apply."""
    sr, *rest = tree[MODELS]
    tree[LAYER] = [sr]
    tree[MODELS] = rest
    return tree


def _hand_tree(tmp_path: Path) -> tuple[Path, dict[str, str]]:
    root = write_tree(tmp_path / "facility", deck_tree())
    files = {MODELS: HAND_MODELS, CHANNELS: HAND_CHANNELS, DEVICES: HAND_DEVICES}
    for rel, text in files.items():
        (root / rel).write_text(text, encoding="utf-8")
    return root, files


def _texts(root: Path) -> dict[str, bytes]:
    return {
        path.relative_to(root).as_posix(): path.read_bytes()
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def _served(root: Path, name: str = "SR") -> dict[str, dict[str, Any]]:
    from osprey.facility.views.simulator import simulator_wiring

    document = build_facility(root, project_name="demo", extra_checks=[], judges_kinds=False)
    wiring = simulator_wiring(FacilityRecords(document), name)
    return {str(e["address"]): e for e in wired_channels(wiring) if not e.get("mixed")}


def _elements(entry: dict[str, Any]) -> list[tuple[str, float]] | None:
    """The elements an entry's ``slices`` name, each with its weight."""
    if "slices" not in entry:
        return None
    return [(part["element"], part.get("weight", 1)) for part in entry["slices"]]


def _fixes(root: Path) -> list[dict[str, Any]]:
    held: list[dict[str, Any]] = read_yaml((root / FIXES).read_text(encoding="utf-8"))["fixes"]
    return held


# --- the text of a hand-kept tree ----------------------------------------------------


def test_a_hand_kept_models_file_changes_in_its_wiring_records_alone(tmp_path: Path) -> None:
    root, _files = _hand_tree(tmp_path)

    done = rewrite_wiring(root)

    assert done.problems == []
    assert (root / MODELS).read_text(encoding="utf-8") == HAND_MODELS_REWRITTEN


def test_a_channels_file_gains_the_node_and_a_devices_file_the_device(tmp_path: Path) -> None:
    root, _files = _hand_tree(tmp_path)

    done = rewrite_wiring(root)

    loose = next(line for line in HAND_CHANNELS.splitlines() if "LOOSE:RB" in line)
    placed = loose.removesuffix("}") + ", 'on': {device: 'SR/LOOSE:RB'}}"
    assert (root / CHANNELS).read_text(encoding="utf-8") == HAND_CHANNELS.replace(loose, placed)
    devices = (root / DEVICES).read_text(encoding="utf-8")
    assert devices.startswith(HAND_DEVICES)
    (added,) = devices.removeprefix(HAND_DEVICES).splitlines()
    assert read_yaml(added) == [
        {
            "id": "SR/LOOSE:RB",
            "description": "Holds LOOSE:RB, which no layer places on a device or place.",
        }
    ]
    assert done.held == {"SR/LOOSE:RB": ["LOOSE:RB"]}


def test_every_value_of_a_rewritten_hand_kept_record_is_served_as_stated(tmp_path: Path) -> None:
    root, _files = _hand_tree(tmp_path)
    stated = {
        str(entry["address"]): entry
        for entry in read_yaml(HAND_MODELS)[0]["wiring"]  # the earlier form, as the file read
    }

    rewrite_wiring(root)

    served = _served(root)
    assert sorted(served) == sorted(stated)
    for address, entry in stated.items():
        for key in ("element", "engine", "calibration"):
            assert served[address].get(key) == entry.get(key), (address, key)
        assert _elements(served[address]) == _elements(entry), address


def test_a_file_without_a_closing_newline_keeps_none(tmp_path: Path) -> None:
    root, _files = _hand_tree(tmp_path)
    (root / MODELS).write_text(HAND_MODELS.removesuffix("\n"), encoding="utf-8")

    rewrite_wiring(root)

    assert (root / MODELS).read_text(encoding="utf-8") == HAND_MODELS_REWRITTEN.removesuffix("\n")


def test_a_record_written_on_one_line_keeps_each_value_as_it_was_written(tmp_path: Path) -> None:
    tree = _earlier(QF, QD, BPM)
    root = write_tree(tmp_path / "facility", tree)
    text = (root / MODELS).read_text(encoding="utf-8")
    before = read_yaml(text)
    flow = (
        "- name: SR\n  engine: pyat\n  deck: simulation/decks/sr.json\n  wiring:\n"
        "  - {address: 'QF:SP', slices: [{element: QFA}, {element: QFB}], "
        "engine: {attribute: PolynomB, index: 1}}\n"
        "  - {address: QD:SP, element: QD, engine: {attribute: PolynomB, index: 1}, "
        "calibration: {curve: {linear: {gain: 1.0E-2, offset: 0.0}}}}\n"
        "  - {address: BPM1:X, element: BPM1, engine: {attribute: PolynomB, index: 0}}\n"
    )
    rest = text[text.index("- name: LINE") :]
    (root / MODELS).write_text(flow + rest, encoding="utf-8")
    assert before[0]["name"] == "SR"

    assert rewrite_wiring(root).problems == []

    new = (root / MODELS).read_text(encoding="utf-8")
    assert new.endswith(_rewritten_line(rest))
    assert "    - {address: 'QF:SP'}\n" in new
    assert "calibration: {curve: {linear: {gain: 1.0E-2, offset: 0.0}}}\n" in new
    assert _served(root)["QD:SP"]["calibration"] == read_yaml(flow)[0]["wiring"][1]["calibration"]


def test_an_address_with_a_comma_is_quoted_between_the_braces(tmp_path: Path) -> None:
    """A channel name such as ``BTS_____Q2,1___AC01`` reads as one string on a line of its own
    and as two keys between braces, where the rewrite writes it."""
    root, files = _hand_tree(tmp_path)
    models = files[MODELS].replace("address: QD:SP", "address: QD,1:SP")
    channels = files[CHANNELS].replace("{id: QD:SP,", "{id: 'QD,1:SP',")
    (root / MODELS).write_text(models, encoding="utf-8")
    (root / CHANNELS).write_text(channels, encoding="utf-8")

    done = rewrite_wiring(root)

    assert done.problems == []
    new = (root / MODELS).read_text(encoding="utf-8")
    assert new == HAND_MODELS_REWRITTEN.replace("{address: QD:SP}", "{address: 'QD,1:SP'}")
    assert "QD,1:SP" in _served(root)


def _rewritten_line(rest: str) -> str:
    """The LINE model's text with its one record rewritten."""
    old = "  - address: LQ:SP\n"
    assert old in rest
    return rest.replace(old, "  - inputs:\n      - {address: LQ:SP}\n")


def test_rewriting_a_hand_kept_tree_twice_changes_nothing_more(tmp_path: Path) -> None:
    root, _files = _hand_tree(tmp_path)
    rewrite_wiring(root)
    once = _texts(root)

    again = rewrite_wiring(root)

    assert again.files == []
    assert _texts(root) == once


# --- all or nothing ------------------------------------------------------------------


def test_a_devices_file_that_is_no_list_is_a_problem_and_nothing_is_written(
    tmp_path: Path,
) -> None:
    root, _files = _hand_tree(tmp_path)
    (root / DEVICES).write_text("devices: {}\n", encoding="utf-8")
    before = _texts(root)

    planned = rewrite_wiring(root, write=False)
    done = rewrite_wiring(root)

    assert planned.problems == done.problems
    assert len(done.problems) == 1
    assert f"{DEVICES} is no list of records" in done.problems[0]
    assert _texts(root) == before
    assert old_form_files(root) == [MODELS]


def test_a_dry_run_reports_what_the_run_does_and_writes_nothing(tmp_path: Path) -> None:
    root, _files = _hand_tree(tmp_path)
    before = _texts(root)

    planned = rewrite_wiring(root, write=False)

    assert _texts(root) == before
    done = rewrite_wiring(root)
    assert (planned.files, planned.devices, planned.held, planned.problems) == (
        done.files,
        done.devices,
        done.held,
        done.problems,
    )
    assert done.files == [CHANNELS, DEVICES, MODELS]


def test_a_file_that_cannot_be_written_leaves_every_file_as_it_was(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, _files = _hand_tree(tmp_path)
    before = _texts(root)
    write_text = Path.write_text
    written: list[Path] = []

    def failing(self: Path, *args: Any, **kwargs: Any) -> int:
        written.append(self)
        if len(written) == 2:
            raise OSError("no space left on device")
        return write_text(self, *args, **kwargs)

    monkeypatch.setattr(Path, "write_text", failing)
    with pytest.raises(OSError, match="no space"):
        rewrite_wiring(root)
    monkeypatch.undo()

    assert _texts(root) == before


# --- an entry stated for an address another file wires -------------------------------


def test_a_calibration_stated_for_a_layers_setpoint_alone_is_served(tmp_path: Path) -> None:
    tree = _split((QF, QD, BPM), ({"address": "QD:SP", "calibration": CAL},))
    root = write_tree(tmp_path / "facility", tree)

    done = rewrite_wiring(root)

    assert done.problems == []
    assert _served(root)["QD:SP"]["calibration"] == CAL
    assert read_yaml((root / MODELS).read_text(encoding="utf-8"))[0] == {"name": "SR", "wiring": []}
    (fix,) = _fixes(root)
    assert (fix["op"], fix["kind"], fix["fields"]) == ("set", "wiring", {"calibration": CAL})


def test_an_also_stated_for_a_layers_channel_alone_is_served(tmp_path: Path) -> None:
    tree = _split(
        (QF, QD, BPM),
        ({"address": "BPM1:X", "also": ["RACK:X"]},),
        channels=({"id": "RACK:X", "on": {"device": "SR/BPM1"}},),
    )
    root = write_tree(tmp_path / "facility", tree)

    done = rewrite_wiring(root)

    assert done.problems == []
    served = _served(root)
    assert served["BPM1:X"]["also"] == ["RACK:X"]
    assert served["BPM1:X"]["direction"] == "read"


def test_a_calibration_stated_for_a_layers_readback_alone_is_served(tmp_path: Path) -> None:
    tree = _split(
        (QF, QD, QD_RB, BPM),
        ({"address": "QD:RB", "calibration": OTHER_CAL},),
        channels=(RB_CHANNEL,),
    )
    root = write_tree(tmp_path / "facility", tree)

    done = rewrite_wiring(root)

    assert done.problems == []
    served = _served(root)
    assert served["QD:RB"]["calibration"] == OTHER_CAL
    assert served["QD:SP"].get("calibration") is None


def test_an_entry_that_contradicts_the_file_that_wires_its_address_is_a_problem(
    tmp_path: Path,
) -> None:
    tree = _split(
        (QF, {**QD, "calibration": CAL}, BPM), ({"address": "QD:SP", "calibration": OTHER_CAL},)
    )
    root = write_tree(tmp_path / "facility", tree)
    before = _texts(root)

    done = rewrite_wiring(root)

    (problem,) = done.problems
    assert "QD:SP" in problem and "calibration" in problem
    assert _texts(root) == before


# --- an `add` fix in the earlier form ------------------------------------------------


def _add(record: dict[str, Any]) -> dict[str, Any]:
    return {
        "schema": "osprey.facility.fixes/1",
        "fixes": [
            {
                "op": "add",
                "kind": "wiring",
                "id": f"SR/{record['address']}",
                "record": dict(record),
                "why": "Missing from the import.",
            }
        ],
    }


def test_an_add_fix_of_a_channel_of_a_stated_quantity_sets_the_records_reads(
    tmp_path: Path,
) -> None:
    tree = _imported(_earlier(QF, QD, BPM, channels=(RB_CHANNEL,)))
    tree[FIXES] = _add(QD_RB)
    root = write_tree(tmp_path / "facility", tree)

    done = rewrite_wiring(root)

    assert done.problems == []
    (fix,) = _fixes(root)
    assert (fix["op"], fix["fields"]) == ("set", {"reads": [{"address": "QD:RB"}]})
    assert fix["why"] == "Missing from the import."
    served = _served(root)
    assert (served["QD:RB"]["direction"], served["QD:RB"]["engine_role"]) == ("read", "readback")


def test_an_add_fix_of_a_quantity_no_layer_states_adds_its_record(tmp_path: Path) -> None:
    tree = _imported(_earlier(QF, BPM))
    tree[FIXES] = _add(QD)
    root = write_tree(tmp_path / "facility", tree)

    done = rewrite_wiring(root)

    assert done.problems == []
    (fix,) = _fixes(root)
    assert fix["op"] == "add"
    assert fix["record"] == {
        "inputs": [{"address": "QD:SP"}],
        "element": "QD",
        "engine": dict(SETTING),
    }
    assert _served(root)["QD:SP"]["direction"] == "write"


def test_an_add_fix_of_a_channel_on_no_node_says_so(tmp_path: Path) -> None:
    tree = _imported(_earlier(QF, QD, BPM, channels=({"id": "QD:RB"},)))
    tree[FIXES] = _add(QD_RB)
    root = write_tree(tmp_path / "facility", tree)
    before = _texts(root)

    done = rewrite_wiring(root)

    (problem,) = done.problems
    assert "add wiring SR/QD:RB" in problem
    assert "QD:RB" in problem and "on no device or place" in problem
    assert _texts(root) == before


# --- what a record cannot state ------------------------------------------------------


def test_a_readback_with_other_slice_weights_than_its_setpoint_is_a_problem(
    tmp_path: Path,
) -> None:
    weighted = {
        "address": "QF:RB",
        "slices": [{"element": "QFA", "weight": 2.0}, {"element": "QFB"}],
        "engine": dict(SETTING),
    }
    tree = _earlier(QF, weighted, QD, BPM, channels=({"id": "QF:RB", "on": {"device": "SR/QF"}},))
    root = write_tree(tmp_path / "facility", tree)
    before = _texts(root)

    done = rewrite_wiring(root)

    (problem,) = done.problems
    assert "QF:RB" in problem and "QF:SP" in problem and "slices" in problem
    assert _texts(root) == before


# --- a readback that stated no calibration -------------------------------------------


def _joined_read(*, reads_unconverted: bool) -> dict[str, Any]:
    channels = {
        "QD:SP": {"role": "setpoint", "on": {"device": "SR/QD"}},
        "QD:RB": {"on": {"device": "SR/QD"}},
    }
    joining = join_channels(
        "SR", [{**QD, "calibration": CAL}, QD_RB], channels, reads_unconverted=reads_unconverted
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


@pytest.mark.parametrize(("engine", "own"), [("pyat", False), ("pyorbit", True), ("dt4acc", True)])
def test_the_rewrite_keeps_a_bare_readback_as_its_engine_served_it(
    tmp_path: Path, engine: str, own: bool
) -> None:
    tree = _earlier(QF, {**QD, "calibration": CAL}, QD_RB, BPM, channels=(RB_CHANNEL,))
    model(tree, "SR")["engine"] = engine
    root = write_tree(tmp_path / "facility", tree)

    assert rewrite_wiring(root).problems == []

    sr = read_yaml((root / MODELS).read_text(encoding="utf-8"))[0]
    (record,) = [r for r in sr["wiring"] if r.get("element") == "QD"]
    (read,) = record["reads"]
    assert record["calibration"] == CAL
    assert ("calibration" in read) is own


# --- what an import and a load need --------------------------------------------------


def test_an_import_and_a_build_load_neither_the_rewrite_nor_a_second_yaml_library() -> None:
    script = (
        "import sys\n"
        "import osprey_facility.build\n"
        "import osprey_facility.layers.mml.importer\n"
        "import osprey_facility.layers.pyaml.importer\n"
        "print(sorted(m for m in sys.modules "
        "if m == 'osprey_facility.wiring_rewrite' or m.split('.')[0] == 'ruamel'))\n"
    )

    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, check=True
    )

    assert result.stdout.strip() == "[]"


def test_a_load_parses_each_models_file_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = write_tree(tmp_path / "facility", _imported(deck_tree()))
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
