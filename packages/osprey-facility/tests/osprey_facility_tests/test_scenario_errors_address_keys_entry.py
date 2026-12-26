"""The entry that moves a scenario's ``faults`` to where the facility's files place each error.

It decides per entry, from the source files alone: no build, no engine and no
profile. So an error field the engine does not know moves and the build refuses
it, an entry of a model the deployment does not simulate moves like any other,
and an undecided entry does not keep the decided ones of its file.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import yaml

from osprey_connectors.simulation.state import scenario_targets, validate_composition
from osprey_facility.format_stamp import FACILITY_ENTRIES
from osprey_facility.ledger import (
    apply_plan,
    check_plan,
    load_entry_function,
    load_ledger,
    verify_examples,
)
from osprey_facility_tests._entry_trees import (
    BROKEN,
    break_file,
    text_after,
    write_file,
    write_files,
)

ENTRY = FACILITY_ENTRIES / "009-scenario-errors-address-keys"
SCENARIO = "simulation/scenarios/warm.yaml"

#: Two readings and one setpoint of the ring, and a reading of the booster.
CHANNELS = """\
- {id: A:X, on: {device: D}}
- {id: A:Y, on: {device: D}}
- {id: A:SP, role: setpoint}
- {id: B:X}
- id: 7
"""
MODELS = """\
- name: SR
  engine: pyat
  wiring:
  - {address: A:X, element: BPM, engine: {axis: x}}
  - {address: A:Y, element: BPM, engine: {axis: y}}
  - {address: A:SP, element: QF, engine: {attribute: PolynomB, index: 1}}
- name: BR
  engine: pyat
  wiring:
  - {address: B:X, element: BPM, engine: {axis: x}}
"""

#: A ring with a split quadrupole, and a transfer line, in the wiring form of 2026.11.
RING = {
    "records/places.yaml": """\
- {id: SR, span: {model: SR, from_marker: M1}}
- {id: LINE, span: {model: LINE, from_marker: M0}}
""",
    "records/devices.yaml": """\
- {id: SR/QF}
- {id: SR/QD}
- {id: SR/BPM1}
- {id: SR/CAV}
- {id: LINE/Q1}
""",
    "records/channels.yaml": """\
- {id: QF:SP, role: setpoint, on: {device: SR/QF}}
- {id: QD:SP, role: setpoint, on: {device: SR/QD}}
- {id: BPM1:X, on: {device: SR/BPM1}}
- {id: CAV:SP, role: setpoint, on: {device: SR/CAV}}
- {id: LQ:SP, role: setpoint, on: {device: LINE/Q1}}
""",
    "simulation/models.yaml": """\
- name: SR
  engine: pyat
  settings: {pyat: {error_elements: [{element: BEND}]}}
  wiring:
  - address: QF:SP
    slices: [{element: QFA}, {element: QFB}]
    engine: {attribute: PolynomB, index: 1}
  - {address: QD:SP, element: QD, engine: {attribute: PolynomB, index: 1}}
  - {address: BPM1:X, element: BPM1, engine: {axis: x}}
  - {address: CAV:SP, element: CAV, engine: {attribute: Voltage}}
- name: LINE
  engine: pyat
  wiring:
  - {address: LQ:SP, element: Q1, engine: {attribute: PolynomB, index: 1}}
""",
}

plan: Callable[[Path], dict] = load_entry_function(ENTRY / "step.py", "plan")
remaining: Callable[[Path], list[str]] = load_entry_function(
    FACILITY_ENTRIES / "012-scenario-errors-by-location" / "check.py", "remaining"
)


@pytest.fixture
def tree(tmp_path: Path) -> Path:
    root = tmp_path / "facility"
    write_file(root, "records/channels.yaml", CHANNELS)
    write_file(root, "simulation/models.yaml", MODELS)
    return root


@pytest.fixture
def ring(tmp_path: Path) -> Path:
    root = tmp_path / "facility"
    write_files(root, RING)
    return root


def _after(root: Path, text: str) -> str:
    """The scenario *text* after the step, which then has no more work on it."""
    return text_after(plan, root, SCENARIO, text)


def test_the_entry_examples_hold() -> None:
    entries, _problems = load_ledger(FACILITY_ENTRIES, "facility")
    [entry] = [e for e in entries if e.slug == "scenario-errors-address-keys"]
    assert (entry.format, entry.kind) == (9, "automatic")
    assert verify_examples(entry) == []


@pytest.mark.parametrize(
    ("before", "after"),
    [
        pytest.param(
            "faults:\r\n  SR:\r\n    A:X:\r\n      gain: 2  # c\r\nkey: 1\r\n",
            "errors:\r\n  channels:\r\n    A:X:\r\n      gain: 2  # c\r\nkey: 1\r\n",
            id="crlf",
        ),
        pytest.param(
            "faults:\n  SR:\n    A:X: {gain: 2}",
            "errors:\n  channels:\n    A:X: {gain: 2}",
            id="no-final-newline",
        ),
        pytest.param(
            "faults:\n    SR:\n        A:X:\n            gain: 2\n",
            "errors:\n  channels:\n    A:X:\n        gain: 2\n",
            id="four-space-indentation",
        ),
        pytest.param(
            "faults:\n  SR:  # ring\n    A:X: {gain: 2}\n  # Booster next.\n"
            "  BR:\n    B:X: {gain: 3}\n    # Below.\n",
            "errors:\n  channels:\n    # ring\n    A:X: {gain: 2}\n"
            "    # Booster next.\n    B:X: {gain: 3}\n    # Below.\n",
            id="two-models-and-their-comments",
        ),
        pytest.param(
            "faults:\n  SR: {A:X: {gain: 2}}\n  # Booster next.\n  BR: {B:X: {gain: 3}}\n",
            "errors:\n  channels:\n    A:X: {gain: 2}\n    # Booster next.\n    B:X: {gain: 3}\n",
            id="a-comment-between-models-in-flow-style",
        ),
        pytest.param(
            "faults: {SR: {A:X: {gain: 2}\n  # Ring.\n  },\n  # Booster.\n  gun: 0.9}\n",
            "faults:\n  # Booster.\n  gun: 0.9\n"
            "errors:\n  channels:\n    A:X: {gain: 2}\n    # Ring.\n",
            id="comments-in-and-after-a-model-in-flow-style",
        ),
        pytest.param(
            "faults:\n  SR:\n    QF: {dx: 1}\n\n    # Ring.\n  BR:\n    B:X: {gain: 3}\n",
            "faults:\n  SR:\n    QF: {dx: 1}\n\n    # Ring.\n"
            "errors:\n  channels:\n    B:X: {gain: 3}\n",
            id="a-comment-below-a-model-that-stays",
        ),
        pytest.param(
            "faults:\n  SR:\n    A:X: {gain: 2}\n\n    # Ring.\n  gun: 0.9\n",
            "faults:\n  gun: 0.9\nerrors:\n  channels:\n    A:X: {gain: 2}\n\n    # Ring.\n",
            id="a-comment-below-a-model-that-moves",
        ),
        pytest.param(
            "faults:\n  # Ring.\n  SR:  # none\n    # No errors yet.\n  # Booster.\n"
            "  BR:\n    B:X: {gain: 3}\n",
            "# Ring.\n# none\n# No errors yet.\n"
            "errors:\n  channels:\n    # Booster.\n    B:X: {gain: 3}\n",
            id="the-comments-of-a-model-without-errors",
        ),
        pytest.param(
            "faults:\n  SR:\n    # No errors yet.\n  BR: {B:X: {gain: 3}, QF: {dx: 1}}\n",
            "# No errors yet.\nfaults:\n  BR:\n    QF: {dx: 1}\n"
            "errors:\n  channels:\n    B:X: {gain: 3}\n",
            id="a-model-without-errors-beside-flow-style",
        ),
        pytest.param(
            "overrides:\n  A:SP:  # cold\n  B:SP: 1\nfaults:\n  SR:\n    A:SP: 0.4  # warm\n",
            "overrides:\n  # cold\n  A:SP: 0.4  # warm\n  B:SP: 1\n",
            id="override-stated-empty",
        ),
        pytest.param(
            "overrides: {'A:SP': , B:SP: 1}\nfaults: {SR: {A:SP: 0.4}}\n",
            "overrides:\n  A:SP: 0.4\n  B:SP: 1\n",
            id="override-stated-empty-in-flow-style",
        ),
        pytest.param(
            "errors:\n  channels:\n    A:X: null\n    A:Y: {gain: 1}\n"
            "faults:\n  SR:\n    A:X:\n      gain: 2\n",
            "errors:\n  channels:\n    A:X:\n      gain: 2\n    A:Y: {gain: 1}\n",
            id="error-stated-empty",
        ),
        pytest.param(
            'faults: {"SR": {"A:X":{"gain": 2}, QF: {dx: 1}}, gun: 0.9}\n',
            'faults:\n  "SR":\n    QF: {dx: 1}\n  gun: 0.9\n'
            'errors:\n  channels:\n    "A:X": {"gain": 2}\n',
            id="flow-with-a-remainder",
        ),
        pytest.param(
            "faults:\n  SR: {A:X: {gain: 2,  # first\n             offset: 1}}\n  gun: 0.9  # g\n",
            "faults:\n  gun: 0.9  # g\nerrors:\n  channels:\n"
            "    A:X: {gain: 2,  # first\n      offset: 1}\n",
            id="flow-value-over-two-lines",
        ),
        pytest.param(
            "errors:\n  devices:\n    D: {roll: 1}\nfaults:  # f\n  SR:\n    A:X: {gain: 2}\n",
            "errors:\n  devices:\n    D: {roll: 1}\n  channels:\n    # f\n    A:X: {gain: 2}\n",
            id="errors-without-channels",
        ),
        pytest.param(
            "faults:\n  SR:\n    A:X: {gain: 2}\nerrors: {channels: {A:Y: {gain: 3}}}  # e\n",
            "errors:\n  channels:\n    A:Y: {gain: 3}  # e\n    A:X: {gain: 2}\n",
            id="errors-in-flow-style",
        ),
        pytest.param(
            "faults:\n  SR:\n    A:X: {gain: 2}\nerrors:\nkey: 1\n",
            "errors:\n  channels:\n    A:X: {gain: 2}\nkey: 1\n",
            id="errors-stated-empty",
        ),
        pytest.param("key: 1\nfaults: {}  # none\n", "key: 1\n# none\n", id="faults-empty"),
        pytest.param(
            "faults:\n  SR: {}\n  gun: 0.9\n", "faults:\n  gun: 0.9\n", id="a-model-empty"
        ),
    ],
)
def test_the_step_rewrites(tree: Path, before: str, after: str) -> None:
    assert _after(tree, before) == after


@pytest.mark.parametrize(
    "text",
    [
        pytest.param("faults:\n  SR:\n    A:Z: {gain: 2}\n", id="address-not-recorded"),
        pytest.param("faults:\n  SR:\n    a:x: {gain: 2}\n", id="address-in-another-case"),
        pytest.param("faults:\n  SR:\n    7: {gain: 2}\n", id="key-not-text"),
        pytest.param("faults:\n  SR:\n    A:X: 2\n", id="bare-value-on-a-reading"),
        pytest.param("faults:\n  BR:\n    A:X: {gain: 2}\n", id="address-of-another-model"),
        pytest.param("faults:\n  gun:\n    A:X: {gain: 2}\n", id="no-model"),
        pytest.param("faults:\n  SR:\n    A:SP: stuck\n", id="fault-word"),
        pytest.param("faults:\n  SR:\n    A:SP:\n", id="no-value"),
        pytest.param(
            "errors: {channels: {A:X: {gain: 2}}}\nfaults:\n  SR:\n    A:X: {gain: 2}\n",
            id="already-under-errors",
        ),
        pytest.param("faults:\n  SR:\n    A:X: &x {gain: 2}\nkey: *x\n", id="anchor"),
        pytest.param("faults:\n  SR:\n    A:X: {gain: 1}\n    A:X: {gain: 2}\n", id="key-twice"),
        pytest.param("faults:\n  SR:\n    A:X: {gain: 2}\nerrors: 3\n", id="errors-not-a-mapping"),
        pytest.param("faults: [A:X]\n", id="faults-a-list"),
        pytest.param("{faults: {SR: {A:X: {gain: 2}}}}\n", id="file-in-flow-style"),
        pytest.param("faults: [unclosed\n", id="does-not-parse"),
        pytest.param("- faults\n", id="not-a-mapping"),
    ],
)
def test_the_step_leaves_the_file_as_it_is(tree: Path, text: str) -> None:
    assert _after(tree, text) == text


def test_a_block_that_holds_itself_is_left(tree: Path) -> None:
    text = "x: &x [*x]\nfaults:\n  SR:\n    A:X: {gain: 2}\n"
    assert _after(tree, text) == text


@pytest.mark.parametrize("through", ["file", "directory"])
def test_a_linked_scenario_is_never_rewritten_through_the_link(tree: Path, through: str) -> None:
    elsewhere = write_file(
        tree.parent, "elsewhere/warm.yaml", "faults:\n  SR:\n    A:X: {gain: 2}\n"
    )
    link = tree / SCENARIO if through == "file" else (tree / SCENARIO).parent
    link.parent.mkdir(parents=True, exist_ok=True)
    link.symlink_to(elsewhere if through == "file" else elsewhere.parent)
    assert plan(tree) == {}


def test_a_scenario_of_another_repository_is_left(tree: Path) -> None:
    write_file(tree, "simulation/.git", "gitdir: elsewhere\n")
    write_file(tree, SCENARIO, "faults:\n  SR:\n    A:X: {gain: 2}\n")
    assert plan(tree) == {}


def test_a_link_to_nowhere_does_not_stop_the_step(tree: Path) -> None:
    write_file(tree, SCENARIO, "faults:\n  SR:\n    A:X: {gain: 2}\n")
    (tree / "simulation/scenarios/.#warm.yaml").symlink_to("someone@host.1234")
    assert list(plan(tree)) == [SCENARIO]


@pytest.mark.parametrize("missing", ["records/channels.yaml", "simulation/models.yaml"])
def test_a_tree_without_channel_records_or_models_moves_nothing(tree: Path, missing: str) -> None:
    (tree / missing).unlink()
    text = "faults:\n  SR:\n    A:X: {gain: 2}\n"
    assert _after(tree, text) == text


@pytest.mark.parametrize("fault", BROKEN)
@pytest.mark.parametrize(
    "rel",
    ["records/devices.yaml", "imported/mml/models.yaml", "limits.yaml", "provenance/fixes.yaml"],
)
def test_nothing_is_decided_while_a_facility_file_cannot_be_read(
    tree: Path, rel: str, fault: str
) -> None:
    break_file(tree, rel, fault)
    text = "faults:\n  SR:\n    A:X: {gain: 2}\n"
    assert _after(tree, text) == text


@pytest.mark.parametrize(
    ("rel", "text"),
    [
        ("limits.yaml", "records: {A:SP: {writable: false}}\n"),
        ("provenance/fixes.yaml", "fixes: {op: drop, kind: channel, id: 'A:SP'}\n"),
        ("provenance/fixes.yaml", "fixes: [{op: drop, kind: [channel], id: 'A:SP'}]\n"),
        ("imported/mml/models.yaml", "- {name: BR, wiring: {address: 'A:SP'}}\n"),
        ("imported/mml/models.yaml", "- {name: BR, wiring: [{address: 'B:X', also: 'A:SP'}]}\n"),
        ("imported/mml/models.yaml", "- {name: BR, wiring: [{reads: {address: 'A:SP'}}]}\n"),
        ("imported/mml/models.yaml", "- {name: [BR], wiring: [{address: 'A:SP'}]}\n"),
    ],
)
def test_nothing_is_decided_from_a_value_of_the_wrong_shape(
    tree: Path, rel: str, text: str
) -> None:
    write_file(tree, rel, text)
    scenario = "faults:\n  SR:\n    A:SP: 0.4\n"
    assert _after(tree, scenario) == scenario


def test_an_empty_facility_file_holds_nothing(tree: Path) -> None:
    for rel in ("records/devices.yaml", "limits.yaml", "provenance/fixes.yaml"):
        write_file(tree, rel, "# None yet.\n")
    write_file(tree, "imported/README.md", "Notes.\n")
    (tree / "imported/.#README.md").symlink_to("someone@host.1234")
    assert "faults" not in _after(tree, "faults:\n  SR:\n    A:X: {gain: 2}\n")


def test_values_outside_the_block_keep_their_bytes(tree: Path) -> None:
    head = "description: 'It is  # not a comment,\n  folded.'\ntext: |\n  # kept\n   as is\n\n"
    tail = "\n# Below.\nlogbook:\n- {a:   1}\n"
    after = _after(tree, f"{head}faults:\n  SR:\n    A:X:\n      gain: 2\n{tail}")
    assert after == f"{head}errors:\n  channels:\n    A:X:\n      gain: 2\n{tail}"
    assert "faults" not in yaml.safe_load(after)


# -- where each error goes ------------------------------------------------------


def test_each_error_goes_where_it_sits(ring: Path) -> None:
    before = """\
faults:
  SR:
    # The monitor hangs askew.
    BPM1:X: {roll: 0.002, offset: 1.0e-4}
    QD:SP: 0.5  # a start value
    QF:SP: {cal_factor: -0.5}
    QD/dx: 5.0e-5
    QFA:
      dy: 1.0e-5  # measured
    BEND: {roll: 1.0e-3}
    lattice: {circumference_error: 1.0e-4}  # surveyed
  LINE:
    LQ:SP/polarity: -1
    Q1: {dx: 2.0e-5}
"""
    assert (
        _after(ring, before)
        == """\
errors:
  channels:
    # The monitor hangs askew.
    BPM1:X: {offset: 1.0e-4}
    QF:SP: {polarity: -1, cal_factor: 0.5}
    LQ:SP: {polarity: -1}
  devices:
    SR/BPM1: {roll: 0.002}
  elements:
    SR:
      QD: {dx: 5.0e-5}
      QFA:
        dy: 1.0e-5  # measured
      BEND: {roll: 1.0e-3}
    LINE:
      Q1: {dx: 2.0e-5}
  places:
    SR: {circumference_error: 1.0e-4}  # surveyed
overrides:
  QD:SP: 0.5  # a start value
"""
    )


@pytest.mark.parametrize(
    ("before", "after"),
    [
        pytest.param(
            "overrides:\n  QF:SP: 0.4  # nominal\n\n# The faults.\n"
            "faults: {SR: {QD:SP: -0.5}}\ndescription: More.\n",
            "overrides:\n  QF:SP: 0.4  # nominal\n  QD:SP: -0.5\n\n# The faults.\n"
            "description: More.\n",
            id="into-the-overrides-of-the-file",
        ),
        pytest.param(
            "overrides: {QF:SP: 0.4}\nfaults: {SR: {QD:SP: 0.5}}\n",
            "overrides:\n  QF:SP: 0.4\n  QD:SP: 0.5\n",
            id="into-overrides-in-flow-style",
        ),
        pytest.param(
            "overrides:\n  QD:SP: 0.5\nfaults:\n  SR:\n    QD:SP: 0.5  # again\n",
            "overrides:\n  QD:SP: 0.5\n# again\n",
            id="the-override-is-there-already",
        ),
        pytest.param(
            "description: A.\r\nfaults:\r\n  SR:\r\n    QD:SP: 0.5\r\n",
            "description: A.\r\noverrides:\r\n  QD:SP: 0.5\r\n",
            id="crlf",
        ),
        pytest.param(
            "faults: {SR: {QD: {dx: 1.0e-5}}}\n"
            "errors: {elements: {SR: {QFA: {dx: 2.0e-5}}}, places: {LINE: {x: 1}}}\n",
            "errors:\n  elements:\n    SR:\n      QFA: {dx: 2.0e-5}\n      QD: {dx: 1.0e-5}\n"
            "  places: {LINE: {x: 1}}\n",
            id="into-the-place-of-the-file",
        ),
        pytest.param(
            "faults: {SR: {QD:SP: {cal_offset: 1.0}, QD:SP/cal_factor: 0.5}}\n",
            "errors:\n  channels:\n    QD:SP: {cal_offset: 1.0, cal_factor: 0.5}\n",
            id="one-target-in-two-spellings",
        ),
        pytest.param(
            "faults:\n  SR:\n    QD:SP:\n      # The cable is swapped.\n"
            "      cal_factor: -1.0  # exactly\n",
            "errors:\n  channels:\n    # The cable is swapped.\n    # exactly\n"
            "    QD:SP: {polarity: -1}\n",
            id="a-factor-of-minus-one-is-a-polarity-alone",
        ),
    ],
)
def test_what_an_entry_becomes(ring: Path, before: str, after: str) -> None:
    assert _after(ring, before) == after


@pytest.mark.parametrize(
    "faults",
    [
        "{SR: {BPM1:X: 0.1}}",
        "{SR: {LQ:SP: 0.1}}",
        "{LINE: {QD:SP: {cal_factor: 0.5}}}",
        "{SR: {QDX: {dx: 1.0e-5}}}",
        "{LINE: {QD: {dx: 1.0e-5}}}",
        "{BOOSTER: {QD:SP: 0.1}}",
        "{BOOSTER: {lattice: {circumference_error: 0.1}}}",
        "{SR: {nonsense: 1.0}}",
        "{SR: {QD:SP: {cal_factor: -0.5, cal_offset: 1.0}}}",
        "{SR: {QD:SP/cal_factor: -0.5, QD:SP/cal_offset: 1.0}}",
        "{SR: {QD:SP: {cal_offset: 1.0}, QD:SP/cal_factor: -0.5}}",
        "{SR: {QD:SP/cal_factor: -0.5, QD:SP/polarity: -1}}",
        "{SR: {CAV:SP: {cal_factor: -0.5}}}",
        "{SR: {BPM1:X: {roll: 0.002}, BPM1:X/roll: 0.003}}",
        "{SR: {QD:SP: {roll: 0.002}}}",
        "{SR: {QD:SP: 0.5, QD:SP/cal_offset: 1.0}}",
    ],
)
def test_what_the_files_do_not_decide_stays_and_the_rest_moves(ring: Path, faults: str) -> None:
    kept = yaml.safe_load(faults)
    # An entry beside it that is decided moves all the same.
    stated = {"faults": {**kept, "SR": {**kept.get("SR", {}), "QF:SP": {"polarity": -1}}}}
    after = yaml.safe_load(_after(ring, yaml.safe_dump(stated, sort_keys=False)))
    assert after == {"faults": kept, "errors": {"channels": {"QF:SP": {"polarity": -1}}}}


def test_two_values_for_one_setpoint_stay(ring: Path) -> None:
    text = "overrides: {QD:SP: 1.0}\nfaults: {SR: {QD:SP: 0.5}}\n"
    assert _after(ring, text) == text


@pytest.mark.parametrize(
    ("limit", "moves"),
    [
        ("writable: false", False),
        ("writable: false, min_value: 0, max_value: 1", False),
        ("max_value: 1", False),
        ("min_value: 0, max_value: 1", True),
    ],
)
def test_a_value_for_a_setpoint_the_limits_lock_stays(ring: Path, limit: str, moves: bool) -> None:
    write_file(ring, "limits.yaml", f"records:\n- {{address: QD:SP, {limit}}}\n")
    text = "faults:\n  SR:\n    QD:SP: 0.5\n"
    assert _after(ring, text) == ("overrides:\n  QD:SP: 0.5\n" if moves else text)


def test_a_word_stays_a_word(ring: Path) -> None:
    channels = RING["records/channels.yaml"].replace(
        "{id: QD:SP, ", "{id: QD:SP, value_type: enum, options: [on, off], "
    )
    write_file(ring, "records/channels.yaml", channels)
    assert _after(ring, "faults: {SR: {QD:SP: on}}\n") == "overrides:\n  QD:SP: on\n"


# -- a monitor's device ---------------------------------------------------------

ROLL = "faults:\n  SR:\n    BPM1:X: {roll: 0.002}\n"


def test_a_roll_stays_when_the_device_holds_another_wired_element(ring: Path) -> None:
    channels = RING["records/channels.yaml"].replace("on: {device: SR/QD}", "on: {device: SR/BPM1}")
    write_file(ring, "records/channels.yaml", channels)
    assert _after(ring, ROLL) == ROLL


def test_a_roll_stays_when_two_devices_hold_the_monitor(ring: Path) -> None:
    write_file(
        ring,
        "records/channels.yaml",
        RING["records/channels.yaml"] + "- {id: Z:Y, on: {device: Z}}\n",
    )
    models = RING["simulation/models.yaml"].replace(
        "- name: LINE", "  - {address: Z:Y, element: BPM1, engine: {axis: y}}\n- name: LINE"
    )
    write_file(ring, "simulation/models.yaml", models)
    assert _after(ring, ROLL) == ROLL


# -- a place that leads to one model --------------------------------------------

ELEMENT = "faults:\n  SR:\n    QD: {dx: 1}\n"
LATTICE = "faults:\n  SR:\n    lattice: {circumference_error: 1}\n"


def _place(root: Path, places: str, devices: str) -> None:
    write_file(root, "records/places.yaml", places)
    write_file(root, "records/devices.yaml", devices)


def test_an_element_goes_to_the_place_its_device_states(ring: Path) -> None:
    _place(
        ring,
        "- {id: SR}\n- {id: SR/S1}\n- {id: SR/S2}\n- {id: SR/LINE}\n",
        "- {id: SR/QD, place: SR/S1}\n- {id: SR/QF, place: SR/S2}\n"
        "- {id: LINE/Q1, place: SR/LINE}\n",
    )
    assert _after(ring, ELEMENT) == "errors:\n  elements:\n    SR/S1:\n      QD: {dx: 1}\n"
    # The place that holds the ring holds the line too.
    assert _after(ring, LATTICE) == LATTICE


@pytest.mark.parametrize(
    "line",
    [
        pytest.param("- {id: LINE/Q1, place: SR/S1}\n", id="stated"),
        pytest.param("- {id: LINE/Q1, place: SR}\n", id="stated-above-a-span"),
        pytest.param("- {id: LINE/Q1}\n", id="stated-nowhere"),
    ],
)
def test_a_place_that_could_hold_two_models_decides_nothing(ring: Path, line: str) -> None:
    _place(
        ring,
        "- {id: SR}\n- {id: SR/S1, span: {model: LINE}}\n",
        "- {id: SR/QD, place: SR/S1}\n- {id: SR/QF, place: SR/S1}\n" + line,
    )
    for text in (ELEMENT, LATTICE):
        assert _after(ring, text) == text


def test_a_located_in_claim_may_place_a_device(ring: Path) -> None:
    _place(
        ring,
        "- {id: SR}\n- {id: HALL}\n",
        "- {id: SR/QD, place: SR}\n- {id: SR/QF, place: SR}\n- {id: SR/BPM1, place: SR}\n"
        "- {id: SR/CAV, place: SR}\n",
    )
    moved = LATTICE.replace("faults:\n  SR:\n    lattice", "errors:\n  places:\n    SR")
    assert _after(ring, LATTICE) == moved
    claim = "- {id: c, type: located_in, subject: {device: LINE/Q1}, object: {place: SR}}\n"
    write_file(ring, "records/relations.yaml", claim)
    assert _after(ring, LATTICE) == LATTICE


def test_a_lattice_no_place_holds_whole_stays(ring: Path) -> None:
    _place(
        ring,
        "- {id: A}\n- {id: B}\n",
        "- {id: SR/QD, place: A}\n- {id: SR/QF, place: B}\n",
    )
    assert _after(ring, LATTICE) == LATTICE
    assert "    A:\n      QD: {dx: 1}\n" in _after(ring, ELEMENT)


# -- the other forms of the facility's files ------------------------------------


def test_wiring_that_lists_its_channels_is_read(ring: Path) -> None:
    write_file(
        ring,
        "simulation/models.yaml",
        "- name: SR\n  engine: pyat\n  wiring:\n"
        "  - {inputs: [{address: QD:SP}], element: QD, engine: {attribute: KickAngle}}\n"
        "  - {reads: [{address: BPM1:X}], element: BPM1, engine: {axis: x}}\n",
    )
    after = yaml.safe_load(
        _after(
            ring, "faults: {SR: {QD:SP: {cal_factor: -2.0}, BPM1:X: {roll: 0.1}, QD: {dx: 1}}}\n"
        )
    )
    assert after["errors"] == {
        "channels": {"QD:SP": {"polarity": -1, "cal_factor": 2.0}},
        "devices": {"SR/BPM1": {"roll": 0.1}},
        "elements": {"SR": {"QD": {"dx": 1}}},
    }


@pytest.mark.parametrize(
    ("fix", "text", "moves"),
    [
        ("{op: set, kind: channel, id: 'QD:SP', fields: {role: readback}}", "QD:SP: 0.5", False),
        ("{op: drop, kind: channel, id: 'QD:SP'}", "QD:SP: 0.5", False),
        ("{op: set, kind: wiring, id: 'SR/QD:SP', fields: {element: QD2}}", "QD2: {dx: 1}", True),
        ("{op: set, kind: wiring, id: 'SR/QD:SP', fields: {element: QD2}}", "QD: {dx: 1}", False),
        ("{op: set, kind: wiring, id: SR/SR/QD/PolynomB, fields: {}}", "QD: {dx: 1}", False),
        ("{op: drop, kind: wiring, id: 'SR/QD:SP'}", "QD:SP: 0.5", False),
        ("{op: set, kind: device, id: LINE/Q1, fields: {place: SR}}", "QD: {dx: 1}", False),
        ("{op: drop, kind: model, id: LINE}", "QD: {dx: 1}", True),
    ],
)
def test_the_fixes_are_applied_first(ring: Path, fix: str, text: str, moves: bool) -> None:
    write_file(ring, "provenance/fixes.yaml", f"fixes:\n- {fix}\n")
    before = f"faults:\n  SR:\n    {text}\n"
    assert ("faults" not in _after(ring, before)) is moves


# -- what the note says ---------------------------------------------------------


def _writes(scenario: dict) -> set[str]:
    """What a scenario writes by the rule of the form it is in.

    ``faults`` wrote plain names, an address or ``<target>/<field>``.
    """
    if "faults" not in scenario:
        errors = {"SR": {"targets": scenario.get("errors", {}).get("channels", {})}}
        words = scenario.get("channel_faults", {})
        held = dict.fromkeys((a for listed in words.values() for a in listed), "stuck")
        record: Any = {"overrides": scenario.get("overrides"), "errors": errors}
        return scenario_targets({**record, "channel_faults": held})
    return {
        f"{target}/{name}"
        for block in scenario["faults"].values()
        for target, fields in block.items()
        for name in fields
    }


def test_two_scenarios_may_no_longer_be_active_together(ring: Path) -> None:
    """A channel fault holds its channel whole, so it meets an error on it, as the note says."""
    faulty = yaml.safe_load("faults: {SR: {QD:SP: {cal_factor: 0.5}}}")
    stuck = {"channel_faults": {"stuck": ["QD:SP"]}}
    pair = ["faulty", "stuck"]
    before = {"faulty": _writes(faulty), "stuck": {"QD:SP"}}
    assert validate_composition(before, pair) == []

    after = yaml.safe_load(_after(ring, yaml.safe_dump(faulty)))
    now = {"faulty": _writes(after), "stuck": _writes(stuck)}
    assert [conflict.target for conflict in validate_composition(now, pair)] == ["QD:SP"]

    [entry] = [e for e in load_ledger(FACILITY_ENTRIES, "facility")[0] if e.path == ENTRY]
    assert "may now be refused together" in entry.note
    assert "does not simulate" in entry.note


# -- the entry that finishes it -------------------------------------------------


@pytest.mark.parametrize(
    ("faults", "says"),
    [
        ("{SR: {QD:SP: 0.5}}", "`limits.yaml` locks"),
        ("{SR: {CAV:SP: {cal_factor: -0.5}}}", "a factor takes no sign"),
        ("{SR: {CAV:SP/cal_factor: -0.5}}", "a factor takes no sign"),
        ("{SR: {QF:SP: {cal_factor: -0.5, cal_offset: 1.0}}}", "`cal_offset` beside it"),
        ("{SR: {BPM1:X: 0.1}}", "state its error under `errors.channels`"),
    ],
)
def test_what_stays_is_named_with_its_line(ring: Path, faults: str, says: str) -> None:
    write_file(ring, "limits.yaml", "records:\n- {address: QD:SP, writable: false}\n")
    text = f"description: A.\nfaults: {faults}\n"
    assert _after(ring, text) == text
    [left] = remaining(ring)
    assert left.startswith(f"`{SCENARIO}` line 2: ") and says in left


def test_a_value_the_limits_admit_is_not_called_locked(ring: Path) -> None:
    write_file(ring, "limits.yaml", "records:\n- {address: BPM1:X, min_value: 0, max_value: 1}\n")
    write_file(ring, SCENARIO, "faults: {SR: {BPM1:X: 0.1}}\n")
    assert "locks" not in remaining(ring)[0]
    write_file(ring, "limits.yaml", "x: [unclosed\n")
    assert "locks" not in remaining(ring)[0]


@pytest.mark.parametrize(
    "faults",
    [
        "\n  <<: {SR: {QF:SP: {cal_factor: 0.5}}}",
        "\n  SR:\n    <<: {QF:SP: {cal_factor: 0.5}}",
        "\n  SR:\n    QF:SP: {<<: {cal_factor: -0.5}}",
    ],
)
def test_an_error_a_merge_brings_in_is_left_and_named(ring: Path, faults: str) -> None:
    write_file(ring, SCENARIO, f"faults:{faults}\n")
    assert plan(ring) == {}
    assert any(sentence.startswith(f"`{SCENARIO}`") for sentence in remaining(ring))


def test_an_empty_block_of_fixes_holds_nothing_up(ring: Path) -> None:
    write_file(ring, SCENARIO, "faults:\n  SR:\n    QF:SP: {cal_factor: 0.5}\n")
    write_file(ring, "provenance/fixes.yaml", "fixes: {}\n")
    apply_plan(check_plan(plan(ring), ring))
    assert (plan(ring), remaining(ring)) == ({}, [])
