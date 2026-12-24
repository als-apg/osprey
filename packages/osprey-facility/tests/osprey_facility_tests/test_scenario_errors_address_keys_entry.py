"""The entry that moves a scenario's address-keyed ``faults`` to ``errors.channels``."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest
import yaml

from osprey_facility.format_stamp import FACILITY_ENTRIES
from osprey_facility.ledger import load_entry_function, load_ledger, verify_examples

ENTRY = FACILITY_ENTRIES / "009-scenario-errors-address-keys"
SCENARIO = "simulation/scenarios/warm.yaml"

plan: Callable[[Path], dict] = load_entry_function(ENTRY / "step.py", "plan")


def _write(root: Path, rel: str, text: str) -> Path:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(text.encode("utf-8"))
    return path


@pytest.fixture
def tree(tmp_path: Path) -> Path:
    root = tmp_path / "facility"
    _write(root, "records/channels.yaml", "- id: A:X\n- id: A:Y\n- id: A:SP\n- id: 7\n")
    return root


def _after(root: Path, text: str) -> str:
    """The scenario *text* after the step, which then has no more work on it."""
    path = _write(root, SCENARIO, text)
    changes = plan(root)
    if changes:
        assert list(changes) == [SCENARIO]
        path.write_bytes(changes[SCENARIO])
        assert plan(root) == {}
    return path.read_bytes().decode("utf-8")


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
            "  BR:\n    A:Y: {gain: 3}\n    # Below.\n",
            "errors:\n  channels:\n    # ring\n    # Booster next.\n    A:X: {gain: 2}\n"
            "    A:Y: {gain: 3}\n    # Below.\n",
            id="two-models-and-their-comments",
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
        pytest.param("faults:\n  SR:\n    A:X: 2\n", id="bare-value"),
        pytest.param("faults:\n  SR:\n    A:X: {roll: 0.1, gain: 2}\n", id="roll"),
        pytest.param(
            "faults:\n  SR:\n    A:X: {gain: 2}\n  BR:\n    A:X: {gain: 3}\n", id="two-models"
        ),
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


@pytest.mark.parametrize("through", ["file", "directory"])
def test_a_linked_scenario_is_never_rewritten_through_the_link(tree: Path, through: str) -> None:
    elsewhere = _write(tree.parent, "elsewhere/warm.yaml", "faults:\n  SR:\n    A:X: {gain: 2}\n")
    link = tree / SCENARIO if through == "file" else (tree / SCENARIO).parent
    link.parent.mkdir(parents=True, exist_ok=True)
    link.symlink_to(elsewhere if through == "file" else elsewhere.parent)
    assert plan(tree) == {}


def test_a_tree_without_channel_records_moves_nothing(tmp_path: Path) -> None:
    text = "faults:\n  SR:\n    A:X: {gain: 2}\n"
    assert _after(tmp_path, text) == text


def test_values_outside_the_block_keep_their_bytes(tree: Path) -> None:
    head = "description: 'It is  # not a comment,\n  folded.'\ntext: |\n  # kept\n   as is\n\n"
    tail = "\n# Below.\nlogbook:\n- {a:   1}\n"
    after = _after(tree, f"{head}faults:\n  SR:\n    A:X:\n      gain: 2\n{tail}")
    assert after == f"{head}errors:\n  channels:\n    A:X:\n      gain: 2\n{tail}"
    assert "faults" not in yaml.safe_load(after)
