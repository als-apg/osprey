"""The entries that key a scenario's ``channel_faults`` by the fault word.

``channel-faults-by-word`` regroups the entries; what it leaves,
``channel-faults-by-word-by-hand`` names. Trees holding a link or another git
repository are made here, because no checked-in example can hold them.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from osprey_facility.format_stamp import FACILITY_ENTRIES
from osprey_facility.ledger import load_entry_function, load_ledger, verify_examples
from osprey_facility_tests._entry_trees import apply_step, write_file

SCENARIO = "simulation/scenarios/faulted.yaml"

plan = load_entry_function(FACILITY_ENTRIES / "008-channel-faults-by-word" / "step.py", "plan")
remaining = load_entry_function(
    FACILITY_ENTRIES / "011-channel-faults-by-word-by-hand" / "check.py", "remaining"
)


def _regrouped(root: Path, text: str) -> str:
    """*text* as a scenario, after the step ran."""
    path = write_file(root, SCENARIO, text)
    apply_step(plan, root)
    return path.read_bytes().decode("utf-8")


@pytest.mark.parametrize(
    ("number", "slug", "kind"),
    [
        (8, "channel-faults-by-word", "automatic"),
        (11, "channel-faults-by-word-by-hand", "guided"),
    ],
)
def test_the_entry_examples_hold(number: int, slug: str, kind: str) -> None:
    entries, _problems = load_ledger(FACILITY_ENTRIES, "facility")
    [entry] = [e for e in entries if e.slug == slug]
    assert (entry.format, entry.kind) == (number, kind)
    assert verify_examples(entry) == []


@pytest.mark.parametrize("word", ["stuck", "frozen", "disconnected", "unreachable"])
def test_every_fault_word_is_known(tmp_path: Path, word: str) -> None:
    after = _regrouped(tmp_path, f"channel_faults: {{SR:X: {word}}}\n")
    assert after == f"channel_faults:\n  {word}:\n    - SR:X\n"
    assert remaining(tmp_path) == []


def test_words_and_addresses_keep_the_order_the_file_states(tmp_path: Path) -> None:
    after = _regrouped(
        tmp_path, "channel_faults:\n  Z: frozen\n  B: stuck\n  A: frozen\n  C: stuck\n"
    )
    faults = yaml.safe_load(after)["channel_faults"]
    assert list(faults.items()) == [("frozen", ["Z", "A"]), ("stuck", ["B", "C"])]


@pytest.mark.parametrize(
    ("before", "after"),
    [
        pytest.param(
            "a: 1\r\nchannel_faults:\r\n  X: stuck  # why\r\nb: 2\r\n",
            "a: 1\r\nchannel_faults:\r\n  stuck:\r\n    - X  # why\r\nb: 2\r\n",
            id="crlf",
        ),
        pytest.param(
            "\ufeffchannel_faults:\n  X: stuck",
            "\ufeffchannel_faults:\n  stuck:\n    - X",
            id="bom-no-final-newline",
        ),
        pytest.param(
            "channel_faults:\n    'X': \"stuck\"\n\n    Y : stuck\n\n# below\n",
            "channel_faults:\n    stuck:\n      - 'X'\n      - Y\n\n# below\n",
            id="quotes-blank-lines-and-indent",
        ),
        pytest.param(
            "channel_faults: {  # head\n"
            "  # over X\n  X: stuck,  # by X\n  Y: frozen, Z: stuck  # by Z\n"
            "  # under Z\n}  # tail\nb: 2\n",
            "channel_faults:  # head\n"
            "  stuck:\n    # over X\n    - X  # by X\n    - Z  # by Z\n"
            "  frozen:\n    - Y\n  # under Z\n  # tail\nb: 2\n",
            id="flow-over-several-lines",
        ),
        pytest.param(
            "channel_faults:\n  # over Q\n  Q: odd  # by Q\n  X: stuck\n  # X2: stuck\nb: 2\n",
            "channel_faults:\n  # over Q\n  Q: odd  # by Q\n  stuck:\n    - X\n"
            "  # X2: stuck\nb: 2\n",
            id="unknown-word-keeps-its-comments",
        ),
        pytest.param(
            "note: 'channel_faults: {X: stuck}'\nchannel_faults: {X: stuck}\n",
            "note: 'channel_faults: {X: stuck}'\nchannel_faults:\n  stuck:\n    - X\n",
            id="only-the-block-itself",
        ),
    ],
)
def test_the_block_is_written_out_and_the_rest_kept(
    tmp_path: Path, before: str, after: str
) -> None:
    assert _regrouped(tmp_path, before) == after


@pytest.mark.parametrize(
    ("text", "named"),
    [
        pytest.param("channel_faults: {X: odd}\n", ["`X: odd`"], id="unknown-word"),
        pytest.param("channel_faults:\n  X:\n", ["`X: `"], id="no-word"),
        pytest.param("channel_faults: {1: stuck}\n", ["`1: stuck`"], id="key-not-a-string"),
        pytest.param("channel_faults: {frozen: [Y], X: stuck}\n", ["`X: stuck`"], id="both-forms"),
        pytest.param(
            "channel_faults: {X: stuck, X: frozen}\n",
            ["`X: stuck`", "`X: frozen`"],
            id="address-twice",
        ),
        pytest.param(
            "channel_faults: {X: &w stuck, Y: *w}\n", ["`X: stuck`", "`Y: stuck`"], id="alias"
        ),
        pytest.param("channel_faults: &f {X: stuck}\n", ["`X: stuck`"], id="anchored-block"),
        pytest.param("channel_faults: {!!str X: stuck}\n", ["`X: stuck`"], id="tag"),
        pytest.param("channel_faults:\n  ? X\n  : stuck\n", ["`X: stuck`"], id="explicit-key"),
        pytest.param("channel_faults:\n  X:\n    stuck\n", ["`X: stuck`"], id="word-on-next-line"),
        pytest.param("{channel_faults: {X: stuck}}\n", ["`X: stuck`"], id="flow-document"),
        pytest.param(
            "base: &b {X: stuck}\nchannel_faults: {<<: *b, Y: frozen}\n",
            ["`X: stuck`", "`Y: frozen`"],
            id="merged-in",
        ),
    ],
)
def test_what_the_step_leaves_is_named(tmp_path: Path, text: str, named: list[str]) -> None:
    assert _regrouped(tmp_path, text) == text
    left = remaining(tmp_path)
    assert len(left) == len(named)
    for sentence, entry in zip(left, named, strict=True):
        assert sentence.startswith(f"`{SCENARIO}` line ")
        assert entry in sentence


@pytest.mark.parametrize(
    "text",
    [
        "",
        "summary: none\n",
        "channel_faults:\n",
        "channel_faults: {}\n",
        "channel_faults: [X]\n",
        "channel_faults: {stuck: X}\n",
        "channel_faults: {stuck: [X], frozen: [{place: SR}]}\n",
        "- channel_faults\n",
        "- {channel_faults: {stuck: [X]}}\n",
        "channel_faults: {stuck: [X], frozen: [{place: SR}]\n",
        "# channel_faults: {X: stuck}\nerrors: {'SR:X': {dx: 1}\n",
    ],
)
def test_a_file_without_an_address_keyed_entry_has_no_work(tmp_path: Path, text: str) -> None:
    write_file(tmp_path, SCENARIO, text)
    assert plan(tmp_path) == {}
    assert remaining(tmp_path) == []


@pytest.mark.parametrize(
    "text",
    [
        "channel_faults: {X: stuck\n",
        "channel_faults:\n  stuck: [Y]\n  'X': frozen\nx: [\n",
        "channel_faults:\n  SR:X: jammed\nx: [\n",
        "- channel_faults: {X: stuck}\n",
    ],
)
def test_a_scenario_that_cannot_be_read_is_named_when_it_seems_to_key_a_fault_by_address(
    tmp_path: Path, text: str
) -> None:
    write_file(tmp_path, SCENARIO, text)
    assert plan(tmp_path) == {}
    [left] = remaining(tmp_path)
    assert left.startswith(f"`{SCENARIO}` cannot be read and seems to state a channel")


@pytest.mark.parametrize("value", ["{x: stuck}", "[stuck]"])
def test_a_word_in_a_wrong_shape_is_named(tmp_path: Path, value: str) -> None:
    text = f"channel_faults: {{stuck: [Y], X: {value}}}\n"
    assert _regrouped(tmp_path, text) == text
    [left] = remaining(tmp_path)
    assert left.startswith(f"`{SCENARIO}` line 1: `X` under `channel_faults` is no fault word")


def test_a_tree_without_scenarios_has_no_work(tmp_path: Path) -> None:
    assert plan(tmp_path) == {}
    assert remaining(tmp_path) == []


@pytest.mark.parametrize("held", ["file-link", "directory-link", "another-repository"])
def test_a_file_that_is_not_this_repositorys_is_named_not_rewritten(
    tmp_path: Path, held: str
) -> None:
    text = "channel_faults: {SR:X: stuck}\n"
    root = tmp_path / "facility"
    scenarios = root / "simulation" / "scenarios"
    if held == "another-repository":
        target = write_file(root, SCENARIO, text)
        (scenarios / ".git").mkdir()
    else:
        target = write_file(tmp_path, "elsewhere/faulted.yaml", text)
        if held == "directory-link":
            scenarios.parent.mkdir(parents=True)
            scenarios.symlink_to(target.parent)
        else:
            scenarios.mkdir(parents=True)
            (scenarios / target.name).symlink_to(target)

    assert plan(root) == {}
    assert target.read_text() == text
    [left] = remaining(root)
    assert left == (
        f"`{SCENARIO}` line 1: `channel_faults` states `SR:X: stuck`; "
        "list the address under its word, `stuck: [SR:X]`"
    )


def test_a_block_the_scenario_merges_in_is_left_and_named(tmp_path: Path) -> None:
    write_file(tmp_path, SCENARIO, "<<: {channel_faults: {A:X: stuck}}\n")
    assert plan(tmp_path) == {}
    [sentence] = remaining(tmp_path)
    assert "states `A:X: stuck`" in sentence
    # What the scenario states itself is in force.
    write_file(
        tmp_path, SCENARIO, "<<: {channel_faults: {A:X: stuck}}\nchannel_faults: {stuck: [A:X]}\n"
    )
    assert remaining(tmp_path) == []
