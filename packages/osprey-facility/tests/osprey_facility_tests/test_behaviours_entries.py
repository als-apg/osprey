"""The entries that bring the behaviours file and its keys to their current names.

``behaviours-file`` renames ``simulation/seeds.yaml`` and ``behaviours-keys``
renames ``nominal`` to ``start`` and ``nominal_file`` to ``start_file``; what
either leaves, its by-hand entry names.
Trees holding a link or another git repository are made here, because no
checked-in example can hold them.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from osprey_facility import source_tree
from osprey_facility.combine import CombineResult, combine
from osprey_facility.format_stamp import FACILITY_ENTRIES
from osprey_facility.ledger import (
    apply_plan,
    check_plan,
    load_entry_function,
    load_ledger,
    verify_examples,
)
from osprey_facility.sources import load_sources
from osprey_facility_tests._entry_trees import write_file

SEEDS = "simulation/seeds.yaml"
BEHAVIOURS = "simulation/behaviours.yaml"
CHANNELS = "records/channels.yaml"
LAYER = "imported/mml/channels.yaml"
FIXES = "provenance/fixes.yaml"

plan_file = load_entry_function(FACILITY_ENTRIES / "005-behaviours-file" / "step.py", "plan")
file_left = load_entry_function(
    FACILITY_ENTRIES / "006-behaviours-file-by-hand" / "check.py", "remaining"
)
plan_keys = load_entry_function(FACILITY_ENTRIES / "007-behaviours-keys" / "step.py", "plan")
keys_left = load_entry_function(
    FACILITY_ENTRIES / "010-behaviours-keys-by-hand" / "check.py", "remaining"
)


def _run(plan, root: Path) -> None:
    """Apply *plan* to *root* under the engine's rules; it then finds no more work."""
    apply_plan(check_plan(plan(root), root))
    assert plan(root) == {}


def _fix(address: str, op: str, *slots: str) -> str:
    """One entry of the fixes file, with *slots* a line each."""
    lines = [f"- op: {op}", "kind: channel", f"id: {address}", *slots, "why: Measured."]
    return "\n  ".join(lines) + "\n"


def _set(address: str, now: str, was: str) -> str:
    """A fix setting *address*'s behaviour to *now*, where the layers state *was*."""
    return _fix(address, "set", f"fields: {{simulation: {now}}}", f"was: {{simulation: {{{was}}}}}")


def _combined(root: Path) -> CombineResult:
    loaded = load_sources(root)
    assert loaded.errors == []
    return combine(loaded.sources)


def _renamed(root: Path, text: str, rel: str = BEHAVIOURS) -> str:
    path = write_file(root, rel, text)
    _run(plan_keys, root)
    return path.read_bytes().decode("utf-8")


@pytest.mark.parametrize(
    ("number", "slug", "kind"),
    [
        (5, "behaviours-file", "automatic"),
        (6, "behaviours-file-by-hand", "guided"),
        (7, "behaviours-keys", "automatic"),
        (10, "behaviours-keys-by-hand", "guided"),
    ],
)
def test_the_entry_examples_hold(number: int, slug: str, kind: str) -> None:
    entries, _problems = load_ledger(FACILITY_ENTRIES, "facility")
    [entry] = [e for e in entries if e.slug == slug]
    assert (entry.format, entry.kind) == (number, kind)
    assert verify_examples(entry) == []


def test_the_upgraded_tree_reads_as_each_channels_behaviour(tmp_path: Path) -> None:
    write_file(tmp_path, SEEDS, "SR:X:\n  nominal: 1.5\n")

    _run(plan_file, tmp_path)
    _run(plan_keys, tmp_path)

    assert source_tree.path("behaviours") == BEHAVIOURS
    loaded = load_sources(tmp_path)
    assert loaded.errors == []
    assert loaded.sources.seeds == {"SR:X": {"start": 1.5}}
    assert file_left(tmp_path) == keys_left(tmp_path) == []


# -- the file -------------------------------------------------------------------


def test_the_file_moves_with_its_bytes(tmp_path: Path) -> None:
    text = "# mine\r\nSR:X: {nominal: 1.0}"
    write_file(tmp_path, SEEDS, text)

    assert plan_file(tmp_path) == {BEHAVIOURS: SEEDS}
    _run(plan_file, tmp_path)

    assert (tmp_path / BEHAVIOURS).read_bytes() == text.encode()
    assert not (tmp_path / SEEDS).exists()


def test_a_link_at_the_old_path_moves_as_the_link(tmp_path: Path) -> None:
    shared = write_file(tmp_path, "shared.yaml", "SR:X: {start: 1.0}\n")
    (tmp_path / "simulation").mkdir()
    (tmp_path / SEEDS).symlink_to("../shared.yaml")

    _run(plan_file, tmp_path)

    assert (tmp_path / BEHAVIOURS).is_symlink()
    assert (tmp_path / BEHAVIOURS).read_bytes() == shared.read_bytes()


def test_a_file_at_both_paths_is_left_and_named(tmp_path: Path) -> None:
    write_file(tmp_path, SEEDS, "SR:X: {nominal: 1.0}\n")
    write_file(tmp_path, BEHAVIOURS, "SR:X: {start: 1.0}\n")

    assert plan_file(tmp_path) == {}
    [left] = file_left(tmp_path)
    assert SEEDS in left and BEHAVIOURS in left and "both exist" in left


@pytest.mark.parametrize("held", ["another-repository", "link", "directory"])
def test_a_file_the_step_cannot_move_is_left_and_named(tmp_path: Path, held: str) -> None:
    root = tmp_path / "facility"
    root.mkdir()
    if held == "link":
        write_file(tmp_path, "elsewhere/seeds.yaml", "SR:X: {nominal: 1.0}\n")
        (root / "simulation").symlink_to(tmp_path / "elsewhere")
    elif held == "directory":
        write_file(root, f"{SEEDS}/a.yaml", "SR:X: {nominal: 1.0}\n")
    else:
        write_file(root, SEEDS, "SR:X: {nominal: 1.0}\n")
        write_file(root, "simulation/.git", "gitdir: elsewhere\n")

    assert plan_file(root) == {}
    [left] = file_left(root)
    assert SEEDS in left and BEHAVIOURS in left


# -- the keys -------------------------------------------------------------------


def test_only_a_behaviours_own_key_is_renamed(tmp_path: Path) -> None:
    """An address, a value, a comment or a nested key that holds the word is left alone."""
    before = (
        "SR:X:\n  nominal: 1.0  # nominal: 1\n"
        "SR:Y: {nominal: 2.0, noise: {nominal: 0.1}}\n"
        "SR:nominal:Z:\n  start: 'a, nominal: b'\n"
        "nominal:\n  start: 3.0\n"
    )
    assert _renamed(tmp_path, before) == (
        "SR:X:\n  start: 1.0  # nominal: 1\n"
        "SR:Y: {start: 2.0, noise: {nominal: 0.1}}\n"
        "SR:nominal:Z:\n  start: 'a, nominal: b'\n"
        "nominal:\n  start: 3.0\n"
    )
    assert keys_left(tmp_path) == []


def test_a_channel_records_simulation_is_renamed_and_nothing_else_in_it(tmp_path: Path) -> None:
    before = (
        "- id: SR:V\n  nominal: other\n  simulation:\n    nominal: 4.0\n"
        "- {id: SR:U, simulation: {nominal: 5.0}}\n- id: SR:T\n"
    )
    assert _renamed(tmp_path, before, CHANNELS) == (
        "- id: SR:V\n  nominal: other\n  simulation:\n    start: 4.0\n"
        "- {id: SR:U, simulation: {start: 5.0}}\n- id: SR:T\n"
    )
    assert keys_left(tmp_path) == []


@pytest.mark.parametrize(
    ("before", "after"),
    [
        pytest.param("A: {nominal: 1}\r\nB: {}\r\n", "A: {start: 1}\r\nB: {}\r\n", id="crlf"),
        pytest.param("\ufeffA:\n  nominal: 1", "\ufeffA:\n  start: 1", id="bom-no-final-newline"),
        pytest.param("A: {'nominal': 1}\n", "A: {'start': 1}\n", id="single-quotes"),
        pytest.param('A: {"nominal":1}\n', 'A: {"start":1}\n', id="double-quotes"),
        pytest.param("A:\n  nominal : 1\n", "A:\n  start : 1\n", id="space-before-the-colon"),
        pytest.param("A:\n  nominal:\n  - 1\n", "A:\n  start:\n  - 1\n", id="waveform"),
        pytest.param(
            "Ä: &a {nominal: 1}\nB: *a\n", "Ä: &a {start: 1}\nB: *a\n", id="aliased-behaviour"
        ),
        pytest.param(
            "A:\n  nominal_file: v/nominal_file.csv  # nominal\n",
            "A:\n  start_file: v/nominal_file.csv  # nominal\n",
            id="file",
        ),
        pytest.param("A: {'nominal_file': a}\n", "A: {'start_file': a}\n", id="quoted-file"),
        pytest.param(
            "A: {nominal_file: a}\nB: {nominal: 1}\n",
            "A: {start_file: a}\nB: {start: 1}\n",
            id="a-file-and-a-value",
        ),
    ],
)
def test_the_key_is_renamed_in_place(tmp_path: Path, before: str, after: str) -> None:
    assert _renamed(tmp_path, before) == after
    assert keys_left(tmp_path) == []


@pytest.mark.parametrize(
    ("text", "says"),
    [
        pytest.param("A: {nominal: 1, start: 2}\n", ["`nominal` and `start`; "], id="both-keys"),
        pytest.param(
            "A: {nominal: 1, nominal: 2}\n", ["key to `start`", "key to `start`"], id="twice"
        ),
        pytest.param("A: {&k nominal: 1}\n", ["key to `start`"], id="anchored-key"),
        pytest.param(
            "A: {&k nominal_file: a}\n",
            ["`nominal_file`; rename the key to `start_file`"],
            id="file",
        ),
        pytest.param("A: {<<: {nominal: 1}}\n", ["key to `start`"], id="merged-in"),
        pytest.param(
            "A: {<<: [{nominal: 1}], start: 2}\n", ["`start` and `nominal`; "], id="merged-in-both"
        ),
        pytest.param(
            "A: {<<: {start_file: a}, nominal: 1}\n",
            ["`nominal` and `start_file`; "],
            id="another-one-merged-in",
        ),
        pytest.param(
            "A: {nominal: 1, nominal_file: a}\n",
            ["`nominal` and `nominal_file`; keep one, as `start` or `start_file`"],
            id="value-and-file",
        ),
        pytest.param(
            "A: {nominal_file: a, start: 2}\n", ["`nominal_file` and `start`; "], id="old-file"
        ),
        pytest.param(
            "A: {nominal: 1, start_file: a}\n", ["`nominal` and `start_file`; "], id="new-file"
        ),
        pytest.param(
            "A: {nominal: 1, nominal_file: a, start: 2}\n",
            ["`nominal`, `nominal_file` and `start`; "],
            id="three",
        ),
        pytest.param(
            "A: {start: 1, start_file: a}\n", ["`start` and `start_file`; "], id="both-new"
        ),
    ],
)
def test_a_key_the_step_leaves_is_named(tmp_path: Path, text: str, says: list[str]) -> None:
    assert _renamed(tmp_path, text) == text
    left = keys_left(tmp_path)
    assert len(left) == len(says)
    for sentence, word in zip(left, says, strict=True):
        assert sentence.startswith(f"`{BEHAVIOURS}` line 1: `A` states")
        assert word in sentence


@pytest.mark.parametrize("rel", [BEHAVIOURS, CHANNELS, LAYER, FIXES])
@pytest.mark.parametrize("held", ["file-link", "directory-link", "another-repository"])
def test_a_file_that_is_not_this_repositorys_is_named_not_rewritten(
    tmp_path: Path, rel: str, held: str
) -> None:
    record = "- {id: SR:X, simulation: {nominal: 1.0}}\n"
    text = {
        BEHAVIOURS: "SR:X: {nominal: 1.0}\n",
        FIXES: "fixes:\n" + _fix("SR:X", "add", "record: {simulation: {nominal: 1.0}}"),
    }.get(rel, record)
    root = tmp_path / "facility"
    folder, name = rel.rsplit("/", 1)
    (root / folder).parent.mkdir(parents=True)
    if held == "another-repository":
        target = write_file(root, rel, text)
        (root / folder / ".git").mkdir()
    else:
        target = write_file(tmp_path, f"elsewhere/{name}", text)
        if held == "directory-link":
            (root / folder).symlink_to(target.parent)
        else:
            (root / folder).mkdir()
            (root / rel).symlink_to(target)

    assert plan_keys(root) == {}
    assert target.read_text(encoding="utf-8") == text
    [left] = keys_left(root)
    line = text[: text.index("nominal")].count("\n") + 1
    assert left.startswith(f"`{rel}` line {line}: ")
    assert "`SR:X` states `nominal`" in left


@pytest.mark.parametrize("text", ["", "# nominal\n", "nominal: 1\n", "- 'nominal: 1'\n"])
def test_a_file_without_an_old_key_is_left_alone(tmp_path: Path, text: str) -> None:
    assert _renamed(tmp_path, text) == text
    assert keys_left(tmp_path) == []


@pytest.mark.parametrize("key", ["nominal", "nominal_file"])
@pytest.mark.parametrize(
    ("rel", "text", "says"),
    [
        pytest.param(BEHAVIOURS, "A: [K: 1\n", "is no valid YAML", id="open-list"),
        pytest.param(BEHAVIOURS, "A: {K: }}\n", "is no valid YAML", id="stray-brace"),
        pytest.param(FIXES, "fixes: [K: 1\n", "is no valid YAML", id="fixes"),
        pytest.param(BEHAVIOURS, "- K: 1\n", "is no mapping", id="list-of-behaviours"),
        pytest.param(LAYER, "A: {simulation: {K: 1}}\n", "is no list", id="mapping-of-records"),
        pytest.param(FIXES, "- {fields: {K: 1}}\n", "is no mapping", id="list-of-fixes"),
        pytest.param(BEHAVIOURS, "A: [K: 1]\n", "`A` states no mapping", id="behaviour"),
        pytest.param(
            CHANNELS, "- {id: A, simulation: [K: 1]}\n", "`A` states no mapping", id="simulation"
        ),
    ],
)
def test_a_file_that_holds_an_old_key_out_of_reach_is_named(
    tmp_path: Path, key: str, rel: str, text: str, says: str
) -> None:
    text = text.replace("K", key)
    assert _renamed(tmp_path, text, rel) == text
    [left] = keys_left(tmp_path)
    assert left.startswith(f"`{rel}`") and says in left and f"`{key}`" in left


def test_a_file_that_is_no_text_is_named_when_it_holds_an_old_key(tmp_path: Path) -> None:
    (tmp_path / "simulation").mkdir()
    (tmp_path / BEHAVIOURS).write_bytes(b"A: {start: \xff}\n")
    assert keys_left(tmp_path) == []
    (tmp_path / BEHAVIOURS).write_bytes(b"A: {nominal: \xff}\n")
    [left] = keys_left(tmp_path)
    assert left.startswith(f"`{BEHAVIOURS}` is no valid YAML")


def test_one_file_that_does_not_parse_does_not_keep_the_other(tmp_path: Path) -> None:
    (tmp_path / "simulation").mkdir()
    (tmp_path / BEHAVIOURS).write_bytes(b"A: {nominal: \xff}\n")
    write_file(tmp_path, CHANNELS, "- {id: A, simulation: {nominal: 1}}\n")

    assert plan_keys(tmp_path) == {CHANNELS: b"- {id: A, simulation: {start: 1}}\n"}


# -- imported layers and fixes ----------------------------------------------------


def test_an_imported_layers_records_are_renamed_as_the_authored_ones_are(tmp_path: Path) -> None:
    before = "- id: SR:V\n  simulation: {nominal: 4.0}  # from the export\n- id: SR:W\n"
    other = write_file(
        tmp_path, "imported/csv/channels.yaml", "- {id: A, simulation: {nominal: 1}}\n"
    )

    assert _renamed(tmp_path, before, LAYER) == before.replace("nominal", "start")
    assert other.read_text(encoding="utf-8") == "- {id: A, simulation: {start: 1}}\n"
    assert keys_left(tmp_path) == []


def test_a_tree_with_a_fix_on_a_layer_still_combines(tmp_path: Path) -> None:
    """Every layer a fix's ``was`` names changes with it, the authored files included."""
    write_file(tmp_path, "records/devices.yaml", "- {id: Q1, class: Quad}\n")
    stated = "- id: {}\n  role: readback\n  on: {{device: Q1}}\n  simulation: {{nominal: {}}}\n"
    write_file(tmp_path, LAYER, stated.format("SR:A", 1.0) + stated.format("SR:B", 4.0))
    write_file(tmp_path, "imported/csv/channels.yaml", "- {id: SR:A, simulation: {nominal: 2.0}}\n")
    write_file(tmp_path, BEHAVIOURS, "SR:B: {nominal: 5.0}\n")
    fixes = write_file(
        tmp_path,
        FIXES,
        "# Why each differs.\nfixes:\n"
        + _set("SR:A", "{nominal: 3.0}", "csv: {nominal: 2.0}, mml: {nominal: 1.0}")
        + _set("SR:B", "{nominal: 6.0}", "authored: {nominal: 5.0}, mml: {nominal: 4.0}")
        + _fix(
            "SR:C", "add", "record: {role: readback, on: {device: Q1}, simulation: {nominal: 7}}"
        ),
    )
    text = fixes.read_text(encoding="utf-8")

    _run(plan_keys, tmp_path)

    assert fixes.read_text(encoding="utf-8") == text.replace("nominal", "start")
    assert keys_left(tmp_path) == []
    result = _combined(tmp_path)
    assert [error.format_message() for error in result.errors] == []
    starts = {row["id"]: row["simulation"]["start"] for row in result.document["channels"]}
    assert starts == {"SR:A": 3.0, "SR:B": 6.0, "SR:C": 7}


_BOTH = "{nominal: 1.0, start: 2.0}"
_ONE = "{nominal: 1.0}"


@pytest.mark.parametrize(
    ("layer", "now", "was"),
    [
        pytest.param(_BOTH, _ONE, _BOTH, id="the-layer"),
        pytest.param(_ONE, _BOTH, _ONE, id="the-fixes-fields"),
        pytest.param(_ONE, _ONE, "{&k nominal: 1.0}", id="what-the-fix-replaces"),
    ],
)
def test_a_layer_and_the_fix_on_it_change_together_or_not_at_all(
    tmp_path: Path, layer: str, now: str, was: str
) -> None:
    """One key only a person can settle keeps its channel; the channels beside it change."""
    held = f"- {{id: SR:A, simulation: {layer}}}\n"
    held_fix = _set("SR:A", now, f"mml: {was}")
    free = "- {id: SR:B, simulation: {nominal: 9.0}}\n"
    free_fix = _set("SR:B", "{nominal: 8.0}", "mml: {nominal: 9.0}")
    layer_file = write_file(tmp_path, LAYER, held + free)
    fixes = write_file(tmp_path, FIXES, "fixes:\n" + held_fix + free_fix)
    behaviours = write_file(tmp_path, BEHAVIOURS, "SR:A: {nominal: 1.0}\nSR:C: {nominal: 1.0}\n")

    _run(plan_keys, tmp_path)

    assert layer_file.read_text() == held + free.replace("nominal", "start")
    assert fixes.read_text() == "fixes:\n" + held_fix + free_fix.replace("nominal", "start")
    assert behaviours.read_text() == "SR:A: {nominal: 1.0}\nSR:C: {start: 1.0}\n"
    left = keys_left(tmp_path)
    assert [sentence.partition(":")[0] for sentence in left] == [
        f"`{BEHAVIOURS}` line 1",
        f"`{LAYER}` line 1",
        f"`{FIXES}` line 5",
        f"`{FIXES}` line 6",
    ]
    assert "`fields.simulation` of the fix on `SR:A` states" in left[2]
    assert "`was.simulation.mml` of the fix on `SR:A` states" in left[3]


def test_a_fix_on_a_layer_in_another_repository_is_left_with_it(tmp_path: Path) -> None:
    text = "- {id: SR:A, simulation: {nominal: 1.0}}\n"
    write_file(tmp_path, LAYER, text)
    write_file(tmp_path, "imported/mml/.git", "gitdir: elsewhere\n")
    write_file(tmp_path, FIXES, "fixes:\n" + _set("SR:A", _ONE, f"mml: {_ONE}"))

    assert plan_keys(tmp_path) == {}
    assert len(keys_left(tmp_path)) == 3


def test_a_layer_someone_already_renamed_lets_its_fix_follow(tmp_path: Path) -> None:
    write_file(tmp_path, LAYER, "- {id: SR:A, simulation: {start: 1.0}}\n")
    before = "fixes:\n" + _set("SR:A", _ONE, f"mml: {_ONE}")

    assert _renamed(tmp_path, before, FIXES) == before.replace("nominal", "start")
    assert keys_left(tmp_path) == []


@pytest.mark.parametrize("shared", ["*a", "{<<: *a, clamp: [0, 2]}", "{<<: *a, nominal: 3}"])
def test_a_behaviour_two_channels_share_is_held_with_either(tmp_path: Path, shared: str) -> None:
    """A held channel's key stays, so another channel's fix that relies on it stays too."""
    layer = (
        "- {id: SR:A, simulation: &a {nominal: 1.0}}\n"
        f"- {{id: SR:B, simulation: {shared}}}\n"
        "- &c {id: SR:C, simulation: *a}\n- {<<: *c, id: SR:D}\n"
    )
    write_file(tmp_path, LAYER, layer)
    write_file(
        tmp_path,
        FIXES,
        "fixes:\n"
        + _set("SR:D", _ONE, f"mml: {_ONE}")
        + _set("SR:B", _BOTH, f"mml: {_ONE}")
        + _set("SR:C", _ONE, f"mml: {_ONE}"),
    )

    assert plan_keys(tmp_path) == {}


@pytest.mark.parametrize("broken", [LAYER, FIXES])
def test_a_file_that_does_not_parse_holds_what_depends_on_it(tmp_path: Path, broken: str) -> None:
    """Whether a fix still repeats its layer cannot be known, so neither changes."""
    write_file(tmp_path, BEHAVIOURS, "SR:B: {nominal: 1.0}\n")
    write_file(tmp_path, LAYER, "- {id: SR:A, simulation: {nominal: 1.0}}\n")
    write_file(tmp_path, FIXES, "fixes:\n" + _set("SR:A", _ONE, f"mml: {_ONE}"))
    path = tmp_path / broken
    path.write_text(path.read_text() + "]\n")

    assert set(plan_keys(tmp_path)) == {BEHAVIOURS}


@pytest.mark.parametrize("gone", [LAYER, "imported/mml", "imported", FIXES, "provenance"])
def test_a_link_that_leads_nowhere_holds_what_depends_on_it(tmp_path: Path, gone: str) -> None:
    write_file(tmp_path, BEHAVIOURS, "SR:B: {nominal: 1.0}\n")
    write_file(tmp_path, LAYER, "- {id: SR:A, simulation: {nominal: 1.0}}\n")
    write_file(tmp_path, FIXES, "fixes:\n" + _set("SR:A", _ONE, f"mml: {_ONE}"))
    (tmp_path / gone).rename(tmp_path / "away")
    (tmp_path / gone).symlink_to("nowhere")

    _run(plan_keys, tmp_path)

    assert (tmp_path / BEHAVIOURS).read_text() == "SR:B: {start: 1.0}\n"
    kept = LAYER if gone in (FIXES, "provenance") else FIXES
    assert "nominal" in (tmp_path / kept).read_text()
    rel = {
        "imported/mml": LAYER,
        "imported": "imported/*/channels.yaml",
        "provenance": FIXES,
    }.get(gone, gone)
    left = keys_left(tmp_path)
    assert left[0].startswith(f"`{kept}` line ")
    assert left[-1].startswith(f"`{rel}` cannot be read")


def test_a_link_that_leads_nowhere_is_not_named_when_nothing_is_left(tmp_path: Path) -> None:
    write_file(tmp_path, BEHAVIOURS, "SR:B: {start: 1.0}\n")
    (tmp_path / "provenance").symlink_to("nowhere")
    assert keys_left(tmp_path) == []


def test_a_tree_whose_start_value_is_a_file_still_combines(tmp_path: Path) -> None:
    """The key changes in every layer, in a fix's ``fields``, ``was`` and ``record``."""
    write_file(tmp_path, "records/devices.yaml", "- {id: Q1, class: Quad}\n")
    stated = "- {id: SR:A, role: readback, on: {device: Q1}, simulation: {nominal_file: a.csv}}\n"
    layer = write_file(tmp_path, LAYER, stated)
    behaviours = write_file(tmp_path, BEHAVIOURS, "SR:A: {nominal_file: b.csv}\n")
    fixes = write_file(
        tmp_path,
        FIXES,
        "fixes:\n"
        + _set(
            "SR:A", "{nominal: 3.0}", "authored: {nominal_file: b.csv}, mml: {nominal_file: a.csv}"
        )
        + _fix(
            "SR:C",
            "add",
            "record: {role: readback, on: {device: Q1}, simulation: {nominal_file: c.csv}}",
        ),
    )

    _run(plan_keys, tmp_path)

    for path in (layer, behaviours, fixes):
        assert "nominal" not in path.read_text(encoding="utf-8")
    assert keys_left(tmp_path) == []
    result = _combined(tmp_path)
    assert [error.format_message() for error in result.errors] == []
    stated_by = {row["id"]: row["simulation"] for row in result.document["channels"]}
    assert stated_by == {"SR:A": {"start": 3.0}, "SR:C": {"start_file": "c.csv"}}


def test_a_channel_with_a_value_and_a_file_is_kept_with_its_fix(tmp_path: Path) -> None:
    both = "{nominal: 1.0, nominal_file: a.csv}"
    write_file(tmp_path, LAYER, f"- {{id: SR:A, simulation: {both}}}\n")
    write_file(tmp_path, FIXES, "fixes:\n" + _set("SR:A", "{nominal_file: b.csv}", f"mml: {both}"))

    assert plan_keys(tmp_path) == {}
    says = [sentence.partition(" states ")[2] for sentence in keys_left(tmp_path)]
    assert says == [
        "`nominal` and `nominal_file`; keep one, as `start` or `start_file`",
        "`nominal_file`; rename the key to `start_file`",
        "`nominal` and `nominal_file`; make it repeat what the layer `mml` states after your change",
    ]


@pytest.mark.parametrize(
    ("rel", "text"),
    [
        (LAYER, "- [{id: SR:A, simulation: {nominal: 1}}]\n"),
        (
            FIXES,
            "fixes: {x: [{op: set, kind: channel, id: A, fields: {simulation: {nominal: 1}}}]}\n",
        ),
        (FIXES, "fixes: [{op: set, kind: [channel], id: A, fields: {simulation: {nominal: 1}}}]\n"),
    ],
)
def test_a_key_in_a_record_of_the_wrong_shape_is_named(tmp_path: Path, rel: str, text: str) -> None:
    assert _renamed(tmp_path, text, rel) == text
    [left] = keys_left(tmp_path)
    assert left.startswith(f"`{rel}` line 1 states `nominal` where no behaviour is read")


@pytest.mark.parametrize("was", ["[]", "{simulation: []}", "{simulation: {mml: []}}"])
def test_a_fix_whose_was_cannot_be_read_stays_with_its_layer(tmp_path: Path, was: str) -> None:
    write_file(tmp_path, LAYER, "- {id: SR:A, simulation: {nominal: 1}}\n")
    fix = (
        f"{{op: set, kind: channel, id: SR:A, fields: {{simulation: {{nominal: 2}}}}, was: {was}}}"
    )
    write_file(tmp_path, FIXES, f"fixes: [{fix}]\n")
    assert plan_keys(tmp_path) == {}
    assert len(keys_left(tmp_path)) == 2


def test_a_fix_on_another_kind_or_field_is_left_alone(tmp_path: Path) -> None:
    text = (
        "fixes:\n"
        "- {op: set, kind: device, id: Q1, fields: {simulation: {nominal: 1}}, why: x}\n"
        "- {op: set, kind: channel, id: A, fields: {attributes: {nominal: 1}}, why: 'nominal: 1'}\n"
        "- [nominal: 1]\n- nominal: 1\n"
    )
    assert _renamed(tmp_path, text, FIXES) == text
    assert keys_left(tmp_path) == []
