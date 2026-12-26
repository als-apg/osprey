"""The retired-name check: only the ledger entries spell what an entry retired.

The checker is ``scripts/check_retired_names.py``. The seeded tests point its
``REPO_ROOT`` at a tree under ``tmp_path`` holding one planted module, and keep
the shipped ledgers as the source of the retired names. No shipped entry states
``warn_from``, so the tests of the spellings that wait for a date write a small
ledger of their own.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from tests._by_path import load_module

REPO_ROOT = Path(__file__).resolve().parents[2]
CHECKER_PATH = REPO_ROOT / "scripts" / "check_retired_names.py"


MODULE = "src/osprey/planted.py"


@pytest.fixture(scope="module")
def checker():
    return load_module("check_retired_names", CHECKER_PATH, register=True)


@pytest.fixture
def plant(checker, tmp_path, monkeypatch):
    """Write a module into an otherwise empty tree with empty allow-lists; return the errors."""
    monkeypatch.setattr(checker, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(checker, "ALLOWED_NAMES", {})
    monkeypatch.setattr(checker, "ALLOWED_REVALIDATE", {})

    def _plant(source: str, file: str = MODULE) -> list[str]:
        path = tmp_path / file
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(source, encoding="utf-8")
        return checker.check()

    return _plant


def test_the_shipped_code_holds(checker, capsys):
    assert checker.main(["check"]) == 0, capsys.readouterr().err


def test_a_seeded_table_fails(checker, plant, capsys):
    errors = plant(
        "_OLD_KEYS = {\n"
        '    "web.scaffold_gallery.write_enabled": None,\n'
        '    "config.services.live_standin": "config.services.standin",\n'
        "}\n"
    )
    assert [error.split(": ")[:2] for error in errors] == [
        [f"{MODULE}:2", "`web.scaffold_gallery.write_enabled` in `_OLD_KEYS`"],
        [f"{MODULE}:3", "`config.services.live_standin` in `_OLD_KEYS`"],
    ]
    assert checker.main(["check"]) == 1
    assert capsys.readouterr().err.splitlines() == errors


@pytest.mark.parametrize(
    ("source", "name"),
    [
        ('MOVES = [("data/facility/identity.yaml", "x")]', "data/facility/identity.yaml"),
        ('MOVES = {"data/facility": "facility"}', "data/facility"),
        ('def f(p):\n    raise E(f"move `{p}/measurement/noise.yaml`")', "measurement/noise.yaml"),
        ('def f():\n    raise E("`web.bar_items` is " "retired")', "web.bar_items"),
        ('def f(k):\n    return k == "web.ui_mode"', "web.ui_mode"),
        ('KEY = "pv_directory.display.anything"', "pv_directory.display"),
    ],
    ids=["file", "directory", "f-string", "message", "comparison", "below a retired key"],
)
def test_every_place_a_name_can_stand_is_read(plant, source, name):
    errors = plant(source)
    assert len(errors) == 1, errors
    assert f"`{name}`" in errors[0]


@pytest.mark.parametrize(
    "source",
    [
        '"""The key ``web.ui_mode`` is gone."""',
        'KEY = 1\n"""Replaces ``web.ui_mode``."""',
        'UNIT = display_path("osprey.service")',
        'KEYS = ("web.panels", "control_system.connector")',
        'PATHS = ("facility/identity.yaml", "simulation/models.yaml", "my-osprey.service")',
        'TEXT = "the data directory and its rules"',
    ],
    ids=["docstring", "attribute text", "lookup key", "live block", "current path", "plain words"],
)
def test_what_is_not_a_retired_name_holds(plant, source):
    assert plant(source) == []


def test_package_sources_are_read(plant):
    file = "packages/osprey-any/src/osprey_any/planted.py"
    assert plant('KEY = "web.ui_mode"', file)[0].startswith(f"{file}:1: ")


def test_the_revalidate_is_no_remedy(plant):
    errors = plant('def f():\n    raise E("old key; run `osprey init --revalidate`")')
    assert len(errors) == 1
    assert errors[0].startswith(f"{MODULE}:2: `init --revalidate` in `f`")
    assert "`osprey upgrade`" in errors[0]


def test_a_row_allows_its_names_in_its_symbol_only(checker, plant, monkeypatch):
    row = checker.Allowed("a reason", frozenset({"web.ui_mode"}))
    monkeypatch.setattr(checker, "ALLOWED_NAMES", {(MODULE, "A"): row})
    errors = plant('A = ("web.ui_mode", "web.bar_items")\nB = "web.ui_mode"\n')
    assert [error.split(": ")[1] for error in errors] == [
        "`web.bar_items` in `A`",
        "`web.ui_mode` in `B`",
    ]


def test_a_row_that_allows_nothing_fails(checker, plant, monkeypatch):
    row = checker.Allowed("a reason", frozenset({"web.ui_mode"}))
    monkeypatch.setattr(checker, "ALLOWED_NAMES", {(MODULE, "A"): row})
    monkeypatch.setattr(checker, "ALLOWED_REVALIDATE", {(MODULE, "B"): "a reason"})
    errors = plant("A = B = 1\n")
    assert len(errors) == 2, errors
    assert "does not spell `web.ui_mode`" in errors[1 if "revalidate" in errors[0] else 0]


def test_every_row_gives_a_reason(checker):
    assert all(row.reason and row.names for row in checker.ALLOWED_NAMES.values())
    assert all(checker.ALLOWED_REVALIDATE.values())


def test_a_key_kept_on_both_sides_of_one_example_is_still_retired(checker):
    keys, _files = checker.retired_names()
    assert "control_system.connector.epics." + "writes_enabled" in keys
    assert "control_system.connector" not in keys


# --- spellings that wait for a date -------------------------------------------------

AUTOMATIC = "deployment/002-rename"
GUIDED = "facility/002-by-hand"
OTHER = "src/osprey/other.py"
STEP = "def plan(root):\n    return {}\n"
CHECK = "def remaining(root):\n    return []\n"


@pytest.fixture
def ledger(checker, tmp_path, monkeypatch):
    """Two empty ledgers, and a function that writes one entry with a window into them."""
    folders = {row: tmp_path / "ledgers" / row for row in ("deployment", "facility")}
    monkeypatch.setattr(checker, "DEPLOYMENT_ENTRIES", folders["deployment"])
    monkeypatch.setattr(checker, "FACILITY_ENTRIES", folders["facility"])

    def _write(entry: str, before: str, after: str | None = None, window: bool = True) -> None:
        """An automatic entry when *after* is given, a guided one otherwise."""
        row, name = entry.split("/")
        texts = {
            "entry.yml": f"row: {row}\nformat: {int(name[:3])}\n"
            f"kind: {'guided' if after is None else 'automatic'}\n"
            + ("" if after is None else "title: A key goes\n")
            + ('warn_from: "2027.1"\n' if window else "")
            + 'refuse_from: "2027.3"\nfiles: ["profile.yml"]\nnote: A key goes.\n',
            "example/case/before/profile.yml": before,
        }
        if after is None:
            texts |= {
                "check.py": CHECK,
                "guide.md": "# Do it\n",
                "example/case/remaining.yml": "[]\n",
            }
        else:
            texts |= {"step.py": STEP, "example/case/after/profile.yml": after}
        for relative, text in texts.items():
            path = folders[row] / name / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
        _entries, errors = checker.load_ledger(folders[row], row)
        assert not [error for error in errors if name in error]

    return _write


@pytest.fixture
def allow(checker, monkeypatch):
    """Set one row of the allow-list: ``allow("A", ["a.b"], [entry])``."""

    def _allow(symbol: str, names: list[str], waits_for: tuple[str, ...] = (), file=MODULE):
        row = checker.Allowed("a reason", frozenset(names), frozenset(waits_for))
        rows = {**checker.ALLOWED_NAMES, (file, symbol): row}
        monkeypatch.setattr(checker, "ALLOWED_NAMES", rows)

    return _allow


def test_the_shipped_rows_wait_for_entries_that_exist(checker):
    assert all(entry.warn_from for _file, _symbol, entry in checker.waiting_rows())


def test_an_automatic_entry_with_a_window_is_identified_by_its_example(ledger, plant, allow):
    ledger(AUTOMATIC, "old:\n  key: 1\n", "new:\n  key: 1\n")
    assert plant("A = 1\n") == []
    allow("A", ["old.key"], [AUTOMATIC])
    assert plant('A = "old.key"\n') == []


def test_a_row_must_name_the_entry_whose_example_retires_its_name(ledger, plant, allow):
    ledger(AUTOMATIC, "old:\n  key: 1\n", "new:\n  key: 1\n")
    allow("A", ["old.key"])
    errors = plant('A = "old.key"\n')
    assert len(errors) == 1, errors
    assert errors[0].startswith(f"{MODULE}: `A` spells `old.key`")
    assert AUTOMATIC in errors[0]


def test_a_row_names_every_entry_its_names_wait_for(ledger, plant, allow):
    """A step and its guided remainder retire one key; the row waits for both."""
    ledger(AUTOMATIC, "old:\n  key: 1\n", "new:\n  key: 1\n")
    ledger("deployment/003-rest", "old:\n  key: 1\n")
    allow("A", ["old.key"], ["deployment/003-rest"])
    errors = plant('A = "old.key"\n')
    assert len(errors) == 1, errors
    assert AUTOMATIC in errors[0]
    allow("A", ["old.key"], [AUTOMATIC, "deployment/003-rest"])
    assert plant('A = "old.key"\n') == []


@pytest.mark.parametrize(
    ("before", "after"),
    [("old:\n  key: 1\n", None), ("old: 1\n", "new: 1\n")],
    ids=["guided", "a key of one word"],
)
def test_an_entry_with_a_window_and_no_spelling_fails(ledger, plant, allow, before, after):
    ledger(GUIDED, before, after)
    errors = plant("A = 1\n")
    assert len(errors) == 1, errors
    assert errors[0].startswith(f"{GUIDED}: ")
    assert "ALLOWED_NAMES" in errors[0]
    allow("A", ["old"], [GUIDED])
    assert plant('A = "old"\n') == []


def test_an_entry_without_a_window_needs_nothing(ledger, plant):
    ledger(GUIDED, "old: 1\n", window=False)
    assert plant('A = "old"\n') == []


@pytest.mark.parametrize("name", ["old.key", "data/old", "old/file.yaml"])
def test_the_name_of_a_waiting_row_is_searched_everywhere(ledger, plant, allow, name):
    ledger(GUIDED, "old: 1\n")
    allow("A", [name], [GUIDED])
    plant(f'A = B = 1\nC = "`{name}` is old"\n', OTHER)
    errors = plant(f'A = "{name}"\nB = "{name}"\n')
    assert [error.split(": ")[:2] for error in errors] == [
        [f"{OTHER}:2", f"`{name}` in `C`"],
        [f"{MODULE}:2", f"`{name}` in `B`"],
    ]


def test_a_single_word_is_searched_in_its_symbol_only(ledger, plant, allow):
    ledger(GUIDED, "old: 1\n")
    allow("A", ["old"], [GUIDED])
    plant('A = "old"\n', OTHER)
    assert plant('A = "old"\nB = "an old word"\n') == []
    errors = plant('A = "older"\nB = "old"\n')
    assert len(errors) == 1, errors
    assert "does not spell `old`" in errors[0]


@pytest.mark.parametrize("name", ["old", "old.key"])
def test_a_second_row_with_a_waiting_name_must_name_the_entry(ledger, plant, allow, name):
    ledger(GUIDED, "old: 1\n")
    allow("A", [name], [GUIDED])
    allow("B", [name])
    errors = plant(f'A = "{name}"\nB = "{name}"\n')
    assert len(errors) == 1, errors
    assert errors[0].startswith(f"{MODULE}: `B` spells `{name}`")
    assert GUIDED in errors[0]


def test_a_waiting_row_leaves_the_names_of_other_entries_alone(ledger, plant, allow):
    """One table may hold a name that waits beside one refused from the start."""
    ledger(AUTOMATIC, "gone:\n  key: 1\n", "new:\n  key: 1\n", window=False)
    ledger(GUIDED, "old: 1\n")
    allow("A", ["gone.key", "old.key"], [GUIDED])
    allow("B", ["gone.key"])
    assert plant('A = ("gone.key", "old.key")\nB = "gone.key"\n') == []


@pytest.mark.parametrize(
    ("waits_for", "says"),
    [("facility/002-typo", "no ledger holds"), (GUIDED, "states no `warn_from`")],
    ids=["no such entry", "no window"],
)
def test_a_row_that_waits_for_the_wrong_entry_fails(ledger, plant, allow, waits_for, says):
    ledger(GUIDED, "old: 1\n", window=False)
    allow("A", ["old.key"], [waits_for])
    errors = plant('A = "old.key"\n')
    assert len(errors) == 1, errors
    assert errors[0].startswith(f"{MODULE}: `A` waits for `{waits_for}`")
    assert says in errors[0]


@pytest.mark.usefixtures("plant")
def test_the_waiting_rows_come_with_their_entries(checker, ledger, allow):
    ledger(AUTOMATIC, "old:\n  key: 1\n", "new:\n  key: 1\n")
    ledger(GUIDED, "old: 1\n")
    allow("B", ["old.key"], [GUIDED, AUTOMATIC])
    allow("A", ["old"], [GUIDED])
    allow("C", ["other.key"])
    rows = [(f, s, f"{e.row}/{e.path.name}", e.refuse_from) for f, s, e in checker.waiting_rows()]
    assert rows == [
        (MODULE, "A", GUIDED, "2027.3"),
        (MODULE, "B", AUTOMATIC, "2027.3"),
        (MODULE, "B", GUIDED, "2027.3"),
    ]
    allow("A", ["old"], ["facility/002-typo"])
    with pytest.raises(LookupError, match="facility/002-typo"):
        checker.waiting_rows()


def test_check_subcommand_is_required(checker):
    with pytest.raises(SystemExit) as raised:
        checker.main([])
    assert raised.value.code == 2
