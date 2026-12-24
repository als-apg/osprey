"""The retired-name check: only the ledger entries spell what an entry retired.

The checker is ``scripts/check_retired_names.py``. The seeded tests point its
``REPO_ROOT`` at a tree under ``tmp_path`` holding one planted module, and keep
the shipped ledgers as the source of the retired names.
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


def test_check_subcommand_is_required(checker):
    with pytest.raises(SystemExit) as raised:
        checker.main([])
    assert raised.value.code == 2
