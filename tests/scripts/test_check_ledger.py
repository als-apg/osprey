"""The ledger checker: both entry directories meet the entry format, every error is reported.

The checker is ``scripts/check_ledger.py``. It finds the facility ledger by
``FACILITY_ENTRIES`` and the deployment ledger by ``DEPLOYMENT_ENTRIES``; the
tests point those names at fixture directories under ``tmp_path``.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
CHECKER_PATH = REPO_ROOT / "scripts" / "check_ledger.py"


def _load_checker():
    spec = importlib.util.spec_from_file_location("check_ledger", CHECKER_PATH)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


checker = _load_checker()


def _notice(directory: Path, row: str, number: int, slug: str = "change") -> Path:
    folder = directory / f"{number:03d}-{slug}"
    folder.mkdir(parents=True)
    (folder / "entry.yml").write_text(
        f'row: {row}\nformat: {number}\nkind: notice\ntitle: A change\nrefuse_from: "2026.12"\n'
        "note: The behaviour changed.\n",
        encoding="utf-8",
    )
    return folder


RENAME_STEP = (
    "def plan(root):\n"
    "    text = (root / 'profile.yml').read_text()\n"
    "    if not text.startswith('ring:'):\n"
    "        return {}\n"
    "    return {'profile.yml': text.replace('ring:', 'machine:').encode()}\n"
)


def _automatic(directory: Path, row: str, number: int, step: str, after: str) -> Path:
    folder = directory / f"{number:03d}-rename"
    folder.mkdir(parents=True)
    (folder / "entry.yml").write_text(
        f'row: {row}\nformat: {number}\nkind: automatic\ntitle: A key is renamed\nrefuse_from: "2026.12"\n'
        'files: ["profile.yml"]\nnote: The key is renamed.\n',
        encoding="utf-8",
    )
    (folder / "step.py").write_text(step, encoding="utf-8")
    for side, text in (("before", "ring: SR\n"), ("after", after)):
        (folder / "example" / side).mkdir(parents=True)
        (folder / "example" / side / "profile.yml").write_text(text, encoding="utf-8")
    return folder


@pytest.fixture
def ledgers(tmp_path, monkeypatch):
    facility = tmp_path / "facility"
    deployment = tmp_path / "deployment"
    monkeypatch.setattr(checker, "FACILITY_ENTRIES", facility)
    monkeypatch.setattr(checker, "DEPLOYMENT_ENTRIES", deployment)
    return facility, deployment


def test_the_real_ledgers_hold():
    assert checker.main(["check"]) == 0


@pytest.mark.usefixtures("ledgers")
def test_absent_directories_hold(capsys):
    assert checker.main(["check"]) == 0
    assert capsys.readouterr().err == ""


def test_valid_entries_in_both_rows_hold(ledgers):
    facility, deployment = ledgers
    _notice(facility, "facility", 2)
    _notice(deployment, "deployment", 2)
    _notice(deployment, "deployment", 3, "later")
    assert checker.check() == []
    assert checker.main(["check"]) == 0


def test_errors_from_both_rows_are_all_reported(ledgers, capsys):
    facility, deployment = ledgers
    _notice(facility, "deployment", 2)  # wrong row
    _notice(deployment, "deployment", 3)  # gap: no format 2
    (deployment / "stray.txt").write_text("x", encoding="utf-8")

    errors = checker.check()
    assert any(str(facility / "002-change") in e and "`row`" in e for e in errors)
    assert any("without a gap" in e for e in errors)
    assert any("stray.txt" in e for e in errors)

    assert checker.main(["check"]) == 1
    err = capsys.readouterr().err
    for error in errors:
        assert error in err


def test_each_row_is_checked_as_its_own_row(ledgers):
    facility, deployment = ledgers
    _notice(deployment, "facility", 2)
    errors = checker.check()
    assert len(errors) == 1
    assert "deployment ledger" in errors[0]


def test_check_subcommand_is_required():
    with pytest.raises(SystemExit) as raised:
        checker.main([])
    assert raised.value.code == 2


def test_no_ledger_path_is_spelled():
    text = CHECKER_PATH.read_text(encoding="utf-8")
    assert 'entries"' not in text and "'entries'" not in text
    assert "FACILITY_ENTRIES" in text and "DEPLOYMENT_ENTRIES" in text


def test_an_entry_whose_step_meets_its_examples_holds(ledgers):
    facility, deployment = ledgers
    _automatic(facility, "facility", 2, RENAME_STEP, "machine: SR\n")
    _automatic(deployment, "deployment", 2, RENAME_STEP, "machine: SR\n")
    assert checker.check() == []


def test_an_entry_whose_step_misses_its_examples_is_reported(ledgers, capsys):
    facility, _ = ledgers
    folder = _automatic(facility, "facility", 2, RENAME_STEP, "machine: LINAC\n")
    errors = checker.check()
    assert len(errors) == 1, errors
    assert errors[0].startswith(f"{folder}: ")
    assert "`profile.yml` differs" in errors[0]
    assert checker.main(["check"]) == 1
    assert errors[0] in capsys.readouterr().err


def test_an_entry_that_fails_to_load_is_never_run(ledgers):
    facility, _ = ledgers
    marker = facility.parent / "ran"
    step = f"open({str(marker)!r}, 'w').close()\n{RENAME_STEP}"
    _automatic(facility, "deployment", 2, step, "machine: SR\n")  # wrong row
    errors = checker.check()
    assert len(errors) == 1 and "`row`" in errors[0], errors
    assert not marker.exists()
