"""The pending judgement: which entries above a row's stamp still have work, and their verdict.

Entries are written as real folders holding ``step.py`` or ``check.py``; each
body records that it ran by writing a marker file, so a test can tell which
entry code was executed and which was never loaded.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from osprey.upgrade.locate import RowLocation
from osprey.upgrade.pending import Pending, pending, running_release
from osprey.upgrade.stamp import RowState
from osprey_facility.format_stamp import StampRead
from osprey_facility.ledger import LedgerEntry

# --- helpers -----------------------------------------------------------------------------


def _entry(
    ledger: Path,
    number: int,
    kind: str,
    body: str = "",
    *,
    slug: str | None = None,
    warn_from: str | None = None,
    refuse_from: str = "2026.12",
) -> LedgerEntry:
    """An entry folder of ``kind`` whose code is ``body`` (none for a notice)."""
    slug = slug or f"change-{number}"
    folder = ledger / f"{number:03d}-{slug}"
    folder.mkdir(parents=True)
    if kind == "automatic":
        (folder / "step.py").write_text(body, encoding="utf-8")
    elif kind == "guided":
        (folder / "check.py").write_text(body, encoding="utf-8")
        (folder / "guide.md").write_text("Do it by hand.\n", encoding="utf-8")
    return LedgerEntry(
        slug=slug,
        row="deployment",
        format=number,
        kind=kind,
        warn_from=warn_from,
        refuse_from=refuse_from,
        files=() if kind == "notice" else ("profile.yml",),
        title=f"Title {number}",
        note=f"Entry {number}.",
        path=folder,
    )


def _location(root: Path, stamp: int | None, current: int) -> RowLocation:
    read = StampRead(present=stamp is not None, number=stamp)
    state = RowState.CURRENT if (stamp or 1) == current else RowState.OLDER
    return RowLocation(
        row="deployment", root=root, read=read, current=current, state=state, shown=".osprey/format"
    )


def _marking(name: str, result: str) -> str:
    """Entry code that leaves ``<root>/<name>.ran`` behind, then returns ``result``."""
    return (
        "from pathlib import Path\n"
        f"Path(__file__).parent.joinpath('{name}.loaded').write_text('x')\n"
        "def plan(root):\n"
        f"    root.joinpath('{name}.ran').write_text('x')\n"
        f"    return {result}\n"
        "def remaining(root):\n"
        f"    root.joinpath('{name}.ran').write_text('x')\n"
        f"    return {result}\n"
    )


WORK_STEP = _marking("step", "{'profile.yml': b'new'}")
NO_WORK_STEP = _marking("step", "{}")


@pytest.fixture
def root(tmp_path: Path) -> Path:
    tree = tmp_path / "repo"
    tree.mkdir()
    return tree


@pytest.fixture
def ledger(tmp_path: Path) -> Path:
    return tmp_path / "ledger"


def _verdicts(judged: list[Pending]) -> list[tuple[int, str]]:
    return [(item.entry.format, item.verdict) for item in judged]


# --- the warning window (D2) -------------------------------------------------------------


@pytest.mark.parametrize(
    ("release", "verdict"),
    [
        ((2026, 9), "block"),
        ((2026, 10), "warn"),
        ((2026, 11), "warn"),
        ((2026, 12), "block"),
        ((2027, 1), "block"),
    ],
)
def test_an_entry_with_work_warns_only_inside_its_window(
    root: Path, ledger: Path, release: tuple[int, int], verdict: str
) -> None:
    entry = _entry(ledger, 2, "automatic", WORK_STEP, warn_from="2026.10", refuse_from="2026.12")
    [judged] = pending(_location(root, None, 2), [entry], release)
    assert judged.verdict == verdict
    assert judged.has_work


def test_a_guided_entry_warns_inside_its_window_and_lists_what_is_left(
    root: Path, ledger: Path
) -> None:
    body = "def remaining(root):\n    return ['rename a.yaml', 'move b.yaml']\n"
    entry = _entry(ledger, 2, "guided", body, warn_from="2026.10", refuse_from="2026.12")
    [judged] = pending(_location(root, 1, 2), [entry], (2026, 11))
    assert judged.verdict == "warn"
    assert judged.has_work
    assert judged.left == ["rename a.yaml", "move b.yaml"]


def test_an_entry_without_a_warn_date_blocks_on_a_dev_version(root: Path, ledger: Path) -> None:
    release = running_release("2026.11.3.post7+g83fda5e60")
    assert release == (2026, 11)
    entry = _entry(ledger, 2, "automatic", WORK_STEP, refuse_from="2026.12")
    [judged] = pending(_location(root, 1, 2), [entry], release)
    assert judged.verdict == "block"


@pytest.mark.parametrize("version", ["0.0.0+unknown", "not a version", ""])
def test_an_unknown_running_version_grants_no_window(
    root: Path, ledger: Path, version: str
) -> None:
    assert running_release(version) is None
    entry = _entry(ledger, 2, "automatic", WORK_STEP, warn_from="2026.10", refuse_from="2027.12")
    [judged] = pending(_location(root, 1, 2), [entry], running_release(version))
    assert judged.verdict == "block"


def test_the_running_release_is_the_year_and_month_of_the_version() -> None:
    assert running_release("2026.12.0") == (2026, 12)
    assert running_release("2027.1") == (2027, 1)


def test_the_running_release_defaults_to_the_installed_osprey(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import osprey

    monkeypatch.setattr(osprey, "__version__", "2026.10.4", raising=False)
    assert running_release() == (2026, 10)


# --- failing entry code ------------------------------------------------------------------


def test_a_raising_step_blocks_naming_the_step_and_the_exception(root: Path, ledger: Path) -> None:
    body = "def plan(root):\n    raise KeyError('machine')\n"
    entry = _entry(ledger, 2, "automatic", body, slug="rename-machine-key", warn_from="2026.10")
    later = _entry(ledger, 3, "automatic", _marking("later", "{}"))
    first, second = pending(_location(root, 1, 3), [entry, later], (2026, 11))
    assert first.verdict == "block"
    assert first.has_work
    [sentence] = first.left
    assert "002-rename-machine-key" in sentence
    assert "KeyError" in sentence
    assert "machine" in sentence
    assert "Traceback" not in sentence
    assert second.verdict == "not_reached"
    assert not (later.path / "later.loaded").exists()


def test_a_refusal_that_names_a_file_reads_as_the_entrys_own_sentence(
    root: Path, ledger: Path
) -> None:
    (root / "profile.yml").write_text("apps: [\n", encoding="utf-8")
    said = "`profile.yml` cannot be read and seems to hold `apps`; repair the file first"
    entry = _entry(ledger, 2, "automatic", f"def plan(root):\n    raise ValueError({said!r})\n")
    [item] = pending(_location(root, 1, 2), [entry], (2026, 11))
    assert item.verdict == "block"
    assert item.left == [f"deployment entry `002-change-2`: {said}"]


@pytest.mark.parametrize(
    "raised",
    [
        "ValueError('embedded null byte')",
        "ValueError('`gone.yml` cannot be read')",
        "ValueError('x' * 400)",
        "KeyError('profile.yml')",
        "UnicodeDecodeError('utf-8', b'x', 0, 1, 'profile.yml')",
    ],
)
def test_an_error_that_names_no_file_here_or_is_no_refusal_is_told_as_a_failure(
    root: Path, ledger: Path, raised: str
) -> None:
    (root / "profile.yml").write_text("name: x\n", encoding="utf-8")
    entry = _entry(ledger, 2, "automatic", f"def plan(root):\n    raise {raised}\n")
    [item] = pending(_location(root, 1, 2), [entry], (2026, 11))
    assert f"`plan(root)` raises {raised.partition('(')[0]}: " in item.left[0]


def test_a_raising_check_blocks_naming_it(root: Path, ledger: Path) -> None:
    body = "def remaining(root):\n    raise OSError('cannot read')\n"
    entry = _entry(ledger, 2, "guided", body, slug="regroup")
    [judged] = pending(_location(root, 1, 2), [entry], (2026, 11))
    assert judged.verdict == "block"
    assert "002-regroup" in judged.left[0]
    assert "OSError" in judged.left[0]


@pytest.mark.parametrize(
    ("kind", "body"),
    [
        ("automatic", "this is not python(\n"),
        ("automatic", "raise RuntimeError('at import')\n"),
        ("automatic", "def remaining(root):\n    return []\n"),
        ("automatic", "def plan(root):\n    return ['profile.yml']\n"),
        ("guided", "def remaining(root):\n    return 'one sentence'\n"),
        ("guided", "def remaining(root):\n    return [3]\n"),
    ],
)
def test_entry_code_that_cannot_answer_blocks_with_a_sentence(
    root: Path, ledger: Path, kind: str, body: str
) -> None:
    entry = _entry(ledger, 2, kind, body, slug="broken", warn_from="2026.10")
    [judged] = pending(_location(root, 1, 2), [entry], (2026, 11))
    assert judged.verdict == "block"
    [sentence] = judged.left
    assert "002-broken" in sentence


def test_a_missing_code_file_blocks(root: Path, ledger: Path) -> None:
    entry = _entry(ledger, 2, "automatic", NO_WORK_STEP, slug="gone")
    (entry.path / "step.py").unlink()
    [judged] = pending(_location(root, 1, 2), [entry], (2026, 11))
    assert judged.verdict == "block"
    assert "002-gone" in judged.left[0]


# --- what runs ---------------------------------------------------------------------------


def test_code_runs_only_up_to_the_first_entry_with_work(root: Path, ledger: Path) -> None:
    entries = [
        _entry(ledger, 2, "automatic", _marking("two", "{}")),
        _entry(ledger, 3, "guided", _marking("three", "['do it']")),
        _entry(ledger, 4, "automatic", _marking("four", "{'x': b'y'}")),
        _entry(ledger, 5, "notice"),
        _entry(ledger, 6, "guided", _marking("six", "[]")),
    ]
    judged = pending(_location(root, 1, 6), entries, (2026, 11))
    assert _verdicts(judged) == [
        (2, "none"),
        (3, "block"),
        (4, "not_reached"),
        (5, "not_reached"),
        (6, "not_reached"),
    ]
    assert (root / "two.ran").exists()
    assert (root / "three.ran").exists()
    assert not (root / "four.ran").exists()
    assert not (entries[2].path / "four.loaded").exists()
    assert not (entries[4].path / "six.loaded").exists()
    assert [item.has_work for item in judged] == [False, True, False, False, False]
    assert all(item.left == [] for item in judged[3:])


def test_a_warning_entry_also_stops_the_walk(root: Path, ledger: Path) -> None:
    entries = [
        _entry(ledger, 2, "automatic", WORK_STEP, warn_from="2026.10"),
        _entry(ledger, 3, "automatic", _marking("later", "{}")),
    ]
    judged = pending(_location(root, 1, 3), entries, (2026, 11))
    assert _verdicts(judged) == [(2, "warn"), (3, "not_reached")]
    assert not (entries[1].path / "later.loaded").exists()


def test_a_current_repo_runs_no_entry_code(root: Path, ledger: Path) -> None:
    entries = [
        _entry(ledger, 2, "automatic", _marking("two", "{'x': b'y'}")),
        _entry(ledger, 3, "guided", _marking("three", "['do it']")),
    ]
    assert pending(_location(root, 3, 3), entries, (2026, 11)) == []
    assert not any(path.suffix == ".loaded" for path in ledger.rglob("*"))
    assert not any(root.iterdir())


def test_only_the_entries_above_the_stamp_are_judged(root: Path, ledger: Path) -> None:
    entries = [
        _entry(ledger, 2, "automatic", _marking("two", "{'x': b'y'}")),
        _entry(ledger, 3, "automatic", _marking("three", "{}")),
        _entry(ledger, 4, "automatic", _marking("four", "{}")),
    ]
    judged = pending(_location(root, 2, 3), entries, (2026, 11))
    assert _verdicts(judged) == [(3, "none")]
    assert not (entries[0].path / "two.loaded").exists()
    assert not (entries[2].path / "four.loaded").exists()


def test_an_absent_stamp_reads_as_format_one(root: Path, ledger: Path) -> None:
    entries = [_entry(ledger, 2, "automatic", NO_WORK_STEP)]
    assert _verdicts(pending(_location(root, None, 2), entries, None)) == [(2, "none")]


def test_entry_code_runs_on_the_row_root(root: Path, ledger: Path) -> None:
    body = "def plan(root):\n    return {} if (root / 'done').exists() else {'done': b''}\n"
    entry = _entry(ledger, 2, "automatic", body)
    assert pending(_location(root, 1, 2), [entry], None)[0].verdict == "block"
    (root / "done").write_text("", encoding="utf-8")
    assert pending(_location(root, 1, 2), [entry], None)[0].verdict == "none"


def test_entry_code_leaves_no_module_behind(root: Path, ledger: Path) -> None:
    before = set(sys.modules)
    pending(_location(root, 1, 2), [_entry(ledger, 2, "automatic", NO_WORK_STEP)], None)
    assert set(sys.modules) == before


# --- verdicts without work ---------------------------------------------------------------


def test_notices_never_block(root: Path, ledger: Path) -> None:
    entries = [_entry(ledger, 2, "notice"), _entry(ledger, 3, "notice", refuse_from="2020.1")]
    judged = pending(_location(root, 1, 3), entries, None)
    assert _verdicts(judged) == [(2, "notice"), (3, "notice")]
    assert not any(item.has_work for item in judged)


def test_a_no_work_older_stamp_does_not_block(root: Path, ledger: Path) -> None:
    entries = [
        _entry(ledger, 2, "automatic", NO_WORK_STEP, refuse_from="2020.1"),
        _entry(ledger, 3, "notice"),
        _entry(ledger, 4, "guided", "def remaining(root):\n    return []\n", refuse_from="2020.1"),
    ]
    judged = pending(_location(root, 1, 4), entries, None)
    assert _verdicts(judged) == [(2, "none"), (3, "notice"), (4, "none")]
    assert not any(item.verdict == "block" for item in judged)


def test_a_row_without_a_root_is_refused(ledger: Path) -> None:
    location = RowLocation(
        row="facility",
        root=None,
        read=None,
        current=2,
        state=RowState.NO_TREE,
        shown=None,
    )
    with pytest.raises(ValueError, match="root"):
        pending(location, [_entry(ledger, 2, "notice")], None)
