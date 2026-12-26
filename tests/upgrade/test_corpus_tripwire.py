"""What the corpus says when a format changes without a ledger entry, and as which release.

The corpus itself is :mod:`tests.upgrade.test_upgrade_from_2026_11`.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from osprey.cli import build_profile_load
from osprey.upgrade import engine
from tests.upgrade import conftest
from tests.upgrade.entry_steps import write_files
from tests.upgrade.test_upgrade_from_2026_11 import (
    LEDGER_PAGE,
    LEDGER_SECTION,
    TRIPWIRE,
    UNEDITED,
    _assert_finished,
    _run,
    _unpack,
    _upgrade_to_current,
)

REPOSITORY = Path(__file__).resolve().parents[2]

#: A top-level key the profile of the demo states.
STATED_KEY = "panel_presets"


# --- the message ---------------------------------------------------------------------


@pytest.mark.slow
def test_a_key_the_loader_newly_refuses_is_reported_as_a_missing_entry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    known = build_profile_load._KNOWN_PROFILE_KEYS
    assert STATED_KEY in known
    monkeypatch.setattr(build_profile_load, "_KNOWN_PROFILE_KEYS", known - {STATED_KEY})
    name = "demo-2026.11.1"
    repo = _unpack(name, tmp_path)
    with pytest.raises(AssertionError) as failed:
        _upgrade_to_current(repo, UNEDITED[name])
        _assert_finished(repo)
    message = str(failed.value)
    assert message.startswith(f"{TRIPWIRE}\n\nosprey ")
    assert STATED_KEY in message.removeprefix(TRIPWIRE)


def test_a_crash_of_the_upgrade_is_shown_after_the_same_message(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def crash(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError("the ledger is upside down")

    monkeypatch.setattr(engine, "run_upgrade", crash)
    with pytest.raises(AssertionError) as failed:
        _run(_unpack("hello-world-2026.11.1", tmp_path))
    message = str(failed.value)
    assert message.startswith(f"{TRIPWIRE}\n\nosprey upgrade exits 1:\n")
    assert "RuntimeError: the ledger is upside down" in message


def test_the_message_names_a_section_that_exists() -> None:
    assert LEDGER_PAGE in TRIPWIRE and LEDGER_SECTION in TRIPWIRE
    page = (REPOSITORY / LEDGER_PAGE).read_text(encoding="utf-8")
    assert f"\n{LEDGER_SECTION}\n{'-' * len(LEDGER_SECTION)}\n" in page


# --- the release the corpus judges as ------------------------------------------------

#: An entry with work on every deployment and a warning window of two months.
WINDOWED_ENTRY = {
    "002-windowed/entry.yml": textwrap.dedent(
        """\
        row: deployment
        format: 2
        kind: automatic
        title: A file is written
        warn_from: "2031.1"
        refuse_from: "2031.3"
        files: ["*"]
        note: Writes a file.
        """
    ),
    "002-windowed/step.py": 'def plan(root):\n    return {"new.txt": b"new"}\n',
    "002-windowed/example/before/a.txt": "a\n",
    "002-windowed/example/after/a.txt": "a\n",
    "002-windowed/example/after/new.txt": "new",
}

#: A test that asks the gate from a module fixture, as the corpus upgrades its deployment.
GATE_TEST = textwrap.dedent(
    """\
    from pathlib import Path

    import pytest

    from osprey.upgrade import stamp
    from osprey.upgrade.gate import refuse_pending_upgrade

    HERE = Path(__file__).parent


    @pytest.fixture(scope="module")
    def passed():
        stamp.DEPLOYMENT_ENTRIES = HERE / "ledger"
        refuse_pending_upgrade(HERE / "deployment")


    def test_the_gate_lets_the_deployment_pass(passed):
        pass
    """
)


def _gate_judged_as(release: str, tmp_path: Path) -> subprocess.CompletedProcess[str]:
    """A test session under this directory's conftest, with ``release`` in the environment."""
    write_files(tmp_path / "ledger", WINDOWED_ENTRY)
    write_files(tmp_path / "deployment", {"profile.yml": "name: demo\n"})
    write_files(tmp_path, {"pytest.ini": "[pytest]\n", "test_gate.py": GATE_TEST})
    shutil.copy(conftest.__file__, tmp_path / "conftest.py")
    env = {**os.environ, conftest.CORPUS_RELEASE: release}
    env.pop("PYTEST_ADDOPTS", None)
    return subprocess.run(
        [sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-rA", "test_gate.py"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def test_the_gate_warns_when_the_named_release_lies_in_the_window(tmp_path: Path) -> None:
    done = _gate_judged_as("2031.2", tmp_path)
    assert done.returncode == 0, done.stdout
    said = " ".join(done.stdout.split())
    assert "002-windowed (automatic) has work left" in said
    assert "releases from 2031.3 refuse to build" in said


def test_the_gate_refuses_when_the_named_release_ends_the_window(tmp_path: Path) -> None:
    done = _gate_judged_as("2031.3", tmp_path)
    assert done.returncode == 1, done.stdout
    assert re.search(r"UpgradeRefused: The repository at .* needs upgrading", done.stdout)


@pytest.mark.parametrize("release", ["", "2031.13", "v2031.3.0", "next"])
def test_a_name_that_is_no_release_fails_the_corpus(release: str, tmp_path: Path) -> None:
    done = _gate_judged_as(release, tmp_path)
    assert done.returncode == 1, done.stdout
    assert f"{conftest.CORPUS_RELEASE}={release!r} is not a release; write YYYY.M" in done.stdout
