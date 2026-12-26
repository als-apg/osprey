"""How corpus snapshots are packed, named and made.

The script is ``scripts/make_upgrade_snapshot.py``. No test reaches the network:
the runs of ``uv`` and of an old ``osprey`` are replaced by :class:`_Release`.
"""

from __future__ import annotations

import gzip
import io
import json
import os
import re
import tarfile
import urllib.error
from datetime import UTC, datetime
from pathlib import Path

import pytest

from tests._by_path import load_module

REPO_ROOT = Path(__file__).resolve().parents[2]
make = load_module("make_upgrade_snapshot", REPO_ROOT / "scripts" / "make_upgrade_snapshot.py")

RELEASE = "2026.12.0"
COMMITTED = sorted(make.FIXTURES.glob("from_*/*.tar.gz"))


@pytest.fixture(autouse=True)
def _usual_file_modes():
    """The mask the script sets itself when it is run."""
    before = os.umask(0o022)
    yield
    os.umask(before)


def _deployment(root: Path) -> Path:
    """A small deployment with what a plain tree in git would lose or reorder."""
    (root / "facility" / "plots").mkdir(parents=True)
    (root / "var" / "agent_data").mkdir(parents=True)
    (root / "facility" / "plots" / "orbit.jpg").write_bytes(b"\xff\xd8")
    (root / "facility.yaml").write_text("name: demo\n", encoding="utf-8")
    (root / ".env").write_text("KEY=1\n", encoding="utf-8")
    (root / ".env").chmod(0o600)
    return root


def _pack(repo: Path, out: Path) -> tuple[Path, Path]:
    files = make.snapshot_files(out, "demo", RELEASE)
    make.pack(repo, *files)
    return files


# --- packing and naming --------------------------------------------------------------


@pytest.mark.parametrize("committed", COMMITTED, ids=lambda path: path.name)
def test_a_committed_snapshot_is_packed_again_as_it_is(committed: Path, tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    with tarfile.open(committed) as tar:
        tar.extractall(repo, filter="data")

    archive, manifest = _pack(repo, tmp_path)

    # The compressed bytes may differ between two builds of zlib.
    assert gzip.decompress(archive.read_bytes()) == gzip.decompress(committed.read_bytes())
    assert (
        manifest.read_bytes()
        == committed.with_name(committed.name.replace(".tar.gz", ".sha256")).read_bytes()
    )


def test_there_is_a_committed_snapshot_to_compare_with() -> None:
    assert COMMITTED


def test_equal_trees_give_equal_files_whenever_they_were_written(tmp_path: Path) -> None:
    first, second = (_deployment(tmp_path / name) for name in ("first", "second"))
    for path in second.rglob("*"):
        os.utime(path, (1, 1))
    packed = [_pack(repo, tmp_path / f"out-{repo.name}") for repo in (first, second)]
    assert [p.read_bytes() for p in packed[0]] == [p.read_bytes() for p in packed[1]]


def test_the_archive_and_the_manifest_hold_every_path_in_one_order(tmp_path: Path) -> None:
    archive, manifest = _pack(_deployment(tmp_path / "repo"), tmp_path)
    paths = [
        ".env",
        "facility",
        "facility/plots",
        "facility/plots/orbit.jpg",
        "facility.yaml",
        "var",
        "var/agent_data",
    ]
    with tarfile.open(archive) as tar:
        members = tar.getmembers()
    assert [member.name for member in members] == paths
    assert members[0].mode == 0o600
    assert {(m.uid, m.gid, m.uname, m.gname, m.mtime) for m in members} == {(0, 0, "", "", 0)}
    lines = manifest.read_text(encoding="utf-8").splitlines()
    assert [line[66:].removesuffix("/") for line in lines] == paths
    assert lines[1] == f"-{' ' * 65}facility/"
    assert re.fullmatch(r"[0-9a-f]{64}  \.env", lines[0])


def test_a_link_is_refused_before_anything_is_written(tmp_path: Path) -> None:
    repo = _deployment(tmp_path / "repo")
    (repo / "latest").symlink_to("facility")
    with pytest.raises(make.SnapshotError, match="latest is neither"):
        _pack(repo, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_every_patch_of_a_month_goes_to_one_folder() -> None:
    for path in COMMITTED:
        release = path.name.removesuffix(".tar.gz").rpartition("-")[2]
        assert make.snapshot_folder(release) == path.parent
    assert make.snapshot_folder("2027.2.0").name == "from_2027_02"
    assert make.snapshot_folder("2027.2.3").name == "from_2027_02"


@pytest.mark.parametrize("suffix", ["tar.gz", "sha256"])
def test_a_file_that_is_there_is_never_written_over(suffix: str, tmp_path: Path) -> None:
    present = tmp_path / f"demo-{RELEASE}.{suffix}"
    present.write_text("what the release wrote", encoding="utf-8")
    with pytest.raises(make.SnapshotError, match=re.escape(f"{present} exists")):
        make.snapshot_files(tmp_path, "demo", RELEASE)


# --- the presets of a release --------------------------------------------------------


class _Release:
    """Stands in for ``uv`` and for the ``osprey`` it installs; keeps every call."""

    def __init__(self, presets: str) -> None:
        self.presets = presets
        self.calls: list[tuple[list[str], dict[str, str] | None]] = []

    def __call__(self, argv, cwd=None, env=None) -> str:
        self.calls.append((list(argv), env))
        if "--list-presets" in argv:
            return self.presets
        if "init" in argv:
            _deployment(cwd / argv[2])
        return ""


@pytest.fixture()
def release(monkeypatch: pytest.MonkeyPatch) -> _Release:
    fake = _Release("demo\nhello-world\n")
    monkeypatch.setattr(make, "_run", fake)
    monkeypatch.setattr(make, "_uploaded", lambda _: datetime(2026, 12, 30, 18, tzinfo=UTC))
    return fake


def test_each_preset_the_release_lists_is_made_and_packed(
    release: _Release, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "a key of this host")
    out = tmp_path / "out"
    written = make.make_presets(RELEASE, out, tmp_path)

    assert [path.name for path in written] == [
        f"{name}-{RELEASE}.{suffix}"
        for name in ("demo", "hello-world")
        for suffix in ("tar.gz", "sha256")
    ]
    assert sorted(out.iterdir()) == sorted(written)
    install = next(argv for argv, _ in release.calls if "install" in argv)
    assert install[-3:] == [
        "--exclude-newer",
        "2026-12-31T18:00:00+00:00",
        f"osprey-framework=={RELEASE}",
    ]
    inits = [(argv, env) for argv, env in release.calls if argv[1] == "init"]
    assert [argv[2:] for argv, _ in inits[1:]] == [
        [name, "--preset", name, "--no-git"] for name in ("demo", "hello-world")
    ]
    assert all(set(env) == {"HOME", "PATH"} for _, env in inits)


@pytest.mark.parametrize("listed", ["", "Bundled presets:\n  demo\n"])
def test_a_preset_list_it_cannot_read_stops_it(
    listed: str, release: _Release, tmp_path: Path
) -> None:
    release.presets = listed
    with pytest.raises(make.SnapshotError, match="lists no presets"):
        make.make_presets(RELEASE, tmp_path / "out", tmp_path)


def test_the_upload_that_counts_is_the_last_one(monkeypatch: pytest.MonkeyPatch) -> None:
    times = ["2026-12-30T18:40:23.765709Z", "2026-12-30T18:40:20.410779Z"]
    answer = json.dumps({"urls": [{"upload_time_iso_8601": time} for time in times]}).encode()
    monkeypatch.setattr(make.urllib.request, "urlopen", lambda *_, **__: io.BytesIO(answer))
    assert make._uploaded(RELEASE) == datetime(2026, 12, 30, 18, 40, 23, 765709, tzinfo=UTC)


def test_a_release_that_is_not_on_pypi_is_named(monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    def refuse(url: str, **_: object) -> None:
        raise urllib.error.HTTPError(url, 404, "Not Found", None, None)  # type: ignore[arg-type]

    monkeypatch.setattr(make.urllib.request, "urlopen", refuse)
    assert make.main(["presets", RELEASE]) == 1
    assert f"osprey-framework {RELEASE}" in capsys.readouterr().err


def test_a_failing_command_shows_its_output(tmp_path: Path) -> None:
    with pytest.raises(make.SnapshotError, match="exited 3:\nno such preset"):
        make._run(["/bin/sh", "-c", "echo no such preset >&2; exit 3"], cwd=tmp_path)


@pytest.mark.parametrize("text", ["2026.12.0b1", "v2026.12.0", "2026.12"])
def test_only_a_final_release_is_taken(text: str, capsys) -> None:
    with pytest.raises(SystemExit) as stopped:
        make.main(["presets", text])
    assert stopped.value.code == 2
    assert "no final release" in capsys.readouterr().err


# --- the hand-edited deployment ------------------------------------------------------


@pytest.fixture()
def tagged(monkeypatch: pytest.MonkeyPatch) -> dict[str, dict[str, str]]:
    """The ledgers a tag holds, by row: those of this checkout until a test changes them."""
    ledgers = {
        row: {entry.parent.name: "tree" for entry in (REPO_ROOT / folder).glob("*/entry.yml")}
        for row, folder in make.ENTRIES.items()
    }
    monkeypatch.setattr(make, "entry_trees", lambda _repo, _tag, row: ledgers[row])
    return ledgers


@pytest.mark.usefixtures("tagged")
def test_the_upgraded_deployment_is_packed_under_its_own_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "a key of this host")
    seen: list[set[str]] = []

    def upgraded(scratch: Path) -> Path:
        seen.append(set(os.environ))
        return _deployment(scratch / "demo")

    monkeypatch.setattr(make, "_upgraded_by_hand", upgraded)
    written = make.make_hand_edited(RELEASE, tmp_path / "out", tmp_path)
    assert [path.name for path in written] == [
        f"hand-edited-{RELEASE}.tar.gz",
        f"hand-edited-{RELEASE}.sha256",
    ]
    assert all(path.is_file() for path in written)
    assert seen == [{"HOME", "PATH"}]
    assert "ANTHROPIC_API_KEY" in os.environ


@pytest.mark.parametrize("row", list(make.ENTRIES))
def test_a_checkout_with_other_entries_than_the_release_is_refused(
    row: str, tagged, tmp_path: Path, capsys
) -> None:
    newest = max(tagged[row])
    del tagged[row][newest]
    assert make.main(["hand-edited", RELEASE, "--out", str(tmp_path / "out")]) == 1
    message = capsys.readouterr().err
    assert newest in message
    assert "worktree at that tag" in message
    assert not (tmp_path / "out").exists()


def test_a_missing_tag_is_told_apart(monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    def missing(*_: object) -> None:
        raise make.HistoryUnavailable("no tag")

    monkeypatch.setattr(make, "entry_trees", missing)
    assert make.main(["hand-edited", RELEASE]) == 2
    assert "no tag" in capsys.readouterr().err


def test_the_corpus_offers_what_the_hand_edited_mode_calls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    corpus = make.importlib.import_module(f"tests.upgrade.test_upgrade_from_{make.CORPUS}")
    by_hand = make.importlib.import_module(f"tests.upgrade.hand_edited_{make.CORPUS}")
    answered: list[object] = []
    monkeypatch.setattr(
        corpus, "_upgrade_to_current", lambda repo, answers: answered.append((repo, answers))
    )
    repo = make._upgraded_by_hand(tmp_path)
    assert (repo / "profile.yml").is_file()
    assert answered == [(repo, by_hand.ANSWERS)]
