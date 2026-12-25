#!/usr/bin/env python3
"""Make the deployment snapshots the upgrade corpus starts from.

Run it once a final framework release is on PyPI. The corpus tests upgrade each
snapshot of ``tests/upgrade/fixtures/from_<YYYY>_<MM>/`` to the current formats.

``presets <release>`` installs that release from PyPI in a scratch environment,
with the packages that were out one day after it, and runs ``osprey init`` for
every preset it ships, with an empty environment and without git.

``hand-edited <release>`` lays out the hand-edited deployment of the corpus,
upgrades it with this checkout, giving every answer a guided entry asks for, and
packs the result as the deployment the next corpus edits further. The checkout
must hold exactly the ledger entries of the release; a worktree at its tag does.

Each deployment becomes two files, ``<name>-<release>.tar.gz`` and the ``.sha256``
beside it, which lists every path. An archive, because the ignore rules of this
repository and of the deployment would drop files of a plain tree. A file that
is already there is never written over: a snapshot is what a release wrote.

    uv run python scripts/make_upgrade_snapshot.py presets 2026.12.0
    uv run python scripts/make_upgrade_snapshot.py hand-edited 2026.12.0

Exit codes: 0 the snapshots are written; 1 they could not be made; 2 this
clone's history cannot answer (the release's tag is missing).
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import importlib
import json
import os
import re
import subprocess
import sys
import tarfile
import tempfile
import urllib.error
import urllib.request
from collections.abc import Mapping, Sequence
from datetime import datetime, timedelta
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent / "ci"))

from release_history import ENTRIES, HistoryUnavailable, entry_trees
from release_streams import FINAL_VERSION

REPO_ROOT = Path(__file__).resolve().parents[1]
FIXTURES = REPO_ROOT / "tests" / "upgrade" / "fixtures"

#: The present corpus: the suffix of its two test modules, and the snapshot its
#: ``lay`` edits. Both change with the corpus.
CORPUS = "2026_11"
CORPUS_START = "demo-2026.11.0"

DISTRIBUTION = "osprey-framework"

#: How long after its upload a release may still pick up newer packages. Without
#: a limit an old framework gets packages it was never run with.
_PACKAGES_UNTIL = timedelta(days=1)

_PRESET_NAME = re.compile(r"[a-z0-9]+(-[a-z0-9]+)*")


class SnapshotError(Exception):
    """A snapshot could not be made."""


# --- packing -------------------------------------------------------------------------


def snapshot_folder(release: str) -> Path:
    """Where the snapshots of ``release`` belong; every patch of a month shares one folder."""
    year, month, _patch = release.split(".")
    return FIXTURES / f"from_{year}_{int(month):02d}"


def snapshot_files(out: Path, name: str, release: str) -> tuple[Path, Path]:
    """The archive and the manifest of the deployment ``name``.

    Raises:
        SnapshotError: If either is already there.
    """
    files = (out / f"{name}-{release}.tar.gz", out / f"{name}-{release}.sha256")
    for path in files:
        if path.exists():
            raise SnapshotError(f"{path} exists, and a snapshot never changes; see --out")
    return files


def pack(repo: Path, archive: Path, manifest: Path) -> None:
    """Pack the deployment at ``repo`` so that equal trees give equal files.

    Paths come in order of their parts. Times and owners are left out, file modes
    are kept. A manifest line is the sha256 and the path, or ``-`` and the path
    with a final slash for a directory.
    """
    paths = sorted(repo.rglob("*"), key=lambda path: path.relative_to(repo).parts)
    lines = []
    for path in paths:
        name = path.relative_to(repo).as_posix()
        if path.is_symlink() or not (path.is_dir() or path.is_file()):
            raise SnapshotError(f"{path} is neither a file nor a directory")
        if path.is_dir():
            lines.append(f"{'-':<64}  {name}/\n")
        else:
            lines.append(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {name}\n")

    archive.parent.mkdir(parents=True, exist_ok=True)
    with (
        archive.open("xb") as raw,
        gzip.GzipFile(filename="", mode="wb", compresslevel=9, fileobj=raw, mtime=0) as packed,
        tarfile.open(fileobj=packed, mode="w") as tar,
    ):
        for path in paths:
            tar.add(
                path, path.relative_to(repo).as_posix(), recursive=False, filter=_without_origin
            )
    with manifest.open("x", encoding="utf-8", newline="\n") as listing:
        listing.writelines(lines)


def _without_origin(member: tarfile.TarInfo) -> tarfile.TarInfo:
    member.uid = member.gid = member.mtime = 0
    member.uname = member.gname = ""
    return member


# --- the presets of a release --------------------------------------------------------


def make_presets(release: str, out: Path, scratch: Path) -> list[Path]:
    """Pack what ``osprey init`` of ``release`` writes for each preset it ships."""
    osprey = _install(release, scratch / "env")
    bare = _bare_environment(scratch / "home")
    presets = _run([osprey, "init", "--list-presets"], cwd=scratch, env=bare).split()
    if not presets or not all(_PRESET_NAME.fullmatch(name) for name in presets):
        raise SnapshotError(f"osprey {release} lists no presets this script can read: {presets}")
    files = {name: snapshot_files(out, name, release) for name in presets}

    # Beside the environment, so that no deployment holds another one's files.
    work = scratch / "deployments"
    work.mkdir()
    for name in presets:
        _run([osprey, "init", name, "--preset", name, "--no-git"], cwd=work, env=bare)
    for name in presets:
        pack(work / name, *files[name])
    return [path for pair in files.values() for path in pair]


def _install(release: str, environment: Path) -> str:
    """Install ``release`` with the packages of its time; the path of its ``osprey``."""
    until = (_uploaded(release) + _PACKAGES_UNTIL).isoformat()
    python = f"{sys.version_info.major}.{sys.version_info.minor}"
    # `--no-config`: a uv configuration on this host may name other packages.
    _run(["uv", "venv", "--no-config", "--python", python, str(environment)])
    _run(
        ["uv", "pip", "install", "--no-config", "--python", str(environment / "bin" / "python")]
        + ["--exclude-newer", until, f"{DISTRIBUTION}=={release}"]
    )
    return str(environment / "bin" / "osprey")


def _uploaded(release: str) -> datetime:
    """When the last file of ``release`` reached PyPI."""
    url = f"https://pypi.org/pypi/{DISTRIBUTION}/{release}/json"
    try:
        with urllib.request.urlopen(url, timeout=60) as answer:
            files = json.load(answer)["urls"]
    except (urllib.error.URLError, TimeoutError) as error:
        raise SnapshotError(f"PyPI did not answer for {DISTRIBUTION} {release}: {error}") from error
    if not files:
        raise SnapshotError(f"PyPI holds no file of {DISTRIBUTION} {release}")
    return max(datetime.fromisoformat(file["upload_time_iso_8601"]) for file in files)


def _bare_environment(home: Path) -> dict[str, str]:
    """An environment that brings no key, setting or tool of this host along."""
    home.mkdir()
    return {"HOME": str(home), "PATH": "/usr/bin:/bin"}


def _run(argv: Sequence[str], cwd: Path | None = None, env: Mapping[str, str] | None = None) -> str:
    try:
        result = subprocess.run(
            argv, cwd=cwd, env=env, capture_output=True, text=True, timeout=1800, check=False
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        raise SnapshotError(f"{' '.join(argv)} did not run: {error}") from error
    if result.returncode:
        raise SnapshotError(
            f"{' '.join(argv)} exited {result.returncode}:\n{result.stdout}{result.stderr}"
        )
    return result.stdout


# --- the hand-edited deployment ------------------------------------------------------


def make_hand_edited(release: str, out: Path, scratch: Path) -> list[Path]:
    """Pack the corpus's hand-edited deployment, upgraded to the formats of ``release``."""
    _require_entries_of(release)
    files = snapshot_files(out, "hand-edited", release)
    with mock.patch.dict(os.environ, _bare_environment(scratch / "home"), clear=True):
        pack(_upgraded_by_hand(scratch), *files)
    return list(files)


def _require_entries_of(release: str) -> None:
    """Refuse a checkout whose ledgers would take the deployment to other formats."""
    for row, directory in ENTRIES.items():
        here = {entry.parent.name for entry in (REPO_ROOT / directory).glob("*/entry.yml")}
        differ = sorted(here ^ set(entry_trees(REPO_ROOT, f"v{release}", row)))
        if differ:
            raise SnapshotError(
                f"the {row} ledger of this checkout is not the one of v{release}: only one of "
                f"them holds {differ[0]}. Run this in a worktree at that tag"
            )


def _upgraded_by_hand(scratch: Path) -> Path:
    """Lay the hand-edited deployment out in ``scratch`` and upgrade it to the end."""
    if str(REPO_ROOT) not in sys.path:
        sys.path.append(str(REPO_ROOT))
    corpus = importlib.import_module(f"tests.upgrade.test_upgrade_from_{CORPUS}")
    by_hand = importlib.import_module(f"tests.upgrade.hand_edited_{CORPUS}")
    repo: Path = corpus._unpack(CORPUS_START, scratch)
    by_hand.lay(repo)
    corpus._upgrade_to_current(repo, by_hand.ANSWERS)
    return repo


# --- the command ---------------------------------------------------------------------


def _final_release(text: str) -> str:
    if not FINAL_VERSION.fullmatch(text):
        raise argparse.ArgumentTypeError(f"{text!r} is no final release such as 2026.12.0")
    return text


def main(argv: list[str] | None = None) -> int:
    """Parse *argv*, make the snapshots, and return the process exit code."""
    parser = argparse.ArgumentParser(
        prog="make_upgrade_snapshot.py",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    subcommands = parser.add_subparsers(dest="command", required=True)
    makers = {"presets": make_presets, "hand-edited": make_hand_edited}
    for name, about in (
        ("presets", "pack what `osprey init` of a release writes for each of its presets"),
        ("hand-edited", "upgrade the hand-edited deployment and pack the result"),
    ):
        command = subcommands.add_parser(name, help=about, description=about)
        command.add_argument("release", type=_final_release, help="a final release: YYYY.M.P")
        command.add_argument(
            "--out",
            type=Path,
            help="write here instead of tests/upgrade/fixtures/from_<YYYY>_<MM>/",
        )
    args = parser.parse_args(argv)
    out = args.out or snapshot_folder(args.release)
    try:
        with tempfile.TemporaryDirectory(prefix="osprey-snapshot-") as scratch:
            written = makers[args.command](args.release, out.resolve(), Path(scratch))
    except SnapshotError as error:
        print(error, file=sys.stderr)
        return 1
    except HistoryUnavailable as error:
        print(error, file=sys.stderr)
        return 2
    for path in written:
        print(path)
    return 0


if __name__ == "__main__":
    # File modes go into the archive, so the host's own mask must not.
    os.umask(0o022)
    sys.exit(main())
