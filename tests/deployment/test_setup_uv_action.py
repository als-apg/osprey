"""The local ``setup-uv`` action's fetch of uv is bounded and retried.

astral-sh/setup-uv downloads uv with no time limit, so a download that stalls
holds a job until the job's own timeout cancels it. The local ``setup-uv``
action fetches uv into the runner's tool cache first, each download limited and
the fetch made again after a failure, and hands setup-uv the version it placed.

The fetch script runs here on a hand-made manifest and archive with the
download replaced. Nothing is timed; the tests count downloads and attempts.
"""

from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import tarfile
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
ACTION_DIR = REPO_ROOT / ".github" / "actions" / "setup-uv"

ARCH = "x86_64"
SYSTEM = "unknown-linux-gnu"
VERSION = "9.8.7"
ARCHIVE_URL = f"https://github.com/astral-sh/uv/releases/download/{VERSION}/uv.tar.gz"


@pytest.fixture
def fetch_uv() -> ModuleType:
    spec = importlib.util.spec_from_file_location("fetch_uv", ACTION_DIR / "fetch_uv.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _archive(folder: str = f"uv-{ARCH}-{SYSTEM}") -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
        for name in ("uv", "uvx"):
            body = f"#!{name}\n".encode()
            info = tarfile.TarInfo(f"{folder}/{name}")
            info.size = len(body)
            tar.addfile(info, io.BytesIO(body))
    return buffer.getvalue()


def _manifest(archive: bytes, *, sha256: str | None = None) -> bytes:
    newest = {
        "version": VERSION,
        "artifacts": [
            {
                "platform": "aarch64-apple-darwin",
                "archive_format": "tar.gz",
                "url": "x",
                "sha256": "0",
            },
            {
                "platform": f"{ARCH}-{SYSTEM}",
                "variant": "default",
                "archive_format": "tar.gz",
                "url": ARCHIVE_URL,
                "sha256": sha256 or hashlib.sha256(archive).hexdigest(),
            },
        ],
    }
    older = {"version": "1.0.0", "artifacts": []}
    return (json.dumps(newest) + "\n" + json.dumps(older) + "\n").encode()


class _Downloads:
    """Serves the manifest and the archive; fails the first ``failing`` archive downloads."""

    def __init__(self, module: ModuleType, manifest: bytes, archive: bytes, failing: int = 0):
        self._module = module
        self._bodies = {module.MANIFEST_URL: manifest}
        self._archive = archive
        self._failing = failing
        self.urls: list[str] = []

    def __call__(self, url: str, destination: Path) -> None:
        self.urls.append(url)
        if url in self._bodies:
            destination.write_bytes(self._bodies[url])
            return
        if self._failing:
            self._failing -= 1
            raise self._module.FetchError("the download stalled")
        destination.write_bytes(self._archive)

    def archives(self) -> list[str]:
        return [url for url in self.urls if url != self._module.MANIFEST_URL]


def test_the_newest_uv_lands_where_the_tool_cache_is_read(
    fetch_uv: ModuleType, tmp_path: Path
) -> None:
    archive = _archive()
    downloads = _Downloads(fetch_uv, _manifest(archive), archive)

    version = fetch_uv.fetch(downloads, tmp_path, ARCH, SYSTEM)

    assert version == VERSION
    home = tmp_path / "uv" / VERSION / ARCH
    assert (home / "uv").read_bytes() == b"#!uv\n"
    assert (home / "uvx").stat().st_mode & 0o111
    assert (home.parent / f"{ARCH}.complete").is_file()
    assert downloads.archives() == [f"{fetch_uv.MIRROR_PREFIX}{VERSION}/uv.tar.gz"]


def test_a_download_that_fails_is_made_again(fetch_uv: ModuleType, tmp_path: Path) -> None:
    archive = _archive()
    downloads = _Downloads(fetch_uv, _manifest(archive), archive, failing=2)

    assert fetch_uv.fetch(downloads, tmp_path, ARCH, SYSTEM) == VERSION

    assert len(downloads.archives()) == 3
    assert (tmp_path / "uv" / VERSION / ARCH / "uv").is_file()


def test_the_fetch_gives_up_after_its_attempts_and_places_nothing(
    fetch_uv: ModuleType, tmp_path: Path
) -> None:
    archive = _archive()
    downloads = _Downloads(fetch_uv, _manifest(archive), archive, failing=fetch_uv.ATTEMPTS)

    with pytest.raises(SystemExit, match="could not be fetched"):
        fetch_uv.fetch(downloads, tmp_path, ARCH, SYSTEM)

    assert len(downloads.archives()) == fetch_uv.ATTEMPTS
    assert not (tmp_path / "uv").exists()


def test_an_archive_that_is_not_the_one_the_manifest_names_is_never_placed(
    fetch_uv: ModuleType, tmp_path: Path
) -> None:
    archive = _archive()
    downloads = _Downloads(fetch_uv, _manifest(archive, sha256="0" * 64), archive)

    with pytest.raises(SystemExit):
        fetch_uv.fetch(downloads, tmp_path, ARCH, SYSTEM)

    assert not (tmp_path / "uv").exists()


def test_an_archive_without_the_executable_is_never_marked_complete(
    fetch_uv: ModuleType, tmp_path: Path
) -> None:
    archive = _archive(folder="elsewhere")
    downloads = _Downloads(fetch_uv, _manifest(archive), archive)

    with pytest.raises(SystemExit):
        fetch_uv.fetch(downloads, tmp_path, ARCH, SYSTEM)

    assert not list(tmp_path.rglob("*.complete"))


def test_a_version_the_tool_cache_holds_is_not_downloaded_again(
    fetch_uv: ModuleType, tmp_path: Path
) -> None:
    archive = _archive()
    fetch_uv.fetch(_Downloads(fetch_uv, _manifest(archive), archive), tmp_path, ARCH, SYSTEM)
    again = _Downloads(fetch_uv, _manifest(archive), archive)

    assert fetch_uv.fetch(again, tmp_path, ARCH, SYSTEM) == VERSION

    assert again.archives() == []


def test_every_download_is_a_curl_with_a_time_limit(fetch_uv: ModuleType, tmp_path: Path) -> None:
    commands: list[list[str]] = []

    def run(command: list[str], **_: Any) -> Any:
        commands.append(command)
        return type("Completed", (), {"returncode": 28, "stderr": "timed out"})()

    with pytest.raises(fetch_uv.FetchError, match="timed out"):
        fetch_uv.curl("https://example.invalid/uv", tmp_path / "uv", run)

    (command,) = commands
    assert command[0] == "curl"
    assert command[command.index("--max-time") + 1] == str(fetch_uv.DOWNLOAD_LIMIT_S)
    assert "--fail" in command
