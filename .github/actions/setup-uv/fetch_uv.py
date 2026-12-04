"""Fetch the newest uv into the runner's tool cache, bounded and retried.

Run by the ``setup-uv`` action of this directory, ahead of astral-sh/setup-uv.
That action looks a version up in the tool cache before it downloads it, and
its download has no time limit; an archive placed here first is the one it
uses. The version placed is written to ``GITHUB_OUTPUT`` as ``version``.

Every download is a ``curl`` limited to :data:`DOWNLOAD_LIMIT_S`, and the whole
fetch (manifest, archive, checksum, unpacking) is made up to :data:`ATTEMPTS`
times. The names follow astral-sh/setup-uv: the manifest it reads, the mirror
it downloads from, and the tool cache layout of ``@actions/tool-cache``
(``<root>/uv/<version>/<arch>`` beside an ``<arch>.complete`` marker).
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import tarfile
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

MANIFEST_URL = "https://releases.astral.sh/github/versions/main/v1/uv.ndjson"
RELEASES_PREFIX = "https://github.com/astral-sh/uv/releases/download/"
MIRROR_PREFIX = "https://releases.astral.sh/github/uv/releases/download/"
TOOL_NAME = "uv"

#: How many times the whole fetch is made before the step fails.
ATTEMPTS = 3
#: Seconds one download may take.
DOWNLOAD_LIMIT_S = 60

_ARCHES = {"x86_64": "x86_64", "amd64": "x86_64", "arm64": "aarch64", "aarch64": "aarch64"}
_SYSTEMS = {"Linux": "unknown-linux-gnu", "Darwin": "apple-darwin"}

Download = Callable[[str, Path], None]


class FetchError(Exception):
    """One attempt at the fetch failed."""


def curl(url: str, destination: Path, run: Callable[..., Any] = subprocess.run) -> None:
    """Download *url* to *destination* within :data:`DOWNLOAD_LIMIT_S`, by *run*."""
    command = [
        "curl",
        "--fail",
        "--silent",
        "--show-error",
        "--location",
        "--max-time",
        str(DOWNLOAD_LIMIT_S),
        "--output",
        str(destination),
        url,
    ]
    completed = run(command, check=False, capture_output=True, text=True)
    if completed.returncode != 0:
        raise FetchError(f"{url}: {completed.stderr.strip() or completed.returncode}")


def target(machine: str, system: str) -> tuple[str, str]:
    """The (architecture, platform) setup-uv names this runner by."""
    try:
        return _ARCHES[machine.lower()], _SYSTEMS[system]
    except KeyError:
        raise SystemExit(f"no uv archive is known for {machine} {system}") from None


def newest_artifact(manifest: Path, arch: str, system: str) -> tuple[str, str, str]:
    """The newest version in *manifest* with its archive's URL and SHA-256.

    The manifest holds one version per line, newest first.
    """
    with manifest.open(encoding="utf-8") as lines:
        first = lines.readline()
    try:
        entry = json.loads(first)
        version = entry["version"]
        for artifact in entry["artifacts"]:
            if (
                artifact["platform"] == f"{arch}-{system}"
                and artifact.get("variant", "default") == "default"
                and artifact["archive_format"] == "tar.gz"
            ):
                return version, artifact["url"], artifact["sha256"]
    except (ValueError, KeyError, TypeError) as exc:
        raise FetchError(f"the versions manifest could not be read: {exc!r}") from None
    raise FetchError(f"the versions manifest names no archive of {version} for {arch}-{system}")


def mirrored(url: str) -> str:
    """*url* on the mirror setup-uv downloads from."""
    if url.startswith(RELEASES_PREFIX):
        return MIRROR_PREFIX + url[len(RELEASES_PREFIX) :]
    return url


def fetch_once(download: Download, tool_cache: Path, arch: str, system: str, work: Path) -> str:
    """Place the newest uv in *tool_cache*; the version placed."""
    manifest = work / "uv.ndjson"
    download(MANIFEST_URL, manifest)
    version, url, sha256 = newest_artifact(manifest, arch, system)
    home = tool_cache / TOOL_NAME / version / arch
    marker = home.with_name(f"{arch}.complete")
    if marker.exists() and home.is_dir():
        return version
    archive = work / "uv.tar.gz"
    download(mirrored(url), archive)
    found = hashlib.sha256(archive.read_bytes()).hexdigest()
    if found != sha256:
        raise FetchError(f"the archive of uv {version} has SHA-256 {found}, not {sha256}")
    folder = f"uv-{arch}-{system}"
    staged = work / "staged"
    staged.mkdir()
    try:
        with tarfile.open(archive) as tar:
            for name in ("uv", "uvx"):
                member = tar.extractfile(f"{folder}/{name}")
                if member is None:
                    raise FetchError(f"the archive of uv {version} holds no file {folder}/{name}")
                (staged / name).write_bytes(member.read())
                (staged / name).chmod(0o755)
    except (tarfile.TarError, KeyError, OSError) as exc:
        raise FetchError(f"the archive of uv {version} could not be unpacked: {exc}") from None
    shutil.rmtree(home, ignore_errors=True)
    home.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(staged, home)
    marker.write_text("", encoding="utf-8")
    return version


def fetch(download: Download, tool_cache: Path, arch: str, system: str) -> str:
    """:func:`fetch_once`, made again after a failure, :data:`ATTEMPTS` times at most."""
    for attempt in range(1, ATTEMPTS + 1):
        with tempfile.TemporaryDirectory() as work:
            try:
                return fetch_once(download, tool_cache, arch, system, Path(work))
            except FetchError as exc:
                print(f"attempt {attempt} of {ATTEMPTS}: {exc}", file=sys.stderr)
    raise SystemExit(f"uv could not be fetched in {ATTEMPTS} attempts")


def main() -> int:
    arch, system = target(platform.machine(), platform.system())
    version = fetch(curl, Path(os.environ["RUNNER_TOOL_CACHE"]), arch, system)
    with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as output:
        output.write(f"version={version}\n")
    print(f"uv {version} is in the tool cache")
    return 0


if __name__ == "__main__":
    sys.exit(main())
