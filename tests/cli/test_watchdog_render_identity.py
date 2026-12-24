"""With no watchdog on, a build renders what it rendered before the feature.

The whole ``build/`` tree is compared by file list and content hash: a disabled
``watchdogs:`` block against no block at all, both from this checkout.

Every render runs in its own process from the source tree it is about, at one repo
path, so a difference between two snapshots can only come from the sources or the
profile.

Volatile content, left out of the comparison:

- The image context's copy of the repo's source zone, ``.image/<project>/profile.yml``
  and ``.image/<project>/agent/watchdogs/``: the operator's own files, verbatim, which
  differ between a repo with a block and one without because the repo itself does.
  The image's ``build/`` is outside this and compared like the rest.
- In ``.osprey-manifest.json``: the render's timestamp, the profile fingerprint and
  the ``watchdogs`` source digest, which restate the same source; and the checksums
  of the allowlisted hooks, whose files are compared themselves.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import yaml

from osprey.settings_sources import SETTINGS_SOURCES_FILENAME, WATCHDOGS_OFF_SECTION
from tests._preset_data import bundle_source_root

ROOT = Path(__file__).resolve().parents[2]
BUILT_HOOKS = ".claude/hooks"

SOURCE_ZONE_COPIES = (".image/w/profile.yml", ".image/w/agent/watchdogs/")
MANIFEST_NAME = ".osprey-manifest.json"
VOLATILE_MANIFEST_KEYS = frozenset({"timestamp", "preset_hash", "watchdogs"})

#: The hooks whose checksums the manifest comparison leaves out: hook file, then the
#: line an earlier render had and the line the current one has.
ALLOWED_CHANGES = {
    "osprey_writes_check.py": (
        "_target_state.write_verdict(section",
        "_target_state.execution_verdict(section",
    ),
}
PROFILE: dict[str, Any] = {
    "name": "w",
    "project_name": "w",
    "provider": "anthropic",
    "model": "claude-haiku-4-5",
    "channel_finder_mode": "hierarchical",
    "hooks": ["approval", "turn-state", "memory-guard", "writes-check"],
    "config": {
        "control_system.type": "virtual_accelerator",
        "control_system.connector.virtual_accelerator.serving": "in_process",
        "archiver.type": "mock_archiver",
        "approval.enabled": False,
        "approval.default_policy": "always",
        "hooks.debug": False,
    },
}

DECISION = {
    "engine": "decision",
    "threshold": 0.5,
    "options": [
        {"id": "risky", "text": "A risky prompt", "flag": True},
        {"id": "routine", "text": "A routine prompt", "flag": False},
    ],
}
AGENT = {"engine": "agent", "tools": ["Read"], "timeout_s": 30}

RENDER = """
import sys
from pathlib import Path

import osprey
from osprey.cli.build_cmd import build

source = Path(sys.argv[1]).resolve()
if source not in Path(osprey.__file__).resolve().parents:
    sys.exit(f"rendering from {osprey.__file__}, not {source}")
build.main(["--repo", sys.argv[2], "--skip-deps", "--skip-lifecycle"])
"""


def _write_repo(repo: Path, block: dict[str, Any] | None) -> None:
    """Point *repo* at the profile with *block*, with the source each entry names."""
    shutil.rmtree(repo / "agent" / "watchdogs", ignore_errors=True)
    profile = dict(PROFILE)
    if block is not None:
        profile["watchdogs"] = block
        for name in block:
            directory = repo / "agent" / "watchdogs" / name
            directory.mkdir(parents=True)
            (directory / "instructions.md").write_text(f"Judge as {name}.\n", encoding="utf-8")
    (repo / "profile.yml").write_text(yaml.safe_dump(profile, sort_keys=False), encoding="utf-8")


def _stable_manifest(content: bytes) -> bytes:
    """A provenance manifest without its volatile keys, in a canonical form."""

    def stable(value: Any) -> Any:
        if isinstance(value, dict):
            return {
                key: stable(item)
                for key, item in value.items()
                if key not in VOLATILE_MANIFEST_KEYS
                and not (key.startswith(BUILT_HOOKS) and Path(key).name in ALLOWED_CHANGES)
            }
        return value

    return json.dumps(stable(json.loads(content)), sort_keys=True).encode()


def _render(source: Path, repo: Path, block: dict[str, Any] | None) -> dict[str, str]:
    """Render *repo* with the framework in *source*; path to content hash, no volatiles."""
    _write_repo(repo, block)
    for derived in ("build", "var"):
        shutil.rmtree(repo / derived, ignore_errors=True)
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(source / "src"), str(source / "packages/osprey-connectors/src")]
    )
    done = subprocess.run(
        [sys.executable, "-c", RENDER, str(source), str(repo)],
        cwd=repo,
        env=env,
        capture_output=True,
        text=True,
    )
    assert done.returncode == 0, f"{done.stdout}\n{done.stderr}"
    return _snapshot(repo / "build")


def _snapshot(build: Path) -> dict[str, str]:
    """The render under *build*: path to content hash, no volatiles."""
    snapshot = {}
    for path in sorted(build.rglob("*")):
        relative = path.relative_to(build).as_posix()
        if path.is_file() and not relative.startswith(SOURCE_ZONE_COPIES):
            content = path.read_bytes()
            if path.name == MANIFEST_NAME:
                content = _stable_manifest(content)
            snapshot[relative] = hashlib.sha256(content).hexdigest()
    return snapshot


def _differing(left: dict[str, str], right: dict[str, str]) -> list[str]:
    return sorted(path for path in left.keys() | right.keys() if left.get(path) != right.get(path))


@pytest.fixture(scope="module")
def repo(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("identity") / "repo"
    path.mkdir()
    shutil.copytree(bundle_source_root("hello_world"), path, dirs_exist_ok=True)
    return path


@pytest.fixture(scope="module")
def no_block(repo: Path) -> dict[str, str]:
    return _render(ROOT, repo, None)


def _strip_the_section(build: Path) -> set[str]:
    """Rewrite every sources file without its section, as the build wrote it before.

    Each manifest that checksums a rewritten file is given the new checksum, so a
    manifest's digest moves only by what the section moved. Returns the
    ``build/``-relative paths of the sources files that held a section.
    """
    renamed: dict[str, str] = {}
    held = set()
    for path in sorted(build.rglob(SETTINGS_SOURCES_FILENAME)):
        before = path.read_bytes()
        document = json.loads(before)
        if WATCHDOGS_OFF_SECTION not in document:
            continue
        del document[WATCHDOGS_OFF_SECTION]
        after = (json.dumps(document, indent=2, sort_keys=True) + "\n").encode("utf-8")
        path.write_bytes(after)
        renamed[f"sha256:{hashlib.sha256(before).hexdigest()}"] = (
            f"sha256:{hashlib.sha256(after).hexdigest()}"
        )
        held.add(path.relative_to(build).as_posix())
    for manifest in build.rglob(MANIFEST_NAME):
        document = json.loads(manifest.read_text(encoding="utf-8"))
        checksums = document.get("file_checksums")
        if not isinstance(checksums, dict):
            continue
        moved = {name: renamed[value] for name, value in checksums.items() if value in renamed}
        if moved:
            checksums.update(moved)
            manifest.write_text(json.dumps(document, indent=2), encoding="utf-8")
    return held


def test_a_disabled_block_renders_what_no_block_renders(
    repo: Path, no_block: dict[str, str]
) -> None:
    """Apart from naming the switched-off watchdogs, a disabled block renders nothing.

    The one stated difference is each render's ``watchdogs_off`` section of its
    sources file and the manifest that checksums that file; with the section
    taken out, every byte is the no-block render's.
    """
    disabled = _render(
        ROOT,
        repo,
        {
            "idle-decision": {**DECISION, "enabled": False},
            "idle-agent": {**AGENT, "enabled": False},
        },
    )
    build = repo / "build"
    for sources in build.rglob(SETTINGS_SOURCES_FILENAME):
        section = json.loads(sources.read_text(encoding="utf-8"))[WATCHDOGS_OFF_SECTION]
        assert sorted(section) == ["idle-agent", "idle-decision"], sources
    held = _strip_the_section(build)
    assert held
    assert _differing(no_block, disabled) == sorted(
        held | {(Path(path).parent / MANIFEST_NAME).as_posix().removeprefix("./") for path in held}
    )
    assert _differing(no_block, _snapshot(build)) == []


def test_the_comparison_sees_an_enabled_watchdog(repo: Path, no_block: dict[str, str]) -> None:
    enabled = _render(ROOT, repo, {"live": {**DECISION, "enabled": True}})
    changed = _differing(no_block, enabled)
    assert "config.yml" in changed
    assert f"{BUILT_HOOKS}/osprey_watchdog_trigger.py" in changed
    assert "watchdogs/live/instructions.md" in changed
