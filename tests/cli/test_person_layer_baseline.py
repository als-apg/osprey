"""Pin of every file the build writes for hello-world, demo and a two-person deployment.

Three deployments are built for real: the ``hello-world`` and ``demo`` presets, each
materialized with ``osprey init``, and the checked-in fixture under
``fixtures/person_layer/`` (two people on the ``readonly`` access level, no ``users/``
folder). For each, every file under ``build/`` (the ``.image`` build contexts included)
is recorded as ``{relative path: sha256}``, sorted, beside the image names the
deployment runs. The result is compared with ``golden/person_layer_baseline.json``,
which also records the commit it was taken from.

What does not belong to the build is taken out before hashing, and nothing else:

- the repo's absolute path is replaced by ``<repo>``, and the repo identity derived from
  it (:func:`~osprey.deployment.compose_generator.repo_identity`) by ``<repo-id>``;
- the path of the interpreter running the build, which the build writes into every tool
  server and hook command, is replaced by ``<python>``;
- in every ``.osprey-manifest.json`` the ``creation.osprey_version`` and
  ``creation.timestamp`` fields are dropped, and a ``file_checksums`` entry that is the
  checksum of its file is replaced by that file's recorded digest, so the manifest pins
  the same normalized bytes the map does;
- a DuckDB file is recorded by its contents, every table's rows in order, because the
  file's bytes differ from one write of the same rows to the next;
- the OSPREY version is pinned while each deployment is made and built, the login name
  the build derives the host identity from is pinned, the container runtime the build
  asks the host for is pinned, and the CANOPY payload staging step is skipped as in every
  test build, so neither the commit, the account nor the host running the test moves a
  digest.

Every one of these is listed in the golden's ``excluded`` entry.

A failure means a deployment builds differently than before. A later change to the
golden is a declared delta: the change that makes it names the delta. Regenerate, in
the same change as the code that moved it, then read the diff::

    PYTHONPATH=src:.:packages/osprey-connectors/tests ./.venv/bin/python \\
        tests/cli/test_person_layer_baseline.py
"""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest
import yaml

import osprey
import osprey.cli.build_profile_emit
import osprey.version
from tests._builds import init_project, run_build

pytestmark = pytest.mark.slow

GOLDEN = Path(__file__).parent / "golden" / "person_layer_baseline.json"

#: The checked-in two-person deployment. Copy it before building: a build writes
#: ``build/``, ``var/`` and env files into the repo it builds.
FIXTURE_DIR = Path(__file__).parent / "fixtures" / "person_layer"

#: The deployments the golden records: a bundled preset by name, or the fixture.
FIXTURE = "person-layer-fixture"
DEPLOYMENTS = ("hello-world", "demo", FIXTURE)

#: Placeholders the recorded bytes carry where the build wrote a value of the host.
REPO_PLACEHOLDER = "<repo>"
REPO_ID_PLACEHOLDER = "<repo-id>"
PYTHON_PLACEHOLDER = "<python>"

#: The OSPREY version every deployment is made and built under. ``osprey init`` writes
#: an ``emitted by OSPREY <version>`` line into the files it emits, which the image
#: contexts copy and the profile hash folds.
FIXED_OSPREY_VERSION = "0.0.0+person-layer-baseline"

#: Every place the running version is read from: the package global, and the
#: emitter's own binding of it, taken at import.
_VERSION_READERS = (osprey, osprey.cli.build_profile_emit)

#: The version every image's ``OSPREY_VERSION`` build arg is read from. A dev
#: checkout's running version carries its commit and a dirty tree's date, so
#: unpinned the service compose files would move with both. Pinned here, not
#: through ``get_running_version``, whose answer ``get_release_version`` caches
#: for the rest of the process.
_IMAGE_PIN_VERSION = "get_image_pin_version"

#: The login name the build sees. The host identity is derived from it.
FIXED_LOGIN = "baseline"
_LOGIN_VARIABLES = ("LOGNAME", "USER", "LNAME", "USERNAME")

#: The container runtime the build asks the host for and writes into every render. A
#: runtime that answers one build and not the next (a daemon under load, none on the
#: host) would move ``config.yml`` and its sources map between two builds of one tree.
FIXED_RUNTIME = "docker"
#: Where the build reads the runtime answer: the helper's module, for the callers that
#: import it when they run, and the compose generator's own binding of it.
_RUNTIME_READERS = ("osprey.deployment.runtime_helper", "osprey.deployment.compose_generator")

#: The demo preset's CANOPY payload step stages a prebuilt payload only some hosts
#: have; every test build skips it, and so does every build this golden records.
_CANOPY_PAYLOAD_CHECK = ("OSPREY_CANOPY_PAYLOAD_CHECK", "0")

MANIFEST_NAME = ".osprey-manifest.json"
_CHECKSUM_PREFIX = "sha256:"

#: The fields of each ``.osprey-manifest.json`` left out of its digest.
MANIFEST_EXCLUDED_FIELDS = (("creation", "osprey_version"), ("creation", "timestamp"))

EXCLUDED = (
    f"the repo's absolute path, replaced by {REPO_PLACEHOLDER} in every file",
    f"the repo identity derived from that path, replaced by {REPO_ID_PLACEHOLDER}",
    f"the path of the interpreter running the build, replaced by {PYTHON_PLACEHOLDER}",
    *(f"{MANIFEST_NAME} field {'.'.join(field)}, dropped" for field in MANIFEST_EXCLUDED_FIELDS),
    f"{MANIFEST_NAME} file_checksums entries equal to their file's raw sha256, "
    "replaced by that file's recorded digest",
    "*.duckdb files, recorded by every table's columns and rows instead of the file bytes",
    f"the OSPREY version, pinned to {FIXED_OSPREY_VERSION} while making and building",
    f"the login name the host identity is derived from, pinned to {FIXED_LOGIN}",
    f"the container runtime the build asks the host for, pinned to {FIXED_RUNTIME}",
    f"the CANOPY payload staging step, skipped ({'='.join(_CANOPY_PAYLOAD_CHECK)})",
)


@contextmanager
def pinned_host() -> Iterator[None]:
    """Pin the OSPREY version, the login name, the container runtime and the CANOPY
    payload step for the duration."""
    with pytest.MonkeyPatch.context() as patch:
        for module in _VERSION_READERS:
            patch.setattr(module, "__version__", FIXED_OSPREY_VERSION)
        patch.setattr(osprey.version, _IMAGE_PIN_VERSION, lambda _dev: FIXED_OSPREY_VERSION)
        for variable in _LOGIN_VARIABLES:
            patch.setenv(variable, FIXED_LOGIN)
        for module in _RUNTIME_READERS:
            patch.setattr(
                f"{module}.get_runtime_command",
                lambda _config=None: [FIXED_RUNTIME, "compose"],
            )
        patch.setenv(*_CANOPY_PAYLOAD_CHECK)
        yield


def copy_fixture(parent: Path) -> Path:
    """Copy the two-person fixture deployment to ``parent / "pl"``; return the copy."""
    repo = parent / "pl"
    shutil.copytree(FIXTURE_DIR, repo)
    return repo


def make_deployment(parent: Path, deployment: str) -> Path:
    """Make *deployment* under *parent* and build it, host pinned; return the repo."""
    with pinned_host():
        if deployment == FIXTURE:
            repo = copy_fixture(parent)
        else:
            repo = init_project(parent, deployment, deployment)
        result = run_build(repo)
    assert result.exit_code == 0, result.output
    return repo


def _duckdb_contents(path: Path) -> bytes:
    """Every table's columns and rows, tables by name, rows in order, as JSON text."""
    import duckdb

    contents = []
    with duckdb.connect(str(path), read_only=True) as db:
        tables = [
            row[0]
            for row in db.execute(
                "SELECT table_name FROM information_schema.tables "
                "WHERE table_schema = 'main' ORDER BY table_name"
            ).fetchall()
        ]
        for table in tables:
            columns = [row[1] for row in db.execute(f'PRAGMA table_info("{table}")').fetchall()]
            rows = db.execute(f'SELECT * FROM "{table}" ORDER BY ALL').fetchall()
            contents.append([table, columns, rows])
    return json.dumps(contents, default=str).encode()


class _Normalizer:
    """Turns the bytes of one built repo into the bytes the golden records."""

    def __init__(self, repo: Path) -> None:
        from osprey.deployment.compose_generator import repo_identity

        spellings = {str(repo.resolve()), str(repo.absolute())}
        self._replacements = [
            (spelling.encode(), REPO_PLACEHOLDER.encode())
            for spelling in sorted(spellings, key=len, reverse=True)
        ]
        # A YAML writer quotes an identity that reads as a number (``096780950e46``)
        # and leaves any other bare, so both spellings become the one placeholder.
        identity = repo_identity(repo)
        self._replacements.extend(
            (spelling.encode(), REPO_ID_PLACEHOLDER.encode())
            for spelling in (f'"{identity}"', identity)
        )
        interpreters = {sys.executable, str(Path(sys.executable).resolve())}
        self._replacements.extend(
            (spelling.encode(), PYTHON_PLACEHOLDER.encode())
            for spelling in sorted(interpreters, key=len, reverse=True)
        )

    def bytes(self, data: bytes) -> bytes:
        for old, new in self._replacements:
            data = data.replace(old, new)
        return data


def _manifest_bytes(path: Path, raw: dict[str, str], digests: dict[str, str], prefix: str) -> str:
    """The manifest at *path* with its excluded fields out, as canonical JSON text."""
    document = json.loads(path.read_text(encoding="utf-8"))
    for section, field in MANIFEST_EXCLUDED_FIELDS:
        document.get(section, {}).pop(field, None)
    checksums = document.get("file_checksums")
    if isinstance(checksums, dict):
        for name, value in checksums.items():
            key = f"{prefix}{name}"
            if key in raw and value == f"{_CHECKSUM_PREFIX}{raw[key]}":
                checksums[name] = f"{_CHECKSUM_PREFIX}{digests[key]}"
    return json.dumps(document, sort_keys=True, indent=1)


def tree_digests(repo: Path) -> dict[str, str]:
    """``{path relative to build/: sha256}`` of every file under *repo*'s ``build/``, sorted."""
    build = repo / "build"
    normalizer = _Normalizer(repo)
    files = sorted(p for p in build.rglob("*") if p.is_file())
    raw: dict[str, str] = {}
    digests: dict[str, str] = {}
    manifests = []
    for path in files:
        rel = path.relative_to(build).as_posix()
        if path.name == MANIFEST_NAME:
            manifests.append((rel, path))
            continue
        data = path.read_bytes()
        raw[rel] = hashlib.sha256(data).hexdigest()
        if path.suffix == ".duckdb":
            data = _duckdb_contents(path)
        digests[rel] = hashlib.sha256(normalizer.bytes(data)).hexdigest()
    for rel, path in manifests:
        prefix = rel[: -len(MANIFEST_NAME)]
        text = _manifest_bytes(path, raw, digests, prefix)
        digests[rel] = hashlib.sha256(normalizer.bytes(text.encode())).hexdigest()
    return dict(sorted(digests.items()))


def image_names(repo: Path) -> dict[str, Any]:
    """The image build contexts under ``build/.image`` and the image each card runs."""
    from osprey.deployment.web_terminals.roster import resolve_cards
    from osprey.utils.workspace import IMAGE_DIR_NAME

    build = repo / "build"
    contexts = sorted(p.name for p in (build / IMAGE_DIR_NAME).iterdir() if p.is_dir())
    config = yaml.safe_load((build / "config.yml").read_text(encoding="utf-8"))
    web_terminals = (config.get("modules") or {}).get("web_terminals") or {}
    cards = {}
    if web_terminals.get("enabled"):
        cards = {
            card["name"]: card["image"]
            for card in resolve_cards(
                web_terminals,
                config.get("registry") or {},
                strict=True,
                project_name=config["project_name"],
            )
        }
    return {"contexts": contexts, "cards": dict(sorted(cards.items()))}


def record(repo: Path) -> dict[str, Any]:
    """What the golden records of one built deployment."""
    return {"images": image_names(repo), "files": tree_digests(repo)}


def load_golden() -> dict[str, Any]:
    return json.loads(GOLDEN.read_text(encoding="utf-8"))


def _differences(golden: dict[str, str], live: dict[str, str]) -> list[str]:
    lines = []
    for path in sorted(golden.keys() | live.keys()):
        if path not in live:
            lines.append(f"missing  {path}")
        elif path not in golden:
            lines.append(f"added    {path}")
        elif golden[path] != live[path]:
            lines.append(f"changed  {path}")
    return lines


@pytest.fixture(scope="module")
def observed(tmp_path_factory: pytest.TempPathFactory) -> dict[str, dict[str, Any]]:
    """Each deployment made and built once, as the golden records it."""
    return {
        deployment: record(
            make_deployment(tmp_path_factory.mktemp(f"baseline-{deployment}"), deployment)
        )
        for deployment in DEPLOYMENTS
    }


def test_a_quoted_repo_identity_normalizes_as_a_bare_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import osprey.deployment.compose_generator as compose_generator

    monkeypatch.setattr(compose_generator, "repo_identity", lambda _repo: "096780950e46")
    normalizer = _Normalizer(tmp_path)
    assert normalizer.bytes(b'id: "096780950e46"') == normalizer.bytes(b"id: 096780950e46")
    assert normalizer.bytes(b"id: 096780950e46") == f"id: {REPO_ID_PLACEHOLDER}".encode()


def test_the_golden_names_its_base_and_its_exclusions() -> None:
    golden = load_golden()
    assert len(golden["base_sha"]) == 40
    assert golden["excluded"] == list(EXCLUDED)
    assert set(golden["deployments"]) == set(DEPLOYMENTS)


def test_the_fixture_is_two_people_on_readonly_without_person_files() -> None:
    assert not (FIXTURE_DIR / "users").exists()
    profile = yaml.safe_load((FIXTURE_DIR / "profile.yml").read_text(encoding="utf-8"))
    people = profile["config"]["modules.web_terminals.users"]
    assert [(p["name"], p["tier"]) for p in people] == [
        ("alice", "readonly"),
        ("bob", "readonly"),
    ]
    assert sorted(p.name for p in (FIXTURE_DIR / "tiers").iterdir()) == ["readonly.yml"]


@pytest.mark.parametrize("deployment", DEPLOYMENTS)
def test_the_build_tree_equals_the_golden(observed, deployment: str) -> None:
    golden = load_golden()["deployments"][deployment]["files"]
    differences = _differences(golden, observed[deployment]["files"])
    assert not differences, (
        f"{len(differences)} file(s) of the {deployment} build differ from the golden:\n"
        + "\n".join(differences[:20])
    )


@pytest.mark.parametrize("deployment", DEPLOYMENTS)
def test_the_image_names_equal_the_golden(observed, deployment: str) -> None:
    golden = load_golden()["deployments"][deployment]["images"]
    assert observed[deployment]["images"] == golden


def _regenerate() -> None:
    """Overwrite the golden from fresh builds of the checked-out commit."""
    root = Path(__file__).resolve().parents[2]
    base_sha = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=root, check=True, capture_output=True, text=True
    ).stdout.strip()
    deployments = {}
    for deployment in DEPLOYMENTS:
        with tempfile.TemporaryDirectory() as parent:
            deployments[deployment] = record(make_deployment(Path(parent), deployment))
    golden = {"base_sha": base_sha, "excluded": list(EXCLUDED), "deployments": deployments}
    GOLDEN.parent.mkdir(parents=True, exist_ok=True)
    GOLDEN.write_text(json.dumps(golden, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {GOLDEN}")


if __name__ == "__main__":
    _regenerate()
