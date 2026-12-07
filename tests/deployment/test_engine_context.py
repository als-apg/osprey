"""The engine packages a declaration stages into the VA image's build context."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tomllib
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

import osprey
from osprey.deployment import engine_context, lock_constraints
from osprey.deployment.compose_generator import (
    stage_va_image_context,
    va_context_dev_wheel_staged,
)
from osprey.deployment.engine_context import (
    ENGINE_PACKAGES_DIR,
    stage_engine_packages,
)
from osprey.deployment.members import WORKSPACE_MEMBERS
from osprey_facility.engine_packages import DECLARATION_FILE, read_declaration
from osprey_facility.errors import FacilityBuildError

REPO_ROOT = Path(__file__).resolve().parents[2]
VA_SERVICE_DIR = Path(osprey.__file__).parent / "templates" / "services" / "virtual_accelerator"
#: The engine package's distribution and import names: a workspace member the
#: framework does not ship with.
ENGINE_NAMES = ("osprey-pyorbit", "osprey_pyorbit")

#: The commit time of the declaration in every committed fixture.
_COMMITTED = datetime(2026, 11, 20, 12, 30, 15, tzinfo=UTC)

_DECLARATION = """\
packages:
  - path: engines/tao
    system:
      build: [gfortran]
      run: [libgfortran5]
  - wheel: wheels/eng-1.0-py3-none-any.whl
  - requirement: pytao==0.4.1
"""

_DYNAMIC_PYPROJECT = """\
[build-system]
requires = ["setuptools", "setuptools-scm"]
build-backend = "setuptools.build_meta"

[project]
name = "Tao_Engine"
dynamic = ["version"]
"""


def _git(cwd: Path, *args: str, when: datetime = _COMMITTED) -> str:
    stamp = when.strftime("%Y-%m-%dT%H:%M:%S+00:00")
    env = {
        **{k: v for k, v in os.environ.items() if not k.startswith("GIT_")},
        "GIT_AUTHOR_DATE": stamp,
        "GIT_COMMITTER_DATE": stamp,
        "GIT_AUTHOR_NAME": "t",
        "GIT_AUTHOR_EMAIL": "t@example.invalid",
        "GIT_COMMITTER_NAME": "t",
        "GIT_COMMITTER_EMAIL": "t@example.invalid",
        "GIT_CONFIG_NOSYSTEM": "1",
        "HOME": str(cwd),
    }
    done = subprocess.run(
        ["git", *args], cwd=cwd, env=env, capture_output=True, text=True, check=True
    )
    return done.stdout


def _write_tree(root: Path, *, pyproject: str = _DYNAMIC_PYPROJECT) -> None:
    (root / DECLARATION_FILE).parent.mkdir(parents=True, exist_ok=True)
    (root / DECLARATION_FILE).write_text(_DECLARATION)
    package = root / "engines" / "tao"
    (package / "tao_engine").mkdir(parents=True)
    (package / "pyproject.toml").write_text(pyproject)
    (package / "tao_engine" / "__init__.py").write_text("NAME = 'tao'\n")
    script = package / "run.sh"
    script.write_text("#!/bin/sh\necho tao\n")
    script.chmod(0o755)
    (root / "wheels").mkdir()
    (root / "wheels" / "eng-1.0-py3-none-any.whl").write_bytes(b"PK\x03\x04 wheel bytes")


@pytest.fixture
def origin(tmp_path: Path) -> Path:
    """A committed machine repository: declaration at a fixed time, then tagged."""
    root = tmp_path / "origin"
    root.mkdir()
    _git(root, "init", "-q", "-b", "main")
    _write_tree(root)
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", "declare")
    _git(root, "tag", "v1.2.0")
    (root / "engines" / "tao" / "tao_engine" / "solve.py").write_text("X = 1\n")
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", "more", when=_COMMITTED + timedelta(days=2))
    (root / "README").write_text("unrelated\n")
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", "even more", when=_COMMITTED + timedelta(days=3))
    return root


def _clone(origin: Path, where: Path, *extra: str) -> Path:
    subprocess.run(
        ["git", "clone", "-q", *extra, f"file://{origin}", str(where)],
        check=True,
        capture_output=True,
    )
    return where


def _tree_bytes(root: Path) -> dict[str, tuple[bytes, int]]:
    return {
        path.relative_to(root).as_posix(): (path.read_bytes(), path.stat().st_mode & 0o777)
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def _expected_cutoff() -> str:
    return (_COMMITTED - timedelta(days=7)).strftime("%Y-%m-%dT%H:%M:%SZ")


# --- the staged layout -------------------------------------------------------------------


def test_stages_the_layout_from_a_committed_declaration(origin, tmp_path):
    declaration = read_declaration(origin)
    context = tmp_path / "context"
    staged = stage_engine_packages(context, declaration, stamps=tmp_path / "stamps")

    root = context / ENGINE_PACKAGES_DIR
    assert staged is not None and staged.path == root
    assert sorted(p.name for p in root.iterdir()) == [
        "declaration.json",
        "digest",
        "exclude-newer",
        "src",
        "wheels",
    ]
    assert (root / "exclude-newer").read_text() == _expected_cutoff()
    assert staged.cutoff == _expected_cutoff()
    assert staged.cutoff_source == "commit"
    assert (root / "digest").read_text() == declaration.digest(cutoff=_expected_cutoff())
    assert staged.digest == declaration.digest(cutoff=_expected_cutoff())
    assert (root / "wheels" / "eng-1.0-py3-none-any.whl").read_bytes() == (
        b"PK\x03\x04 wheel bytes"
    )
    src = root / "src" / "0-tao"
    assert (src / "pyproject.toml").is_file()
    assert (src / "tao_engine" / "solve.py").is_file()
    assert (src / "run.sh").stat().st_mode & 0o111
    assert not (tmp_path / "stamps").exists(), "a committed declaration stamps nothing"


def test_declaration_json_is_normalised_with_the_vcs_version(origin, tmp_path):
    staged = stage_engine_packages(
        tmp_path / "context", read_declaration(origin), stamps=tmp_path / "stamps"
    )
    document = json.loads((staged.path / "declaration.json").read_text())
    assert document == {
        "source": DECLARATION_FILE,
        "packages": [
            {
                "form": "path",
                "spec": "engines/tao",
                "name": "tao-engine",
                "version": "1.2.0.post2",
                "src": "src/0-tao",
                "system": {"build": ["gfortran"], "run": ["libgfortran5"]},
            },
            {
                "form": "wheel",
                "spec": "wheels/eng-1.0-py3-none-any.whl",
                "file": "wheels/eng-1.0-py3-none-any.whl",
                "system": {"build": [], "run": []},
            },
            {
                "form": "requirement",
                "spec": "pytao==0.4.1",
                "system": {"build": [], "run": []},
            },
        ],
    }


def test_a_version_on_the_tag_carries_no_distance(origin, tmp_path):
    _git(origin, "tag", "v1.3.0")
    staged = stage_engine_packages(
        tmp_path / "context", read_declaration(origin), stamps=tmp_path / "stamps"
    )
    document = json.loads((staged.path / "declaration.json").read_text())
    assert document["packages"][0]["version"] == "1.3.0"


def test_a_static_version_is_read_without_git(tmp_path):
    root = tmp_path / "tree"
    root.mkdir()
    _write_tree(
        root,
        pyproject='[project]\nname = "tao-engine"\nversion = "0.9.1"\n',
    )
    staged = stage_engine_packages(
        tmp_path / "context", read_declaration(root), stamps=tmp_path / "stamps"
    )
    document = json.loads((staged.path / "declaration.json").read_text())
    assert document["packages"][0]["version"] == "0.9.1"


def test_vcs_metadata_and_bytecode_stay_out_of_the_source_copy(origin, tmp_path):
    package = origin / "engines" / "tao"
    (package / "__pycache__").mkdir()
    (package / "__pycache__" / "x.cpython-311.pyc").write_bytes(b"\0")
    (package / "tao_engine" / "__pycache__").mkdir()
    (package / "tao_engine" / "__pycache__" / "y.pyc").write_bytes(b"\0")
    (package / "tao_engine" / ".git").mkdir()
    (package / "tao_engine" / ".git" / "HEAD").write_text("ref: refs/heads/main\n")
    (package / ".gitignore").write_text("build/\n")
    staged = stage_engine_packages(
        tmp_path / "context", read_declaration(origin), stamps=tmp_path / "stamps"
    )
    files = set(_tree_bytes(staged.path / "src" / "0-tao"))
    assert not any("__pycache__" in f for f in files)
    assert not any(".git/" in f for f in files)
    assert ".gitignore" in files


def test_wheels_never_land_at_the_context_root(origin, tmp_path):
    context = tmp_path / "context"
    stage_engine_packages(context, read_declaration(origin), stamps=tmp_path / "stamps")
    assert not list(context.glob("*.whl"))
    assert not va_context_dev_wheel_staged(context)


# --- determinism -------------------------------------------------------------------------


def test_two_hosts_with_an_unchanged_committed_declaration_stage_identical_bytes(
    origin, tmp_path, monkeypatch
):
    host_a = _clone(origin, tmp_path / "host-a")
    host_b = _clone(origin, tmp_path / "host-b")
    # The second host is a later, different checkout: other mtimes, its own
    # bytecode, a different user cache.
    (host_b / "engines" / "tao" / "tao_engine" / "__pycache__").mkdir()
    (host_b / "engines" / "tao" / "tao_engine" / "__pycache__" / "z.pyc").write_bytes(b"1")
    os.utime(host_b / "engines" / "tao" / "pyproject.toml", (0, 0))

    staged_a = stage_engine_packages(
        tmp_path / "ctx-a", read_declaration(host_a), stamps=tmp_path / "stamps-a"
    )
    monkeypatch.setenv("TZ", "Pacific/Auckland")
    staged_b = stage_engine_packages(
        tmp_path / "ctx-b", read_declaration(host_b), stamps=tmp_path / "stamps-b"
    )

    assert _tree_bytes(staged_a.path) == _tree_bytes(staged_b.path)
    assert staged_a.digest == staged_b.digest
    assert staged_a.cutoff_source == staged_b.cutoff_source == "commit"


def test_restaging_replaces_an_earlier_context(origin, tmp_path):
    context = tmp_path / "context"
    stale = context / ENGINE_PACKAGES_DIR / "src" / "9-gone"
    stale.mkdir(parents=True)
    (stale / "old.py").write_text("")
    first = stage_engine_packages(context, read_declaration(origin), stamps=tmp_path / "s")
    assert not stale.exists()
    before = _tree_bytes(first.path)
    second = stage_engine_packages(context, read_declaration(origin), stamps=tmp_path / "s")
    assert _tree_bytes(second.path) == before


# --- the cutoff's fallback ---------------------------------------------------------------


def _stamped(staged, stamps: Path) -> None:
    assert staged.cutoff_source == "stamp"
    stamp_files = list(stamps.iterdir())
    assert len(stamp_files) == 1
    assert stamp_files[0].read_text() == staged.cutoff
    datetime.strptime(staged.cutoff, "%Y-%m-%dT%H:%M:%SZ")


def test_a_shallow_clone_without_the_tag_refuses_an_unversioned_package(origin, tmp_path):
    shallow = _clone(origin, tmp_path / "shallow", "--depth", "1")
    with pytest.raises(FacilityBuildError, match="engines/tao"):
        # the tag is out of sight and the package has no static version
        stage_engine_packages(tmp_path / "ctx", read_declaration(shallow), stamps=tmp_path / "s")


def test_a_shallow_clone_with_a_fallback_version_stamps_once(origin, tmp_path):
    pyproject = origin / "engines" / "tao" / "pyproject.toml"
    pyproject.write_text(_DYNAMIC_PYPROJECT + '\n[tool.setuptools_scm]\nfallback_version = "1.2"\n')
    _git(origin, "commit", "-q", "-am", "fallback", when=_COMMITTED + timedelta(days=4))
    shallow = _clone(origin, tmp_path / "shallow", "--depth", "1")
    stamps = tmp_path / "stamps"
    context = tmp_path / "build" / "services" / "virtual_accelerator"

    first = stage_engine_packages(context, read_declaration(shallow), stamps=stamps)
    _stamped(first, stamps)
    document = json.loads((first.path / "declaration.json").read_text())
    assert document["packages"][0]["version"] == "1.2"

    shutil.rmtree(tmp_path / "build")  # the swap replaces build/; the stamp survives
    second = stage_engine_packages(context, read_declaration(shallow), stamps=stamps)
    assert second.cutoff == first.cutoff
    assert _tree_bytes(second.path) == _tree_bytes(first.path)


def test_a_tree_outside_git_stamps_and_refuses_an_unversioned_package_by_name(tmp_path):
    root = tmp_path / "tree"
    root.mkdir()
    _write_tree(root)
    with pytest.raises(FacilityBuildError) as caught:
        stage_engine_packages(tmp_path / "ctx", read_declaration(root), stamps=tmp_path / "s")
    message = str(caught.value)
    assert "engines/tao" in message and "tao-engine" in message


def test_without_git_the_cutoff_is_stamped(origin, tmp_path, monkeypatch):
    pyproject = origin / "engines" / "tao" / "pyproject.toml"
    pyproject.write_text('[project]\nname = "tao-engine"\nversion = "2.0"\n')
    empty = tmp_path / "no-git-bin"
    empty.mkdir()
    monkeypatch.setenv("PATH", str(empty))
    stamps = tmp_path / "stamps"
    staged = stage_engine_packages(tmp_path / "ctx", read_declaration(origin), stamps=stamps)
    _stamped(staged, stamps)
    assert staged.digest == read_declaration(origin).digest(cutoff=staged.cutoff)


def test_an_uncommitted_declaration_change_stamps(origin, tmp_path):
    (origin / DECLARATION_FILE).write_text(_DECLARATION + "  - requirement: other==1.0\n")
    stamps = tmp_path / "stamps"
    staged = stage_engine_packages(tmp_path / "ctx", read_declaration(origin), stamps=stamps)
    _stamped(staged, stamps)


def test_a_stamp_is_keyed_by_the_declaration(origin, tmp_path):
    stamps = tmp_path / "stamps"
    pyproject = origin / "engines" / "tao" / "pyproject.toml"
    pyproject.write_text('[project]\nname = "tao-engine"\nversion = "2.0"\n')
    root = tmp_path / "copy"
    shutil.copytree(origin, root, ignore=shutil.ignore_patterns(".git"))
    stage_engine_packages(tmp_path / "a", read_declaration(root), stamps=stamps)
    (root / "engines" / "tao" / "extra.py").write_text("")
    stage_engine_packages(tmp_path / "b", read_declaration(root), stamps=stamps)
    assert len(list(stamps.iterdir())) == 2


def test_the_default_stamp_directory_is_outside_any_build_tree(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    assert engine_context.cutoff_stamp_dir() == tmp_path / "cache" / "osprey" / "engine-cutoffs"


# --- no declaration, and the VA producer -------------------------------------------------


def test_no_declaration_stages_nothing_and_clears_a_stale_staging(tmp_path):
    context = tmp_path / "context"
    (context / ENGINE_PACKAGES_DIR).mkdir(parents=True)
    assert stage_engine_packages(context, None) is None
    assert not (context / ENGINE_PACKAGES_DIR).exists()


def test_the_va_producer_stages_the_declaration(origin, tmp_path, monkeypatch):
    monkeypatch.setattr(engine_context, "cutoff_stamp_dir", lambda: tmp_path / "stamps")
    context = stage_va_image_context(
        tmp_path / "va", dev_mode=False, declaration=read_declaration(origin)
    )
    root = context / ENGINE_PACKAGES_DIR
    assert (root / "digest").read_text() == read_declaration(origin).digest(
        cutoff=_expected_cutoff()
    )
    stage_va_image_context(tmp_path / "va", dev_mode=False, declaration=None)
    assert not root.exists()


def test_the_declaration_threads_from_prepare_compose_files_to_the_producer():
    import inspect

    from osprey.deployment import compose_generator

    for function in (
        compose_generator.prepare_compose_files,
        compose_generator.setup_build_dir,
        compose_generator._incremental_setup_build_dir,
    ):
        parameter = inspect.signature(function).parameters["declaration"]
        assert parameter.default is None


# --- a deployment that declares no engine -------------------------------------------------


def _names_the_engine(text: str) -> bool:
    return any(name in text.lower() for name in ENGINE_NAMES)


def test_without_engines_yaml_the_va_context_is_the_service_files_alone(tmp_path):
    """A machine tree with no declaration stages exactly the VA service's files,
    byte for byte, and nothing in the context names the engine package."""
    machine = tmp_path / "machine"
    (machine / DECLARATION_FILE).parent.mkdir(parents=True)
    declaration = read_declaration(machine)
    assert declaration is None

    context = stage_va_image_context(
        tmp_path / "va", dev_mode=False, declaration=declaration, source_dir=str(VA_SERVICE_DIR)
    )
    expected = {
        name: blob for name, blob in _tree_bytes(VA_SERVICE_DIR).items() if not name.endswith(".j2")
    }
    assert _tree_bytes(context) == expected
    assert not (context / ENGINE_PACKAGES_DIR).exists()
    assert not va_context_dev_wheel_staged(context)
    for name, (blob, _) in _tree_bytes(context).items():
        assert not _names_the_engine(name), name
        assert not _names_the_engine(blob.decode("utf-8", "replace")), name


@pytest.fixture
def constraint_export() -> Iterator[str]:
    if lock_constraints.find_uv() is None:
        pytest.skip("uv is not on PATH")
    lock_constraints.reset_export_cache()
    try:
        yield lock_constraints.export_lock_constraints(REPO_ROOT)
    finally:
        lock_constraints.reset_export_cache()


def test_the_constraint_export_names_no_engine_package(constraint_export):
    assert constraint_export.strip()
    assert not _names_the_engine(constraint_export)


def test_the_constraint_export_is_the_shipped_closure(constraint_export):
    """The engine package, a workspace member, adds no pin to the deployment's
    constraint export: the export over every workspace package equals the one
    over the framework and the members it ships with alone."""
    root = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text())["project"]["name"]
    args = [a for a in lock_constraints.EXPORT_ARGS if a != "--all-packages"]
    for package in (root, *WORKSPACE_MEMBERS):
        args += ["--package", package]
    shipped = subprocess.run(
        [lock_constraints.find_uv(), *args],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
        timeout=300,
    ).stdout
    assert constraint_export == shipped
