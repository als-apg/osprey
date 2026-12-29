"""``osprey app add``: a bundled application, taken into a deployment that exists already.

The copy is the one ``osprey init`` makes of an application its preset lists: the tree
without byte-code, the ``.provenance`` sidecar, the entry under ``apps:`` and the digest in
the saved copy. ``osprey init --revalidate`` therefore has nothing to say afterwards.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest
import yaml
from click.testing import CliRunner, Result

from osprey.cli.app_cmd import app
from osprey.cli.build_profile import resolve_build_profile
from osprey.cli.build_profile_merge import compute_preset_hash
from osprey.cli.build_profile_updates import (
    APP_PROVENANCE_FILENAME,
    PRESET_BASE_DIR,
    app_tree_digest,
    bundled_app_dir,
    read_saved_copy,
)
from osprey.cli.init_cmd import init

pytestmark = pytest.mark.usefixtures("container_runtime_is_up")


def _repo(runner: CliRunner, tmp_path: Path, preset: str) -> Path:
    target = tmp_path / "site"
    result = runner.invoke(
        init, [str(target), "--preset", preset, "--no-git"], catch_exceptions=False
    )
    assert result.exit_code == 0, result.output
    return target


@pytest.fixture
def hello(runner: CliRunner, tmp_path: Path) -> Path:
    """A ``hello-world`` deployment, which holds no application."""
    return _repo(runner, tmp_path, "hello-world")


@pytest.fixture
def demo_without(runner: CliRunner, tmp_path: Path) -> Path:
    """A ``demo`` deployment whose operator removed ``panel-builder``, entry and directory."""
    repo = _repo(runner, tmp_path, "demo")
    profile = repo / "profile.yml"
    text = profile.read_text(encoding="utf-8")
    assert "apps:\n  panel-builder: {}\n" in text
    profile.write_text(text.replace("apps:\n  panel-builder: {}\n", "apps: {}\n"), encoding="utf-8")
    shutil.rmtree(repo / "apps")
    return repo


def _add(runner: CliRunner, repo: Path, name: str) -> Result:
    return runner.invoke(app, ["add", name, "--repo", str(repo)])


def _listed(repo: Path) -> dict:
    return yaml.safe_load((repo / "profile.yml").read_text(encoding="utf-8")).get("apps") or {}


def _tree(root: Path) -> dict[str, bytes]:
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in root.rglob("*") if p.is_file()}


def _assert_taken_as_init_takes_it(runner: CliRunner, repo: Path, preset: str, name: str) -> None:
    copy = repo / "apps" / name
    sidecar = yaml.safe_load((copy / APP_PROVENANCE_FILENAME).read_text(encoding="utf-8"))
    assert sidecar == {
        "preset": preset,
        "preset_hash": compute_preset_hash(preset),
        "tree_digest": app_tree_digest(copy),
    }
    assert app_tree_digest(copy) == app_tree_digest(bundled_app_dir(preset, name))
    assert not [path for path in _tree(copy) if "__pycache__" in path or path.endswith(".pyc")]
    assert read_saved_copy(repo)["apps.yml"][name] == sidecar["tree_digest"]
    assert name in resolve_build_profile(repo / "profile.yml", None)[0].apps

    again = runner.invoke(init, [str(repo), "--revalidate"], catch_exceptions=False)
    assert again.exit_code == 0, again.output
    assert "already current" in again.output


def test_add_takes_a_bundled_application_into_a_deployment_without_one(
    runner: CliRunner, hello: Path
) -> None:
    result = _add(runner, hello, "lattice")

    assert result.exit_code == 0, result.output
    assert "apps/lattice/ copied from the hello-world preset and listed" in result.output
    assert _listed(hello) == {"lattice": {}}
    assert "/apps/*/panel/vendor/" in (hello / ".gitignore").read_text(encoding="utf-8")
    _assert_taken_as_init_takes_it(runner, hello, "hello-world", "lattice")


def test_add_takes_back_an_application_the_operator_removed(
    runner: CliRunner, demo_without: Path
) -> None:
    result = _add(runner, demo_without, "panel-builder")

    assert result.exit_code == 0, result.output
    assert _listed(demo_without) == {"panel-builder": {}}
    _assert_taken_as_init_takes_it(runner, demo_without, "demo", "panel-builder")


def test_add_keeps_the_applications_the_saved_copy_already_records(
    runner: CliRunner, demo_without: Path
) -> None:
    assert _add(runner, demo_without, "panel-builder").exit_code == 0
    result = _add(runner, demo_without, "lattice")

    assert result.exit_code == 0, result.output
    assert sorted(_listed(demo_without)) == ["lattice", "panel-builder"]
    assert sorted(read_saved_copy(demo_without)["apps.yml"]) == ["lattice", "panel-builder"]
    _assert_taken_as_init_takes_it(runner, demo_without, "demo", "lattice")


def test_add_repairs_a_listed_application_whose_directory_is_missing(
    runner: CliRunner, hello: Path
) -> None:
    profile = hello / "profile.yml"
    with profile.open("a", encoding="utf-8") as handle:
        handle.write("apps:\n  lattice: {shown: []}\n")

    result = _add(runner, hello, "lattice")

    assert result.exit_code == 0, result.output
    assert "already listed" in result.output
    assert _listed(hello) == {"lattice": {"shown": []}}
    assert (hello / "apps" / "lattice" / "app.yml").is_file()


def test_add_records_nothing_in_a_repo_with_no_saved_copy(runner: CliRunner, hello: Path) -> None:
    shutil.rmtree(hello / PRESET_BASE_DIR)

    result = _add(runner, hello, "lattice")

    assert result.exit_code == 0, result.output
    assert not (hello / PRESET_BASE_DIR).exists()
    assert (hello / "apps" / "lattice" / APP_PROVENANCE_FILENAME).is_file()


def test_a_name_that_is_not_bundled_is_refused_with_the_bundled_names(
    runner: CliRunner, hello: Path
) -> None:
    before = _tree(hello)

    result = _add(runner, hello, "no-such-app")

    assert result.exit_code == 2
    assert "no-such-app is not a bundled application" in result.output
    assert "lattice, machine-state, panel-builder" in result.output
    assert _tree(hello) == before


def test_an_existing_directory_is_never_overwritten(runner: CliRunner, hello: Path) -> None:
    own = hello / "apps" / "lattice"
    own.mkdir(parents=True)
    (own / "mine.txt").write_text("mine\n", encoding="utf-8")
    before = _tree(hello)

    result = _add(runner, hello, "lattice")

    assert result.exit_code == 2
    assert "apps/lattice/ exists and is left as it is" in result.output
    assert _tree(hello) == before


def test_add_outside_a_deployment_repository_is_refused(runner: CliRunner, tmp_path: Path) -> None:
    result = _add(runner, tmp_path, "lattice")

    assert result.exit_code != 0
    assert not (tmp_path / "apps").exists()


def test_a_profile_that_records_no_shipped_preset_is_refused(
    runner: CliRunner, hello: Path
) -> None:
    profile = hello / "profile.yml"
    document = yaml.safe_load(profile.read_text(encoding="utf-8"))
    document.pop("provenance")
    profile.write_text(yaml.safe_dump(document, sort_keys=False), encoding="utf-8")

    result = _add(runner, hello, "lattice")

    assert result.exit_code == 2
    assert "records no preset" in result.output
    assert not (hello / "apps").exists()
