"""``osprey init`` copies the applications a preset lists into ``apps/<name>/``.

A preset's ``apps:`` block names applications whose directories sit beside the
preset as ``apps/<name>/``. ``init`` copies each named one into the new repo as
deployment source, drops the byte-code a source checkout leaves in it, and
writes a ``.provenance`` sidecar inside it: the preset it came from, that
preset's hash, and the digest of the tree as copied. ``osprey validate`` and
``osprey init --revalidate`` compare the digest of the bundled tree today with
the one recorded, so the operator's own edits to the copy are never reported
and a change to the preset's copy is said once. The files the build writes into
the directory are skipped. A directory the preset does not list is not copied.
"""

from __future__ import annotations

import importlib.resources
import shutil
from pathlib import Path

import pytest
import yaml
from click.testing import CliRunner

from osprey.cli import build_profile_presets
from osprey.cli.build_profile import resolve_build_profile
from osprey.cli.build_profile_document import RetiredSpellingError
from osprey.cli.build_profile_merge import compute_preset_hash
from osprey.cli.build_profile_updates import (
    APP_PROVENANCE_FILENAME,
    app_tree_digest,
    changed_apps,
    read_saved_copy,
)
from osprey.cli.init_cmd import init
from osprey.cli.profile_conventions import unselected_convention_artifacts
from tests.apps._contract import with_contract

pytestmark = pytest.mark.usefixtures("container_runtime_is_up")

PRESET = "knob-demo"
APP = "knob"


def _write_yaml(path: Path, body: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(body, sort_keys=False), encoding="utf-8")


@pytest.fixture
def app_preset(fake_presets: Path) -> Path:
    """The bundled presets plus ``knob-demo``, which lists the application ``knob``.

    The bundled tree is copied first so ``extends: demo`` resolves;
    ``other`` sits beside ``knob`` and is listed by no preset. ``knob`` carries the
    byte-code a source checkout leaves once tests have run.
    """
    bundled = Path(str(importlib.resources.files(build_profile_presets._PRESETS_PACKAGE)))
    shutil.copytree(
        bundled, fake_presets, ignore=shutil.ignore_patterns("__pycache__"), dirs_exist_ok=True
    )

    _write_yaml(
        fake_presets / f"{PRESET}.yml",
        {"name": "Knob Demo", "extends": "demo", "apps": {APP: {}}},
    )
    knob = fake_presets / "apps" / APP
    _write_yaml(
        knob / "app.yml", with_contract({"name": APP, "containers": {APP: {"runtime": "osprey"}}})
    )
    (knob / "panel").mkdir()
    (knob / "panel" / "index.html").write_text("<p>knob</p>\n", encoding="utf-8")
    (knob / "__pycache__").mkdir()
    (knob / "__pycache__" / "tool.cpython-311.pyc").write_bytes(b"\0bytecode")
    (knob / "stray.pyc").write_bytes(b"\0bytecode")
    _write_yaml(
        fake_presets / "apps" / "other" / "app.yml",
        with_contract({"name": "other", "containers": {"other": {"runtime": "osprey"}}}),
    )
    return fake_presets


def _init(runner: CliRunner, target: Path, *extra: str):
    return runner.invoke(
        init, [str(target), "--preset", PRESET, "--no-git", *extra], catch_exceptions=False
    )


@pytest.fixture
def repo(app_preset: Path, runner: CliRunner, tmp_path: Path) -> Path:  # noqa: ARG001
    target = tmp_path / "site"
    result = _init(runner, target)
    assert result.exit_code == 0, result.output
    return target


def _files(root: Path) -> dict[str, bytes]:
    return {
        path.relative_to(root).as_posix(): path.read_bytes()
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def test_extends_carries_no_application(repo: Path, tmp_path: Path) -> None:
    """An application is init material: ``extends:`` of its preset runs none of them.

    The profile init writes lists and holds what it runs; a profile that extends
    the same preset and holds nothing runs nothing, with no refusal.
    """
    assert set(yaml.safe_load((repo / "profile.yml").read_text())["apps"]) == {APP}

    extending = tmp_path / "extending" / "profile.yml"
    _write_yaml(extending, {"name": "Extending", "extends": PRESET})
    (extending.parent / "data").mkdir()
    assert resolve_build_profile(extending, None)[0].apps == {}
    assert resolve_build_profile(None, PRESET)[0].apps == {}


def test_a_login_file_naming_an_application_is_refused(app_preset: Path) -> None:
    """Who sees an application is its line in profile.yml; a login file names none."""
    _write_yaml(app_preset / "tiers" / "narrow.yml", {"apps": {APP: {"shown": False}}})
    with pytest.raises(RetiredSpellingError, match="profile.yml") as exc:
        build_profile_presets._load_preset_raw("tiers/narrow")
    assert f"apps.{APP}.shown: false" in str(exc.value)
    assert "--revalidate" in str(exc.value)


def test_init_copies_the_listed_application_without_byte_code(app_preset: Path, repo: Path) -> None:
    copied = _files(repo / "apps" / APP)
    copied.pop(APP_PROVENANCE_FILENAME)

    assert copied == {
        "app.yml": (app_preset / "apps" / APP / "app.yml").read_bytes(),
        "panel/index.html": b"<p>knob</p>\n",
    }


def test_an_application_the_preset_does_not_list_is_not_copied(repo: Path) -> None:
    assert sorted(path.name for path in (repo / "apps").iterdir()) == [APP]


def test_the_sidecar_names_the_preset_its_hash_and_the_tree(repo: Path) -> None:
    sidecar = yaml.safe_load((repo / "apps" / APP / APP_PROVENANCE_FILENAME).read_text())

    assert sidecar == {
        "preset": PRESET,
        "preset_hash": compute_preset_hash(PRESET),
        "tree_digest": app_tree_digest(repo / "apps" / APP),
    }


def test_the_tree_digest_ignores_byte_code(app_preset: Path, repo: Path) -> None:
    source = app_preset / "apps" / APP
    shutil.rmtree(source / "__pycache__")
    (source / "stray.pyc").unlink()

    assert app_tree_digest(source) == app_tree_digest(repo / "apps" / APP)


def _changed(repo: Path) -> list[str]:
    return changed_apps(repo, read_saved_copy(repo))


def test_an_unedited_application_has_nothing_to_take(repo: Path) -> None:
    assert _changed(repo) == []


def test_an_edited_copy_is_the_operators_and_is_not_reported(repo: Path) -> None:
    (repo / "apps" / APP / "panel" / "index.html").write_text("<p>mine</p>\n", encoding="utf-8")

    assert _changed(repo) == []


def test_a_changed_bundled_application_is_reported(app_preset: Path, repo: Path) -> None:
    (app_preset / "apps" / APP / "panel" / "index.html").write_text(
        "<p>knob 2</p>\n", encoding="utf-8"
    )

    assert _changed(repo) == [APP]


def test_files_the_build_writes_into_the_bundled_tree_are_not_a_change(app_preset: Path) -> None:
    source = app_preset / "apps" / APP
    before = app_tree_digest(source)
    manifest = yaml.safe_load((source / "app.yml").read_text())
    manifest["vendor"] = [{"url": "https://example.org/lib.js", "into": "static/lib.js"}]
    _write_yaml(source / "app.yml", manifest)
    after_manifest = app_tree_digest(source)

    (source / "panel" / "vendor").mkdir()
    (source / "panel" / "vendor" / "d3.js").write_text("// d3\n", encoding="utf-8")
    (source / "static").mkdir()
    (source / "static" / "lib.js").write_text("// lib\n", encoding="utf-8")

    assert after_manifest != before
    assert app_tree_digest(source) == after_manifest


def test_revalidate_says_once_that_the_bundled_application_changed(
    app_preset: Path, repo: Path, runner: CliRunner
) -> None:
    edited = repo / "apps" / APP / "panel" / "index.html"
    edited.write_text("<p>mine</p>\n", encoding="utf-8")
    (app_preset / "apps" / APP / "panel" / "index.html").write_text(
        "<p>knob 2</p>\n", encoding="utf-8"
    )

    first = runner.invoke(init, [str(repo), "--revalidate"], catch_exceptions=False)
    again = runner.invoke(init, [str(repo), "--revalidate"], catch_exceptions=False)

    assert first.exit_code == 0, first.output
    assert f"apps/{APP}/" in first.output
    assert f"apps/{APP}/" not in again.output
    assert edited.read_text(encoding="utf-8") == "<p>mine</p>\n"


def test_revalidate_is_quiet_about_an_edited_application(repo: Path, runner: CliRunner) -> None:
    (repo / "apps" / APP / "panel" / "index.html").write_text("<p>mine</p>\n", encoding="utf-8")

    result = runner.invoke(init, [str(repo), "--revalidate"], catch_exceptions=False)

    assert result.exit_code == 0, result.output
    assert f"apps/{APP}/" not in result.output


def test_a_re_init_without_force_refuses_and_keeps_the_application(
    repo: Path, runner: CliRunner
) -> None:
    edited = repo / "apps" / APP / "panel" / "index.html"
    edited.write_text("<p>mine</p>\n", encoding="utf-8")

    result = _init(runner, repo)

    assert result.exit_code == 2
    assert "--force" in result.output
    assert edited.read_text(encoding="utf-8") == "<p>mine</p>\n"


def test_force_replaces_the_application_with_the_presets_copy(
    repo: Path, runner: CliRunner
) -> None:
    (repo / "apps" / APP / "panel" / "index.html").write_text("<p>mine</p>\n", encoding="utf-8")
    (repo / "apps" / APP / "mine.txt").write_text("mine\n", encoding="utf-8")

    result = _init(runner, repo, "--force")

    assert result.exit_code == 0, result.output
    assert (repo / "apps" / APP / "panel" / "index.html").read_text() == "<p>knob</p>\n"
    assert not (repo / "apps" / APP / "mine.txt").exists()


def test_force_drops_an_application_the_preset_does_not_list(repo: Path, runner: CliRunner) -> None:
    stale = repo / "apps" / "stale"
    shutil.copytree(repo / "apps" / APP, stale)
    profile = repo / "profile.yml"
    profile.write_text(
        profile.read_text(encoding="utf-8").replace(f"\n  {APP}: {{}}\n", "\n  stale: {}\n"),
        encoding="utf-8",
    )
    assert sorted(yaml.safe_load(profile.read_text(encoding="utf-8"))["apps"]) == ["stale"]

    result = _init(runner, repo, "--force")

    assert result.exit_code == 0, result.output
    assert sorted(path.name for path in (repo / "apps").iterdir()) == [APP]
    assert sorted(yaml.safe_load(profile.read_text(encoding="utf-8"))["apps"]) == [APP]
    assert "stale" not in result.output


def test_the_copied_application_is_not_a_convention_artifact(repo: Path) -> None:
    assert not [
        name for name in unselected_convention_artifacts(repo, ()) if name.startswith("apps")
    ]


def test_vendor_files_are_ignored_by_git(repo: Path) -> None:
    assert "\n/apps/*/panel/vendor/\n" in (repo / ".gitignore").read_text(encoding="utf-8")


def _unlist(app_preset: Path, repo: Path) -> None:
    """Put *repo* where it stood before the preset listed the application."""
    preset_file = app_preset / f"{PRESET}.yml"
    preset = yaml.safe_load(preset_file.read_text(encoding="utf-8"))
    _write_yaml(preset_file, {key: value for key, value in preset.items() if key != "apps"})
    shutil.rmtree(repo / "apps")
    result = _init(CliRunner(), repo, "--force")
    assert result.exit_code == 0, result.output
    assert not (repo / "apps").exists()
    assert "apps" not in yaml.safe_load((repo / "profile.yml").read_text(encoding="utf-8"))
    _write_yaml(preset_file, preset)


def test_revalidate_copies_an_application_the_preset_lists_since(
    app_preset: Path, repo: Path, runner: CliRunner
) -> None:
    _unlist(app_preset, repo)

    first = runner.invoke(init, [str(repo), "--revalidate"], catch_exceptions=False)

    assert first.exit_code == 0, first.output
    assert "profile.yml: added apps" in first.output
    assert f"apps/{APP}/: copied from the {PRESET} preset" in first.output
    copied = _files(repo / "apps" / APP)
    sidecar = yaml.safe_load(copied.pop(APP_PROVENANCE_FILENAME))
    assert copied == {
        "app.yml": (app_preset / "apps" / APP / "app.yml").read_bytes(),
        "panel/index.html": b"<p>knob</p>\n",
    }
    assert sidecar == {
        "preset": PRESET,
        "preset_hash": compute_preset_hash(PRESET),
        "tree_digest": app_tree_digest(repo / "apps" / APP),
    }
    assert read_saved_copy(repo)["apps.yml"] == {APP: app_tree_digest(app_preset / "apps" / APP)}
    assert set(resolve_build_profile(repo / "profile.yml", None)[0].apps) == {APP}

    again = runner.invoke(init, [str(repo), "--revalidate"], catch_exceptions=False)
    assert again.exit_code == 0, again.output
    assert "already current" in again.output


def test_revalidate_keeps_a_directory_the_repo_already_has(
    app_preset: Path, repo: Path, runner: CliRunner
) -> None:
    _unlist(app_preset, repo)
    own = repo / "apps" / APP
    _write_yaml(
        own / "app.yml", with_contract({"name": APP, "containers": {APP: {"runtime": "osprey"}}})
    )
    (own / "mine.txt").write_text("mine\n", encoding="utf-8")
    before = _files(own)

    result = runner.invoke(init, [str(repo), "--revalidate"], catch_exceptions=False)

    assert result.exit_code == 0, result.output
    assert "profile.yml: added apps" in result.output
    assert "copied from" not in result.output
    assert f"apps/{APP}/: the {PRESET} preset now lists this application" in result.output
    assert _files(own) == before
    assert "apps.yml" not in read_saved_copy(repo)


def test_revalidate_copies_nothing_for_an_application_the_profile_dropped(
    repo: Path, runner: CliRunner
) -> None:
    profile = repo / "profile.yml"
    profile.write_text(
        profile.read_text(encoding="utf-8").replace(f"apps:\n  {APP}: {{}}\n", "apps: {}\n"),
        encoding="utf-8",
    )
    shutil.rmtree(repo / "apps")

    result = runner.invoke(init, [str(repo), "--revalidate"], catch_exceptions=False)

    assert result.exit_code == 0, result.output
    assert not (repo / "apps").exists()
    assert "apps" not in result.output
