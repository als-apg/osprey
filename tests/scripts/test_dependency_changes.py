"""Tests for the release's dependency fragment: what it lists, and when it is written.

The comparison runs on manifest text handed in directly; the command runs
against a temporary tree with git answered by a fake runner.
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

_SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, _SCRIPTS / f"{name}.py")
    assert spec is not None and spec.loader is not None
    return spec, importlib.util.module_from_spec(spec)


_spec, dc = _load("dependency_changes")
_spec.loader.exec_module(dc)


@pytest.fixture(scope="module")
def cf():
    """The changelog script, registered while it loads: its dataclasses resolve
    their annotations through sys.modules."""
    spec, module = _load("changelog_fragments")
    with pytest.MonkeyPatch.context() as patch:
        patch.setitem(sys.modules, spec.name, module)
        spec.loader.exec_module(module)
        yield module


TAG = "v2026.11.1"
JS = "src/osprey/apps/js_check/package.json"


def _pyproject(dependencies: list[str], **extras: list[str]) -> str:
    lines = ["[project]", f"dependencies = {json.dumps(dependencies)}"]
    if extras:
        lines.append("[project.optional-dependencies]")
        lines += [
            f"{name.replace('_', '-')} = {json.dumps(entries)}" for name, entries in extras.items()
        ]
    return "\n".join(lines) + "\n"


def _lock(**versions: str | list[str] | None) -> str:
    blocks = []
    for name, found in versions.items():
        for version in found if isinstance(found, list) else [found]:
            pin = f'version = "{version}"\n' if version else 'source = { editable = "." }\n'
            blocks.append(f'[[package]]\nname = "{name.replace("_", "-")}"\n{pin}')
    return "\n".join(blocks)


def _texts(pyproject: str = "", lock: str = "", js: dict[str, str] | None = None) -> dict[str, str]:
    manifest = json.dumps({"dependencies": js}) if js is not None else ""
    return {dc.PYPROJECT: pyproject, dc.LOCK: lock, JS: manifest}


def _body(old: dict[str, str], new: dict[str, str]) -> str:
    body = dc.fragment_body(TAG, old, new)
    assert body is not None
    return body


# -- what is listed --------------------------------------------------------


def test_a_required_package_whose_locked_version_moved_is_listed() -> None:
    old = _texts(_pyproject(["litellm>=1.95"]), _lock(litellm="1.95.0"))
    new = _texts(_pyproject(["litellm>=1.95"]), _lock(litellm="1.95.1"))

    assert "- `litellm` 1.95.0 → 1.95.1\n" in _body(old, new)


def test_a_package_the_lock_moved_that_osprey_does_not_require_is_not_listed() -> None:
    old = _texts(_pyproject(["litellm>=1.95"]), _lock(litellm="1.95.0", mistune="3.3.3"))
    new = _texts(_pyproject(["litellm>=1.95"]), _lock(litellm="1.95.0", mistune="3.3.4"))

    assert dc.fragment_body(TAG, old, new) is None


def test_a_restated_requirement_is_listed_with_and_without_a_version_move() -> None:
    old = _texts(_pyproject(["rich>=15.0", "click>=8.4"]), _lock(rich="15.0.0", click="8.4.2"))
    new = _texts(_pyproject(["rich>=15.1", "click>=8.5"]), _lock(rich="15.1.0", click="8.4.2"))

    body = _body(old, new)

    assert "- `rich` 15.0.0 → 15.1.0 (requirement `>=15.0` → `>=15.1`)\n" in body
    assert "- `click` requirement `>=8.4` → `>=8.5`\n" in body


def test_a_new_and_a_dropped_requirement_are_listed() -> None:
    old = _texts(_pyproject(["pyepics>=3.5"]), _lock(pyepics="3.5.7"))
    new = _texts(
        _pyproject(["aioca>=1.7", "osprey-facility"]), _lock(aioca="1.8.0", osprey_facility=None)
    )

    body = _body(old, new)

    assert "- `aioca` 1.8.0 (new requirement `>=1.7`)\n" in body
    assert "- `osprey-facility` (new requirement)\n" in body
    assert "- `pyepics` is no longer required\n" in body


def test_names_are_compared_as_pypi_compares_them_and_extras_and_markers_ignored() -> None:
    old = _texts(
        _pyproject(["Ruamel.YAML>=0.18", "uvicorn[standard]>=0.30; python_version >= '3.11'"]),
        _lock(ruamel_yaml="0.18.0", uvicorn="0.30.0"),
    )
    new = _texts(
        _pyproject(["ruamel-yaml>=0.18", "uvicorn[standard]>=0.30; python_version >= '3.12'"]),
        _lock(ruamel_yaml="0.18.1", uvicorn="0.30.0"),
    )

    body = _body(old, new)

    assert "- `ruamel-yaml` 0.18.0 → 0.18.1\n" in body
    assert "uvicorn" not in body


def test_an_extra_a_deployment_installs_counts_and_the_tooling_extras_do_not() -> None:
    old = _texts(
        _pyproject([], ariel=["psycopg>=3.1"], dev=["pytest"], docs=["sphinx>=9"]),
        _lock(psycopg="3.1.0", pytest="9.0.0", sphinx="9.0.0"),
    )
    new = _texts(
        _pyproject([], ariel=["psycopg>=3.1"], dev=["pytest"], docs=["sphinx>=9"]),
        _lock(psycopg="3.2.0", pytest="9.1.0", sphinx="9.1.0"),
    )

    body = _body(old, new)

    assert "- `psycopg` 3.1.0 → 3.2.0\n" in body
    assert "pytest" not in body and "sphinx" not in body


def test_a_package_locked_at_several_versions_shows_them_all() -> None:
    old = _texts(_pyproject(["numpy"]), _lock(numpy=["2.1.0", "2.3.0"]))
    new = _texts(_pyproject(["numpy"]), _lock(numpy=["2.1.0", "2.4.0"]))

    assert "- `numpy` 2.1.0 / 2.3.0 → 2.1.0 / 2.4.0\n" in _body(old, new)


def test_the_app_check_toolchain_is_listed_under_its_own_name() -> None:
    old = _texts(js={"eslint": "10.14.0", "vite": "8.3.8", "gone": "1.0.0"})
    new = _texts(js={"eslint": "10.15.0", "vite": "8.3.8", "globals": "17.14.0"})

    body = _body(old, new)

    assert "The `osprey app check` toolchain:\n\n" in body
    assert "- `eslint` 10.14.0 → 10.15.0\n" in body
    assert "- `globals` 17.14.0 (new)\n" in body
    assert "- `gone` is no longer installed\n" in body
    assert "vite" not in body
    assert "Python packages" not in body


def test_nothing_moved_gives_no_fragment() -> None:
    same = _texts(_pyproject(["rich>=15"]), _lock(rich="15.0.0"), {"eslint": "10.14.0"})

    assert dc.fragment_body(TAG, same, same) is None


def test_the_body_is_a_fragment_the_fold_accepts(tmp_path: Path, cf) -> None:
    old = _texts(_pyproject(["rich>=15"]), _lock(rich="15.0.0"), {"eslint": "10.14.0"})
    new = _texts(_pyproject(["rich>=15"]), _lock(rich="15.1.0"), {"eslint": "10.15.0"})
    path = tmp_path / dc.FRAGMENT.name
    path.write_text(_body(old, new), encoding="utf-8")

    bullet = cf.render_bullet(cf.load_fragment(path))

    assert bullet[0] == f"- {dc.opener(TAG)}"
    assert "  - `rich` 15.0.0 → 15.1.0" in bullet


def test_every_manifest_the_gate_exempts_is_one_this_script_reads(cf) -> None:
    assert set(cf.RELEASE_LISTED) == {*dc.NPM_MANIFESTS, *dc.NPM_LOCKS}


# -- the command -----------------------------------------------------------


class FakeGit:
    def __init__(self, tag: str | None, at_tag: dict[str, str]) -> None:
        self.tag, self.at_tag = tag, at_tag

    def __call__(self, argv: list[str]) -> subprocess.CompletedProcess[str]:
        if argv[:2] == ["git", "describe"]:
            return subprocess.CompletedProcess(argv, 0 if self.tag else 128, self.tag or "", "")
        assert argv[:2] == ["git", "show"], argv
        tag, path = argv[2].split(":", 1)
        assert tag == (self.tag or TAG)
        text = self.at_tag.get(path)
        return subprocess.CompletedProcess(argv, 0 if text else 128, text or "", "")


@pytest.fixture
def tree(tmp_path: Path) -> Path:
    (tmp_path / "changelog.d").mkdir()
    (tmp_path / JS).parent.mkdir(parents=True)
    (tmp_path / dc.PYPROJECT).write_text(_pyproject(["rich>=15"]))
    (tmp_path / dc.LOCK).write_text(_lock(rich="15.1.0"))
    (tmp_path / JS).write_text(json.dumps({"dependencies": {"eslint": "10.15.0"}}))
    (tmp_path / dc.CHANGELOG).write_text("# Changelog\n\n## [Unreleased]\n")
    return tmp_path


AT_TAG = _texts(_pyproject(["rich>=15"]), _lock(rich="15.0.0"), {"eslint": "10.14.0"})


def test_the_fragment_is_written_against_the_newest_release_tag(tree: Path) -> None:
    assert dc.main([], run=FakeGit(TAG, AT_TAG), root=tree) == 0

    body = (tree / dc.FRAGMENT).read_text()
    assert body.startswith(f"Dependency updates since {TAG}.\n")
    assert "- `rich` 15.0.0 → 15.1.0\n" in body and "- `eslint` 10.14.0 → 10.15.0\n" in body


def test_show_prints_and_writes_nothing(tree: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert dc.main(["--show"], run=FakeGit(TAG, AT_TAG), root=tree) == 0

    assert "- `rich` 15.0.0 → 15.1.0" in capsys.readouterr().out
    assert not (tree / dc.FRAGMENT).exists()


def test_a_manifest_the_tag_does_not_hold_reads_as_empty(tree: Path) -> None:
    at_tag = {**AT_TAG, JS: ""}

    assert dc.main([], run=FakeGit(TAG, at_tag), root=tree) == 0

    assert "- `eslint` 10.15.0 (new)\n" in (tree / dc.FRAGMENT).read_text()


def test_once_the_fold_has_listed_the_updates_nothing_is_written_again(
    tree: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (tree / dc.CHANGELOG).write_text(f"## [Unreleased]\n\n### Changed\n- {dc.opener(TAG)}\n")

    assert dc.main([], run=FakeGit(TAG, AT_TAG), root=tree) == 0

    assert not (tree / dc.FRAGMENT).exists()
    assert "already lists" in capsys.readouterr().out


def test_nothing_moved_writes_nothing(tree: Path, capsys: pytest.CaptureFixture[str]) -> None:
    now = _texts(_pyproject(["rich>=15"]), _lock(rich="15.1.0"), {"eslint": "10.15.0"})

    assert dc.main([], run=FakeGit(TAG, now), root=tree) == 0

    assert not (tree / dc.FRAGMENT).exists()
    assert "no dependency" in capsys.readouterr().out


def test_no_release_tag_is_an_environment_error(tree: Path) -> None:
    assert dc.main([], run=FakeGit(None, {}), root=tree) == 2
