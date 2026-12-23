"""``osprey init --revalidate`` deletes the retired gallery write switch.

``web.scaffold_gallery.write_enabled`` switches nothing since the Scaffold
Gallery stopped writing, and the build refuses it. A repo made by an earlier
release spells it in ``profile.yml``, in a tier file and in OSPREY's own saved
copy under ``.osprey/preset-base/``. Revalidate deletes it, in every spelling
the refusal recognises, from every profile file with its own comment, reads the
saved copy of the earlier release without refusing it, and leaves no file
spelling it.

The repo is today's demo materialization with the key put back where the
earlier release wrote it.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest
import yaml
from click.testing import CliRunner

from osprey.cli.build_profile_updates import PRESET_BASE_DIR
from osprey.cli.init_cmd import init
from osprey.cli.validate_cmd import validate
from tests._builds import init_project, strip_machine

KEY = "web.scaffold_gallery.write_enabled"

#: The line the key follows in profile.yml and tiers/admin.yml, in both releases.
_PROFILE_ANCHOR = "  web.config_panel.enabled: false\n"
_ADMIN_ANCHOR = "  web.config_panel.enabled: true\n"

#: The key as the earlier release wrote it, with its own comment.
_PROFILE_STANZA = (
    "  # The scaffold gallery stays READABLE at every tier — browsing the prompt and\n"
    "  # skill library is ordinary work. What this turns off is writing to it: the\n"
    "  # gallery's edit, create and delete surfaces are shared deployment state.\n"
    f"  {KEY}: false\n"
)
_ADMIN_STANZA = (
    "  # The gallery is readable at every tier; this turns its edit, create and\n"
    "  # delete surfaces back on. Its contents are shared deployment state, which is\n"
    "  # exactly what this tier is for.\n"
    f"  {KEY}: true\n"
)


@pytest.fixture(scope="module")
def materialized(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """One demo materialization to edit copies of, with no machine: no key here is about one."""
    root = init_project(tmp_path_factory.mktemp("gallery-key"), "demo", "demo")
    strip_machine(root)
    return root


def _insert_after(path: Path, anchor: str, text: str) -> None:
    body = path.read_text(encoding="utf-8")
    assert body.count(anchor) == 1, f"{anchor!r} must occur exactly once in {path}"
    path.write_text(body.replace(anchor, anchor + text), encoding="utf-8")


def _record_key(repo: Path, key: str, value: bool) -> None:
    """Put the key into the saved copy at *key*, as the earlier release recorded it."""
    path = repo / PRESET_BASE_DIR / key
    document = yaml.safe_load(path.read_text(encoding="utf-8"))
    document["config"][KEY] = value
    path.write_text(yaml.safe_dump(document, sort_keys=False), encoding="utf-8")


@pytest.fixture
def earlier_repo(materialized: Path, tmp_path: Path) -> Path:
    """The demo repo in the shape the earlier release wrote it."""
    repo = tmp_path / "demo"
    shutil.copytree(materialized, repo)
    _insert_after(repo / "profile.yml", _PROFILE_ANCHOR, _PROFILE_STANZA)
    _insert_after(repo / "tiers" / "admin.yml", _ADMIN_ANCHOR, _ADMIN_STANZA)
    _record_key(repo, "presets/demo.yml", False)
    _record_key(repo, "tiers/admin.yml", True)
    return repo


def _revalidate(repo: Path):
    return CliRunner().invoke(init, [str(repo), "--revalidate"], catch_exceptions=False)


def _spelling_gallery(repo: Path) -> list[str]:
    return sorted(
        path.relative_to(repo).as_posix()
        for path in repo.rglob("*.yml")
        if "scaffold_gallery" in path.read_text(encoding="utf-8")
    )


def test_the_earlier_repo_is_refused_before_the_rewrite(earlier_repo: Path) -> None:
    refused = CliRunner().invoke(validate, ["--repo", str(earlier_repo)])

    assert refused.exit_code != 0
    assert "`osprey init --revalidate`" in refused.output


def test_revalidate_deletes_the_key_everywhere_and_then_rests(earlier_repo: Path) -> None:
    first = _revalidate(earlier_repo)

    assert first.exit_code == 0, first.output
    assert _spelling_gallery(earlier_repo) == []
    for rel in ("profile.yml", "tiers/admin.yml"):
        assert f"{rel}: `{KEY}` deleted" in first.output, first.output
    profile = (earlier_repo / "profile.yml").read_text(encoding="utf-8")
    admin = (earlier_repo / "tiers" / "admin.yml").read_text(encoding="utf-8")
    # The key's own comment goes with it; its neighbours keep theirs.
    assert "scaffold gallery stays READABLE" not in profile
    assert "exactly what this tier is for" not in admin
    assert _PROFILE_ANCHOR + "  # The raw terminal beside the chat" in profile
    assert _ADMIN_ANCHOR + "  # The raw terminal beside the chat" in admin

    second = _revalidate(earlier_repo)

    assert second.exit_code == 0, second.output
    assert "already current" in second.output, second.output
    validated = CliRunner().invoke(validate, ["--repo", str(earlier_repo)])
    assert validated.exit_code == 0, validated.output


#: Per tier: a spelling of the key put in its ``config:``, and what stays of the block.
_TIER_SPELLINGS: dict[str, tuple[str, dict | None]] = {
    # Nested.
    "readonly": ("  web:\n    scaffold_gallery:\n      write_enabled: true\n", None),
    # Partly nested.
    "readwrite": ("  web.scaffold_gallery:\n    write_enabled: false\n", None),
    # A bare block.
    "logbook": ("  web.scaffold_gallery: {}\n", None),
    # Beside a neighbour.
    "knowledge": (
        "  web:\n    terminal: false\n    scaffold_gallery:\n      write_enabled: true\n",
        {"terminal": False},
    ),
}


@pytest.fixture(scope="module")
def respelled(materialized: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A repo with each spelling in a tier of its own, revalidated once."""
    repo = tmp_path_factory.mktemp("respelled") / "demo"
    shutil.copytree(materialized, repo)
    for name, (spelled, _kept) in _TIER_SPELLINGS.items():
        _insert_after(repo / "tiers" / f"{name}.yml", "\nconfig:\n", spelled)
    result = _revalidate(repo)
    assert result.exit_code == 0, result.output
    return repo


@pytest.mark.parametrize("name", sorted(_TIER_SPELLINGS))
def test_every_spelling_goes_from_a_tier_file(respelled: Path, name: str) -> None:
    """The block the key leaves empty goes too; a neighbour in it stays."""
    text = (respelled / "tiers" / f"{name}.yml").read_text(encoding="utf-8")
    config = yaml.safe_load(text)["config"]

    assert "scaffold_gallery" not in text
    assert config.get("web") == _TIER_SPELLINGS[name][1]


def test_the_tier_files_validate_once_every_spelling_is_gone(respelled: Path) -> None:
    validated = CliRunner().invoke(validate, ["--repo", str(respelled)])
    assert validated.exit_code == 0, validated.output


#: Files the operator writes that carry no preset record: a variant overlay and
#: a tier of their own, each in full.
_OPERATOR_FILES = {
    "profiles/night.yml": f"config:\n  web.terminal: false\n  {KEY}: true\n",
    "tiers/ops.yml": (
        "name: Ops\n\nconfig:\n  control_system.writes: never\n"
        "  web:\n    scaffold_gallery:\n      write_enabled: true\n"
    ),
}


def test_the_key_goes_from_files_no_preset_made(materialized: Path, tmp_path: Path) -> None:
    repo = tmp_path / "demo"
    shutil.copytree(materialized, repo)
    for rel, text in _OPERATOR_FILES.items():
        path = repo / rel
        path.parent.mkdir(exist_ok=True)
        path.write_text(text, encoding="utf-8")

    result = _revalidate(repo)

    assert result.exit_code == 0, result.output
    assert _spelling_gallery(repo) == []
    for rel in _OPERATOR_FILES:
        assert f"{rel}: `{KEY}` deleted" in result.output, result.output
        config = yaml.safe_load((repo / rel).read_text(encoding="utf-8"))["config"]
        assert "web" not in config, rel
        assert config.get("web.terminal", False) is False, rel
    assert "already current" in _revalidate(repo).output
