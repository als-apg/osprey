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
    """One demo materialization to edit copies of."""
    root = tmp_path_factory.mktemp("gallery-key") / "demo"
    result = CliRunner().invoke(init, [str(root), "--preset", "demo", "--no-git"])
    assert result.exit_code == 0, result.output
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


@pytest.mark.parametrize(
    ("spelled", "kept"),
    [
        ("  web:\n    scaffold_gallery:\n      write_enabled: true\n", None),
        ("  web.scaffold_gallery:\n    write_enabled: false\n", None),
        ("  web.scaffold_gallery: {}\n", None),
        (
            "  web:\n    terminal: false\n    scaffold_gallery:\n      write_enabled: true\n",
            {"web": {"terminal": False}},
        ),
    ],
    ids=["nested", "partly-nested", "bare-block", "beside-a-neighbour"],
)
def test_every_spelling_goes_from_a_tier_file(
    materialized: Path, tmp_path: Path, spelled: str, kept: dict | None
) -> None:
    """The block the key leaves empty goes too; a neighbour in it stays."""
    repo = tmp_path / "demo"
    shutil.copytree(materialized, repo)
    tier = repo / "tiers" / "readonly.yml"
    text = tier.read_text(encoding="utf-8")
    assert "\nconfig:\n" in text
    tier.write_text(text.replace("\nconfig:\n", "\nconfig:\n" + spelled, 1), encoding="utf-8")

    result = _revalidate(repo)

    assert result.exit_code == 0, result.output
    config = yaml.safe_load(tier.read_text(encoding="utf-8"))["config"]
    assert "scaffold_gallery" not in tier.read_text(encoding="utf-8")
    assert not any(str(key).startswith("web.scaffold_gallery") for key in config)
    if kept is None:
        assert "web" not in config
    else:
        assert config["web"] == kept["web"]
    validated = CliRunner().invoke(validate, ["--repo", str(repo)])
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


@pytest.mark.parametrize("rel", sorted(_OPERATOR_FILES))
def test_the_key_goes_from_a_file_no_preset_made(
    materialized: Path, tmp_path: Path, rel: str
) -> None:
    repo = tmp_path / "demo"
    shutil.copytree(materialized, repo)
    path = repo / rel
    path.parent.mkdir(exist_ok=True)
    path.write_text(_OPERATOR_FILES[rel], encoding="utf-8")

    result = _revalidate(repo)

    assert result.exit_code == 0, result.output
    assert f"{rel}: `{KEY}` deleted" in result.output, result.output
    assert _spelling_gallery(repo) == []
    config = yaml.safe_load(path.read_text(encoding="utf-8"))["config"]
    assert "web" not in config
    assert config.get("web.terminal", False) is False
    assert "already current" in _revalidate(repo).output
