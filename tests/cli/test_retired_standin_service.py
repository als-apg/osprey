"""``services.live_standin`` is retired; ``services.standin`` replaced it.

A profile file that states the old service block, dotted or nested, in the
root profile or in a tier file, is refused naming the new one, and
``osprey init --revalidate`` renames it.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from click.testing import CliRunner

from osprey.cli.build_profile_load import load_profile
from osprey.cli.build_profile_resolve import cli_edit_layer
from osprey_connectors.errors import BuildProfileError
from tests._builds import init_project

_NOW = "`services.live_standin` is now `services.standin`"

_SPELLINGS = {
    "dotted": ("  services.live_standin.port: 5099\n", "  services.standin.port: 5099\n"),
    "nested": (
        "  services:\n    live_standin:\n      port: 5099\n",
        "  services:\n    standin:\n      port: 5099\n",
    ),
}


def _with_config(path: Path, snippet: str) -> None:
    text = path.read_text(encoding="utf-8")
    if "\nconfig:\n" in text:
        text = text.replace("\nconfig:\n", "\nconfig:\n" + snippet, 1)
    else:
        text = text.rstrip("\n") + "\n\nconfig:\n" + snippet
    path.write_text(text, encoding="utf-8")


@pytest.mark.parametrize("spelling", sorted(_SPELLINGS))
def test_the_profile_file_is_refused_naming_the_new_key(tmp_path: Path, spelling: str) -> None:
    repo = init_project(tmp_path, "demo", f"old-service-{spelling}")
    profile = repo / "profile.yml"
    _with_config(profile, _SPELLINGS[spelling][0])

    with pytest.raises(BuildProfileError) as excinfo:
        load_profile(profile)

    message = str(excinfo.value)
    assert message.startswith(f"{profile}: {_NOW}")
    assert "osprey init --revalidate" in message


@pytest.mark.parametrize("spelling", sorted(_SPELLINGS))
def test_a_tier_file_is_refused_naming_the_new_key(tmp_path: Path, spelling: str) -> None:
    repo = init_project(tmp_path, "demo", f"old-service-tier-{spelling}")
    tier = repo / "tiers" / "admin.yml"
    _with_config(tier, _SPELLINGS[spelling][0])

    with pytest.raises(BuildProfileError) as excinfo:
        load_profile(tier)

    message = str(excinfo.value)
    assert _NOW in message
    assert "tiers/admin.yml" in message


def test_a_set_pair_is_named_with_the_pair_to_pass() -> None:
    with pytest.raises(BuildProfileError) as excinfo:
        cli_edit_layer(("config.services.live_standin.port=5099",))

    message = str(excinfo.value)
    assert message.startswith("--set: " + _NOW)
    assert "pass `--set config.services.standin.<key>=<value>` instead" in message


@pytest.mark.parametrize("spelling", sorted(_SPELLINGS))
def test_revalidate_renames_the_service_block(tmp_path: Path, spelling: str) -> None:
    from osprey.cli.init_cmd import init

    old, new = _SPELLINGS[spelling]
    repo = init_project(tmp_path, "demo", f"old-service-fix-{spelling}")
    profile = repo / "profile.yml"
    _with_config(profile, old)

    result = CliRunner().invoke(init, [str(repo), "--revalidate"], catch_exceptions=False)
    assert result.exit_code == 0, result.output

    migrated = profile.read_text(encoding="utf-8")
    assert "live_standin" not in migrated
    assert new in migrated
    load_profile(profile)


def test_revalidate_renames_the_service_block_in_a_tier_file(tmp_path: Path) -> None:
    from osprey.cli.init_cmd import init

    repo = init_project(tmp_path, "demo", "old-service-fix-tier")
    tier = repo / "tiers" / "admin.yml"
    _with_config(tier, _SPELLINGS["dotted"][0])

    CliRunner().invoke(init, [str(repo), "--revalidate"])

    assert "live_standin" not in tier.read_text(encoding="utf-8")
