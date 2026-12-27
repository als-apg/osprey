"""``osprey validate`` over a deployment's access levels and person files.

Every case copies the person-layer fixture deployment under ``tmp_path``, writes
real ``tiers/`` and ``users/`` files, and runs the real command. A refusal is
asserted as the exact sentence the build's own entry point raises or returns,
so validate and build cannot drift apart on wording.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest
from click.testing import CliRunner

from osprey.apps.loader import check_deployment
from osprey.cli.build_profile import resolve_build_document
from osprey.cli.build_profile_load import load_person_document
from osprey.cli.build_profile_person import (
    access_level_apps,
    access_level_profile,
    person_layer_errors,
)
from osprey.cli.validate_cmd import person_rule_inputs, validate
from osprey.settings_registry import registry
from osprey.upgrade.stamp import current_deployment_format, write_deployment_stamp
from osprey_connectors.errors import BuildProfileError

FIXTURE = Path(__file__).parent / "fixtures" / "person_layer"
TIMEZONE_REFUSAL = (
    "users/alice.yml:2: `system.timezone` is set once for the whole deployment, in "
    "profile.yml, not for one person. Remove it from person file `users/alice.yml`; "
    "a person file sets only per-action approval choices "
    "(approval.tools.<tool>: refuse | always | skip) and skills."
)


def _deployment(tmp_path: Path, people: dict[str, str] | None = None) -> Path:
    root = tmp_path / "deployment"
    shutil.copytree(FIXTURE, root)
    if people:
        users = root / "users"
        users.mkdir()
        for name, text in people.items():
            (users / name).write_text(text, encoding="utf-8")
    return root


def _validate(target: Path):
    return CliRunner().invoke(validate, [str(target)])


def _flat(text: str) -> str:
    return " ".join(text.split())


def _refused_with(result, message: str) -> None:
    assert result.exit_code == 2, result.output
    assert _flat(message) in _flat(result.output)


# --- the deployment --------------------------------------------------------


def test_accepted_person_files_validate(tmp_path: Path) -> None:
    root = _deployment(tmp_path, {"alice.yml": "skills: []\n", "bob.yml": "config: {}\n"})
    result = _validate(root)
    assert result.exit_code == 0, result.output
    assert "Profile is valid" in result.output


def test_bad_person_file_fails_with_the_rule_text(tmp_path: Path) -> None:
    root = _deployment(tmp_path, {"alice.yml": "config:\n  system.timezone: UTC\n"})
    _refused_with(_validate(root), TIMEZONE_REFUSAL)


def test_tier_setting_a_deployment_key_is_refused_as_the_build_refuses_it(
    tmp_path: Path,
) -> None:
    root = _deployment(tmp_path)
    tier = root / "tiers" / "readonly.yml"
    tier.write_text("name: Read only\nconfig:\n  system.timezone: UTC\n", encoding="utf-8")
    with pytest.raises(BuildProfileError) as raised:
        resolve_build_document(tier, None)
    write_deployment_stamp(root, current_deployment_format(), release=None)
    result = _validate(root)
    _refused_with(result, str(raised.value))


def test_tier_refusal_is_reported_once_with_a_person_on_it(tmp_path: Path) -> None:
    root = _deployment(tmp_path, {"alice.yml": "skills: []\n"})
    tier = root / "tiers" / "readonly.yml"
    tier.write_text("name: Read only\nconfig:\n  system.timezone: UTC\n", encoding="utf-8")
    with pytest.raises(BuildProfileError) as raised:
        resolve_build_document(tier, None)
    write_deployment_stamp(root, current_deployment_format(), release=None)
    result = _validate(root)
    _refused_with(result, str(raised.value))
    assert _flat(result.output).count(_flat(str(raised.value))) == 1


def test_person_off_the_roster_is_refused(tmp_path: Path) -> None:
    root = _deployment(tmp_path, {"alcie.yml": "skills: []\n"})
    _refused_with(
        _validate(root),
        "users/alcie.yml: 'alcie' is not on the roster (modules.web_terminals.users); "
        "rename it to `users/alice.yml` or delete it.",
    )


def test_stray_entry_in_users_is_refused(tmp_path: Path) -> None:
    root = _deployment(tmp_path, {"notes.txt": "hi\n"})
    _refused_with(
        _validate(root),
        "users/notes.txt is not a person file; users/ holds one <name>.yml person file "
        "per person and nothing else.",
    )


def test_unreadable_person_file_is_refused(tmp_path: Path) -> None:
    root = _deployment(tmp_path, {"alice.yml": "hostname: x\n"})
    with pytest.raises(BuildProfileError) as raised:
        load_person_document(root / "users" / "alice.yml")
    _refused_with(_validate(root), str(raised.value))


def test_every_refusal_is_reported(tmp_path: Path) -> None:
    root = _deployment(
        tmp_path,
        {"alice.yml": "config:\n  system.timezone: UTC\n", "carol.yml": "skills: []\n"},
    )
    result = _validate(root)
    _refused_with(result, TIMEZONE_REFUSAL)
    assert "users/carol.yml: 'carol' is not on the roster" in _flat(result.output)


# --- one person file ---------------------------------------------------------


def test_single_person_file_is_checked_against_its_deployment(tmp_path: Path) -> None:
    root = _deployment(tmp_path, {"alice.yml": "config:\n  system.timezone: UTC\n"})
    _refused_with(_validate(root / "users" / "alice.yml"), TIMEZONE_REFUSAL)


def test_single_person_file_judges_only_that_person(tmp_path: Path) -> None:
    root = _deployment(
        tmp_path, {"alice.yml": "config:\n  system.timezone: UTC\n", "bob.yml": "skills: []\n"}
    )
    result = _validate(root / "users" / "bob.yml")
    assert result.exit_code == 0, result.output
    assert "users/bob.yml" in _flat(result.output)


def test_single_person_file_off_the_roster_is_refused(tmp_path: Path) -> None:
    root = _deployment(tmp_path, {"carol.yml": "skills: []\n"})
    _refused_with(
        _validate(root / "users" / "carol.yml"),
        "users/carol.yml: 'carol' is not on the roster (modules.web_terminals.users); delete it.",
    )


# --- the inputs the rules read ------------------------------------------------


def test_rule_inputs_equal_the_builds(tmp_path: Path) -> None:
    from osprey.cli.build_cmd import _layer_render

    root = _deployment(tmp_path)
    tier = root / "tiers" / "readonly.yml"
    host = resolve_build_document(root / "profile.yml", None).profile
    shared = SimpleNamespace(repo_root=root, profile_overlays=(), staging_runs=True)
    build_render = _layer_render(shared, tier, host_profile=host)

    tier_render, apps = person_rule_inputs(root, "readonly", ())

    for render in (build_render, access_level_profile(root, tier, ())):
        assert tier_render.profile == render.profile
        assert tier_render.profile.inherited_preset == render.profile.inherited_preset
        assert tier_render.profile_dir == render.profile_dir
        assert tier_render.is_layer == render.is_layer
        assert tier_render.excluded_artifacts == render.excluded_artifacts
        assert tier_render.document.raw == render.document.raw
    assert apps == access_level_apps(check_deployment(root), "readonly")


def test_validate_prints_exactly_the_rule_errors(tmp_path: Path) -> None:
    text = "config:\n  system.timezone: UTC\nskills:\n  - -logbook\n"
    root = _deployment(tmp_path, {"alice.yml": text})
    tier_render, apps = person_rule_inputs(root, "readonly", ())
    expected = person_layer_errors(
        load_person_document(root / "users" / "alice.yml"),
        tier_render=tier_render,
        card={"name": "alice", "index": 0, "tier": "readonly"},
        registry=registry(),
        apps=apps,
    )
    assert len(expected) == 2
    result = _validate(root)
    for message in expected:
        _refused_with(result, message)
