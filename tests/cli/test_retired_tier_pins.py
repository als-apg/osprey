"""A login's tier pinned under its retired name is refused wherever it is written.

Nothing reads ``persona`` or ``default_persona``, so an ignored pin would leave
the login on the default or inherited tier. Where that tier may write and the
pin said ``readonly``, the login would gain writes with nothing said.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from click.testing import CliRunner

from osprey.cli.build_profile_document import (
    RetiredSpellingError,
    refuse_retired_tier_pins,
    refuse_unsafe_spellings,
)
from osprey.cli.build_profile_resolve import cli_edit_layer, resolve_build_profile
from osprey.cli.set_cmd import set as set_command
from osprey.cli.validate_cmd import validate
from osprey.upgrade.stamp import current_deployment_format, write_deployment_stamp
from osprey_connectors.errors import BuildProfileError
from tests.fixtures.lifecycle_repo import build_exemplar_repo

_USERS = [{"name": "alice", "tier": "readonly"}, {"name": "bob", "persona": "readonly"}]
_ROLES = {"viewer": {"persona": "readonly"}}

_SPELLINGS = [
    pytest.param({"modules.web_terminals.users": _USERS}, "users[name='bob'].persona", id="users"),
    pytest.param(
        {"modules.web_terminals": {"users": _USERS}}, "users[name='bob'].persona", id="users-block"
    ),
    pytest.param(
        {"modules": {"web_terminals": {"users": _USERS}}},
        "users[name='bob'].persona",
        id="users-nested",
    ),
    pytest.param(
        {
            "modules.web_terminals.users": _USERS,
            "modules": {"web_terminals": {"users": [{"name": "bob", "tier": "readonly"}]}},
        },
        "users[name='bob'].persona",
        id="users-spelled-twice",
    ),
    pytest.param(
        {
            "modules.web_terminals.users": [
                {"name": "bob", "persona": "readonly", "tier": "readwrite"}
            ]
        },
        "users[name='bob'].persona",
        id="users-beside-tier",
    ),
    pytest.param(
        {"modules.web_terminals.authorization.roles": _ROLES},
        "authorization.roles.viewer.persona",
        id="role",
    ),
    pytest.param(
        {"modules": {"web_terminals": {"authorization": {"roles": _ROLES}}}},
        "authorization.roles.viewer.persona",
        id="role-nested",
    ),
    pytest.param(
        {"modules.web_terminals.authorization.roles.viewer.persona": "readonly"},
        "authorization.roles.viewer.persona",
        id="role-dotted",
    ),
    pytest.param(
        {"modules.web_terminals.default_persona": "readonly"}, "default_persona", id="default"
    ),
    pytest.param(
        {"modules": {"web_terminals": {"default_persona": "readonly"}}},
        "default_persona",
        id="default-nested",
    ),
]


@pytest.mark.parametrize(("config", "key"), _SPELLINGS)
def test_every_spelling_is_refused_naming_the_key(config: dict[str, Any], key: str) -> None:
    with pytest.raises(RetiredSpellingError) as refused:
        refuse_unsafe_spellings({"config": config}, "profile.yml")

    message = str(refused.value)
    assert message.startswith("profile.yml: ")
    assert f"`modules.web_terminals.{key}` is retired" in message
    assert "tier" in refused.value.hand_fix


@pytest.mark.parametrize(
    "config",
    [
        {"modules.web_terminals.users": [{"name": "bob", "tier": "readonly"}, "carol"]},
        {"modules.web_terminals.authorization.roles": {"persona": {"tier": "readonly"}}},
        {"modules.web_terminals.users": "not-a-list"},
        {"persona": "unrelated", "web.persona": 1},
    ],
    ids=["current", "role-named-persona", "wrong-shape", "elsewhere"],
)
def test_nothing_else_is_refused(config: dict[str, Any]) -> None:
    refuse_retired_tier_pins({"config": config}, "profile.yml")


def _repo_with_a_wide_default(tmp_path: Path) -> Path:
    """A repository stamped current, whose default tier may write.

    The stamp leaves the upgrade gate nothing to say, so the refusal is the
    parse point's own.
    """
    root = build_exemplar_repo(tmp_path / "als-exemplar")
    write_deployment_stamp(root, current_deployment_format())
    profile = root / "profile.yml"
    text = profile.read_text(encoding="utf-8")
    assert text.count("default_tier: readonly") == 1
    profile.write_text(
        text.replace("default_tier: readonly", "default_tier: readwrite"), encoding="utf-8"
    )
    return root


def _validate(root: Path) -> tuple[int, str]:
    result = CliRunner().invoke(validate, ["--repo", str(root)])
    return result.exit_code, " ".join(result.output.split())


def test_a_current_repository_with_a_retired_pin_does_not_validate(tmp_path: Path) -> None:
    root = _repo_with_a_wide_default(tmp_path)
    code, said = _validate(root)
    assert code == 0, said

    profile = root / "profile.yml"
    text = profile.read_text(encoding="utf-8")
    pin = "        index: 1\n        tier: readonly\n"
    assert text.count(pin) == 1
    profile.write_text(text.replace(pin, pin.replace("tier:", "persona:")), encoding="utf-8")

    code, said = _validate(root)

    assert code != 0
    assert "users[name='bob'].persona" in said
    assert "spell the key `tier:`" in said


def test_a_retired_default_does_not_yield_to_a_parents_default(tmp_path: Path) -> None:
    root = build_exemplar_repo(tmp_path / "als-exemplar")
    profile = root / "profile.yml"
    text = profile.read_text(encoding="utf-8")
    profile.write_text(
        "extends: base.yml\n"
        + text.replace("default_tier: readonly", "default_persona: readonly", 1),
        encoding="utf-8",
    )
    (root / "base.yml").write_text(
        "config:\n  modules.web_terminals.default_tier: readwrite\n", encoding="utf-8"
    )

    with pytest.raises(BuildProfileError, match="default_persona` is retired"):
        resolve_build_profile(profile, None)


@pytest.mark.parametrize(
    "pair",
    [
        "config.modules.web_terminals.users=[{name: bob, persona: readonly}]",
        "config.modules.web_terminals={users: [{name: bob, persona: readonly}]}",
        "config.modules.web_terminals.authorization.roles.viewer.persona=readonly",
    ],
    ids=["users", "block", "role"],
)
def test_a_set_pair_is_refused_and_its_tier_spelling_is_not(pair: str) -> None:
    with pytest.raises(BuildProfileError) as refused:
        cli_edit_layer((pair,))

    message = str(refused.value)
    assert message.startswith("--set: ")
    assert message.endswith("spell `tier` in the pair instead of `persona`.")

    cli_edit_layer((pair.replace("persona", "tier"),))


def test_osprey_set_leaves_the_profile_as_it_is(tmp_path: Path) -> None:
    root = _repo_with_a_wide_default(tmp_path)
    before = (root / "profile.yml").read_bytes()

    result = CliRunner().invoke(
        set_command,
        [
            "--repo",
            str(root),
            "config.modules.web_terminals.users=[{name: bob, persona: readonly}]",
        ],
    )

    assert result.exit_code != 0
    assert "is retired" in result.output
    assert (root / "profile.yml").read_bytes() == before
