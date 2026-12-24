"""The Phoebus bridge's keys are refused, in one sentence, wherever a profile spells them.

The bridge (the ``phoebus`` MCP server that drove a running Phoebus product)
is gone, so its ``config:`` section, its server entry, every second instance
declared with ``extends: phoebus`` and a per-tool approval policy for one of
its tools name something that no longer exists. Each is refused at the one
parse point every profile document passes (``refuse_retired_spellings``): the
error names the key, says the bridge was removed and names
``osprey init --revalidate``, which deletes it.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from osprey.cli.build_profile_document import (
    RETIRED_BRIDGE_TOOLS,
    RetiredSpellingError,
    refuse_retired_spellings,
)
from tests.cli.test_person_layer_acceptance import (
    _build,
    _deployment,
    _edit_profile,
    _validate,
    _write_tier,
)


def _sentence(source: str, key: str) -> str:
    return (
        f"{source}: `{key}` is retired because the Phoebus bridge was removed. "
        "Run `osprey init --revalidate` to delete it."
    )


@pytest.mark.parametrize(
    ("config", "key"),
    [
        ({"phoebus.host": "127.0.0.1"}, "phoebus.host"),
        ({"phoebus": {"port": 7979}}, "phoebus"),
        ({"phoebus": {}}, "phoebus"),
        ({"claude_code.servers.phoebus.enabled": True}, "claude_code.servers.phoebus.enabled"),
        (
            {"claude_code": {"servers": {"phoebus": {"enabled": True}}}},
            "claude_code.servers.phoebus",
        ),
        (
            {"claude_code.servers": {"phoebus2": {"extends": "phoebus", "env": {"A": "b"}}}},
            "claude_code.servers.phoebus2",
        ),
        (
            {"claude_code.servers.screens.extends": "phoebus"},
            "claude_code.servers.screens.extends",
        ),
        ({"approval.tools.phoebus_drive": "always"}, "approval.tools.phoebus_drive"),
        ({"approval": {"tools": {"phoebus_snapshot": "skip"}}}, "approval.tools.phoebus_snapshot"),
    ],
    ids=[
        "section-dotted",
        "section-nested",
        "section-bare",
        "server-dotted",
        "server-nested",
        "clone",
        "clone-dotted",
        "drive-policy",
        "read-tool-policy",
    ],
)
def test_every_bridge_key_is_refused_at_the_parse_point(config: dict, key: str) -> None:
    with pytest.raises(RetiredSpellingError) as refused:
        refuse_retired_spellings({"config": config}, "profile.yml")
    assert str(refused.value) == _sentence("profile.yml", key)


def test_every_bridge_tool_policy_is_refused() -> None:
    for tool in RETIRED_BRIDGE_TOOLS:
        with pytest.raises(RetiredSpellingError):
            refuse_retired_spellings({"config": {f"approval.tools.{tool}": "always"}}, "p")


def test_a_set_pair_is_told_to_drop_the_pair() -> None:
    with pytest.raises(RetiredSpellingError) as refused:
        refuse_retired_spellings({"config": {"phoebus.port": 7980}}, "--set")
    assert str(refused.value.on_the_command_line()) == (
        "--set: `phoebus.port` is retired because the Phoebus bridge was removed; drop the pair."
    )


@pytest.mark.parametrize(
    "config",
    [
        {"claude_code.servers": {"bluesky2": {"extends": "bluesky"}}},
        {"approval.tools.entry_create": "always"},
        {"web.panels.screens": {"url": "http://display:6080"}},
        {"screen_capture.output_dir": "_agent_data/screens"},
    ],
    ids=["other-clone", "other-policy", "custom-panel", "screen-capture"],
)
def test_a_neighbouring_key_is_not_refused_by_this_rule(config: dict) -> None:
    refuse_retired_spellings({"config": config}, "profile.yml")


def _squeezed(text: str) -> str:
    """*text* without whitespace: the build's log wraps a long path across lines."""
    return "".join(text.split())


@pytest.mark.slow
@pytest.mark.parametrize("place", ["profile", "tier"])
def test_build_and_validate_refuse_with_the_same_sentence(tmp_path: Path, place: str) -> None:
    repo = _deployment(tmp_path)
    key = "phoebus.agent_access"
    if place == "profile":
        _edit_profile(repo, lambda config: config.__setitem__(key, "read"))
        source = str(repo / "profile.yml")
    else:
        _write_tier(repo, "readonly", f"config:\n  {key}: read\n")
        source = "tiers/readonly.yml"

    built = _build(repo)
    validated = _validate(repo)

    assert built.exit_code != 0, built.output
    assert validated.exit_code != 0, validated.output
    sentence = _squeezed(_sentence(source, key))
    assert sentence in _squeezed(built.output), built.output
    assert sentence in _squeezed(validated.output), validated.output
