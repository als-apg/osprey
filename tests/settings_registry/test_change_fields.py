"""The registry's change fields: direction, proposable, acts_outside, strict, change_rules.

Every case writes a small manifest into ``tmp_path``. Each refusal breaks a
valid manifest in exactly one place, and the resolver ``change_fields`` is held
to its three answers: a key's own row, a placeholder key, a map's ``item``.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import pytest
import yaml

from osprey.settings_registry import (
    CHANGE_MARKS,
    ChangeFields,
    ChangeRules,
    Direction,
    DirectionKind,
    SettingsRegistry,
    SettingsRegistryError,
    load_registry,
)


def _family(keys: list[str]) -> dict[str, Any]:
    return {
        "label": "A family",
        "meaning": "What it decides.",
        "scope": "login",
        "change_by": "profile",
        "agent_may_change": False,
        "safety": True,
        "takes_effect": "rebuild",
        "keys": keys,
    }


_POLICIES = ["always", "selective", "skip"]

#: A valid manifest carrying every direction form and the change rules.
BASE: dict[str, Any] = {
    "keys": {
        "approval.tools": {
            "default": {},
            "type": "map",
            "item": {
                "type": "enum",
                "values": _POLICIES,
                "proposable": True,
                "direction": "strict-first",
            },
        },
        "approval.tools.publish": {
            "default": "derived",
            "type": "enum",
            "values": _POLICIES,
            "proposable": True,
            "direction": "strict-first",
            "acts_outside": True,
        },
        "approval.tools.writer": {"default": "derived", "type": "enum", "values": _POLICIES},
        "apps.<app>.mode": {
            "default": "a",
            "type": "enum",
            "values": ["a", "b"],
            "proposable": True,
            "direction": {"safe": "a"},
        },
        "review.enabled": {
            "default": False,
            "type": "bool",
            "proposable": True,
            "direction": {"safe": True},
            "strict": True,
        },
        "review.time_limit": {
            "default": 60.0,
            "type": "number",
            "proposable": True,
            "direction": {"range": "high-safe"},
        },
        "review.modes": {
            "default": ["readwrite"],
            "type": "list",
            "proposable": True,
            "direction": {"members": ["readonly", "readwrite"]},
        },
        "review.prompt": {"default": "reviewer.md", "type": "text"},
    },
    "setting_families": {
        "approval": _family(["approval.*"]),
        "apps": _family(["apps.<app>.*"]),
        "review": _family(["review.*"]),
    },
    "change_rules": {
        "accept_all_skips": ["loosens"],
    },
}


def _write(tmp_path: Path, document: dict[str, Any]) -> Path:
    path = tmp_path / "manifest.yml"
    path.write_text(yaml.safe_dump(document, sort_keys=False), encoding="utf-8")
    return path


def _load(tmp_path: Path, document: dict[str, Any] | None = None) -> SettingsRegistry:
    return load_registry(_write(tmp_path, BASE if document is None else document))


def _broken(tmp_path: Path, dotted: str, **fields: Any) -> str:
    document = copy.deepcopy(BASE)
    row = document["keys"][dotted]
    for name, value in fields.items():
        if value is None:
            row.pop(name, None)
        else:
            row[name] = value
    with pytest.raises(SettingsRegistryError) as caught:
        _load(tmp_path, document)
    return str(caught.value)


# ── typed fields ────────────────────────────────────────────────────────────


def test_each_direction_form_is_typed_on_its_row(tmp_path: Path) -> None:
    reg = _load(tmp_path)
    assert reg.keys["approval.tools.publish"].direction == Direction(DirectionKind.STRICT_FIRST)
    assert reg.keys["review.enabled"].direction == Direction(DirectionKind.SAFE, True)
    assert reg.keys["review.time_limit"].direction == Direction(DirectionKind.RANGE, "high-safe")
    assert reg.keys["review.modes"].direction == Direction(
        DirectionKind.MEMBERS, ("readonly", "readwrite")
    )


def test_the_change_flags_are_exposed_on_the_key_row(tmp_path: Path) -> None:
    reg = _load(tmp_path)
    publish, enabled = reg.keys["approval.tools.publish"], reg.keys["review.enabled"]
    assert publish.proposable and publish.acts_outside and not publish.strict
    assert enabled.proposable and enabled.strict and not enabled.acts_outside


def test_a_row_without_change_fields_is_not_proposable(tmp_path: Path) -> None:
    row = _load(tmp_path).keys["review.prompt"]
    assert row.change == ChangeFields()
    assert not row.proposable and row.direction is None


def test_a_map_item_carries_the_change_fields_of_its_children(tmp_path: Path) -> None:
    row = _load(tmp_path).keys["approval.tools"]
    assert row.item_change == ChangeFields(
        proposable=True, direction=Direction(DirectionKind.STRICT_FIRST)
    )
    assert not row.proposable


# ── the resolver ────────────────────────────────────────────────────────────


def test_a_key_resolves_to_its_own_row(tmp_path: Path) -> None:
    reg = _load(tmp_path)
    assert reg.change_fields("approval.tools.publish") == reg.keys["approval.tools.publish"].change
    assert reg.change_fields(("review", "enabled")) == reg.keys["review.enabled"].change


def test_a_listed_tool_that_is_not_proposable_resolves_to_its_own_row(tmp_path: Path) -> None:
    assert _load(tmp_path).change_fields("approval.tools.writer") == ChangeFields()


def test_an_unlisted_tool_resolves_to_the_item_fallback(tmp_path: Path) -> None:
    reg = _load(tmp_path)
    fields = reg.change_fields("approval.tools.some_app_tool")
    assert fields == reg.keys["approval.tools"].item_change
    assert fields is not None and fields.proposable and not fields.acts_outside


def test_a_path_under_a_placeholder_key_resolves_to_it(tmp_path: Path) -> None:
    reg = _load(tmp_path)
    assert reg.change_fields("apps.logbook.mode") == reg.keys["apps.<app>.mode"].change


def test_a_path_no_row_answers_resolves_to_none(tmp_path: Path) -> None:
    reg = _load(tmp_path)
    assert reg.change_fields("review.nothing") is None
    assert reg.change_fields("approval.tools.publish.deeper") is None
    assert reg.change_fields("unknown") is None


# ── refusals ────────────────────────────────────────────────────────────────


def test_a_proposable_key_without_a_direction_is_refused(tmp_path: Path) -> None:
    message = _broken(tmp_path, "review.time_limit", direction=None)
    assert "'review.time_limit': a proposable setting needs a direction" in message


def test_a_proposable_item_without_a_direction_is_refused(tmp_path: Path) -> None:
    document = copy.deepcopy(BASE)
    del document["keys"]["approval.tools"]["item"]["direction"]
    with pytest.raises(SettingsRegistryError, match="item: a proposable setting needs a direction"):
        _load(tmp_path, document)


@pytest.mark.parametrize("flag", ["proposable", "acts_outside", "strict"])
def test_a_change_flag_must_be_a_bool(tmp_path: Path, flag: str) -> None:
    assert f"{flag} must be true or false" in _broken(tmp_path, "review.enabled", **{flag: "yes"})


@pytest.mark.parametrize(
    ("dotted", "direction", "complaint"),
    [
        ("review.enabled", "loosest-first", "direction must be strict-first or one of"),
        ("review.enabled", {"safe": True, "range": "low-safe"}, "direction must be"),
        ("review.enabled", {"sideways": 1}, "unknown direction form 'sideways'"),
        ("review.enabled", {"safe": "yes"}, "safe value of a bool must be true or false"),
        ("approval.tools.publish", {"safe": "never"}, "safe value 'never' is not one of"),
        ("review.prompt", "strict-first", "strict-first needs at least two values"),
        ("review.enabled", {"range": "low-safe"}, "range needs type int or number"),
        ("review.time_limit", {"range": "middle"}, "range must be low-safe or high-safe"),
        ("review.enabled", {"members": [True]}, "members needs type list"),
        ("review.modes", {"members": []}, "members must be a non-empty list"),
    ],
)
def test_a_malformed_direction_is_refused(
    tmp_path: Path, dotted: str, direction: Any, complaint: str
) -> None:
    assert complaint in _broken(tmp_path, dotted, direction=direction)


def test_an_unknown_item_field_is_still_refused(tmp_path: Path) -> None:
    document = copy.deepcopy(BASE)
    document["keys"]["approval.tools"]["item"]["label"] = "Policy"
    with pytest.raises(SettingsRegistryError, match="item has unknown field 'label'"):
        _load(tmp_path, document)


# ── change_rules ────────────────────────────────────────────────────────────


def test_the_change_rules_are_read(tmp_path: Path) -> None:
    assert _load(tmp_path).change_rules == ChangeRules(accept_all_skips=frozenset({"loosens"}))


def test_absent_change_rules_are_the_strictest(tmp_path: Path) -> None:
    document = copy.deepcopy(BASE)
    del document["change_rules"]
    rules = _load(tmp_path, document).change_rules
    assert rules.accept_all_skips == frozenset(CHANGE_MARKS)


@pytest.mark.parametrize(
    ("rules", "complaint"),
    [
        (["loosens"], "change_rules must be a mapping"),
        ({"surprise": []}, "change_rules: unknown field 'surprise'"),
        ({"accept_all_skips": ["widens"]}, "'widens' is not a mark"),
        ({"accept_all_skips": "loosens"}, "change_rules accept_all_skips: must be a list"),
        ({"accept_all_skips": [""]}, "change_rules accept_all_skips: must be a list of names"),
        # The reason rule is gone: no line needs a reason.
        ({"reason_required_for": ["loosens"]}, "unknown field 'reason_required_for'"),
    ],
)
def test_malformed_change_rules_are_refused(tmp_path: Path, rules: Any, complaint: str) -> None:
    document = copy.deepcopy(BASE)
    if isinstance(rules, dict):
        document["change_rules"] = {**BASE["change_rules"], **rules}
    else:
        document["change_rules"] = rules
    with pytest.raises(SettingsRegistryError) as caught:
        _load(tmp_path, document)
    assert complaint in str(caught.value)


def test_change_rules_missing_a_list_are_refused(tmp_path: Path) -> None:
    document = copy.deepcopy(BASE)
    del document["change_rules"]["accept_all_skips"]
    with pytest.raises(
        SettingsRegistryError, match="change_rules accept_all_skips: must be a list of names"
    ):
        _load(tmp_path, document)
