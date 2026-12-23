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


@pytest.mark.parametrize(
    ("path", "key"),
    [
        pytest.param("approval.tools.publish", "approval.tools.publish", id="dotted-key"),
        pytest.param(("review", "enabled"), "review.enabled", id="segments"),
        pytest.param("apps.logbook.mode", "apps.<app>.mode", id="under-a-placeholder-key"),
    ],
)
def test_a_path_resolves_to_its_key_row(
    tmp_path: Path, path: str | tuple[str, ...], key: str
) -> None:
    reg = _load(tmp_path)
    assert reg.change_fields(path) == reg.keys[key].change


def test_a_listed_tool_that_is_not_proposable_resolves_to_its_own_row(tmp_path: Path) -> None:
    assert _load(tmp_path).change_fields("approval.tools.writer") == ChangeFields()


def test_an_unlisted_tool_resolves_to_the_item_fallback(tmp_path: Path) -> None:
    reg = _load(tmp_path)
    fields = reg.change_fields("approval.tools.some_app_tool")
    assert fields == reg.keys["approval.tools"].item_change
    assert fields is not None and fields.proposable and not fields.acts_outside


@pytest.mark.parametrize("path", ["review.nothing", "approval.tools.publish.deeper", "unknown"])
def test_a_path_no_row_answers_resolves_to_none(tmp_path: Path, path: str) -> None:
    assert _load(tmp_path).change_fields(path) is None


# ── refusals ────────────────────────────────────────────────────────────────


#: Marks a field the test removes from its row.
_ABSENT = object()

#: The policy map's item, proposable but without a direction.
_ITEM_WITHOUT_DIRECTION = {"type": "enum", "values": _POLICIES, "proposable": True}


@pytest.mark.parametrize(
    ("dotted", "field", "value", "complaint"),
    [
        pytest.param(
            "review.time_limit",
            "direction",
            _ABSENT,
            "'review.time_limit': a proposable setting needs a direction",
            id="proposable-key-without-a-direction",
        ),
        pytest.param(
            "review.time_limit",
            "direction",
            None,
            "'review.time_limit': a proposable setting needs a direction",
            id="proposable-key-with-a-null-direction",
        ),
        pytest.param(
            "approval.tools",
            "item",
            _ITEM_WITHOUT_DIRECTION,
            "item: a proposable setting needs a direction",
            id="proposable-item-without-a-direction",
        ),
        pytest.param(
            "approval.tools",
            "item",
            {**_ITEM_WITHOUT_DIRECTION, "direction": None},
            "item: a proposable setting needs a direction",
            id="proposable-item-with-a-null-direction",
        ),
        # A change flag is a bool.
        ("review.enabled", "proposable", "yes", "proposable must be true or false"),
        ("review.enabled", "acts_outside", "yes", "acts_outside must be true or false"),
        ("review.enabled", "strict", "yes", "strict must be true or false"),
        # A malformed direction.
        (
            "review.enabled",
            "direction",
            "loosest-first",
            "direction must be strict-first or one of",
        ),
        ("review.enabled", "direction", {"safe": True, "range": "low-safe"}, "direction must be"),
        ("review.enabled", "direction", {"sideways": 1}, "unknown direction form 'sideways'"),
        (
            "review.enabled",
            "direction",
            {"safe": "yes"},
            "safe value of a bool must be true or false",
        ),
        (
            "approval.tools.publish",
            "direction",
            {"safe": "never"},
            "safe value 'never' is not one of",
        ),
        ("review.prompt", "direction", "strict-first", "strict-first needs at least two values"),
        ("review.enabled", "direction", {"range": "low-safe"}, "range needs type int or number"),
        (
            "review.time_limit",
            "direction",
            {"range": "middle"},
            "range must be low-safe or high-safe",
        ),
        ("review.enabled", "direction", {"members": [True]}, "members needs type list"),
        ("review.modes", "direction", {"members": []}, "members must be a non-empty list"),
    ],
)
def test_a_malformed_change_field_is_refused(
    tmp_path: Path, dotted: str, field: str, value: Any, complaint: str
) -> None:
    document = copy.deepcopy(BASE)
    row = document["keys"][dotted]
    if value is _ABSENT:
        del row[field]
    else:
        row[field] = value
    with pytest.raises(SettingsRegistryError) as caught:
        _load(tmp_path, document)
    assert complaint in str(caught.value)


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
        (
            {"accept_all_skips": ["loosens"], "surprise": []},
            "change_rules: unknown field 'surprise'",
        ),
        ({"accept_all_skips": ["widens"]}, "'widens' is not a mark"),
        ({"accept_all_skips": "loosens"}, "change_rules accept_all_skips: must be a list"),
        ({"accept_all_skips": [""]}, "change_rules accept_all_skips: must be a list of names"),
        pytest.param(
            {},
            "change_rules accept_all_skips: must be a list of names",
            id="missing-list",
        ),
    ],
)
def test_malformed_change_rules_are_refused(tmp_path: Path, rules: Any, complaint: str) -> None:
    with pytest.raises(SettingsRegistryError) as caught:
        _load(tmp_path, {**BASE, "change_rules": rules})
    assert complaint in str(caught.value)


def test_a_path_two_placeholder_keys_claim_reads_one_row(tmp_path: Path) -> None:
    from osprey.settings_changes.judge import key_type

    document = copy.deepcopy(BASE)
    document["keys"]["apps.<app>.mode"] = {
        "default": "a",
        "type": "enum",
        "values": ["a", "b"],
        "proposable": True,
        "direction": {"safe": "a"},
    }
    document["keys"]["apps.logbook.<field>"] = {
        "default": "x",
        "type": "enum",
        "values": ["x", "y"],
        "proposable": True,
        "direction": {"safe": "x"},
    }
    reg = _load(tmp_path, document)
    _kind, values = key_type(reg, "apps.logbook.mode")
    (row,) = (row for row in reg.keys.values() if row.values == values)
    assert reg.change_fields("apps.logbook.mode") == row.change
