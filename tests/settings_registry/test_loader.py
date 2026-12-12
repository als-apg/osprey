"""The settings registry loader: typed records, family grammar, derivations, refusals.

Every case writes a small manifest into ``tmp_path``. Each refusal has one
negative case that breaks a valid manifest in exactly one place. The packaged
manifest is read only at the end, for the live facts the page's live switches
and notes are built on.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import pytest
import yaml

from osprey import settings_registry
from osprey.settings_registry import (
    ChangeBy,
    Scope,
    SettingsRegistryError,
    TakesEffect,
    ValueType,
    load_registry,
)


def _family(keys: list[str], *, may_change: bool, **extra: Any) -> dict[str, Any]:
    family = {
        "label": "A family",
        "meaning": "What it decides.",
        "scope": "deployment",
        "change_by": "profile",
        "agent_may_change": may_change,
        "safety": not may_change,
        "takes_effect": "rebuild",
        "keys": keys,
    }
    family.update(extra)
    return family


#: A valid manifest exercising every feature the loader reads.
BASE: dict[str, Any] = {
    "keys": {
        "control_system": {"default": "n/a"},
        "control_system.writes": {
            "default": "never",
            "type": "enum",
            "values": ["never", "always"],
            "label": "Writes",
        },
        "approval": {"default": "n/a", "type": "map", "label": "Approval settings"},
        "approval.enabled": {
            "default": True,
            "type": "bool",
            "label": "Approval",
        },
        "approval.tools": {
            "default": {},
            "type": "map",
            "label": "Per-tool policy",
            "item": {"type": "enum", "values": ["ask", "allow"]},
        },
        "approval.tools.<tool>": {
            "default": "ask",
            "type": "enum",
            "values": ["ask", "allow"],
            "label": "Tool policy",
        },
        "hooks": {"default": "n/a"},
        "hooks.debug": {"default": False},
        "hooks.timeout": {"default": 5},
        "simulation.state_dir": {"default": "derived", "runtime_write": True},
        "web.panels.<app-panel>.access": {"default": "n/a"},
        "web.panels.<app-panel>.title": {"default": "n/a"},
        "web_terminal": {"default": "n/a"},
        "web_terminal.shell": {"default": "bash"},
        "project_name": {
            "default": "derived",
            "derived_from": "the top-level `project_name:` field sets it",
        },
        "claude_code.effort": {
            "default": "high",
            "type": "enum",
            "values": ["low", "high"],
            "label": "Effort",
        },
    },
    "page_sections": [
        {"id": "permissions", "label": "Permissions"},
        {"id": "assistant", "label": "Assistant"},
    ],
    "setting_families": {
        "write-access": _family(["control_system.*"], may_change=False),
        "approval": _family(["approval.*"], may_change=False, page="permissions"),
        "guards": _family(
            ["hooks.*", "web_terminal.*"],
            may_change=False,
            protects_unlisted=[{"path": "artifacts.*", "reason": "read in code, no key"}],
        ),
        "workspace": _family(["simulation.state_dir"], may_change=False),
        "applications": _family(
            ["web.panels.<app-panel>.access", "web.panels.<app-panel>.*"], may_change=True
        ),
        "diagnostics": _family(
            ["hooks.debug"],
            may_change=True,
            exempts_unlisted=[{"path": "web_terminal.port", "reason": "read in code, no key"}],
        ),
        "identity": _family(["project_name"], may_change=True),
        "model": _family(["claude_code.*"], may_change=True, page="assistant"),
    },
}


def _write(tmp_path: Path, document: dict[str, Any]) -> Path:
    path = tmp_path / "manifest.yml"
    path.write_text(yaml.safe_dump(document, sort_keys=False), encoding="utf-8")
    return path


def _load(tmp_path: Path, document: dict[str, Any] | None = None):
    return load_registry(_write(tmp_path, BASE if document is None else document))


def _broken(tmp_path: Path, mutate) -> str:
    document = copy.deepcopy(BASE)
    mutate(document)
    with pytest.raises(SettingsRegistryError) as excinfo:
        _load(tmp_path, document)
    return str(excinfo.value)


# --- records ----------------------------------------------------------------


def test_records_are_typed(tmp_path: Path) -> None:
    reg = _load(tmp_path)
    writes = reg.keys["control_system.writes"]
    assert writes.type is ValueType.ENUM
    assert writes.values == ("never", "always")
    assert writes.label == "Writes"
    assert writes.raw["default"] == "never"
    assert reg.keys["simulation.state_dir"].runtime_write is True
    assert reg.keys["hooks.timeout"].type is None
    assert list(reg.keys)[:2] == ["control_system", "control_system.writes"]
    assert [section.id for section in reg.sections] == ["permissions", "assistant"]
    approval = reg.families[1]
    assert approval.id == "approval"
    assert approval.scope is Scope.DEPLOYMENT
    assert approval.change_by is ChangeBy.PROFILE
    assert approval.takes_effect is TakesEffect.REBUILD
    assert approval.page == "permissions"
    assert reg.families[0].page is None


def test_records_are_read_only(tmp_path: Path) -> None:
    reg = _load(tmp_path)
    with pytest.raises(TypeError):
        reg.keys["x"] = reg.keys["hooks"]  # type: ignore[index]
    with pytest.raises(TypeError):
        reg.keys["hooks"].raw["default"] = 1  # type: ignore[index]
    with pytest.raises(AttributeError):
        reg.families[0].label = "other"  # type: ignore[misc]


def test_a_live_family_without_keys_loads(tmp_path: Path) -> None:
    """A family changed on the page and live at once may claim no config key."""
    document = copy.deepcopy(BASE)
    document["setting_families"]["notes"] = _family(
        [], may_change=False, scope="login", change_by="page", takes_effect="live"
    )
    reg = _load(tmp_path, document)
    notes = next(family for family in reg.families if family.id == "notes")
    assert notes.takes_effect is TakesEffect.LIVE
    assert notes.change_by is ChangeBy.PAGE
    assert notes.scope is Scope.LOGIN
    assert notes.keys == ()
    assert notes.page is None
    assert all(reg.family_of(dotted).id != "notes" for dotted in reg.keys)


def test_page_fields_are_typed(tmp_path: Path) -> None:
    document = copy.deepcopy(BASE)
    document["keys"]["approval.tools.<tool>"]["group"] = "Logbook"
    document["keys"]["hooks.timeout"]["secret"] = True
    document["page_sections"][0].update(
        provisional=True,
        copy={
            "asks": "Asks me first",
            "intro": ["The write switch decides first.", "Approval is per action."],
            "empty": {"optional": "no channel has a limit", "exclusive": "every write refused"},
        },
    )
    reg = _load(tmp_path, document)
    assert reg.keys["approval.tools.<tool>"].group == "Logbook"
    assert reg.keys["hooks.timeout"].secret is True
    assert reg.keys["control_system.writes"].secret is False
    assert reg.keys["control_system.writes"].group is None
    permissions, assistant = reg.sections
    assert permissions.provisional is True
    assert permissions.copy["asks"] == "Asks me first"
    assert permissions.copy["intro"] == (
        "The write switch decides first.",
        "Approval is per action.",
    )
    assert permissions.copy["empty"]["exclusive"] == "every write refused"
    assert assistant.provisional is False
    assert dict(assistant.copy) == {}
    with pytest.raises(TypeError):
        permissions.copy["asks"] = "x"  # type: ignore[index]
    with pytest.raises(TypeError):
        permissions.copy["empty"]["optional"] = "x"  # type: ignore[index]


# --- family grammar ---------------------------------------------------------


@pytest.mark.parametrize(
    ("dotted", "family"),
    [
        ("control_system", "write-access"),  # trailing .* claims the key itself
        ("control_system.writes", "write-access"),
        ("hooks.debug", "diagnostics"),  # exact glob beats hooks.*
        ("hooks.timeout", "guards"),
        ("web.panels.<app-panel>.access", "applications"),
        ("simulation.state_dir", "workspace"),
        ("approval.tools.<tool>", "approval"),
    ],
)
def test_family_of_picks_the_most_specific_glob(tmp_path: Path, dotted: str, family: str) -> None:
    assert _load(tmp_path).family_of(dotted).id == family


def test_family_of_unknown_key(tmp_path: Path) -> None:
    with pytest.raises(KeyError):
        _load(tmp_path).family_of("nope")


def test_literal_segments_outrank_wildcards(tmp_path: Path) -> None:
    document = copy.deepcopy(BASE)
    document["keys"]["web.panels.main.access"] = {"default": "n/a"}
    document["setting_families"]["identity"]["keys"].append("web.panels.main.access")
    assert _load(tmp_path, document).family_of("web.panels.main.access").id == "identity"


# --- derivations ------------------------------------------------------------


def test_agent_protected_patterns(tmp_path: Path) -> None:
    assert _load(tmp_path).agent_protected_patterns() == (
        "control_system.*",
        "approval.*",
        "hooks.*",
        "web_terminal.*",
        "artifacts.*",
        "simulation.state_dir",  # exact runtime_write glob is emitted bare
    )


def test_exact_non_runtime_glob_and_placeholders_emit_subtree(tmp_path: Path) -> None:
    document = copy.deepcopy(BASE)
    document["setting_families"]["applications"]["agent_may_change"] = False
    document["setting_families"]["identity"]["agent_may_change"] = False
    patterns = _load(tmp_path, document).agent_protected_patterns()
    assert "web.panels.*.access.*" in patterns
    assert "web.panels.*.*" in patterns
    assert "project_name.*" in patterns


def test_agent_exemptions(tmp_path: Path) -> None:
    # hooks.debug lies strictly below hooks.*; web_terminal.port is unlisted.
    # project_name and claude_code.* are under no protected glob, so no exemption.
    assert _load(tmp_path).agent_exemptions() == frozenset(
        {("hooks", "debug"), ("web_terminal", "port")}
    )


def test_glob_root_is_never_exempted(tmp_path: Path) -> None:
    # "hooks" is the root of the protected hooks.* glob; claiming it in a
    # family the agent may change exempts nothing.
    document = copy.deepcopy(BASE)
    document["setting_families"]["diagnostics"]["keys"].append("hooks")
    assert ("hooks",) not in _load(tmp_path, document).agent_exemptions()


def test_runtime_write_path_keys(tmp_path: Path) -> None:
    assert _load(tmp_path).runtime_write_path_keys() == ("simulation.state_dir",)


def test_derived_key_phrases(tmp_path: Path) -> None:
    assert dict(_load(tmp_path).derived_key_phrases()) == {
        "project_name": "the top-level `project_name:` field sets it"
    }


# --- packaged registry ------------------------------------------------------


def test_registry_is_cached_over_the_packaged_manifest(monkeypatch, tmp_path: Path) -> None:
    path = _write(tmp_path, BASE)
    monkeypatch.setattr(settings_registry, "packaged_manifest_path", lambda: path)
    settings_registry.registry.cache_clear()
    try:
        first = settings_registry.registry()
        assert first is settings_registry.registry()
        assert "hooks.debug" in first.keys
    finally:
        settings_registry.registry.cache_clear()


def test_packaged_manifest_path_points_into_the_package() -> None:
    path = settings_registry.packaged_manifest_path()
    assert path.name == "config_key_manifest.yml"
    assert path.parent.name == "profiles"


# --- refusals: one negative case each --------------------------------------


def _set(path: list[str], value: Any):
    def mutate(document: dict[str, Any]) -> None:
        node = document
        for name in path[:-1]:
            node = node[name]
        node[path[-1]] = value

    return mutate


def _delete(path: list[str]):
    def mutate(document: dict[str, Any]) -> None:
        node = document
        for name in path[:-1]:
            node = node[name]
        del node[path[-1]]

    return mutate


REFUSALS = [
    pytest.param(
        _set(["setting_families", "approval", "colour"], "red"),
        ["family 'approval'", "unknown field 'colour'"],
        id="unknown-family-field",
    ),
    pytest.param(
        _set(["page_sections"], [{"id": "permissions", "label": "P", "icon": "x"}]),
        ["unknown field 'icon'"],
        id="unknown-section-field",
    ),
    pytest.param(
        _set(["keys", "approval.tools", "item", "label"], "x"),
        ["key 'approval.tools'", "item has unknown field 'label'"],
        id="unknown-item-field",
    ),
    pytest.param(
        _set(
            ["setting_families", "guards", "protects_unlisted"],
            [{"path": "artifacts.*", "reason": "r", "why": "x"}],
        ),
        ["family 'guards' protects_unlisted", "unknown field 'why'"],
        id="unknown-unlisted-field",
    ),
    pytest.param(
        _delete(["setting_families", "approval", "takes_effect"]),
        ["family 'approval'", "missing takes_effect"],
        id="missing-family-field",
    ),
    pytest.param(
        _set(["setting_families", "approval", "scope"], "site"),
        ["family 'approval'", "unknown scope 'site'"],
        id="unknown-scope",
    ),
    pytest.param(
        _set(["setting_families", "approval", "change_by"], "operator"),
        ["family 'approval'", "unknown change_by 'operator'", "(one of profile, build, page)"],
        id="unknown-change-by",
    ),
    pytest.param(
        _set(["setting_families", "approval", "takes_effect"], "restart"),
        ["family 'approval'", "unknown takes_effect 'restart'", "(one of rebuild, live)"],
        id="unknown-takes-effect",
    ),
    pytest.param(
        _set(["keys", "hooks.timeout", "type"], "float"),
        ["key 'hooks.timeout'", "unknown type 'float'"],
        id="unknown-key-type",
    ),
    pytest.param(
        _set(["keys", "approval.tools", "item"], {"type": "colour"}),
        ["key 'approval.tools' item", "unknown type 'colour'"],
        id="unknown-item-type",
    ),
    pytest.param(
        _set(["setting_families", "approval", "agent_may_change"], "no"),
        ["family 'approval'", "agent_may_change must be true or false"],
        id="non-bool-family-flag",
    ),
    pytest.param(
        _delete(["keys", "control_system.writes", "values"]),
        ["key 'control_system.writes'", "type enum needs values"],
        id="enum-without-values",
    ),
    pytest.param(
        _set(["keys", "approval.tools", "item"], {"type": "enum"}),
        ["key 'approval.tools' item", "type enum needs values"],
        id="item-enum-without-values",
    ),
    pytest.param(
        _delete(["keys", "approval.enabled", "label"]),
        ["key 'approval.enabled'", "needs a type and a label"],
        id="page-shown-key-without-label",
    ),
    pytest.param(
        _delete(["keys", "approval.tools.<tool>", "type"]),
        ["key 'approval.tools.<tool>'", "needs a type and a label"],
        id="page-shown-key-without-type",
    ),
    pytest.param(
        _set(["setting_families", "identity", "keys"], ["project_name", "hooks.*"]),
        ["key 'hooks.timeout'", "tie between families", "guards (hooks.*)", "identity (hooks.*)"],
        id="tie",
    ),
    pytest.param(
        _set(["keys", "logbook.url"], {"default": "n/a"}),
        ["key 'logbook.url'", "belongs to no family"],
        id="orphan-key",
    ),
    pytest.param(
        _set(["setting_families", "identity", "keys"], ["project_name", "build_dir"]),
        ["family 'identity'", "glob 'build_dir' matches no key"],
        id="unmatched-glob",
    ),
    pytest.param(
        _set(["setting_families", "approval", "page"], "checks"),
        ["family 'approval'", "unknown page section 'checks'"],
        id="unknown-section-id",
    ),
    pytest.param(
        _set(["page_sections"], [{"id": "permissions", "label": "P"}] * 2),
        ["page section 'permissions'", "duplicate id"],
        id="duplicate-section-id",
    ),
    pytest.param(
        _set(["setting_families", "diagnostics", "keys"], ["hooks.debug.*"]),
        ["key 'hooks.debug'", "exact glob", "'hooks.debug.*'"],
        id="non-exact-exemption-glob",
    ),
    pytest.param(
        _set(
            ["setting_families", "diagnostics", "exempts_unlisted"],
            [{"path": "web_terminal.<port>", "reason": "r"}],
        ),
        ["exempts_unlisted 'web_terminal.<port>'", "exact path"],
        id="non-exact-unlisted-exemption",
    ),
    pytest.param(
        _set(
            ["setting_families", "diagnostics", "exempts_unlisted"],
            [{"path": "hooks.timeout", "reason": "r"}],
        ),
        ["exempts_unlisted 'hooks.timeout'", "names a manifest key"],
        id="unlisted-exemption-names-a-key",
    ),
    pytest.param(
        _set(
            ["setting_families", "diagnostics", "exempts_unlisted"],
            [{"path": "logbook.url", "reason": "r"}],
        ),
        ["exempts_unlisted 'logbook.url'", "no protected glob covers it"],
        id="unlisted-exemption-uncovered",
    ),
    pytest.param(
        _set(
            ["setting_families", "diagnostics", "exempts_unlisted"],
            [{"path": "web_terminal", "reason": "r"}],
        ),
        ["exempts_unlisted 'web_terminal'", "names a manifest key"],
        id="unlisted-exemption-of-glob-root",
    ),
    pytest.param(
        _set(
            ["setting_families", "guards", "exempts_unlisted"],
            [{"path": "hooks.verbose", "reason": "r"}],
        ),
        ["family 'guards'", "exempts_unlisted in a family the agent may not change"],
        id="exemption-in-protected-family",
    ),
    pytest.param(
        _set(
            ["setting_families", "identity", "protects_unlisted"],
            [{"path": "artifacts.hooks", "reason": "r"}],
        ),
        ["family 'identity'", "protects_unlisted in a family the agent may change"],
        id="protection-in-exempt-family",
    ),
    pytest.param(
        _set(["setting_families", "guards", "protects_unlisted"], [{"path": "artifacts.*"}]),
        ["family 'guards' protects_unlisted", "needs a path and a reason"],
        id="unlisted-without-reason",
    ),
    pytest.param(
        _set(["keys", "hooks.timeout", "runtime_write"], True),
        ["key 'hooks.timeout'", "runtime_write key must be claimed by an exact glob"],
        id="runtime-write-via-subtree-glob",
    ),
    pytest.param(
        _set(["setting_families", "workspace", "agent_may_change"], True),
        ["key 'simulation.state_dir'", "runtime_write key must be claimed"],
        id="runtime-write-in-exempt-family",
    ),
    pytest.param(
        _set(["keys", "hooks.timeout", "runtime_write"], "yes"),
        ["key 'hooks.timeout'", "runtime_write must be true or false"],
        id="non-bool-key-flag",
    ),
    pytest.param(
        _set(["keys", "hooks.timeout", "label"], ""),
        ["key 'hooks.timeout'", "label must be a non-empty string"],
        id="empty-label",
    ),
    pytest.param(
        _set(["keys", "hooks.timeout"], "five"),
        ["key 'hooks.timeout'", "row must be a mapping"],
        id="row-not-a-mapping",
    ),
    pytest.param(
        _set(["keys", "hooks.timeout", "secret"], "yes"),
        ["key 'hooks.timeout'", "secret must be true or false"],
        id="secret-not-a-bool",
    ),
    pytest.param(
        _set(["keys", "control_system.writes", "group"], " "),
        ["key 'control_system.writes'", "group must be a non-empty string"],
        id="empty-group",
    ),
    pytest.param(
        _set(["keys", "hooks.timeout", "group"], "Guards"),
        ["key 'hooks.timeout'", "group needs a label"],
        id="group-without-label",
    ),
    pytest.param(
        _set(["page_sections"], [{"id": "permissions", "label": "P", "provisional": "yes"}]),
        ["page section 'permissions'", "provisional must be true or false"],
        id="provisional-not-a-bool",
    ),
    pytest.param(
        _set(["page_sections"], [{"id": "permissions", "label": "P", "copy": "Asks"}]),
        ["page section 'permissions'", "copy must be a map"],
        id="copy-not-a-map",
    ),
    pytest.param(
        _set(
            ["page_sections"],
            [{"id": "permissions", "label": "P", "copy": {"modes": {"optional": ""}}}],
        ),
        ["page section 'permissions' copy.modes.optional", "must be non-empty text"],
        id="copy-empty-leaf",
    ),
    pytest.param(
        _set(["page_sections"], [{"id": "permissions", "label": "P", "copy": {"limit": 5}}]),
        ["page section 'permissions' copy.limit", "must be non-empty text"],
        id="copy-not-text",
    ),
]


@pytest.mark.parametrize(("mutate", "expected"), REFUSALS)
def test_refusal(tmp_path: Path, mutate, expected: list[str]) -> None:
    message = _broken(tmp_path, mutate)
    for fragment in expected:
        assert fragment in message


def test_every_problem_is_reported_at_once(tmp_path: Path) -> None:
    def mutate(document: dict[str, Any]) -> None:
        document["setting_families"]["approval"]["scope"] = "site"
        document["setting_families"]["identity"]["colour"] = "red"

    message = _broken(tmp_path, mutate)
    assert "unknown scope 'site'" in message
    assert "unknown field 'colour'" in message


def test_missing_families_leave_every_key_orphaned(tmp_path: Path) -> None:
    message = _broken(tmp_path, _delete(["setting_families"]))
    assert "key 'hooks.debug': belongs to no family" in message


def test_not_a_manifest(tmp_path: Path) -> None:
    path = tmp_path / "manifest.yml"
    path.write_text("- a\n- b\n", encoding="utf-8")
    with pytest.raises(SettingsRegistryError, match="keys: mapping"):
        load_registry(path)


def test_unreadable_manifest(tmp_path: Path) -> None:
    with pytest.raises(SettingsRegistryError, match="cannot read"):
        load_registry(tmp_path / "missing.yml")


def test_error_is_a_value_error() -> None:
    assert issubclass(SettingsRegistryError, ValueError)


# --- the packaged live facts -------------------------------------------------


@pytest.fixture(scope="module")
def packaged():
    settings_registry.registry.cache_clear()
    try:
        yield settings_registry.registry()
    finally:
        settings_registry.registry.cache_clear()


def _section_copy(reg, section_id: str):
    return next(section for section in reg.sections if section.id == section_id).copy


def test_notes_have_a_live_family(packaged) -> None:
    notes = next(family for family in packaged.families if family.id == "notes")
    assert notes.takes_effect is TakesEffect.LIVE
    assert notes.change_by is ChangeBy.PAGE
    assert notes.scope is Scope.LOGIN
    assert notes.keys == ()
    assert notes.agent_may_change is False


def test_the_live_switch_words(packaged) -> None:
    live = _section_copy(packaged, "checks")["live_switches"]
    assert live["label"] == "Live switches"
    assert set(live["switches"]) == {"code_review", "watchdog"}
    assert set(live["meanwhile"]) == set(live["switches"])
    dialog = live["dialog"]
    assert dialog["optional"] == "(optional)"
    assert {"reason", "hours", "turn_off", "cancel"} <= set(dialog)
    banner = live["banner"]
    assert {"off", "until", "set_by", "unreadable", "bare_launch"} <= set(banner)
    assert banner["bare_launch"] == "On this machine a switch-off ends when the terminal restarts."
    assert live["refused"] == {
        "unreachable": "The live switches could not be reached, so nothing was changed.",
        "unreadable": "The live switches could not be read, so nothing was changed.",
    }
    assert live["history"]["came_back"] == "came back on by itself"


def test_the_notes_words(packaged) -> None:
    notes = _section_copy(packaged, "notes")
    assert notes["assistant"] == "the assistant"
    assert notes["read_when_relevant"] == "read when relevant"
    assert notes["no_approver"] == "No one is here to approve a note."
    assert {"written_by", "approved_by", "load_limit", "past_load_limit"} <= set(notes)


def test_the_changes_copy_has_the_requests_words() -> None:
    loader = getattr(yaml, "CSafeLoader", yaml.SafeLoader)
    manifest = yaml.load(
        settings_registry.packaged_manifest_path().read_text(encoding="utf-8"), Loader=loader
    )
    words = manifest["change_copy"]
    assert words["clear_finished"] == "Clear finished"
    assert words["requests_empty"].endswith(".")
