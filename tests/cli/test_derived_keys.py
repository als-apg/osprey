"""The refusal of a ``config:`` spelling of a key the build renders.

``profile.yml`` is the whole declarative input, and a handful of keys are the
framework template's rather than the operator's — the project layout, the port
layout, and the sections derived from a profile field. This covers
:mod:`osprey.cli.derived_keys`: every listed key in both spellings, the two
prefix branches, the siblings that must stay authorable, the one derived key
that deliberately lives elsewhere (``web.panels.<id>.enabled``), and the
refusal reaching an operator through ``BuildProfile.validate``.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from osprey.cli.build_profile import BuildProfile
from osprey.cli.derived_keys import DERIVED_KEYS, derived_key_errors, is_derived_key
from osprey.settings_registry import registry
from osprey.utils.workspace import PROTECTED_PATHS_CONFIG_KEY
from osprey_connectors.errors import BuildProfileError

#: The derived keys and their fix phrases as the manifest must state them. The
#: refusal text an operator reads is built from these phrases, so a manifest
#: edit that moves a key or rewords a phrase fails here first.
_PINNED_DERIVED_KEY_PHRASES: dict[str, str] = {
    "project_name": "the top-level `project_name:` field sets it",
    "project_root": "the build takes it from the repository it renders into",
    "build_dir": "the build takes it from the repository it renders into",
    "file_paths": "the build derives these paths from the project layout",
    "agent_data.base_dir": "the build derives it from the project layout",
    "protected_paths": "the build derives it from the paths the profile names",
    "execution.environment.python": "the build derives it from the deployment's Python environment",
    "execution.environment.packages": (
        "the build derives it from the deployment's Python environment"
    ),
    "execution.environment.inherit_exclude": (
        "the build derives it from the deployment's Python environment"
    ),
    "artifact_server.port": "the build derives it from `deployment.port_base`",
    "claude_code.provider": "the top-level `provider:` field sets it",
    "claude_code.default_model": "the top-level `model:` field sets it",
    "logbook.composition.provider": "the top-level `provider:` field sets it",
    "ariel.enhancement_modules.semantic_processor.provider": (
        "the top-level `provider:` field sets it"
    ),
    "ariel.enhancement_modules.semantic_processor.model.model_id": (
        "the top-level `model:` field sets it"
    ),
    "channel_finder.pipeline_mode": "the top-level `channel_finder_mode:` field sets it",
    "channel_finder.pipelines": "the top-level `channel_finder_mode:` field sets it",
    "web.default_panel": "the top-level `default_panel:` field sets it",
    "web.presets": "the top-level `panel_presets:` field sets it",
}


def _nested(dotted_key: str, value: object) -> dict:
    """The fully nested spelling of one dotted key."""
    node: object = value
    for segment in reversed(dotted_key.split(".")):
        node = {segment: node}
    assert isinstance(node, dict)
    return node


def test_the_manifest_states_the_pinned_derived_key_phrases() -> None:
    """The manifest's derived keys and phrases are exactly the pinned record."""
    assert dict(registry().derived_key_phrases()) == _PINNED_DERIVED_KEY_PHRASES


def test_derived_keys_are_the_manifest_derived_keys() -> None:
    """DERIVED_KEYS is the manifest's key set, nothing added or dropped."""
    assert frozenset(_PINNED_DERIVED_KEY_PHRASES) == DERIVED_KEYS


@pytest.mark.parametrize("dotted_key", sorted(_PINNED_DERIVED_KEY_PHRASES))
def test_each_refusal_carries_the_pinned_phrase(dotted_key: str) -> None:
    """The refusal text is the manifest phrase, verbatim."""
    assert derived_key_errors({dotted_key: "x"}, source="profile.yml") == [
        f"config: {dotted_key} is rendered by the build; "
        f"{_PINNED_DERIVED_KEY_PHRASES[dotted_key]}. Remove it from profile.yml."
    ]


@pytest.mark.parametrize("dotted_key", sorted(DERIVED_KEYS))
def test_every_derived_key_is_refused_dotted(dotted_key: str) -> None:
    """The flat spelling — how a preset and `osprey set` write a key."""
    errors = derived_key_errors({dotted_key: "x"})

    assert len(errors) == 1
    assert dotted_key in errors[0]
    assert "profile.yml" in errors[0]


@pytest.mark.parametrize("dotted_key", sorted(DERIVED_KEYS))
def test_every_derived_key_is_refused_nested(dotted_key: str) -> None:
    """The fully nested spelling reaches the same rendered leaf."""
    errors = derived_key_errors(_nested(dotted_key, "x"))

    assert len(errors) == 1
    assert dotted_key in errors[0]


def test_a_mixed_spelling_is_refused_and_named_as_written() -> None:
    """A dotted prefix over a mapping — the split the flat walk would miss."""
    errors = derived_key_errors({"claude_code": {"default_model": "claude-opus-5"}})

    assert len(errors) == 1
    assert "claude_code: default_model" in errors[0]
    assert "claude_code.default_model" in errors[0]


def test_the_message_names_the_field_that_supplies_the_key() -> None:
    """The refusal is actionable: it says what to set instead."""
    provider = derived_key_errors({"claude_code.provider": "anthropic"})[0]
    mode = derived_key_errors({"channel_finder.pipeline_mode": "in_context"})[0]
    presets = derived_key_errors({"web.presets": {"ops": {"tabs": ["chat"]}}})[0]

    assert "`provider:`" in provider
    assert "`channel_finder_mode:`" in mode
    assert "`panel_presets:`" in presets


@pytest.mark.parametrize(
    "dotted_key",
    [
        "file_paths.docs_dir",
        "channel_finder.pipelines.in_context.enable_summaries",
        "web.presets.ops",
        "execution.environment.packages.0",
    ],
)
def test_a_key_beneath_a_derived_branch_is_refused(dotted_key: str) -> None:
    """A member of DERIVED_KEYS claims every key under it, not only itself."""
    assert is_derived_key(dotted_key)
    errors = derived_key_errors({dotted_key: "x"})

    assert len(errors) == 1
    assert dotted_key in errors[0]


def test_a_nested_derived_branch_is_one_refusal_naming_the_branch() -> None:
    """Four leaves under `file_paths:` are one line to delete, so one error."""
    errors = derived_key_errors(
        {"file_paths": {"docs_dir": "a", "data_dir": "b", "cache_dir": "c", "logs_dir": "d"}}
    )

    assert len(errors) == 1
    assert "file_paths" in errors[0]


@pytest.mark.parametrize(
    "config",
    [
        pytest.param({"web.theme": "dark"}, id="web_theme"),
        pytest.param({"web": {"theme": "dark"}}, id="web_theme_nested"),
        pytest.param({"claude_code.servers.ariel.enabled": True}, id="ariel_server"),
        pytest.param({"claude_code": {"servers": {"ariel": {"enabled": True}}}}, id="ariel_nested"),
        pytest.param({"claude_code.permissions.deny": ["Bash"]}, id="permissions"),
        pytest.param({"channel_finder.tier": 3}, id="channel_finder_sibling"),
        pytest.param({"artifact_server.host": "0.0.0.0"}, id="artifact_server_host"),
        pytest.param({"agent_data.retention_days": 30}, id="agent_data_sibling"),
        pytest.param({"execution.timeout": 60}, id="execution_sibling"),
        pytest.param({"logbook.composition.style": "terse"}, id="logbook_sibling"),
        pytest.param({"project_name_suffix": "x"}, id="not_a_prefix_without_a_dot"),
    ],
)
def test_an_unrelated_sibling_is_allowed(config: dict) -> None:
    """Only the listed branches are the build's; everything beside them is the
    operator's to state, and a prefix match needs a segment boundary."""
    assert derived_key_errors(config) == []


@pytest.mark.parametrize(
    "config",
    [
        pytest.param({"web.panels.chat.enabled": True}, id="dotted"),
        pytest.param({"web": {"panels": {"chat": {"enabled": True}}}}, id="nested"),
        pytest.param({"web.panels": {"chat": {"enabled": False}}}, id="mixed"),
    ],
)
def test_panel_enabled_is_not_reported_here(config: dict) -> None:
    """`web.panels.<id>.enabled` is derived from `web_panels:` too, but a
    spelling that AGREES with the selection is accepted, so it stays with
    panel_selection_errors."""
    assert derived_key_errors(config) == []


def test_a_non_mapping_config_yields_nothing() -> None:
    """A malformed `config:` is refused by name elsewhere in validate."""
    assert derived_key_errors(["claude_code.provider"]) == []
    assert derived_key_errors(None) == []


def test_validate_refuses_a_derived_key(tmp_path: Path) -> None:
    """End to end: the operator meets the refusal through the build."""
    profile = BuildProfile(name="x", config={"claude_code.provider": "anthropic"})

    with pytest.raises(BuildProfileError) as excinfo:
        profile.validate(tmp_path)

    message = str(excinfo.value)
    assert "claude_code.provider" in message
    assert "`provider:`" in message


def test_validate_refuses_a_profile_that_states_the_protected_path_set(tmp_path: Path) -> None:
    """The protected-path set is the build's to compute; a profile cannot narrow it."""
    profile = BuildProfile(name="x", config={PROTECTED_PATHS_CONFIG_KEY: ["plans"]})

    with pytest.raises(BuildProfileError) as excinfo:
        profile.validate(tmp_path)

    message = str(excinfo.value)
    assert f"config: {PROTECTED_PATHS_CONFIG_KEY} is rendered by the build" in message
    assert "the build derives it from the paths the profile names" in message
    assert "Remove it from profile.yml." in message


def test_a_login_file_stating_the_protected_path_set_is_refused_by_name() -> None:
    """A login file is judged on its own block, and the fix names that file."""
    errors = derived_key_errors({PROTECTED_PATHS_CONFIG_KEY: []}, source="logins/ops.yml")

    assert errors == [
        f"config: {PROTECTED_PATHS_CONFIG_KEY} is rendered by the build; "
        "the build derives it from the paths the profile names. Remove it from logins/ops.yml."
    ]


def test_validate_accepts_a_profile_that_states_nothing_derived(tmp_path: Path) -> None:
    """The guard adds no refusal to an ordinary profile."""
    BuildProfile(name="x", config={"web.theme": "dark"}).validate(tmp_path)
