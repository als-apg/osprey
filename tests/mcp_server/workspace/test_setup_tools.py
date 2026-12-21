"""Tests for the setup_inspect and setup_patch MCP tools.

Validates config inspection, env var masking, file patching with YAML/JSON,
whitelist enforcement, key_path validation, and hot/cold classification.
"""

import json
import os
from pathlib import Path
from unittest.mock import patch

import pytest
import yaml

from osprey.mcp_server.workspace.tools.setup import (
    _mask_document,
    _Masking,
    _masking_for_key,
)
from tests.mcp_server.conftest import assert_raises_error, extract_response_dict, get_tool_fn


def _get_setup_inspect():
    from osprey.mcp_server.workspace.tools.setup import setup_inspect

    return get_tool_fn(setup_inspect)


def _get_setup_patch():
    from osprey.mcp_server.workspace.tools.setup import setup_patch

    return get_tool_fn(setup_patch)


@pytest.fixture
def project_dir(tmp_path):
    """A minimal deployment repo, and the *render* the setup tools act on.

    Three zones, because the setup tools straddle two of them: everything they
    read or patch (``config.yml``, ``.mcp.json``, ``.claude/``) is build output
    under ``build/``, while the agent-data root they report is durable state
    under ``var/``. A flat project made those one directory, so a tool reading
    the wrong zone still passed.

    Returns the RENDER directory — which is what ``setup_inspect`` computes as
    its ``project_root`` (``resolve_config_path().parent``), so the fixture's
    return value and the tool's own notion of the project agree. The repo root
    is its parent.

    The ``agent_data`` key is deliberately absent: this exercises the DEFAULT
    derivation of the agent-data root. ``test_inspect_workspace_is_the_repos_
    agent_data_root`` covers the explicitly-configured ``base_dir``, so the two
    approach the same anchoring rule from opposite ends.
    """
    repo = tmp_path / "facility-repo"
    render = repo / "build"

    # SOURCE zone — what makes `repo` a deployment repo at all.
    repo.mkdir()
    (repo / "profile.yml").write_text("name: Setup Tools Fixture\n")

    # BUILD zone — config.yml, .mcp.json and .claude/ are all build output.
    render.mkdir()
    config = {
        "control_system": {
            "type": "virtual_accelerator",
            "connector": {"virtual_accelerator": {"serving": "in_process"}},
            "writes_enabled": True,
            "limits_checking": {"enabled": False},
        },
        # Cosmetic, and deliberately so: every `control_system.*` key is in the
        # protected set, so a patch test that used one would be exercising the
        # refusal instead of the mechanics it means to pin. The patch mechanics
        # (YAML round-trip, JSON branch, type conversion, hot/cold note) are the
        # same whichever key carries them — see
        # tests/mcp_server/test_setup_patch_protected.py for the gate itself.
        "ui": {"theme": "light", "compact": True},
    }
    (render / "config.yml").write_text(yaml.dump(config))

    mcp_json = {
        "mcpServers": {
            "workspace": {
                "command": "python",
                "args": ["-m", "osprey.mcp_server.workspace"],
                # Unprotected, for the same reason the `ui:` block above exists:
                # `command`, `args` and `env.*` are all the agent's own launch
                # surface and no agent-side writer may set them.
                "description": "workspace tools",
            }
        }
    }
    (render / ".mcp.json").write_text(json.dumps(mcp_json, indent=2))

    claude_dir = render / ".claude"
    (claude_dir / "agents").mkdir(parents=True)
    (claude_dir / "skills" / "session-report").mkdir(parents=True)

    # The build's record of the instruction pieces it placed; one that is not
    # present for this login is listed nowhere.
    from osprey.cli.build_persistence import PIECES_RECORD_SCHEMA, write_pieces_record

    write_pieces_record(
        render,
        {
            "schema": PIECES_RECORD_SCHEMA,
            "pieces": [
                {"name": "safety", "present": True},
                {"name": "error-handling", "present": True},
                {"name": "test-ioc-safety", "present": False},
            ],
        },
    )
    (claude_dir / "agents" / "channel-finder.md").write_text("# Channel Finder")
    (claude_dir / "skills" / "session-report" / "SKILL.md").write_text("# Session Report")

    settings = {
        "permissions": {"allow": [], "deny": [], "ask": []},
        "hooks": {"PreToolUse": []},
    }
    (claude_dir / "settings.json").write_text(json.dumps(settings, indent=2))

    # STATE zone — durable, one zone over from the render, wiped by neither.
    for subdir in ("data", "plots", "memory"):
        (repo / "var" / "agent_data" / subdir).mkdir(parents=True)

    return render


def _patch_config_path(project_dir: Path):
    """Return a context manager that patches resolve_config_path to return project_dir."""
    return patch(
        "osprey.mcp_server.workspace.tools.setup.resolve_config_path",
        return_value=project_dir / "config.yml",
    )


def _patch_load_config(config: dict):
    """Return a context manager that patches load_osprey_config."""
    return patch(
        "osprey.mcp_server.workspace.tools.setup.load_osprey_config",
        return_value=config,
    )


# ---------------------------------------------------------------------------
# setup_inspect tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_inspect_returns_all_sections(project_dir):
    """setup_inspect returns all expected top-level keys."""
    fn = _get_setup_inspect()
    config = yaml.safe_load((project_dir / "config.yml").read_text())
    with _patch_config_path(project_dir), _patch_load_config(config):
        result = json.loads(await fn())

    expected_keys = {
        "config",
        "mcp_servers",
        "settings",
        "hooks",
        "instructions",
        "agents",
        "skills",
        "environment",
        "workspace",
        "project_root",
    }
    assert expected_keys == set(result.keys())


@pytest.mark.asyncio
async def test_inspect_config_content(project_dir):
    """setup_inspect returns the parsed config."""
    fn = _get_setup_inspect()
    config = yaml.safe_load((project_dir / "config.yml").read_text())
    with _patch_config_path(project_dir), _patch_load_config(config):
        result = json.loads(await fn())

    assert result["config"]["control_system"]["type"] == "virtual_accelerator"
    assert result["config"]["control_system"]["writes_enabled"] is True


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("section", "member"),
    [
        # setup_inspect returns .mcp.json content.
        pytest.param(("mcp_servers", "mcpServers"), "workspace", id="mcp_servers"),
        # setup_inspect lists the placed instruction pieces and agent files.
        pytest.param(("instructions",), "safety", id="instructions-safety"),
        pytest.param(("instructions",), "error-handling", id="instructions-error-handling"),
        pytest.param(("agents",), "channel-finder.md", id="agents"),
        # setup_inspect lists skill directories.
        pytest.param(("skills",), "session-report", id="skills"),
        # setup_inspect extracts hooks from settings.json.
        pytest.param(("hooks",), "PreToolUse", id="hooks_from_settings"),
    ],
)
async def test_inspect_lists_the_project_surface(project_dir, section, member):
    """setup_inspect reports the project's MCP servers, instructions, agents, skills and hooks."""
    fn = _get_setup_inspect()
    config = yaml.safe_load((project_dir / "config.yml").read_text())
    with _patch_config_path(project_dir), _patch_load_config(config):
        result = json.loads(await fn())

    for key in section:
        result = result[key]
    assert member in result


@pytest.mark.asyncio
async def test_inspect_workspace(project_dir):
    """setup_inspect reports workspace existence and subdirs."""
    fn = _get_setup_inspect()
    config = yaml.safe_load((project_dir / "config.yml").read_text())
    with _patch_config_path(project_dir), _patch_load_config(config):
        result = json.loads(await fn())

    assert result["workspace"]["exists"] is True
    assert "data" in result["workspace"]["subdirs"]
    assert "plots" in result["workspace"]["subdirs"]


@pytest.mark.asyncio
async def test_inspect_workspace_is_the_repos_agent_data_root(tmp_path):
    """The workspace section reports durable state, not a sibling of the render.

    In a deployment repo the config is build output while the agent-data root is
    durable state one zone over, so it is resolved from ``agent_data.base_dir``
    anchored on the REPO root — reading it beside the config would report a
    directory nothing writes to.
    """
    (tmp_path / "build").mkdir()
    config = {"agent_data": {"base_dir": "var/agent_data"}}
    (tmp_path / "build" / "config.yml").write_text(yaml.dump(config))
    for subdir in ("artifacts", "memory"):
        (tmp_path / "var" / "agent_data" / subdir).mkdir(parents=True)

    fn = _get_setup_inspect()
    with (
        patch(
            "osprey.mcp_server.workspace.tools.setup.resolve_config_path",
            return_value=tmp_path / "build" / "config.yml",
        ),
        _patch_load_config(config),
    ):
        result = json.loads(await fn())

    assert result["workspace"]["exists"] is True
    assert sorted(result["workspace"]["subdirs"]) == ["artifacts", "memory"]


@pytest.mark.asyncio
async def test_inspect_env_masking(project_dir):
    """setup_inspect masks sensitive environment variables."""
    fn = _get_setup_inspect()
    config = yaml.safe_load((project_dir / "config.yml").read_text())
    env_patch = {
        "OSPREY_API_KEY": "sk-secret-123",
        "OSPREY_SESSION_ID": "session-abc",
        "CLAUDE_SECRET_TOKEN": "tok-456",
        "CLAUDE_PROJECT_DIR": "/some/path",
    }
    with (
        _patch_config_path(project_dir),
        _patch_load_config(config),
        patch.dict(os.environ, env_patch, clear=False),
    ):
        result = json.loads(await fn())

    env = result["environment"]
    # Sensitive values masked
    assert env["OSPREY_API_KEY"] == "***"
    assert env["CLAUDE_SECRET_TOKEN"] == "***"
    # Non-sensitive values preserved
    assert env["OSPREY_SESSION_ID"] == "session-abc"
    assert env["CLAUDE_PROJECT_DIR"] == "/some/path"


# ---------------------------------------------------------------------------
# setup_patch tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_patch_yaml_file(project_dir):
    """setup_patch modifies a YAML config value."""
    fn = _get_setup_patch()
    with _patch_config_path(project_dir):
        result = extract_response_dict(
            await fn(file="config.yml", key_path="ui.compact", value="false")
        )

    assert result["before"] is True
    assert result["after"] is False
    assert result["file"] == "config.yml"
    assert result["key_path"] == "ui.compact"

    # Verify file was actually modified
    updated = yaml.safe_load((project_dir / "config.yml").read_text())
    assert updated["ui"]["compact"] is False


@pytest.mark.asyncio
async def test_patch_json_file(project_dir):
    """setup_patch modifies a JSON config value."""
    fn = _get_setup_patch()
    with _patch_config_path(project_dir):
        result = extract_response_dict(
            await fn(
                file=".mcp.json",
                key_path="mcpServers.workspace.description",
                value="workspace helpers",
            )
        )

    assert result["before"] == "workspace tools"
    assert result["after"] == "workspace helpers"

    # Verify file was actually modified
    updated = json.loads((project_dir / ".mcp.json").read_text())
    assert updated["mcpServers"]["workspace"]["description"] == "workspace helpers"


@pytest.mark.asyncio
async def test_patch_yaml_type_conversion(project_dir):
    """setup_patch YAML-parses values for type conversion."""
    fn = _get_setup_patch()
    with _patch_config_path(project_dir):
        # String "42" should become integer 42
        result = extract_response_dict(
            await fn(
                file="config.yml",
                key_path="ui.refresh_seconds",
                value="42",
            )
        )

    assert result["after"] == 42
    assert isinstance(result["after"], int)


@pytest.mark.asyncio
async def test_patch_creates_nested_keys(project_dir):
    """setup_patch creates intermediate keys that don't exist."""
    fn = _get_setup_patch()
    with _patch_config_path(project_dir):
        result = extract_response_dict(
            await fn(
                file="config.yml",
                key_path="new_section.sub.key",
                value="hello",
            )
        )

    assert result["before"] is None
    assert result["after"] == "hello"

    updated = yaml.safe_load((project_dir / "config.yml").read_text())
    assert updated["new_section"]["sub"]["key"] == "hello"


@pytest.mark.asyncio
async def test_patch_whitelist_enforcement(project_dir):
    """setup_patch rejects files not in the whitelist."""
    fn = _get_setup_patch()
    with (
        _patch_config_path(project_dir),
        assert_raises_error(error_type="validation_error") as _exc_ctx,
    ):
        await fn(file="settings.json", key_path="foo", value="bar")

    result = _exc_ctx["envelope"]
    assert "not patchable" in result["error_message"]


@pytest.mark.asyncio
async def test_patch_rejects_traversal(project_dir):
    """setup_patch rejects key_path with '..' traversal."""
    fn = _get_setup_patch()
    with (
        _patch_config_path(project_dir),
        assert_raises_error(error_type="validation_error") as _exc_ctx,
    ):
        await fn(file="config.yml", key_path="foo..bar", value="baz")

    result = _exc_ctx["envelope"]
    assert ".." in result["error_message"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "key_path",
    [
        pytest.param("/etc/passwd", id="absolute-path"),
        pytest.param("", id="empty"),
    ],
)
async def test_patch_rejects_an_unusable_key_path(project_dir, key_path):
    """setup_patch rejects a key_path that starts with / or ~, or is empty."""
    fn = _get_setup_patch()
    with _patch_config_path(project_dir), assert_raises_error(error_type="validation_error"):
        await fn(file="config.yml", key_path=key_path, value="x")


@pytest.mark.asyncio
async def test_the_hot_path_is_classified_hot_but_no_longer_patchable(project_dir):
    """The one hot key is protected, so the classification is asserted directly.

    The limits hook runs as a fresh subprocess per call, so
    `control_system.limits_checking.enabled` really does take effect live — and
    that classification still has to be right, because the `/setup-mode` skill
    tabulates it. But every `control_system.*` key is in the protected set now,
    so the note can no longer be observed *through* the tool: the tool refuses
    first. Both halves are pinned here so neither can rot unnoticed — the note
    at the classifier, the refusal at the tool.
    """
    from osprey.mcp_server.workspace.tools.setup import _classify_change

    assert "hot" in _classify_change("config.yml", "control_system.limits_checking.enabled")

    fn = _get_setup_patch()
    with (
        _patch_config_path(project_dir),
        assert_raises_error(error_type="protected_key"),
    ):
        await fn(
            file="config.yml",
            key_path="control_system.limits_checking.enabled",
            value="true",
        )


@pytest.mark.asyncio
async def test_patch_cold_change_classification(project_dir):
    """setup_patch classifies unknown paths as cold changes."""
    fn = _get_setup_patch()
    with _patch_config_path(project_dir):
        result = extract_response_dict(
            await fn(
                file="config.yml",
                key_path="ui.theme",
                value="dark",
            )
        )

    assert "cold" in result["note"]


@pytest.mark.asyncio
async def test_patch_file_not_found(project_dir):
    """setup_patch returns error when target file doesn't exist."""
    fn = _get_setup_patch()
    # Remove .mcp.json
    (project_dir / ".mcp.json").unlink()
    with _patch_config_path(project_dir), assert_raises_error(error_type="not_found"):
        await fn(file=".mcp.json", key_path="foo", value="bar")


# ---------------------------------------------------------------------------
# setup_patch inside a container render
# ---------------------------------------------------------------------------

_CONTAINER_MARKER = "OSPREY_RENDER_ZONE_READONLY"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("file", "key_path", "value"),
    [
        ("config.yml", "ui.compact", "false"),
        (".mcp.json", "mcpServers.test.command", "node"),
        # Refused before the whitelist, the key-path check and the protected
        # set: inside an image no argument changes the answer.
        ("secrets.yml", "ui.compact", "false"),
        ("config.yml", "..", "x"),
        ("config.yml", "control_system.writes", "allowed"),
    ],
    ids=["yaml", "json", "unlisted-file", "bad-key-path", "protected-key"],
)
async def test_patch_refuses_inside_a_container_render(
    project_dir, monkeypatch, file, key_path, value
):
    """Inside an image the tool refuses with one sentence and touches nothing."""
    monkeypatch.setenv(_CONTAINER_MARKER, "1")
    before = {p.name: p.read_bytes() for p in project_dir.iterdir() if p.is_file()}
    fn = _get_setup_patch()

    with (
        _patch_config_path(project_dir),
        patch("osprey.mcp_server.workspace.tools.setup.notify_agent_activity_async") as notify,
        assert_raises_error(error_type="container_render") as ctx,
    ):
        await fn(file=file, key_path=key_path, value=value)

    message = ctx["envelope"]["error_message"]
    assert message.endswith(".")
    assert message.count(". ") == 0, f"one sentence, got: {message!r}"
    assert "rebuild" in message
    notify.assert_not_called()
    after = {p.name: p.read_bytes() for p in project_dir.iterdir() if p.is_file()}
    assert after == before


@pytest.mark.asyncio
@pytest.mark.parametrize("marker", [None, "", "0", "true"], ids=["unset", "empty", "0", "true"])
async def test_patch_on_a_host_is_unchanged(project_dir, monkeypatch, marker):
    """Only the image's exact marker value refuses; a host patches as before."""
    if marker is None:
        monkeypatch.delenv(_CONTAINER_MARKER, raising=False)
    else:
        monkeypatch.setenv(_CONTAINER_MARKER, marker)
    fn = _get_setup_patch()
    with _patch_config_path(project_dir):
        result = extract_response_dict(
            await fn(file="config.yml", key_path="ui.compact", value="false")
        )

    assert result["after"] is False
    assert yaml.safe_load((project_dir / "config.yml").read_text())["ui"]["compact"] is False


# ---------------------------------------------------------------------------
# Document masking
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_inspect_reports_the_unexpanded_config(project_dir, monkeypatch):
    """No resolved ``${VAR}`` value reaches the payload — the placeholder does."""
    fn = _get_setup_inspect()
    config_path = project_dir / "config.yml"
    config_path.write_text(
        "control_system:\n"
        "  type: virtual_accelerator\n"
        "  connector:\n"
        "    virtual_accelerator:\n"
        "      serving: in_process\n"
        "ariel:\n"
        "  database:\n"
        "    uri: postgresql://ariel:${ARIEL_DB_PASSWORD}@db:5432/ariel\n"
        "models:\n"
        "  providers:\n"
        "    anthropic:\n"
        "      api_key: ${ANTHROPIC_API_KEY}\n"
    )
    monkeypatch.setenv("ARIEL_DB_PASSWORD", "hunter2-from-the-env")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-from-the-env")
    # What ``load_osprey_config`` hands back, and what used to be reported
    # verbatim: every placeholder already replaced by its environment value.
    expanded = {
        "control_system": {
            "type": "virtual_accelerator",
            "connector": {"virtual_accelerator": {"serving": "in_process"}},
        },
        "ariel": {"database": {"uri": "postgresql://ariel:hunter2-from-the-env@db:5432/ariel"}},
        "models": {"providers": {"anthropic": {"api_key": "sk-ant-from-the-env"}}},
    }

    with _patch_config_path(project_dir), _patch_load_config(expanded):
        payload = await fn()

    result = json.loads(payload)

    assert "hunter2-from-the-env" not in payload
    assert "sk-ant-from-the-env" not in payload
    assert "${ARIEL_DB_PASSWORD}" in result["config"]["ariel"]["database"]["uri"]
    assert result["config"]["models"]["providers"]["anthropic"]["api_key"] == (
        "${ANTHROPIC_API_KEY}"
    )


@pytest.mark.asyncio
async def test_inspect_masks_a_secret_typed_into_the_config(project_dir):
    """A literal under a sensitive key name is masked, placeholders or not."""
    fn = _get_setup_inspect()
    (project_dir / "config.yml").write_text(
        "control_system:\n"
        "  type: virtual_accelerator\n"
        "  connector:\n"
        "    virtual_accelerator:\n"
        "      serving: in_process\n"
        "models:\n"
        "  providers:\n"
        "    anthropic:\n"
        "      api_key: sk-ant-typed-straight-in\n"
        "      base_url: https://api.anthropic.com\n"
    )
    config = yaml.safe_load((project_dir / "config.yml").read_text())

    with _patch_config_path(project_dir), _patch_load_config(config):
        payload = await fn()

    result = json.loads(payload)
    provider = result["config"]["models"]["providers"]["anthropic"]

    assert "sk-ant-typed-straight-in" not in payload
    assert provider["api_key"] == "***"
    # Everything that is not a secret still reads as itself.
    assert provider["base_url"] == "https://api.anthropic.com"


@pytest.mark.asyncio
async def test_inspect_masks_secrets_in_the_mcp_servers_blob(project_dir):
    """`.mcp.json` gets the same walk: it carries per-server env blocks."""
    fn = _get_setup_inspect()
    (project_dir / ".mcp.json").write_text(
        json.dumps(
            {
                "mcpServers": {
                    "workspace": {
                        "command": "python",
                        "env": {
                            "SOME_TOKEN": "tok-typed-straight-in",
                            "OSPREY_CONFIG": "/app/config.yml",
                        },
                    }
                }
            }
        )
    )
    config = yaml.safe_load((project_dir / "config.yml").read_text())

    with _patch_config_path(project_dir), _patch_load_config(config):
        payload = await fn()

    result = json.loads(payload)
    env = result["mcp_servers"]["mcpServers"]["workspace"]["env"]

    assert "tok-typed-straight-in" not in payload
    assert env["SOME_TOKEN"] == "***"
    assert env["OSPREY_CONFIG"] == "/app/config.yml"


@pytest.mark.parametrize(
    ("key", "expected"),
    [
        # A separator or a camel-case hump is enough to find the word.
        ("api_key", _Masking.STRINGS),
        ("API_KEY", _Masking.STRINGS),
        ("apiKey", _Masking.STRINGS),
        ("GCHAT_SA_KEY", _Masking.STRINGS),
        ("BLUESKY_ZMQ_CURVE_CLIENT_PUBLIC_KEYS", _Masking.STRINGS),
        ("QSERVER_ZMQ_PRIVATE_KEY_FOR_SERVER", _Masking.STRINGS),
        ("SOME_TOKEN", _Masking.STRINGS),
        # No separator at all: the word is the head of the compound.
        ("APIKEY", _Masking.STRINGS),
        ("apitoken", _Masking.STRINGS),
        # A credential word masks a number or a flag as well as a string.
        ("password", _Masking.EVERY_SCALAR),
        ("MONGO_INITDB_ROOT_PASSWORD", _Masking.EVERY_SCALAR),
        ("OSPREY_TERMINAL_SECRET", _Masking.EVERY_SCALAR),
        ("BLUESKY_ZMQ_CURVE_SECRET_KEY", _Masking.EVERY_SCALAR),
        ("adminpassword", _Masking.EVERY_SCALAR),
        # Shipped keys that carry a secret word and hold a quantity or a flag.
        ("max_tokens", _Masking.STRINGS),
        ("claims_in_id_token", _Masking.STRINGS),
        # The word is a prefix modifying another noun, so it names no secret.
        ("keyword", _Masking.NOTHING),
        ("keywords", _Masking.NOTHING),
        ("keystore", _Masking.NOTHING),
        ("keyfile", _Masking.NOTHING),
        ("tokenizer", _Masking.NOTHING),
        # Ordinary keys.
        ("base_url", _Masking.NOTHING),
        ("type", _Masking.NOTHING),
        ("port", _Masking.NOTHING),
        ("uri", _Masking.NOTHING),
    ],
)
def test_a_key_name_is_read_for_secrets_by_its_words(key, expected):
    """`keyword` is a shipped mapping and `max_tokens` a shipped number."""
    assert _masking_for_key(key) is expected


@pytest.mark.parametrize(
    ("document", "expected"),
    [
        # A string directly under a sensitive key: the case that already worked.
        ({"api_key": "sk-flat"}, {"api_key": "***"}),
        ({"api_keys": ["sk-a", "sk-b"]}, {"api_keys": ["***", "***"]}),
        # Nesting, which is what this walk now follows.
        ({"api_key": {"primary": "sk-nested"}}, {"api_key": {"primary": "***"}}),
        ({"secret": {"a": {"b": "sk-deep"}}}, {"secret": {"a": {"b": "***"}}}),
        ({"tokens": [{"value": "sk-in-list"}]}, {"tokens": [{"value": "***"}]}),
        # A plain child name under a sensitive parent is masked by the parent.
        ({"secret": {"base_url": "https://x"}}, {"secret": {"base_url": "***"}}),
        # A credential word masks a number; an overloaded word does not.
        ({"password": 12345678}, {"password": "***"}),
        ({"api_token": True}, {"api_token": True}),
        ({"max_tokens": 256}, {"max_tokens": 256}),
        ({"api_key": {"rotation_days": 30}}, {"api_key": {"rotation_days": 30}}),
        # A placeholder names its variable at any depth.
        ({"api_key": "${A}"}, {"api_key": "${A}"}),
        ({"api_key": {"primary": "${A}"}}, {"api_key": {"primary": "${A}"}}),
        # Unset says so.
        ({"api_key": ""}, {"api_key": ""}),
        ({"password": None}, {"password": None}),
        # A sensitive key inside a plain sequence still masks.
        ({"servers": [{"api_key": "sk-s"}]}, {"servers": [{"api_key": "***"}]}),
        # The ARIEL keyword block the shipped presets carry, reported as it is.
        (
            {"keyword": {"enabled": True, "settings": {"patterns_enabled": True}}},
            {"keyword": {"enabled": True, "settings": {"patterns_enabled": True}}},
        ),
        ({"keyword": {"label": "phrase-match"}}, {"keyword": {"label": "phrase-match"}}),
    ],
)
def test_the_document_mask_follows_a_sensitive_key_into_its_value(document, expected):
    """A key that names a secret makes its whole value secret."""
    assert _mask_document(document) == expected


@pytest.mark.asyncio
async def test_inspect_masks_a_secret_typed_into_a_nested_block(project_dir):
    """A secret one level below its key is masked, and the block around it is not."""
    fn = _get_setup_inspect()
    (project_dir / "config.yml").write_text(
        "control_system:\n"
        "  type: virtual_accelerator\n"
        "  connector:\n"
        "    virtual_accelerator:\n"
        "      serving: in_process\n"
        "ariel:\n"
        "  search_modules:\n"
        "    keyword:\n"
        "      enabled: true\n"
        "      settings:\n"
        "        patterns_enabled: true\n"
        "archiver:\n"
        "  mongodb_archiver:\n"
        "    api_key:\n"
        "      primary: sk-typed-into-a-nested-block\n"
        "      endpoint: https://archiver.example.org\n"
    )
    config = yaml.safe_load((project_dir / "config.yml").read_text())

    with _patch_config_path(project_dir), _patch_load_config(config):
        payload = await fn()

    result = json.loads(payload)

    assert "sk-typed-into-a-nested-block" not in payload
    assert result["config"]["archiver"]["mongodb_archiver"]["api_key"] == {
        "primary": "***",
        "endpoint": "***",
    }
    # A word that only contains `key` is not a secret: the block reads as itself.
    assert result["config"]["ariel"]["search_modules"]["keyword"] == {
        "enabled": True,
        "settings": {"patterns_enabled": True},
    }


@pytest.mark.asyncio
async def test_inspect_lists_only_placed_instruction_pieces(project_dir):
    """A piece the record marks absent for this login is not listed."""
    fn = _get_setup_inspect()
    config = yaml.safe_load((project_dir / "config.yml").read_text())
    with _patch_config_path(project_dir), _patch_load_config(config):
        result = json.loads(await fn())

    assert result["instructions"] == ["error-handling", "safety"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("login", "own"),
    [("alice", ["person-alice"]), ("bob", ["person-bob"]), ("", [])],
    ids=["alice", "bob", "no-login"],
)
async def test_inspect_lists_only_the_signed_in_logins_own_text(
    project_dir, monkeypatch, login, own
):
    """People of one access level share a render; each is told of its own text only."""
    from osprey.cli.build_persistence import (
        PIECES_RECORD_SCHEMA,
        read_pieces_record,
        write_pieces_record,
    )

    record = read_pieces_record(project_dir)
    assert record is not None
    record["pieces"] += [
        {"name": f"person-{p}", "present": True, "owner": f"person:{p}"} for p in ("alice", "bob")
    ]
    write_pieces_record(project_dir, {**record, "schema": PIECES_RECORD_SCHEMA})
    monkeypatch.setenv("OSPREY_TERMINAL_USER", login)
    fn = _get_setup_inspect()
    config = yaml.safe_load((project_dir / "config.yml").read_text())
    with _patch_config_path(project_dir), _patch_load_config(config):
        result = json.loads(await fn())

    assert result["instructions"] == sorted(["error-handling", "safety", *own])
