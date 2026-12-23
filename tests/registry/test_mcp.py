"""Tests for the unified server and agent registry."""

import json
import logging

import pytest

from osprey.deployment.web_terminals.render import render_web_terminals
from osprey.registry.mcp import (
    _WRITES_CHECK,
    FRAMEWORK_AGENTS,
    FRAMEWORK_SERVERS,
    HOOK_PRESETS,
    MIXED_READ_WRITE_TEMPLATES,
    facility_write_tools,
    framework_mixed_read_write_tools,
    framework_server_prefixes,
    governed_write_tools,
    mixed_read_write_tools,
    resolve_agents,
    resolve_servers,
    writes_check_matchers,
)
from osprey_connectors.workspace import DEFAULT_AGENT_DATA_BASE_DIR
from tests._renders import tier_render
from tests._skill_text import skill_template

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _base_ctx(**overrides):
    """Build a minimal template context for testing.

    ``agent_data_root`` is part of the minimum because the render funnel
    guarantees it to every Claude Code template; a context without it renders
    the permission globs against an empty string, which is valid JSON naming
    nothing.

    ``phoebus_agent_access`` is ``read_write`` because the clone, ask-guard and
    rendering tests describe the drive-offering shape; the withheld shape is
    tested in ``TestPhoebusAgentAccess``.
    """
    ctx = {
        "project_root": "/tmp/test-project",
        "current_python_env": "/usr/bin/python3",
        "agent_data_root": DEFAULT_AGENT_DATA_BASE_DIR,
        "phoebus_agent_access": "read_write",
        # The render funnel derives it from agent_record.retention_days;
        # settings.json.j2 renders it unconditionally.
        "cleanup_period_days": 30,
    }
    ctx.update(overrides)
    return ctx


# ---------------------------------------------------------------------------
# Server resolution tests
# ---------------------------------------------------------------------------


class TestResolveServers:
    """Tests for resolve_servers()."""

    def test_resolve_default_config(self):
        """No overrides → core servers enabled, optional servers disabled."""
        ctx = _base_ctx()
        servers = resolve_servers({}, ctx)
        enabled = {s["name"] for s in servers if s["enabled"]}
        disabled = {s["name"] for s in servers if not s["enabled"]}

        # Core servers always on
        assert {"controls", "osprey_workspace", "ariel"} <= enabled
        # Conditional servers off (conditions not in ctx); opt-in servers off by default
        assert {"channel-finder", "health", "graph"} <= disabled

    def test_a_custom_server_in_a_foreign_namespace_is_refused(self):
        with pytest.raises(ValueError) as excinfo:
            resolve_servers({"servers": {"plugin_tools": {"command": "x"}}}, _base_ctx())

        assert "'plugin_tools'" in str(excinfo.value)
        assert "'mcp__plugin_*'" in str(excinfo.value)

    def test_a_disabled_server_in_a_foreign_namespace_is_not_refused(self):
        servers = resolve_servers(
            {"servers": {"plugin_tools": {"command": "x", "enabled": False}}}, _base_ctx()
        )

        assert "plugin_tools" not in {s["name"] for s in servers if s["enabled"]}

    def test_no_framework_server_is_in_a_foreign_namespace(self):
        from osprey.agent_runner.tool_names import foreign_mcp_namespace

        resolve_servers({}, _base_ctx())
        assert [name for name in FRAMEWORK_SERVERS if foreign_mcp_namespace(name)] == []

    def test_resolve_disable_framework_server(self):
        """New format: servers: {ariel: {enabled: false}}."""
        ctx = _base_ctx()
        servers = resolve_servers({"servers": {"ariel": {"enabled": False}}}, ctx)
        names = {s["name"]: s["enabled"] for s in servers}
        assert names["ariel"] is False
        # Other core servers still enabled
        assert names["controls"] is True

    def test_resolve_custom_server(self):
        """Custom server in new format appears with correct structure."""
        ctx = _base_ctx()
        cfg = {
            "servers": {
                "my-server": {
                    "command": "node",
                    "args": ["server.js"],
                    "env": {"MY_KEY": "val"},
                    "permissions": {"allow": ["read_data"], "ask": ["write_data"]},
                }
            }
        }
        servers = resolve_servers(cfg, ctx)
        custom = [s for s in servers if s["name"] == "my-server"]
        assert len(custom) == 1
        s = custom[0]
        assert s["enabled"] is True
        assert s["command"] == "node"
        assert s["args"] == ["server.js"]
        # Spec env, plus the framework-owned tool-prefix identity every server
        # gets post-merge (see tests/registry/test_tool_prefix.py).
        assert s["env"] == {"MY_KEY": "val", "OSPREY_MCP_TOOL_PREFIX": "my-server"}
        assert s["permissions_allow"] == ["read_data"]
        assert s["permissions_ask"] == ["write_data"]
        assert s["is_custom"] is True

    @pytest.mark.parametrize(
        ("command", "expected"),
        [
            # An external server's ``command`` resolves {current_python_env}
            # the same way ``args`` and ``env`` already do.
            pytest.param("{current_python_env}", "/usr/bin/python3", id="current-python-env"),
            # An external server's ``command`` resolves {project_root}.
            pytest.param("{project_root}/bin/x", "/tmp/test-project/bin/x", id="project-root"),
            # ``${VAR}`` in an external server's ``command`` survives verbatim,
            # matching the existing behavior for ``args`` and ``env``.
            pytest.param("${TOOL_HOME}/bin/x", "${TOOL_HOME}/bin/x", id="dollar-var-untouched"),
        ],
    )
    def test_resolve_external_command_resolves_its_placeholders(self, command, expected):
        ctx = _base_ctx()
        cfg = {"servers": {"my-server": {"command": command}}}
        s = _resolve_one(cfg, "my-server", ctx)
        assert s["command"] == expected

    def test_resolve_custom_server_url_defaults_to_http_transport(self):
        """A URL server without a transport key resolves as streamable-HTTP."""
        ctx = _base_ctx()
        cfg = {
            "servers": {
                "remote-api": {
                    "url": "http://remote:8001/mcp",
                    "permissions": {"allow": ["search"], "ask": []},
                }
            }
        }
        servers = resolve_servers(cfg, ctx)
        remote = [s for s in servers if s["name"] == "remote-api"]
        assert len(remote) == 1
        s = remote[0]
        assert s["url"] == "http://remote:8001/mcp"
        assert s["transport"] == "http"
        assert s["command"] == ""
        assert s["args"] == []
        assert s["permissions_allow"] == ["search"]
        assert s["is_custom"] is True

    def test_resolve_custom_server_sse_transport(self):
        """transport: sse on a URL server carries through to the resolved dict."""
        ctx = _base_ctx()
        cfg = {
            "servers": {
                "legacy-api": {
                    "transport": "sse",
                    "url": "http://remote:8001/sse",
                }
            }
        }
        servers = resolve_servers(cfg, ctx)
        (s,) = [s for s in servers if s["name"] == "legacy-api"]
        assert s["transport"] == "sse"
        assert s["url"] == "http://remote:8001/sse"

    def test_resolve_custom_server_invalid_transport_skipped(self, caplog):
        """An invalid transport value rejects the server loudly (no silent http)."""
        ctx = _base_ctx()
        cfg = {
            "servers": {
                "typo-api": {
                    "transport": "ssse",
                    "url": "http://remote:8001/mcp",
                }
            }
        }
        with caplog.at_level("WARNING"):
            servers = resolve_servers(cfg, ctx)
        assert not [s for s in servers if s["name"] == "typo-api"]
        assert "invalid transport" in caplog.text

    @pytest.mark.parametrize(
        "name",
        [
            # A ``__`` in a custom server name is rejected loudly, like extends clones.
            #
            # Tool names are ``mcp__<server>__<tool>``, so a server named
            # ``my__server`` would make every consumer that splits on the first
            # ``__`` (transcript reader, display formatting) silently mis-attribute
            # its calls to a server named ``my``.
            pytest.param("my__server", id="double-underscore"),
            # A trailing ``_`` makes ``mcp__<server>__`` ambiguous, so it is rejected.
            pytest.param("srv_", id="trailing-underscore"),
        ],
    )
    def test_resolve_custom_server_name_that_breaks_the_tool_prefix_rejected(self, caplog, name):
        ctx = _base_ctx()
        cfg = {"servers": {name: {"command": "node", "args": ["s.js"]}}}
        with caplog.at_level("WARNING"):
            servers = resolve_servers(cfg, ctx)
        assert not [s for s in servers if s["name"] == name]
        assert name in caplog.text

    def test_resolve_custom_server_transport_on_stdio_ignored(self, caplog):
        """A command server declaring transport keeps working; the key is ignored loudly."""
        ctx = _base_ctx()
        cfg = {
            "servers": {
                "my-server": {
                    "transport": "sse",
                    "command": "node",
                    "args": ["server.js"],
                }
            }
        }
        with caplog.at_level("WARNING"):
            servers = resolve_servers(cfg, ctx)
        (s,) = [s for s in servers if s["name"] == "my-server"]
        assert s["command"] == "node"
        assert s["transport"] is None
        assert "no transport choice" in caplog.text

    def test_resolve_stdio_servers_have_no_transport(self):
        """Framework (stdio) servers resolve with transport None, never 'http'."""
        servers = resolve_servers({}, _base_ctx())
        for s in servers:
            if not s["url"]:
                assert s["transport"] is None

    def test_resolve_conditional_server_enabled(self):
        """channel_finder_pipeline in ctx → channel-finder server enabled."""
        ctx = _base_ctx(channel_finder_pipeline="hierarchical")
        servers = resolve_servers({}, ctx)
        names = {s["name"]: s["enabled"] for s in servers}
        assert names["channel-finder"] is True

    def test_resolve_conditional_server_disabled(self):
        """channel_finder_pipeline not in ctx → channel-finder server disabled."""
        ctx = _base_ctx()
        servers = resolve_servers({}, ctx)
        names = {s["name"]: s["enabled"] for s in servers}
        assert names["channel-finder"] is False

    def test_env_resolution(self):
        """Placeholder {project_root} in env values is resolved."""
        ctx = _base_ctx()
        servers = resolve_servers({}, ctx)
        controls = [s for s in servers if s["name"] == "controls"][0]
        assert controls["env"]["OSPREY_CONFIG"] == "/tmp/test-project/build/config.yml"
        # Shell variables ${...} are preserved
        assert controls["env"]["EPICS_CA_ADDR_LIST"] == "${EPICS_CA_ADDR_LIST:-}"

    def test_all_python_servers_set_config_file(self):
        """Every framework python MCP server must set CONFIG_FILE, not just OSPREY_CONFIG.

        osprey_connectors.config reads CONFIG_FILE (OSPREY_CONFIG is only used to locate
        .env). When a server subprocess is launched with a CWD other than the
        project dir (e.g. the dispatch worker's /app WORKDIR), a missing CONFIG_FILE
        makes config resolution fall back to CWD/config.yml and fail. Regression
        guard: osprey_workspace / ariel / channel-finder used to omit it.
        """
        ctx = _base_ctx(channel_finder_pipeline="hierarchical", graphdb_configured=True)
        servers = resolve_servers({}, ctx)
        expected = "/tmp/test-project/build/config.yml"
        for name in (
            "controls",
            "python",
            "osprey_workspace",
            "ariel",
            "health",
            "channel-finder",
            "graph",
        ):
            srv = [s for s in servers if s["name"] == name][0]
            assert srv["env"].get("CONFIG_FILE") == expected, (
                f"{name} must set CONFIG_FILE={expected!r}, got {srv['env'].get('CONFIG_FILE')!r}"
            )

    def test_workspace_panel_tools_allow_split(self):
        """Only the workspace-scoped panel verbs are auto-approved.

        The split is not "read-only versus mutating": ``open_panel`` adds a rail
        entry when it opens a non-member, and ``arrange_workspace`` adds
        membership for a tiles request and prunes it for a preset. It is scope
        and reversibility — these act on the workspace the operator is already
        looking at, and every effect is undoable from the rail or the Layouts
        menu, so a prompt per call would only break the one-call arrange flow.
        The rail verbs are the exception: ``remove_panel_from_rail`` costs the
        operator the ability to launch the panel back, and ``register_panel``
        adds a proxied upstream, so those stay behind a prompt. This pins that
        split rather than leaving it to the order of a list literal.

        Disjointness alone would stay green if the three fell out of both
        lists — unclassified, which is what they were — so their membership in
        ``permissions_ask`` and their approval hooks are pinned by name too.
        """
        ctx = _base_ctx()
        servers = resolve_servers({}, ctx)
        workspace = [s for s in servers if s["name"] == "osprey_workspace"][0]
        allow = set(workspace["permissions_allow"])
        ask = set(workspace["permissions_ask"])
        gated = {"add_panel_to_rail", "remove_panel_from_rail", "register_panel"}
        assert {
            "list_panels",
            "open_panel",
            "open_panel_set",
            "arrange_workspace",
            "drop_panel",
            "close_panel",
        } <= allow
        # One close verb: a tile shows one panel, so it closes with it.
        assert sorted(tool for tool in allow if tool.startswith("close_")) == ["close_panel"]
        assert allow.isdisjoint(gated)
        assert gated <= ask
        # A literal matcher per tool: the approval hook and the SDK's disallow
        # engine both match tool names exactly, so an alternation group would
        # gate nothing — and it would blind check_config_keys.py's extractor.
        matchers = {rule["matcher"] for rule in workspace["hooks_pre"]}
        assert {f"mcp__osprey_workspace__{tool}" for tool in gated} <= matchers

    def test_health_server_entry(self):
        """The health server is an opt-in, read-only server.

        Off by default (opt-in via claude_code.servers.health.enabled), module runs as
        python -m osprey.mcp_server.health, and its allow/ask split puts health_check on
        silent-allow while health_check_full is approval-gated. Being read-only (tools
        take only a categories filter, no channel/URL/probe params), it carries NO
        pre-tool-use write/approval hooks — only the standard PostToolUse error guidance.
        """
        ctx = _base_ctx()
        servers = resolve_servers({}, ctx)
        health = [s for s in servers if s["name"] == "health"][0]
        # Opt-in: off by default.
        assert health["enabled"] is False
        # Module path renders as python -m osprey.mcp_server.health.
        assert health["args"] == ["-m", "osprey.mcp_server.health"]
        # Allow/ask split.
        assert health["permissions_allow"] == ["health_check"]
        assert health["permissions_ask"] == ["health_check_full"]
        # Read-only: no PreToolUse (write/approval) hooks at all.
        assert health["hooks_pre"] == []
        # Only the standard PostToolUse error-guidance hook.
        assert [r["matcher"] for r in health["hooks_post"]] == ["mcp__health__.*"]

    def test_health_server_enabled_via_config_override(self):
        """demo opts the health server in via the dotted override
        ``claude_code.servers.health.enabled: true`` (renders to this config).

        Mirrors the bluesky enablement pattern: the preset's ``claude_code``
        config flips the off-by-default server on.
        """
        ctx = _base_ctx()
        servers = resolve_servers({"servers": {"health": {"enabled": True}}}, ctx)
        health = [s for s in servers if s["name"] == "health"][0]
        assert health["enabled"] is True

    def test_health_server_disabled_without_override(self):
        """hello-world ships no ``claude_code.servers.health`` block, so the
        server stays disabled (default_enabled=False) — off by default."""
        ctx = _base_ctx()
        servers = resolve_servers({}, ctx)
        health = [s for s in servers if s["name"] == "health"][0]
        assert health["enabled"] is False

    def test_controls_hook_structure(self):
        """controls server has 3 distinct PreToolUse hook rules."""
        ctx = _base_ctx()
        servers = resolve_servers({}, ctx)
        controls = [s for s in servers if s["name"] == "controls"][0]
        pre_matchers = [r["matcher"] for r in controls["hooks_pre"]]
        assert "mcp__controls__channel_write" in pre_matchers
        assert "mcp__controls__channel_read" in pre_matchers
        assert "mcp__controls__archiver_read" in pre_matchers
        # channel_write has 3 hooks
        cw = [r for r in controls["hooks_pre"] if r["matcher"] == "mcp__controls__channel_write"][0]
        assert len(cw["hooks"]) == 3

    def test_channel_finder_pipeline_resolution(self):
        """channel-finder server resolves {channel_finder_pipeline} in module."""
        ctx = _base_ctx(channel_finder_pipeline="hierarchical")
        servers = resolve_servers({}, ctx)
        cf = [s for s in servers if s["name"] == "channel-finder"][0]
        assert cf["enabled"] is True
        assert cf["args"] == ["-m", "osprey.mcp_server.channel_finder_hierarchical"]

    def test_custom_server_with_approval_preset(self):
        """Custom server with hooks.pre_tool_use: [approval] gets approval hook."""
        ctx = _base_ctx()
        cfg = {
            "servers": {
                "my-plc": {
                    "command": "python",
                    "args": ["-m", "my_plc_server"],
                    "hooks": {"pre_tool_use": ["approval"]},
                    "permissions": {"ask": ["set_output"]},
                }
            }
        }
        servers = resolve_servers(cfg, ctx)
        plc = [s for s in servers if s["name"] == "my-plc"][0]
        assert plc["enabled"] is True
        assert len(plc["hooks_pre"]) == 1
        rule = plc["hooks_pre"][0]
        assert rule["matcher"] == "mcp__my-plc__.*"
        assert len(rule["hooks"]) == 1
        assert "osprey_approval.py" in rule["hooks"][0]["command"]

    def test_custom_server_with_multiple_presets(self):
        """Custom server with multiple hook presets gets all hooks in one rule."""
        ctx = _base_ctx()
        cfg = {
            "servers": {
                "my-plc": {
                    "command": "python",
                    "args": ["-m", "my_plc_server"],
                    "hooks": {"pre_tool_use": ["approval", "limits"]},
                    "permissions": {"ask": ["set_output"]},
                }
            }
        }
        servers = resolve_servers(cfg, ctx)
        plc = [s for s in servers if s["name"] == "my-plc"][0]
        assert len(plc["hooks_pre"]) == 1
        rule = plc["hooks_pre"][0]
        assert len(rule["hooks"]) == 2
        commands = [h["command"] for h in rule["hooks"]]
        assert any("osprey_approval.py" in c for c in commands)
        assert any("osprey_limits.py" in c for c in commands)

    @pytest.mark.parametrize(
        "tool",
        ["execute", "execute_file", "pyaml_measure", "channel_write", "queue_add", "queue_start"],
    )
    def test_a_write_tool_named_like_a_framework_tool_is_gated_as_the_servers_own(self, tool):
        """The hooks know a framework tool by its full name, so a facility write
        tool spelled the same is gated like any other of its server's writes."""
        cfg = {"servers": {"magnets": {"command": "x", "writes": ["set_current", tool]}}}
        servers = resolve_servers(cfg, _base_ctx())
        magnets = next(s for s in servers if s["name"] == "magnets")
        assert f"mcp__magnets__{tool}" in [r["matcher"] for r in magnets["hooks_pre"]]
        assert f"mcp__magnets__{tool}" in facility_write_tools(servers)
        assert "mcp__magnets__" not in framework_server_prefixes(servers)

    def test_a_write_tool_with_a_free_name_is_gated(self):
        cfg = {
            "servers": {
                "magnets": {"command": "x", "writes": ["set_current", "execute_ramp"]},
            }
        }
        servers = resolve_servers(cfg, _base_ctx())
        magnets = next(s for s in servers if s["name"] == "magnets")
        assert [r["matcher"] for r in magnets["hooks_pre"]] == [
            "mcp__magnets__set_current",
            "mcp__magnets__execute_ramp",
        ]

    def test_custom_server_invalid_preset_is_refused(self):
        """An unknown hook preset is refused, naming the known ones."""
        ctx = _base_ctx()
        cfg = {
            "servers": {
                "my-plc": {
                    "command": "python",
                    "args": ["-m", "my_plc_server"],
                    "hooks": {"pre_tool_use": ["approval", "bogus"]},
                    "permissions": {"ask": ["set_output"]},
                }
            }
        }
        with pytest.raises(ValueError, match="bogus.*Known presets: approval, limits"):
            resolve_servers(cfg, ctx)

    def test_limits_preset_warns_that_it_only_knows_channel_write(self, caplog):
        """`limits` on a custom server reads like a guarantee it cannot give.

        The rendered rule matches every tool on the server, but the hook only
        understands a channel_write-shaped call — a `channel`/`value` pair or an
        `operations` list — and abstains on anything else. Abstaining is right
        (denying would deny reads), which is exactly why the config line has to
        be told about at build time rather than discovered from an unchecked
        write.
        """
        ctx = _base_ctx()
        cfg = {
            "servers": {
                "my-plc": {
                    "command": "python",
                    "args": ["-m", "my_plc_server"],
                    "hooks": {"pre_tool_use": ["limits"]},
                    "permissions": {"ask": ["set_output"]},
                }
            }
        }
        with caplog.at_level(logging.WARNING):
            resolve_servers(cfg, ctx)

        assert "channel_write-shaped" in caplog.text
        assert "my-plc" in caplog.text

    def test_no_limits_warning_without_the_limits_preset(self, caplog):
        """The warning names a real risk, so it must not fire on every server."""
        ctx = _base_ctx()
        cfg = {
            "servers": {
                "my-plc": {
                    "command": "python",
                    "args": ["-m", "my_plc_server"],
                    "hooks": {"pre_tool_use": ["approval"]},
                    "permissions": {"ask": ["set_output"]},
                }
            }
        }
        with caplog.at_level(logging.WARNING):
            resolve_servers(cfg, ctx)

        assert "channel_write-shaped" not in caplog.text

    def test_custom_server_no_hooks_key(self):
        """Custom server without hooks key gets no pre-tool-use hooks."""
        ctx = _base_ctx()
        cfg = {
            "servers": {
                "my-server": {
                    "command": "node",
                    "args": ["server.js"],
                    "permissions": {"allow": ["read_data"]},
                }
            }
        }
        servers = resolve_servers(cfg, ctx)
        custom = [s for s in servers if s["name"] == "my-server"][0]
        assert custom["hooks_pre"] == []

    @pytest.mark.parametrize(
        "bad_env", [None, ["A=1"], "A=1", 7], ids=["null", "list", "str", "int"]
    )
    def test_custom_server_malformed_env_is_dropped_not_fatal(self, caplog, bad_env):
        """``env: null`` (or any non-mapping) used to crash the WHOLE resolve at
        ``_server_to_dict``'s ``.items()`` — every server in the deployment,
        not just the malformed one. It now fails closed on the spec (no env) and
        says so, so the operator hears about the typo instead of losing the
        render.
        """
        ctx = _base_ctx()
        cfg = {"servers": {"my-server": {"command": "node", "args": ["s.js"], "env": bad_env}}}
        with caplog.at_level("WARNING"):
            servers = resolve_servers(cfg, ctx)
        custom = [s for s in servers if s["name"] == "my-server"][0]
        assert set(custom["env"]) == {"OSPREY_MCP_TOOL_PREFIX"}
        if bad_env is not None:
            assert "malformed env" in caplog.text and "my-server" in caplog.text

    def test_hook_presets_dict_contains_expected_keys(self):
        """HOOK_PRESETS has the presets a profile may attach to a whole server."""
        assert set(HOOK_PRESETS.keys()) == {"approval", "limits"}


# ---------------------------------------------------------------------------
# Extends (second framework-server instance) tests
# ---------------------------------------------------------------------------

_PHOEBUS2_SPEC = {
    "extends": "phoebus",
    "env": {"PHOEBUS_BRIDGE_URL": "${PHOEBUS2_BRIDGE_URL:-http://127.0.0.1:7980}"},
}

_PHOEBUS_ALLOW = [
    "phoebus_list_displays",
    "phoebus_perceive",
    "phoebus_perceive_region",
    "phoebus_snapshot",
    "phoebus_open_panel",
    "phoebus_open_databrowser",
    "phoebus_panel_lookup",
]

# Only drive actuates hardware-facing controls; open_panel touches no PVs
# and is plain-allowed — see the registry entry.
_PHOEBUS_ASK = ["phoebus_drive"]

#: The clone the generic extends tests stand up: a second Bluesky bridge. The
#: template is off by default and gates its arming pair, so it shows both the
#: enablement and the ask-union rules.
_BLUESKY2_SPEC = {
    "extends": "bluesky",
    "env": {"BLUESKY_BRIDGE_URL": "${BLUESKY2_BRIDGE_URL:-}"},
}

#: The bluesky template's approval-gated tools, which every clone keeps.
_BLUESKY_ASK = list(FRAMEWORK_SERVERS["bluesky"].permissions_ask)


def _resolve_one(cfg, name, ctx=None):
    servers = resolve_servers(cfg, ctx or _base_ctx())
    matches = [s for s in servers if s["name"] == name]
    assert len(matches) == 1, f"expected exactly one {name!r} server, got {len(matches)}"
    return matches[0]


def test_phoebus_drive_carries_writes_check():
    """A panel drive is a control-system write, so the writes kill switch
    gates it ahead of the approval prompt — the same chain channel_write
    carries. Dropping the binding would leave panel actuation open under
    ``control_system.writes_enabled: false``."""
    from osprey.registry.mcp import _APPROVAL, framework_write_tools

    phoebus = FRAMEWORK_SERVERS["phoebus"]
    rules = [r for r in phoebus.hooks_pre if r.matcher == "mcp__phoebus__phoebus_drive"]
    assert len(rules) == 1
    assert rules[0].hooks == [_WRITES_CHECK, _APPROVAL]
    assert "mcp__phoebus__phoebus_drive" in framework_write_tools()


class TestExtendsServers:
    """Tests for extends clones (claude_code.servers.<name>.extends)."""

    def test_golden_parity_with_deleted_framework_entry(self):
        """The extends clone reproduces the old hand-written framework phoebus2
        entry field-for-field (golden capture taken BEFORE the deletion)."""
        p2 = _resolve_one({"servers": {"phoebus2": dict(_PHOEBUS2_SPEC)}}, "phoebus2")

        assert p2["enabled"] is True  # despite template default_enabled=False
        assert p2["command"] == "/usr/bin/python3"
        assert p2["args"] == ["-m", "osprey.mcp_server.phoebus"]
        # Spec env wins, ${...} NOT expanded; template keys survive with
        # {project_root} resolved.
        # OSPREY_SERVER_NAME is a deliberate post-golden addition (instance
        # identity for UI signals, e.g. open_panel → panel_focus) — auto-set
        # to the clone's own name, not inherited from the template.
        # OSPREY_MCP_TOOL_PREFIX is the second such addition: the process-side
        # mcp__<name>__ tool-prefix identity, assigned unconditionally after
        # the env merge on every launch path, so a spec cannot pin it (see
        # tests/registry/test_tool_prefix.py).
        assert p2["env"] == {
            "OSPREY_CONFIG": "/tmp/test-project/build/config.yml",
            "CONFIG_FILE": "/tmp/test-project/build/config.yml",
            "PHOEBUS_BRIDGE_URL": "${PHOEBUS2_BRIDGE_URL:-http://127.0.0.1:7980}",
            "OSPREY_SERVER_NAME": "phoebus2",
            "OSPREY_MCP_TOOL_PREFIX": "phoebus2",
        }
        # Permissions inherited as bare names (unrewritten).
        assert p2["permissions_allow"] == _PHOEBUS_ALLOW
        assert p2["permissions_ask"] == _PHOEBUS_ASK
        # Hook matchers rewritten with the anchored prefix. A panel drive is
        # a control-system write: the writes kill switch gates it ahead of
        # the approval prompt, as on every other write path.
        assert len(p2["hooks_pre"]) == 1
        assert p2["hooks_pre"][0]["matcher"] == "mcp__phoebus2__phoebus_drive"
        assert len(p2["hooks_pre"][0]["hooks"]) == 2
        assert "osprey_writes_check.py" in p2["hooks_pre"][0]["hooks"][0]["command"]
        assert "osprey_approval.py" in p2["hooks_pre"][0]["hooks"][1]["command"]
        assert [r["matcher"] for r in p2["hooks_post"]] == ["mcp__phoebus2__.*"]
        assert p2["is_custom"] is False
        assert p2["url"] is None

    def test_server_name_env_identity(self):
        """Each instance's env advertises its own name via OSPREY_SERVER_NAME:
        the template keeps 'phoebus', a clone is auto-rewritten to the clone
        name, and an explicit spec env pin wins over the auto-rewrite."""
        pristine = _resolve_one({"servers": {"phoebus": {"enabled": True}}}, "phoebus")
        assert pristine["env"]["OSPREY_SERVER_NAME"] == "phoebus"

        p2 = _resolve_one({"servers": {"phoebus2": dict(_PHOEBUS2_SPEC)}}, "phoebus2")
        assert p2["env"]["OSPREY_SERVER_NAME"] == "phoebus2"

        pinned_spec = {
            "extends": "phoebus",
            "env": {"OSPREY_SERVER_NAME": "custom-panel-id"},
        }
        pinned = _resolve_one({"servers": {"phoebus2": pinned_spec}}, "phoebus2")
        assert pinned["env"]["OSPREY_SERVER_NAME"] == "custom-panel-id"

    def test_no_bare_name_rewrite(self):
        """The rewrite is an anchored prefix splice — 'health2_check' (the
        bare-name-replace bug class) must appear NOWHERE in any matcher or
        permission string. The health template's tool names carry the server
        name, so a bare replace would show here."""
        p2 = _resolve_one({"servers": {"health2": {"extends": "health"}}}, "health2")

        strings = [r["matcher"] for r in (*p2["hooks_pre"], *p2["hooks_post"])]
        strings += p2["permissions_allow"] + p2["permissions_ask"]
        strings += p2["fixed_allow"] + p2["fixed_ask"]
        assert "health_check" in p2["permissions_allow"]
        assert [r["matcher"] for r in p2["hooks_post"]] == ["mcp__health2__.*"]
        for s in strings:
            assert "health2_check" not in s, f"bare-name rewrite corruption in {s!r}"

    def test_template_isolation(self):
        """Resolving an extends spec must not mutate the bluesky template —
        neither in the same pass nor in a subsequent resolve_servers() call."""
        cfg = {"servers": {"bluesky": {"enabled": True}, "bluesky2": dict(_BLUESKY2_SPEC)}}
        servers = resolve_servers(cfg, _base_ctx())
        bluesky = [s for s in servers if s["name"] == "bluesky"][0]
        assert bluesky["hooks_pre"][0]["matcher"] == "mcp__bluesky__queue_add"
        assert bluesky["env"]["BLUESKY_BRIDGE_URL"] == "${BLUESKY_BRIDGE_URL:-}"

        # A fresh resolve with no overrides yields the pristine template.
        pristine = _resolve_one({}, "bluesky")
        assert pristine["hooks_pre"][0]["matcher"] == "mcp__bluesky__queue_add"
        assert pristine["hooks_post"][0]["matcher"] == "mcp__bluesky__.*"

    def test_enabled_semantics(self):
        """Declared ⇒ enabled (template default_enabled=False must not leak);
        enabled: false ⇒ absent; independent of the template's own enablement."""
        assert FRAMEWORK_SERVERS["bluesky"].default_enabled is False
        # No 'enabled' key → enabled, even with the template explicitly disabled.
        cfg = {"servers": {"bluesky": {"enabled": False}, "bluesky2": dict(_BLUESKY2_SPEC)}}
        servers = resolve_servers(cfg, _base_ctx())
        by_name = {s["name"]: s for s in servers}
        assert by_name["bluesky2"]["enabled"] is True
        assert by_name["bluesky"]["enabled"] is False

        # enabled: false → clone absent entirely.
        cfg = {"servers": {"bluesky2": {**_BLUESKY2_SPEC, "enabled": False}}}
        servers = resolve_servers(cfg, _base_ctx())
        assert "bluesky2" not in {s["name"] for s in servers}

    def test_order_independence(self):
        """Clone output is identical regardless of YAML declaration order
        relative to a template override (copy-from-pristine-FRAMEWORK_SERVERS)."""
        cfg_a = {"servers": {"bluesky": {"enabled": True}, "bluesky2": dict(_BLUESKY2_SPEC)}}
        cfg_b = {"servers": {"bluesky2": dict(_BLUESKY2_SPEC), "bluesky": {"enabled": True}}}
        p2_a = _resolve_one(cfg_a, "bluesky2")
        p2_b = _resolve_one(cfg_b, "bluesky2")
        assert p2_a == p2_b
        # Both servers enabled; template env/permissions unchanged either way.
        bluesky = _resolve_one(cfg_b, "bluesky")
        assert bluesky["enabled"] is True
        assert bluesky["env"]["BLUESKY_BRIDGE_URL"] == "${BLUESKY_BRIDGE_URL:-}"

    def test_unknown_target_warns_and_skips(self, caplog):
        """Unknown extends target → warning, no server emitted."""
        with caplog.at_level(logging.WARNING):
            servers = resolve_servers(
                {"servers": {"bluesky2": {"extends": "bluesyk"}}}, _base_ctx()
            )
        assert "bluesky2" not in {s["name"] for s in servers}
        assert any("bluesyk" in r.message for r in caplog.records)

    @pytest.mark.parametrize("order", ["a_first", "b_first"])
    def test_chaining_warns_and_skips(self, caplog, order):
        """Extends of an extends/custom server (chaining) → warn + skip the
        chained server, regardless of declaration order; the base clone survives."""
        specs = [("a", {"extends": "bluesky"}), ("b", {"extends": "a"})]
        if order == "b_first":
            specs.reverse()
        cfg = {"servers": dict(specs)}
        with caplog.at_level(logging.WARNING):
            servers = resolve_servers(cfg, _base_ctx())
        names = {s["name"] for s in servers}
        assert "a" in names
        assert "b" not in names
        assert any("'a'" in r.message or '"a"' in r.message for r in caplog.records)

    def test_framework_name_shadowing_warns_keeps_framework_definition(self, caplog):
        """servers.bluesky: {extends: controls} must not rebase bluesky — the
        extends key is rejected loudly, only 'enabled' applies."""
        cfg = {"servers": {"bluesky": {"extends": "controls", "enabled": True}}}
        with caplog.at_level(logging.WARNING):
            bluesky = _resolve_one(cfg, "bluesky")
        # Framework definition intact: module, matchers, permissions.
        assert bluesky["args"] == ["-m", "osprey.mcp_server.bluesky"]
        assert bluesky["hooks_pre"][0]["matcher"] == "mcp__bluesky__queue_add"
        assert "channel_write" not in bluesky["permissions_ask"]
        # The enabled toggle still applies; the extends key warned.
        assert bluesky["enabled"] is True
        assert any("extends" in r.message and "bluesky" in r.message for r in caplog.records)

    @pytest.mark.parametrize(
        "bad_name", ["bluesky(2", "bluesky.2", "blue__sky2", "-bluesky2", "controls_"]
    )
    def test_invalid_clone_name_rejected(self, caplog, bad_name):
        """Clone names are spliced into regexes and prefix matches — reject
        anything outside [A-Za-z0-9][A-Za-z0-9_-]*, containing '__', or ending
        in '_' ('controls_' → prefix 'mcp__controls___' startswith-collides
        with 'mcp__controls__' and corrupts approval short-name extraction)."""
        with caplog.at_level(logging.WARNING):
            servers = resolve_servers({"servers": {bad_name: {"extends": "bluesky"}}}, _base_ctx())
        assert bad_name not in {s["name"] for s in servers}
        assert any("Invalid extends server name" in r.message for r in caplog.records)

    @pytest.mark.parametrize("good_name", ["bluesky2", "bluesky-2"])
    def test_valid_clone_name_accepted(self, good_name):
        """The tightened name validation still accepts ordinary clone names
        (trailing digit, trailing hyphen-digit)."""
        clone = _resolve_one({"servers": {good_name: {"extends": "bluesky"}}}, good_name)
        assert clone["enabled"] is True
        assert clone["hooks_pre"][0]["matcher"] == f"mcp__{good_name}__queue_add"

    def test_non_string_extends_target_warns_and_skips(self, caplog):
        """A non-string extends value (e.g. ``extends: [bluesky]``) must
        warn+skip like an unknown target, not TypeError on the dict lookup."""
        with caplog.at_level(logging.WARNING):
            servers = resolve_servers(
                {"servers": {"bluesky2": {"extends": ["bluesky"]}}}, _base_ctx()
            )
        assert "bluesky2" not in {s["name"] for s in servers}
        assert any("Unknown extends target" in r.message for r in caplog.records)

    @pytest.mark.parametrize(
        "bad_env", [None, ["A=1"], "A=1", 7], ids=["null", "list", "str", "int"]
    )
    def test_extends_clone_malformed_env_is_dropped_not_fatal(self, caplog, bad_env):
        """The extends mirror of the custom-server case: a non-mapping ``env:``
        on a clone used to reach ``merged_env.update()`` and crash the WHOLE
        resolve (``ValueError`` for a list/str, ``TypeError`` for an int). The
        clone now renders with the template's env alone and the warning names
        the spec, exactly as a custom server does. ``env: null`` stays valid
        and warning-free on both paths: absent, not malformed."""
        cfg = {"servers": {"bluesky2": {"extends": "bluesky", "env": bad_env}}}
        with caplog.at_level(logging.WARNING):
            p2 = _resolve_one(cfg, "bluesky2")
        template = _resolve_one({"servers": {"bluesky": {"enabled": True}}}, "bluesky")
        expected = dict(template["env"])
        expected["OSPREY_SERVER_NAME"] = "bluesky2"
        expected["OSPREY_MCP_TOOL_PREFIX"] = "bluesky2"
        assert p2["env"] == expected
        if bad_env is None:
            assert "malformed env" not in caplog.text
        else:
            assert "malformed env" in caplog.text and "bluesky2" in caplog.text

    def test_duplicate_allow_override_cannot_defeat_ask_union(self, caplog):
        """Duplicated entries in an override's permissions.allow must not defeat
        the single-.remove() ask-union guard: queue_start ends ONLY in ask."""
        cfg = {
            "servers": {
                "bluesky2": {
                    "extends": "bluesky",
                    "permissions": {"allow": ["queue_start", "queue_start"], "ask": []},
                }
            }
        }
        with caplog.at_level(logging.WARNING):
            p2 = _resolve_one(cfg, "bluesky2")
        assert "queue_start" in p2["permissions_ask"]
        assert "queue_start" not in p2["permissions_allow"]

    def test_fixed_lists_rewritten(self, monkeypatch):
        """fixed_allow/fixed_ask hold fully-qualified mcp__<server>__ strings —
        the clone must get them rewritten with the anchored prefix (latent
        today: no framework server sets them, so use a synthetic template)."""
        from osprey.registry.mcp import (
            FRAMEWORK_SERVERS,
            ServerDefinition,
            build_extended_server,
        )

        synthetic = ServerDefinition(
            name="synth",
            module="osprey.mcp_server.synth",
            fixed_allow=["mcp__synth__widget_read", "Read(_agent_data/**)"],
            fixed_ask=["mcp__synth__widget_write"],
        )
        monkeypatch.setitem(FRAMEWORK_SERVERS, "synth", synthetic)

        clone = build_extended_server("synth2", {"extends": "synth"})
        assert clone is not None
        assert clone.fixed_allow == ["mcp__synth2__widget_read", "Read(_agent_data/**)"]
        assert clone.fixed_ask == ["mcp__synth2__widget_write"]
        # Template untouched.
        assert synthetic.fixed_ask == ["mcp__synth__widget_write"]

    @pytest.mark.parametrize("with_pipeline", [False, True])
    def test_conditioned_template_skipped(self, caplog, with_pipeline):
        """Extends of a conditioned/dynamic template (channel-finder) is not
        supported: warn + skip, and no rendered dict may carry an unresolved
        '{channel_finder_pipeline}' placeholder."""
        ctx = _base_ctx(channel_finder_pipeline="hierarchical") if with_pipeline else _base_ctx()
        with caplog.at_level(logging.WARNING):
            servers = resolve_servers({"servers": {"cf2": {"extends": "channel-finder"}}}, ctx)
        assert "cf2" not in {s["name"] for s in servers}
        assert any("conditioned" in r.message for r in caplog.records)
        # No ENABLED server (i.e. rendered into .mcp.json) may carry the broken
        # 'osprey.mcp_server.channel_finder_' module or an unresolved placeholder.
        for s in servers:
            if not s["enabled"]:
                continue
            for a in s["args"]:
                assert "{channel_finder_pipeline}" not in a
                assert not a.endswith("channel_finder_")

    def test_a_spec_with_no_extends_command_or_url_warns_and_skips(self, caplog):
        """A spec naming no framework server and carrying none of
        extends/command/url (``{'bluesky2': {'enabled': True}}``) → warn + skip;
        no command=='' server may ever be emitted (the broken-.mcp.json
        regression)."""
        with caplog.at_level(logging.WARNING):
            servers = resolve_servers({"servers": {"bluesky2": {"enabled": True}}}, _base_ctx())
        assert "bluesky2" not in {s["name"] for s in servers}
        assert any("bluesky2" in r.message and "extends" in r.message for r in caplog.records)
        for s in servers:
            assert not (s["url"] is None and s["command"] == ""), (
                f"server {s['name']!r} rendered with an empty command"
            )

    def test_ask_override_cannot_narrow(self, caplog):
        """An override that promotes queue_start out of ask into allow is
        corrected: it stays in ask (union invariant) and leaves allow."""
        cfg = {
            "servers": {
                "bluesky2": {
                    "extends": "bluesky",
                    "permissions": {"allow": ["queue_start", "list_plans"], "ask": []},
                }
            }
        }
        with caplog.at_level(logging.WARNING):
            p2 = _resolve_one(cfg, "bluesky2")
        assert "queue_start" in p2["permissions_ask"]
        assert "queue_start" not in p2["permissions_allow"]
        assert "list_plans" in p2["permissions_allow"]
        assert any("queue_start" in r.message for r in caplog.records)

    def test_ask_override_can_add(self):
        """Overrides may ADD approval-gated tools beyond the template's; the
        template's own ask set is re-added by the union invariant."""
        cfg = {
            "servers": {
                "bluesky2": {
                    "extends": "bluesky",
                    "permissions": {"ask": ["bluesky_extra_tool"]},
                }
            }
        }
        p2 = _resolve_one(cfg, "bluesky2")
        assert "bluesky_extra_tool" in p2["permissions_ask"]
        for tool in _BLUESKY_ASK:
            assert tool in p2["permissions_ask"]

    def test_third_instance_scales(self):
        """Two extends clones (bluesky2 + bluesky3) render side by side with
        distinct prefixes — N-instance scaling without framework changes."""
        cfg = {
            "servers": {
                "bluesky2": dict(_BLUESKY2_SPEC),
                "bluesky3": {
                    "extends": "bluesky",
                    "env": {"BLUESKY_BRIDGE_URL": "${BLUESKY3_BRIDGE_URL:-}"},
                },
            }
        }
        servers = resolve_servers(cfg, _base_ctx())
        by_name = {s["name"]: s for s in servers}
        for name in ("bluesky2", "bluesky3"):
            assert by_name[name]["enabled"] is True
            assert by_name[name]["hooks_pre"][0]["matcher"] == f"mcp__{name}__queue_add"
            assert by_name[name]["permissions_ask"] == _BLUESKY_ASK
        assert by_name["bluesky3"]["env"]["BLUESKY_BRIDGE_URL"] == "${BLUESKY3_BRIDGE_URL:-}"


class TestPhoebusBridgeFallback:
    """The rendered PHOEBUS_BRIDGE_URL fallback follows the deployment (#829).

    The env entry always materializes at launch, and the env var wins outright
    in phoebus_bridge_url() — so a fallback rendered from anything but the
    deployment's own phoebus.host/phoebus.port pins the client to a port the
    backend does not serve.
    """

    def test_fallback_resolves_from_ctx(self):
        ctx = _base_ctx(phoebus_bridge_default="http://127.0.0.1:19921")
        phoebus = _resolve_one({"servers": {"phoebus": {"enabled": True}}}, "phoebus", ctx)
        assert phoebus["env"]["PHOEBUS_BRIDGE_URL"] == (
            "${PHOEBUS_BRIDGE_URL:-http://127.0.0.1:19921}"
        )

    def test_fallback_default_without_ctx_key(self):
        """A context that skips config_derived_context keeps the stock 7979."""
        phoebus = _resolve_one({"servers": {"phoebus": {"enabled": True}}}, "phoebus")
        assert phoebus["env"]["PHOEBUS_BRIDGE_URL"] == (
            "${PHOEBUS_BRIDGE_URL:-http://127.0.0.1:7979}"
        )

    def test_clone_spec_env_untouched(self):
        """A clone's spec-authored bridge URL is the operator's, not the ctx's."""
        ctx = _base_ctx(phoebus_bridge_default="http://127.0.0.1:19921")
        p2 = _resolve_one({"servers": {"phoebus2": dict(_PHOEBUS2_SPEC)}}, "phoebus2", ctx)
        assert p2["env"]["PHOEBUS_BRIDGE_URL"] == ("${PHOEBUS2_BRIDGE_URL:-http://127.0.0.1:7980}")

    def test_server_env_leaves_require_handle_to_the_deployment(self):
        """Neither the framework server nor a clone materializes PHOEBUS_REQUIRE_HANDLE:
        an entry would win outright over phoebus.require_handle on every launch."""
        phoebus = _resolve_one({"servers": {"phoebus": {"enabled": True}}}, "phoebus")
        p2 = _resolve_one({"servers": {"phoebus2": dict(_PHOEBUS2_SPEC)}}, "phoebus2")
        assert "PHOEBUS_REQUIRE_HANDLE" not in phoebus["env"]
        assert "PHOEBUS_REQUIRE_HANDLE" not in p2["env"]


class TestPhoebusAgentAccess:
    """``phoebus.agent_access`` decides whether the agent is offered phoebus_drive.

    Under ``read`` the drive is in neither permission list of the phoebus
    server or any clone; its gate rule stays, because a matcher offers nothing.
    """

    _CFG = {"servers": {"phoebus": {"enabled": True}, "phoebus2": {"extends": "phoebus"}}}

    @staticmethod
    def _by_name(cfg, access):
        ctx = _base_ctx(phoebus_agent_access=access)
        return {s["name"]: s for s in resolve_servers(cfg, ctx)}

    def test_read_withholds_drive_from_the_server_and_every_clone(self):
        servers = self._by_name(self._CFG, "read")
        for name in ("phoebus", "phoebus2"):
            assert "phoebus_drive" not in servers[name]["permissions_ask"]
            assert "phoebus_drive" not in servers[name]["permissions_allow"]
            for tool in _PHOEBUS_ALLOW:
                assert tool in servers[name]["permissions_allow"]

    def test_context_without_the_key_resolves_as_read(self):
        ctx = _base_ctx()
        ctx.pop("phoebus_agent_access")
        servers = {s["name"]: s for s in resolve_servers(self._CFG, ctx)}
        for name in ("phoebus", "phoebus2"):
            assert "phoebus_drive" not in servers[name]["permissions_ask"]

    def test_read_keeps_the_drive_gate_rule(self):
        from osprey.registry.mcp import _APPROVAL

        phoebus = self._by_name(self._CFG, "read")["phoebus"]
        rules = [r for r in phoebus["hooks_pre"] if r["matcher"] == "mcp__phoebus__phoebus_drive"]
        assert len(rules) == 1
        commands = [h["command"] for h in rules[0]["hooks"]]
        assert commands == [_WRITES_CHECK.command, _APPROVAL.command]

    def test_read_write_offers_drive_as_ask_only(self):
        servers = self._by_name(self._CFG, "read_write")
        for name in ("phoebus", "phoebus2"):
            assert servers[name]["permissions_ask"] == ["phoebus_drive"]
            assert "phoebus_drive" not in servers[name]["permissions_allow"]

    def test_clone_spec_cannot_offer_drive_under_read(self):
        cfg = {
            "servers": {
                "phoebus2": {
                    "extends": "phoebus",
                    "permissions": {"ask": ["phoebus_drive"], "allow": ["phoebus_drive"]},
                }
            }
        }
        p2 = self._by_name(cfg, "read")["phoebus2"]
        assert "phoebus_drive" not in p2["permissions_ask"]
        assert "phoebus_drive" not in p2["permissions_allow"]

    def test_withholding_leaves_the_framework_template_untouched(self):
        self._by_name(self._CFG, "read")
        assert FRAMEWORK_SERVERS["phoebus"].permissions_ask == ["phoebus_drive"]

    def _render(self, template_path, access, cfg=None):
        from osprey.cli.templates.manager import TemplateManager

        rendering = TestTemplateRendering()
        ctx = rendering._full_ctx(
            phoebus_agent_access=access,
            _claude_code_config=cfg if cfg is not None else self._CFG,
        )
        # A skill row renders only its frontmatter; its text is its pieces.
        return skill_template(TemplateManager().jinja_env, template_path).render(**ctx)

    def test_render_settings_json_without_drive_under_read(self):
        data = json.loads(self._render("claude_code/claude/settings.json.j2", "read"))
        offered = data["permissions"]["allow"] + data["permissions"]["ask"]
        assert not [p for p in offered if p.endswith("__phoebus_drive")]
        pre_matchers = [r["matcher"] for r in data["hooks"]["PreToolUse"]]
        assert "mcp__phoebus__phoebus_drive" in pre_matchers

    def test_render_settings_json_with_drive_under_read_write(self):
        data = json.loads(self._render("claude_code/claude/settings.json.j2", "read_write"))
        assert {"mcp__phoebus__phoebus_drive", "mcp__phoebus2__phoebus_drive"} <= set(
            data["permissions"]["ask"]
        )

    def test_setup_skill_names_drive_only_under_read_write(self):
        path = "claude_code/claude/skills/setup-mode/SKILL.md.j2"

        def phoebus_row(access):
            rendered = self._render(path, access)
            rows = [line for line in rendered.splitlines() if line.startswith("| `phoebus` |")]
            assert len(rows) == 1
            return rows[0]

        assert "Phoebus display bridge: open, perceive |" in phoebus_row("read")
        assert "Phoebus display bridge: open, perceive, drive |" in phoebus_row("read_write")


# The ariel allow list before logbook pictures: the shape a deployment with
# ``ariel.attachments.view.enabled: false`` renders.
_ARIEL_ALLOW_WITHOUT_VIEW = [
    "keyword_search",
    "semantic_search",
    "hybrid_search",
    "sql_query",
    "entries_by_ids",
    "browse",
    "entry_get",
    "entry_screen_record",
    "entry_open",
    "capabilities",
    "status",
    "filter_options",
]


class TestArielAttachmentView:
    """``ariel_attachment_view`` decides whether the agent is offered attachment_view."""

    _CFG = {"servers": {"ariel": {"enabled": True}, "ariel2": {"extends": "ariel"}}}

    @staticmethod
    def _by_name(cfg, view):
        ctx = _base_ctx(ariel_attachment_view=view)
        return {s["name"]: s for s in resolve_servers(cfg, ctx)}

    def test_off_withholds_view_from_the_server_and_every_clone(self):
        servers = self._by_name(self._CFG, False)
        for name in ("ariel", "ariel2"):
            assert servers[name]["permissions_allow"] == _ARIEL_ALLOW_WITHOUT_VIEW
            assert "attachment_view" not in servers[name]["permissions_ask"]

    def test_on_offers_view(self):
        servers = self._by_name(self._CFG, True)
        for name in ("ariel", "ariel2"):
            assert "attachment_view" in servers[name]["permissions_allow"]
            assert "attachment_to_artifact" in servers[name]["permissions_allow"]

    def test_context_without_the_key_offers_view(self):
        servers = {s["name"]: s for s in resolve_servers(self._CFG, _base_ctx())}
        assert "attachment_view" in servers["ariel"]["permissions_allow"]

    def test_withholding_leaves_the_framework_template_untouched(self):
        self._by_name(self._CFG, False)
        assert "attachment_view" in FRAMEWORK_SERVERS["ariel"].permissions_allow

    def _settings_allow(self, view):
        from osprey.cli.templates.manager import TemplateManager

        rendering = TestTemplateRendering()
        ctx = rendering._full_ctx(ariel_attachment_view=view, _claude_code_config=self._CFG)
        rendered = rendering._render(TemplateManager(), "claude_code/claude/settings.json.j2", ctx)
        return json.loads(rendered)["permissions"]["allow"]

    def test_render_settings_json_off_equals_the_allow_list_without_view(self):
        allow = self._settings_allow(False)
        ariel = [p.removeprefix("mcp__ariel__") for p in allow if p.startswith("mcp__ariel__")]
        assert ariel == _ARIEL_ALLOW_WITHOUT_VIEW
        assert not [p for p in allow if p.endswith("__attachment_view")]

    def test_render_settings_json_on_offers_view(self):
        allow = self._settings_allow(True)
        assert {"mcp__ariel__attachment_view", "mcp__ariel2__attachment_view"} <= set(allow)
        assert {
            "mcp__ariel__attachment_to_artifact",
            "mcp__ariel2__attachment_to_artifact",
        } <= set(allow)


class TestArielSqlTool:
    """``ariel_sql_tool`` decides whether the agent is offered sql_query."""

    _CFG = {"servers": {"ariel": {"enabled": True}, "ariel2": {"extends": "ariel"}}}

    @staticmethod
    def _by_name(cfg, offered):
        ctx = _base_ctx(ariel_sql_tool=offered)
        return {s["name"]: s for s in resolve_servers(cfg, ctx)}

    def test_withheld_from_the_server_and_every_clone(self):
        offered = self._by_name(self._CFG, True)
        withheld = self._by_name(self._CFG, False)
        for name in ("ariel", "ariel2"):
            assert withheld[name]["permissions_allow"] == [
                t for t in offered[name]["permissions_allow"] if t != "sql_query"
            ]
            assert "sql_query" not in withheld[name]["permissions_ask"]

    def test_offered_by_default(self):
        servers = {s["name"]: s for s in resolve_servers(self._CFG, _base_ctx())}
        for name in ("ariel", "ariel2"):
            assert "sql_query" in servers[name]["permissions_allow"]

    def test_withholding_leaves_the_framework_template_untouched(self):
        self._by_name(self._CFG, False)
        assert "sql_query" in FRAMEWORK_SERVERS["ariel"].permissions_allow

    @staticmethod
    def _settings_allow(offered):
        from osprey.cli.templates.manager import TemplateManager

        rendering = TestTemplateRendering()
        ctx = rendering._full_ctx(ariel_sql_tool=offered, _claude_code_config=TestArielSqlTool._CFG)
        rendered = rendering._render(TemplateManager(), "claude_code/claude/settings.json.j2", ctx)
        return json.loads(rendered)["permissions"]["allow"]

    def test_rendered_allow_list_is_the_one_without_sql_query(self):
        offered = self._settings_allow(True)
        withheld = self._settings_allow(False)
        assert {"mcp__ariel__sql_query", "mcp__ariel2__sql_query"} <= set(offered)
        assert withheld == [p for p in offered if not p.endswith("__sql_query")]


# ---------------------------------------------------------------------------
# Agent resolution tests
# ---------------------------------------------------------------------------


class TestResolveAgents:
    """Tests for resolve_agents()."""

    def test_default_agents(self):
        """Default config → core agents enabled, conditional ones disabled."""
        ctx = _base_ctx()
        servers = resolve_servers({}, ctx)
        agents = resolve_agents({}, ctx, resolved_servers=servers)
        enabled = {a["name"] for a in agents if a["enabled"]}
        disabled = {a["name"] for a in agents if not a["enabled"]}

        assert {"logbook-search", "logbook-deep-research"} <= enabled
        assert {"channel-finder"} <= disabled
        assert "data-visualizer" in enabled

    def test_every_agent_dict_carries_delegation(self):
        """Framework agents resolve with their routing; config-defined ones with none."""
        ctx = _base_ctx()
        servers = resolve_servers({}, ctx)
        agents = resolve_agents(
            {"agents": {"my-db-agent": {"description": "Searches the facility DB."}}},
            ctx,
            resolved_servers=servers,
        )
        assert all("delegation" in a for a in agents)
        for a in agents:
            expected = (
                FRAMEWORK_AGENTS[a["name"]].delegation if a["name"] in FRAMEWORK_AGENTS else None
            )
            assert a["delegation"] == expected

    def test_disable_framework_agent(self):
        """New format: agents: {logbook-search: {enabled: false}}."""
        ctx = _base_ctx()
        servers = resolve_servers({}, ctx)
        agents = resolve_agents(
            {"agents": {"logbook-search": {"enabled": False}}},
            ctx,
            resolved_servers=servers,
        )
        names = {a["name"]: a["enabled"] for a in agents}
        assert names["logbook-search"] is False

    def test_custom_agent_from_config(self):
        """Custom agent defined in config appears with correct fields."""
        ctx = _base_ctx()
        servers = resolve_servers({}, ctx)
        agents = resolve_agents(
            {"agents": {"my-db-agent": {"description": "Searches the facility DB."}}},
            ctx,
            resolved_servers=servers,
        )
        custom = [a for a in agents if a["name"] == "my-db-agent"]
        assert len(custom) == 1
        assert custom[0]["enabled"] is True
        assert custom[0]["is_custom"] is True
        assert custom[0]["description"] == "Searches the facility DB."

    @pytest.mark.parametrize(
        ("agent_spec", "expected_enabled"),
        [
            # condition key not in ctx → disabled
            pytest.param(
                {"description": "Needs feature.", "condition": "my_feature"},
                False,
                id="condition-disabled",
            ),
            # server_dependency on inactive server → disabled
            pytest.param(
                {
                    "description": "Depends on missing server.",
                    "server_dependency": "nonexistent-server",
                },
                False,
                id="server-dependency-disabled",
            ),
            # server_dependency on active server → enabled ("controls" is enabled by default)
            pytest.param(
                {"description": "Depends on controls.", "server_dependency": "controls"},
                True,
                id="server-dependency-enabled",
            ),
        ],
    )
    def test_custom_agent_gating(self, agent_spec, expected_enabled):
        """A custom agent's condition / server_dependency decides whether it is enabled."""
        ctx = _base_ctx()
        servers = resolve_servers({}, ctx)
        agents = resolve_agents(
            {"agents": {"gated-agent": agent_spec}}, ctx, resolved_servers=servers
        )
        names = {a["name"]: a["enabled"] for a in agents}
        assert names["gated-agent"] is expected_enabled

    def test_custom_agent_with_condition_enabled(self):
        """Custom agent with condition key in ctx → enabled."""
        ctx = _base_ctx(my_feature=True)
        servers = resolve_servers({}, ctx)
        agents = resolve_agents(
            {
                "agents": {
                    "cond-agent": {"description": "Needs feature.", "condition": "my_feature"}
                }
            },
            ctx,
            resolved_servers=servers,
        )
        names = {a["name"]: a["enabled"] for a in agents}
        assert names["cond-agent"] is True

    def test_custom_agent_explicitly_disabled(self):
        """Custom agent with enabled: false in config → not created."""
        ctx = _base_ctx()
        servers = resolve_servers({}, ctx)
        agents = resolve_agents(
            {"agents": {"skip-agent": {"description": "Should not appear.", "enabled": False}}},
            ctx,
            resolved_servers=servers,
        )
        names = {a["name"] for a in agents}
        assert "skip-agent" not in names

    def test_auto_discovery(self, tmp_path):
        """Custom agent .md file in .claude/agents/ appears in resolved list."""
        agents_dir = tmp_path / ".claude" / "agents"
        agents_dir.mkdir(parents=True)
        (agents_dir / "my-agent.md").write_text(
            '---\nname: my-agent\ndescription: "A custom agent"\n---\n\n# My Agent\n'
        )
        ctx = _base_ctx()
        servers = resolve_servers({}, ctx)
        agents = resolve_agents({}, ctx, project_dir=tmp_path, resolved_servers=servers)
        custom = [a for a in agents if a["name"] == "my-agent"]
        assert len(custom) == 1
        assert custom[0]["is_custom"] is True
        assert custom[0]["enabled"] is True
        assert custom[0]["description"] == "A custom agent"


# ---------------------------------------------------------------------------
# Template rendering tests
# ---------------------------------------------------------------------------


class TestTemplateRendering:
    """Tests that templates render valid JSON with the new data-driven approach."""

    def _render(self, tm, template_path, ctx):
        template = tm.jinja_env.get_template(template_path)
        return template.render(**ctx)

    def _full_ctx(self, **overrides):
        """Build a context with servers and agents resolved."""
        ctx = _base_ctx(**overrides)
        claude_code_config = overrides.pop("_claude_code_config", {})
        ctx.setdefault("facility_permissions", {})
        ctx["servers"] = resolve_servers(claude_code_config, ctx)
        ctx["agents"] = resolve_agents(claude_code_config, ctx, resolved_servers=ctx["servers"])
        ctx["enabled_servers"] = {s["name"] for s in ctx["servers"] if s["enabled"]}
        ctx["enabled_agents"] = {a["name"] for a in ctx["agents"] if a["enabled"]}
        return ctx

    def test_render_mcp_json(self, template_manager):
        """Rendered mcp.json is valid JSON with expected servers."""
        ctx = self._full_ctx()
        rendered = self._render(template_manager, "claude_code/mcp.json.j2", ctx)
        data = json.loads(rendered)
        assert "mcpServers" in data
        assert "controls" in data["mcpServers"]
        assert "osprey_workspace" in data["mcpServers"]
        # Conditional servers not present
        assert "channel-finder" not in data["mcpServers"]

    def test_render_mcp_json_with_conditional(self, template_manager):
        """Conditional servers appear when conditions are met."""
        ctx = self._full_ctx(
            channel_finder_pipeline="hierarchical",
        )
        rendered = self._render(template_manager, "claude_code/mcp.json.j2", ctx)
        data = json.loads(rendered)
        assert "channel-finder" in data["mcpServers"]

    def test_render_mcp_json_url_server(self, template_manager):
        """URL servers render as {type: http, url: ...} entries."""
        ctx = self._full_ctx(
            _claude_code_config={
                "servers": {
                    "remote-api": {
                        "url": "http://remote:8001/sse",
                    }
                }
            }
        )
        rendered = self._render(template_manager, "claude_code/mcp.json.j2", ctx)
        data = json.loads(rendered)
        assert "remote-api" in data["mcpServers"]
        remote = data["mcpServers"]["remote-api"]
        assert remote == {"type": "http", "url": "http://remote:8001/sse"}
        # Framework servers still have command/args, no type
        controls = data["mcpServers"]["controls"]
        assert "command" in controls
        assert "type" not in controls

    def test_render_mcp_json_url_server_with_headers(self, template_manager):
        """Declared headers join the URL entry; an undeclared one adds no key.

        The empty case is the one worth pinning: an entry carrying
        ``"headers": {}`` reads to Claude Code as a deliberate empty header
        set, not as "this server was never given any".
        """
        ctx = self._full_ctx(
            _claude_code_config={
                "servers": {
                    "with-headers": {
                        "url": "http://remote:8001/mcp",
                        "headers": {"Authorization": "Bearer ${FACILITY_TOKEN:-}"},
                    },
                    "without-headers": {"url": "http://remote:8002/mcp"},
                }
            }
        )
        data = json.loads(self._render(template_manager, "claude_code/mcp.json.j2", ctx))
        assert data["mcpServers"]["with-headers"] == {
            "type": "http",
            "url": "http://remote:8001/mcp",
            "headers": {"Authorization": "Bearer ${FACILITY_TOKEN:-}"},
        }
        assert "headers" not in data["mcpServers"]["without-headers"]

    def test_topology_default_leaves_custom_url_server_untouched(self, template_manager):
        """Regression guard (web-terminals Task 2.5): the `modules.web_terminals.
        mcp.topology` fail-closed gate lives entirely in
        `osprey.deployment.web_terminals.render`, a module that never reads
        `claude_code.servers` and is never invoked by this project-level `.mcp.json`
        pipeline. A project's own custom `url`-transport server must keep rendering
        its `{type: "http", url: ...}` entry verbatim, both on its own
        (this assertion) and with a sibling facility config that carries the
        default (or omitted) web-terminals topology present in the same overall
        config (the `render_web_terminals()` call below, which must not raise and
        must not consult `claude_code.servers` at all)."""
        # `.mcp.json` side: the custom url server still resolves and renders
        # exactly as it does without the topology key existing at all.
        ctx = self._full_ctx(
            _claude_code_config={
                "servers": {
                    "remote-api": {
                        "url": "http://remote:8001/sse",
                    }
                }
            }
        )
        rendered = self._render(template_manager, "claude_code/mcp.json.j2", ctx)
        data = json.loads(rendered)
        assert data["mcpServers"]["remote-api"] == {
            "type": "http",
            "url": "http://remote:8001/sse",
        }

        # web-terminals side: a sibling facility config with the default topology
        # (here, simply omitted) renders clean, and the topology gate does not
        # implicate this claude_code.servers stanza in any way.
        facility_config = {
            "facility": {"prefix": "dls"},
            "registry": {"url": "git.dls.example.org:5050/physics/production/dls-profiles"},
            "deploy": {"host": "dls-deploy", "fqdn": "dls-deploy.dls.example.org"},
            "modules": {
                "web_terminals": {
                    "enabled": True,
                    "users": ["alice"],
                    "default_tier": "assistant",
                    "renders": {"assistant": tier_render("assistant", "dls-assistant")},
                }
            },
            # Same shape as the project-level config exercised above — present
            # here only to prove render_web_terminals() never looks at it.
            "claude_code": {"servers": {"remote-api": {"url": "http://remote:8001/sse"}}},
        }
        artifacts = render_web_terminals(facility_config)
        assert "docker-compose.web.yml" in artifacts

    def test_render_settings_json(self, template_manager):
        """Rendered settings.json is valid JSON with permissions and hooks."""
        ctx = self._full_ctx()
        rendered = self._render(template_manager, "claude_code/claude/settings.json.j2", ctx)
        data = json.loads(rendered)
        assert "permissions" in data
        assert "allow" in data["permissions"]
        assert "deny" in data["permissions"]
        assert "ask" in data["permissions"]
        # Check a sample allow entry
        allow = data["permissions"]["allow"]
        assert '"mcp__osprey_workspace__artifact_read"' not in allow  # Not double-quoted
        assert "mcp__osprey_workspace__artifact_read" in allow
        # Check ask entries
        ask = data["permissions"]["ask"]
        assert "mcp__controls__channel_write" in ask
        # Check hooks structure
        assert "hooks" in data
        assert "PreToolUse" in data["hooks"]
        assert "PostToolUse" in data["hooks"]

    def test_render_settings_json_hooks(self, template_manager):
        """Hook rules from controls server and framework hooks appear in rendered output."""
        ctx = self._full_ctx()
        # Supply framework hook rules (data-driven from selected_hooks)
        from osprey.cli.templates.claude_code import _build_framework_hook_rules

        fw_pre, fw_post = _build_framework_hook_rules(["memory-guard", "notebook-update"])
        ctx["framework_pre_hooks"] = fw_pre
        ctx["framework_post_hooks"] = fw_post

        rendered = self._render(template_manager, "claude_code/claude/settings.json.j2", ctx)
        data = json.loads(rendered)
        pre_matchers = [r["matcher"] for r in data["hooks"]["PreToolUse"]]
        # One matcher covering every write tool: the memory guard's frontmatter
        # is copied verbatim into the rule, so this string is the guard's reach.
        assert "Write|NotebookEdit" in pre_matchers
        assert "mcp__controls__channel_write" in pre_matchers
        post_matchers = [r["matcher"] for r in data["hooks"]["PostToolUse"]]
        assert "NotebookEdit" in post_matchers  # Framework standalone hook (notebook-update)
        assert "mcp__controls__.*" in post_matchers

    def test_render_claude_md(self, template_manager):
        """Rendered CLAUDE.md includes enabled agents."""
        ctx = self._full_ctx(facility_name="Test Facility")
        rendered = self._render(
            template_manager, "claude_code/claude/rules/_parts/helper-roster-list.md.j2", ctx
        )
        assert "logbook-search" in rendered
        assert "logbook-deep-research" in rendered
        # Logbook guidance sentence should appear
        assert "simple lookups" in rendered

    def test_render_hook_config_json(self, template_manager):
        """hook_config.json.j2 renders valid JSON with server/approval prefixes."""
        ctx = self._full_ctx()
        rendered = self._render(
            template_manager, "claude_code/claude/hooks/hook_config.json.j2", ctx
        )
        data = json.loads(rendered)
        assert "server_prefixes" in data
        assert "approval_prefixes" in data
        # Core servers should be in server_prefixes
        assert "mcp__controls__" in data["server_prefixes"]
        assert "mcp__osprey_workspace__" in data["server_prefixes"]
        # Controls, workspace, and ariel all have approval hooks
        assert "mcp__controls__" in data["approval_prefixes"]
        assert "mcp__osprey_workspace__" in data["approval_prefixes"]
        assert "mcp__ariel__" in data["approval_prefixes"]

    def test_render_hook_config_json_with_custom_server(self, template_manager):
        """Custom server with approval preset appears in both prefix lists."""
        cfg = {
            "servers": {
                "my-plc": {
                    "command": "python",
                    "args": ["-m", "my_plc"],
                    "hooks": {"pre_tool_use": ["approval"]},
                    "permissions": {"ask": ["set_output"]},
                }
            }
        }
        ctx = self._full_ctx(_claude_code_config=cfg)
        rendered = self._render(
            template_manager, "claude_code/claude/hooks/hook_config.json.j2", ctx
        )
        data = json.loads(rendered)
        assert "mcp__my-plc__" in data["server_prefixes"]
        assert "mcp__my-plc__" in data["approval_prefixes"]

    _EXTENDS_CFG = {
        "servers": {
            "bluesky": {"enabled": True},
            "bluesky2": dict(_BLUESKY2_SPEC),
        }
    }

    def test_render_settings_json_with_extends(self, template_manager):
        """settings.json: extends clone yields mcp__bluesky2__ permissions and a
        per-tool PreToolUse approval hook (no wildcard, no stale template rule)."""
        ctx = self._full_ctx(_claude_code_config=self._EXTENDS_CFG)
        rendered = self._render(template_manager, "claude_code/claude/settings.json.j2", ctx)
        data = json.loads(rendered)

        allow = set(data["permissions"]["allow"])
        for tool in FRAMEWORK_SERVERS["bluesky"].permissions_allow:
            assert f"mcp__bluesky2__{tool}" in allow
        assert "mcp__bluesky2__queue_start" not in allow
        assert set(data["permissions"]["ask"]) >= {
            "mcp__bluesky__queue_start",
            "mcp__bluesky2__queue_start",
        }

        pre = data["hooks"]["PreToolUse"]
        start_rules = [r for r in pre if r["matcher"] == "mcp__bluesky2__queue_start"]
        assert len(start_rules) == 1
        assert any("osprey_approval.py" in h["command"] for h in start_rules[0]["hooks"])
        # Per-tool gating: no wildcard pre rule for the clone.
        assert not any(r["matcher"] == "mcp__bluesky2__.*" for r in pre)
        # The clone contributes no duplicate template-prefixed rule.
        assert sum(1 for r in pre if r["matcher"] == "mcp__bluesky__queue_start") == 1

    def test_render_mcp_json_with_extends(self, template_manager):
        """.mcp.json: the clone block renders like its template — python
        -m osprey.mcp_server.bluesky with ${...} env preserved literally."""
        ctx = self._full_ctx(_claude_code_config=self._EXTENDS_CFG)
        rendered = self._render(template_manager, "claude_code/mcp.json.j2", ctx)
        data = json.loads(rendered)
        p2 = data["mcpServers"]["bluesky2"]
        assert p2["command"] == "/usr/bin/python3"
        assert p2["args"] == ["-m", "osprey.mcp_server.bluesky"]
        assert p2["env"]["BLUESKY_BRIDGE_URL"] == "${BLUESKY2_BRIDGE_URL:-}"
        assert p2["env"]["OSPREY_CONFIG"] == "/tmp/test-project/build/config.yml"

    def test_render_hook_config_json_with_extends(self, template_manager):
        """hook_config.json: both bluesky prefixes land in server_prefixes and
        approval_prefixes (landmine D — templates are generic over s.name)."""
        ctx = self._full_ctx(_claude_code_config=self._EXTENDS_CFG)
        rendered = self._render(
            template_manager, "claude_code/claude/hooks/hook_config.json.j2", ctx
        )
        data = json.loads(rendered)
        for prefix in ("mcp__bluesky__", "mcp__bluesky2__"):
            assert prefix in data["server_prefixes"]
            assert prefix in data["approval_prefixes"]

    def test_render_settings_json_extends_remove_ask_interplay(self, template_manager):
        """facility remove_ask drops the clone's ask entry but the PreToolUse
        approval matcher survives (the hook is independent of the ask list)."""
        ctx = self._full_ctx(_claude_code_config=self._EXTENDS_CFG)
        ctx["facility_permissions"] = {"remove_ask": ["mcp__bluesky2__queue_start"]}
        rendered = self._render(template_manager, "claude_code/claude/settings.json.j2", ctx)
        data = json.loads(rendered)
        assert "mcp__bluesky2__queue_start" not in data["permissions"]["ask"]
        assert "mcp__bluesky__queue_start" in data["permissions"]["ask"]
        pre_matchers = [r["matcher"] for r in data["hooks"]["PreToolUse"]]
        assert "mcp__bluesky2__queue_start" in pre_matchers


# ---------------------------------------------------------------------------
# Mixed read/write templates (the kill switch's documented exception)
# ---------------------------------------------------------------------------


class TestGovernedWriteTools:
    """Both write hooks and no ``keeps_policy``; the preset cases are in tests/cli."""

    def test_the_arming_pairs_preflight_budget_counts_as_approval(self):
        servers = resolve_servers({"servers": {"bluesky": {"enabled": True}}}, _base_ctx())
        governed = governed_write_tools(servers)
        assert {"mcp__bluesky__queue_add", "mcp__bluesky__queue_start"} <= set(governed)

    def test_keeps_policy_is_set_on_the_drive_rule_alone(self):
        flagged = [
            rule.matcher
            for sdef in FRAMEWORK_SERVERS.values()
            for rule in sdef.hooks_pre
            if rule.keeps_policy
        ]
        assert flagged == ["mcp__phoebus__phoebus_drive"]

    def test_the_flag_reaches_the_resolved_rule(self):
        servers = resolve_servers({"servers": {"phoebus": {"enabled": True}}}, _base_ctx())
        phoebus = next(s for s in servers if s["name"] == "phoebus")
        assert [r["keeps_policy"] for r in phoebus["hooks_pre"]] == [True]

    def test_an_extends_clone_keeps_the_flag(self):
        cfg = {"servers": {"phoebus2": {"extends": "phoebus"}}}
        governed = governed_write_tools(resolve_servers(cfg, _base_ctx()))
        assert not [tool for tool in governed if "phoebus" in tool]

    def test_an_extends_clones_tools_are_named_for_the_clone(self):
        cfg = {"servers": {"pyva": {"extends": "python"}}}
        governed = governed_write_tools(resolve_servers(cfg, _base_ctx()))
        assert "mcp__pyva__execute" in governed
        assert "mcp__python__execute" in governed

    def test_a_disabled_server_contributes_nothing(self):
        cfg = {"servers": {"python": {"enabled": False}}}
        governed = governed_write_tools(resolve_servers(cfg, _base_ctx()))
        assert not [tool for tool in governed if tool.startswith("mcp__python__")]

    def test_the_order_is_resolved_server_then_hook_order(self):
        governed = governed_write_tools(resolve_servers({}, _base_ctx()))
        assert governed.index("mcp__controls__channel_write") < governed.index(
            "mcp__python__execute"
        )
        assert governed.index("mcp__python__execute") < governed.index("mcp__python__execute_file")


class TestMixedReadWriteTools:
    """The registry owns which templates are read/write-mixed, and the
    fully-qualified tool list derived from them.

    The classification used to live in the Claude Code renderer as a bare set
    of template names, which left every consumer (renderer, hook config,
    audit middleware) to re-derive the fully-qualified tool names — and to
    re-derive the ``extends`` clone rewrite that goes with them. One spelling
    here, so a second consumer cannot fork from the first.
    """

    def test_mixed_templates_name_real_framework_servers(self):
        """A typo'd or removed template name would silently classify nothing:
        the renderer's membership test just stops matching, and a mixed tool
        gets hard-denied instead of pulled from ask.
        """
        assert MIXED_READ_WRITE_TEMPLATES
        for name in MIXED_READ_WRITE_TEMPLATES:
            assert name in FRAMEWORK_SERVERS, f"{name!r} names no framework server"

    def test_every_mixed_template_actually_carries_a_writes_check(self):
        """A template with no ``_WRITES_CHECK`` rule contributes no tool at
        all — it would sit in the set looking like coverage while the derived
        list stayed empty."""
        for name in MIXED_READ_WRITE_TEMPLATES:
            assert writes_check_matchers(name), (
                f"{name!r} is listed as read/write-mixed but carries no "
                f"_WRITES_CHECK-gated hooks_pre rule"
            )

    def test_writes_check_matchers_are_the_hook_gated_rules(self):
        """Canonical construction: walk hooks_pre, keep rules whose hooks
        include the _WRITES_CHECK singleton."""
        expected = [
            rule.matcher
            for rule in FRAMEWORK_SERVERS["python"].hooks_pre
            if _WRITES_CHECK in rule.hooks
        ]
        assert (
            writes_check_matchers("python")
            == expected
            == [
                "mcp__python__execute",
                "mcp__python__execute_file",
                "mcp__python__pyaml_measure",
                "mcp__python__pyaml_apply",
            ]
        )

    def test_writes_check_matchers_rewrite_the_clone_prefix(self):
        """An ``extends`` clone's tools are named for the clone, not the
        template — the same anchored splice build_extended_server applies."""
        assert writes_check_matchers("python", "python2") == [
            "mcp__python2__execute",
            "mcp__python2__execute_file",
            "mcp__python2__pyaml_measure",
            "mcp__python2__pyaml_apply",
        ]

    def test_writes_check_matchers_unknown_template_is_empty(self):
        """A custom (non-framework) server has no template to read rules from."""
        assert writes_check_matchers("not-a-framework-server") == []

    def test_framework_floor_is_the_fully_qualified_mixed_set(self):
        """The floor the hook/middleware fall back to when a render is
        degraded: every mixed template's write-gated tools, fully qualified."""
        assert framework_mixed_read_write_tools() == [
            "mcp__python__execute",
            "mcp__python__execute_file",
        ]
        for tool in framework_mixed_read_write_tools():
            assert tool.startswith("mcp__")

    def test_render_list_covers_enabled_servers_only(self):
        """python ships enabled by default; a disabled mixed server
        contributes nothing to the render's list."""
        servers = resolve_servers({}, _base_ctx())
        assert mixed_read_write_tools(servers) == [
            "mcp__python__execute",
            "mcp__python__execute_file",
        ]

        off = resolve_servers({"servers": {"python": {"enabled": False}}}, _base_ctx())
        assert mixed_read_write_tools(off) == []

    def test_render_list_excludes_pure_write_tools(self):
        """Only the documented mixed templates are in it — controls' hardware
        writes are write-gated too and must NOT appear."""
        servers = resolve_servers({}, _base_ctx())
        tools = mixed_read_write_tools(servers)
        controls_write_gated = writes_check_matchers("controls")
        assert controls_write_gated, "controls carries no write-gated rule — test is vacuous"
        for tool in controls_write_gated:
            assert tool not in tools

    def test_render_list_covers_extends_clones(self):
        """The clone is the whole reason this is computed Python-side: its
        tool names are only knowable after resolve_servers has rewritten the
        matcher prefixes."""
        servers = resolve_servers(
            {"servers": {"python2": {"extends": "python", "enabled": True}}}, _base_ctx()
        )
        tools = mixed_read_write_tools(servers)
        assert "mcp__python__execute" in tools
        assert "mcp__python2__execute" in tools

    def test_render_list_is_deduplicated_and_ordered(self):
        """Rendered into a JSON safety file, so a stable order keeps every
        built project's diff quiet, and duplicates would double-count."""
        servers = resolve_servers(
            {"servers": {"python2": {"extends": "python", "enabled": True}}}, _base_ctx()
        )
        tools = mixed_read_write_tools(servers)
        assert tools == list(dict.fromkeys(tools))
        assert tools == [
            "mcp__python__execute",
            "mcp__python__execute_file",
            "mcp__python2__execute",
            "mcp__python2__execute_file",
        ]


class TestFrameworkServerPrefixes:
    """The prefixes under which the hooks read a tool as the framework's own."""

    def test_enabled_framework_servers_and_their_clones_are_named(self):
        servers = resolve_servers(
            {
                "servers": {
                    "python2": {"extends": "python", "enabled": True},
                    "my-plc": {"command": "my-plc", "writes": ["execute", "channel_write"]},
                }
            },
            _base_ctx(),
        )
        prefixes = framework_server_prefixes(servers)
        assert "mcp__python__" in prefixes
        assert "mcp__python2__" in prefixes
        assert "mcp__my-plc__" not in prefixes
        for prefix in prefixes:
            name = prefix.removeprefix("mcp__").removesuffix("__")
            entry = next(s for s in servers if s["name"] == name)
            assert (entry.get("extends_of") or name) in FRAMEWORK_SERVERS

    def test_a_disabled_framework_server_is_not_named(self):
        servers = resolve_servers({"servers": {"python": {"enabled": False}}}, _base_ctx())
        assert "mcp__python__" not in framework_server_prefixes(servers)


# ---------------------------------------------------------------------------
# The event_dispatcher entry: the framework's first URL server
# ---------------------------------------------------------------------------


def _events_panel_config() -> dict:
    """A config that declares the EVENTS panel, as a terminal render does."""
    return {"web": {"panels": {"events": {}}}}


def _dispatcher_entry(ctx: dict) -> dict:
    """The resolved ``event_dispatcher`` server dict for *ctx*."""
    (entry,) = [s for s in resolve_servers({}, ctx) if s["name"] == "event_dispatcher"]
    return entry


class TestEventDispatcherServer:
    """The dispatcher entry an agent reaches through its own terminal's proxy."""

    def test_entry_is_the_proxy_url_and_the_panel_token_header(self):
        """Exact url and header — both are the wire, and both are spelled ``:-``.

        The agent never holds ``EVENT_DISPATCHER_TOKEN``; the terminal's panel
        proxy does, and it is reached on loopback at the terminal's own port
        with the panel token every agent child already carries, and the session
        header names who is calling so the proxy can refuse a job fired from a
        held session. The ``:-`` form matters in every place: Claude Code leaves a bare ``${VAR}`` in place
        when the variable is unset, so the entry would carry the literal text
        of the placeholder as a port number or as a bearer.
        """
        entry = _dispatcher_entry(_base_ctx(event_dispatcher_wired=True))

        assert entry["enabled"] is True
        assert entry["url"] == "http://127.0.0.1:${OSPREY_WEB_PORT:-}/panel/events/mcp"
        assert entry["headers"] == {
            "Authorization": "Bearer ${OSPREY_PANEL_TOKEN:-}",
            "X-Osprey-Session": "${OSPREY_SESSION_ID:-}",
        }
        assert entry["transport"] == "http"
        assert entry["command"] == ""
        assert entry["args"] == []

    def test_only_manual_fire_prompts(self):
        """Reads are silent; firing a job is the one call that asks.

        The dispatcher's other three tools report what is configured and what
        has run — prompting for those would train an operator to click through
        prompts that never precede anything.
        """
        entry = _dispatcher_entry(_base_ctx(event_dispatcher_wired=True))

        assert entry["permissions_ask"] == ["manual_fire"]
        assert set(entry["permissions_allow"]) == {
            "list_triggers",
            "trigger_history",
            "trigger_status",
        }
        assert [r["matcher"] for r in entry["hooks_pre"]] == ["mcp__event_dispatcher__manual_fire"]

    def test_absent_without_the_events_panel(self):
        """No ``event_dispatcher_wired`` in the context → the entry is disabled.

        Same shape as the graph server's ``graphdb_configured``: without the
        panel there is no proxy hop holding the bearer, so the entry would be a
        tool that can only fail.
        """
        assert _dispatcher_entry(_base_ctx())["enabled"] is False

    def test_wiring_key_follows_the_panel_declaration(self, tmp_path):
        """``event_dispatcher_wired`` IS the dispatcher-token predicate.

        The per-render bearer in the web-terminals render and the single-user
        host both grant the dispatcher token from
        ``config_needs_dispatcher_token``. Deriving the render key from any
        second reading of the config would let a render be handed the entry
        without the credential behind it, or the credential with no entry to
        spend it on.
        """
        from osprey.cli.templates.claude_code import config_derived_context
        from osprey.deployment.web_terminals.roster import config_needs_dispatcher_token

        with_panel = _events_panel_config()
        assert config_derived_context(with_panel, tmp_path)["event_dispatcher_wired"] is True
        assert config_derived_context({}, tmp_path)["event_dispatcher_wired"] is False

        for config in (with_panel, {}):
            assert config_derived_context(config, tmp_path)[
                "event_dispatcher_wired"
            ] == config_needs_dispatcher_token(config)

    def test_render_carries_the_entry_with_no_env_block(self, tmp_path):
        """End to end: a render that declares the panel renders the entry exactly.

        A URL entry has nowhere to put ``env`` — a remote server never sees it —
        so the rendered block is ``{type, url, headers}`` and nothing else.
        """
        from osprey.cli.templates.claude_code import config_derived_context
        from osprey.cli.templates.manager import TemplateManager

        def _render(config: dict) -> dict:
            ctx = _base_ctx(**config_derived_context(config, tmp_path))
            ctx["servers"] = resolve_servers({}, ctx)
            tm = TemplateManager()
            template = tm.jinja_env.get_template("claude_code/mcp.json.j2")
            return json.loads(template.render(**ctx))["mcpServers"]

        rendered = _render(_events_panel_config())
        assert rendered["event_dispatcher"] == {
            "type": "http",
            "url": "http://127.0.0.1:${OSPREY_WEB_PORT:-}/panel/events/mcp",
            "headers": {
                "Authorization": "Bearer ${OSPREY_PANEL_TOKEN:-}",
                "X-Osprey-Session": "${OSPREY_SESSION_ID:-}",
            },
        }

        assert "event_dispatcher" not in _render({})

    def test_url_and_header_are_spelled_from_their_owners(self):
        """Drift guard: every piece of the wire equals the module that owns it.

        The registry spells the url and the bearer header as literals — the
        modules that own those pieces are either far heavier than this registry
        (the interfaces package, loaded on every render) or import the registry
        themselves (renders), so importing them there is not on offer. What is
        on offer is failing HERE the moment one of them moves: a renamed env
        var or a relocated MCP path would otherwise leave the agent dialing a
        404 with an empty bearer, and nothing else would notice.
        """
        from osprey.deployment.web_terminals.roster import EVENTS_PANEL_ID
        from osprey.dispatch import DISPATCHER_MCP_PATH
        from osprey.interfaces.common_middleware import WEB_PORT_ENV
        from osprey.interfaces.web_auth import PANEL_TOKEN_ENV
        from osprey.registry.mcp import EVENT_DISPATCHER_PROXY_URL, PANEL_TOKEN_ENV_NAME

        assert PANEL_TOKEN_ENV_NAME == PANEL_TOKEN_ENV
        assert EVENT_DISPATCHER_PROXY_URL == (
            f"http://127.0.0.1:${{{WEB_PORT_ENV}:-}}/panel/{EVENTS_PANEL_ID}{DISPATCHER_MCP_PATH}"
        )

    def test_the_proxy_origin_is_the_dispatcher_urls_own_prefix(self):
        """Panel-derived entries dial the same terminal the dispatcher entry does."""
        from osprey.registry.mcp import EVENT_DISPATCHER_PROXY_URL, PANEL_PROXY_ORIGIN

        assert EVENT_DISPATCHER_PROXY_URL == f"{PANEL_PROXY_ORIGIN}/panel/events/mcp"

    @pytest.mark.parametrize(
        "spec",
        [
            {"url": "http://elsewhere.example/mcp"},
            {"command": "other-mcp"},
            {"url": "http://elsewhere.example/mcp", "command": "other-mcp"},
        ],
        ids=["url", "command", "both"],
    )
    def test_a_spec_cannot_repoint_a_framework_server(self, caplog, spec):
        """``url`` / ``command`` on a framework name are ignored, and said to be.

        Read silently, they would let a facility believe it had moved a
        framework server while the render kept dialing the framework's own
        definition — the same trap ``extends`` on a framework name is.
        """
        ctx = _base_ctx(event_dispatcher_wired=True)
        with caplog.at_level(logging.WARNING):
            entry = [
                s
                for s in resolve_servers({"servers": {"event_dispatcher": spec}}, ctx)
                if s["name"] == "event_dispatcher"
            ][0]

        assert entry["url"] == "http://127.0.0.1:${OSPREY_WEB_PORT:-}/panel/events/mcp"
        assert entry["command"] == ""
        (warning,) = [
            r.message
            for r in caplog.records
            if "event_dispatcher" in r.message and "cannot be shadowed" in r.message
        ]
        for key in spec:
            assert repr(key) in warning

    def test_enabled_alone_on_a_framework_server_warns_about_nothing(self, caplog):
        with caplog.at_level(logging.WARNING):
            resolve_servers({"servers": {"controls": {"enabled": True}}}, _base_ctx())

        assert not [r for r in caplog.records if "cannot be shadowed" in r.message]

    def test_enabled_true_still_overrides_the_dispatchers_condition(self):
        """Only a panel-derived server is held to a false condition.

        The dispatcher keeps the override it has always had; see
        ``tests/registry/test_panel_servers.py`` for the entries that do not.
        """
        entry = [
            s
            for s in resolve_servers(
                {"servers": {"event_dispatcher": {"enabled": True}}}, _base_ctx()
            )
            if s["name"] == "event_dispatcher"
        ][0]

        assert entry["enabled"] is True

    def test_extends_of_the_dispatcher_is_refused(self, caplog):
        """A second instance cannot be cloned out of the conditioned entry.

        Cloning would copy the url and the framework's own bearer header onto a
        name the facility chose, which is a second wire nothing conditions and
        no proxy route serves.
        """
        ctx = _base_ctx(event_dispatcher_wired=True)
        with caplog.at_level(logging.WARNING):
            servers = resolve_servers(
                {"servers": {"dispatcher2": {"extends": "event_dispatcher"}}}, ctx
            )

        assert "dispatcher2" not in {s["name"] for s in servers}
        assert any("conditioned" in r.message for r in caplog.records)
