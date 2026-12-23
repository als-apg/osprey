"""Render tests for ``.claude/hooks/hook_config.json``.

This file is the rendered contract between the build and the two runtime
consumers that gate control-system writes: the ``osprey_writes_check.py``
PreToolUse hook, and the MCP audit middleware. Both read it as data and
classify nothing themselves, so what the template emits *is* the safety
policy — and every key it emits must therefore hold under both writes states,
on both render paths, and when a consumer's context key is missing.

Three properties are pinned here:

1. **All keys are unconditional.** ``mixed_read_write_tools`` and
   ``lane_addressed_tools`` describe properties of a *tool*, not of the
   current posture. They must not inherit the condition of the writes-off
   ``killswitch_deny`` derivation, whose block only runs when writes are
   disabled: the hook and the middleware read this file at run time under
   either posture.

2. **Neither render path claims coverage the other drops.**
   ``TemplateManager.create_project`` renders this file with its own context
   and never calls ``build_claude_code_context``; ``regenerate_claude_code``
   uses the latter, runs last in a build, and is what ships. A key set on one
   path only ships a safety file whose write coverage depends on whether the
   project was built or rebuilt — with no error to say so, since the Jinja
   environment is not strict.

3. **Absence is empty, never missing.** A context key that is merely absent
   renders as nothing at all in this non-strict environment. Consumers
   distinguish "parsed, key absent" (degrade, warn) from "empty list"
   (nothing to cover), so the template must always emit the key.
"""

import json
from pathlib import Path

import pytest
import yaml

from osprey.cli.templates import claude_code
from osprey.cli.templates.manager import TemplateManager
from tests._preset_data import bundle_source_root

_HOOK_CONFIG_TEMPLATE = "claude_code/claude/hooks/hook_config.json.j2"

_PROJECT_COUNTER = 0

# The full key set of the rendered file. Consumers key off exactly these; a
# rename is a runtime contract break, not a cosmetic edit.
_EXPECTED_KEYS = {
    "server_prefixes",
    "approval_prefixes",
    "write_tools",
    "control_system_write_tools",
    "facility_write_tools",
    "governed_tools",
    "framework_prefixes",
    "mixed_read_write_tools",
    "lane_addressed_tools",
    "measurement",
    "app_approvals",
    "app_confirms",
    "app_error_types",
    "plan_mode_denied_tools",
    "session_ask_groups",
}


def _create_project(tmp_path):
    """Build a real project on disk, on one config, through both render paths.

    The declarative half of a project's config lives in its preset now: the
    framework template renders no ``control_system`` block, no service blocks
    and no server selection of its own. A build therefore renders, overlays the
    resolved profile's ``config:``, and regenerates from the result.

    That ordering is what property 2 below now reads: ``create_project``
    derives its Claude Code context from the config.yml it has just written,
    which does not yet carry the preset's block, and the regeneration that runs
    next reads the overlaid one. The regen render is the file that ships.
    """
    from osprey.cli.build_injectors import _inject_bluesky
    from osprey.cli.build_profile import resolve_build_profile
    from osprey.port_layout import DEFAULT_PORT_BASE
    from osprey.utils.config_writer import config_update_fields

    global _PROJECT_COUNTER
    _PROJECT_COUNTER += 1
    manager = TemplateManager()
    name = f"hook-config-{_PROJECT_COUNTER}"

    profile, _preset_dir = resolve_build_profile(None, preset="demo")

    def render(context: dict | None) -> Path:
        project = manager.create_project(
            project_name=name,
            output_dir=tmp_path,
            data_bundle="demo",
            repo_root=bundle_source_root(),
            context={"channel_finder_mode": "hierarchical", **(context or {})},
            force=True,
        )
        config_update_fields(project / "config.yml", profile.config)
        # The build's own injectors, which is where the config learns about the
        # services a top-level profile block asks for. Without them the
        # regeneration path reads a config that never heard of the bluesky
        # queue, and disables a server the first render had enabled.
        _inject_bluesky(
            profile.bluesky, project, profile.virtual_accelerator, base=DEFAULT_PORT_BASE
        )
        return project

    project_dir = render(None)
    manager.generate_manifest(
        project_dir,
        name,
        "demo",
        {},
        artifacts=manager._effective_artifacts("demo", None),
    )
    return manager, project_dir


def _hook_config(project_dir):
    return json.loads((project_dir / ".claude" / "hooks" / "hook_config.json").read_text())


def _reconfigure(project_dir, *, writes_enabled=True, claude_code_servers=None):
    """Rewrite the project's config.yml, the input both render paths read."""
    config_file = project_dir / "config.yml"
    config = yaml.safe_load(config_file.read_text())
    config["control_system"]["writes_enabled"] = writes_enabled
    if claude_code_servers is not None:
        config.setdefault("claude_code", {})["servers"] = claude_code_servers
    config_file.write_text(yaml.dump(config))
    return config


def _regenerate(manager, project_dir):
    """Re-render through build_claude_code_context, the second render path."""
    manager.regenerate_claude_code(project_dir)
    return _hook_config(project_dir)


# A representative multi-server render: a framework write server whose
# matchers are exact tool names (controls), a mixed read/write server
# (python), an `extends` clone of that mixed server (python2), a second
# framework write server (bluesky), and a facility-custom server that declares
# its one write (sitectl), which lands in `write_tools` by its exact name.
_MULTI_SERVER = {
    "bluesky": {"enabled": True},
    "python2": {"extends": "python", "enabled": True},
    "sitectl": {
        "command": "node",
        "args": ["sitectl.js"],
        "writes": ["set_point"],
        "permissions": {"ask": ["set_point"]},
    },
}


# ---------------------------------------------------------------------------
# Key presence, on both render paths
# ---------------------------------------------------------------------------


def test_create_project_path_emits_every_key(tmp_path):
    """The build path renders the full key set, populated."""
    _, project_dir = _create_project(tmp_path)
    config = _hook_config(project_dir)

    assert set(config) == _EXPECTED_KEYS
    assert "mcp__python__" in config["server_prefixes"]
    assert config["mixed_read_write_tools"] == [
        "mcp__python__execute",
        "mcp__python__execute_file",
    ]


def test_regenerate_path_emits_every_key(tmp_path):
    """The regen path renders the same full key set, populated."""
    manager, project_dir = _create_project(tmp_path)
    config = _regenerate(manager, project_dir)

    assert set(config) == _EXPECTED_KEYS
    assert "mcp__python__" in config["server_prefixes"]
    assert config["mixed_read_write_tools"] == [
        "mcp__python__execute",
        "mcp__python__execute_file",
    ]


def test_the_build_path_never_covers_more_than_the_file_that_ships(tmp_path):
    """Neither path may claim coverage the other drops.

    The drift this pins is not hypothetical: create_project builds its own
    context and never runs build_claude_code_context, so a key added only to
    the latter renders EMPTY on the build path — a hook config whose mixed
    read/write exemption covers nothing, beside a fully populated write-tool
    list, in a file nothing validates.

    The two renders are no longer byte-identical, and cannot be. A project's
    declarative config lives in its preset, and a build writes it into
    config.yml AFTER create_project has rendered from the template — so the
    first render sees a config that names no servers yet, and the regeneration
    that runs next sees the whole one. The regen render is therefore the file
    that ships, and it is the RICHER of the two.

    What must still hold is the direction: the build path may not list a tool
    or prefix the shipping file drops. That is the failure the byte comparison
    was there to catch — a build-path render advertising write coverage the
    rebuilt file does not have — and it is checkable without asserting an
    equality the architecture no longer provides.
    """
    manager, project_dir = _create_project(tmp_path)
    built = json.loads((project_dir / ".claude" / "hooks" / "hook_config.json").read_text())
    rebuilt = _regenerate(manager, project_dir)

    def listed(config: dict, key: str) -> set:
        # The session groups are `{label, tools}` rows: what one covers is its tools.
        if key == "session_ask_groups":
            return {tool for group in config[key] for tool in group["tools"]}
        return set(config[key])

    assert set(built) == set(rebuilt) == _EXPECTED_KEYS
    for key in _EXPECTED_KEYS:
        assert listed(built, key) <= listed(rebuilt, key), (
            f"the build path lists {sorted(listed(built, key) - listed(rebuilt, key))} under "
            f"{key!r}, which the file that ships does not"
        )
    assert rebuilt["write_tools"], "no write tools rendered — the comparison is vacuous"
    assert rebuilt["mixed_read_write_tools"], "no mixed tools rendered — the comparison is vacuous"
    assert rebuilt["server_prefixes"], "no server prefixes rendered — the comparison is vacuous"


# ---------------------------------------------------------------------------
# Unconditional: independent of the writes kill switch
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("writes_enabled", [True, False])
def test_keys_are_unconditional_in_both_writes_states(tmp_path, writes_enabled):
    """Writes off must not empty any of the three keys.

    With writes disabled the renderer runs its kill-switch block, which
    classifies mixed vs pure-write tools for ``permissions``. These keys are
    deliberately NOT derived there: the hook and the middleware read this file
    under a readonly posture too, where the kill switch never ran.
    """
    manager, project_dir = _create_project(tmp_path)
    _reconfigure(project_dir, writes_enabled=writes_enabled, claude_code_servers=_MULTI_SERVER)
    config = _regenerate(manager, project_dir)

    assert config["mixed_read_write_tools"] == [
        "mcp__python__execute",
        "mcp__python__execute_file",
        "mcp__python2__execute",
        "mcp__python2__execute_file",
    ]
    assert "mcp__sitectl__set_point" in config["write_tools"]
    assert "mcp__sitectl__" in config["server_prefixes"]


# ---------------------------------------------------------------------------
# server_prefixes
# ---------------------------------------------------------------------------


def test_server_prefixes_names_every_enabled_server(tmp_path):
    """Every enabled server, framework / clone / custom alike — one entry each.

    The middleware fails CLOSED when its own prefix is absent from this list,
    so a missing entry is not a cosmetic gap: it clamps that server to the
    framework floor.
    """
    manager, project_dir = _create_project(tmp_path)
    _reconfigure(project_dir, claude_code_servers=_MULTI_SERVER)
    config = _regenerate(manager, project_dir)

    prefixes = config["server_prefixes"]
    for expected in (
        "mcp__controls__",
        "mcp__python__",
        "mcp__python2__",
        "mcp__bluesky__",
        "mcp__sitectl__",
    ):
        assert expected in prefixes
    assert len(prefixes) == len(set(prefixes)), "duplicate server prefix"


def test_framework_prefixes_name_the_framework_servers_and_their_clones_alone(tmp_path):
    """The hooks know a framework tool by these prefixes and by nothing else.

    A clone made with ``extends`` serves the framework's tools under its own
    name, so it is listed; a facility server is not, so its ``set_point`` (or an
    ``execute`` of its own) is never read as the framework's.
    """
    manager, project_dir = _create_project(tmp_path)
    _reconfigure(project_dir, claude_code_servers=_MULTI_SERVER)
    config = _regenerate(manager, project_dir)

    prefixes = config["framework_prefixes"]
    for expected in ("mcp__controls__", "mcp__python__", "mcp__python2__", "mcp__bluesky__"):
        assert expected in prefixes
    assert "mcp__sitectl__" not in prefixes
    assert set(prefixes) <= set(config["server_prefixes"])


def test_server_prefixes_excludes_disabled_servers(tmp_path):
    """A server the project disables renders no prefix — it launches nothing."""
    manager, project_dir = _create_project(tmp_path)
    _reconfigure(project_dir, claude_code_servers={"python": {"enabled": False}})
    config = _regenerate(manager, project_dir)

    assert "mcp__python__" not in config["server_prefixes"]


# ---------------------------------------------------------------------------
# mixed_read_write_tools
# ---------------------------------------------------------------------------


def test_mixed_read_write_tools_covers_clones_and_excludes_pure_writes(tmp_path):
    """The render's own mixed list, clone names included.

    This is the middleware's clamp exemption: ``write_tools`` MINUS this list.
    A pure-write tool leaking in would be exempted from the clamp; a missing
    clone would clamp a legitimate read-only compute path.
    """
    manager, project_dir = _create_project(tmp_path)
    _reconfigure(project_dir, claude_code_servers=_MULTI_SERVER)
    config = _regenerate(manager, project_dir)

    mixed = config["mixed_read_write_tools"]
    assert mixed == [
        "mcp__python__execute",
        "mcp__python__execute_file",
        "mcp__python2__execute",
        "mcp__python2__execute_file",
    ]
    for pure_write in ("mcp__controls__channel_write", "mcp__bluesky__queue_add"):
        assert pure_write not in mixed
    assert set(mixed).issubset(set(config["write_tools"]))


def test_mixed_read_write_tools_empty_when_no_mixed_server_enabled(tmp_path):
    """Empty list, not a missing key, when the project ships no mixed server."""
    manager, project_dir = _create_project(tmp_path)
    _reconfigure(project_dir, claude_code_servers={"python": {"enabled": False}})
    config = _regenerate(manager, project_dir)

    assert config["mixed_read_write_tools"] == []
    assert "mixed_read_write_tools" in config


# ---------------------------------------------------------------------------
# write_tools stays what it was
# ---------------------------------------------------------------------------


def test_write_tools_still_carries_exact_names_and_the_declared_facility_tool(tmp_path):
    """The pre-existing key is unchanged by the three additions."""
    manager, project_dir = _create_project(tmp_path)
    _reconfigure(project_dir, claude_code_servers=_MULTI_SERVER)
    config = _regenerate(manager, project_dir)

    write_tools = config["write_tools"]
    assert "mcp__controls__channel_write" in write_tools
    assert "mcp__python__execute" in write_tools
    assert "mcp__python2__execute" in write_tools
    # A facility server's declared write, by its exact name.
    assert "mcp__sitectl__set_point" in write_tools


# ---------------------------------------------------------------------------
# control_system_write_tools: the appended extras, and nothing else
# ---------------------------------------------------------------------------


def test_control_system_write_tools_is_empty_when_the_project_names_no_extras(tmp_path):
    """The default: a populated ``write_tools`` beside an EMPTY extras list.

    ``control_system_write_tools`` names only what this render appended on top
    of the server-derived matchers, so a project that sets no
    ``control_system.write_tools`` renders it empty — while ``write_tools``
    itself is full. Emitting the two the other way round (the whole write set,
    or the whole configured list) would hand osprey_config_drift.py names that
    ARE in the kill-switch deny and silence the drift warning it exists to
    raise.
    """
    manager, project_dir = _create_project(tmp_path)
    _reconfigure(project_dir, claude_code_servers=_MULTI_SERVER)
    config = _regenerate(manager, project_dir)

    assert config["control_system_write_tools"] == []
    assert config["write_tools"], "vacuous: nothing was rendered to be excluded from"


# ---------------------------------------------------------------------------
# facility_write_tools: the registry's facility write set, verbatim
# ---------------------------------------------------------------------------

#: A facility server that declares its writes beside one that does not.
_DECLARING_SERVERS = {
    "plc": {
        "command": "node",
        "args": ["plc.js"],
        "writes": ["set_value"],
        "permissions": {"allow": ["get_value", "set_value"]},
    },
    "sitectl": {
        "command": "node",
        "args": ["sitectl.js"],
        "permissions": {"ask": ["set_point"]},
        "hooks": {"pre_tool_use": ["approval"]},
    },
}


def test_facility_write_tools_is_exact_for_a_declaring_server(tmp_path):
    """Declared tools exactly; a list-less server and framework tools contribute nothing."""
    manager, project_dir = _create_project(tmp_path)
    _reconfigure(project_dir, claude_code_servers=_DECLARING_SERVERS)
    config = _regenerate(manager, project_dir)

    assert config["facility_write_tools"] == ["mcp__plc__set_value"]
    assert "mcp__plc__set_value" in config["write_tools"]
    assert not any(t.startswith("mcp__plc__get") for t in config["write_tools"])


def test_facility_write_tools_is_the_producer_output_verbatim(tmp_path, monkeypatch):
    """The template computes nothing: it renders what the registry produced."""
    import osprey.registry.mcp as registry

    produced = ["mcp__plc__set_value", "mcp__unrelated__poke"]
    monkeypatch.setattr(registry, "facility_write_tools", lambda servers: list(produced))
    manager, project_dir = _create_project(tmp_path)
    _reconfigure(project_dir, claude_code_servers=_DECLARING_SERVERS)
    config = _regenerate(manager, project_dir)

    assert config["facility_write_tools"] == produced


def test_facility_write_tools_is_empty_with_no_custom_server(tmp_path):
    """Framework servers, and their extends clones, contribute nothing."""
    manager, project_dir = _create_project(tmp_path)
    _reconfigure(
        project_dir,
        claude_code_servers={"python2": {"extends": "python", "enabled": True}},
    )
    config = _regenerate(manager, project_dir)

    assert config["facility_write_tools"] == []


def test_a_control_system_extra_is_kept_and_appended(tmp_path):
    """PR-5a: a non-framework ``control_system.write_tools`` entry still lands in
    ``write_tools`` and the extras key, beside the facility set."""
    manager, project_dir = _create_project(tmp_path)
    config = _reconfigure(project_dir, claude_code_servers=_DECLARING_SERVERS)
    config["control_system"]["write_tools"] = ["mcp__orbit__apply_correction"]
    (project_dir / "config.yml").write_text(yaml.dump(config))
    rendered = _regenerate(manager, project_dir)

    assert rendered["control_system_write_tools"] == ["mcp__orbit__apply_correction"]
    assert "mcp__orbit__apply_correction" in rendered["write_tools"]
    assert "mcp__orbit__apply_correction" not in rendered["facility_write_tools"]


# ---------------------------------------------------------------------------
# Absence semantics of the rendering context
# ---------------------------------------------------------------------------


def _render_direct(manager, ctx):
    """Render the template with a hand-built context (no project on disk)."""
    return manager.jinja_env.get_template(_HOOK_CONFIG_TEMPLATE).render(**ctx)


def test_absent_mixed_key_renders_an_empty_list():
    """A context missing the key still emits it.

    Jinja is not strict here: an absent key renders as nothing at all, which
    would produce ``"mixed_read_write_tools": ,`` — a hook config that fails to
    parse, taking the whole file's coverage with it. The template defaults it.
    """
    manager = TemplateManager()
    rendered = _render_direct(
        manager,
        {
            "servers": [{"name": "python", "enabled": True, "hooks_pre": []}],
            "control_system_write_tools": [],
        },
    )

    config = json.loads(rendered)
    assert config["mixed_read_write_tools"] == []
    assert config["facility_write_tools"] == []
    assert set(config) == _EXPECTED_KEYS


def test_absent_servers_key_renders_empty_lists_silently():
    """Documents the trap the other tests in this file exist to guard.

    Iterating an undefined name is not an error in this non-strict
    environment — it yields nothing — so a context without ``servers`` renders
    a structurally valid hook config that covers no tool and no server, with
    no error anywhere. Nothing downstream can tell that file from a project
    that legitimately enables nothing.

    Both render paths assign ``servers`` unconditionally, which is what makes
    the file trustworthy; that is a property of the callers, not of the
    template, and it is pinned by the populated-render tests above rather than
    by anything here.
    """
    manager = TemplateManager()
    config = json.loads(_render_direct(manager, {"control_system_write_tools": []}))

    assert set(config) == _EXPECTED_KEYS
    assert config.pop("measurement") == {}
    assert config.pop("app_approvals") == {}
    assert config.pop("app_confirms") == {}
    assert config.pop("app_error_types") == {}
    assert all(value == [] for value in config.values())


def test_rendered_file_is_valid_json_on_a_bare_render():
    """Every key present and typed, even with nothing enabled."""
    manager = TemplateManager()
    config = json.loads(_render_direct(manager, {"servers": [], "control_system_write_tools": []}))

    assert set(config) == _EXPECTED_KEYS
    assert config.pop("measurement") == {}
    assert config.pop("app_approvals") == {}
    assert config.pop("app_confirms") == {}
    assert config.pop("app_error_types") == {}
    for value in config.values():
        assert isinstance(value, list)


# ---------------------------------------------------------------------------
# The build-path context fix this task depends on
# ---------------------------------------------------------------------------


def test_build_path_context_carries_the_mixed_list(tmp_path):
    """create_project's own context computes the mixed list, like the regen path.

    Pinned at the context level as well as through the rendered file, because
    this is a one-line assignment in a path that reads nothing from
    ``build_claude_code_context`` — the kind of omission the rendered file
    reports as an empty list rather than as an error.
    """
    manager, project_dir = _create_project(tmp_path)
    config = yaml.safe_load((project_dir / "config.yml").read_text())
    regen_ctx = claude_code.build_claude_code_context(
        manager.template_root, manager.jinja_env, project_dir, config
    )

    built = _hook_config(project_dir)
    assert built["mixed_read_write_tools"] == regen_ctx["mixed_read_write_tools"]
    assert built["mixed_read_write_tools"], "default render should carry python execute"


# ---------------------------------------------------------------------------
# plan_mode_denied_tools
# ---------------------------------------------------------------------------


def _plan_mode_exemptions():
    """Every tool the registry keeps callable in plan mode, fully qualified."""
    from osprey.registry.mcp import FRAMEWORK_SERVERS

    return {
        f"mcp__{sdef.name}__{tool}"
        for sdef in FRAMEWORK_SERVERS.values()
        for tool in sdef.plan_mode_allowed
    }


def _assert_plan_mode_list_populated(config):
    denied = config["plan_mode_denied_tools"]
    assert "mcp__controls__channel_write" in denied
    assert _plan_mode_exemptions().isdisjoint(denied)


def test_both_render_paths_carry_the_plan_mode_list(tmp_path):
    manager, project_dir = _create_project(tmp_path)
    _assert_plan_mode_list_populated(_hook_config(project_dir))
    _assert_plan_mode_list_populated(_regenerate(manager, project_dir))


def test_build_path_context_carries_the_plan_mode_list(tmp_path):
    """create_project's own context derives the plan-mode list as the regen path does."""
    from osprey.registry.mcp import plan_mode_denied_tools

    manager, project_dir = _create_project(tmp_path)
    built = _hook_config(project_dir)
    config = yaml.safe_load((project_dir / "config.yml").read_text())
    regen_ctx = claude_code.build_claude_code_context(
        manager.template_root, manager.jinja_env, project_dir, config
    )

    assert regen_ctx["plan_mode_denied_tools"] == plan_mode_denied_tools(
        regen_ctx["servers"], regen_ctx.get("control_system_write_tools") or []
    )
    assert set(built["plan_mode_denied_tools"]) <= set(regen_ctx["plan_mode_denied_tools"])
    assert built["plan_mode_denied_tools"], "default render should deny channel_write"


def test_absent_plan_mode_key_renders_an_empty_list():
    manager = TemplateManager()
    rendered = _render_direct(
        manager,
        {
            "servers": [{"name": "controls", "enabled": True, "hooks_pre": []}],
            "control_system_write_tools": [],
        },
    )

    config = json.loads(rendered)
    assert config["plan_mode_denied_tools"] == []
    assert set(config) == _EXPECTED_KEYS
