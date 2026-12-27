"""Every framework MCP tool must be classified by the registry.

The registry is where a tool is told apart from a write: ``permissions_allow``
and ``permissions_ask`` decide what the rendered ``settings.json`` auto-approves
and what it prompts for, and ``hooks_pre`` decides which gate runs first.
``agent_runner.write_tools`` derives the headless read-only block list from those
same lists, so a tool in none of them is a tool the headless path will happily
call — which is exactly how ``entry_publish`` shipped able to write through to a
facility logbook with no gate at all.

``framework_tool_names`` reads those declarations, and the test here holds it
equal to what the servers register, in both directions: a tool added to a
``tools/`` module and forgotten in the registry fails, and so does a name the
registry keeps after its tool is gone. Where the live names come from depends on
the server:

* a stdio server is walked by importing its tool modules, ``channel-finder``
  once per pipeline;
* a URL server's tools belong to a service the deployment runs, so the function
  that registers them is called instead (``_URL_SERVER_REGISTRARS``);
* a server derived from a sidecar panel is compared with the panel's own
  declaration, since the sidecar need not be installed here.

A server covered by none of the three fails the completeness test.
"""

import asyncio
import dataclasses
import importlib
import inspect

import pytest

from osprey.build.modes import VALID_CHANNEL_FINDER_MODES
from osprey.profiles.sidecar_panels import SIDECAR_PANELS, SidecarPanel
from osprey.registry.mcp import (
    _APPROVAL,
    _WRITES_CHECK,
    CHANNEL_FINDER_TOOLS_BY_PIPELINE,
    FRAMEWORK_SERVERS,
    HookRule,
    ServerDefinition,
    derive_panel_servers,
    framework_tool_names,
)
from tests.docs.test_mcp_server_inventory import _registrable_tools as _registered_tool_names

#: Servers this process can walk: the ones launched as ``python -m <module>``
#: with a module path that is fixed rather than templated per pipeline. A URL
#: server names no module at all — its tools are registered inside a service
#: the deployment runs and reached over HTTP — so there is nothing here to
#: import.
_WALKABLE = sorted(
    name for name, s in FRAMEWORK_SERVERS.items() if s.module and "{" not in s.module
)

#: The registration function behind each URL server, as ``(module, attribute)``.
#: Importing a URL server's own module registers nothing — the ``@mcp.tool()``
#: decorators run inside the service's factory — so the comparison is made
#: against the function that factory calls, on a throwaway FastMCP. A URL
#: server missing from here fails the completeness test below, so its tools
#: cannot go unchecked for want of an entry.
_URL_SERVER_REGISTRARS: dict[str, tuple[str, str]] = {
    "event_dispatcher": ("osprey.dispatch.mcp_tools", "register_tools"),
}


def _registrar_tool_names(module: str, attribute: str) -> set[str]:
    """Tool names *attribute* of *module* registers on a throwaway FastMCP.

    The tool closures never run, so the collaborators they capture only need to
    exist: every parameter past the FastMCP itself is passed as ``None``, since
    registration reads the tool signatures alone.
    """
    from fastmcp import FastMCP

    register = getattr(importlib.import_module(module), attribute)
    probe = FastMCP(f"{attribute}-classification-probe")
    collaborators = list(inspect.signature(register).parameters)[1:]
    register(probe, **dict.fromkeys(collaborators))

    tools = asyncio.run(probe.list_tools())
    return {getattr(tool, "name", tool) for tool in tools}


#: Servers derived from a sidecar panel. Their registrar is the panel.
_PANEL_DERIVED = sorted(name for name, s in FRAMEWORK_SERVERS.items() if s.panel_id is not None)


def _assert_classified_by_its_panel(server: ServerDefinition, panels: dict) -> None:
    """A panel-derived server classifies exactly the tools its panel declares.

    The panel is the registrar: ``mcp_allow`` and ``mcp_ask`` are the only
    statement of which tools the sidecar offers the agent, so the entry must
    carry them unchanged, name nothing else, and put a gate in front of each
    ask tool: the approval prompt, with the writes check ahead of it exactly
    for the tools the panel says write the machine.
    """
    panel = panels[server.panel_id]
    assert server.name == server.panel_id
    assert panel.agent_hop and panel.mcp_path, f"{server.name}: its panel opens no hop"
    assert server.url and not server.module

    assert server.permissions_allow == list(panel.mcp_allow)
    assert server.permissions_ask == list(panel.mcp_ask)
    assert not set(panel.mcp_allow) & set(panel.mcp_ask), f"{server.name}: a tool is in both lists"
    assert set(panel.mcp_writes) <= set(panel.mcp_ask), f"{server.name}: a write is not asked"
    assert server.fixed_allow == [] and server.fixed_ask == []

    assert [rule.matcher for rule in server.hooks_pre] == [
        f"mcp__{server.name}__{tool}" for tool in panel.mcp_ask
    ]
    for rule, tool in zip(server.hooks_pre, panel.mcp_ask, strict=True):
        expected = [_WRITES_CHECK, _APPROVAL] if tool in panel.mcp_writes else [_APPROVAL]
        assert rule.hooks == expected, (server.name, tool)


def _channel_finder_tool_names(pipeline: str) -> frozenset[str]:
    """Tool names the channel-finder server of *pipeline* registers."""
    module = FRAMEWORK_SERVERS["channel-finder"].module
    return _registered_tool_names(module.format(channel_finder_pipeline=pipeline))


def _live_tool_names(server_name: str) -> set[str]:
    """Every tool *server_name* registers, from the source that fits its kind."""
    server = FRAMEWORK_SERVERS[server_name]
    if server.panel_id is not None:
        # The panel declaration stands in for the live server, which needs the
        # sidecar installed: for ``canopy``,
        # tests/integrations/canopy/test_panel_server_tools.py holds the
        # declaration equal to the tools CANOPY registers.
        panel = SIDECAR_PANELS[server.panel_id]
        return {*panel.mcp_allow, *panel.mcp_ask}
    if server_name in _URL_SERVER_REGISTRARS:
        return _registrar_tool_names(*_URL_SERVER_REGISTRARS[server_name])
    if server_name == "channel-finder":
        return set().union(*map(_channel_finder_tool_names, VALID_CHANNEL_FINDER_MODES))
    return set(_registered_tool_names(server.module))


def test_every_framework_server_is_walkable_or_templated():
    """Every server is covered by the walk, a registrar or its panel, and by one only."""
    assert set(_WALKABLE) | set(_URL_SERVER_REGISTRARS) | set(_PANEL_DERIVED) | {
        "channel-finder"
    } == set(FRAMEWORK_SERVERS)
    assert not set(_PANEL_DERIVED) & (set(_WALKABLE) | set(_URL_SERVER_REGISTRARS))

    # …and each exception is out of the walk for its stated reason, not because
    # a module path went missing: a stdio server that lost its module would
    # otherwise drop out silently and take its tools' gates with it.
    assert "{" in FRAMEWORK_SERVERS["channel-finder"].module
    for server_name in _URL_SERVER_REGISTRARS:
        assert FRAMEWORK_SERVERS[server_name].url


@pytest.mark.parametrize("server_name", sorted(FRAMEWORK_SERVERS))
def test_the_registry_names_exactly_the_registered_tools(server_name):
    """Equality in both directions, for every framework server.

    A registered tool the registry does not name reaches a session with no
    permission entry and no gate; a name no server registers is a gate over
    nothing.
    """
    live = _live_tool_names(server_name)
    assert live, f"{server_name} registered no tools: there is nothing to compare"

    declared = framework_tool_names()[server_name]
    assert declared == live, (
        f"{server_name}: the registry and the server disagree.\n"
        f"  registered, not in the registry: {sorted(live - declared)}\n"
        f"  in the registry, not registered: {sorted(declared - live)}"
    )


@pytest.mark.parametrize("pipeline", VALID_CHANNEL_FINDER_MODES)
def test_each_channel_finder_pipeline_declares_its_own_tools(pipeline):
    """Per pipeline as well: a tool listed under the wrong one leaves the union intact."""
    declared = CHANNEL_FINDER_TOOLS_BY_PIPELINE.get(pipeline, [])
    assert set(declared) == _channel_finder_tool_names(pipeline)


def test_framework_tool_names_reads_every_declaration_and_no_pattern(monkeypatch):
    """Each place that names a tool counts; a pattern or another server's tool does not."""
    server = ServerDefinition(
        name="probe",
        module="m",
        permissions_allow=["allowed", "family_*"],
        permissions_ask=["asked"],
        fixed_allow=["mcp__probe__fixed_allowed"],
        fixed_ask=["mcp__probe__fixed_asked"],
        hooks_pre=[
            HookRule(matcher="mcp__probe__hooked"),
            HookRule(matcher="mcp__probe__.*"),
            HookRule(matcher="mcp__other__elsewhere"),
        ],
    )
    monkeypatch.setitem(FRAMEWORK_SERVERS, "probe", server)

    names = framework_tool_names()

    assert set(names) == set(FRAMEWORK_SERVERS)
    assert names["probe"] == {"allowed", "asked", "fixed_allowed", "fixed_asked", "hooked"}


def test_panel_id_is_a_field_only_derivation_sets():
    """``panel_id`` is what tells a panel-derived server from every other one.

    The coverage split above, the approval-table pin and the resolver's refusal
    to switch such a server on without its panel all read it, so it defaults to
    ``None`` and is set by the derivation alone.
    """
    (field,) = [f for f in dataclasses.fields(ServerDefinition) if f.name == "panel_id"]
    assert field.default is None
    assert ServerDefinition(name="x", module="m").panel_id is None

    assert {n for n, s in FRAMEWORK_SERVERS.items() if s.panel_id is not None} == set(
        derive_panel_servers(SIDECAR_PANELS)
    )
    for name in set(_WALKABLE) | set(_URL_SERVER_REGISTRARS) | {"channel-finder"}:
        assert FRAMEWORK_SERVERS[name].panel_id is None


def test_panel_derived_server_tools_are_classified_by_their_panel():
    # A loop, not a parametrization: a build with no opted-in panel has nothing
    # to check here, and that is a pass rather than a skip.
    for server_name in _PANEL_DERIVED:
        _assert_classified_by_its_panel(FRAMEWORK_SERVERS[server_name], SIDECAR_PANELS)


def _synthetic_panels() -> dict[str, SidecarPanel]:
    return {
        "screens": SidecarPanel(
            "Synthetic screens",
            "tests.synthetic:Sidecar",
            mcp_path="/mcp",
            agent_hop=True,
            mcp_allow=("list_screens",),
            mcp_ask=("push_screen", "delete_screen"),
            mcp_writes=("push_screen",),
        )
    }


def test_the_panel_check_accepts_a_derived_server():
    """The check itself, on a synthetic panel: the framework ships none that opts in."""
    panels = _synthetic_panels()

    _assert_classified_by_its_panel(derive_panel_servers(panels)["screens"], panels)


@pytest.mark.parametrize(
    "tamper",
    [
        lambda s: s.permissions_allow.append("push_screen_quietly"),
        lambda s: s.permissions_ask.clear(),
        lambda s: s.hooks_pre.clear(),
        lambda s: setattr(s.hooks_pre[0], "matcher", "mcp__screens__.*"),
        lambda s: setattr(s.hooks_pre[0], "hooks", []),
        lambda s: setattr(s.hooks_pre[0], "hooks", [_APPROVAL]),
        lambda s: setattr(s.hooks_pre[1], "hooks", [_WRITES_CHECK, _APPROVAL]),
        lambda s: s.fixed_allow.append("mcp__screens__push_screen"),
    ],
    ids=[
        "extra-allow",
        "ask-dropped",
        "gate-dropped",
        "gate-widened",
        "gate-emptied",
        "write-ungoverned",
        "ask-governed",
        "fixed-allow-added",
    ],
)
def test_the_panel_check_refuses_a_server_that_left_its_panel(tamper):
    panels = _synthetic_panels()
    server = derive_panel_servers(panels)["screens"]
    tamper(server)

    with pytest.raises(AssertionError):
        _assert_classified_by_its_panel(server, panels)


def test_ariel_gates_both_halves_of_a_logbook_write():
    """entry_create drafts the entry; entry_publish is what reaches the logbook.

    Gating only the draft prompts for the half that never leaves the deployment.
    Pinned by name as well as by the walk above: parity alone would stay green
    if both tools lost their gate together.
    """
    ariel = FRAMEWORK_SERVERS["ariel"]

    assert "entry_create" in ariel.permissions_ask
    assert "entry_publish" in ariel.permissions_ask

    gated = {rule.matcher for rule in ariel.hooks_pre}
    assert "mcp__ariel__entry_create" in gated
    assert "mcp__ariel__entry_publish" in gated


# ---------------------------------------------------------------------------
# A facility server's declared writes, through a real render
# ---------------------------------------------------------------------------

#: A facility server that declares two of its four tools as writes. The other
#: two are plain reads: allowed, not in ``permissions.ask``, no destructive
#: marker in the name, so nothing but the declaration decides their class.
_DECLARED_WRITES = ("set_value", "ramp_value")
_DECLARING_READS = ("get_value", "list_values")
_DECLARING_SERVER = {
    "plc": {
        "command": "node",
        "args": ["plc.js"],
        "writes": list(_DECLARED_WRITES),
        "permissions": {"allow": [*_DECLARING_READS, *_DECLARED_WRITES]},
    },
}


@pytest.fixture(scope="module")
def declaring_render(tmp_path_factory):
    """A demo project regenerated with :data:`_DECLARING_SERVER`.

    The regeneration is the render that ships, so its ``hook_config.json`` is
    what the writes-check hook and the audit middleware actually read.
    """
    import yaml

    from osprey.cli.build_profile import resolve_build_profile
    from osprey.cli.templates.manager import TemplateManager
    from osprey.utils.config_writer import config_update_fields
    from tests._preset_data import bundle_source_root

    tmp_path = tmp_path_factory.mktemp("declaring-render")
    manager = TemplateManager()
    profile, _ = resolve_build_profile(None, preset="demo")
    project = manager.create_project(
        project_name="declaring-render",
        output_dir=tmp_path,
        data_bundle="demo",
        repo_root=bundle_source_root(),
        context={"channel_finder_mode": "hierarchical"},
        force=True,
    )
    config_update_fields(project / "config.yml", profile.config)
    manager.generate_manifest(
        project,
        "declaring-render",
        "demo",
        {},
        artifacts=manager._effective_artifacts("demo", None),
    )
    config_file = project / "config.yml"
    config = yaml.safe_load(config_file.read_text())
    config.setdefault("claude_code", {})["servers"] = _DECLARING_SERVER
    config_file.write_text(yaml.dump(config))
    manager.regenerate_claude_code(project)
    return project


def _rendered_hook_config(project) -> dict:
    import json

    return json.loads((project / ".claude" / "hooks" / "hook_config.json").read_text())


def test_every_declared_tool_classifies_as_a_write_in_the_render(declaring_render):
    """Each declared tool is in the write set and the facility set, never mixed."""
    rendered = _rendered_hook_config(declaring_render)

    for tool in _DECLARED_WRITES:
        name = f"mcp__plc__{tool}"
        assert name in rendered["write_tools"], name
        assert name in rendered["facility_write_tools"], name
        assert name not in rendered["mixed_read_write_tools"], name


def test_a_declaring_servers_other_tools_are_not_writes_in_the_render(declaring_render):
    """No whole-server matcher, and no read tool, rides in with the declaration."""
    rendered = _rendered_hook_config(declaring_render)
    classified = {*rendered["write_tools"], *rendered["facility_write_tools"]}

    assert "mcp__plc__.*" not in classified
    for tool in _DECLARING_READS:
        assert f"mcp__plc__{tool}" not in classified, tool


def test_the_audit_clamp_of_the_render_is_exactly_the_declared_tools(declaring_render, monkeypatch):
    """The middleware's clamp, read from the same file, agrees with the render.

    The clamp is ``write_tools`` minus ``mixed_read_write_tools``; for the
    declaring server that must be the declared tools and nothing else, on the
    verified path the server is launched on.
    """
    from osprey.mcp_server import audit_middleware as am

    monkeypatch.setenv(am.CONFIG_ENV, str(declaring_render / "config.yml"))
    am.reset_audit_state()
    try:
        state = am._resolve_state()
        clamp, source, verified = am._clamp_for(state, "plc")
    finally:
        am.reset_audit_state()

    assert (source, verified) == (am.CLAMP_SOURCE_LOADED, True)
    plc_clamped = {name for name in clamp if name.startswith("mcp__plc__")}
    assert plc_clamped == {f"mcp__plc__{tool}" for tool in _DECLARED_WRITES}
    for tool in _DECLARING_READS:
        assert not am._is_clamped(clamp, f"mcp__plc__{tool}", tool, verified=True), tool
