"""Guards on the agent-facing vocabulary of the MCP servers.

The pipeline variants are interchangeable: the registry selects one by
config key, so a shared tool name across them *asserts* substitutability. It
used to lie — both the in-context and middle-layer variants registered
``query_channels``, one taking a natural-language question and the other an
executable SQL statement, so passing either argument to the other failed. The
names now state their contracts (``ask_channels`` / ``run_sql``).

These tests also pin **allowlist parity**, the failure mode a rename hits that
nothing reports: a tool renamed on the server but left under its old name in
``registry.mcp`` does not raise. The rendered permission list simply names a
tool that no longer exists, and the agent quietly loses the capability.

The tool descriptions and input-schema descriptions every MCP server offers an
agent, and the ARIEL search descriptors, are written for any control system.
They name no protocol (``PV``, ``EPICS``) and no demo address prefix (``SR:``).
The same guard reads what a build renders
for the agent: ``CLAUDE.md`` and the markdown under ``.claude/`` of every
render root of the demo preset. The words and the texts that still carry them
live in :mod:`tests._vocabulary`, with ``PENDING_REWORDING`` holding the texts
whose wording has not changed yet. The
rendered texts are masked per render root: the strings that root received from
the facility definition are the facility's words, not OSPREY's, and are not judged.
"""

import asyncio
import importlib
import importlib.util
import pkgutil
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

import pytest

from osprey.cli.templates.claude_code import EVERYONE_MARKER
from tests._vocabulary import (
    FACILITY_CONTEXT_KEYS,
    FACILITY_MASK,
    PENDING_REWORDING,
    PROTOCOL_WORDS,
    TextKey,
    facility_strings,
    mask_facility_text,
    render_root_facility_strings,
)

_VARIANTS = ("in_context", "middle_layer", "hierarchical", "graph")

#: Every package under ``osprey.mcp_server`` that defines a FastMCP server.
MCP_SERVERS: tuple[str, ...] = (
    "ariel",
    "bluesky",
    "channel_directory",
    "channel_finder_graph",
    "channel_finder_hierarchical",
    "channel_finder_in_context",
    "channel_finder_middle_layer",
    "control_system",
    "facility_knowledge",
    "graph",
    "health",
    "optimizer",
    "python_executor",
    "workspace",
)

#: The event dispatcher's tools, registered by ``osprey.dispatch.mcp_tools``.
DISPATCH = "dispatch"

#: Every application the presets ship; each one's tool server is a source of its own.
APPLICATIONS: tuple[str, ...] = ("lattice", "machine-state", "panel-builder")

SOURCES = MCP_SERVERS + (DISPATCH, "ariel_search") + APPLICATIONS

#: The source of a rendered file's text; its name is the path under the render root.
RENDERED = "rendered"


def _registered_tools(package: str) -> dict[str, Any]:
    """Registered tools of a FastMCP package, keyed by tool name.

    Serves any FastMCP package laid out as ``<package>.server``, with its tools
    in the server module or under ``<package>.tools``. Each tool module
    registers itself via ``@mcp.tool()`` at import time, so importing the
    modules is enough. ``create_server()`` is deliberately not used: it also
    initialises a live context.
    """
    server = importlib.import_module(f"{package}.server")
    if importlib.util.find_spec(f"{package}.tools") is not None:
        tools_pkg = importlib.import_module(f"{package}.tools")
        for module in pkgutil.walk_packages(tools_pkg.__path__, f"{package}.tools."):
            importlib.import_module(module.name)
    return {t.name: t for t in asyncio.run(server.mcp.list_tools())}


def _dispatch_tools() -> dict[str, Any]:
    """The event dispatcher's tools, registered on a fresh FastMCP that is never started."""
    from fastmcp import FastMCP

    from osprey.dispatch.mcp_tools import register_tools
    from osprey.dispatch.pool import DispatchPool
    from osprey.dispatch.registry import TriggerRegistry

    mcp = FastMCP(DISPATCH)
    register_tools(mcp, TriggerRegistry(), DispatchPool(max_concurrent=1, max_queue_depth=1), None)
    tools = {t.name: t for t in asyncio.run(mcp.list_tools())}
    assert tools, "no tools registered for the dispatcher; the fixture is not registering"
    return tools


def _application_modules() -> dict[str, str]:
    """The tool module of every shipped application, as its manifest names it."""
    from osprey.apps.loader import load
    from osprey.cli.build_profile_presets import _presets_dir

    return {manifest.name: manifest.tools.module for manifest in load(_presets_dir(), APPLICATIONS)}


@pytest.fixture(scope="module")
def server_tools() -> dict[str, dict[str, Any]]:
    """Registered tools per server the guard reads, keyed by source and then tool name."""
    registered: dict[str, dict[str, Any]] = {}
    for server in MCP_SERVERS:
        tools = _registered_tools(f"osprey.mcp_server.{server}")
        assert tools, f"no tools registered for {server}; the fixture is not registering"
        registered[server] = tools
    registered[DISPATCH] = _dispatch_tools()
    from osprey.mcp_server.startup import application_server

    for application, module in _application_modules().items():
        server = application_server(application)
        importlib.import_module(module).register(server)
        registered[application] = {t.name: t for t in asyncio.run(server.list_tools())}
    return registered


@pytest.fixture(scope="module")
def variant_tools(server_tools) -> dict[str, dict[str, Any]]:
    """Registered tools per pipeline variant, keyed by variant and then by tool name."""
    return {variant: server_tools[f"channel_finder_{variant}"] for variant in _VARIANTS}


def test_every_mcp_server_is_guarded():
    """A server the guard does not list would offer unread text.

    The event dispatcher is the one FastMCP server outside ``osprey.mcp_server``;
    the guard reads it as the ``dispatch`` source. A shipped application's tool
    module registers its tools on the server the SDK builds for it (in
    ``osprey.mcp_server.startup``); the guard reads it under the application's
    name. The project templates are scaffolds rendered into user projects, not
    servers OSPREY runs.
    """
    import osprey
    import osprey.mcp_server

    root = Path(osprey.mcp_server.__path__[0])
    assert sorted(path.parent.name for path in root.glob("*/server.py")) == list(MCP_SERVERS)

    package = Path(osprey.__path__[0])
    applications = package / "profiles" / "presets" / "apps"
    assert sorted(path.parent.name for path in applications.glob("*/app.yml")) == list(APPLICATIONS)
    tool_modules = [
        applications / application / Path(*module.split(".")).with_suffix(".py")
        for application, module in _application_modules().items()
    ]

    outside = sorted(
        path.relative_to(package).as_posix()
        for path in package.rglob("*.py")
        if not path.is_relative_to(root)
        and not path.is_relative_to(package / "templates")
        and "FastMCP(" in path.read_text(encoding="utf-8")
    )
    assert outside == ["dispatch/server.py"]
    assert DISPATCH in SOURCES

    # An application hands its register function to the SDK, whose one start-up path is
    # the framework's: a module that serves a server itself is refused here.
    for path in tool_modules:
        text = path.read_text(encoding="utf-8")
        assert "serve_tools(" in text
        for spelling in ("create_server", "run_mcp_server", ".run("):
            assert spelling not in text, f"{path.name} spells {spelling}"


def test_no_variant_still_registers_query_channels(variant_tools):
    """The one name that carried two incompatible contracts is gone."""
    offenders = {v: sorted(t) for v, t in variant_tools.items() if "query_channels" in t}
    assert offenders == {}, f"query_channels still registered: {offenders}"


def test_the_two_contracts_have_distinct_names(variant_tools):
    """A natural-language question and a SQL statement are not one tool."""
    assert "ask_channels" in variant_tools["in_context"], variant_tools["in_context"]
    assert "run_sql" in variant_tools["middle_layer"], variant_tools["middle_layer"]


@pytest.mark.parametrize("variant", _VARIANTS)
def test_registry_allowlist_names_only_tools_the_variant_registers(variant, variant_tools):
    """Allowlist parity, per pipeline variant.

    A stale name here renders an allow rule for a tool that does not exist, so
    the real tool falls through to a prompt or a denial. Nothing errors.
    """
    from osprey.registry.mcp import CHANNEL_FINDER_TOOLS_BY_PIPELINE

    listed = set(CHANNEL_FINDER_TOOLS_BY_PIPELINE[variant])
    stale = sorted(listed - set(variant_tools[variant]))
    assert stale == [], f"registry.mcp lists {variant} tools that are not registered: {stale}"


@pytest.fixture(scope="module")
def ariel_search_descriptors() -> dict[str, Any]:
    """ARIEL search tool descriptors, keyed by descriptor name."""
    search_pkg = importlib.import_module("osprey.services.ariel_search.search")
    descriptors: dict[str, Any] = {}
    for module_info in pkgutil.iter_modules(search_pkg.__path__):
        module = importlib.import_module(f"{search_pkg.__name__}.{module_info.name}")
        get_descriptor = getattr(module, "get_tool_descriptor", None)
        if callable(get_descriptor):
            descriptor = get_descriptor()
            descriptors[descriptor.name] = descriptor
    assert descriptors, (
        "no ARIEL search module exports get_tool_descriptor(); the walk is not finding them"
    )
    return descriptors


def _schema_descriptions(node: Any, pointer: str) -> Iterator[tuple[str, str]]:
    """Every ``description`` string in a JSON schema, with its pointer.

    A key named ``description`` whose value is not a string (a parameter called
    ``description``) is recursed into, not read.
    """
    if isinstance(node, dict):
        for key, value in node.items():
            if key == "description" and isinstance(value, str):
                yield f"{pointer}/description", value
            else:
                yield from _schema_descriptions(value, f"{pointer}/{key}")
    elif isinstance(node, list):
        for index, value in enumerate(node):
            yield from _schema_descriptions(value, f"{pointer}/{index}")


@pytest.fixture(scope="module")
def agent_facing_texts(server_tools, ariel_search_descriptors) -> dict[TextKey, str]:
    """Every text an agent reads before calling a tool, keyed (source, tool, field)."""
    texts: dict[TextKey, str] = {}
    for server, tools in server_tools.items():
        for name, tool in tools.items():
            texts[(server, name, "description")] = tool.description or ""
            for pointer, text in _schema_descriptions(tool.parameters, "inputSchema"):
                texts[(server, name, pointer)] = text
    for name, descriptor in ariel_search_descriptors.items():
        texts[("ariel_search", name, "description")] = descriptor.description
        schema = descriptor.args_schema.model_json_schema()
        for pointer, text in _schema_descriptions(schema, "args_schema"):
            texts[("ariel_search", name, pointer)] = text
    return texts


@pytest.fixture(scope="module")
def rendered_texts(built_demo) -> dict[TextKey, str]:
    """The markdown each render root hands the agent, keyed by its path under the root.

    Each text is masked with the facility strings of its own render root. A path
    rendered differently across roots carries every distinct rendering. A
    helper's text is its own, before :data:`EVERYONE_MARKER`: what follows is
    the text every reader is given, which ``CLAUDE.md`` carries too.
    """
    renderings: dict[str, set[str]] = {}
    build_dir = built_demo.build_dir
    for claude_dir in sorted(build_dir.rglob(".claude")):
        root = claude_dir.parent
        strings = render_root_facility_strings(root)
        for path in (root / "CLAUDE.md", *claude_dir.rglob("*.md")):
            if path.is_file():
                text = path.read_text(encoding="utf-8")
                if path.parent == claude_dir / "agents":
                    text = text.split(EVERYONE_MARKER, 1)[0]
                renderings.setdefault(path.relative_to(root).as_posix(), set()).add(
                    mask_facility_text(text, strings)
                )
    assert "CLAUDE.md" in renderings, f"no rendered CLAUDE.md under {build_dir}"
    return {
        (RENDERED, name, "text"): "\n".join(sorted(texts))
        for name, texts in sorted(renderings.items())
    }


def _listed(pending: frozenset[TextKey], *, rendered: bool) -> frozenset[TextKey]:
    """The entries for rendered files, or the entries for tool texts."""
    return frozenset(key for key in pending if (key[0] == RENDERED) is rendered)


def protocol_offenders(
    texts: Mapping[TextKey, str], pending: frozenset[TextKey] = PENDING_REWORDING
) -> dict[TextKey, list[str]]:
    """The protocol words each text names, for the texts no entry excuses."""
    return {
        key: words
        for key, text in texts.items()
        if key not in pending and (words := PROTOCOL_WORDS.findall(text))
    }


def stale_rewording_entries(
    texts: Mapping[TextKey, str], pending: frozenset[TextKey] = PENDING_REWORDING
) -> list[TextKey]:
    """The entries whose text no longer names a protocol word."""
    return sorted(key for key in pending if not PROTOCOL_WORDS.search(texts.get(key, "")))


@pytest.mark.parametrize("source", SOURCES)
def test_agent_facing_text_names_no_protocol_word(source, agent_facing_texts):
    """The text an agent reads before calling a tool names no protocol word or demo address."""
    texts = {key: text for key, text in agent_facing_texts.items() if key[0] == source}
    assert texts, f"no text read for {source}; the guard is not reading it"
    offenders = protocol_offenders(texts)
    assert offenders == {}, (
        f"{offenders} name a protocol word or demo address; "
        "the text an agent reads should call it a channel or channel address"
    )


def test_pending_rewording_entries_still_name_a_protocol_word(agent_facing_texts):
    """Every baseline entry still excuses a real hit."""
    stale = stale_rewording_entries(agent_facing_texts, _listed(PENDING_REWORDING, rendered=False))
    assert stale == [], (
        f"{stale} no longer name a protocol word; delete them from PENDING_REWORDING"
    )


@pytest.mark.slow
def test_rendered_text_names_no_protocol_word(rendered_texts):
    """The markdown a build renders for the agent names no protocol word or demo address."""
    assert protocol_offenders(rendered_texts) == {}


@pytest.mark.slow
def test_pending_rewording_entries_still_name_a_protocol_word_when_rendered(rendered_texts):
    stale = stale_rewording_entries(rendered_texts, _listed(PENDING_REWORDING, rendered=True))
    assert stale == [], (
        f"{stale} no longer name a protocol word; delete them from PENDING_REWORDING"
    )


def test_facility_string_is_masked_and_osprey_prose_is_not():
    masked = mask_facility_text('| "SR:BPM1" | machine |\nread the PV', {"SR:BPM1"})
    assert masked == f'| "{FACILITY_MASK}" | machine |\nread the PV'
    assert protocol_offenders({("rendered", "CLAUDE.md", "text"): masked}, frozenset()) == {
        ("rendered", "CLAUDE.md", "text"): ["PV"]
    }


def test_a_bare_guarded_facility_string_is_masked():
    assert mask_facility_text("read the PV", {"PV"}) == f"read the {FACILITY_MASK}"


def test_masks_match_whole_words_only():
    assert mask_facility_text("read the PVs", {"PV"}) == "read the PVs"


def test_osprey_vocabulary_is_never_a_facility_string():
    from osprey_facility.validate import vocabulary

    aliases = [alias for row in vocabulary()["classes"] for alias in row.get("aliases", [])]
    assert aliases, "the vocabulary table lists no alias; the guard is not reading it"
    assert facility_strings({"aliases": aliases}).isdisjoint(aliases)


def test_facility_context_keys_are_what_the_build_hands_templates(tmp_path):
    from osprey.cli.templates.claude_code import config_derived_context

    assert set(FACILITY_CONTEXT_KEYS) <= config_derived_context({}, tmp_path).keys()


def test_protocol_word_in_an_unlisted_text_is_refused():
    key = ("server", "tool", "description")
    assert protocol_offenders({key: "read the PV"}, frozenset()) == {key: ["PV"]}
    assert protocol_offenders({key: "read the PV"}, frozenset({key})) == {}
    assert stale_rewording_entries({key: "read the channel"}, frozenset({key})) == [key]


@pytest.mark.parametrize("sample", ["the PV for X", "PVs", "EPICS gateway", "SR:C01-MG{PS:QF}"])
def test_protocol_words_pattern_matches(sample):
    assert PROTOCOL_WORDS.search(sample)


@pytest.mark.parametrize("sample", ["SR", "Storage Ring", "PVT", "UPV", "epics", "channel address"])
def test_protocol_words_pattern_ignores(sample):
    assert not PROTOCOL_WORDS.search(sample)
