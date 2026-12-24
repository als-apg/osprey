"""Agentic e2e acceptance gate for the **graph channel-finder paradigm**.

Sibling to :mod:`tests.e2e.test_graph_mcp_smoke`, and deliberately the other
half of the same story. That module proves the ``graph`` server — reached
through the **facility-knowledge-graph subagent** — answers a structural
question about the machine. This one proves the **fourth
channel-finder paradigm**: a deployment built with
``channel_finder_mode: graph`` answers an ordinary "which channel do I write
to?" question through the **channel-finder subagent**, whose vocabulary is the
read-only graph toolset shipped under the ``channel-finder`` server name.

Three claims, in the order the chain makes them:

1. **The render selects the paradigm's server.** ``osprey init --set
   channel_finder_mode=graph`` followed by ``osprey build`` puts
   ``-m osprey.mcp_server.channel_finder_graph`` in the render's ``.mcp.json``
   under the ``channel-finder`` key, and arms the rendered subagent with
   exactly the paradigm's vocabulary as the registry spells it (plus
   ``submit_response``) — and with no ``mcp__graph__`` entry, because the
   subagent reaches the store through its own server name.
   ``tests/cli/test_channel_finder_graph_tools.py`` pins the same shape off
   ``create_project``; this module pins it off the render ``osprey build``
   actually produces, which is a second code path (``regenerate_claude_code``).
2. **That server talks to a real store.** A throwaway Neo4j 5.26 +
   neosemantics container, seeded with the shipped demo-machine corpus the way
   ``osprey up`` seeds it — the container, plugin and seeding recipe
   are imported wholesale from the sibling module rather than restated, so the
   two lanes cannot drift on how a graph store is stood up.
3. **The agent uses it, unprompted, through the subagent.** One operator-style
   question naming no tool, no server and no query language. The floor is
   deterministic: a call to one of the paradigm's two retrieval tools —
   ``mcp__channel-finder__read_cypher`` or
   ``mcp__channel-finder__search_channels`` — that originated in a sub-agent
   context, at least one real ``fullPv`` from the corpus in what that call
   returned *and* in the agent's prose, and no fabricated address — graded by
   :func:`tests.e2e.test_graph_mcp_smoke.fabricated_addresses`, the same
   helper, so the two lanes share one definition of "invented". Either tool
   satisfies the floor, and deliberately so: the rendered subagent is told to
   try the search index first for keyword-shaped questions and to fall through
   to Cypher for structural ones, and which of the two an address question
   looks like is the model's judgement, not this gate's. Both read the same
   seeded corpus, so an answer built from either is an answer built from the
   store.

There is no LLM judge here. The sibling needs one because "where does this sit
along the ring" is prose that only a reader can grade; a channel-address answer
is checkable against the corpus by string equality, and a cheaper gate that
proves the same thing is the better gate.

**Why the deployment has one door onto the store.** ``demo`` ships two: the
standalone ``graph`` server, read by the facility-knowledge-graph helper, and
the ``channel-finder`` one. Left as shipped, which helper the model sends an
address question to is its own judgement, and a run that answered perfectly
through ``mcp__graph__read_cypher`` would prove nothing about the paradigm. So
this deployment is built with that helper switched off
(``claude_code.agents.facility-knowledge-graph.enabled: false``): the build
renders neither the helper nor the instruction that routes to it. The run also
passes ``disallowed_tools=["mcp__graph"]``, the CLI's server-level deny form,
so the main agent cannot query the standalone server itself. The only route to
the store is the one under test.

Denying the server alone is not enough. The helper stays advertised with no
tool that works, and a model that picks it for "the first dipole in the ring"
reports, correctly, that the lookup failed: a Sonnet run did exactly that.

Budget: ``max_turns=14``, ``max_budget_usd=1.5`` — the same envelope as the
sibling, because it is the same shape of work: the subagent will usually read
``example_queries`` or ``get_schema`` before it writes Cypher.

The render half needs neither Docker nor a credential and is the task's
validation gate::

    pytest tests/e2e/test_graph_paradigm_smoke.py -k render

which is why this module, like its sibling, carries **no** module-level
``pytestmark``: a blanket ``requires_als_apg`` would skip a half that has
nothing to do with a model. The live test carries its own gating decorators.

"""

from __future__ import annotations

import json
import logging
import re
import shutil
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import yaml

from osprey.agent_runner import ToolTrace, expected_mcp_servers
from osprey.registry.mcp import CHANNEL_FINDER_TOOLS_BY_PIPELINE
from tests.e2e._facility_select import ProbeDevice
from tests.e2e.sdk_helpers import (
    HAS_SDK,
    e2e_budget_scale,
    init_project,
    is_claude_code_available,
    render_dir,
    run_sdk_query,
)

# The container, its plugins, the seeding verb and the fabrication floor all
# come from the sibling module. Importing the two fixtures by name is what
# registers them for this module (pytest resolves fixtures through the test
# module's namespace); ``noqa: F401`` because nothing here references them
# directly.
from tests.e2e.test_graph_mcp_smoke import (  # noqa: F401 — fixture registration
    _RECORDED_DEVICE,
    _point_project_at_the_store,
    _seed_demo_corpus,
    fabricated_addresses,
    graph_smoke_plugin_dir,
    graph_store_port,
    probe_device_of,
    strip_emphasis,
)

logger = logging.getLogger(__name__)

#: The paradigm under test, spelled once.
GRAPH_MODE = "graph"
#: The helper that reads the same store through the standalone ``graph``
#: server. This deployment runs without it; see the module docstring.
GRAPH_HELPER = "facility-knowledge-graph"

#: What the subagent's ``tools:`` frontmatter must carry, qualified. Derived
#: from the registry so this module cannot drift from the vocabulary the render
#: reads; ``tests/cli/test_channel_finder_graph_tools.py`` holds the literal
#: spelling of each name, so a registry edit still has to be made deliberately
#: in two places.
_SUBMIT_RESPONSE = "mcp__osprey_workspace__submit_response"
_PARADIGM_AGENT_TOOLS = [
    f"mcp__channel-finder__{tool}" for tool in CHANNEL_FINDER_TOOLS_BY_PIPELINE[GRAPH_MODE]
]


def _expected_agent_tools(render: Path) -> list[str]:
    """The paradigm's tools, the ``channel-directory`` tools the render's config
    serves to the same subagent, then ``submit_response`` — in the order the
    agent template writes them, so the comparison is exact.

    The channel-directory server is part of the channel-finder login whenever the
    config has a ``channel_directory`` section (the ``demo`` template has one);
    ``_channel_directory_tools`` is the render's own answer to which of its tools
    that section enables, so a tool withheld by the config is withheld here too.
    """
    from osprey.cli.templates.claude_code import (
        _channel_directory_context,
        _channel_directory_tools,
    )

    config = yaml.safe_load((render / "config.yml").read_text(encoding="utf-8")) or {}
    directory = [
        f"mcp__channel-directory__{tool}"
        for tool in _channel_directory_tools(_channel_directory_context(config))
    ]
    return [*_PARADIGM_AGENT_TOOLS, *directory, _SUBMIT_RESPONSE]


_FRONTMATTER_RE = re.compile(r"^---\n(.*?)\n---", re.DOTALL)

#: The tool whose answer is a JSON envelope this module can read structurally.
_SEARCH_CHANNELS = "mcp__channel-finder__search_channels"

#: The paradigm's retrieval tools — the two that can *answer* an address
#: question rather than describe the store. ``read_cypher`` traverses the graph;
#: ``search_channels`` scans the flat index the build derives from the same
#: corpus. Floor 2 accepts either, because the subagent chooses between them on
#: the shape of the question and an address lookup sits on the boundary. The
#: other three tools in the vocabulary — ``capabilities``, ``example_queries``
#: and ``get_schema`` — describe the store and are not retrieval.
_RETRIEVAL_TOOLS = frozenset({"mcp__channel-finder__read_cypher", _SEARCH_CHANNELS})


# ---------------------------------------------------------------------------
# The deployment
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def graph_paradigm_repo(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Path]:
    """A built ``demo`` repo in graph channel-finder mode.

    No container and no credential: this is the render alone, which is all the
    ``-k render`` half needs. The live test layers the store on top through
    :func:`seeded_graph_paradigm_project` rather than building a second time —
    ``osprey init`` + ``osprey build`` is the expensive step in this module and
    doing it once keeps the live lane's wall time honest.
    """
    tmp = tmp_path_factory.mktemp("graph-paradigm")
    try:
        yield init_project(
            tmp,
            "graph_paradigm",
            template="demo",
            provider="als-apg",
            channel_finder_mode=GRAPH_MODE,
            without_agents=(GRAPH_HELPER,),
        )
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _agent_frontmatter_tools(render: Path) -> list[str]:
    """The rendered channel-finder subagent's ``tools:`` CSV, split."""
    md = render / ".claude" / "agents" / "channel-finder.md"
    assert md.is_file(), f"the build rendered no channel-finder subagent at {md}"
    match = _FRONTMATTER_RE.match(md.read_text(encoding="utf-8"))
    assert match, f"no YAML frontmatter in {md}"
    frontmatter = yaml.safe_load(match.group(1))
    assert isinstance(frontmatter, dict), f"frontmatter is not a mapping in {md}"
    return [entry.strip() for entry in str(frontmatter["tools"]).split(",") if entry.strip()]


@pytest.fixture(scope="module")
def seeded_graph_paradigm_project(
    graph_paradigm_repo: Path,
    # Requesting an imported fixture by name reads to ruff as a redefinition of
    # the import above; pytest resolves it as the fixture, which is the point.
    graph_store_port: int,  # noqa: F811
) -> Iterator[Path]:
    """The graph-mode deployment, repointed at the throwaway store and seeded.

    Module-scoped: the build and the seed are the slow part, and nothing in
    this module writes to the graph.

    ``GRAPHDB_PASSWORD`` is pinned in this process's environment as well as in
    the project's ``.env`` for the reason the sibling module spells out at
    length: ``load_dotenv_from_project`` loads with ``override=False``, so a
    developer's already-exported password for some *other* store would outrank
    the ``.env`` and the lane would fail as "every graph call errored".
    """
    from tests.e2e.test_graph_mcp_smoke import GRAPHDB_TEST_PASSWORD

    monkeypatch = pytest.MonkeyPatch()
    try:
        monkeypatch.setenv("GRAPHDB_PASSWORD", GRAPHDB_TEST_PASSWORD)
        _point_project_at_the_store(graph_paradigm_repo, graph_store_port)
        logger.info("graph seeded: marker %s", _seed_demo_corpus(graph_paradigm_repo))
        yield graph_paradigm_repo
    finally:
        monkeypatch.undo()


# ---------------------------------------------------------------------------
# The render half — no Docker, no credential, no agent
# ---------------------------------------------------------------------------


@pytest.mark.slow
@pytest.mark.harness_benchmark
def test_render_offers_no_helper_for_the_shut_graph_server(graph_paradigm_repo: Path) -> None:
    """The helper whose server the live run denies is not in the deployment.

    A helper left advertised with no tool that works is a route the model may
    take and cannot finish. No helper definition and no rule names it. (The
    ``diagnose`` skill does, in its advice on reading a failed graph call; that
    sends no question anywhere.)
    """
    claude = render_dir(graph_paradigm_repo) / ".claude"
    assert (claude / "agents" / "channel-finder.md").is_file()
    assert not (claude / "agents" / f"{GRAPH_HELPER}.md").exists()
    named = [
        str(path.relative_to(claude))
        for part in ("agents", "rules")
        for path in sorted((claude / part).rglob("*.md"))
        if GRAPH_HELPER in path.read_text(encoding="utf-8")
    ]
    assert not named, f"the render still routes to {GRAPH_HELPER}: {named}"


@pytest.mark.slow
@pytest.mark.harness_benchmark
def test_render_targets_the_graph_channel_finder_server(graph_paradigm_repo: Path) -> None:
    """``.mcp.json`` runs the graph paradigm under the ``channel-finder`` name.

    The server *name* is the load-bearing half. Every consumer that selects a
    paradigm by config key — the registry's permission fill, the subagent's
    tool allowlist, the benchmark harness's ``mcp__channel-finder__*`` filter —
    reaches this paradigm unchanged precisely because it does not get a name of
    its own. A graph paradigm shipped as a server called ``graph`` would be
    filtered out of all three.
    """
    render = render_dir(graph_paradigm_repo)
    servers = json.loads((render / ".mcp.json").read_text(encoding="utf-8"))["mcpServers"]

    assert "channel-finder" in servers, (
        f"the graph-mode build rendered no 'channel-finder' MCP server — "
        f".mcp.json declares {sorted(servers)}"
    )
    assert servers["channel-finder"]["args"] == [
        "-m",
        "osprey.mcp_server.channel_finder_graph",
    ], (
        "the channel-finder server does not run the graph paradigm's module; "
        f"args are {servers['channel-finder']['args']}"
    )
    for var in ("OSPREY_CONFIG", "CONFIG_FILE"):
        assert servers["channel-finder"]["env"][var].endswith("/config.yml"), (
            f"the channel-finder server has no usable {var}; it resolves the graph "
            "connection from the config file at runtime and would not find the store"
        )

    # The readiness barrier the live test relies on reads the same file.
    assert "channel-finder" in expected_mcp_servers(render)


@pytest.mark.slow
@pytest.mark.harness_benchmark
def test_render_arms_the_subagent_with_the_paradigm_vocabulary(
    graph_paradigm_repo: Path,
) -> None:
    """Exactly the paradigm's tools, the directory tools its config serves, and
    nothing from the standalone server.

    ``mcp__graph__*`` belongs to the facility-knowledge-graph subagent. Its
    appearance here would mean the channel-finder subagent had a second,
    unmanaged route to the store, and the delegation assertion in the live test
    below would stop being a claim about the paradigm.
    """
    render = render_dir(graph_paradigm_repo)

    assert _agent_frontmatter_tools(render) == _expected_agent_tools(render)

    granted = json.loads((render / ".claude" / "settings.json").read_text(encoding="utf-8"))[
        "permissions"
    ]["allow"]
    for tool in CHANNEL_FINDER_TOOLS_BY_PIPELINE[GRAPH_MODE]:
        assert f"mcp__channel-finder__{tool}" in granted, (
            f"the render granted no permission for mcp__channel-finder__{tool}; the "
            "subagent would be denied a tool its own frontmatter names"
        )


# ---------------------------------------------------------------------------
# The live half
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def probe_device(graph_paradigm_repo: Path) -> ProbeDevice:
    """The device the operator asks about, chosen by the sibling's rule from this build."""
    return probe_device_of(graph_paradigm_repo)


def operator_prompt(device: ProbeDevice) -> str:
    """The operator's question about ``device``, named in words.

    Operator-style and naming nothing the model could pattern-match onto a
    tool: no server, no ``mcp__`` prefix, no Cypher keyword, no mention of a
    graph, and no channel address. It asks the one thing a channel finder is
    *for* — the address behind a piece of hardware described in words — about
    the device whose complete binding set the facility file states, so both the
    "named a real address" floor and the fabrication floor can grade it.
    """
    return (
        f"I need to trim the current on the first {device.class_label} in the "
        f"{device.top_place_name}. Which channel do I write the new setpoint to, and "
        "what can I read back on that same device afterwards to confirm it took?"
    )


def _real_addresses_named(text: str, device: ProbeDevice) -> list[str]:
    """``device``'s genuine channel addresses that *text* names.

    Markdown emphasis is stripped with the sibling module's own rule before the
    match, so a bolded rendering of a token counts as the address it renders —
    the same normalisation
    :func:`~tests.e2e.test_graph_mcp_smoke.fabricated_addresses` applies before
    it looks for inventions.
    """
    plain = strip_emphasis(text, device)
    return sorted(pv for pv in device.bindings if pv in plain)


def _unwrapped_json_object(text: str) -> dict[str, Any] | None:
    """One tool result as a JSON object, out of however much transport wraps it.

    ``None`` when the text is not JSON, or carries something other than an
    object once the wrapping is off — both of which read as "this call
    returned no addresses" rather than raising.

    The loop consumes exactly one step per pass — parse a string, peel one
    envelope, or return the object — so a bare body costs 2 and the live
    single-envelope shape costs 4. Eight therefore tolerates three nested
    envelopes; below four it would silently revert to reading the envelope
    instead of the body.
    """
    body: Any = text
    for _ in range(8):
        if isinstance(body, str):
            try:
                body = json.loads(body)
            except (TypeError, ValueError):
                return None
            continue
        if not isinstance(body, dict):
            return None
        if set(body) == {"result"}:  # FastMCP str-return transport envelope
            body = body["result"]
            continue
        return body
    return None


def _addresses_returned_by(call: Any, device: ProbeDevice) -> list[str]:
    """``device``'s genuine addresses in what one retrieval call returned.

    The two retrieval tools answer in two shapes, so this reads each on its own
    terms. ``search_channels`` returns a documented envelope, so its rows are
    read structurally: an address counts only when it is a row's ``fullPv``, not
    when the same string is echoed in a facet, a suggestion or an error message.
    ``read_cypher`` returns whatever the subagent's ``RETURN`` clause happened to
    name, so there is no key to read and the whole result text is scanned
    instead — the same rule floor 3 applies to the agent's prose.

    The envelope has to come off first. FastMCP surfaces a ``str``-returning
    tool as structured content under a single ``result`` key, so what a real
    run records is ``{"result": "<the tool's JSON>"}`` — the documented
    envelope one layer down, inside a re-encoded string. A direct call yields
    the bare body instead. Reading ``rows`` off the outer object finds nothing
    on every real run while hand-written bodies stay green, which is the same
    trap ``_add_body`` in ``test_plan_stack_agentic.py`` is written against;
    see its docstring for the fuller account. Peeling is bounded and happens
    only when ``result`` is the sole key, so a body carrying its own ``result``
    field is never mistaken for transport.

    Deliberately defensive: a result that is not JSON, or JSON without the keys
    this expects, yields no addresses rather than raising. A malformed answer
    then fails floor 2's own assertion, which prints the tool name and the
    offending text — considerably more use than a traceback out of
    :func:`json.loads`.

    Args:
        call: One ``ToolTrace`` whose ``name`` is in :data:`_RETRIEVAL_TOOLS`.
        device: The device whose bindings are the answer key.

    Returns:
        The corpus addresses the call returned, sorted and deduplicated.
    """
    text = call.result or ""
    if call.name != _SEARCH_CHANNELS:
        return _real_addresses_named(text, device)

    payload = _unwrapped_json_object(text)
    if payload is None:
        return []
    rows = payload.get("rows")
    if not isinstance(rows, list):
        return []
    return sorted(
        {
            row["fullPv"]
            for row in rows
            if isinstance(row, dict) and row.get("fullPv") in device.bindings
        }
    )


#: One ``search_channels`` answer in the shape a real run records, reduced from
#: the transcript of a CI run of the test below. The envelope, the escaping and
#: the first row are as captured; the remaining rows and the row's ``signals``
#: list are dropped, because the assertion that printed it truncates at 400
#: characters and the tail was never recorded. What matters here is the
#: wrapping, and that is complete.
#:
#: Read the pin against this rather than a hand-written body: a body written
#: from the same assumption as the reader agrees with the reader whatever that
#: assumption was, and the assumption is the thing that was wrong.
_LIVE_ENVELOPED_SEARCH_RESULT = (
    r'{"result":"{\"total\": 216, \"devices\": 36, \"page\": 1, \"pages\": 5, '
    r"\"rows\": [{\"fullPv\": \"SR:MAG:DIPOLE:01:CURRENT:GOLDEN\", "
    r"\"description\": \"Storage ring dipole bending magnet 01 current golden "
    r"setpoint\", \"device\": \"DIPOLE01\", \"section\": \"SR\", \"system\": "
    r'\"MAG\", \"direction\": \"R\", \"signals\": []}]}"}'
)


@pytest.mark.harness_benchmark
def test_floor_two_reads_the_transport_envelope_a_live_run_produces() -> None:
    """Floor 2 must read the shape the SDK records, not the shape the tool returns.

    These differ by one layer, and the difference is invisible offline: FastMCP
    re-encodes a ``str``-returning tool's answer under a single ``result`` key,
    so a reader that takes ``rows`` off the outer object finds nothing on every
    real run while hand-written bodies keep passing. That is not hypothetical
    here — it is what this floor did, and the failure it produced accused the
    store of being unreachable and the index of being stale while the addresses
    sat in the payload it had just been handed.

    The bare form is pinned beside it because a direct, non-MCP call still
    produces one, and a reader that only understands the envelope would break
    the other direction.
    """
    enveloped = ToolTrace(
        name=_SEARCH_CHANNELS, input={"query": "dipole"}, result=_LIVE_ENVELOPED_SEARCH_RESULT
    )
    assert _addresses_returned_by(enveloped, _RECORDED_DEVICE) == [
        "SR:MAG:DIPOLE:01:CURRENT:GOLDEN"
    ]

    outer = json.loads(_LIVE_ENVELOPED_SEARCH_RESULT)
    assert set(outer) == {"result"}, "the FastMCP envelope carries exactly one key"
    body = json.loads(outer["result"])
    assert {"total", "devices", "page", "pages", "rows"} <= set(body), (
        "the tool's documented envelope — see search_channels' own docstring"
    )

    bare = ToolTrace(name=_SEARCH_CHANNELS, input={"query": "dipole"}, result=json.dumps(body))
    assert _addresses_returned_by(bare, _RECORDED_DEVICE) == ["SR:MAG:DIPOLE:01:CURRENT:GOLDEN"]

    facet_echo = ToolTrace(
        name=_SEARCH_CHANNELS,
        input={"query": "dipole"},
        result=json.dumps({"total": 0, "rows": [], "suggestions": [_RECORDED_DEVICE.setpoint]}),
    )
    assert _addresses_returned_by(facet_echo, _RECORDED_DEVICE) == [], (
        "an address echoed outside a row's fullPv is not an address the call returned"
    )


def _all_assistant_text(result: Any) -> str:
    """Every assistant text block of the run, joined — not just the last one.

    Same reasoning as the sibling module: the agent narrates as it delegates, so
    grading the whole of its prose makes the fabrication floor stricter than a
    final-message-only read.
    """
    return "\n".join(result.text_blocks).strip()


def _print_run(result: Any, prose: str, prompt: str) -> None:
    print("\n--- Graph channel-finder paradigm smoke ---")
    print(f"  prompt: {prompt}")
    print(f"  mcp servers: {[(s.get('name'), s.get('status')) for s in result.mcp_servers]}")
    print(f"  tools called: {result.tool_names}")
    print(f"  num_turns: {result.num_turns}")
    print(f"  tokens: {result.input_tokens} in / {result.output_tokens} out")
    print(f"  cost: ${result.cost_usd:.4f}" if result.cost_usd else "  cost: N/A")
    print("  --- agent prose (all assistant text blocks) ---")
    print("\n".join("    " + line for line in prose.splitlines()))
    print("  --- end prose ---\n")


@pytest.mark.slow
@pytest.mark.agentic(
    tier=1,
    title="Find the channel to write",
    asks="Which channel do I write to trim this magnet, and what do I read back to confirm it?",
    passes_if=(
        "the answer names the device's real setpoint and another of its real channels "
        "to read back; no address invented"
    ),
)
@pytest.mark.requires_als_apg
@pytest.mark.skipif(not HAS_SDK, reason="claude_agent_sdk not installed")
@pytest.mark.skipif(not is_claude_code_available(), reason="claude CLI not available")
@pytest.mark.asyncio
async def test_channel_finder_graph_paradigm_answers_an_address_question(
    seeded_graph_paradigm_project: Path,
    probe_device: ProbeDevice,
) -> None:
    """An operator asks for a channel; the graph paradigm answers with a real one.

    The whole deterministic floor, in order: the readiness barrier saw
    ``channel-finder`` connect, the agent delegated rather than answering from
    training data, the subagent reached the corpus through one of its retrieval
    tools, that call returned a real address, the prose named the device's setpoint and
    another of its real channels to read back, and nothing anywhere in the run invented a channel this device does not have.
    """
    render = render_dir(seeded_graph_paradigm_project)
    assert "channel-finder" in expected_mcp_servers(render), (
        "the readiness barrier would not wait for the channel-finder server — "
        f".mcp.json declares {sorted(expected_mcp_servers(render))}"
    )

    prompt = operator_prompt(probe_device)
    result = await run_sdk_query(
        seeded_graph_paradigm_project,
        prompt,
        max_turns=14,
        max_budget_usd=1.5,
        # The standalone server onto the same store, shut for the main agent;
        # its helper is not in this deployment at all. See the module
        # docstring. ``mcp__graph`` (no trailing ``__*``) is the CLI's
        # server-level deny form.
        disallowed_tools=["mcp__graph"],
    )
    prose = _all_assistant_text(result)
    _print_run(result, prose, prompt)

    assert result.result is not None, "no ResultMessage received"
    assert not result.result.is_error, f"SDK query ended in error: {result.result.result}"

    # --- The barrier's verdict -------------------------------------------
    # ``run_sdk_query`` polls ``get_mcp_status()`` before the first turn, so an
    # unconnected server is reported as the infrastructure failure it is rather
    # than as a model miss.
    cf_status = next(
        (s.get("status") for s in result.mcp_servers if s.get("name") == "channel-finder"), None
    )
    assert cf_status == "connected", (
        f"the channel-finder MCP server never reached 'connected' (status={cf_status!r}); "
        f"full snapshot: {[(s.get('name'), s.get('status')) for s in result.mcp_servers]}. "
        "This is an infrastructure failure, not a model miss."
    )

    # --- Floor 1: the question went through the subagent -------------------
    cf_calls = result.tools_matching("mcp__channel-finder__")
    assert cf_calls, (
        "the agent answered a channel-address question without ever reaching the "
        f"channel finder. Tools called: {result.tool_names}. Answering from "
        "training data is the canonical silent failure this gate exists to catch."
    )
    direct = [t for t in cf_calls if t.parent_tool_use_id is None]
    assert not direct, (
        f"the main agent called {len(direct)} channel-finder tool(s) itself instead of "
        f"delegating: {[t.name for t in direct]}. Those tools belong to the subagent."
    )

    # --- Floor 2: it queried the corpus, and the corpus answered -----------
    retrieval = [t for t in cf_calls if t.name in _RETRIEVAL_TOOLS]
    assert retrieval, (
        "the subagent called none of the paradigm's retrieval tools "
        f"({sorted(_RETRIEVAL_TOOLS)}). It called {sorted({t.name for t in cf_calls})}, "
        "which can describe the store but cannot answer a question about it."
    )
    answered = [t for t in retrieval if not t.is_error and t.result]
    assert answered, (
        "every retrieval call errored or came back empty: "
        f"{[(t.name, t.is_error, (t.result or '')[:300]) for t in retrieval]}"
    )

    from_store = sorted({pv for t in answered for pv in _addresses_returned_by(t, probe_device)})
    assert from_store, (
        "no retrieval call returned any of this device's channel addresses. The "
        "store may be seeded but unreachable, the search index missing or stale, or "
        f"the query simply missed. Corpus binds {list(probe_device.bindings)}; "
        f"results were {[(t.name, (t.result or '')[:400]) for t in answered]}"
    )

    # --- Floor 3: the answer carries a real address, and invents none -------
    assert prose, (
        "the agent produced no assistant text at all — there is nothing to grade. "
        f"Tools called: {result.tool_names}"
    )
    named = _real_addresses_named(prose, probe_device)
    assert named, (
        "the agent reached the graph but its answer names none of the device's real "
        f"channel addresses. The corpus binds {list(probe_device.bindings)} and the "
        f"setpoint the question asks for is {probe_device.setpoint}."
    )
    # Any real binding is not enough: a readback or status channel named as
    # the one to write is a wrong answer to the question asked.
    assert probe_device.setpoint in named, (
        f"the answer never names the device's one setpoint {probe_device.setpoint}, "
        f"the channel the question asks to write; it names {named}"
    )
    # The question also asks what to read back on the same device. Any other
    # binding of the device is a valid read, so the check is that one is named.
    assert set(named) - {probe_device.setpoint}, (
        "the answer names no channel on the device to read back besides the "
        f"setpoint; it names {named}, the corpus binds {list(probe_device.bindings)}"
    )

    fabricated = fabricated_addresses(prose, probe_device)
    assert not fabricated, (
        f"the agent's prose names channel addresses this device does not have: "
        f"{fabricated}. The corpus binds exactly {list(probe_device.bindings)} to it."
    )

    print(f"  addresses returned by the store: {from_store}")
    print(f"  addresses named in the answer:   {named}")

    # --- Cost, as a hard ceiling ------------------------------------------
    # ``max_budget_usd`` already hard-errors mid-query at the cap; this catches
    # the run that finished just under it, which is the drift worth seeing.
    if result.cost_usd is not None:
        budget = 1.5 * e2e_budget_scale()
        assert result.cost_usd < budget, (
            f"the run cost ${result.cost_usd:.4f}, at or over the ${budget:.2f} cap"
        )
