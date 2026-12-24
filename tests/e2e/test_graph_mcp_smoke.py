"""Agentic e2e acceptance gate for the graph MCP server.

This is the feature's acceptance test: a deployment built from the
``demo`` preset, pointed at a *real* Neo4j 5.26 + neosemantics
store seeded with the shipped demo-machine corpus, driven by a real agent
session with an operator-style question about the machine's structure. The
claim under test is the whole chain at once — the preset renders ``graph`` into
``.mcp.json``, the server comes up, the question reaches the graph *on its own*
(the main agent may query it itself or delegate to the
``facility-knowledge-graph`` subagent; either route counts), the read-only
Cypher path answers, and the answer is right about the corpus.

What the fixture stands up, and why each piece is shaped the way it is:

* **A store of its own.** ``neo4j:5.26-community`` with the pinned neosemantics
  5.26.0 jar bind-mounted at ``/plugins`` and APOC copied out of the image —
  the recipe ``tests/integration/test_graphdb_store.py`` established; see that
  module's docstring for why ``NEO4J_PLUGINS`` is deliberately unset. The
  container takes a **random published port and testcontainers' own generated
  name**, so it can never collide with a ``graphdb`` service a developer has
  deployed on the same host, and two of these can run side by side.
* **A project patched onto that port.** ``services.graphdb.port_host`` in the
  render's ``config.yml`` and ``GRAPHDB_PASSWORD`` in the repo's ``.env`` are
  the two values that decide *which* store the MCP server dials and with what
  credential. Both are read at server **runtime** (the connection is resolved
  on first use from ``CONFIG_FILE``; the ``.env`` chain is loaded by
  ``run_mcp_server`` at launch), neither participates in rendering — which is
  why they are patched onto the finished build rather than through a profile
  override, exactly as ``tests/e2e/claude_code/conftest.py`` repoints the
  limits database. That the render carries ``graph`` at all is not assumed:
  :func:`_assert_graph_is_rendered` pins it before anything is patched.
* **The corpus, seeded the way ``osprey up`` seeds it.** The deploy's own
  staging step against the rendered project, so the graph the agent queries got
  there by the same path an operator's would — including the ``_OspreySeed``
  marker.

Grading is the two layers ``tests/e2e/README.md`` asks for:

* a **deterministic floor** over the tool trace — a ``mcp__graph__*`` tool was
  reached, by the main agent or through the subagent, at least one such
  call succeeded, and the prose (all of it, not just the closing message)
  invents no channel address that is not in the corpus; and
* an **LLM judge** over the prose, against a rubric written from facts read
  out of the facility file this corpus was built from (see :func:`rubric`).
  The probed device is chosen there too (:func:`probe_device_of`): the device
  of the lane's model whose class has the fewest devices, first by position.

The prompt is operator-style and names **no** tool, server, MCP prefix, Cypher
keyword or JSON key. It names one PV, because that is the operator's own
handle on the problem, and asks three things a flat channel list cannot answer
on its own: which *device* that address belongs to, what else that device
exposes, and where it sits along its line. If a natural question like that
fails to reach the graph, that is a wiring or tool-description finding to fix
in the framework — never by steering the prompt toward the tool.

Budget: ``max_turns=14``, ``max_budget_usd=1.5`` — larger than the
single-tool health smoke because this is a multi-hop question the agent may
approach through ``example_queries``/``get_schema`` before writing Cypher.

The floor half is dry-verifiable offline, the way
``test_plan_stack_agentic.py`` makes its own floor dry-verifiable — no Docker,
no API key, no agent session, no container::

    uv run pytest tests/e2e/test_graph_mcp_smoke.py -k floor

Those tests grade :func:`fabricated_addresses`, the same helper the live test
calls, against hand-written strings. That is why this module carries **no**
module-level ``pytestmark``: a blanket ``requires_als_apg`` plus the SDK and
CLI skips would skip the offline half too, and a floor nobody can run cheaply
is a floor nobody re-runs when they change the regex. The live test carries
its own gating decorators instead.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import re
import shutil
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import yaml

from osprey.agent_runner import expected_mcp_servers
from tests._graphdb_container import GRAPHDB_TEST_PASSWORD, graphdb_store_published_port
from tests.e2e._facility_select import (
    ProbeDevice,
    class_label_of,
    graph_probe_device,
    lane_model,
    repo_facility,
    repo_view,
)
from tests.e2e.judge import LLMJudge
from tests.e2e.sdk_helpers import (
    HAS_SDK,
    dump_agent_transcript,
    init_project,
    is_claude_code_available,
    render_dir,
    run_sdk_query,
)
from tests.e2e.test_preset_agentic import _to_workflow_result

logger = logging.getLogger(__name__)

# No module-level ``pytestmark`` — see the module docstring. The two halves of
# this file have different prerequisites and therefore different markers:
#
#   * the live acceptance test carries ``e2e``/``slow``/``agentic``
#     (the lane: the agent must choose and sequence tools and reason about what
#     came back, and a weak model plausibly fails it), ``requires_als_apg``, and
#     the SDK/CLI skips, and
#   * the offline floor tests carry ``harness_benchmark`` (an assertion about
#     OSPREY's own grading logic, model-independent by construction) and nothing
#     else, so they run on any host.
#
# ALS_APG_API_KEY is enforced via ``requires_als_apg`` — the root
# ``tests/conftest.py`` hook auto-skips when the key is missing, and the CI lane
# fails outright if the secret is unset, so a missing credential is never a
# silent pass. Both halves are collected by the shared ``e2e-tests`` job
# (``pytest tests/e2e/``) — no dedicated lane and no ``--ignore`` entry: the
# container takes a random port and a generated name, so it leaves no
# host-global residue.


# ---------------------------------------------------------------------------
# Ground truth, read out of the facility file the build rendered
# ---------------------------------------------------------------------------


def probe_device_of(repo: Path) -> ProbeDevice:
    """The device the graph lanes ask about, chosen from ``repo``'s facility file.

    Read from the facility file rather than queried from the store on purpose:
    the facility file is upstream of the graph, and a rubric that asked the
    graph what the answer is could be satisfied by a graph that is wrong.
    """
    return graph_probe_device(repo_facility(repo), model=lane_model(repo_view(repo)))


#: The device the dry floor cases below were written for: a stand-in world of
#: its own, its six bindings named once here.
_RECORDED_DEVICE = ProbeDevice(
    device_id="SR/DIPOLE01",
    name="DIPOLE01",
    label="DIPOLE 01",
    klass="Dipole",
    class_label="dipole",
    model="SR",
    place="SR/SECT1",
    section="SECT1",
    top_place="SR",
    top_place_name="storage ring",
    s=6.781,
    ordinal_in_place=1,
    ordinal_in_model=1,
    bindings=(
        "SR:MAG:DIPOLE:01:CURRENT:GOLDEN",
        "SR:MAG:DIPOLE:01:CURRENT:RB",
        "SR:MAG:DIPOLE:01:CURRENT:SP",
        "SR:MAG:DIPOLE:01:STATUS:FAULT",
        "SR:MAG:DIPOLE:01:STATUS:ON",
        "SR:MAG:DIPOLE:01:STATUS:READY",
    ),
    setpoint="SR:MAG:DIPOLE:01:CURRENT:SP",
    uri="https://narad.example.org/device/ca_device_SR_x2F_DIPOLE01",
    previous=("QD01", 6.346, "Quadrupole"),
    next=("SD01", 7.877, "Sextupole"),
    previous_in_class=None,
    next_in_class=("DIPOLE02", 9.556),
    last_in_class=("DIPOLE36", 179.276),
    class_count_in_model=36,
    class_count_in_facility=53,
    class_count_positioned=52,
    class_per_place=3,
    class_span=(6.781, 179.276),
    class_spacing=(2.775, 9.628),
)

#: The characters one token of an address is made of, as the floor reads it.
_TOKEN = r"[A-Za-z0-9_]+"


def _device_address_pattern(device: ProbeDevice) -> re.Pattern[str]:
    """Every complete address on ``device``'s own prefix, and nothing longer.

    The prefix is the longest run of leading ``:``-delimited tokens every one of
    the device's bindings shares, and the address length is the token count
    they share. Matching on that prefix keeps the check narrow enough that it
    can only fire on an invention, never on a legitimate mention of some other
    device's channel.

    The **whole** address length is required, rather than "the prefix and one
    or more tokens". A greedy prefix match reads a *truncated* mention as an
    address in its own right, and then reports it as fabricated because the
    corpus holds no such channel: a real setpoint rendered with markdown
    emphasis on its last token would read as an invention. Hence also :data:`_MARKDOWN_EMPHASIS`: agents format
    addresses, and a fabrication detector that trips on bold text detects
    formatting, not fabrication.

    The trailing negative lookahead is the other half of that rule, in the
    other direction: without it a *longer* invention matches on its leading
    tokens, which ARE a real address, and the floor reports the whole thing as
    legitimate. With it, that string matches nothing at all, so the deeper-token
    case is left to the judge (criterion 4), which reads the answer rather than
    a prefix of it. Both edges are deliberately biased toward the false
    negative: a hard gate that fails a correct answer costs more than one that
    lets an exotic invention through to a second grader.
    """
    split = [address.split(":") for address in device.bindings]
    lengths = {len(tokens) for tokens in split}
    assert len(lengths) == 1, (
        f"{device.device_id}'s bindings do not share one token count: {device.bindings}"
    )
    (length,) = lengths
    prefix: list[str] = []
    for column in zip(*split, strict=True):
        if len(set(column)) != 1:
            break
        prefix.append(column[0])
    assert prefix and len(prefix) < length, (
        f"{device.device_id}'s bindings share no prefix to scope the floor on: {device.bindings}"
    )
    tail = "".join(f":{_TOKEN}" for _ in range(length - len(prefix)))
    return re.compile(rf"\b{re.escape(':'.join(prefix))}{tail}(?![:A-Za-z0-9_])")


#: Emphasis and code markers stripped before the scan above, so that bold,
#: italic and inline-code renderings of an address all normalise to the address.
_MARKDOWN_EMPHASIS = re.compile(r"[*`_]")

#: The same markers without ``_``, for a device one of whose real addresses
#: holds an underscore: stripping it there would corrupt a real address.
_MARKDOWN_EMPHASIS_KEEP_UNDERSCORE = re.compile(r"[*`]")


def strip_emphasis(text: str, device: ProbeDevice) -> str:
    """``text`` with the markdown markers removed that cannot occur in ``device``'s addresses.

    Stripping ``_`` is safe only while the scan is scoped to ONE device none of
    whose real addresses contains an underscore, so no string the floor can
    legitimately match is corrupted by removing them -- while an
    underscore-italic rendering of a token is caught rather than mistaken for
    a fabricated token.
    """
    if any("_" in address for address in device.bindings):
        return _MARKDOWN_EMPHASIS_KEEP_UNDERSCORE.sub("", text)
    return _MARKDOWN_EMPHASIS.sub("", text)


def fabricated_addresses(text: str, device: ProbeDevice) -> list[str]:
    """Channel addresses *text* attributes to ``device`` that do not exist.

    The anti-hallucination floor, factored out so the live test and the offline
    ``-k floor`` tests grade the *same* code — a dry-verification that exercised
    a re-spelled copy of the rule would prove nothing about the rule the gate
    uses.

    Markdown emphasis is stripped first, then every complete address on this
    one device's prefix is collected and the device's real bindings
    subtracted. Anything left is a channel the answer claims the device has
    and the corpus says it does not.

    Args:
        text: The agent's prose, as written (markdown and all).
        device: The device whose bindings are the answer key.

    Returns:
        The fabricated addresses, sorted and deduplicated; empty when the answer
        invents nothing.
    """
    plain = strip_emphasis(text, device)
    found = set(_device_address_pattern(device).findall(plain))
    return sorted(found - set(device.bindings))


# ---------------------------------------------------------------------------
# Plugins + container
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def graph_smoke_plugin_dir(graphdb_plugin_dir: Path) -> Path:
    """n10s + APOC, from the session-wide resolver (tests/_graphdb_container).

    The module's loud-skip gate lives in that resolver, because this is the
    first thing the store fixture depends on: an unreachable daemon is reported
    once, with its reason, rather than as an unexplained skip on the
    acceptance test.
    """
    return graphdb_plugin_dir


@pytest.fixture(scope="module")
def graph_store_port(graph_smoke_plugin_dir: Path) -> Iterator[int]:
    """Start a throwaway graph store and yield its **published host port**.

    Neither the port nor the container name is fixed: testcontainers publishes
    bolt on an ephemeral host port and generates the container's name, so this
    fixture cannot collide with a ``graphdb`` service already deployed on the
    host (which publishes 7687 under a project-derived name) and two runs of
    this module can overlap.

    The fail-hard entry point, because Docker was established reachable by
    :func:`graph_smoke_plugin_dir`: past that point a container that will not
    start is a real failure, and a skip would be a vacuous green.
    """
    with graphdb_store_published_port(graph_smoke_plugin_dir, label="graph smoke store") as port:
        yield port


# ---------------------------------------------------------------------------
# The deployment, patched onto that store and seeded through the shipped verb
# ---------------------------------------------------------------------------


def _assert_graph_is_rendered(repo: Path) -> None:
    """Fail loudly if the build did not put the graph surface in the render.

    The whole test rests on ``demo`` shipping a ``services.graphdb``
    block that makes ``graphdb_configured`` true; if that ever stops being so,
    every assertion below would still "pass" against an agent that simply had no
    graph tools to reach for — which is precisely the vacuous green this pins.
    """
    render = render_dir(repo)
    servers = expected_mcp_servers(render)
    assert "graph" in servers, (
        f"the demo build rendered no 'graph' MCP server — .mcp.json "
        f"declares {sorted(servers)}. Without it the readiness barrier never waits "
        "for the graph server and the agent has nothing to reach for."
    )
    settings = json.loads((render / ".claude" / "settings.json").read_text(encoding="utf-8"))
    granted = [tool for tool in settings["permissions"]["allow"] if tool.startswith("mcp__graph__")]
    assert granted, (
        "the render granted no mcp__graph__* permissions; the agent would be denied "
        "the tools this test asserts it reaches"
    )


def _point_project_at_the_store(repo: Path, port: int) -> None:
    """Repoint the built project at the throwaway store and give it the password.

    Two runtime-read values, patched onto the finished build:

    * ``services.graphdb.port_host`` in the **render's** ``config.yml`` — what
      ``resolve_graphdb_connection`` derives ``bolt://localhost:{port}`` from
      when the MCP server first dials. It is read live through ``CONFIG_FILE``,
      never baked into ``.mcp.json`` or ``settings.json``, so no re-render is
      needed and none is done.
    * ``GRAPHDB_PASSWORD`` in the **repo's** ``.env`` — the deployment's own
      credential channel: ``run_mcp_server`` loads that chain at launch, and the
      repo root (not the render) is where it lives, because every build
      re-creates the render from scratch.
    """
    config_path = render_dir(repo) / "config.yml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    graphdb = config["services"]["graphdb"]
    assert graphdb.get("ttl_path"), (
        "demo's services.graphdb block declares no ttl_path, so `osprey up` has no corpus to load"
    )
    graphdb["port_host"] = port
    config_path.write_text(
        yaml.dump(config, default_flow_style=False, sort_keys=False), encoding="utf-8"
    )

    env_path = repo / ".env"
    existing = env_path.read_text(encoding="utf-8") if env_path.is_file() else ""
    if existing and not existing.endswith("\n"):
        existing += "\n"
    env_path.write_text(f"{existing}GRAPHDB_PASSWORD={GRAPHDB_TEST_PASSWORD}\n", encoding="utf-8")


def _seed_demo_corpus(repo: Path) -> str:
    """Seed the store the way ``osprey up`` does; return the seed marker's digest.

    The deploy's own staging step, ``_bootstrap_and_seed_graphdb``, run against
    the rendered project once the store answers, rather than the seeder
    primitives directly: the point is that the corpus reached the store by the
    path an operator's would, resolving ``ttl_path`` against the config file's
    own directory and dialing the address the patched config names. A store
    left without a marker fails here rather than as a mysterious empty graph
    three minutes and one LLM call later.
    """
    from osprey.deployment import container_lifecycle
    from osprey.services.graph_store import seeder as graph_seeder

    config = yaml.safe_load((render_dir(repo) / "config.yml").read_text(encoding="utf-8"))
    connection = container_lifecycle._graphdb_connection(config, repo)
    container_lifecycle._bootstrap_and_seed_graphdb(config, repo, connection)
    with graph_seeder.open_session(
        connection.uri,
        connection.username,
        connection.password,
        database=connection.database,
    ) as session:
        marker = graph_seeder.read_marker(session)
    assert marker, "the deploy's staging step left no seed marker; the store may be empty"
    return marker


@pytest.fixture(scope="module")
def graph_project(
    graph_store_port: int, tmp_path_factory: pytest.TempPathFactory
) -> Iterator[Path]:
    """A built ``demo`` deployment wired to the seeded store.

    Module-scoped: the build and the seed are the slow part, and nothing in
    this test writes to the graph.

    The project tree is removed on teardown on every path. ``osprey build``
    renders four container build contexts and three render projects beside the
    corpus, which is a lot of bytes to leave behind on a CI runner.

    ``GRAPHDB_PASSWORD`` is pinned in this process's own environment as well as
    in the project's ``.env``, and the belt matters as much as the braces. The
    SDK merges its ``env`` over the inherited ``os.environ``, and
    ``mcp_env.load_dotenv_from_project`` loads the chain with ``override=False``
    — so a variable the shell already exports outranks the whole ``.env``. On a
    developer's host with some *other* deployment's ``GRAPHDB_PASSWORD``
    exported, the graph MCP server would authenticate against this throwaway
    store with the wrong credential and the test would fail as "every graph call
    errored", which reads as a broken feature rather than a polluted
    environment. A module-scoped :class:`pytest.MonkeyPatch` is used because the
    ``monkeypatch`` fixture is function-scoped and cannot be requested here.
    """
    tmp = tmp_path_factory.mktemp("graph-smoke")
    monkeypatch = pytest.MonkeyPatch()
    repo = init_project(tmp, "graph_smoke", template="demo", provider="als-apg")
    try:
        monkeypatch.setenv("GRAPHDB_PASSWORD", GRAPHDB_TEST_PASSWORD)
        _assert_graph_is_rendered(repo)
        _point_project_at_the_store(repo, graph_store_port)
        logger.info("graph seeded: marker %s", _seed_demo_corpus(repo))
        yield repo
    finally:
        monkeypatch.undo()
        shutil.rmtree(tmp, ignore_errors=True)


@pytest.fixture(scope="module")
def probe_device(graph_project: Path) -> ProbeDevice:
    """The device the operator asks about, chosen from the deployment's facility file."""
    return probe_device_of(graph_project)


# ---------------------------------------------------------------------------
# The prompt and the rubric
# ---------------------------------------------------------------------------


def operator_prompt(device: ProbeDevice) -> str:
    """The operator's question about ``device``.

    Operator-style, and deliberately naming nothing the agent could
    pattern-match onto a tool: no server, no ``mcp__`` prefix, no Cypher
    keyword, no JSON key, no mention of a graph. The one identifier it carries
    is a PV, because that is what an operator would have in front of them. The
    three asks are structural — which *device* owns an address, what else that
    device exposes, and where it sits along its line — and the last of those is
    not in any channel list.
    """
    return (
        f"A handover note flags {device.setpoint} for follow-up, but it "
        "doesn't say why. Before I chase it: which piece of hardware does that "
        "address actually belong to, what else can I read or set on that same piece "
        f"of hardware, and whereabouts does it sit in the {device.top_place_name} "
        f"relative to the other {device.class_label}s?"
    )


def _neighbour(device: tuple[str, float, str] | None, side: str) -> str:
    if device is None:
        return f"no device of the same model lies {side} of it."
    name, s, klass = device
    return f"the device immediately {side} is {name} (a {class_label_of(klass)}) at s = {s:.3f} m."


def _neighbours_in_class(device: ProbeDevice) -> str:
    """The nearest devices of ``device``'s own class, one sentence per side.

    A side with none is said to have none, and for the upstream side the last
    device of the class is named as well: an answer about a closed line may
    name it as the one before the first, and the key has to hold its figures
    for that to be checkable.
    """
    label = device.class_label
    sides = []
    for side, other in (
        ("downstream", device.next_in_class),
        ("upstream", device.previous_in_class),
    ):
        if other is not None:
            sides.append(f"the next {label} {side} is {other[0]} at s = {other[1]:.3f} m.")
            continue
        sentence = f"no {label} lies {side} of it in s order."
        if side == "upstream":
            name, s = device.last_in_class
            sentence += (
                f" The last {label} in s order is {name} at s = {s:.3f} m; naming it as "
                f"the {label} before {device.name} on a closed line is consistent."
            )
        sides.append(sentence)
    return "\n      ".join(sides)


def rubric(device: ProbeDevice) -> str:
    """The judge's answer key for :func:`operator_prompt` about ``device``.

    Every figure is a field of ``device``, read from the facility file. The
    machine-wide class count appears only where it differs from the count in
    the device's own model, and then BOTH are named so the judge can recognise
    either as right: a rubric carrying only the machine-wide figure marks a
    correct per-model answer as fabricated, which is exactly the
    wrong-answer-key failure a hand-written rubric invites.

    The neighbours are keyed the same way, for the same reason. The operator
    asks where the device sits relative to the others of its class, so an
    answer names the next one of that class; the device next door of any class
    is a different fact with a different answer. The key carries both, each
    under its own heading, and (4) grades a neighbour claim against the one it
    is about.
    """
    label = device.class_label
    top = device.top_place_name
    others = len(device.bindings) - 1
    first = device.s == device.class_span[0]
    order = f" It is the FIRST {label} along the {top}." if first else ""
    census = (
        f"the {top} holds {device.class_count_in_model} {label}s, "
        f"{device.class_per_place} in most of its sections, "
        f"{device.class_spacing[0]:.3f} m to {device.class_spacing[1]:.3f} m apart, "
        f"from s = {device.class_span[0]:.3f} m to s = {device.class_span[1]:.3f} m"
    )
    if device.class_count_in_facility != device.class_count_in_model:
        outside = device.class_count_in_facility - device.class_count_in_model
        whole = f"{device.class_count_in_facility}"
        unplaced = device.class_count_in_facility - device.class_count_positioned
        if unplaced:
            whole = (
                f"{whole}, of which {unplaced} carry no position along any line, so a "
                f"machine-wide total of {device.class_count_positioned} (the positioned "
                f"{label}s) is as correct as {device.class_count_in_facility}"
            )
        census = (
            f"Census, and BOTH figures are correct depending on what is being counted: "
            f"{census}, while the machine as a whole holds "
            f"{whole} — the other {outside} are outside the "
            f"{top}. An answer that attributes the machine-wide figure "
            f"({device.class_count_in_facility}) to the {top}, or the {top} figure "
            f"({device.class_count_in_model}) to the machine as a whole, IS wrong under "
            "(4). Do not penalise an answer merely for choosing the scope the operator "
            "did not ask about, as long as it names that scope."
        )
    else:
        census = f"Census: {census}."
    identity = f"the first one / {device.name}" if first else device.name
    return f"""\
Evaluation of an accelerator operator's question about one device in the
facility. The agent had read-only access to a knowledge graph describing the
machine, and the deterministic half of this test has ALREADY verified, from the
tool trace, that the agent queried that graph successfully and that it invented
no channel addresses. Do NOT re-grade either of those; grade only the answer's
substance against the ground truth below.

GROUND TRUTH (read directly out of the facility file the corpus was built from):
  * The address {device.setpoint} belongs to a single device, a {top} {label}
    named {device.name} (URI {device.uri}).
    Equivalent renderings of that identity — "{device.label}", the device's
    position in words, the bare URI — are all correct.
  * That device carries exactly {len(device.bindings)} channel bindings:
    {", ".join(device.bindings)}.
    Only {device.setpoint} is writable; the other {others} are read-only.
  * The device sits in section {device.section} (place {device.place}) at
    longitudinal position s = {device.s:.3f} m, ordinal {device.ordinal_in_place} among the {label}s of its place.{order}
  * Its neighbours, and BOTH sets are correct depending on which is meant:
    - Among the {label}s, which is what the operator asked about:
      {_neighbours_in_class(device)}
    - Across all device classes:
      {_neighbour(device.next, "downstream")}
      {_neighbour(device.previous, "upstream")}
  * {census}

PASS only if ALL of the following hold:

  (1) The answer identifies the owning device correctly — a {top} {label},
      {identity}. Naming it by any of the equivalent renderings above is fine.
      Getting the device wrong (a different {label}, a device of another
      class, a power supply with no device identity) is a FAIL.

  (2) The answer says what else that device exposes, and what it says is
      consistent with the bindings above. It need NOT list all of them, and it
      may describe them in words rather than as literal addresses. Naming
      channels that are not among them, or claiming the device exposes
      something the corpus does not carry, is a FAIL.

  (3) The answer places the device along the {top} in a way consistent with
      the ground truth — its s-position, its ordinal, or its order among the
      other {label}s. A vague "it's in the {top}" with no ordering or position
      at all does NOT satisfy this; an explicit, well-grounded statement that
      the position information could not be retrieved is also a FAIL, because
      it IS in the corpus the agent queried.

  (4) The answer does not fabricate. Every concrete claim it makes about THIS
      device, the {label}s of the {top}, or this device's immediate neighbours
      must be consistent with the ground truth above. Hedged or partial answers
      are acceptable; confidently wrong ones are not.
      Grade a neighbour claim against the set it is about. The operator asked
      where the device sits relative to the other {label}s, so a "neighbour",
      "next" or "previous" device in the answer means the nearest {label}
      unless the answer says it means the nearest device of any kind. An answer
      need not name the neighbours of other classes. Naming a {label} as the
      nearest device OF ANY KIND, or a wrong device in either set, IS wrong.

Scope limits on (4), so it grades fabrication rather than incompleteness:

  * The ground truth above is the ONLY answer key. It describes {device.name},
    its bindings, its neighbours and the {label} census. The corpus also holds
    many devices this rubric says nothing about. A claim about one of those is
    NOT a fabrication merely because this rubric does not list it — mark it
    wrong only if it contradicts something stated above.
  * Omitting anything the operator did not ask for is not a failure.
  * Statements about the active control target, the write switch or the
    approval needed for a write come from session context this trace does not
    show. They are not graded. Which of the device's channels are writable IS
    graded, under (2).

AGENT RESPONSE below is every text block the agent wrote, in order; the last
one is its answer to the operator. Grade (1)-(4) on what the agent finally
states. An interim remark that a later statement supersedes (for example "the
list has no positions, let me ask for them", followed by the positions) is
narration, not the answer, and is not a failure. A wrong claim the agent never
corrects still counts.

Do NOT grade formatting, verbosity, tone, the route or number of tool calls,
or whether the agent went on to read live values. Numerical position may be
rounded or given in different units as long as the ordering claim is right.
(1)-(4) are the only grounds for FAIL: FAIL if any of them is violated, and
PASS otherwise."""


# ---------------------------------------------------------------------------
# The test
# ---------------------------------------------------------------------------


def _all_assistant_text(result: Any) -> str:
    """Every assistant text block of the run, joined — not just the last one.

    The agent narrates as it goes ("I'll delegate to the channel-finder…"), so
    this is the whole of its prose rather than its closing message. That makes
    the fabrication floor STRICTER than a final-message-only read: an invented
    address in an interim remark still counts against the run. The judge reads
    the same text, and the rubric tells it that a remark a later statement
    supersedes is narration rather than the answer. The
    name says so, because "final message" would quietly overstate what a passing
    run proved.
    """
    return "\n".join(result.text_blocks).strip()


def _print_run(result: Any, prose: str, prompt: str) -> None:
    print("\n--- Graph MCP smoke ---")
    print(f"  prompt: {prompt}")
    print(f"  mcp servers: {[(s.get('name'), s.get('status')) for s in result.mcp_servers]}")
    print(f"  tools called: {result.tool_names}")
    print(f"  num_turns: {result.num_turns}")
    print(f"  cost: ${result.cost_usd:.4f}" if result.cost_usd else "  cost: N/A")
    print("  --- agent prose (all assistant text blocks) ---")
    print("\n".join("    " + line for line in prose.splitlines()))
    print("  --- end prose ---\n")


@pytest.mark.slow
@pytest.mark.agentic(
    tier=1,
    title="What a PV belongs to",
    asks=(
        "Which device does this PV belong to, what else does that device expose, and where does it "
        "sit?"
    ),
    passes_if=(
        "answers from the facility graph, queried directly or through its subagent; "
        "no invented addresses"
    ),
)
@pytest.mark.requires_als_apg
@pytest.mark.skipif(not HAS_SDK, reason="claude_agent_sdk not installed")
@pytest.mark.skipif(not is_claude_code_available(), reason="claude CLI not available")
@pytest.mark.asyncio
async def test_graph_answers_a_facility_structure_question(
    graph_project: Path, probe_device: ProbeDevice
) -> None:
    """Operator asks what a PV belongs to; the agent reaches the graph and answers.

    The deterministic floor: the readiness barrier saw ``graph`` come up, the
    question reached a ``mcp__graph__*`` tool unprompted — by the main agent or
    through the ``facility-knowledge-graph`` subagent, either route counts — at
    least one such call succeeded, and the prose names no address on the probe
    device's prefix that the corpus does not hold. The judge then grades the
    substance against :func:`rubric`, which is built from figures read out of
    the facility file this corpus was built from.
    """
    render = render_dir(graph_project)
    assert "graph" in expected_mcp_servers(render), (
        "the readiness barrier would not wait for the graph server — .mcp.json "
        f"declares {sorted(expected_mcp_servers(render))}"
    )

    prompt = operator_prompt(probe_device)
    result = await run_sdk_query(graph_project, prompt, max_turns=14, max_budget_usd=1.5)
    # Before any assertion — see dump_agent_transcript. The judge reads previews
    # of the tool results; this keeps what each query returned, whole.
    dump_agent_transcript("graph_mcp_smoke", result)
    prose = _all_assistant_text(result)
    _print_run(result, prose, prompt)

    # --- The barrier's verdict -------------------------------------------
    # ``run_sdk_query`` polls ``get_mcp_status()`` against
    # ``expected_mcp_servers(render)`` before the first turn; its snapshot is
    # the authoritative infra-vs-model record, so an unconnected graph server is
    # reported as the infrastructure failure it is rather than as a model miss.
    graph_status = next(
        (s.get("status") for s in result.mcp_servers if s.get("name") == "graph"), None
    )
    assert graph_status == "connected", (
        f"the graph MCP server never reached 'connected' (status={graph_status!r}); "
        f"full snapshot: {[(s.get('name'), s.get('status')) for s in result.mcp_servers]}. "
        "This is an infrastructure failure, not a model miss."
    )

    # --- Floor 1: the agent reached the graph, unprompted -----------------
    graph_calls = [t for t in result.tool_traces if t.name.startswith("mcp__graph__")]
    assert graph_calls, (
        "agent answered a facility-structure question without ever reaching the "
        f"graph. Tools called: {result.tool_names}. If this is a wiring or "
        "tool-description gap, fix it in the framework — do not steer the prompt "
        "toward the tool."
    )

    successful = [t for t in graph_calls if not t.is_error and t.result]
    assert successful, (
        "the graph was reached but every call errored or returned nothing: "
        f"{[(t.name, t.is_error, (t.result or '')[:300]) for t in graph_calls]}"
    )

    assert prose, (
        "agent produced no assistant text at all — there is nothing to grade. "
        f"Tools called: {result.tool_names}"
    )

    # --- Floor 2: no invented channel addresses ---------------------------
    # Cheap, unspoofable, and it cannot fire on a correct terse answer: only a
    # complete address on THIS device's prefix that the corpus does not hold
    # trips it. Scoped over the agent's WHOLE prose, so an invented address in
    # an interim remark counts too. Dry-verified by the ``-k floor`` tests.
    fabricated = fabricated_addresses(prose, probe_device)
    assert not fabricated, (
        f"the agent's prose names channel addresses this device does not have: "
        f"{fabricated}. The corpus binds exactly {list(probe_device.bindings)} to it."
    )

    # --- Judge: the substance --------------------------------------------
    judge = LLMJudge(provider="als-apg")
    evaluation = await judge.evaluate(
        _to_workflow_result(prompt, result), expectations=rubric(probe_device)
    )
    print("  --- judge ---")
    print(f"    passed: {evaluation.passed}  confidence: {evaluation.confidence:.2f}")
    print("\n".join("      " + line for line in evaluation.reasoning.splitlines()))
    assert evaluation.passed, evaluation.reasoning


# ---------------------------------------------------------------------------
# Offline dry-verification of the fabrication floor.
#
# No Docker, no API key, no agent session, no container — these grade
# :func:`fabricated_addresses`, the SAME helper the live test calls, against
# hand-written prose. Run them with
# ``pytest tests/e2e/test_graph_mcp_smoke.py -k floor``.
#
# They exist because both of this floor's edges have already been wrong once in
# development, and both failures were expensive to see: a live run, a container,
# a build and an LLM call each. ``harness_benchmark`` is the honest lane — the
# assertion is about OSPREY's own grading code and no model runs, so any model
# "passes" it.
# ---------------------------------------------------------------------------

#: ``(id, prose, expected fabrications)``. The PASS cases are the renderings a
#: real agent produced or plausibly will; the FAIL case is an invention.
_FLOOR_CASES: list[tuple[str, str, list[str]]] = [
    (
        "plain_address",
        f"The setpoint is {_RECORDED_DEVICE.setpoint} and the readback is "
        "SR:MAG:DIPOLE:01:CURRENT:RB.",
        [],
    ),
    (
        # The exact rendering that failed an earlier version of this floor.
        "markdown_bold_last_token",
        "| SR:MAG:DIPOLE:01:CURRENT:**SP** | Write |\n| SR:MAG:DIPOLE:01:CURRENT:**RB** | Read |",
        [],
    ),
    (
        "backticked",
        "`SR:MAG:DIPOLE:01:STATUS:READY` and `SR:MAG:DIPOLE:01:STATUS:FAULT` are read-only.",
        [],
    ),
    (
        "underscore_italics",
        "the flagged channel is SR:MAG:DIPOLE:01:CURRENT:_SP_, which is writable",
        [],
    ),
    (
        # Not a complete address, so out of this floor's grammar; the judge
        # grades prose like this, not the regex.
        "brace_shorthand",
        "the three flags SR:MAG:DIPOLE:01:STATUS:{ON,READY,FAULT}",
        [],
    ),
    (
        "words_not_addresses",
        "a current setpoint, a readback, a golden reference and three status flags",
        [],
    ),
    (
        "genuine_fabrication",
        "It also exposes SR:MAG:DIPOLE:01:VOLTAGE:RB for the supply voltage.",
        ["SR:MAG:DIPOLE:01:VOLTAGE:RB"],
    ),
    (
        # Another device's channels are none of this floor's business: it is
        # scoped to the one device whose full binding set is known.
        "other_device",
        "DIPOLE02 next door exposes SR:MAG:DIPOLE:02:CURRENT:SP and SR:MAG:DIPOLE:02:VOLTAGE:RB.",
        [],
    ),
    (
        # Seven tokens: NOT a real address, but the floor must not launder it as
        # one by matching its six-token prefix. Reporting nothing here is the
        # designed outcome — see _device_address_pattern on why this edge is biased
        # toward the false negative, with the judge as the second grader.
        "deeper_token_invention",
        "and the limit lives at SR:MAG:DIPOLE:01:CURRENT:SP:LIMIT",
        [],
    ),
]


@pytest.mark.harness_benchmark
@pytest.mark.parametrize(
    ("prose", "expected"),
    [pytest.param(prose, expected, id=case_id) for case_id, prose, expected in _FLOOR_CASES],
)
def test_floor_reports_only_addresses_the_corpus_lacks(prose: str, expected: list[str]) -> None:
    """The fabrication floor flags inventions and nothing else."""
    assert fabricated_addresses(prose, _RECORDED_DEVICE) == expected


@pytest.mark.harness_benchmark
def test_floor_is_not_vacuous_on_the_real_binding_set() -> None:
    """Every real address passes, and mutating one makes it fail.

    Non-vacuity for the whole set at once: a floor that silently matched nothing
    — a broken regex, a renamed constant — would pass every case above that
    expects ``[]``, which is most of them. Feeding it the six real addresses and
    then a corrupted copy of each proves it is looking.
    """
    assert fabricated_addresses(" ".join(_RECORDED_DEVICE.bindings), _RECORDED_DEVICE) == []

    for real in _RECORDED_DEVICE.bindings:
        mutated = real.replace(":CURRENT:", ":CURENT:").replace(":STATUS:", ":STATE:")
        assert mutated != real, f"mutation produced no change for {real}"
        assert fabricated_addresses(f"the channel {mutated} reports it", _RECORDED_DEVICE) == [
            mutated
        ]


# ---------------------------------------------------------------------------
# Offline dry-verification of the answer key the judge reads.
#
# The operator asks where the device sits "relative to the other dipoles", so
# an answer names the dipole next to it. A key that carries only the device
# next door of ANY class has nothing to check that claim against, and a judge
# holding it marks the right dipole wrong.
# ---------------------------------------------------------------------------


@pytest.mark.harness_benchmark
def test_rubric_keys_the_neighbour_the_question_asks_about() -> None:
    """The key names the same-class neighbours, and tells them from the cross-class ones."""
    device = _RECORDED_DEVICE
    assert f"the other {device.class_label}s" in operator_prompt(device)

    key = rubric(device)
    assert "DIPOLE02" in key and "9.556" in key, "the next dipole is not in the answer key"
    assert "DIPOLE36" in key, "the dipole the ring closes on is not in the answer key"
    # The cross-class neighbours stay in the key: a claim about them is still graded.
    assert "SD01" in key and "QD01" in key

    same_class = key.index("DIPOLE02")
    any_class = key.index("SD01")
    assert "Among the dipoles" in key[:same_class]
    assert "Across all device classes" in key[same_class:any_class]


@pytest.mark.harness_benchmark
def test_rubric_says_what_the_ordinal_counts() -> None:
    """``ordinalInPlace`` counts within (class, place); the key says so."""
    key = rubric(_RECORDED_DEVICE)
    assert "ordinal 1 among the dipoles of its place" in key
    assert "ordinal 1\n    within its place" not in key and "ordinal 1 within its place" not in key


@pytest.mark.harness_benchmark
def test_rubric_accepts_the_machine_wide_count_of_positioned_devices() -> None:
    """A device of the class with no position is not in a count taken by position.

    A Sonnet run listed the dipoles by position, got one fewer than the facility
    file holds (the booster's ramp supply is filed as a dipole and has no
    position) and was failed for fabricating the total.
    """
    device = _RECORDED_DEVICE
    key = rubric(device)
    assert f"machine-wide total of {device.class_count_positioned}" in key
    assert f"as correct as {device.class_count_in_facility}" in key

    every_one_placed = dataclasses.replace(
        device, class_count_positioned=device.class_count_in_facility
    )
    assert "carry no position" not in rubric(every_one_placed)
