"""Render tests for the control-system safety text.

The always-on core (``rules/control-system-safety.md``) carries what holds on
every connection: only ``osprey.runtime`` and the tools reach hardware, no raw
client, and the write switch. The per-connection detail lives in the on-demand
``control-system-connections`` skill, and the target roster is a generated
piece of its own. Most contracts here are the skill's: the p4p (pvAccess)
prohibition block, and the routing section that tells the agent which tool
answers which request shape.

The EPICS connector reads pvAccess channels through ``p4p``, so the shipped
safety rule has to name that library the same way it names ``aioca`` --
otherwise an agent steered off ``aioca.caput`` simply reaches for
``Context.put`` instead. Two details matter enough to pin here:

* Both client flavors are named. ``p4p`` ships parallel ``thread`` and
  ``asyncio`` client classes, and a rule that mentions only the threaded one
  leaves the async spelling looking permissible.
* ``rpc`` is called out as refused rather than merely discouraged. Approval
  cannot mediate an arbitrary rpc payload, so the rule has to say the call is
  not approvable instead of letting the agent burn a round trip discovering it.

The block belongs to the Channel Access wire: every deployment whose connector
speaks Channel Access gets it, and no other render does.
"""

import re

import pytest
import yaml
from jinja2 import TemplateRuntimeError
from tests._control_system import IN_PROCESS, section_for
from tests._preset_data import create_project_as_built
from tests._skill_text import skill_template

from osprey.cli.templates import claude_code
from osprey.cli.templates.manager import TemplateManager
from osprey_connectors.types import SET_CONTROL_SYSTEM_TYPES, connector_transport

#: The on-demand skill that carries the per-connection detail.
SKILL_TEMPLATE = "claude_code/claude/skills/control-system-connections/SKILL.md.j2"
SKILL_OUTPUT = (".claude", "skills", "control-system-connections", "SKILL.md")

#: The generated piece that carries the write tier and the target roster.
#: Lines the p4p block must contain, verbatim.
P4P_LINES = (
    "from p4p.client.thread import Context",
    "from p4p.client.asyncio import Context",
    "ctxt.get(",
    "ctxt.put(",
    "ctxt.rpc(",
)

#: Every p4p marker, including the refusal wording that separates rpc from the
#: merely-prohibited calls.
P4P_MARKERS = P4P_LINES + ("Not approvable — refused at runtime",)

#: The routing section's heading and the four protocol-neutral cases. The
#: multi-setting case is deployment-dependent and pinned separately.
ROUTING_HEADING = "## Choosing the Right Tool"
ROUTING_CASES = (
    "**One live value** — use `channel_read`",
    "**One live write the operator asked for by name** — use `channel_write`",
    "**Python analysis over data you already retrieved** — use `execute`",
    "**Python that must touch the control system** — use `execute`",
)

#: The one asymmetry the agent has to know: a write the machine did not confirm
#: reaches the two paths in different shapes.
WRITE_PATH_SENTENCE = (
    "`osprey.runtime.write_channel` raises, while `channel_write` reports it in "
    "the result's `outcome`."
)


def _render_template_directly(control_system_type: str, enabled_servers: set[str]) -> str:
    """Render the rule straight from Jinja with an explicit ``enabled_servers``.

    Which servers a scaffolded project enables is its preset's statement, so a
    project can only exercise whichever arm its preset happens to arm. Rendering
    the template directly is how both sides of the conditional are reached from
    one control-system type.
    """
    manager = TemplateManager()
    template = skill_template(manager.jinja_env, SKILL_TEMPLATE)
    text = template.render(
        control_system_transport=connector_transport(section_for(control_system_type)),
        # The skill ships only beside the controls server.
        enabled_servers={"controls", *enabled_servers},
    )
    # The skill's text, below its frontmatter.
    return re.sub(r"\A---\n.*?\n---\n+", "", text, count=1, flags=re.DOTALL)


def _render_safety_rule(
    tmp_path,
    project_name: str,
    control_system_type: str | None,
    bundle: str = "demo",
) -> str:
    """Scaffold a project, set ``control_system.type``, render the Claude Code
    integration files, and return the rendered connections skill."""
    manager = TemplateManager()
    project_dir = create_project_as_built(
        manager,
        project_name=project_name,
        output_dir=tmp_path,
        data_bundle=bundle,
        context={"channel_finder_mode": "hierarchical"},
    )

    config = yaml.safe_load((project_dir / "config.yml").read_text())
    if control_system_type is not None:
        section = config.setdefault("control_system", {})
        named = section_for(control_system_type)
        section["type"] = named["type"]
        for key, block in named.get("connector", {}).items():
            section.setdefault("connector", {}).setdefault(key, {}).update(block)
        (project_dir / "config.yml").write_text(yaml.dump(config))

    ctx = claude_code.build_claude_code_context(
        manager.template_root, manager.jinja_env, project_dir, config
    )
    claude_code.create_claude_code_integration(
        manager.template_root, manager.jinja_env, project_dir, ctx
    )

    return project_dir.joinpath(*SKILL_OUTPUT).read_text()


@pytest.mark.parametrize(
    ("project_name", "control_system_type"),
    [
        # The ``epics`` branch carries the full p4p prohibition block.
        pytest.param("p4p-epics", "epics", id="epics"),
        # ``virtual_accelerator`` shares the EPICS branch, so it shares the block.
        pytest.param("p4p-va", "virtual_accelerator", id="virtual-accelerator"),
    ],
)
def test_rule_names_p4p(tmp_path, project_name, control_system_type):
    content = _render_safety_rule(tmp_path, project_name, control_system_type)

    for marker in P4P_MARKERS:
        assert marker in content, f"{control_system_type} rule missing p4p marker: {marker!r}"


def test_both_client_flavors_and_rpc_carry_bypass_annotations(tmp_path):
    """Every p4p example line is annotated the way the Channel Access examples are --
    a bare import list would not tell the agent what it is bypassing."""
    content = _render_safety_rule(tmp_path, "p4p-annot", "epics")

    annotated = {
        line.split("#", 1)[0].strip(): line.split("#", 1)[1].strip()
        for line in content.splitlines()
        if "#" in line and line.strip().startswith(("from p4p", "ctxt."))
    }

    assert annotated, "no annotated p4p example lines rendered"
    for stem, annotation in annotated.items():
        assert annotation, f"p4p example line has an empty annotation: {stem!r}"

    rpc_annotations = [a for stem, a in annotated.items() if stem.startswith("ctxt.rpc(")]
    assert rpc_annotations, "ctxt.rpc example line is not annotated"
    for annotation in rpc_annotations:
        assert "Not approvable" in annotation
        assert "refused at runtime" in annotation


def test_rpc_refusal_is_explained_honestly(tmp_path):
    """The prose behind the rpc line says approval cannot rescue the call, and
    names when the runtime refusal actually applies (readonly runs; limits
    checking) rather than overclaiming an unconditional block."""
    content = _render_safety_rule(tmp_path, "p4p-rpc-prose", "epics")

    prose = " ".join(content.split())
    assert "`ctxt.rpc(...)` is the one to remember" in prose
    assert "there is nothing for the approval workflow to check" in prose
    assert "refused at runtime in every readonly run" in prose
    assert "wherever limits checking is enabled" in prose
    assert "Use `write_channel` for the write you actually need." in prose


def test_epics_and_virtual_accelerator_prohibited_sections_still_match(tmp_path):
    """The block is added to the shared branch, not duplicated per type."""
    epics_content = _render_safety_rule(tmp_path / "epics", "p4p-epics", "epics")
    va_content = _render_safety_rule(tmp_path / "va", "p4p-va", "virtual_accelerator")

    def _prohibited_section(content: str) -> str:
        start = content.index("### Prohibited")
        end = content.index("### Why This Matters")
        return content[start:end]

    assert _prohibited_section(epics_content) == _prohibited_section(va_content)


def test_non_epics_branches_have_no_p4p_lines(tmp_path):
    """Tango and the generic branch are unchanged -- p4p is a Channel Access
    deployment's library and naming it elsewhere would be noise."""
    for cs_type in ("tango", IN_PROCESS):
        content = _render_safety_rule(tmp_path / cs_type, f"p4p-{cs_type}", cs_type)

        assert "p4p" not in content, f"{cs_type}: p4p leaked outside the EPICS branch"
        for marker in P4P_MARKERS:
            assert marker not in content, f"{cs_type}: unexpected p4p marker {marker!r}"


def test_existing_channel_access_prohibitions_survive(tmp_path):
    """Adding the p4p block must not displace the Channel Access examples:
    aioca, the client OSPREY ships, and pyepics, which a user may install."""
    content = _render_safety_rule(tmp_path, "p4p-pyepics", "epics")

    assert "import aioca" in content
    assert "aioca.caget" in content
    assert "aioca.caput" in content
    assert "import epics" in content
    assert "epics.caput" in content
    assert "Bypasses audit logging" in content
    assert RAW_PUT_ANNOTATION in content


#: The annotation every raw client put example carries in the branches whose
#: client puts the Python executor refuses at runtime.
RAW_PUT_ANNOTATION = "# Refused at runtime: RAW_CLIENT_WRITE"

#: The raw-put example lines of each refusing branch, keyed by the wire the
#: branch belongs to, stem before the ``#``.
RAW_PUT_LINES = {
    "ca": (
        'await aioca.caput("SR:MAG:QF:01:CURRENT:SP", 150)',
        'epics.caput("SR:MAG:QF:01:CURRENT:SP", 150)',
    ),
    "doocs": ('doocs4py.set("FACILITY/DEVICE/LOCATION/SETPOINT", 150.0)',),
    "tango": (
        'device.write_attribute("Current", 150)',
        'dev.write_attribute("Setpoint", 150)',
    ),
    "opcua": (
        "await node.write_value(150.0)",
        "await client.write_values([node], [150.0])",
    ),
}


@pytest.mark.parametrize(
    "cs_type", ["epics", "virtual_accelerator", "live_standin", "doocs", "tango", "opcua"]
)
def test_raw_put_lines_say_refused_and_name_write_channel(cs_type):
    """Where the runtime refuses a raw client put, the rule says so -- a put
    marked merely as a bypass reads as a riskier route that approval could
    still let through -- and names the calls that do write. A notebook kernel
    refuses the client library itself, which the rule says beside it."""
    content = _render_template_directly(cs_type, set())
    branch = connector_transport(section_for(cs_type))

    annotated = {
        line.split("#", 1)[0].strip(): "#" + line.split("#", 1)[1]
        for line in content.splitlines()
        if "#" in line
    }
    for stem in RAW_PUT_LINES[branch]:
        assert stem in annotated, f"{cs_type}: raw-put example missing: {stem!r}"
        assert annotated[stem].strip() == RAW_PUT_ANNOTATION, (
            f"{cs_type}: {stem!r} annotated {annotated[stem]!r}"
        )

    prose = " ".join(content.split())
    assert "the Python executor (`execute`, `execute_file`) refuses it at runtime" in prose
    assert "refuses it at runtime with `RAW_CLIENT_WRITE`" in prose
    assert "A notebook kernel refuses the client library's import itself" in prose
    assert "`RAW_CLIENT_IMPORT`" in prose
    assert "in readwrite runs too" in prose
    assert "approving the run does not change that" in prose
    assert "`write_channel(address, value)`" in prose
    assert "`write_channels({address: value, ...})`" in prose
    assert "Bypasses limits + approval" not in content
    assert "Bypasses all safety layers" not in content


@pytest.mark.parametrize("cs_type", ["epics", "virtual_accelerator", "live_standin"])
def test_the_pva_put_is_named_as_the_one_exception(cs_type):
    """The connector does not write pvAccess yet, so the runtime limits-checks
    a raw PVA put instead of refusing it. The rule must not call it refused,
    and must say it is for a PVA channel only and still asks for approval."""
    content = _render_template_directly(cs_type, set())
    put_lines = [line for line in content.splitlines() if line.startswith("ctxt.put(")]

    assert len(put_lines) == 1, put_lines
    assert "RAW_CLIENT_WRITE" not in put_lines[0]
    assert "PVA channel only" in put_lines[0]
    prose = " ".join(content.split())
    assert "the one exception to that refusal, for writes only" in prose
    assert "`write_channel` does not write pvAccess channels yet" in prose
    assert "asks for approval" in prose
    assert "a Channel Access channel goes through `write_channel`" in prose
    assert "a notebook kernel refuses the `p4p` and `pvaccess` imports" in prose


#: A connector type no transport row names: a facility's own dotted connector.
CUSTOM_TYPE = "my_facility.connectors.Custom"


@pytest.mark.parametrize("cs_type", [IN_PROCESS, CUSTOM_TYPE])
def test_non_refusing_branches_make_no_runtime_refusal_claim(cs_type):
    """The raw-put refusal covers the EPICS, DOOCS and Tango client libraries;
    naming it for any other branch would claim a guard that is not there."""
    content = _render_template_directly(cs_type, set())

    assert "RAW_CLIENT_WRITE" not in content
    assert "RAW_CLIENT_IMPORT" not in content
    assert "notebook kernel" not in content


def test_rule_heading_contract_intact(tmp_path):
    """The rule's discovery contract -- its heading and section structure --
    is what the build keys on; the p4p block must not disturb it."""
    content = _render_safety_rule(tmp_path, "p4p-contract", "epics")

    assert "\n# Control System Connections — EPICS Channel Access\n" in content
    for heading in (
        "### Allowed",
        "### Prohibited",
        "### Why This Matters",
        "## Write Operations",
        ROUTING_HEADING,
    ):
        assert heading in content, f"missing section heading: {heading}"

    from osprey.agent_runner.build_artifacts.catalog import BuildArtifactCatalog

    artifact = BuildArtifactCatalog.default().get("skills/control-system-connections")
    assert artifact is not None
    assert artifact.template_path == "claude/skills/control-system-connections/SKILL.md.j2"
    assert artifact.output_path == ".claude/skills/control-system-connections/SKILL.md"
    assert artifact.description


def test_routing_section_renders_for_every_control_system_type(tmp_path):
    """The routing cases are about tools, not protocols, so every render gets
    them -- an in-process deployment routes requests the same way an EPICS one does.

    The section must also carry no protocol-specific text: ``epics`` and
    ``virtual_accelerator`` are included because those are the only renders
    where the string ``EPICS`` exists elsewhere in the document -- they are
    where a leak into the routing section would actually be caught."""
    for cs_type in (
        "epics",
        "virtual_accelerator",
        "live_standin",
        "tango",
        IN_PROCESS,
        None,
    ):
        label = cs_type or "preset"
        content = _render_safety_rule(tmp_path / label, f"route-{label}", cs_type)

        assert ROUTING_HEADING in content, f"{label}: routing section missing"
        for case in ROUTING_CASES:
            assert case in content, f"{label}: missing routing case: {case!r}"

        start = content.index(ROUTING_HEADING)
        next_heading = content.find("\n## ", start + len(ROUTING_HEADING))
        end = next_heading if next_heading != -1 else len(content)
        section = content[start:end]
        for protocol_marker in ("EPICS", "epics", "Tango", "tango", "p4p"):
            assert protocol_marker not in section, (
                f"{label}: routing section names a protocol: {protocol_marker!r}"
            )


def test_routing_section_states_the_write_path_asymmetry(tmp_path):
    """The Python path raises; the tool reports. An agent that does not know
    the difference narrates a write the machine never confirmed as a success.

    The key the sentence sends the agent to is the one the tool emits -- the
    same parity ``safety.md``'s item 6 is pinned to."""
    from osprey.mcp_server.control_system.tools.channel_write import OUTCOME_KEY

    content = _render_safety_rule(tmp_path, "route-asym", "epics")

    prose = " ".join(content.split())
    assert WRITE_PATH_SENTENCE in prose
    assert f"`{OUTCOME_KEY}`" in WRITE_PATH_SENTENCE


def test_routing_section_without_bluesky_leaves_the_form_to_the_agent(tmp_path):
    """The scaffolded hello_world project runs only the ``controls`` server, so
    this is the shape a real queue-less deployment renders: the multi-setting
    case still appears, and it names both forms without forbidding either.

    hello-world rather than demo: the latter's preset arms the
    Bluesky lane, so a project built from it has a queue and cannot reach this
    branch.
    """
    content = _render_safety_rule(tmp_path, "route-no-queue", "epics", bundle="hello_world")

    prose = " ".join(content.split())
    assert "**Multi-setting measurements** — no queue is configured in this deployment." in prose
    assert "Pick the form that fits the work" in prose
    assert "separate `channel_write` calls" in prose
    assert "one `execute` script through `osprey.runtime`" in prose
    assert "Do not stand in for one" not in prose

    # Nothing may point at a queue this deployment does not have.
    assert "Bluesky" not in content
    assert "## Measurements Go Through the Queue" not in content


def test_routing_section_with_bluesky_points_at_the_queue():
    """With the server enabled the same bullet routes to the queue instead, and
    the queue section renders behind it. Who approves a start is said here, as
    the switch decides it; the launch-token refusals are the
    ``operating-bluesky-plans`` skill's, and this skill points there."""
    content = _render_template_directly("epics", {"controls", "bluesky"})

    prose = " ".join(content.split())
    assert "**Multi-setting measurements** — use the Bluesky queue." in prose
    assert "no queue is configured in this deployment" not in prose
    assert "## Measurements Go Through the Queue, Not Through Repeated Writes" in content
    assert "none of them is a loop of `channel_write` calls" in prose
    assert "The `operating-bluesky-plans` skill owns the rest of this path" in prose
    assert "## Starting a Bluesky Queue" in content
    assert "`queue_start` follows the switch position of the lane's machine" in prose
    assert "the queue starts without a prompt" in prose


def test_the_queue_rules_are_said_once_across_the_skills():
    """The launch-token refusals live in ``operating-bluesky-plans`` alone."""
    from osprey.cli.templates.manager import TemplateManager as _TM

    env = _TM().jinja_env
    operating, _, _ = env.loader.get_source(
        env, "claude_code/claude/skills/operating-bluesky-plans/SKILL.md"
    )
    assert "`launch_token_invalid`" in operating
    assert "do not go\n  looking for one" in operating or "do not go looking" in operating
    content = _render_template_directly("epics", {"controls", "bluesky"})
    assert "Do not\ngo looking for the token" not in content
    assert content.count("launch_token_invalid") == 1


def test_routing_section_renders_exactly_one_multi_setting_case():
    """Guard against both arms of the conditional escaping at once."""
    for enabled in ({"controls"}, {"controls", "bluesky"}):
        content = _render_template_directly("epics", enabled)
        assert content.count("**Multi-setting measurements**") == 1, enabled


def test_execution_mode_write_never_renders(tmp_path):
    """``write`` is not a recognised execution mode -- ``readonly`` and
    ``readwrite`` are the only two the executor accepts -- so the rendered rule
    must never spell it. Regression guard on wording that is already correct."""
    from osprey.mcp_server.python_executor.tools._execution_gates import VALID_EXECUTION_MODES

    assert "write" not in VALID_EXECUTION_MODES

    for cs_type in ("epics", "tango", None):
        label = cs_type or "preset"
        content = _render_safety_rule(tmp_path / label, f"mode-{label}", cs_type)

        assert 'execution_mode: "write"' not in content, f"{label}: rendered an invalid mode"
        assert 'execution_mode: "readwrite"' in content, f"{label}: lost the readwrite mode"

    for enabled in ({"controls"}, {"controls", "bluesky"}):
        content = _render_template_directly("epics", enabled)
        assert 'execution_mode: "write"' not in content, enabled


#: The pvaccess example lines, stem before the ``#``, with the annotation each
#: must carry. The split follows the provider: a Channel Access channel's put
#: is refused, a pvAccess channel's put is the PVA exception.
PVACCESS_LINES = {
    "import pvaccess": "# A raw client: reads skip audit",
    "ch.get()": "# DO NOT: bypasses audit logging; use read_channel",
    "ch.monitor(callback)": "# DO NOT: bypasses audit logging; use read_channel",
    "ch.putDouble(2.0)": "# PVA channel only: approval + limits check",
    "ca.put(150)": RAW_PUT_ANNOTATION,
    "ca.putDouble(150.0)": RAW_PUT_ANNOTATION,
    "pvaccess.MultiChannel(names).putAsDoubleArray(v)": RAW_PUT_ANNOTATION,
    'pvaccess.RpcClient("SR:SVC:ORBIT").invoke(req)': "# Not approvable — refused at runtime",
}


@pytest.mark.parametrize("cs_type", ["epics", "virtual_accelerator", "live_standin"])
def test_the_pvaccess_block_splits_on_the_provider(cs_type):
    """pvaPy speaks both protocols, so the rule names both channels: the CA
    one's puts refused like ``aioca.caput``, the PVA one's under the PVA
    exception, MultiChannel writes refused, and the rpc not approvable."""
    content = _render_template_directly(cs_type, set())
    annotated = {
        line.split("#", 1)[0].strip(): "#" + line.split("#", 1)[1]
        for line in content.splitlines()
        if "#" in line
    }

    assert 'ca = pvaccess.Channel("SR:MAG:QF:01:CURRENT:SP", pvaccess.CA)' in content
    for stem, annotation in PVACCESS_LINES.items():
        assert stem in annotated, f"{cs_type}: pvaccess example missing: {stem!r}"
        assert annotated[stem].strip() == annotation, f"{cs_type}: {stem!r} -> {annotated[stem]!r}"
    prose = " ".join(content.split())
    assert "the split follows the channel, not the library" in prose
    assert "its puts are refused like `aioca.caput`" in prose
    assert "A `MultiChannel` write is refused whichever protocol it speaks" in prose
    # The p4p block above is untouched: still exactly one ``ctxt.put(`` line.
    assert len([line for line in content.splitlines() if line.startswith("ctxt.put(")]) == 1


@pytest.mark.parametrize("cs_type", ["doocs", "tango", "opcua", IN_PROCESS, CUSTOM_TYPE])
def test_non_epics_branches_have_no_pvaccess_lines(cs_type):
    """pvaPy is an EPICS client; naming it elsewhere would describe a guard
    the branch's deployment has no use for."""
    content = _render_template_directly(cs_type, set())

    assert "pvaccess" not in content
    assert "RpcClient" not in content


#: Every section word a direct render is asked about, with the wire's libraries.
CA_TYPES = ("epics", "virtual_accelerator", "live_standin")
NO_WIRE_TYPES = (IN_PROCESS, CUSTOM_TYPE)
LIBRARY_LINES = {
    "ca": "import epics",
    "doocs": "import doocs4py",
    "tango": "import tango",
    "opcua": "from asyncua import Client",
}
GENERIC_LINE = "DO NOT use any direct hardware library calls"


@pytest.mark.parametrize("cs_type", [*CA_TYPES, "doocs", "tango", "opcua", *NO_WIRE_TYPES])
def test_each_transport_renders_exactly_its_block(cs_type):
    """The prohibited block is the one for the wire the connector speaks, and a
    connector with no known wire gets the generic line and no library."""
    content = _render_template_directly(cs_type, set())
    wire = connector_transport(section_for(cs_type))

    for transport, line in LIBRARY_LINES.items():
        if transport == wire:
            assert line in content, f"{cs_type}: missing {line!r}"
        else:
            assert line not in content, f"{cs_type}: names another wire's {line!r}"
    if wire in LIBRARY_LINES:
        assert GENERIC_LINE not in content
    else:
        assert GENERIC_LINE in content


@pytest.mark.parametrize("cs_type", [*CA_TYPES, "doocs", "tango", "opcua", *NO_WIRE_TYPES])
def test_no_rule_names_a_protocol_without_a_connector(cs_type):
    """OPC UA is named only where the connector speaks it; no connector speaks
    LabVIEW, so no render names it."""
    content = _render_template_directly(cs_type, set()).casefold()
    speaks_opcua = connector_transport(section_for(cs_type)) == "opcua"

    for word in ("OPC UA", "OPC-UA", "OPCUA", "asyncua"):
        if speaks_opcua:
            continue
        assert word.casefold() not in content, f"{cs_type}: names {word!r}"
    if speaks_opcua:
        assert "OPC UA".casefold() in content
    assert "LabVIEW".casefold() not in content, f"{cs_type}: names 'LabVIEW'"


@pytest.mark.parametrize(
    ("cs_type", "heading"),
    [
        *((cs_type, "EPICS Channel Access") for cs_type in CA_TYPES),
        ("doocs", "DOOCS"),
        ("tango", "Tango Controls"),
        ("opcua", "OPC UA"),
        *((cs_type, "Control System") for cs_type in NO_WIRE_TYPES),
    ],
)
def test_the_heading_follows_the_wire(cs_type, heading):
    """The heading names the protocol the connector speaks, the served
    simulator and the live stand-in included."""
    content = _render_template_directly(cs_type, set())

    assert content.lstrip().startswith(f"# Control System Connections — {heading}\n")


def test_a_render_without_the_wire_stops():
    """A context that does not say which wire the connector speaks stops the
    render rather than printing lighter rules."""
    template = skill_template(TemplateManager().jinja_env, SKILL_TEMPLATE)

    with pytest.raises(TemplateRuntimeError, match="control_system_transport"):
        template.render(enabled_servers=set())


def test_a_wire_with_no_block_stops():
    """A wire the rule has no block for stops the render and names the wire."""
    template = skill_template(TemplateManager().jinja_env, SKILL_TEMPLATE)

    with pytest.raises(TemplateRuntimeError, match="fieldbus"):
        template.render(control_system_transport="fieldbus", enabled_servers=set())


@pytest.mark.parametrize("cs_type", [*SET_CONTROL_SYSTEM_TYPES, IN_PROCESS])
def test_every_transport_the_seam_returns_has_a_block(cs_type):
    """A transport the connector seam gains without a block here fails this."""
    _render_template_directly(cs_type, set())


def _render_switch_section() -> str:
    """The target-roster piece, whitespace-normalised (the prose is hard-wrapped)."""
    from osprey.agent_runner.build_artifacts.catalog import instruction_pieces

    raw = claude_code.render_piece(
        TemplateManager().jinja_env,
        instruction_pieces().get("target-roster-machines"),
        {"control_system_transport": "ca", "enabled_servers": {"controls"}},
    )
    return " ".join(raw.split())


def test_the_stand_in_is_described_in_the_owner_facing_machine_words():
    """The rule says what the chip and the approval card say: the rehearsal's
    "nothing moves" holds only while the stand-in is actually stood up, and a
    ``standin`` that is not reads as the real machine."""
    content = _render_switch_section()

    assert "**Rehearsal — nothing moves** only while this deployment has actually stood" in content
    assert "shows as **Live — writes move hardware**" in content


def test_the_stand_in_is_no_longer_called_a_live_machine():
    """The retired label words: a rule naming them sends the agent looking for
    a label no surface prints any more."""
    content = _render_switch_section()

    assert "LIVE MACHINE" not in content
    assert "(stand-in)" not in content


# ── The always-on core, the roster piece and the OPC UA refusal ──────────


def _piece_text(name: str, **ctx) -> str:
    """The text the piece *name* contributes for render context *ctx*."""
    from osprey.agent_runner.build_artifacts.catalog import instruction_pieces

    piece = instruction_pieces().get(name)
    assert piece is not None, name
    return claude_code.render_piece(TemplateManager().jinja_env, piece, ctx)


def _words(text: str) -> int:
    return len(text.split())


def test_the_core_is_an_always_on_main_safety_piece_with_a_controls_condition():
    from osprey.agent_runner.build_artifacts.catalog import instruction_pieces, piece_readers

    pieces = instruction_pieces()
    for name in ("control-system-safety", "target-roster"):
        piece = pieces.get(name)
        assert piece.readers == piece_readers("main", "always", ("claude-md",))
        assert piece.condition == "controls-server" and piece.safety, name
    assert pieces.get("control-system-safety").kind == "authored"
    assert pieces.get("target-roster").kind == "generated"
    opcua = pieces.get("opcua-safety")
    assert opcua.readers == piece_readers("everyone", "always", ("claude-md",))
    assert opcua.kind == "authored"
    assert opcua.condition == "opcua-controls" and opcua.safety
    skill = pieces.get("skill-control-system-connections")
    assert skill.readers == piece_readers(
        "main", "on-demand", ("skill:control-system-connections",)
    )
    assert not skill.safety


def test_the_core_holds_the_ruled_essentials_for_any_reader():
    """``osprey.runtime`` only, no raw client by name (OPC UA included), the
    executor's refusal, the write switch, and a pointer to the skill. The core
    reads true for whoever reads it: it never addresses the main session."""
    prose = " ".join(_piece_text("control-system-safety").split())

    assert "Hardware is reached only through the control-system tools" in prose
    assert "the `osprey.runtime` API" in prose
    for library in ("`aioca`", "`p4p`", "`pvaccess`", "`PyTango`", "`doocs4py`", "`asyncua`"):
        assert library in prose, library
    assert "`RAW_CLIENT_WRITE`, even in readwrite runs and after approval" in prose
    assert "Shelled-out commands and `ctypes` are no route either" in prose
    for position in ("**off** refuses every write", "**asked**", "**allowed**"):
        assert position in prose, position
    assert "`never`, `asked` or `allowed`" in prose
    assert 'execution_mode: "readwrite"' in prose
    assert "`control-system-connections` skill" in prose
    assert "no exception applies without it" in prose
    assert "main session" not in prose.lower()


def test_the_core_and_roster_stay_near_the_ruled_size():
    """About 250 words always-on for the main session, roster included."""
    core = _piece_text("control-system-safety")
    roster = _piece_text("target-roster", writes_tier="asked", target_switch_enabled=True)
    assert _words(core) + _words(roster) <= 320


def test_the_roster_renders_the_tier_and_the_machines_only_when_asked():
    assert not _piece_text("target-roster").strip()
    tiered = " ".join(_piece_text("target-roster", writes_tier="never").split())
    assert "This login's tier is `never`" in tiered
    assert "## Which Machine You Are Talking To" not in tiered
    roster = " ".join(_piece_text("target-roster-machines").split())
    assert "`control_target` reports the roster" in roster
    assert "Only `control_target_set`, approval-gated, switches machines" in roster
    assert "A denied channel stays denied on every machine; switching never unlocks it" in roster
    assert "a session may already be switched" in roster
    assert (
        "never infer either from config, an earlier endpoint or a channel that answered" in roster
    )


def test_the_roster_stops_on_an_unknown_tier():
    with pytest.raises(TemplateRuntimeError, match="unknown write tier"):
        _piece_text("target-roster", writes_tier="sometimes")


def test_the_opcua_refusal_is_always_on_for_every_reader_on_opcua():
    from osprey.agent_runner.build_artifacts.catalog import instruction_pieces

    pieces = instruction_pieces()
    opcua = pieces.get("opcua-safety")
    assert pieces.holds(
        opcua, {"enabled_servers": {"controls"}, "control_system_transport": "opcua"}
    )
    assert not pieces.holds(
        opcua, {"enabled_servers": {"controls"}, "control_system_transport": "ca"}
    )
    assert not pieces.holds(opcua, {"enabled_servers": set(), "control_system_transport": "opcua"})
    on_opcua = {"enabled_servers": {"controls"}, "control_system_transport": "opcua"}
    assert opcua in claude_code.helper_everyone_pieces(on_opcua)

    prose = " ".join(_piece_text("opcua-safety").split())
    for library in ("`asyncua`", "`asyncua.sync`", "`opcua`"):
        assert library in prose, library
    assert "at runtime with `RAW_CLIENT_WRITE`, in readwrite runs too" in prose
    assert "`call_method(...)` runs an OPC UA method on the server" in prose
    assert "limits checking cannot apply to it" in prose
    assert "refused at runtime in every readonly run" in prose
    assert "wherever limits checking is enabled" in prose
    assert "`osprey.runtime` has no method call" in prose


def test_main_pieces_stay_off_helpers_and_the_skill_renders_only_with_controls():
    ctx = {"enabled_servers": {"controls"}, "control_system_transport": "ca"}
    names = {p.name for p in claude_code.helper_everyone_pieces(ctx)}
    assert "safety" in names
    assert "control-system-safety" not in names
    assert "target-roster" not in names

    template = skill_template(TemplateManager().jinja_env, SKILL_TEMPLATE)
    assert template.render(control_system_transport="ca", enabled_servers={"controls"}).startswith(
        "---\nname: control-system-connections\n"
    )
    assert not template.render(control_system_transport="ca", enabled_servers=set()).startswith(
        "---"
    )
