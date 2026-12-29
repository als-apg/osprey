"""The file-backed paradigms' terminology tables are rendered from the build's facts.

The terminology parts of three modes —
``_pieces/channel-finder/terminology-{hierarchical,in-context,middle-layer}*`` — tell the channel-finder subagent what a facility's devices are called. A
framework prompt cannot know a facility's vocabulary, and a wrong device token
returns no rows and no error, so the rows have one source: the device classes
the build writes into ``data/facility_facts.json``, read into the render context
as ``facility_facts``. This file holds the three file-backed paradigms to that:

* every alias of every class the facts carry reaches the table, read from the
  same file the render reads rather than spelled out;
* the in_context and hierarchical tables name only what their view writes:
  classes, places and signals, never a group id, and the roles rows list the
  signals the records' ``role`` gives each role;
* every family the middle-layer table names is a family the middle-layer
  index lists under that System;
* no paradigm other than the middle layer, and no facts page, names a
  middle-layer word;
* a build that holds no device class gets the one-line statement saying so, and
  no device token at all — never a quiet fallback to the demo machine's words;
* the parts' sources carry none of the tokens and name no config key, so the
  only route into a rendered prompt is the facts; and
* no terminology part names a protocol word, with the demo facts
  or with none.

The guards run against the terminology section alone. The rest of
``channel-finder.md.j2`` carries its own paradigm prose; slicing keeps this
file's failures about this file's subject.
"""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path
from typing import Any

import pytest
import yaml

from osprey.cli.templates.claude_code import (
    EVERYONE_MARKER,
    _middle_layer_families,
    build_claude_code_context,
    framework_helper_text,
)
from osprey.cli.templates.manager import TemplateManager
from osprey.facility.views.channel_finder import hierarchical_document, middle_layer_families
from osprey.facility.views.facts import FACTS_FILE, zero_source_facts
from osprey_facility import FACILITY_FILE
from osprey_facility.records import FacilityRecords
from tests._preset_data import bundle_source_root
from tests._vocabulary import PROTOCOL_WORDS, facility_strings, mask_facility_text


def _create_project(manager: TemplateManager, facts: Path | None, **kwargs) -> Path:
    """``create_project`` plus the steps a real build takes next.

    A build renders the framework template, overlays the resolved profile's
    ``config:`` block onto the result, stamps ``.osprey-manifest.json``, writes
    the facility's facts and regenerates ``.claude/`` from the finished project.
    These fixtures render from a bundle rather than from a profile, so they
    overlay the preset ``osprey init`` pairs with that bundle and copy in the
    facts file *facts* (none: the project holds no facts file, which the render
    reads as a facility with no sources), with the facility file of the render
    that wrote it when that render holds one.
    """
    from osprey.cli.build_profile import resolve_build_profile
    from osprey.utils.config_writer import config_update_fields

    bundle = kwargs.setdefault("data_bundle", "demo")
    preset = bundle.replace("_", "-")
    kwargs.setdefault("repo_root", bundle_source_root(bundle))
    project = manager.create_project(**kwargs)
    profile, _preset_dir = resolve_build_profile(None, preset=preset)
    config_update_fields(project / "config.yml", profile.config)
    manager.generate_manifest(
        project, kwargs["project_name"], preset, {}, artifacts=kwargs.get("artifacts")
    )
    if facts is not None:
        (project / "data").mkdir(exist_ok=True)
        shutil.copyfile(facts, project / "data" / FACTS_FILE)
        # The facts record each pyAML view the build wrote; the render reads them.
        views = facts.parent / "pyaml"
        if views.is_dir():
            shutil.copytree(views, project / "data" / "pyaml")
        facility = facts.parent.parent / FACILITY_FILE
        if facility.is_file():
            shutil.copyfile(facility, project / FACILITY_FILE)
    # The build's last render, and the one that ships: `create_project` wrote
    # `.claude/` before the preset's block and the facts landed.
    manager.regenerate_claude_code(project)
    return project


#: What a non-middle-layer table row says about a class, by paradigm.
_CLASS_CELL = {
    "in_context": "channels of {name} devices",
    "hierarchical": "`class` level: `{name}`",
}

#: The middle layer's words, which only its own paradigm speaks.
_MIDDLE_LAYER_WORDS = re.compile(r"\b(famil(y|ies)|Famil(y|ies)|field|Field|subfield|SubField)\b")

#: Name tokens a role row never routes on: the records' ``role`` says it.
_ROLE_TOKENS = re.compile(r"\b(RB|ReadBack|SP|Setpoint|Set|Control|Monitor)\b")

#: The paradigms whose terminology table is a partial in the template tree. The
#: ``graph`` paradigm derives its vocabulary from the seeded store instead, and
#: is guarded by ``tests/cli/test_channel_finder_graph_tools.py``.
FILE_BACKED_MODES = ("hierarchical", "in_context", "middle_layer")

_TEMPLATE_ROOT = (
    Path(__file__).resolve().parents[2] / "src/osprey/templates/claude_code/claude/agents"
)

#: Where the file-backed modes' terminology parts live.
_PIECE_ROOT = _TEMPLATE_ROOT / "_pieces" / "channel-finder"


def _mode_source(mode: str) -> str:
    """Every terminology part of *mode*, authored and generated, as one source text."""
    parts = sorted(_PIECE_ROOT.glob(f"terminology-{mode.replace('_', '-')}*"))
    assert parts, f"no terminology parts for {mode}"
    return "\n".join(path.read_text(encoding="utf-8") for path in parts)


#: Every terminology part, as the Jinja environment names it: the channel
#: finder's own parts, and the graph terminology both graph helpers read.
PARTIALS = (
    *(
        f"claude_code/claude/agents/_pieces/channel-finder/{path.name}"
        for path in sorted(_PIECE_ROOT.glob("terminology-*"))
    ),
    "claude_code/claude/agents/_pieces/facility-knowledge-graph/terminology.md",
    "claude_code/claude/agents/_shared/graph-terminology.md",
)

#: Device tokens of the demo machine. None may appear as literal template text,
#: and none may reach a render whose build holds no device class.
FORBIDDEN_TOKENS = ("DCCT", "BCM", "BPM", "HCM", "VCM", "QF", "QD", "TC", "VGC", "CCG")

#: The statement a render whose build holds no device class carries instead of rows.
ZERO_CLASS_LINE = "This facility's build holds no device class."

#: What the table says about where its rows come from.
FROM_THE_BUILD = "read from this facility's build"

_SECTION_HEADING = "## Channel Database Terminology"


def _demo_facts_path(built: Any) -> Path:
    """The facts file of the session's demo build."""
    return built.build_dir / "data" / FACTS_FILE


def _device_classes(project_dir: Path) -> dict[str, dict[str, Any]]:
    """The device classes the render read, from the project's own facts file."""
    facts = json.loads((project_dir / "data" / FACTS_FILE).read_text(encoding="utf-8"))
    classes: dict[str, dict[str, Any]] = facts["device_classes"]
    assert classes, "the demo build's facts carry no device class"
    return classes


def _terminology_section(project_dir: Path) -> str:
    """The rendered terminology section, without the rest of the agent file."""
    text = (project_dir / ".claude" / "agents" / "channel-finder.md").read_text(encoding="utf-8")
    start = text.find(_SECTION_HEADING)
    assert start != -1, "the rendered channel finder has no terminology section"
    rest = text[start + len(_SECTION_HEADING) :]
    end = re.search(r"(?m)^## ", rest)
    assert end, "the terminology section is no longer followed by a heading; re-derive the slice"
    return _SECTION_HEADING + rest[: end.start()]


def _forbidden_hits(text: str) -> list[str]:
    """Which of the demo device tokens appear in *text*, word-bounded.

    Word boundaries keep ``TC`` from matching inside ``MATCH`` and ``QF`` from
    matching inside a longer family token, so a hit is a real device token
    rather than a substring of ordinary prose.
    """
    return [token for token in FORBIDDEN_TOKENS if re.search(rf"\b{token}\b", text)]


def _own_text(path: Path) -> str:
    """A rendered helper's own text: everything before the text every reader is given."""
    return path.read_text(encoding="utf-8").split(EVERYONE_MARKER, 1)[0]


def _project(
    tmp_path: Path, name: str, mode: str, facts: Path | None
) -> tuple[TemplateManager, Path]:
    """A demo project in *mode*, rendered the way the CLI renders one."""
    manager = TemplateManager()
    project_dir = _create_project(
        manager,
        facts,
        project_name=name,
        output_dir=tmp_path,
        data_bundle="demo",
        context={"channel_finder_mode": mode, "deploy_services": True},
    )
    return manager, project_dir


# ---------------------------------------------------------------------------
# With device classes: the rows are the facts'
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mode", FILE_BACKED_MODES)
def test_every_alias_and_class_reaches_the_table(tmp_path, built_demo, mode):
    """The table's content is the build's facts, class by class.

    Derived rather than spelled: the expectation is read from the facts file the
    render reads, so a facility that gains a class gains a row here too and this
    test cannot drift from the table it guards.
    """
    _manager, project_dir = _project(
        tmp_path, f"cf-vocab-{mode}", mode, _demo_facts_path(built_demo)
    )
    section = _terminology_section(project_dir)
    # The middle-layer index files and names its families itself.
    indexed = middle_layer_families(FacilityRecords(built_demo.facility))
    backticked = set(re.findall(r"`([^`]+)`", section))

    for name, entry in _device_classes(project_dir).items():
        for alias in entry["aliases"]:
            assert f'"{alias}"' in section, f"{mode}: alias {alias!r} of class {name} is missing"
        if mode == "middle_layer":
            assert f"(class {name})" in section or f"Class {name}:" in section, (
                f"{mode}: class {name} has no row"
            )
            for _system, family in indexed.get(name, []):
                assert f"`{family}`" in section, (
                    f"{mode}: family {family} of class {name} is missing"
                )
        else:
            assert _CLASS_CELL[mode].format(name=name) in section, (
                f"{mode}: class {name} has no row"
            )
            named = backticked & set(entry["groups"])
            assert named == set(), f"{mode}: the table names the group ids {sorted(named)}"


#: One family in a middle-layer ``Family:`` cell, and the System it is qualified with.
_FAMILY_TOKEN = re.compile(r"`(?P<family>[^`]+)`(?: \(System (?P<system>[^)]+)\))?")


def test_every_middle_layer_family_cell_names_a_family_of_the_index(tmp_path, built_demo):
    """A ``Family:`` cell names what ``list_families`` returns for that System.

    The facts keep each group's id as authored; the middle-layer index files a
    group under the System of each member and names it there. A token
    the server never returns sends the agent to a family that does not exist,
    so each token is looked up in the index the middle-layer view writes for
    the same facility, under the System the cell names, or under the one
    System the class's families sit in.
    """
    from osprey.facility.views.channel_finder import middle_layer_document

    index, _left_out, _by_address = middle_layer_document(FacilityRecords(built_demo.facility))
    listed = {
        system: {family for family in node if not family.startswith("_")}
        for system, node in index.items()
        if isinstance(node, dict)
    }
    indexed = middle_layer_families(FacilityRecords(built_demo.facility))
    _manager, project_dir = _project(
        tmp_path, "cf-ml-families", "middle_layer", _demo_facts_path(built_demo)
    )
    section = _terminology_section(project_dir)

    cells = re.findall(r"\| Family: (.+?) \(class (\w+)\) \|", section)
    assert cells
    assert {name for _cell, name in cells} == set(indexed)
    for cell, name in cells:
        tokens = [(m["family"], m["system"]) for m in _FAMILY_TOKEN.finditer(cell)]
        assert len(tokens) == len(indexed[name]), f"class {name}: {cell}"
        for family, system in tokens:
            if system is None:
                (system,) = {system for system, _family in indexed[name]}
            assert family in listed[system], (
                f"class {name}: {family!r} is no family of System {system}"
            )


@pytest.mark.parametrize("mode", FILE_BACKED_MODES)
def test_a_class_with_no_group_or_alias_still_has_a_row(tmp_path, mode):
    """A class with no alias is still a row, named by the class itself.

    A facility-added class can carry no device yet, and a class's devices can
    sit in no group; either way the row names the class. The middle-layer row
    sends the agent to names and descriptions instead of to a family that does
    not exist.
    """
    facts = zero_source_facts({"code": "lab", "name": "lab", "description": None})
    facts["device_classes"] = {"Spare": {"count": 0, "aliases": [], "groups": []}}
    facts_path = tmp_path / FACTS_FILE
    facts_path.write_text(json.dumps(facts), encoding="utf-8")

    _manager, project_dir = _project(tmp_path, f"cf-spare-{mode}", mode, facts_path)
    section = _terminology_section(project_dir)

    expected = {
        "in_context": "| Spare | channels of Spare devices (0);",
        "hierarchical": "| Spare | `class` level: `Spare` (0 devices) |",
        "middle_layer": "| Spare | Class Spare: no family holds its devices;",
    }
    assert expected[mode] in section
    assert ZERO_CLASS_LINE not in section


@pytest.mark.parametrize("mode", FILE_BACKED_MODES)
def test_the_table_says_it_was_read_from_the_build(tmp_path, built_demo, mode):
    """An operator reading the prompt is told where the vocabulary came from."""
    _manager, project_dir = _project(
        tmp_path, f"cf-provenance-{mode}", mode, _demo_facts_path(built_demo)
    )
    section = _terminology_section(project_dir)

    assert FROM_THE_BUILD in section
    assert ZERO_CLASS_LINE not in section
    # The routing rows are the paradigm's own guidance, not vocabulary.
    assert '| "readback" / "monitor"' in section
    assert '| "setpoint" / "control"' in section


def _hierarchical_keys(tree: dict[str, Any]) -> set[str]:
    """Every node key at every depth of a generated hierarchical tree."""
    keys: set[str] = set()
    for key, node in tree.items():
        if key.startswith("_"):
            continue
        keys.add(key)
        if isinstance(node, dict):
            keys |= _hierarchical_keys(node)
    return keys


def test_the_hierarchical_table_names_only_what_the_tree_holds(tmp_path, built_demo):
    """Every backticked token of the table is a level, an option, a leaf or a leaf's signal."""
    facility = built_demo.facility
    document = hierarchical_document(FacilityRecords(facility))
    levels = [level["name"] for level in document["hierarchy"]["levels"]]
    keys = _hierarchical_keys(document["tree"])
    classes = {str(device["class"]) for device in facility["devices"] if device.get("class")}
    # A signal two channels of one device share under one role keys its leaves by address.
    signals = {str(channel["signal"]) for channel in facility["channels"] if channel.get("signal")}
    _manager, project_dir = _project(
        tmp_path, "cf-tree-hierarchical", "hierarchical", _demo_facts_path(built_demo)
    )
    section = _terminology_section(project_dir)
    table = section[: section.index("### Hierarchy Conventions")]

    def in_tree(token: str) -> bool:
        if token in levels or token == "-" or token in classes or token in keys:
            return True
        if token in signals:
            return True
        return any(key.startswith(f"{token}:") for key in keys)

    tokens = re.findall(r"`([^`]+)`", table)
    assert tokens
    assert [token for token in tokens if not in_tree(token)] == []
    sentence = re.search(r"top to bottom,\s+are (.+?)\.\n", table, re.DOTALL)
    assert sentence
    assert re.findall(r"`([^`]+)`", sentence.group(1)) == levels


def test_the_hierarchical_table_never_names_a_level_the_hierarchy_dropped(tmp_path, built_demo):
    """A level word only places holding no channel carry stays out of the table.

    The facts' ``place_levels`` gains ``building`` and a named ``HALL`` place
    of that level, as a rack tree beside the ring would add; ``hierarchy_levels``
    does not, so neither the level sentence nor a place row names it.
    """
    document = hierarchical_document(FacilityRecords(built_demo.facility))
    levels = [level["name"] for level in document["hierarchy"]["levels"]]
    facts = json.loads(_demo_facts_path(built_demo).read_text(encoding="utf-8"))
    assert facts["hierarchy_levels"] == levels[: -len(("class", "device", "leaf"))]
    facts["place_levels"] = ["building", *facts["place_levels"]]
    facts["places"] = [
        {**facts["places"][0], "id": "HALL", "level": "building", "names": ["equipment hall"]},
        *facts["places"],
    ]
    build_data = tmp_path / "build" / "data"
    build_data.mkdir(parents=True)
    (build_data / FACTS_FILE).write_text(json.dumps(facts), encoding="utf-8")
    facility = built_demo.build_dir / FACILITY_FILE
    if facility.is_file():
        shutil.copyfile(facility, build_data.parent / FACILITY_FILE)

    _manager, project_dir = _project(
        tmp_path, "cf-tree-racks", "hierarchical", build_data / FACTS_FILE
    )
    section = _terminology_section(project_dir)

    assert "building" not in section
    assert "equipment hall" not in section
    sentence = re.search(r"top to bottom,\s+are (.+?)\.\n", section, re.DOTALL)
    assert sentence
    assert re.findall(r"`([^`]+)`", sentence.group(1)) == levels


@pytest.mark.parametrize("mode", ("in_context", "hierarchical"))
def test_role_rows_come_from_the_records_roles(tmp_path, built_demo, mode):
    """Each role row lists exactly the signals the records give that role."""
    facts = json.loads(_demo_facts_path(built_demo).read_text(encoding="utf-8"))
    used = facts["vocabulary"]
    _manager, project_dir = _project(
        tmp_path, f"cf-roles-{mode}", mode, _demo_facts_path(built_demo)
    )
    section = _terminology_section(project_dir)

    assert used["roles"]
    for role in used["roles"]:
        row = next((line for line in section.splitlines() if f"{role} signal" in line), None)
        assert row is not None, f"{mode}: no row for the role {role}"
        expected = sorted(name for name, entry in used["signals"].items() if role in entry["roles"])
        listed = [token for token in re.findall(r"`([^`]+)`", row) if token != "leaf"]
        assert listed == expected
    assert _ROLE_TOKENS.search(section) is None


@pytest.mark.parametrize("mode", ("in_context", "hierarchical", "graph"))
def test_no_middle_layer_word_outside_the_middle_layer_mode(tmp_path, built_demo, mode):
    """The agent outside the middle-layer paradigm is told about the facility in OSPREY's words."""
    _manager, project_dir = _project(
        tmp_path, f"cf-words-{mode}", mode, _demo_facts_path(built_demo)
    )
    rendered = _own_text(project_dir / ".claude" / "agents" / "channel-finder.md")

    hit = _MIDDLE_LAYER_WORDS.search(rendered)
    assert hit is None, f"{mode}: the channel finder names {hit.group(0)!r}"
    for path in ("data/facility_facts.md", ".claude/agents/facility-knowledge-graph.md"):
        text = _own_text(built_demo.build_dir / path)
        hit = _MIDDLE_LAYER_WORDS.search(text)
        assert hit is None, f"{path} names {hit.group(0)!r}"


def test_the_middle_layer_mode_leaves_the_other_sources_in_product_words(
    built_demo,
):
    """The middle-layer arm is the defended view; the facts and other partials stay clean."""
    page = (built_demo.build_dir / "data/facility_facts.md").read_text(encoding="utf-8")
    assert _MIDDLE_LAYER_WORDS.search(page) is None
    for mode in ("in_context", "hierarchical"):
        source = _mode_source(mode)
        assert _MIDDLE_LAYER_WORDS.search(source) is None, f"terminology parts of {mode}"


def test_a_cell_names_each_family_as_the_index_files_it_under_each_system():
    """A group whose id does not start with its members' System keeps its id there.

    ``M/QUAD`` has members on Systems ``M`` and ``N``: the index files it as
    ``QUAD`` under ``M`` and as ``M/QUAD`` under ``N``, so the cell names both,
    each with its System. ``MAG/QF`` sits on System ``M`` and keeps its id.
    ``M/ALL``, a group without ``signals``, is a family too: ``ALL`` under ``M``.
    """
    facility = {
        "places": [{"id": "M", "level": "machine"}, {"id": "N", "level": "machine"}],
        "devices": [
            {"id": "M/Q1", "class": "Quadrupole", "place": "M"},
            {"id": "N/Q1", "class": "Quadrupole", "place": "N"},
            {"id": "M/S1", "class": "Sextupole", "place": "M"},
        ],
        "groups": [
            {"id": "M/QUAD", "members": ["M/Q1", "N/Q1"], "signals": {"SP": "the setpoint"}},
            {"id": "MAG/QF", "members": ["M/S1"], "signals": {"SP": "the setpoint"}},
            {"id": "M/ALL", "members": ["M/Q1", "M/S1"]},
        ],
        "channels": [
            {"id": f"{device}:SP", "on": {"device": device}} for device in ("M/Q1", "N/Q1", "M/S1")
        ],
    }

    assert _middle_layer_families(facility) == {
        "Quadrupole": [
            {"name": "ALL", "system": "M"},
            {"name": "QUAD", "system": "M"},
            {"name": "M/QUAD", "system": "N"},
        ],
        "Sextupole": [{"name": "ALL", "system": None}, {"name": "MAG/QF", "system": None}],
    }


# ---------------------------------------------------------------------------
# With no device class: one honest line, and no borrowed vocabulary
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mode", FILE_BACKED_MODES)
def test_a_build_with_no_device_class_renders_the_zero_class_line(tmp_path, mode):
    """With no class in the facts the table says so, and names no device at all."""
    _manager, project_dir = _project(tmp_path, f"cf-silent-{mode}", mode, None)

    section = _terminology_section(project_dir)
    assert ZERO_CLASS_LINE in section
    assert _forbidden_hits(section) == [], (
        f"{mode}: a render whose build holds no device class still names device "
        "tokens — the demo machine's vocabulary has leaked into the prompt"
    )
    # The paradigm's own routing guidance is not vocabulary, and stays; the
    # role rows of the other paradigms come from the records, and there are none.
    if mode == "middle_layer":
        assert '| "readback" / "monitor" |' in section
    else:
        assert '"readback"' not in section


def test_no_device_class_leaves_no_device_token_anywhere_in_the_prompt(tmp_path):
    """The guard covers the agent's whole own text, not only its terminology table.

    A subagent reads the file top to bottom, so a token the table no longer
    claims is still a token the agent will try, and a family that does not
    exist here returns no rows and no error. The text every reader is given,
    after :data:`EVERYONE_MARKER`, is the main session's identity and safety
    text, guarded where it is authored, not here.
    """
    _manager, project_dir = _project(tmp_path, "cf-whole-file", "middle_layer", None)

    rendered = _own_text(project_dir / ".claude" / "agents" / "channel-finder.md")
    assert _forbidden_hits(rendered) == [], (
        "the rendered channel-finder prompt names device tokens the build's facts did not put there"
    )


# ---------------------------------------------------------------------------
# The sources
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "source_path",
    [
        _TEMPLATE_ROOT / "channel-finder.md.j2",
        *sorted(_PIECE_ROOT.iterdir()),
    ],
    ids=lambda path: path.name,
)
def test_the_agent_source_spells_no_device_token(source_path):
    """The agent's row and its pieces are sources of tokens exactly like the partials."""
    source = source_path.read_text(encoding="utf-8")
    assert _forbidden_hits(source) == [], (
        f"{source_path.name} spells a device token itself. The vocabulary has "
        "one source — the build's facts, through `facility_facts`."
    )


@pytest.mark.parametrize("mode", FILE_BACKED_MODES)
def test_the_partial_source_spells_no_device_token_and_no_config_key(mode):
    """Tokens may only arrive through the facts, never as template text."""
    source = _mode_source(mode)
    assert _forbidden_hits(source) == [], (
        f"the terminology parts of {mode} spell a device token themselves. The vocabulary "
        "has one source — the build's facts, through `facility_facts`."
    )
    assert "`facility." not in source, f"the terminology parts of {mode} name a config key"


@pytest.mark.parametrize("partial", PARTIALS)
@pytest.mark.parametrize("facts_of", ("demo", "zero classes"))
def test_no_partial_names_a_protocol_word(built_demo, partial, facts_of):
    """The rendered partial says "channel" and "channel address", whatever the facts."""
    facts = zero_source_facts({"code": "lab", "name": "lab", "description": None})
    facility: dict[str, Any] = {}
    if facts_of == "demo":
        facts = json.loads(_demo_facts_path(built_demo).read_text(encoding="utf-8"))
        facility = built_demo.facility

    rendered = (
        TemplateManager()
        .jinja_env.get_template(partial)
        .render(facility_facts=facts, middle_layer_families=_middle_layer_families(facility))
    )
    rendered = mask_facility_text(
        rendered, facility_strings(facts, _middle_layer_families(facility))
    )

    assert PROTOCOL_WORDS.search(rendered) is None, (
        f"{partial} with the {facts_of} facts names {PROTOCOL_WORDS.search(rendered).group(0)!r}"
    )


@pytest.mark.parametrize("mode", FILE_BACKED_MODES)
def test_the_scaffold_render_equals_the_builds_agent_file(tmp_path, built_demo, mode):
    """``osprey scaffold diff agents/channel-finder`` finds nothing to report.

    The scaffold command renders the agent template from
    ``build_claude_code_context``, assembles it as the build places a helper
    (:func:`framework_helper_text`) and diffs it against the file on disk, so
    the two renders must agree byte for byte, terminology table included.
    """
    manager, project_dir = _project(
        tmp_path, f"cf-scaffold-{mode}", mode, _demo_facts_path(built_demo)
    )
    config = yaml.safe_load((project_dir / "config.yml").read_text(encoding="utf-8"))

    ctx = build_claude_code_context(manager.template_root, manager.jinja_env, project_dir, config)
    rendered = manager.jinja_env.get_template("claude_code/claude/agents/channel-finder.md.j2")

    placed = framework_helper_text(
        project_dir,
        ".claude/agents/channel-finder.md",
        rendered.render(**ctx),
        manager.jinja_env,
        ctx,
    )
    assert (
        placed.encode("utf-8")
        == (project_dir / ".claude" / "agents" / "channel-finder.md").read_bytes()
    )


#: The opening each consumer of the graph terminology reads before the shared body:
#: the graph helper's structural one, and the channel finder's.
_GRAPH_TERMINOLOGY_OPENINGS = {
    True: ("facility-knowledge-graph", "helper-facility-knowledge-graph-terminology"),
    False: ("channel-finder", "helper-channel-finder-graph-terminology"),
}
#: The one body both consumers read.
_GRAPH_TERMINOLOGY_BODY = "helper-graph-terminology"


def _graph_terminology(structural: bool) -> str:
    """The graph terminology as one consumer reads it: its opening, then the shared body."""
    from osprey.agent_runner.build_artifacts.catalog import instruction_pieces
    from osprey.cli.templates.claude_code import compose_pieces

    helper, opening = _GRAPH_TERMINOLOGY_OPENINGS[structural]
    catalog = instruction_pieces()
    order = catalog.order(f"helper:{helper}")
    assert order.index(_GRAPH_TERMINOLOGY_BODY) == order.index(opening) + 1, order
    pieces = [catalog.get(opening), catalog.get(_GRAPH_TERMINOLOGY_BODY)]
    return compose_pieces(TemplateManager().jinja_env, pieces, {})


@pytest.mark.parametrize("structural", (False, True))
def test_the_graph_partial_states_names_places_and_routes(structural):
    """The graph terminology, in both of its consumers' branches.

    Names on places, devices and channels match whole-entry by the one rule
    string; class synonyms keep ``CONTAINS`` but only over ``(c:Class)``; both
    place relationships are listed with their direction; a device is told from
    a place by ``deviceId``, not by ``rawType``; and no facility device kind or
    protocol word is spelled in the text.
    """
    from osprey.services.graph_store.prompt_snapshot import RECORD_NAME_MATCH_RULE
    from tests._vocabulary import hardcoded_vocabulary_hits

    rendered = _graph_terminology(structural)

    assert f"`{RECORD_NAME_MATCH_RULE}`" in rendered
    assert "`(d)-[:LOCATEDIN]->(p)`" in rendered
    assert "`(p)-[:PARTOF]->(parent)`" in rendered
    assert "`deviceId IS NOT NULL`" in rendered
    assert "`placePath IS NOT NULL AND deviceId IS NULL`" in rendered
    assert "A query that means devices keeps" not in rendered
    assert "`ANY(l IN c.altLabel WHERE toLower(l) CONTAINS $term)`" in rendered
    sentences = re.split(r"(?<=[.;])\s+|\n\s*\n|\n(?=\s*[-|*])", rendered)
    unscoped = [
        s
        for s in sentences
        if "altLabel" in s and "CONTAINS" in s and not re.search(r"\(\w*:Class\b", s)
    ]
    assert unscoped == []
    generic = [s for s in sentences if "CONTAINS $term" in s and "altLabel" not in s]
    assert generic and all("description" in s.lower() for s in generic), generic
    assert hardcoded_vocabulary_hits(rendered) == []
    assert PROTOCOL_WORDS.search(rendered) is None


#: The four things the agent text must say about relations and claims.
RELATION_RULES = (
    "Symmetric types are queried undirected",
    "`(a)-[:CABLEDTO]-(b)`",
    "Plain edges never cross a disputed fact",
    "A device can have two `LOCATEDIN`",
    "carrying the device's `placePath`",
    "A `:Claim` node holds the evidence",
)


@pytest.mark.parametrize("structural", (False, True))
def test_the_graph_partial_states_the_relation_rules(structural):
    """Relation edges, their twins, groups and claims, in both branches."""
    from osprey.facility.views.graph import RELATION_PREDICATES

    rendered = _graph_terminology(structural)

    for rule in RELATION_RULES:
        assert rule in rendered, rule
    flat = " ".join(rendered.split())
    assert "each backed by a `:Claim` node" not in flat
    assert "Claim nodes follow the corpus's `facility_graph.claims` setting" in flat
    assert "Group membership is `HASMEMBER`, not a claim" in flat
    for predicate in RELATION_PREDICATES.values():
        assert f"`{predicate.upper()}`" in rendered, predicate
    for shape in (
        "`(a)-[:POWEREDBYCONTESTED]->(b)`",
        "`(g:Group)-[:HASMEMBER]->(d)`",
        "`(c:Claim)-[:CLAIMSUBJECT]->(a)`",
        "`(c:Claim)-[:CLAIMOBJECT]->(b)`",
        "`(c:Claim)-[:CONTESTS]->(rival:Claim)`",
    ):
        assert shape in rendered, shape


def test_the_channel_finder_names_the_resolved_place():
    source = (_PIECE_ROOT / "graph.md").read_text(encoding="utf-8")
    prose = " ".join(source.split())
    assert "A device can have two `LOCATEDIN`" in prose
    assert "the place carrying the device's `placePath`" in prose
