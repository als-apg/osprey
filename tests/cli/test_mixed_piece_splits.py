"""Every instruction piece is one of three kinds, and splitting a piece moved no text.

A piece is OSPREY's own words (authored, with named fill-ins at most), text
computed from settings (generated, naming its settings), or absent for a
login because its condition does not hold. A generated piece carries no
prose of its own: every line it writes holds a computed value beside a few
fixed words at most, and it includes no other text.

Nine generated pieces keep prose, each named in :data:`PROSE_IN_GENERATED`:
eight lists whose every entry is a sentence around that entry's values, and
one paragraph with more switches than whole sentences can spell out. Text
several readers share is one piece listing each reader with its position
and its reading time.

The instruction files the pinned deployments render are held to the digests
recorded before the first piece was split
(``golden/instruction_text_pin.json``): a split changes the pieces record
and nothing a session reads.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from osprey.agent_runner.build_artifacts.catalog import (
    PIECE_PLACEHOLDERS,
    PREDICATES,
    InstructionPiece,
    helper_context,
    instruction_pieces,
    join_piece_texts,
)
from osprey.cli.templates.claude_code import _FRONTMATTER, compose_pieces
from osprey.cli.templates.manager import TemplateManager

TEMPLATES = Path(__file__).parents[2] / "src" / "osprey" / "templates" / "claude_code"
GOLDEN = Path(__file__).parent / "golden"

#: The lists whose every entry is a whole sentence of OSPREY's words around
#: that entry's values. Each stays one part made from settings: it has no
#: editor and the screens name the settings it is made from. "OSPREY text
#: repeated per row" would be a fourth kind of part, and there are three.
ENTRY_LISTS: dict[str, str] = {
    "skill-canopy-screens-finding-a-screen-tools": "one line per screen tool",
    "skill-pyaml-tools-views": "one line per pyAML view",
    "skill-pyaml-tools-read-through-pyaml-in-single-pass": "one line per single-pass model",
    "helper-pyat-specialist-models-unloadable": "one line per model pyAT cannot load",
    "helper-channel-finder-middle-layer-terminology-rows": "one table row per device family",
    "helper-channel-finder-hierarchical-terminology-levels": "one line per hierarchy level",
    "helper-channel-finder-hierarchical-terminology-roles": "one line per level role",
    "helper-channel-finder-in-context-terminology-rows": "one table row per device class",
}

#: The made-from-settings parts that keep OSPREY's words because one paragraph
#: carries more switches than whole-sentence cases can spell out: each is one
#: generated part naming its settings.
SWITCHES_PAST_FOUR: dict[str, str] = {
    "skill-setup-mode-config-reference-servers": (
        "the server table: one switch per server, and one inside the phoebus row"
    ),
}

#: Every made-from-settings part that carries prose, named one by one: the
#: eight lists and the one paragraph. A tenth is a part still to split.
PROSE_IN_GENERATED = (
    "skill-canopy-screens-finding-a-screen-tools",
    "skill-pyaml-tools-views",
    "skill-pyaml-tools-read-through-pyaml-in-single-pass",
    "helper-pyat-specialist-models-unloadable",
    "helper-channel-finder-middle-layer-terminology-rows",
    "helper-channel-finder-hierarchical-terminology-levels",
    "helper-channel-finder-hierarchical-terminology-roles",
    "helper-channel-finder-in-context-terminology-rows",
    "skill-setup-mode-config-reference-servers",
)

_STATEMENT = re.compile(r"\{%.*?%\}|\{#.*?#\}", re.S)
_EXPRESSION = re.compile(r"\{\{.*?\}\}", re.S)
_INCLUDE = re.compile(r"\{%-?\s*include\b.*?%\}", re.S)


def _generated() -> list[InstructionPiece]:
    return [p for p in instruction_pieces().all() if p.kind == "generated"]


def _source(piece: InstructionPiece) -> str:
    return _FRONTMATTER.sub("", (TEMPLATES / piece.source).read_text(encoding="utf-8"), count=1)


#: The most fixed words a line of a generated piece carries beside its value.
LABEL_WORDS = 6


def _prose_lines(source: str) -> list[str]:
    """The lines of a template that are prose: an included text, a line of
    words that holds no computed value, or one with more fixed words than a
    label. A line without words (a rule, a table border) is not prose."""
    prose = _INCLUDE.findall(source)
    for line in _STATEMENT.sub("", source).splitlines():
        fixed = re.findall(r"[A-Za-z]{2,}", _EXPRESSION.sub("", line))
        if fixed and (not _EXPRESSION.search(line) or len(fixed) > LABEL_WORDS):
            prose.append(line)
    return prose


def test_every_piece_is_authored_or_generated() -> None:
    kinds = {p.name: p.kind for p in instruction_pieces().all()}
    other = {name: kind for name, kind in kinds.items() if kind not in ("authored", "generated")}
    assert kinds and not other, f"pieces of neither kind: {other}"


def test_the_nine_generated_pieces_that_keep_prose_are_named_one_by_one() -> None:
    assert len(PROSE_IN_GENERATED) == len(set(PROSE_IN_GENERATED)) == 9
    assert set(PROSE_IN_GENERATED) == set(ENTRY_LISTS) | set(SWITCHES_PAST_FOUR)
    assert len(ENTRY_LISTS) == 8 and len(SWITCHES_PAST_FOUR) == 1


def test_no_generated_piece_carries_prose_but_the_nine() -> None:
    carrying = {p.name for p in _generated() if _prose_lines(_source(p))}
    assert carrying == set(PROSE_IN_GENERATED), (
        f"generated pieces with prose of their own: {sorted(carrying - set(PROSE_IN_GENERATED))}; "
        f"listed but carrying none: {sorted(set(PROSE_IN_GENERATED) - carrying)}"
    )


def test_each_of_the_nine_is_one_generated_part_that_names_its_settings() -> None:
    pieces = instruction_pieces()
    for name in PROSE_IN_GENERATED:
        piece = pieces.get(name)
        assert piece is not None and piece.kind == "generated" and piece.settings, name


def test_every_generated_piece_names_a_setting() -> None:
    unnamed = [p.name for p in _generated() if not p.settings]
    assert not unnamed, f"generated pieces naming no setting: {unnamed}"


def test_only_a_generated_piece_names_settings() -> None:
    naming = [p.name for p in instruction_pieces().all() if p.kind == "authored" and p.settings]
    assert not naming, f"authored pieces name their settings through fill-ins: {naming}"


def test_every_fill_in_names_its_setting() -> None:
    assert all(setting.strip() for setting in PIECE_PLACEHOLDERS.values())


def test_every_condition_a_split_moved_into_a_record_is_a_named_predicate() -> None:
    for piece in instruction_pieces().all():
        assert piece.condition is None or piece.condition in PREDICATES, piece.name


_IN_CONTEXT_NO_FACTS = {
    "enabled_agents": ["channel-finder"],
    "channel_finder_mode": "in_context",
    "facility_facts": {"device_classes": {}, "vocabulary": {"roles": {}}},
}
_RING_AND_LINES = [{"periodic": True}, {"periodic": False}, {"periodic": False}]


@pytest.mark.parametrize(
    ("name", "ctx", "held"),
    [
        ("pyaml-measure", {"pyaml_view_present": True, "enabled_servers": {"python"}}, True),
        ("pyaml-measure", {"pyaml_view_present": True, "enabled_servers": set()}, False),
        ("pyaml-measure", {"enabled_servers": {"python"}}, False),
        ("target-switch", {"target_switch_enabled": True, "enabled_servers": {"controls"}}, True),
        ("target-switch", {"target_switch_enabled": True, "enabled_servers": set()}, False),
        ("target-switch", {"enabled_servers": {"controls"}}, False),
        ("helper-roster", {"agents": [{"name": "a", "enabled": False}]}, False),
        ("helper-roster", {"agents": [{"name": "a", "enabled": True}]}, True),
        (
            "logbook-deep-research-sql",
            {"enabled_agents": {"logbook-deep-research"}, "ariel_sql_tool": True},
            True,
        ),
        ("logbook-deep-research-sql", {"enabled_agents": set(), "ariel_sql_tool": True}, False),
        (
            "logbook-search-attachment-view",
            {"enabled_agents": {"logbook-search"}, "ariel_attachment_view": False},
            False,
        ),
        (
            "pyat-line-decks",
            {"enabled_agents": {"pyat-specialist"}, "served_decks": [{"periodic": False}]},
            True,
        ),
        (
            "pyat-no-line-decks",
            {"enabled_agents": {"pyat-specialist"}, "served_decks": [{"periodic": False}]},
            False,
        ),
        (
            "pyat-no-line-decks",
            {"enabled_agents": {"pyat-specialist"}, "served_decks": [{"periodic": True}]},
            True,
        ),
        ("pyat-no-line-decks", {"enabled_agents": set(), "served_decks": []}, False),
        ("bluesky-no-plan-listing", {}, True),
        ("bluesky-no-plan-listing", {"bluesky_plan_index": {"rows": []}}, False),
        ("bluesky-plan-listing-empty", {"bluesky_plan_index": {"rows": []}}, True),
        ("bluesky-plan-listing-empty", {}, False),
        ("bluesky-plan-listing-rows", {"bluesky_plan_index": {"rows": [{"name": "a"}]}}, True),
        ("bluesky-plan-dir-unreadable", {"bluesky_plan_index": {"unreadable_dirs": ["x"]}}, True),
        ("bluesky-plan-dir-unreadable", {}, False),
        ("transport-generic", {"control_system_transport": None}, True),
        ("transport-generic", {"control_system_transport": "in_process"}, True),
        ("transport-generic", {}, False),
        ("transport-protocol", {"control_system_transport": "tango"}, True),
        ("transport-protocol", {"control_system_transport": None}, False),
        ("canopy-no-screens", {"canopy_screen_guide": None}, True),
        (
            "canopy-detail-screens",
            {"canopy_screen_guide": {"screens": [{"sub_screen": True}]}},
            False,
        ),
        (
            "canopy-only-detail-screens",
            {"canopy_screen_guide": {"screens": [{"sub_screen": True}]}},
            True,
        ),
        (
            "canopy-detail-screens",
            {"canopy_screen_guide": {"screens": [{"sub_screen": True}, {"sub_screen": False}]}},
            True,
        ),
        ("settings-draft-offered", {"settings_draft_offered": True}, True),
        ("no-settings-draft", {}, True),
        ("ariel-sql-tool", {"ariel_sql_tool": True}, True),
        ("no-ariel-sql-tool", {"ariel_sql_tool": True}, False),
        ("channel-directory-server", {"enabled_servers": ["channel-directory"]}, True),
        ("channel-directory-server", {"enabled_servers": ["controls"]}, False),
        (
            "channel-directory-channel-finder",
            {"enabled_servers": ["channel-directory"], "enabled_agents": ["channel-finder"]},
            True,
        ),
        ("channel-directory-no-channel-finder", {"enabled_servers": ["channel-directory"]}, True),
        (
            "channel-directory-fleet",
            {"enabled_servers": ["channel-directory"], "channel_directory_fleet": True},
            True,
        ),
        (
            "channel-directory-health-channels",
            {"enabled_servers": ["channel-directory", "controls"], "channel_directory_fleet": True},
            False,
        ),
        (
            "channel-directory-health-channels",
            {"enabled_servers": ["channel-directory", "controls"]},
            True,
        ),
        ("channel-directory-server-page", {"enabled_servers": ["channel-directory"]}, True),
        (
            "channel-finder-hierarchy-levels-left-out",
            {
                "enabled_agents": ["channel-finder"],
                "channel_finder_mode": "hierarchical",
                "channel_finder_hierarchy": {
                    "hierarchy_levels": ["a", "b", "c"],
                    "required_tree_levels": ["a"],
                },
            },
            True,
        ),
        (
            "channel-finder-hierarchy-levels-left-out",
            {
                "enabled_agents": ["channel-finder"],
                "channel_finder_mode": "hierarchical",
                "channel_finder_hierarchy": {"hierarchy_levels": ["a", "b", "c"]},
            },
            False,
        ),
        ("channel-finder-in-context-table", _IN_CONTEXT_NO_FACTS, False),
        (
            "pyat-one-ring-deck-beside-lines",
            {"enabled_agents": ["pyat-specialist"], "served_decks": _RING_AND_LINES},
            True,
        ),
        (
            "pyat-line-decks-beside-rings",
            {"enabled_agents": ["pyat-specialist"], "served_decks": _RING_AND_LINES},
            True,
        ),
        (
            "pyat-one-line-deck-beside-rings",
            {"enabled_agents": ["pyat-specialist"], "served_decks": _RING_AND_LINES},
            False,
        ),
        (
            "pyat-one-ring-deck-beside-lines",
            {"enabled_agents": ["pyat-specialist"], "served_decks": [{"periodic": True}]},
            False,
        ),
    ],
)
def test_the_conditions_the_splits_added(name: str, ctx: dict, held: bool) -> None:
    assert PREDICATES[name](ctx) is held


# ── The join ─────────────────────────────────────────────────────────────


def test_texts_join_with_a_blank_line_and_a_continuation_with_none() -> None:
    joined = join_piece_texts(
        [
            ("tools", None, "- one\n"),
            ("tools-sql", "tools", "- two\n"),
            ("tools-more", "tools", "- three"),
            ("rules", None, "Rules.\n"),
        ]
    )
    assert joined == "- one\n- two\n- three\n\nRules.\n"


def test_an_absent_part_leaves_the_parts_around_it_joined() -> None:
    joined = join_piece_texts(
        [
            ("tools", None, "- one\n"),
            ("tools-sql", "tools", ""),
            ("tools-more", "tools", "- three\n"),
        ]
    )
    assert joined == "- one\n- three\n"


def test_a_continuation_whose_head_is_absent_starts_its_own_text() -> None:
    joined = join_piece_texts(
        [
            ("intro", None, "Intro.\n"),
            ("tools-sql", "tools", "- two\n"),
            ("tools-more", "tools", "- three\n"),
        ]
    )
    assert joined == "Intro.\n\n- two\n- three\n"


# ── The splits ───────────────────────────────────────────────────────────


def _text(names: list[str], ctx: dict) -> str:
    pieces = instruction_pieces()
    placed = [pieces.get(n) for n in names if pieces.holds(pieces.get(n), ctx)]
    return compose_pieces(TemplateManager().jinja_env, placed, ctx)


def test_the_write_tier_is_a_generated_sentence_and_the_machines_an_authored_safety_piece() -> None:
    pieces = instruction_pieces()
    tier, machines = pieces.get("target-roster"), pieces.get("target-roster-machines")
    assert (tier.kind, tier.safety) == ("generated", True)
    assert tier.settings == ("writes_tier", "target_switch_enabled")
    assert (machines.kind, machines.safety, machines.condition) == (
        "authored",
        True,
        "target-switch",
    )
    ctx = {"enabled_servers": {"controls"}, "writes_tier": "asked", "target_switch_enabled": True}
    text = _text(["target-roster", "target-roster-machines"], ctx)
    assert text.startswith(
        "This login's tier is `asked`: the switch goes no further than asked, so a person "
        "approves every write.\n\n## Which Machine You Are Talking To\n"
    )
    off = _text(
        ["target-roster", "target-roster-machines"], {**ctx, "target_switch_enabled": False}
    )
    assert "Which Machine" not in off and off.endswith("approves every write.\n\n")


def test_an_unknown_write_tier_still_stops_the_build() -> None:
    ctx = {"enabled_servers": {"controls"}, "writes_tier": "sometimes"}
    env = TemplateManager().jinja_env
    with pytest.raises(Exception, match="unknown write tier sometimes"):
        compose_pieces(
            env,
            [instruction_pieces().get("target-roster")],
            {**ctx, "fail": _raise},
        )


def _raise(message: str) -> None:
    raise RuntimeError(message)


def test_measurements_is_authored_and_its_condition_sits_on_its_row() -> None:
    piece = instruction_pieces().get("measurements")
    assert (piece.kind, piece.condition) == ("authored", "pyaml-measure")
    assert "{%" not in (TEMPLATES / piece.source).read_text(encoding="utf-8")


def test_the_task_lists_are_authored() -> None:
    assert instruction_pieces().get("workflows").kind == "authored"


def test_the_data_folder_is_a_named_fill_in() -> None:
    piece = instruction_pieces().get("context-management")
    assert piece.kind == "authored"
    assert "{agent_data_root}" in _source(piece)
    text = _text(["context-management"], {"agent_data_root": "var/agent_data"})
    assert "results are saved to `var/agent_data/`" in text


def test_the_helper_roster_is_prose_then_a_generated_list() -> None:
    pieces = instruction_pieces()
    prose, roster = pieces.get("helper-roster"), pieces.get("helper-roster-list")
    assert (prose.kind, roster.kind) == ("authored", "generated")
    assert prose.condition == roster.condition == "helper-roster"
    assert roster.settings == ("enabled_agents",)
    ctx = {
        "agents": [
            {"name": "channel-finder", "enabled": True},
            {"name": "logbook-search", "enabled": False},
        ],
        "agent_brief": lambda agent: f"finds things\nfor {agent['name']}",
    }
    text = _text(["helper-roster", "helper-roster-list"], ctx)
    assert text.endswith(
        "do not attempt their work with your own tools.\n\n"
        "- **channel-finder** — finds things\n  for channel-finder\n"
    )
    assert "logbook-search" not in text


def test_a_switched_tool_line_is_a_part_of_its_own() -> None:
    names = [
        "helper-logbook-deep-research-tools",
        "helper-logbook-deep-research-tools-sql",
        "helper-logbook-deep-research-tools-reading",
        "helper-logbook-deep-research-tools-attachment-view",
    ]
    on = {"enabled_agents": {"logbook-deep-research"}, "ariel_sql_tool": True}
    with_sql = _text(names, on)
    without = _text(names, {**on, "ariel_sql_tool": False})
    line = "- `sql_query` — Read-only SQL for structural queries (counting, grouping, JSONB)\n"
    assert line in with_sql and with_sql.replace(line, "") == without
    assert "\n\n- `browse`" not in with_sql and "attachment_view" not in with_sql
    assert all(instruction_pieces().get(n).kind == "authored" for n in names)


def test_the_element_access_recipe_follows_the_decks_served() -> None:
    names = [
        n
        for n in instruction_pieces().names()
        if n.startswith("helper-pyat-specialist-element-access")
    ]
    assert len(names) == 7
    ring = {"enabled_agents": {"pyat-specialist"}, "served_decks": [{"periodic": True}]}
    line = {"enabled_agents": {"pyat-specialist"}, "served_decks": [{"periodic": False}]}
    assert "lattice4d.get_uint32_index(at.Monitor)" in _text(names, ring)
    assert "Here `lattice` is whichever deck you loaded" not in _text(names, ring)
    assert "lattice.get_uint32_index(at.Monitor)" in _text(names, line)
    assert "Here `lattice` is whichever deck you loaded" in _text(names, line)
    assert _text(names, ring).count("```") == _text(names, line).count("```") == 4


def _skill(prefix: str, ctx: dict) -> str:
    return _text([n for n in instruction_pieces().names() if n.startswith(prefix)], ctx)


_CONNECTIONS = "skill-control-system-connections"


@pytest.mark.parametrize(
    ("transport", "heading", "present", "absent"),
    [
        (
            "ca",
            "EPICS Channel Access",
            ["import aioca", "pvAccess (PVA)", "RAW_CLIENT_WRITE`, in"],
            [],
        ),
        ("doocs", "DOOCS", ["import doocs4py", "RAW_CLIENT_WRITE`, in"], ["pvAccess (PVA)"]),
        ("opcua", "OPC UA", ["asyncua.sync", "`call_method(...)` runs"], ["pvAccess (PVA)"]),
        (None, "Control System", ["DO NOT use any direct hardware"], ["RAW_CLIENT_WRITE`, in"]),
    ],
)
def test_the_transport_picks_its_own_prohibited_calls(
    transport: str | None, heading: str, present: list[str], absent: list[str]
) -> None:
    ctx = {"control_system_transport": transport}
    names = [
        n
        for n in instruction_pieces().names()
        if n.startswith(_CONNECTIONS)
        and "-write-operations" not in n
        and "choosing" not in n
        and "measurements" not in n
    ]
    text = _text(names, ctx)
    assert text.startswith(f"# Control System Connections — {heading}\n")
    assert all(line in text for line in present) and not any(line in text for line in absent)
    assert all(instruction_pieces().get(n).kind == "authored" for n in names)


def test_a_transport_without_rules_still_stops_the_build() -> None:
    from jinja2 import TemplateRuntimeError

    with pytest.raises(TemplateRuntimeError, match="no rule block for transport epics"):
        _text([_CONNECTIONS], {"control_system_transport": "epics"})


def test_a_computed_fill_in_is_filled_from_the_context() -> None:
    from osprey.facility.views.channel_finder import ABSENT

    absent = _text(
        ["helper-channel-finder-hierarchical-absent"],
        {"enabled_agents": {"channel-finder"}, "channel_finder_mode": "hierarchical"},
    )
    assert absent.startswith(f"### `{ABSENT}` options\n")
    decks = {
        "enabled_agents": {"pyat-specialist"},
        "served_decks": [
            {"periodic": True, "path": "ring.m"},
            {"periodic": False, "path": "line.m", "model": "bts", "twiss_in": {"beta": [1, 2]}},
        ],
    }
    ring = _text(["helper-pyat-specialist-ring-recipe"], decks)
    assert 'at.load_lattice("ring.m")' in ring
    line = _text(["helper-pyat-specialist-single-pass-entrance"], decks)
    assert 'at.load_lattice("line.m")' in line and '"beta": np.array([1, 2])' in line
    assert '"alpha": np.array()' in line


def test_the_pyaml_arguments_name_the_kinds_that_take_them() -> None:
    facts = {
        "measurement_models": {
            "sr": {"kinds": {"orm": {"corrector_roles": ["h"]}, "tune": {"takes_by": True}}},
        }
    }
    text = _skill(
        "skill-pyaml-tools-measure-through-pyaml-measure",
        {"facility_facts": facts, "pyaml_view_present": True, "enabled_servers": {"python"}},
    )
    assert "for `orm` only; omit for every corrector." in text
    assert "; `tune` only; omit for magnet." in text
    bare = {"measurement_models": {"sr": {"kinds": {"orm": {}}}}}
    text = _skill("skill-pyaml-tools-measure-through-pyaml-measure", {"facility_facts": bare})
    assert "`correctors`" not in text and "  - `by`" not in text and "`modulation`" in text


def test_a_switch_inside_a_sentence_is_one_whole_sentence_per_case() -> None:
    rules = "skill-logbook-deep-research-important-rules"
    with_sql = _skill(rules, {"ariel_sql_tool": True})
    without = _skill(rules, {"ariel_sql_tool": False})
    assert "+ semantic (+ SQL when applicable).\n" in with_sql
    assert "+ semantic.\n" in without and "SQL" not in without
    step = "skill-setup-mode-diagnostic-protocol-container"
    drafts = _skill(step, {"settings_draft_offered": True})
    plain = _skill(step, {})
    assert drafts.endswith("waiting in their tray, and stop.\n")
    assert plain == (
        "Inside a container image there is nothing to apply here: hand the operator the "
        "list of changes from Step 4 and stop.\n"
    )
    pieces = instruction_pieces()
    assert all(
        pieces.get(n).kind == "authored" and pieces.get(n).condition
        for n in (f"{rules}-search-sql", f"{rules}-search", step, f"{step}-drafts")
    )


def test_the_build_adds_the_blank_lines_a_text_file_cannot_end_in() -> None:
    from osprey.agent_runner.build_artifacts.catalog import joined_piece_text

    pieces = instruction_pieces()
    none = pieces.get("skill-canopy-screens-the-screens-none")
    assert none.blank_lines_after == 2
    text = _skill("skill-canopy-screens-the-screens", {"canopy_screen_guide": {"screens": []}})
    assert text.endswith("for what CANOPY serves now.\n\n\n")
    assert joined_piece_text(none, "  \n") == "  \n"


def test_the_plan_listing_is_authored_around_generated_rows() -> None:
    head = "skill-bluesky-plans-the-plans-this-deployment"
    index = {
        "rows": [{"name": "scan", "description": "Scans.", "writes": True, "provenance": "shipped"}]
    }
    text = _skill(head, {"bluesky_plan_index": index})
    assert "|------|\n| `scan` | Scans. | yes | shipped |\n\nTier is" in text
    missing = _skill(head, {})
    assert "This build recorded no plan listing." in missing and "| Plan |" not in missing
    assert instruction_pieces().get(f"{head}-rows").kind == "generated"


_SINGLE_PASS = {
    "enabled_servers": ["controls"],
    "facility_facts": {"models": [{"name": "LTB", "served": True, "periodic": False}]},
}


@pytest.mark.parametrize(
    ("extra", "lattice", "pyat"),
    [
        ({}, False, False),
        ({"shown_panels": ["lattice"], "app_read_tools": {"lattice": ["twiss"]}}, True, False),
        ({"enabled_agents": ["pyat-specialist"]}, False, True),
        (
            {
                "enabled_agents": ["pyat-specialist"],
                "shown_panels": ["lattice"],
                "app_read_tools": {"lattice": ["twiss"]},
            },
            True,
            True,
        ),
    ],
)
def test_the_single_pass_sentence_is_one_whole_sentence_per_case(
    extra: dict, lattice: bool, pyat: bool
) -> None:
    text = _skill("single-pass-models", {**_SINGLE_PASS, **extra})
    assert text.count("\n") == 1 and text.startswith("`LTB`: what a served single-pass model")
    assert ("the Lattice tools `twiss`, which read its tables" in text) is lattice
    assert ("do not delegate it to **pyat-specialist**" in text) is pyat
    assert _skill("single-pass-models", {**_SINGLE_PASS, "enabled_servers": []}) == ""


def test_the_directory_rule_picks_one_way_to_tell_a_server_is_alive() -> None:
    base = {"enabled_servers": ["channel-directory"], "channel_directory_tools": ["a", "b"]}
    plain = _skill("control-system-directory", base)
    assert "Its tools: `a`, `b`.\n\n- Check the curated channels first.\n- Directory" in plain
    assert "open the server page" in plain and "server_fleet" not in plain
    fleet = _skill("control-system-directory", {**base, "channel_directory_fleet": True})
    assert "`server_fleet`" in fleet and "open the server page" not in fleet
    assert _skill("control-system-directory", {"enabled_servers": ["controls"]}) == ""


def test_the_levels_a_selection_may_leave_out_close_their_paragraph() -> None:
    ctx = {
        "enabled_agents": ["channel-finder"],
        "channel_finder_mode": "hierarchical",
        "channel_finder_hierarchy": {
            "hierarchy_levels": ["a", "b", "c", "d"],
            "required_tree_levels": ["d"],
        },
    }
    text = _skill("helper-channel-finder-hierarchical-levels", ctx)
    assert text.startswith("### Step 1: Understand the hierarchy\n\n\n- **hierarchy_levels**")
    assert text.endswith("read its options too. Only `a`, `b` and `c` may be left out.\n")


def test_the_pyat_deck_sentences_agree_with_the_deck_count() -> None:
    decks = [
        {"model": "SR", "path": "sr", "periodic": True},
        {"model": "LTB", "path": "l", "periodic": False},
    ]
    ctx = {"enabled_agents": ["pyat-specialist"], "served_decks": decks, "simulator_dir": "s"}
    text = _skill("helper-pyat-specialist-models", ctx)
    assert "apply to the periodic\ndeck `SR` only.\nThe single-pass deck `LTB` follows" in text
    assert "`s/decks/`:\n\n- `SR`: `sr` (periodic)\n- `LTB`: `l` (single-pass)\n\nLoad" in text


def test_the_timezone_text_is_authored_and_the_build_ends_it_with_a_blank_line() -> None:
    piece = instruction_pieces().get("timezone")
    assert piece.kind == "authored" and piece.blank_lines_after == 1
    text = _skill("timezone", {"system_timezone": "Europe/Berlin"})
    assert "The facility timezone is **Europe/Berlin**." in text
    assert text.endswith("in this timezone.\n\n")


# ── Text several readers share ───────────────────────────────────────────

_LOGBOOK_LOGIN = {"enabled_servers": {"ariel"}, "enabled_agents": set(), "facility_name": "Lab"}


def _logbook_role(**switches: bool) -> str:
    return _skill("logbook-assistant", {**_LOGBOOK_LOGIN, **switches})


def test_the_logbook_role_is_authored_and_its_switched_lines_are_parts_of_their_own() -> None:
    pieces = instruction_pieces()
    parts = [p for p in pieces.all() if p.name.startswith("logbook-assistant")]
    assert len(parts) == 24 and all(p.kind == "authored" and p.condition for p in parts)
    assert "You are a logbook research assistant for Lab." in _logbook_role()
    bare, full = _logbook_role(), _logbook_role(ariel_sql_tool=True, ariel_attachment_view=True)
    for line, part in (
        ("- `sql_query` — Read-only SQL", "logbook-assistant-tools-sql"),
        (
            "- `attachment_view` — Look at one logbook picture",
            "logbook-assistant-tools-attachment-view",
        ),
        ("- **Never invent SQL columns or table names**", "logbook-assistant-confinement-sql"),
    ):
        assert line in full and line not in bare, part
        assert _source(pieces.get(part)).startswith(line), part
    # The picture search is one whole sentence per case, never a fragment.
    assert "matched by their pictures, then open it with\n  `attachment_view`.\n" in full
    assert "contains image matched by their pictures.\n- **Browse**" in bare
    assert "attachment_view" not in bare and "sql_query" not in bare


def test_the_logbook_research_rules_are_one_text_for_the_helpers_and_the_skill() -> None:
    from osprey.cli.templates.claude_code import bundled_skill_text, helper_body_text

    env = TemplateManager().jinja_env
    ctx = {"enabled_agents": {"logbook-search"}, "ariel_attachment_view": True}
    pieces = instruction_pieces()
    helper = helper_body_text(env, "logbook-search", ctx)
    skill = bundled_skill_text(env, "logbook-deep-research", ctx)
    assert "\n## Pictures and Logbook Content\n\n- If capabilities()" in helper
    assert "\n### Pictures and Logbook Content\n\n- If capabilities()" in skill
    for name in (
        "helper-logbook-attachments",
        "helper-logbook-attachments-view",
        "helper-logbook-attachments-content",
        "helper-logbook-attachments-caption",
    ):
        body = _source(pieces.get(name))
        assert helper.count(body) == skill.count(body) == 1, name
    # The reply rule is the helpers' alone, and the next phase follows the rules in the skill.
    reply = _source(pieces.get("helper-logbook-attachments-hand-back"))
    assert reply in helper and reply not in skill
    assert "- A truncated caption is complete in entry_get.\n\n\n---\n\n## Phase 3" in skill
    off = bundled_skill_text(env, "logbook-deep-research", {"ariel_attachment_view": False})
    assert "attachment_view" not in off and "- Entry text, captions" in off


def test_the_graph_terminology_is_one_text_at_each_helpers_own_place() -> None:
    from osprey.cli.templates.claude_code import helper_body_text

    env = TemplateManager().jinja_env
    ctx = {
        "enabled_agents": {"channel-finder", "facility-knowledge-graph"},
        "channel_finder_mode": "graph",
    }
    body = _source(instruction_pieces().get("helper-graph-terminology"))
    graph = helper_body_text(env, "facility-knowledge-graph", ctx)
    finder = helper_body_text(env, "channel-finder", ctx)
    snapshot = "<!-- osprey:graph-snapshot"
    assert graph.count(body) == finder.count(body) == 1
    assert graph.index("## Knowledge Graph Terminology") < graph.index(body) < graph.index(snapshot)
    assert (
        finder.index(snapshot)
        < finder.index("## Channel Database Terminology")
        < finder.index(body)
    )
    # A channel finder in another paradigm reads none of it.
    other = helper_context({**ctx, "channel_finder_mode": "hierarchical"}, "channel-finder")
    placed = instruction_pieces().placed("helper:channel-finder", other)
    assert "helper-graph-terminology" not in {piece.name for piece in placed}


# ── Nothing a session reads moved ────────────────────────────────────────


def test_no_instruction_file_moved_through_the_splits() -> None:
    pin = json.loads((GOLDEN / "instruction_text_pin.json").read_text(encoding="utf-8"))["files"]
    golden = json.loads((GOLDEN / "person_layer_baseline.json").read_text(encoding="utf-8"))
    now = {
        f"{deployment}/{path}": digest
        for deployment, entry in golden["deployments"].items()
        for path, digest in entry["files"].items()
    }
    moved = sorted(path for path, digest in pin.items() if now.get(path) != digest)
    assert not moved, f"instruction files that no longer render as before the splits: {moved[:8]}"
    assert pin
