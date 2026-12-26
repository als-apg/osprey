"""A served single-pass model's questions go to its served channels.

For every simulated model whose path does not close, the facts page lists the
``served_quantities`` record as a table: the quantity, the channel address and
the s source of each entry, a BPM's ``bpm_phase_advance`` accepted as its phase
and its absolute ``bpm_phase`` not. The main session's one line sends questions
about what such a model serves to channel reads and, beside a shown Lattice
panel, to the Lattice tools; it renders whether or not the pyat-specialist
exists, and names that agent only to keep these questions away from it. The
specialist is told the same quantities are readings. A render serving no
single-pass model renders neither the table nor the line.
"""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path
from typing import Any

import pytest
from tests._builds import FRAMEWORK_CHECKS
from tests._facility_file import write_facility_v4
from tests._helper_text import helper_text
from tests.facility._pyaml_trees import built_document, measured_tree

from osprey import repo_layout
from osprey.cli.templates.claude_code import config_derived_context
from osprey.cli.templates.manager import TemplateManager
from osprey.facility.views.facts import (
    FACTS_FILE,
    facts_document,
    render_facts_page,
    zero_source_facts,
)
from osprey_facility import TEXTURE
from osprey_facility.records import FacilityRecords

pytestmark = [pytest.mark.slow]

PYORBIT_FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "pyorbit_machine"
# The main session's one line on served single-pass models.
CLAUDE_MD = "single-pass-models"
PYAT = "claude_code/claude/agents/pyat-specialist.md.j2"
SECTION = "served single-pass model"
LATTICE_TOOLS = (
    "mcp__lattice__lattice_state",
    "mcp__lattice__lattice_result",
    "mcp__lattice__lattice_export",
)
LATTICE_READS = {"tools": {"read": ["lattice_state", "lattice_result", "lattice_export"]}}
LATTICE_PANEL = {
    "web": {"panels": {"lattice": {"enabled": True}}},
    "apps": {"lattice": LATTICE_READS},
}
HIDDEN_PANEL = {
    "web": {"panels": {"lattice": {"enabled": False}}},
    "apps": {"lattice": LATTICE_READS},
}


@pytest.fixture(scope="module")
def pyorbit_facts(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """The facts of the pyorbit fixture, serving its line beside texture."""
    from osprey_facility.build import build_facility

    root = tmp_path_factory.mktemp("pyorbit-guidance")
    facility_dir = root / repo_layout.entry("facility").path
    shutil.copytree(PYORBIT_FIXTURE, facility_dir)
    document = build_facility(facility_dir, project_name="served", extra_checks=FRAMEWORK_CHECKS)
    return facts_document(FacilityRecords(document), ["LINE", TEXTURE])


@pytest.fixture(scope="module")
def pyat_line(tmp_path_factory: pytest.TempPathFactory) -> tuple[dict[str, Any], dict[str, Any]]:
    """The facility document and facts of a pyat ring beside a served pyat line."""
    document, _ = built_document(tmp_path_factory.mktemp("pyat-guidance"), measured_tree())
    names = [str(model["name"]) for model in document.get("models", [])]
    return document, facts_document(FacilityRecords(document), names)


def _render_root(root: Path, facts: dict[str, Any], facility: dict[str, Any]) -> Path:
    (root / "data").mkdir()
    (root / "data" / FACTS_FILE).write_text(json.dumps(facts), encoding="utf-8")
    write_facility_v4(root, {key: value for key, value in facility.items() if key != "schema"})
    return root


def _brief(root: Path, config: dict[str, Any] | None = None) -> tuple[str, dict[str, Any]]:
    """The CLAUDE.md of the render at *root*, and its context."""
    from osprey.registry.mcp import resolve_agents, resolve_servers

    config = config or {}
    ctx = {
        "project_root": str(root),
        "current_python_env": "/usr/bin/python3",
        "agent_data_root": "_agent_data",
        "facility_name": "Test Facility",
        "facility_permissions": {},
        **config_derived_context(config, root),
    }
    ctx["servers"] = resolve_servers(config, ctx)
    ctx["agents"] = resolve_agents(config, ctx, resolved_servers=ctx["servers"])
    ctx["enabled_servers"] = {s["name"] for s in ctx["servers"] if s["enabled"]}
    ctx["enabled_agents"] = {a["name"] for a in ctx["agents"] if a["enabled"]}
    text = _rule_text(CLAUDE_MD, ctx)
    return _body(text), ctx


def _rule_text(rule: str, ctx: dict) -> str:
    """The rule's text as the build composes it: its head and the parts whose conditions hold."""
    from osprey.agent_runner.build_artifacts.catalog import instruction_pieces
    from osprey.cli.templates.claude_code import compose_pieces

    pieces = instruction_pieces()
    named = [n for n in pieces.names() if n == rule or n.startswith(f"{rule}-")]
    placed = [pieces.get(n) for n in named if pieces.holds(pieces.get(n), ctx)]
    return compose_pieces(TemplateManager().jinja_env, placed, ctx)


def _body(text: str) -> str:
    """A piece's text without its frontmatter, which is its page entry."""
    return re.sub(r"\A---\n.*?\n---\n", "", text, count=1, flags=re.S)


def _section(text: str) -> str:
    assert SECTION in text
    return text


def _rows(page: str, model: str) -> dict[str, list[str]]:
    """The served-quantities table of *model* on *page*, by channel address."""
    table = page.split(f"### Served quantities of `{model}`")[1].split("\n## ")[0]
    rows = {}
    for line in table.splitlines():
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        if line.startswith("| ") and cells[1].startswith("`"):
            rows[cells[1].strip("`")] = cells
    return rows


def test_the_pyorbit_facts_page_tables_every_served_quantity(
    pyorbit_facts: dict[str, Any],
) -> None:
    page = render_facts_page(pyorbit_facts)

    assert "| Quantity | Channel | s source | Accepted |" in page
    assert f"### Served quantities of `{TEXTURE}`" not in page
    rows = _rows(page, "LINE")
    assert set(rows) == {entry["address"] for entry in pyorbit_facts["served_quantities"]["LINE"]}
    for entry in pyorbit_facts["served_quantities"]["LINE"]:
        quantity, _, s_source, accepted = rows[entry["address"]]
        assert quantity == entry["quantity"]
        if entry["quantity"].startswith("bpm_"):
            assert s_source == f"device s {entry['s']} m"
        else:
            assert s_source == "`LN:BEAM:S`"
        assert accepted == ("no" if entry["quantity"] == "bpm_phase" else "yes")


def test_the_facts_page_takes_phase_advance_as_the_phase(pyorbit_facts: dict[str, Any]) -> None:
    page = render_facts_page(pyorbit_facts)
    rows = _rows(page, "LINE")

    assert rows["LN:BPM1:PHASE:ADVANCE"][0::3] == ["bpm_phase_advance", "yes"]
    assert rows["LN:BPM1:PHASE"][0::3] == ["bpm_phase", "no"]
    assert "its absolute `bpm_phase` is not accepted as a phase" in page


def test_a_pyorbit_only_brief_routes_served_quantities_without_the_specialist(
    tmp_path: Path, pyorbit_facts: dict[str, Any]
) -> None:
    root = _render_root(tmp_path, pyorbit_facts, {})
    text, ctx = _brief(root)

    assert "pyat-specialist" not in ctx["enabled_agents"]
    assert "pyat-specialist" not in text
    section = _section(text)
    assert "`LINE`" in section
    assert TEXTURE not in section
    assert "`data/facility_facts.md`" in section
    assert "reading those channels" in section
    assert "its phase advance, the quantity bpm_phase_advance" in section
    for tool in LATTICE_TOOLS:
        assert tool not in section


def test_a_shown_lattice_panel_adds_the_lattice_tools(
    tmp_path: Path, pyorbit_facts: dict[str, Any]
) -> None:
    root = _render_root(tmp_path, pyorbit_facts, {})
    text, ctx = _brief(root, LATTICE_PANEL)

    assert ctx["shown_panels"] == ["lattice"]
    assert ctx["app_read_tools"] == {"lattice": list(LATTICE_TOOLS)}
    section = _section(text)
    for tool in LATTICE_TOOLS:
        assert tool in section


def test_a_hidden_lattice_panel_offers_no_lattice_tool(
    tmp_path: Path, pyorbit_facts: dict[str, Any]
) -> None:
    root = _render_root(tmp_path, pyorbit_facts, {})
    text, ctx = _brief(root, HIDDEN_PANEL)

    assert ctx["shown_panels"] == []
    for tool in LATTICE_TOOLS:
        assert tool not in _section(text)


def test_a_pyat_line_brief_keeps_its_questions_from_the_specialist(
    tmp_path: Path, pyat_line: tuple[dict[str, Any], dict[str, Any]]
) -> None:
    document, facts = pyat_line
    (line,) = [m["name"] for m in facts["models"] if m["simulated"] and m["periodic"] is False]
    root = _render_root(tmp_path, facts, document)
    text, ctx = _brief(root)

    assert "pyat-specialist" in ctx["enabled_agents"]
    section = _section(text)
    assert f"`{line}`" in section
    assert "do not delegate it to **pyat-specialist**" in section
    rings = [m["name"] for m in facts["models"] if m["periodic"] is True]
    assert rings
    for ring in rings:
        assert f"`{ring}`" not in section
    page = render_facts_page(facts)
    assert {row[0] for row in _rows(page, line).values()} == {"bpm_x", "bpm_y"}
    # The specialist itself is told the served quantities are readings.
    from osprey.cli.templates.manager import TemplateManager

    helper = helper_text(TemplateManager().jinja_env, "pyat-specialist", ctx)
    assert f"`{line}`" in helper
    assert "is a reading, not a computation" in helper
    assert "the quantity bpm_phase_advance" in helper


def test_a_ring_render_carries_neither_the_table_nor_the_section(tmp_path: Path) -> None:
    facts = zero_source_facts({"code": "demo", "name": "demo", "description": None})
    facts["models"] = [
        {"name": "SR", "engine": "pyat", "simulated": True, "solve": None, "periodic": True}
    ]
    root = _render_root(tmp_path, facts, {})
    text, _ = _brief(root)

    assert SECTION not in text
    assert "### Served quantities" not in render_facts_page(facts)


def test_a_brief_without_facts_renders_no_section() -> None:
    text = _body(_rule_text(CLAUDE_MD, {"agents": []}))

    assert SECTION not in text
