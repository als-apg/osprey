"""The ARIEL tool surface is documented and classified wherever it is named.

The live tool names come from the same walker the classification drift test
uses — the FastMCP singleton after every tool module is imported, with its
``list_tools`` middleware run — and never from ``create_server()``. Each name
must then appear in the three places a reader or the permission layer looks:

- ``docs/source/reference/contracts/ariel.rst`` — the tool contract table;
- the ``logbook-assistant`` rule — the agent's tool surface, read as the sources of
  its head and every part, so a row in a conditional part still counts;
- ``FRAMEWORK_SERVERS["ariel"].permissions_allow`` — for every read tool, that
  is every tool not routed through ``permissions_ask``.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from osprey.agent_runner.build_artifacts.catalog import InstructionPiece, instruction_pieces
from osprey.cli.templates.claude_code import compose_pieces
from osprey.cli.templates.manager import TemplateManager
from osprey.registry.mcp import FRAMEWORK_SERVERS
from tests.registry.test_tool_classification_drift import _registered_tool_names

_REPO_ROOT = Path(__file__).resolve().parents[3]
_CONTRACT_RST = _REPO_ROOT / "docs" / "source" / "reference" / "contracts" / "ariel.rst"
_MCP_SERVERS_RST = _REPO_ROOT / "docs" / "source" / "architecture" / "mcp-servers.rst"
_TEMPLATES = _REPO_ROOT / "src" / "osprey" / "templates" / "claude_code"
#: The logbook login's rule: its head piece and the parts named after it.
_RULE = "logbook-assistant"

_ARIEL = FRAMEWORK_SERVERS["ariel"]


@pytest.fixture(scope="module")
def live_tools() -> set[str]:
    return _registered_tool_names(_ARIEL.module)


def _rst_literals(path: Path) -> set[str]:
    return set(re.findall(r"``([a-z_]+)``", path.read_text(encoding="utf-8")))


def _rule_pieces() -> list[InstructionPiece]:
    """The rule's head and every part, in placement order."""
    pieces = [p for p in instruction_pieces().all() if p.name.startswith(f"{_RULE}-")]
    assert pieces, f"the {_RULE} rule has no parts"
    return [instruction_pieces().get(_RULE), *pieces]


def _piece_source(piece: InstructionPiece) -> str:
    return (_TEMPLATES / piece.source).read_text(encoding="utf-8")


def _rule_source() -> str:
    """The sources of the rule's head and every part, whatever their conditions."""
    return "\n".join(_piece_source(piece) for piece in _rule_pieces())


def _rule_text(**switches: bool) -> str:
    """The rule as the logbook login composes it with *switches* set."""
    ctx = {
        "enabled_servers": {"ariel"},
        "enabled_agents": set(),
        "facility_name": "Test Facility",
        "ariel_attachment_view": True,
        "ariel_sql_tool": True,
        **switches,
    }
    catalog = instruction_pieces()
    placed = [piece for piece in _rule_pieces() if catalog.holds(piece, ctx)]
    return compose_pieces(TemplateManager().jinja_env, placed, ctx)


def _md_literals(text: str) -> set[str]:
    return set(re.findall(r"(?<!`)`([a-z_]+)`(?!`)", text))


def test_walker_sees_attachment_view(live_tools):
    """The default-on view switch leaves ``attachment_view`` in the walked surface."""
    assert "attachment_view" in live_tools
    assert "hybrid_search" in live_tools


def test_every_live_tool_is_in_the_contract_table(live_tools):
    missing = live_tools - _rst_literals(_CONTRACT_RST)
    assert not missing, f"contracts/ariel.rst does not name: {sorted(missing)}"


def test_every_live_tool_is_in_the_mcp_servers_page(live_tools):
    missing = live_tools - _rst_literals(_MCP_SERVERS_RST)
    assert not missing, f"architecture/mcp-servers.rst does not name: {sorted(missing)}"


def test_every_live_tool_is_in_the_agent_template(live_tools):
    missing = live_tools - _md_literals(_rule_source())
    assert not missing, f"the {_RULE} rule does not name: {sorted(missing)}"


def test_every_read_tool_is_allowed_without_asking(live_tools):
    read_tools = live_tools - set(_ARIEL.permissions_ask)
    missing = read_tools - set(_ARIEL.permissions_allow)
    assert not missing, f"read tools missing from permissions_allow: {sorted(missing)}"


def test_agent_template_carries_no_literal_tool_count():
    """A count goes stale the moment a tool is added; the list itself is the count."""
    text = _rule_source()
    assert not re.search(r"\b\d+\s+ARIEL\s+MCP\s+tools\b", text)


@pytest.mark.parametrize(
    ("row", "flag", "condition"),
    [
        pytest.param(
            "attachment_view",
            "ariel_attachment_view",
            "logbook-login-attachment-view",
            id="attachment_view-on-the-view-switch",
        ),
        pytest.param(
            "sql_query",
            "ariel_sql_tool",
            "logbook-login-sql",
            id="sql_query-on-the-readonly-login",
        ),
    ],
)
def test_optional_tool_row_is_conditional_on_its_switch(row, flag, condition):
    """The rule's row for an optional tool sits in a part placed by that tool's own switch."""
    line = f"- `{row}`"
    holders = [piece for piece in _rule_pieces() if line in _piece_source(piece)]
    assert len(holders) == 1, [piece.name for piece in holders]
    assert holders[0].condition == condition
    assert line in _rule_text(**{flag: True})
    assert line not in _rule_text(**{flag: False})


def test_contract_documents_the_view_switch():
    """The view-off rule is stated in the contract next to ``attachment_view``."""
    text = _CONTRACT_RST.read_text(encoding="utf-8")
    assert "ariel.attachments.view.enabled" in text
    for key in ("attachment_count", "matched_attachment_ids", "viewable"):
        assert f"``{key}``" in text


def _record_section() -> str:
    """The contract page's section on screen and tool records."""
    text = _CONTRACT_RST.read_text(encoding="utf-8")
    _, _, rest = text.partition("Screen and tool records\n---")
    section, _, _ = rest.partition("\nAttachment summaries\n---")
    assert section and rest != section, "the section's title or the one after it changed"
    return section


def test_contract_names_every_part_of_a_record():
    """Each part ``entry_screen_record`` serves, for a screen and for a tool."""
    from osprey.mcp_server.ariel.tools.screen_record import PARTS_OF

    section = _record_section()
    missing = [
        part for parts in PARTS_OF.values() for part in parts if f"``{part}``" not in section
    ]
    assert not missing, f"the record section does not name: {missing}"


def test_contract_documents_the_open_draft_and_its_refusals():
    section = _record_section()
    for key in ("add_to_open_draft", "no_open_draft", "too_many", "source", "curve_count"):
        assert f"``{key}``" in section


@pytest.mark.parametrize(
    "source",
    [
        "claude/agents/_pieces/logbook-search/tools.md",
        "claude/agents/_pieces/logbook-deep-research/tools-reading.md",
        "claude/rules/_parts/logbook-assistant-tools-browse.md",
    ],
)
def test_the_record_row_covers_a_logged_tool(source):
    """The agents that read records are told what a tool's record holds, not a screen's only."""
    lines = (_TEMPLATES / source).read_text(encoding="utf-8").splitlines()
    (row,) = [line for line in lines if line.startswith("- `entry_screen_record`")]
    for term in ("logged screen", "logged tool", "`source`", "`open_tool`"):
        assert term in row


def test_the_offer_table_is_the_registry_declaration():
    """Each server offer predicate gates the tools one registry ctx key declares."""
    from osprey.mcp_server.ariel import server

    by_key: dict[str, set[str]] = {}
    for tool, offer in _ARIEL.optional_tools.items():
        by_key.setdefault(offer.key, set()).add(tool)

    assert sorted(map(sorted, by_key.values())) == sorted(
        sorted(tools) for tools, _offered in server._TOOL_OFFERS
    )
    assert all(offer.default for offer in _ARIEL.optional_tools.values())
    assert not set(_ARIEL.optional_tools) & set(_ARIEL.permissions_ask)
