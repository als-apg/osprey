"""MCP tool: facility_description.

Returns the facility description the build placed in this login's instructions
(the ``facility`` row of the instruction-pieces record) and the build's
generated facts page (data/facility_facts.md: the place tree with device
counts, device classes with their aliases and groups, the signals and roles
the channels use, models and channel count) so sub-agents can understand
facility-specific context, terminology, and operational details.
"""

import json
import logging
from pathlib import Path

from fastmcp.exceptions import ToolError

from osprey.mcp_server.errors import make_error
from osprey.mcp_server.workspace.server import mcp
from osprey_connectors.workspace import resolve_config_path

logger = logging.getLogger("osprey.mcp_server.tools.facility_description")


def _read_page(path: Path) -> str | None:
    """Read one page of the project.

    Args:
        path: The page's file.

    Returns:
        The page's text, or ``None`` when the project holds no such file.
    """
    try:
        return path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return None


def _facility_piece(project_root: Path) -> tuple[str | None, str | None]:
    """The facility description the build recorded for this login.

    Args:
        project_root: The render root, where the build writes the record.

    Returns:
        ``(text, target)``: the description's filled text and the deployment
        file it is edited in, or ``(None, None)`` when the record is missing,
        has no ``facility`` row, or the piece is not present for this login.
    """
    from osprey.cli.build_persistence import FACILITY_RULE_NAME, read_pieces_record

    record = read_pieces_record(project_root)
    if record is None:
        return None, None
    for row in record.get("pieces", []):
        if row.get("name") == FACILITY_RULE_NAME:
            body = row.get("body") or ""
            if not row.get("present") or not body.strip():
                return None, None
            return body, row.get("target")
    return None, None


@mcp.tool()
async def facility_description() -> str:
    """Get facility description and context.

    Returns the hand-written facility description (the operator's guidance:
    systems, terminology and operational context) as the build placed it in
    this login's instructions, and the facts page the build generates in
    data/facility_facts.md (identity, the place tree with device counts,
    device classes with their aliases and groups, the signals and roles the
    channels use, models and channel count).

    Returns:
        JSON with ``facility_description`` (the hand-written text, or null),
        ``generated`` (the facts page's text, or null) and ``source`` (where
        each is edited), or an error envelope if neither is found.
    """
    try:
        from osprey.cli.build_persistence import PIECES_RECORD_FILENAME
        from osprey.facility.views.facts import FACTS_PAGE

        project_root = resolve_config_path().parent
        generated_source = f"data/{FACTS_PAGE}"

        content, target = _facility_piece(project_root)
        generated = _read_page(project_root / "data" / FACTS_PAGE)

        if content is None and generated is None:
            return make_error(
                "not_found",
                f"No facility description in this build's instructions and no {generated_source}",
                [
                    f"Run `osprey build` to write {generated_source} and {PIECES_RECORD_FILENAME}.",
                    "Describe the facility's systems, terminology and operational "
                    "context in agent/rules/facility.md of the deployment repository, "
                    "then rebuild.",
                ],
            )

        return json.dumps(
            {
                "facility_description": content,
                "generated": generated,
                "source": {
                    "facility_description": target,
                    "generated": generated_source,
                },
            }
        )

    except ToolError:
        raise
    except Exception as exc:
        logger.exception("facility_description failed")
        return make_error(
            "internal_error",
            f"Failed to read facility description: {exc}",
            ["Check that the build's instruction-pieces record and data/ are readable."],
        )
