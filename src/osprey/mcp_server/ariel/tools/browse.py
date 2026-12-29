"""MCP tools: browse + filter_options — browse and filter logbook entries.

PROMPT-PROVIDER: Tool docstrings are static prompts visible to Claude Code.
  Future: source from FrameworkPromptProvider.get_logbook_search_prompt_builder()
  Facility-customizable: filter field descriptions, source system examples
"""

import json
import logging
from typing import Any

from fastmcp.exceptions import ToolError

from osprey.mcp_server.ariel.server import make_error, mcp, parse_date_filters
from osprey.mcp_server.ariel.server_context import get_ariel_context
from osprey.mcp_server.ariel.tools.search_envelope import serialize_page
from osprey.services.ariel_search.filters import EntryFilter

logger = logging.getLogger("osprey.mcp_server.ariel.tools.browse")


@mcp.tool()
async def browse(
    page_size: int = 20,
    start_date: str | None = None,
    end_date: str | None = None,
    author: str | None = None,
    source_system: str | None = None,
    channel: str | None = None,
) -> str:
    """Browse recent logbook entries with optional filtering.

    Returns the most recent N entries, optionally filtered by date range,
    author, source system, or a channel shown on a logged screen. Does not support offset pagination — use
    date filters to navigate through history.

    Args:
        page_size: Number of entries to return (default 20, max 100).
        start_date: Filter entries after this ISO-8601 date.
        end_date: Filter entries up to this ISO-8601 date or time; a bare date
            includes that whole day.
        author: Filter by author name (exact match — use ``filter_options``
            for the spelling).
        source_system: Filter by source system (exact match).
        channel: Keep entries with a screen record that lists this channel
            (full name, exact and case-sensitive).

    Returns:
        JSON with entries and total_count.
    """
    try:
        registry = get_ariel_context()
        service = await registry.service()

        page_size = max(1, min(page_size, 100))

        parsed_start, parsed_end = parse_date_filters(start_date, end_date)

        filters: dict[str, Any] = {"author": author, "source_system": source_system}
        if channel is not None and channel.strip():
            filters["entry_filter"] = EntryFilter(channels=(channel.strip(),))

        # The filters go into the query rather than over its result: a
        # post-filter can only narrow the page the query already returned, so a
        # corpus larger than page_size loses the author's older entries and the
        # count describes a different set from the entries beside it.
        entries = await service.repository.search_by_time_range(
            start=parsed_start,
            end=parsed_end,
            limit=page_size,
            **filters,
        )

        total_count = await service.repository.count_entries(
            start=parsed_start,
            end=parsed_end,
            **filters,
        )

        config = registry.config
        entries_out = await serialize_page(
            entries, config, service.repository, text_limit=config.entry_text.listing_chars
        )

        return json.dumps(
            {
                "entries": entries_out,
                "returned": len(entries_out),
                "total_count": total_count,
            },
            default=str,
        )

    except ToolError:
        raise
    except Exception as exc:
        logger.exception("browse failed")
        return make_error(
            "internal_error",
            f"Browse failed: {exc}",
            ["Check ARIEL database connectivity."],
        )


@mcp.tool()
async def filter_options(
    field: str = "authors",
) -> str:
    """Get distinct values for a filterable field.

    Useful for discovering available authors or source systems
    before filtering with browse or keyword_search/semantic_search.

    Args:
        field: Field to get options for — "authors" or "source_systems".

    Returns:
        JSON with field name and list of options.
    """
    try:
        registry = get_ariel_context()
        service = await registry.service()

        field_methods = {
            "authors": "get_distinct_authors",
            "source_systems": "get_distinct_source_systems",
        }

        method_name = field_methods.get(field)
        if not method_name:
            return make_error(
                "validation_error",
                f"Unknown filter field: {field}",
                [f"Available fields: {', '.join(field_methods)}"],
            )

        method = getattr(service.repository, method_name)
        values = await method()

        return json.dumps(
            {
                "field": field,
                "options": values,
            },
            default=str,
        )

    except ToolError:
        raise
    except Exception as exc:
        logger.exception("filter_options failed")
        return make_error(
            "internal_error",
            f"Filter options failed: {exc}",
            ["Check ARIEL database connectivity."],
        )
