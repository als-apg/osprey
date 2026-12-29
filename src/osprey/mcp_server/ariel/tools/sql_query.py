"""MCP tool: sql_query — raw SQL query against the ARIEL database.

PROMPT-PROVIDER: This tool's docstring is a static prompt visible to Claude Code.
  Facility-customizable: table schema, metadata JSONB keys
"""

import json
import logging
from collections.abc import Mapping
from typing import Any

import psycopg
from fastmcp.exceptions import ToolError

from osprey.mcp_server.ariel.server import (
    build_entry_url,
    check_sql_tool_offered,
    make_error,
    mcp,
    screen_record_fields,
    without_channel_names,
)
from osprey.mcp_server.ariel.server_context import get_ariel_context
from osprey.services.ariel_search.search.sql_query import (
    format_sql_result,
    validate_sql_query,
)
from osprey.services.ariel_search.search.sql_query import (
    sql_query as execute_sql_query,
)

logger = logging.getLogger("osprey.mcp_server.ariel.tools.sql_query")

#: SQLSTATE classes with which PostgreSQL turns down a statement for what it
#: says: 22 (a malformed value) and 42 (syntax, or an unknown column, table,
#: function or operator). The agent can correct these; any other class is a
#: failure of the database or the connection.
_STATEMENT_REJECTED = frozenset({"22", "42"})

# Marks an id whose sync status could not be resolved: such a row gets no URL.
_UNRESOLVED = object()


def _needs_lookup(row: dict[str, Any]) -> bool:
    """Whether the row lacks the ``metadata`` build_entry_url reads ``sync_status`` from."""
    return not isinstance(row.get("metadata"), Mapping)


async def _add_entry_urls(service: Any, rows: list[Any]) -> None:
    """Add ``entry_url`` to every row that selects an ``entry_id``.

    A query may select ``entry_id`` without ``metadata``, whose ``sync_status``
    tells a local-only entry from a facility one. The ids of such rows are
    resolved in one batched lookup; when that lookup fails, those
    rows get no URL rather than one that may point at a page that does not exist.
    """
    keyed = [row for row in rows if isinstance(row, dict) and row.get("entry_id")]
    missing = list(dict.fromkeys(str(row["entry_id"]) for row in keyed if _needs_lookup(row)))

    resolved: dict[str, Any] = {}
    if missing:
        try:
            found = await service.repository.get_entries_by_ids(missing)
        except Exception:
            logger.warning(
                "sql_query: could not resolve sync status for %d entries; their entry_url "
                "is omitted",
                len(missing),
                exc_info=True,
            )
            resolved = dict.fromkeys(missing, _UNRESOLVED)
        else:
            resolved = {
                str(entry["entry_id"]): entry
                for entry in found
                if isinstance(entry, Mapping) and entry.get("entry_id")
            }

    for row in keyed:
        metadata = row.get("metadata")
        if _needs_lookup(row):
            entry = resolved.get(str(row["entry_id"]))
            if entry is _UNRESOLVED:
                continue
            if entry is not None:
                metadata = entry.get("metadata")
        entry_url = build_entry_url(row["entry_id"], metadata=metadata)
        if entry_url is not None:
            row["entry_url"] = entry_url


def _count_record_channels(rows: list[Any]) -> None:
    """Replace the channel names of screen records in a ``metadata`` column by counts.

    A projection such as ``metadata->'screen_records'`` asked for the names and keeps them.
    """
    for row in rows:
        if isinstance(row, dict) and isinstance(row.get("metadata"), dict):
            metadata = row["metadata"]
            row["metadata"] = without_channel_names(metadata)
            row.update(screen_record_fields(metadata))


@mcp.tool()
async def sql_query(
    sql: str,
    max_rows: int = 100,
) -> str:
    """Execute a read-only SQL query against the ARIEL logbook database.

    Use for structural queries that keyword/semantic search can't express:
    counting, grouping, date arithmetic, JSONB filtering, etc.

    Table: enhanced_entries
    Columns: entry_id (text PK), timestamp (timestamptz), author (text),
      source_system (text), raw_text (text), metadata (jsonb),
      attachments (jsonb), attachment_text (text), attachment_captions (jsonb),
      facility_refs (jsonb), enhancement_status (jsonb),
      created_at (timestamptz), updated_at (timestamptz)
    Only where the semantic processor is enabled: summary (text), keywords (text[])

    attachment_text is the text read from an entry's attachments, and
    attachment_captions the captions of its pictures; both are NULL until the
    attachments are processed. Binary tables are not queryable: attachment_files
    holds the stored file bytes and is refused.

    facility_refs lists each channel address or device id the text quotes as
    {start, end, target, kinds} (code-point offsets into raw_text); NULL until the
    entry is checked against the facility file. Tool results resolve it as
    facility_references.

    metadata JSONB keys: logbook, tag, shift, activity_type, logbook_name,
      entry_type, references, event_time, facility_section, screen_records
    A row that selects metadata shows the screen records without their channel names
    and adds record_count and channel_count; metadata->'screen_records' returns the names.

    Only SELECT and WITH (CTE) queries are allowed. No writes, no DDL.
    Tables allowed: enhanced_entries, text_embeddings_*.

    Args:
        sql: Read-only SQL statement (SELECT or WITH only).
        max_rows: Maximum rows to return (1-200, default 100).

    Note: timestamp columns (timestamp, created_at, updated_at) are returned as
    stored — UTC with a +00:00 offset. Unlike the other ARIEL tools, this raw
    query path does not convert them to the facility timezone (the columns a query
    selects are arbitrary), so convert client-side if you need facility-local.

    Returns:
        JSON with query results as a list of row objects.
    """
    check_sql_tool_offered()

    if not sql or not sql.strip():
        return make_error(
            "validation_error",
            "Empty SQL query.",
            ["Provide a SELECT query against the enhanced_entries table."],
        )

    try:
        # Fail fast before acquiring a DB connection
        validate_sql_query(sql)

        registry = get_ariel_context()
        service = await registry.service()

        # The SELECT-only login is the boundary. `BEGIN READ ONLY` and the
        # statement allowlist still apply underneath; what the role adds is the
        # half neither can cover, since a transaction mode does not stop a
        # server-side read and no pattern over query text enumerates every
        # dangerous function. So the query runs on that login or not at all,
        # never on the ingestion pool. execute_sql_query re-validates internally.
        pool = service.readonly_pool
        if pool is None:
            reason = service.readonly_pool_error
            make_error(
                "service_unavailable",
                f"The SQL tool is unavailable: the database refused its read-only login ({reason})."
                if reason
                else "The SQL tool is unavailable: no read-only connection is open.",
                [
                    "An administrator can create the role as described in the how-to "
                    "'Search Modes', section 'Read-only role for the SQL tool'."
                ],
            )
        rows = await execute_sql_query(pool, sql, max_rows=max_rows)

        # Egress: rows that select an entry_id column gain a canonical entry_url
        # (config-driven). Rows without entry_id (aggregates, projections) get
        # none, and neither do ARIEL-only entries (native or saved local-only).
        # Injected before formatting so the text view carries the URL too.
        await _add_entry_urls(service, rows)
        _count_record_channels(rows)

        formatted = format_sql_result(rows)

        response = {
            "sql": sql,
            "row_count": len(rows),
            "rows": rows,
            "formatted": formatted,
        }

        return json.dumps(response, default=str)

    except ValueError as exc:
        # Validation errors from validate_sql_query
        return make_error(
            "validation_error",
            str(exc),
            [
                "Only SELECT/WITH queries on enhanced_entries and "
                "text_embeddings_* tables are allowed.",
                "Binary tables are not queryable; attachment text is in the "
                "enhanced_entries columns attachment_text and attachment_captions.",
            ],
        )
    except ToolError:
        raise
    except psycopg.Error as exc:
        if (exc.sqlstate or "")[:2] not in _STATEMENT_REJECTED:
            logger.exception("sql_query failed")
            make_error(
                "internal_error",
                f"ARIEL SQL query failed: {exc}",
                ["Check ARIEL database connectivity."],
            )
        return make_error(
            "validation_error",
            f"The database rejected the query: {exc}",
            [
                "Correct the statement and run it again.",
                "The columns of enhanced_entries are listed in this tool's description; "
                "summary and keywords exist only where the semantic processor is enabled.",
            ],
        )
    except Exception as exc:
        logger.exception("sql_query failed")
        return make_error(
            "internal_error",
            f"ARIEL SQL query failed: {exc}",
            [
                "Check ARIEL database connectivity.",
                "Verify your SQL syntax is correct.",
            ],
        )
