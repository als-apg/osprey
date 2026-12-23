"""MCP tool: read_cypher — run one read-only Cypher query against the graph.

PROMPT-PROVIDER: this tool's docstring is a static prompt visible to the agent.
  Facility-customizable: node labels, relationship types, property spellings.

The query is vetted by :mod:`~osprey.mcp_server.graph.gate` before the store is
touched, so a refused query costs no connection. Everything past the gate is the
server context's business: it owns the read transaction, the row cap, the query
timeout and the mapping from driver failures to envelopes. This module only
decides which envelope a caller sees and what the successful payload looks like.
"""

import json
import logging
import re
from typing import Any

from fastmcp.exceptions import ToolError

from osprey.deployment.graphdb_service import GRAPHDB_REBUILD_HINT
from osprey.mcp_server.graph.gate import GateRefusal, vet_query
from osprey.mcp_server.graph.server import make_error, mcp
from osprey.mcp_server.graph.server_context import (
    QUERY_MAX_ROWS_CONFIG_KEY,
    GraphStoreError,
    get_server_context,
)

logger = logging.getLogger("osprey.mcp_server.graph.tools.read_cypher")

#: Remedies for a query the gate refused. They describe the posture rather than
#: the single token that tripped it, because the refusal message already names
#: that and the agent's next move is to pick a different shape entirely.
_GATE_SUGGESTIONS: tuple[str, ...] = (
    "Only read queries run here — MATCH / WHERE / RETURN and read-only CALL { … } subqueries.",
    "Extension procedures and functions (apoc.*, n10s.*, gds.*, dbms.*) and CSV "
    "import are not available through this tool.",
    "get_schema reports the labels, relationship types and properties this graph "
    "has; example_queries has a runnable query for each common question shape.",
)

_EMPTY_GRAPH_MESSAGE = (
    "The graph holds no Resource nodes, so no query can match: the store is "
    "running but its corpus was never loaded."
)

_LIMIT_LITERAL = re.compile(r"\bLIMIT\s+(\d+)\b", re.IGNORECASE)


def _own_limit(query: str) -> int | None:
    """The row bound of the query's final literal ``LIMIT``, if it has one.

    Only the last occurrence matters: that is the clause bounding the result,
    while earlier matches belong to subqueries. A parameterised ``LIMIT $n``
    is invisible here, which errs toward silence rather than a false alarm.
    """
    matches = _LIMIT_LITERAL.findall(query)
    return int(matches[-1]) if matches else None


@mcp.tool()
def read_cypher(query: str, params: dict[str, Any] | None = None) -> str:
    """Run one read-only Cypher query against the facility knowledge graph.

    The graph is a NARAD-convention RDF corpus loaded through neosemantics, which
    shapes the names a query must use:

    * Every node carries the label ``Resource`` plus the local name of its RDF
      class — ``ChannelBinding`` for a PV binding, ``Class`` for an ontology
      class — so ``(d:Resource)`` matches devices and ``(b:ChannelBinding)``
      narrows to bindings.
    * Relationship types are UPPERCASED: ``HASBINDING``, ``READSSIGNAL``,
      ``WRITESSIGNAL``, ``SUBCLASSOF``, ``TYPE``, ``LOCATEDIN`` (device to the
      place it sits in) and ``PARTOF`` (place to its parent place). Writing
      ``hasBinding`` matches nothing and returns zero rows rather than an error.
    * A source's relation claims add edges between devices, places and groups:
      ``POWEREDBY``, ``CABLEDTO``, ``READOUTBY``, ``CONTROLLEDBY``,
      ``TRIGGEREDBY``, ``INTERLOCKEDBY``, ``BOUNDEDBY``, ``NETWORKEDTO``,
      ``SUPPLIEDBY``, ``SAMEAS``, ``RUNSON``, ``LOCATEDIN`` and ``PARTOF``
      (device to device). ``CABLEDTO``, ``NETWORKEDTO`` and ``SAMEAS`` are
      symmetric: query them undirected, ``(a)-[:CABLEDTO]-(b)``. Plain edges
      never cross a disputed fact: a contested claim's edge is the type's
      ``CONTESTED`` twin (``LOCATEDINCONTESTED``), a superseded claim has none.
      A device can have two ``LOCATEDIN``; the resolved one is the place
      carrying the device's ``placePath``. ``HASMEMBER`` joins a ``:Group`` to
      its devices.
    * A ``:Claim`` node holds the evidence for a relation — ``claimId``,
      ``relationType``, ``standing``, ``basis``, ``rule``, ``document``,
      ``documentVersion``, ``documentState``, ``locator`` — with
      ``CLAIMSUBJECT`` and ``CLAIMOBJECT`` to its ends and ``CONTESTS`` to a
      rival claim.
    * Properties keep their original spelling: ``deviceId`` (the device's
      identity), ``uri`` (every node's identity), ``fullPv``, ``sourceName``,
      ``sectionCode``, ``placePath``, ``sPositionM``, ``ordinalInPlace``.
      ``ordinalInPlace`` counts a device among the devices of its own class
      in its place, so 1 is the first of its class there, not the first
      device. Order by ``sPositionM`` to walk devices of every class.
    * ``altLabel`` is always a list. On a class it holds synonyms; places,
      devices and channels carry their names in it. Match a name on the whole
      entry, case-insensitively —
      ``MATCH (n) WHERE NOT n:Class AND ANY(l IN n.altLabel WHERE toLower(l) = toLower($name))``
      — never with ``CONTAINS``, and never compare the list itself with ``=``.

    Pass values through ``params`` as ``$name`` placeholders rather than pasting
    them into the query text — ``MATCH (d:Resource {sectionCode: $section})``
    with ``params={"section": "SECT1"}``. The curated examples are written that way,
    so an example plus its parameter set runs unedited.

    Read-only in both directions: a query that tries to write is refused by the
    read transaction, and extension procedures, functions and CSV import are
    refused before the query is sent.

    Results are bounded. At most ``services.graphdb.query_max_rows`` rows come
    back and ``truncated`` says whether more matched; the store cancels a query
    that outlives ``services.graphdb.query_timeout_s``. A truncated or timed-out
    answer means narrow the query — add a filter, bound the traversal, or
    aggregate — rather than retry it unchanged. A result that exactly fills the
    query's own ``LIMIT`` carries ``guidance`` too: the limit, not the data, may
    be the boundary, so verify with a count before calling such a list complete.

    Start from ``example_queries`` and adapt the closest one; call ``get_schema``
    when you need a label, relationship type or property the examples do not use.

    Args:
        query: The Cypher to run. Read-only clauses only.
        params: Query parameters as a JSON object keyed by placeholder name
            without the ``$``, or omitted when the query takes none.

    Returns:
        JSON object with ``columns`` (the RETURN names, in order), ``rows`` (one
        object per record), ``row_count`` and ``truncated``. A truncated result
        also carries ``guidance`` naming the row cap that cut it.
    """
    try:
        if not query or not query.strip():
            return make_error(
                "validation_error",
                "Empty Cypher query.",
                [
                    "Pass a read-only Cypher query, e.g. "
                    "'MATCH (d:Resource) RETURN d.deviceId LIMIT 10'.",
                    "example_queries lists runnable queries for the common question shapes.",
                ],
            )

        if params is not None and not isinstance(params, dict):
            return make_error(
                "validation_error",
                f"`params` must be a JSON object keyed by parameter name, got "
                f"{type(params).__name__}.",
                [
                    'Pass parameters as an object, e.g. {"section": "SECT1"} for a query '
                    "referencing $section.",
                    "Omit `params` entirely when the query has no $placeholders.",
                ],
            )

        try:
            vet_query(query)
        except GateRefusal as exc:
            return make_error("validation_error", str(exc), list(_GATE_SUGGESTIONS))

        ctx = get_server_context()
        result = ctx.run_read(query, params)

        # An empty answer from an empty store is a seeding gap, not a query that
        # matched nothing — say so, since no rewording of the query fixes it.
        if not result.rows and ctx.is_empty():
            return make_error(
                "no_results",
                _EMPTY_GRAPH_MESSAGE,
                [f"Seed it with `{GRAPHDB_REBUILD_HINT}`."],
            )

        payload: dict[str, Any] = {
            "columns": list(result.rows[0]) if result.rows else [],
            "rows": result.rows,
            "row_count": len(result.rows),
            "truncated": result.truncated,
        }
        # The cap can only flag rows the *store* held back. A query whose own
        # LIMIT filled up is clipped just the same, with nothing to say so —
        # the failure mode is an agent presenting the clipped list as complete.
        own_limit = _own_limit(query)
        if result.truncated:
            payload["guidance"] = [
                f"Result was cut at {QUERY_MAX_ROWS_CONFIG_KEY} = {ctx.query_max_rows} rows; "
                "add a LIMIT, aggregate, or narrow the MATCH."
            ]
        elif own_limit is not None and own_limit > 1 and len(result.rows) == own_limit:
            # LIMIT 1 is exempt: aggregates and existence probes fill it by design.
            payload["guidance"] = [
                f"row_count equals the query's own LIMIT {own_limit} — the match may have "
                "more rows, so do not present this as a complete list. Verify with a "
                "count() of the same MATCH, or raise the LIMIT and re-run."
            ]

        return json.dumps(payload, default=str)

    except GraphStoreError as exc:
        logger.warning("read_cypher failed: %s", exc)
        return make_error(exc.error_type, str(exc), exc.suggestions, details=exc.details)
    except ToolError:
        raise
    except Exception as exc:
        logger.exception("read_cypher failed")
        return make_error(
            "internal_error",
            f"Graph query failed: {exc}",
            ["Check the MCP server logs for details."],
        )
