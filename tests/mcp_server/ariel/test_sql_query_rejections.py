"""How the ARIEL SQL tool reports a query the database turned down.

A statement PostgreSQL rejects for what it says (an unknown column, an operator
that does not exist for the types, a syntax error, a malformed value) is a
refusal of the agent's input. A failure of the database itself is not.
"""

from unittest.mock import AsyncMock, patch

import psycopg
import pytest

from tests.mcp_server.ariel.conftest import patch_ariel_service
from tests.mcp_server.conftest import assert_raises_error, get_tool_fn

_SQL_STORE = {
    "uri": "postgresql://ariel@localhost/test",
    "readonly_uri": "postgresql://ariel_ro@localhost/test",
}
_EXECUTE = "osprey.mcp_server.ariel.tools.sql_query.execute_sql_query"


def _sql_tool():
    from osprey.mcp_server.ariel.tools.sql_query import sql_query

    return get_tool_fn(sql_query)


@pytest.mark.parametrize(
    "failure",
    [
        psycopg.errors.UndefinedColumn('column "summary" does not exist'),
        psycopg.errors.UndefinedFunction("operator does not exist: text ? unknown"),
        psycopg.errors.SyntaxError('syntax error at or near "FORM"'),
        psycopg.errors.InvalidTextRepresentation("invalid input syntax for type json"),
    ],
    ids=["unknown column", "unknown operator", "syntax", "malformed value"],
)
async def test_a_statement_the_database_rejects_is_a_refusal_of_the_input(ariel_registry, failure):
    ariel_registry(database=_SQL_STORE)

    with assert_raises_error(error_type="validation_error") as refusal:
        with patch_ariel_service(AsyncMock()), patch(_EXECUTE, new=AsyncMock(side_effect=failure)):
            await _sql_tool()(sql="SELECT summary FROM enhanced_entries")

    envelope = refusal["envelope"]
    assert str(failure) in envelope["error_message"]
    assert not any("connectivity" in hint for hint in envelope["suggestions"])


@pytest.mark.parametrize(
    "failure",
    [
        psycopg.OperationalError("server closed the connection unexpectedly"),
        psycopg.errors.QueryCanceled("canceling statement due to statement timeout"),
        RuntimeError("pool is closed"),
    ],
    ids=["connection lost", "statement timeout", "not a database error"],
)
async def test_a_failure_of_the_database_stays_an_internal_error(ariel_registry, failure):
    ariel_registry(database=_SQL_STORE)

    with assert_raises_error(error_type="internal_error"):
        with patch_ariel_service(AsyncMock()), patch(_EXECUTE, new=AsyncMock(side_effect=failure)):
            await _sql_tool()(sql="SELECT entry_id FROM enhanced_entries")
