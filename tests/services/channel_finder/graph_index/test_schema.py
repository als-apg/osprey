"""Tests for the graph search index's table layout.

The columns are pinned literally: the builder writes them positionally and the
reader's SQL names them, so a rename or a retype that slips through here is a
silent disagreement between two modules that never import each other.
"""

from __future__ import annotations

import subprocess
import sys
import textwrap

import duckdb
import pytest

from osprey.services.channel_finder.core.exceptions import (
    ChannelFinderError,
    GraphIndexBuildError,
)
from osprey.services.channel_finder.graph_index import (
    META_KEYS,
    create_tables,
)

# (column name, DuckDB type) in table order, exactly as PROPOSAL Requirement 2
# lists them.
EXPECTED_COLUMNS = {
    "bindings": [
        ("binding_uri", "VARCHAR"),
        ("full_pv", "VARCHAR"),
        ("description", "VARCHAR"),
        ("device_uri", "VARCHAR"),
        ("device_name", "VARCHAR"),
        ("section", "VARCHAR"),
        ("system", "VARCHAR"),
        ("place_path", "VARCHAR"),
        ("s_position_m", "DOUBLE"),
        ("ordinal_in_place", "BIGINT"),
        ("edges", "VARCHAR[]"),
        ("signal_uris", "VARCHAR[]"),
        ("signal_names", "VARCHAR[]"),
        ("class_uris", "VARCHAR[]"),
        ("haystack", "VARCHAR"),
    ],
    "classes": [
        ("uri", "VARCHAR"),
        ("name", "VARCHAR"),
        ("alt_labels", "VARCHAR[]"),
        ("parents", "VARCHAR[]"),
        ("direct_devices", "BIGINT"),
        ("rollup_devices", "BIGINT"),
    ],
    "meta": [
        ("schema_version", "INTEGER"),
        ("corpus_sha256", "VARCHAR"),
        ("corpus_filename", "VARCHAR"),
        ("binding_count", "BIGINT"),
        ("device_count", "BIGINT"),
        ("class_count", "BIGINT"),
        ("signal_count", "BIGINT"),
        ("section_count", "BIGINT"),
    ],
}


@pytest.fixture
def con():
    """An in-memory connection carrying the index tables."""
    connection = duckdb.connect(":memory:")
    create_tables(connection)
    try:
        yield connection
    finally:
        connection.close()


def _describe(connection: duckdb.DuckDBPyConnection, table: str) -> list[tuple[str, str]]:
    return [(row[0], row[1]) for row in connection.execute(f"DESCRIBE {table}").fetchall()]


class TestTables:
    def test_exactly_the_three_tables_are_created(self, con):
        names = {row[0] for row in con.execute("SHOW TABLES").fetchall()}
        assert names == {"bindings", "classes", "meta"}

    @pytest.mark.parametrize("table", sorted(EXPECTED_COLUMNS))
    def test_columns_and_types(self, con, table):
        assert _describe(con, table) == EXPECTED_COLUMNS[table]

    def test_a_second_create_fails_rather_than_reusing_a_half_built_file(self, con):
        # The builder writes each index into a fresh file; nothing migrates.
        with pytest.raises(duckdb.CatalogException):
            create_tables(con)


class TestMetaKeys:
    def test_matches_the_meta_table_column_order(self, con):
        assert list(META_KEYS) == [name for name, _ in _describe(con, "meta")]


class TestBindingsRow:
    def test_haystack_is_not_nullable(self, con):
        with pytest.raises(duckdb.ConstraintException):
            con.execute(
                "INSERT INTO bindings VALUES (?, ?, NULL, NULL, NULL, NULL, NULL, "
                "NULL, NULL, NULL, [], [], [], [], NULL)",
                ["u", "PV"],
            )


class TestClassesRow:
    def test_device_counts_are_not_nullable(self, con):
        with pytest.raises(duckdb.ConstraintException):
            con.execute("INSERT INTO classes VALUES ('u', 'n', [], [], NULL, 0)")


class TestGraphIndexBuildError:
    def test_is_a_channel_finder_error(self):
        assert issubclass(GraphIndexBuildError, ChannelFinderError)

    def test_re_exported_from_the_index_package(self):
        from osprey.services.channel_finder import graph_index

        assert graph_index.GraphIndexBuildError is GraphIndexBuildError


class TestImportIsolation:
    """Importing the package must not drag a graph stack into the process.

    The health check imports it on paths where ``rdflib``
    or ``neo4j`` appearing in ``sys.modules`` is the regression, so the guard
    runs in a subprocess where nothing else has imported them first.
    """

    def test_no_heavy_dependency_is_imported(self):
        script = textwrap.dedent(
            """
            import sys

            import osprey.services.channel_finder.graph_index as gi

            forbidden = sorted(
                name
                for name in ("duckdb", "rdflib", "neo4j", "osprey.services.qmd")
                if name in sys.modules
            )
            assert not forbidden, forbidden
            assert gi.SCHEMA_VERSION == 2
            assert gi.META_KEYS[0] == "schema_version"
            assert callable(gi.create_tables)
            assert issubclass(gi.GraphIndexBuildError, Exception)
            assert "duckdb" not in sys.modules
            print("ok")
            """
        )
        result = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            check=False,
            timeout=120,
        )
        assert result.returncode == 0, result.stderr
        assert "ok" in result.stdout

    def test_unknown_attribute_raises_attribute_error(self):
        from osprey.services.channel_finder import graph_index

        with pytest.raises(AttributeError):
            graph_index.no_such_name

    def test_dir_lists_the_public_names(self):
        from osprey.services.channel_finder import graph_index

        assert {
            "SCHEMA_VERSION",
            "META_KEYS",
            "create_tables",
            "GraphIndexBuildError",
        } <= set(dir(graph_index))
