"""DB-backed contract for ``apply_scenarios`` logbook seeding (Postgres-gated).

Exercises the full apply path end to end against a real database: compose the
active scenarios, purge the logbook, reseed from the scenarios' relative-timestamp
entries against a fixed anchor, and assert the DB holds exactly the expected
entries with timestamps pinned to the documented time-of-day. Each test gets a
fresh database on the session's server (skips when no Postgres is available).
"""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from pathlib import Path

import pytest
import yaml

from osprey.simulation.apply import apply_scenarios
from tests._simulator_view import facility_scenarios, write_scenarios_view
from tests.services.ariel_search.integration._support import fresh_database

# xdist_group("docker"): pins every container-starting test file onto one worker, so
# a run has a single testcontainers session and a single ryuk reaper -- concurrent
# reaper starts race the Docker daemon's port mapper. Each test session (each xdist
# worker) writes to a database it created itself (``database_url`` /
# ``own_database``), on a server it found or in a container it started.
pytestmark = [pytest.mark.xdist_group("docker")]

TEMPLATE_FACILITY = Path(__file__).resolve().parents[3] / "src/osprey/templates/facilities/example"
# Fixed apply-time anchor T0 so resolved timestamps are deterministic.
T0 = datetime(2026, 6, 13, 12, 0, 0, tzinfo=UTC)


@pytest.fixture
def database_url(database_url: str):
    """A fresh database per test on the session's server, dropped afterwards.

    Apply purges and reseeds only a logbook that holds no facility entries, so
    each test needs a logbook nothing else wrote to; the session database holds
    other modules' seeded entries. Apply runs the migrations itself.
    """
    with fresh_database(database_url) as uri:
        yield uri


def _make_project(tmp_path: Path, database_url: str) -> Path:
    """Stage a sim-backed project's simulator view, pointing ARIEL at the test DB."""
    scenarios = TEMPLATE_FACILITY / "simulation" / "scenarios"
    write_scenarios_view(tmp_path, facility_scenarios(scenarios), scenarios)
    config = {"ariel": {"database": {"uri": database_url}}}
    (tmp_path / "config.yml").write_text(yaml.safe_dump(config))
    return tmp_path


async def _fetch(database_url: str) -> dict[str, datetime]:
    """Return ``{entry_id: timestamp}`` with timestamps normalized to UTC.

    ``timestamptz`` columns read back in the DB session's local timezone, which
    would shift the wall-clock date; normalize to UTC so assertions compare the
    instant we stored, not its local rendering.
    """
    from osprey.services.ariel_search.config import DatabaseConfig
    from osprey.services.ariel_search.database import create_connection_pool

    async with await create_connection_pool(DatabaseConfig(uri=database_url)) as pool:
        async with pool.connection() as conn, conn.cursor() as cur:
            await cur.execute("SELECT entry_id, timestamp FROM enhanced_entries")
            rows = await cur.fetchall()
    return {entry_id: ts.astimezone(UTC) for entry_id, ts in rows}


def test_apply_seeds_exactly_the_active_entries(tmp_path, database_url):
    project = _make_project(tmp_path, database_url)

    result = apply_scenarios(project, ["rf-thermal"], now=T0)
    assert result.active == ("nominal", "rf-thermal")
    assert result.purged is True
    assert result.logbook_seeded == 32  # 29 ambient + 3 incident

    entries = asyncio.run(_fetch(database_url))
    assert len(entries) == 32
    assert {"DEMO-001", "DEMO-025", "DEMO-026", "DEMO-027", "DEMO-028"} <= set(entries)


def test_resolved_timestamps_pin_time_of_day(tmp_path, database_url):
    project = _make_project(tmp_path, database_url)
    apply_scenarios(project, ["rf-thermal"], now=T0)
    entries = asyncio.run(_fetch(database_url))

    # DEMO-026: days_ago=4 at 03:20:00 -> 2026-06-09 03:20 UTC.
    demo026 = entries["DEMO-026"]
    assert (demo026.year, demo026.month, demo026.day) == (2026, 6, 9)
    assert (demo026.hour, demo026.minute) == (3, 20)
    # DEMO-028 (newest) lands at now-2d.
    assert entries["DEMO-028"].day == 11


def test_purge_replaces_prior_narrative(tmp_path, database_url):
    project = _make_project(tmp_path, database_url)

    apply_scenarios(project, ["rf-thermal"], now=T0)
    assert "DEMO-026" in asyncio.run(_fetch(database_url))

    # Re-apply with a telemetry-only scenario: the incident arc must be purged.
    result = apply_scenarios(project, ["vacuum-burst"], now=T0)
    assert result.logbook_seeded == 29
    entries = asyncio.run(_fetch(database_url))
    assert len(entries) == 29
    assert "DEMO-026" not in entries


def test_reapply_is_idempotent(tmp_path, database_url):
    project = _make_project(tmp_path, database_url)

    first = apply_scenarios(project, ["rf-thermal"], now=T0)
    second = apply_scenarios(project, ["rf-thermal"], now=T0)
    assert first.logbook_seeded == second.logbook_seeded == 32

    entries = asyncio.run(_fetch(database_url))
    assert len(entries) == 32  # no duplication across re-applies


async def _write_entry(database_url: str, entry_id: str, source_system: str) -> None:
    """Store one entry under ``source_system``, as an ingest or a deployment write would."""
    from osprey.services.ariel_search.config import ARIELConfig
    from osprey.services.ariel_search.database import create_connection_pool
    from osprey.services.ariel_search.database.repository import ARIELRepository

    config = ARIELConfig.from_dict({"database": {"uri": database_url}})
    async with await create_connection_pool(config.database) as pool:
        await ARIELRepository(pool, config).upsert_entry(
            {
                "entry_id": entry_id,
                "source_system": source_system,
                "timestamp": T0,
                "author": "operator",
                "raw_text": f"{entry_id}\n\nwritten outside the scenarios",
                "attachments": [],
                "metadata": {},
                "created_at": T0,
                "updated_at": T0,
            }
        )


def test_apply_leaves_a_logbook_with_ingested_entries_alone(tmp_path, database_url):
    """A logbook holding ingested facility entries is history apply may not delete:
    no purge and no seed, while the active set still changes."""
    from osprey.services.ariel_search.ingestion.adapters.als import ALS_SOURCE_SYSTEM

    project = _make_project(tmp_path, database_url)
    apply_scenarios(project, ["rf-thermal"], now=T0)
    asyncio.run(_write_entry(database_url, "elog-1001", ALS_SOURCE_SYSTEM))

    result = apply_scenarios(project, ["vacuum-burst"], now=T0)

    assert result.active == ("nominal", "vacuum-burst")
    assert result.purged is False
    assert result.logbook_seeded == 0
    assert result.ingested_entries == 1
    entries = asyncio.run(_fetch(database_url))
    assert "elog-1001" in entries
    # Not reseeded either: the earlier narrative is still the one stored.
    assert len(entries) == 33 and "DEMO-026" in entries


def test_apply_resets_a_logbook_of_scenario_and_deployment_entries(tmp_path, database_url):
    """Entries the agent or a person wrote on the simulated deployment go with the
    scenario narrative: apply resets such a logbook in full."""
    from osprey.services.ariel_search.entry_url import (
        ARIEL_NATIVE_SOURCE_SYSTEM,
        LEGACY_LOGBOOK_WEB_SOURCE_SYSTEM,
        LOGBOOK_WEB_SOURCE_SYSTEM,
    )

    project = _make_project(tmp_path, database_url)
    apply_scenarios(project, ["rf-thermal"], now=T0)
    for entry_id, source in (
        ("ariel-agent", ARIEL_NATIVE_SOURCE_SYSTEM),
        ("ariel-web", LOGBOOK_WEB_SOURCE_SYSTEM),
        ("ariel-legacy", LEGACY_LOGBOOK_WEB_SOURCE_SYSTEM),
    ):
        asyncio.run(_write_entry(database_url, entry_id, source))

    result = apply_scenarios(project, ["vacuum-burst"], now=T0)

    assert result.purged is True
    assert result.logbook_seeded == 29
    entries = asyncio.run(_fetch(database_url))
    assert len(entries) == 29
    assert not {"ariel-agent", "ariel-web", "ariel-legacy", "DEMO-026"} & set(entries)


async def _embedding_tables(database_url: str) -> set[str]:
    """Every text and image embedding table currently in the store."""
    from osprey.services.ariel_search.config import DatabaseConfig
    from osprey.services.ariel_search.database import create_connection_pool
    from osprey.services.ariel_search.database.repository import image_embedding_table_names

    async with await create_connection_pool(DatabaseConfig(uri=database_url)) as pool:
        async with pool.connection() as conn, conn.cursor() as cur:
            await cur.execute(
                "SELECT table_name FROM information_schema.tables "
                "WHERE table_schema = 'public' AND table_name LIKE 'text_embeddings_%'"
            )
            tables = {row[0] for row in await cur.fetchall()}
            tables.update(await image_embedding_table_names(cur))
    return tables


def test_apply_leaves_the_embedding_tables_in_place(tmp_path, database_url):
    """The purge inside apply drops every embedding table; apply migrates again
    afterwards, so vector and picture search work on the reseeded logbook without
    a manual ``osprey ariel migrate`` (a running ingest watcher never recreates
    them on its own)."""
    from osprey.services.ariel_search.database.migrations import image_table_name
    from tests.services.ariel_search.llama_stub import MODEL as IMAGE_MODEL

    project = _make_project(tmp_path, database_url)
    config = yaml.safe_load((project / "config.yml").read_text())
    config["ariel"]["enhancement_modules"] = {
        "text_embedding": {
            "enabled": True,
            "models": [{"name": "nomic-embed-text", "dimension": 768}],
        },
        "image_embedding": {
            "enabled": True,
            "provider": {"name": "llama-cpp", "base_url": "http://127.0.0.1:9"},
            "model": IMAGE_MODEL,
            "dimensions": 1024,
        },
    }
    (project / "config.yml").write_text(yaml.safe_dump(config))

    apply_scenarios(project, ["rf-thermal"], now=T0)

    tables = asyncio.run(_embedding_tables(database_url))
    assert image_table_name(IMAGE_MODEL, 1024) in tables
    assert any(table.startswith("text_embeddings_") for table in tables), tables


async def _pictures(database_url: str, entry_id: str) -> tuple[list, list, list]:
    """``(entry attachments JSONB, copy rows, renditions)`` for one seeded entry."""
    from osprey.services.ariel_search.config import ARIELConfig
    from osprey.services.ariel_search.database import create_connection_pool
    from osprey.services.ariel_search.database.repository import ARIELRepository

    config = ARIELConfig.from_dict({"database": {"uri": database_url}})
    async with await create_connection_pool(config.database) as pool:
        repository = ARIELRepository(pool, config)
        entry = await repository.get_entry(entry_id)
        rows = await repository.get_copy_rows(entry_id)
        renditions = [await repository.get_rendition(row["attachment_id"]) for row in rows]
    assert entry is not None, f"{entry_id} was not seeded"
    return list(entry["attachments"]), rows, renditions


async def _original(database_url: str, attachment_id: str) -> bytes:
    """The stored original bytes of one attachment."""
    from osprey.services.ariel_search.config import ARIELConfig
    from osprey.services.ariel_search.database import create_connection_pool
    from osprey.services.ariel_search.database.repository import ARIELRepository

    config = ARIELConfig.from_dict({"database": {"uri": database_url}})
    async with await create_connection_pool(config.database) as pool:
        original = await ARIELRepository(pool, config).get_attachment_original(attachment_id)
    assert original is not None, f"{attachment_id} has no stored original"
    return bytes(original["data"])


def _drawn(entry_id: str) -> bytes:
    """The PNG seeding draws for ``entry_id``'s plot spec when applied at :data:`T0`."""
    from osprey.simulation.plots import render_plot_spec
    from osprey_connectors.relative_time import resolve_relative_timestamp
    from osprey_connectors.simulation.logbook import PlotSpec
    from osprey_facility.scenarios import scenario_logbook

    scenarios = TEMPLATE_FACILITY / "simulation" / "scenarios"
    for name, scenario in facility_scenarios(scenarios).items():
        for entry in scenario_logbook({"name": name, **scenario}, scenarios / name):
            if entry.entry_id == entry_id:
                (spec,) = [item for item in entry.attachments if isinstance(item, PlotSpec)]
                return render_plot_spec(spec, resolve_relative_timestamp(entry.when, T0))
    raise AssertionError(f"no scenario entry {entry_id}")


def test_seeded_pictures_are_copied_with_a_viewable_rendition(tmp_path, database_url):
    """A bundle entry's picture is in the store, linked on the entry and viewable as
    soon as apply returns -- no enhancement pass runs in between."""
    project = _make_project(tmp_path, database_url)
    apply_scenarios(project, ["rf-thermal"], now=T0)

    items, rows, renditions = asyncio.run(_pictures(database_url, "DEMO-027"))

    assert len(items) == len(rows) == 1
    (row,) = rows
    assert row["copy_status"] == "copied", row
    assert items[0]["url"] == f"/api/attachments/{row['attachment_id']}"
    assert items[0]["filename"] == "cavity_temperatures.png"
    assert renditions[0] is not None
    # The stored original is the entry's plot spec drawn at the entry's own instant.
    assert asyncio.run(_original(database_url, row["attachment_id"])) == _drawn("DEMO-027")

    bare, bare_rows, _ = asyncio.run(_pictures(database_url, "DEMO-026"))
    assert bare == [] and bare_rows == []


def test_reapply_replaces_pictures_rather_than_piling_them_up(tmp_path, database_url):
    project = _make_project(tmp_path, database_url)
    apply_scenarios(project, ["rf-thermal"], now=T0)
    apply_scenarios(project, ["rf-thermal"], now=T0)

    items, rows, _ = asyncio.run(_pictures(database_url, "DEMO-027"))
    assert len(items) == len(rows) == 1


def test_a_deploy_seeds_the_active_narrative_with_its_pictures(tmp_path, database_url):
    """The deploy's path: the active scenarios' story, viewable pictures, written
    only into an empty logbook."""
    from osprey.services.ariel_search.cli_operations import execute_purge, run_migrate
    from osprey.simulation.apply import seed_active_logbook

    project = _make_project(tmp_path, database_url)
    apply_scenarios(project, ["rf-thermal"], now=T0)
    config = yaml.safe_load((project / "config.yml").read_text())
    ariel = config["ariel"]
    asyncio.run(execute_purge(ariel, embeddings_only=False))
    asyncio.run(run_migrate(ariel))

    seeded = seed_active_logbook(config, project, ariel)

    # nominal's 29 ambient entries plus rf-thermal's three-entry incident arc.
    assert seeded == 32
    assert len(asyncio.run(_fetch(database_url))) == 32
    for entry_id in ("DEMO-011", "DEMO-027"):
        items, rows, renditions = asyncio.run(_pictures(database_url, entry_id))
        assert len(items) == len(rows) == 1, entry_id
        assert rows[0]["copy_status"] == "copied"
        assert renditions[0] is not None
    # A second deploy finds the logbook full and adds nothing.
    assert seed_active_logbook(config, project, ariel) == 0
