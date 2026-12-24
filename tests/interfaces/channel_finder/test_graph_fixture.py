"""What the app does with the graph search index, and what the launcher serves.

The lifespan puts either an open index or a stated absence on
``app.state.graph_index``, and every index-backed route answers through
``_serve_index_read``, which turns an absence into one 503 with its remedy.
The launcher is asserted too: the browser and visual lanes reach the graph UI
through ``launch_graph_channel_finder``, and when it is wrong they fail as a
photograph that does not match or a page that renders the unconfigured shell,
symptoms several layers away from the cause.
"""

from __future__ import annotations

import asyncio
import logging
import threading
from typing import Any

import httpx
import pytest
from fastapi import FastAPI, Request
from fastapi.testclient import TestClient

from osprey.deployment.graphdb_service import (
    GRAPHDB_REBUILD_HINT,
    resolve_graph_index_path,
)
from osprey.interfaces.channel_finder.app import _open_graph_index
from osprey.interfaces.channel_finder.database_api import _serve_index_read
from osprey.services.channel_finder.graph_index.reader import GraphIndexAbsence
from tests.interfaces.channel_finder.graph_fixture import (
    DEMO_ROWS,
    build_demo_index,
    open_demo_index,
)
from tests.interfaces.conftest import launch_graph_channel_finder


class TestGraphLauncher:
    """What a lane gets when it boots the Channel Finder through the launcher."""

    def test_served_app_reports_the_graph_paradigm(self, tmp_path, monkeypatch):
        with launch_graph_channel_finder(tmp_path, monkeypatch) as base_url:
            info = httpx.get(f"{base_url}/api/info", timeout=10.0)

        assert info.status_code == 200
        payload = info.json()
        assert payload["pipeline_type"] == "graph"
        # Store-backed rather than file-backed: the paradigm is the answer, and
        # there is no database path to name.
        assert payload["graph_backed"] is True
        assert payload["db_path"] is None

    def test_ontology_route_answers_from_the_demo_corpus(self, tmp_path, monkeypatch):
        with launch_graph_channel_finder(tmp_path, monkeypatch) as base_url:
            resp = httpx.get(f"{base_url}/api/graph/ontology", timeout=10.0)

        assert resp.status_code == 200
        data = resp.json()
        # The launcher wrote the index path into the config: the built
        # taxonomy comes back whole rather than the unavailable answer.
        with open_demo_index() as index:
            assert len(data["classes"]) == index.meta.class_count
        assert data["relationship_types"] == []
        assert data["empty"] is False


#: The app module's logger, which the absence lines are written to.
_APP_LOGGER = "osprey.interfaces.channel_finder.app"


class TestOpenGraphIndexAtStartup:
    """What the lifespan puts on ``app.state.graph_index``."""

    @pytest.fixture
    def render(self, tmp_path, monkeypatch):
        """A render directory the app finds through ``OSPREY_CONFIG``."""
        monkeypatch.setenv("OSPREY_CONFIG", str(tmp_path / "config.yml"))
        return tmp_path

    @staticmethod
    def _index_path(render):
        return resolve_graph_index_path(None, render)

    def test_a_built_index_is_opened(self, render):
        index_path = self._index_path(render)
        index_path.parent.mkdir(parents=True)
        build_demo_index(index_path.parent)

        opened = _open_graph_index({"services": {"graphdb": {}}})

        try:
            assert not isinstance(opened, GraphIndexAbsence)
            assert opened.path == index_path
        finally:
            opened.close()

    def test_an_index_that_was_never_built_is_an_absence(self, render):
        missing = self._index_path(render)

        opened = _open_graph_index({"services": {"graphdb": {}}})

        assert isinstance(opened, GraphIndexAbsence)
        assert opened.reason == "missing"
        assert str(missing) in opened.detail

    @pytest.mark.usefixtures("render")
    def test_an_unbuilt_index_is_logged_at_info(self, caplog):
        """Not built yet is an ordinary state, not a warning."""
        with caplog.at_level(logging.DEBUG, logger=_APP_LOGGER):
            _open_graph_index({"services": {"graphdb": {}}})

        records = [r for r in caplog.records if r.name == _APP_LOGGER]
        assert records, "the absence was not logged"
        assert {r.levelno for r in records} == {logging.INFO}

    def test_an_index_the_driver_refuses_is_logged_at_warning(self, render, caplog):
        """A file that is there but cannot be read is worth a warning."""
        garbage = self._index_path(render)
        garbage.parent.mkdir(parents=True)
        garbage.write_bytes(b"not a duckdb file")

        with caplog.at_level(logging.DEBUG, logger=_APP_LOGGER):
            opened = _open_graph_index({"services": {"graphdb": {}}})

        assert isinstance(opened, GraphIndexAbsence)
        assert opened.reason == "unreadable"
        warnings = [
            r for r in caplog.records if r.name == _APP_LOGGER and r.levelno == logging.WARNING
        ]
        assert any(opened.detail in r.getMessage() for r in warnings)


def _probe_app(index: Any) -> FastAPI:
    """A one-route app that answers through :func:`_serve_index_read`.

    The route records the thread its read ran on and whether an event loop was
    running there, which is how the "index reads never run on the event loop"
    contract is asserted rather than assumed.
    """
    app = FastAPI()
    app.state.reads = []

    def read(handle: Any) -> dict[str, Any]:
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            on_loop = False
        else:
            on_loop = True
        app.state.reads.append((threading.get_ident(), on_loop))
        # A real query rather than a look at the meta row: taking a cursor is
        # what a closed index refuses, and that refusal is half of what this
        # helper is asserted on.
        return {"bindings": handle.cursor().execute("SELECT count(*) FROM bindings").fetchone()[0]}

    @app.get("/probe")
    async def probe(request: Request) -> Any:
        return await _serve_index_read(request, "probe", read)

    if index is not None:
        app.state.graph_index = index
    return app


class TestServeIndexRead:
    """Every index-backed route shares one answer for "there is no index"."""

    @pytest.fixture()
    def graph_config(self, monkeypatch):
        """Point the config seam at a project that has a corpus."""

        def install(config: dict[str, Any]) -> None:
            monkeypatch.setattr("osprey_connectors.workspace.load_osprey_config", lambda: config)

        install({"services": {"graphdb": {"ttl_path": "./data/facility.ttl"}}})
        return install

    @pytest.mark.usefixtures("graph_config")
    def test_a_read_answers_off_the_event_loop(self):
        with open_demo_index() as index:
            app = _probe_app(index)
            resp = TestClient(app).get("/probe")

        assert resp.status_code == 200
        assert resp.json() == {"bindings": len(DEMO_ROWS)}
        assert len(app.state.reads) == 1
        assert app.state.reads[0][1] is False

    @pytest.mark.usefixtures("graph_config")
    def test_an_absence_answers_503_with_the_build_remedy(self, tmp_path):
        absence = GraphIndexAbsence("missing", tmp_path / "g.duckdb", "No search index at g.")

        resp = TestClient(_probe_app(absence)).get("/probe")

        assert resp.status_code == 503
        body = resp.json()
        assert body["detail"] == "No search index at g."
        assert body["error_type"] == "service_unavailable"
        assert any(GRAPHDB_REBUILD_HINT in line for line in body["suggestions"])
        assert any("osprey build" in line for line in body["suggestions"])

    def test_a_project_with_no_corpus_is_told_to_configure_one(self, graph_config, tmp_path):
        graph_config({"services": {"graphdb": {"uri": "bolt://localhost:7687"}}})
        absence = GraphIndexAbsence("missing", tmp_path / "g.duckdb", "No search index at g.")

        body = TestClient(_probe_app(absence)).get("/probe").json()

        assert body["suggestions"] == [
            "No corpus is configured: set services.graphdb.ttl_path to the facility's "
            "Turtle file, then build the index."
        ]

    @pytest.mark.usefixtures("graph_config")
    def test_an_app_holding_no_index_at_all_still_answers_the_remedy(self):
        resp = TestClient(_probe_app(None)).get("/probe")

        assert resp.status_code == 503
        body = resp.json()
        assert body["detail"] == "The search index is not open."
        assert any(GRAPHDB_REBUILD_HINT in line for line in body["suggestions"])

    @pytest.mark.usefixtures("graph_config")
    def test_a_closed_index_answers_503_rather_than_500(self):
        """A request racing shutdown is unavailability, not a bug in the route."""
        index = open_demo_index()
        index.close()

        resp = TestClient(_probe_app(index)).get("/probe")

        assert resp.status_code == 503
        assert resp.json()["error_type"] == "service_unavailable"
        assert str(index.path) in resp.json()["detail"]
