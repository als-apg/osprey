"""Tests for the ARIEL web panel's configuration lifecycle.

The panel is always-on: a broken ``config.yml`` must never stop it from
starting, must be reported as a configuration problem rather than a database
problem, and must not prevent the search service from being constructed when
the database is actually reachable.

Every test drives the REAL lifespan through ``TestClient(app)`` (the pattern of
``test_app.py::test_app_with_lifespan``) with only ``create_ariel_service``
patched, so the classification under test is the one the panel really performs.

The registry the panel reads is part of the configuration lifecycle, because
which one it can build follows from which config it found.
"""

from __future__ import annotations

import logging
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import yaml
from fastapi.testclient import TestClient

from osprey.interfaces.web_terminal.config_view import unreadable_config_refusal

DSN = "postgresql://user:pass@localhost:5432/ariel"

VALID_VOCABULARY = """
concepts:
  - canonical: troubleshoot
    kind: shorthand
    forms:
      - t/s
      - ts
"""


@pytest.fixture
def service_double():
    """A stand-in for a live ARIEL service."""
    service = AsyncMock()
    service.health_check = AsyncMock(return_value=(True, "Service healthy"))
    # What the open /health page reads: the store's two status facts and the
    # configured module names.
    service.repository.count_entries = AsyncMock(return_value=0)
    service.repository.get_last_ingestion = AsyncMock(return_value=None)
    service.config = MagicMock()
    service.config.get_enabled_search_modules.return_value = []
    service.config.get_enabled_enhancement_modules.return_value = []
    service.__aenter__ = AsyncMock(return_value=service)
    service.__aexit__ = AsyncMock(return_value=None)
    return service


def _write_config(tmp_path: Path, ariel_section: dict, extra: dict | None = None) -> Path:
    """Write a real config.yml carrying the given ``ariel`` section."""
    config_file = tmp_path / "config.yml"
    config_file.write_text(yaml.dump({"ariel": ariel_section, **(extra or {})}))
    return config_file


def _write_registry(tmp_path: Path) -> Path:
    """Write an application registry that adds one adapter to the framework's."""
    registry_file = tmp_path / "registry.py"
    registry_file.write_text(
        """
from osprey.registry import (
    ArielIngestionAdapterRegistration,
    RegistryConfigProvider,
    extend_framework_registry,
)


class ProjectRegistryProvider(RegistryConfigProvider):
    '''Adds one deployment adapter on top of the framework components.'''

    def get_registry_config(self):
        return extend_framework_registry(
            ariel_ingestion_adapters=[
                ArielIngestionAdapterRegistration(
                    name="project_logbook",
                    module_path="osprey.services.ariel_search.ingestion.adapters.generic",
                    class_name="GenericJSONAdapter",
                    description="Project logbook",
                ),
            ],
        )
"""
    )
    return registry_file


def _banner(caplog: pytest.LogCaptureFixture, needle: str) -> str:
    """Return the single logged message containing ``needle``."""
    for record in caplog.records:
        message = record.getMessage()
        if needle in message:
            return message
    raise AssertionError(f"no log record containing {needle!r}. Captured:\n{caplog.text}")


def _assert_no_banner(caplog: pytest.LogCaptureFixture, needle: str) -> None:
    """Assert no logged message contains ``needle``."""
    for record in caplog.records:
        assert needle not in record.getMessage(), f"unexpected {needle!r} banner"


def _start(config_file: Path | None, create_ariel_service, caplog):
    """Run the real lifespan and return the started app."""
    from osprey.interfaces.ariel import create_app

    caplog.set_level(logging.INFO, logger="ariel")
    with patch("osprey.services.ariel_search.create_ariel_service", create_ariel_service):
        app = create_app(config_file)
        with TestClient(app) as client:
            assert client.get("/health").status_code == 200
    return app


def test_missing_vocabulary_file_without_database(tmp_path: Path, caplog):
    """enabled: true + missing file + dead database: invalid config, panel up."""
    config_file = _write_config(
        tmp_path,
        {
            "database": {"uri": DSN},
            "vocabulary": {"enabled": True, "path": "vocabulary.yml"},
        },
    )
    dead_db = AsyncMock(side_effect=RuntimeError("connection refused"))

    app = _start(config_file, dead_db, caplog)

    from osprey.services.ariel_search.exceptions import VocabularyError

    assert app.state.config_status == "configuration_invalid"
    assert app.state.ariel_config is not None
    assert len(app.state.config_errors) == 1
    assert "ariel.vocabulary.path" in app.state.config_errors[0]
    assert app.state.config_remedy == VocabularyError.remedy
    assert app.state.config_path == config_file

    banner = _banner(caplog, "CONFIGURATION INVALID")
    assert "ariel.vocabulary.path" in banner
    assert VocabularyError.remedy in banner
    # The configuration banner never blames the database.
    assert "DATABASE NOT AVAILABLE" not in banner


def test_service_is_constructed_despite_config_errors(tmp_path: Path, service_double, caplog):
    """A vocabulary error degrades search only — the service is still built."""
    config_file = _write_config(
        tmp_path,
        {
            "database": {"uri": DSN},
            "vocabulary": {"enabled": True, "path": "vocabulary.yml"},
        },
    )
    create = AsyncMock(return_value=service_double)

    app = _start(config_file, create, caplog)

    assert app.state.config_status == "configuration_invalid"
    assert app.state.config_errors
    assert app.state.ariel_service is not None
    create.assert_awaited_once()
    _assert_no_banner(caplog, "DATABASE NOT AVAILABLE")


@pytest.mark.parametrize(
    "remedy",
    ["Run `osprey ariel quickstart`", None],
    ids=["refusal-names-its-fix", "refusal-names-no-fix"],
)
def test_missing_embedding_table_degrades_search_only(
    tmp_path: Path, service_double, caplog, remedy
):
    """A missing embedding table makes the configuration invalid; browse still answers."""
    from osprey.interfaces.ariel import create_app
    from osprey.interfaces.ariel.app import REMEDY_NAMED_KEY
    from osprey.services.ariel_search.exceptions import ConfigurationError

    refusal = (
        "search_modules.semantic.model: semantic search is enabled for model "
        "'nomic-embed-text', but this database has no embedding table for it."
    )
    config_file = _write_config(
        tmp_path,
        {
            "database": {"uri": DSN},
            "search_modules": {
                "keyword": {"enabled": True},
                "semantic": {"enabled": True, "model": "nomic-embed-text"},
            },
        },
    )
    service_double.verify_search_model_table = AsyncMock(
        side_effect=ConfigurationError(
            refusal, config_key="search_modules.semantic.model", remedy=remedy
        )
    )
    service_double.repository.search_by_time_range = AsyncMock(return_value=[])
    create = AsyncMock(return_value=service_double)

    caplog.set_level(logging.INFO, logger="ariel")
    with patch("osprey.services.ariel_search.create_ariel_service", create):
        app = create_app(config_file)
        with TestClient(app) as client:
            capabilities = client.get("/api/capabilities")
            entries = client.get("/api/entries")

    assert capabilities.status_code == 200
    payload = capabilities.json()
    assert payload["status"] == "configuration_invalid"
    assert payload["config_errors"] == [refusal]
    assert payload["remedy"] == (remedy or REMEDY_NAMED_KEY)
    assert entries.status_code == 200
    assert app.state.ariel_service is service_double
    assert refusal in _banner(caplog, "CONFIGURATION INVALID")
    _assert_no_banner(caplog, "DATABASE NOT AVAILABLE")


def test_no_config_file_at_all(tmp_path: Path, monkeypatch, caplog):
    """No config.yml anywhere: the panel starts and names CONFIG_FILE."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("CONFIG_FILE", raising=False)
    create = AsyncMock()

    app = _start(None, create, caplog)

    assert app.state.config_status == "configuration_invalid"
    assert app.state.ariel_config is None
    assert app.state.config_path is None
    assert app.state.ariel_service is None
    assert "No config.yml found" in app.state.config_errors[0]
    assert "CONFIG_FILE" in app.state.config_remedy
    assert "ariel.vocabulary.path" not in app.state.config_remedy
    # No config means no database attempt, so no database banner.
    create.assert_not_awaited()
    _banner(caplog, "CONFIGURATION INVALID")
    _assert_no_banner(caplog, "DATABASE NOT AVAILABLE")


def test_legacy_pipelines_section(tmp_path: Path, caplog):
    """A legacy ariel.pipelines section is a configuration error, not a crash."""
    config_file = _write_config(
        tmp_path,
        {"database": {"uri": DSN}, "pipelines": {"rag": {"enabled": True}}},
    )
    create = AsyncMock()

    app = _start(config_file, create, caplog)

    assert app.state.config_status == "configuration_invalid"
    assert app.state.ariel_config is None
    assert app.state.config_path == config_file
    assert "pipelines" in app.state.config_errors[0]
    assert (
        app.state.config_remedy
        == "fix the named key under `config:` in profile.yml, run `osprey build` and restart"
    )
    create.assert_not_awaited()
    _banner(caplog, "CONFIGURATION INVALID")


def test_pre_existing_validate_error_is_a_warning(tmp_path: Path, service_double, caplog):
    """A missing semantic model warns; the service is still constructed."""
    vocabulary_file = tmp_path / "vocabulary.yml"
    vocabulary_file.write_text(VALID_VOCABULARY)
    config_file = _write_config(
        tmp_path,
        {
            "database": {"uri": DSN},
            "search_modules": {"semantic": {"enabled": True}},
            "vocabulary": {"enabled": True, "path": "vocabulary.yml"},
        },
    )
    create = AsyncMock(return_value=service_double)

    app = _start(config_file, create, caplog)

    assert app.state.config_status == "configuration_warning"
    assert app.state.config_errors == [
        "search_modules.semantic.model is required when semantic search is enabled"
    ]
    assert (
        app.state.config_remedy
        == "fix the named key under `config:` in profile.yml, run `osprey build` and restart"
    )
    assert app.state.ariel_service is not None

    banner = _banner(caplog, "CONFIGURATION WARNING")
    assert "search_modules.semantic.model" in banner
    _assert_no_banner(caplog, "CONFIGURATION INVALID")


def test_clean_config_is_ok(tmp_path: Path, service_double, caplog):
    """A clean config leaves no errors and records the file it came from."""
    config_file = _write_config(tmp_path, {"database": {"uri": DSN}})
    create = AsyncMock(return_value=service_double)

    app = _start(config_file, create, caplog)

    assert app.state.config_status == "ok"
    assert app.state.config_errors == []
    assert app.state.config_remedy is None
    assert app.state.config_path == config_file
    assert app.state.ariel_service is not None
    _assert_no_banner(caplog, "CONFIGURATION")


def test_relative_vocabulary_path_resolves_against_the_config_dir(
    tmp_path: Path, monkeypatch, service_double, caplog
):
    """CONFIG_FILE outside the CWD: a relative vocabulary path follows the file."""
    project = tmp_path / "project"
    project.mkdir()
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (project / "vocabulary.yml").write_text(VALID_VOCABULARY)
    config_file = _write_config(
        project,
        {
            "database": {"uri": DSN},
            "vocabulary": {"enabled": True, "path": "vocabulary.yml"},
        },
    )

    monkeypatch.chdir(elsewhere)
    monkeypatch.setenv("CONFIG_FILE", str(config_file))
    create = AsyncMock(return_value=service_double)

    # No explicit config_path: discovery must find CONFIG_FILE and resolve the
    # relative vocabulary path against ITS directory, not the process CWD.
    app = _start(None, create, caplog)

    assert app.state.config_status == "ok"
    assert app.state.config_errors == []
    assert app.state.config_path == config_file
    assert app.state.ariel_config.loaded_vocabulary is not None
    assert app.state.ariel_config.vocabulary_active is True


def test_database_down_with_clean_config(tmp_path: Path, caplog):
    """A dead database with a clean config keeps the existing degraded banner."""
    config_file = _write_config(tmp_path, {"database": {"uri": DSN}})
    dead_db = AsyncMock(side_effect=RuntimeError("connection refused"))

    app = _start(config_file, dead_db, caplog)

    assert app.state.config_status == "ok"
    assert app.state.config_errors == []
    assert app.state.ariel_service is None

    banner = _banner(caplog, "DATABASE NOT AVAILABLE")
    assert "DEGRADED MODE" in banner
    assert "connection refused" in banner
    _assert_no_banner(caplog, "CONFIGURATION INVALID")


def test_a_deployment_registry_survives_the_panel_lifespan(tmp_path: Path, service_double, caplog):
    """The panel reads the registry its own configuration names."""
    from osprey.registry import get_registry

    registry_file = _write_registry(tmp_path)
    config_file = _write_config(
        tmp_path,
        {"database": {"uri": DSN}},
        extra={"registry_path": str(registry_file), "project_root": str(tmp_path)},
    )

    _start(config_file, AsyncMock(return_value=service_double), caplog)

    assert get_registry().registry_path == str(registry_file)
    assert "project_logbook" in get_registry().list_ariel_ingestion_adapters()


def test_the_panel_keeps_the_registry_the_process_already_built(
    tmp_path: Path, service_double, caplog
):
    """A panel that shares a process does not take that process's registry away."""
    from osprey.registry import get_registry

    config_file = _write_config(tmp_path, {"database": {"uri": DSN}})
    primed = get_registry(config_path=str(config_file))
    primed.initialize(silent=True)

    _start(config_file, AsyncMock(return_value=service_double), caplog)

    assert get_registry() is primed


def test_a_panel_with_no_config_builds_no_registry(tmp_path: Path, monkeypatch, caplog):
    """A panel with no config has no service.

    Every route that resolves a component refuses before it reads a registry, so
    there is nothing to build one from and nothing that wants one.
    """
    import osprey.registry.manager

    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("CONFIG_FILE", raising=False)

    app = _start(None, AsyncMock(), caplog)

    assert app.state.ariel_service is None
    assert osprey.registry.manager._registry is None
    _banner(caplog, "Skipping registry initialization")


def test_load_ariel_config_with_path_returns_the_resolved_file(tmp_path: Path):
    """The sibling loader reports the file the dictionary was read from."""
    from osprey.interfaces.ariel.app import load_ariel_config, load_ariel_config_with_path

    config_file = _write_config(tmp_path, {"database": {"uri": DSN}})

    config_dict, path = load_ariel_config_with_path(config_file)

    assert path == config_file
    assert config_dict["database"]["uri"] == DSN
    # The old entry point stays a pure delegation.
    assert load_ariel_config(config_file) == config_dict


class TestConfigSearchPrecedence:
    """``CONFIG_FILE`` outranks the container guess, in both readers.

    Two orders lived in one package: the loader searched ``/app/config.yml``
    before ``CONFIG_FILE``, the settings routes searched ``CONFIG_FILE`` before
    ``/app``. Nothing puts a config at ``/app/config.yml`` in the shipped layout
    (the image lands the project at ``/app/<project>/``), so the loader's order
    was both wrong and a way for a stale mount to win over the variable an
    operator explicitly set.
    """

    def test_config_file_outranks_the_container_mount(self, tmp_path, monkeypatch):
        from osprey.interfaces.ariel.app import load_ariel_config_with_path

        (tmp_path / "declared").mkdir()
        declared = _write_config(tmp_path / "declared", {"database": {"uri": DSN}})
        mounted = tmp_path / "mounted" / "config.yml"
        mounted.parent.mkdir(parents=True, exist_ok=True)
        mounted.write_text("ariel: {database: {uri: 'postgresql://stale/stale'}}\n")

        monkeypatch.setenv("CONFIG_FILE", str(declared))
        monkeypatch.setattr("osprey.interfaces.ariel.app._CONTAINER_CONFIG_PATH", mounted)

        _, path = load_ariel_config_with_path()

        assert path == declared

    def test_an_explicit_argument_still_wins(self, tmp_path, monkeypatch):
        from osprey.interfaces.ariel.app import load_ariel_config_with_path

        (tmp_path / "argument").mkdir()
        (tmp_path / "other").mkdir()
        argument = _write_config(tmp_path / "argument", {"database": {"uri": DSN}})
        other = _write_config(tmp_path / "other", {"database": {"uri": DSN}})
        monkeypatch.setenv("CONFIG_FILE", str(other))

        _, path = load_ariel_config_with_path(argument)

        assert path == argument

    def test_the_remedy_leads_with_the_variable(self):
        from osprey.interfaces.ariel.app import REMEDY_NO_CONFIG_FILE

        assert REMEDY_NO_CONFIG_FILE.startswith("set CONFIG_FILE")


@pytest.mark.parametrize(
    ("web_section", "variable", "expected"),
    [
        (None, None, False),
        ({"config_panel": {"enabled": False}}, None, False),
        ({"config_panel": {"enabled": "false"}}, None, False),
        ({"config_panel": {"enabled": "${OSPREY_TEST_CONFIG_PANEL:-false}"}}, None, False),
        ({"config_panel": {"enabled": "${OSPREY_TEST_CONFIG_PANEL}"}}, "false", False),
        ({"config_panel": {"enabled": "${OSPREY_TEST_CONFIG_PANEL}"}}, None, False),
        ({"config_panel": {"enabled": True}}, None, True),
    ],
)
def test_the_config_panel_gate_matches_the_web_terminal(
    tmp_path: Path, monkeypatch, web_section, variable, expected
):
    """The panel and the terminal answer the gate out of one file with one reader."""
    from osprey.interfaces.ariel.app import _resolve_privilege_gates
    from osprey.interfaces.web_terminal.config_view import resolve_privilege_gates

    if variable is None:
        monkeypatch.delenv("OSPREY_TEST_CONFIG_PANEL", raising=False)
    else:
        monkeypatch.setenv("OSPREY_TEST_CONFIG_PANEL", variable)
    extra = {"web": web_section} if web_section is not None else None
    config_file = _write_config(tmp_path, {"database": {"uri": DSN}}, extra)

    ariel = _resolve_privilege_gates(config_file).config_panel_enabled
    terminal = resolve_privilege_gates(config_file).config_panel_enabled

    assert ariel is expected
    assert ariel == terminal


def test_a_variable_reference_closes_the_panel_through_the_lifespan(
    tmp_path: Path, monkeypatch, service_double, caplog
):
    """A defaulted reference to false closes the Config panel on ARIEL's startup."""
    monkeypatch.delenv("OSPREY_TEST_CONFIG_PANEL", raising=False)
    config_file = _write_config(
        tmp_path,
        {"database": {"uri": DSN}},
        {"web": {"config_panel": {"enabled": "${OSPREY_TEST_CONFIG_PANEL:-false}"}}},
    )

    app = _start(config_file, AsyncMock(return_value=service_double), caplog)

    assert app.state.config_panel_enabled is False


def test_the_gate_is_the_shipped_default_when_no_config_was_resolved():
    from osprey.interfaces.ariel.app import _resolve_privilege_gates

    assert _resolve_privilege_gates(None).config_panel_enabled is True


_UNREADABLE_CONFIGS = {
    "broken-yaml": "ariel: [unclosed\n  database: {\n",
    "not-a-mapping": "- ariel\n- web\n",
}


@pytest.mark.parametrize("breakage", sorted(_UNREADABLE_CONFIGS))
def test_an_unreadable_config_closes_the_panel_through_the_lifespan(
    tmp_path: Path, service_double, caplog, breakage
):
    config_file = tmp_path / "config.yml"
    config_file.write_text(_UNREADABLE_CONFIGS[breakage])

    app = _start(config_file, AsyncMock(return_value=service_double), caplog)

    assert app.state.config_panel_enabled is False
    assert app.state.config_unreadable_path == config_file
    assert app.state.config_errors[0] == unreadable_config_refusal(config_file)


def test_an_unreadable_config_refuses_the_settings_editor(tmp_path: Path, service_double, caplog):
    from osprey.interfaces.ariel import create_app

    config_file = tmp_path / "config.yml"
    config_file.write_text(_UNREADABLE_CONFIGS["broken-yaml"])
    before = config_file.read_bytes()

    caplog.set_level(logging.INFO, logger="ariel")
    with patch(
        "osprey.services.ariel_search.create_ariel_service",
        AsyncMock(return_value=service_double),
    ):
        app = create_app(config_file)
        with TestClient(app) as client:
            responses = [
                client.get("/api/config"),
                client.put("/api/config", json={"content": "ariel: {}\n"}),
            ]

    for response in responses:
        assert response.status_code == 403
        assert response.json()["detail"] == unreadable_config_refusal(config_file)
    assert config_file.read_bytes() == before


@pytest.mark.wallclock
def test_a_silent_store_ends_start_up_with_its_name_and_the_deadline(
    tmp_path: Path, monkeypatch, caplog
):
    """A store that takes the connection and never answers is not served
    around: start-up raises the store's name and the deadline, so the process
    ends on that line instead of waiting for its health check."""
    import time

    from osprey.interfaces.ariel import create_app
    from osprey.services.ariel_search.exceptions import StoreSilentError
    from tests.services.ariel_search._silent_store import (
        MARGIN_S,
        SHORT_DEADLINE_S,
        silent_store,
        silent_uri,
    )

    monkeypatch.setattr("osprey.interfaces.ariel.app._STORE_DEADLINE_S", SHORT_DEADLINE_S)
    caplog.set_level(logging.INFO, logger="ariel")
    with silent_store() as port:
        app = create_app(_write_config(tmp_path, {"database": {"uri": silent_uri(port)}}))
        started = time.monotonic()
        with pytest.raises(StoreSilentError) as raised, TestClient(app):
            pytest.fail("the app served a request against a silent store")
        elapsed = time.monotonic() - started

    said = f"the ARIEL store at 127.0.0.1:{port}/ariel did not answer within {SHORT_DEADLINE_S:g} s"
    assert str(raised.value) == said
    assert SHORT_DEADLINE_S <= elapsed < SHORT_DEADLINE_S + MARGIN_S
    assert [r.getMessage() for r in caplog.records].count(said) == 1
    _assert_no_banner(caplog, "DATABASE NOT AVAILABLE")


def test_a_refused_store_still_starts_degraded(tmp_path: Path, caplog):
    """A store that refuses is a known state the panel serves around."""
    from osprey_connectors_tests._harness._ports import reserved_port

    with reserved_port() as port:
        uri = f"postgresql://ariel@127.0.0.1:{port}/ariel"
        config_file = _write_config(tmp_path, {"database": {"uri": uri}})
        from osprey.interfaces.ariel import create_app

        caplog.set_level(logging.INFO, logger="ariel")
        app = create_app(config_file)
        with TestClient(app) as client:
            assert client.get("/health").status_code == 200

    assert app.state.ariel_service is None
    assert "DEGRADED MODE" in _banner(caplog, "DATABASE NOT AVAILABLE")
