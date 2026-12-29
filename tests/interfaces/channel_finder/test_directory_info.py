"""What ``/api/info`` tells the Channels panel beside its paradigm.

The channel directory: the descriptor and the mount. Every test runs the real
lifespan against a config, with the real ``DirectoryService`` behind it. The
section's absence is today's panel exactly; a malformed section is today's
panel with a warning.

The machine state view: one yes or no, computed once when the app starts.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("osprey_connectors.service_answers")

from fastapi import APIRouter, FastAPI
from fastapi.testclient import TestClient

from osprey.interfaces.channel_finder import directory_api
from osprey.interfaces.channel_finder.directory_values_ipc import ValueRow
from osprey.services.channel_directory import _connectors, service
from osprey.services.channel_directory.vocabulary import EPICS_WORDS, NEUTRAL_WORDS
from osprey_connectors import control_context
from osprey_connectors.alarm_state import AlarmStateRecord
from osprey_connectors.directory import ChannelDirectory, DirectoryPage, DirectoryRow
from osprey_connectors.factory import ConnectorFactory
from osprey_connectors.service_answers import Source
from osprey_facility import reading
from tests._facility_file import write_facility_document

_APP_LOGGER = "osprey.interfaces.channel_finder.app"
_CONFIG_SEAM = "osprey_connectors.workspace.load_osprey_config"
_FIXTURE = Path(__file__).parent / "fixtures" / "directory_routes.json"

VA_BUILD = {"type": "virtual_accelerator"}
LIVE_BUILD = {"type": "epics"}
LABELLED = {"type": "labelled", "settings": {"url": "http://directory.example"}}


class LabelledDirectory(ChannelDirectory):
    """A facility directory of an out-of-tree type."""

    async def search(self, query: Any, deadline: float) -> Any:
        raise NotImplementedError

    async def count(self, query: Any, deadline: float) -> Any:
        raise NotImplementedError

    async def describe(self, name: str, deadline: float) -> Any:
        raise NotImplementedError

    async def property_names(self, deadline: float) -> Any:
        raise NotImplementedError

    async def property_values(self, name: str, prefix: str | None, deadline: float) -> Any:
        raise NotImplementedError

    async def probe(self, deadline: float) -> Any:
        raise NotImplementedError


class _Record:
    """Where the stubbed control-context record points; ``None`` is no record."""

    def __init__(self) -> None:
        self.value: Any = None

    def move(self, target: str, generation: int) -> None:
        self.value = control_context.ControlContext(target=target, generation=generation)


@pytest.fixture(autouse=True)
def record(monkeypatch: pytest.MonkeyPatch) -> _Record:
    holder = _Record()
    monkeypatch.setattr(control_context, "read_record", lambda **_: holder.value)
    return holder


@pytest.fixture(autouse=True)
def labelled(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(
        ConnectorFactory._service_backends["directory"], "labelled", LabelledDirectory
    )


@pytest.fixture(autouse=True)
def probe_router(monkeypatch: pytest.MonkeyPatch) -> None:
    """One route on the mounting point, so a mount is visible while its routes are stubs."""
    router = APIRouter()

    @router.get("/probe")
    async def probe() -> dict[str, str]:
        return {"mounted": "yes"}

    monkeypatch.setattr(directory_api, "router", router)


@pytest.fixture(autouse=True)
def _no_config_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("OSPREY_CONFIG", str(tmp_path / "config.yml"))


def _config(
    control_system: dict[str, Any],
    section: dict[str, Any] | None,
    **extra: Any,
) -> dict[str, Any]:
    config: dict[str, Any] = {
        "channel_finder": {
            "pipeline_mode": "in_context",
            "pipelines": {"in_context": {"database": {"path": "/tmp/db.json", "type": "flat"}}},
        },
        "control_system": control_system,
    }
    if control_system == VA_BUILD:
        config["services"] = {"virtual_accelerator": {"port": 5064}}
    if section is not None:
        config["channel_directory"] = section
    config.update(extra)
    return config


@pytest.fixture()
def start(mock_registry, monkeypatch: pytest.MonkeyPatch):  # noqa: ARG001
    """Create the app over a config and enter its lifespan."""

    @contextmanager
    def started(config: dict[str, Any]) -> Iterator[tuple[FastAPI, TestClient]]:
        monkeypatch.setattr(_CONFIG_SEAM, lambda: config)
        from osprey.interfaces.channel_finder.app import create_app

        app = create_app(project_cwd="/tmp/test-project")
        with TestClient(app) as client:
            yield app, client

    return started


def _info(start, config: dict[str, Any]) -> dict[str, Any]:
    with start(config) as (_app, client):
        return client.get("/api/info").json()


def _directory_paths(app: FastAPI) -> list[str]:
    return [path for path in app.openapi()["paths"] if path.startswith("/api/directory")]


# -- absent, malformed ---------------------------------------------------------


def test_without_the_section_the_info_payload_is_unchanged(start) -> None:
    with start(_config(VA_BUILD, None)) as (app, client):
        info = client.get("/api/info").json()
        assert "directory" not in info
        assert _directory_paths(app) == []
        assert not hasattr(app.state, "directory_service")


def test_a_null_section_is_an_absent_one(start) -> None:
    config = _config(VA_BUILD, None)
    config["channel_directory"] = None
    with start(config) as (app, client):
        assert "directory" not in client.get("/api/info").json()
        assert _directory_paths(app) == []


def test_a_malformed_section_warns_and_serves_todays_panel(start, caplog) -> None:
    caplog.set_level(logging.WARNING, logger=_APP_LOGGER)
    with start(_config(LIVE_BUILD, {"type": "labelled"})) as (app, client):
        info = client.get("/api/info").json()
        assert "directory" not in info
        assert info["pipeline_type"] == "in_context"
        assert _directory_paths(app) == []
        assert client.get("/api/directory/probe").status_code == 404
    warnings = [r.getMessage() for r in caplog.records if r.name == _APP_LOGGER]
    assert any("channel_directory.settings.url" in message for message in warnings)


# -- configured ----------------------------------------------------------------


def test_a_configured_section_mounts_the_directory_routes(start) -> None:
    with start(_config(VA_BUILD, {})) as (app, client):
        assert _directory_paths(app) == ["/api/directory/probe"]
        assert client.get("/api/directory/probe").json() == {"mounted": "yes"}
        assert isinstance(app.state.directory_service, service.DirectoryService)


def test_the_descriptor_is_present_when_configured(start) -> None:
    info = _info(start, _config(VA_BUILD, {}))

    assert info["directory"] == {
        "label": "All PVs",
        "target": "va",
        "words": {
            "live": NEUTRAL_WORDS.as_json(),
            "va": EPICS_WORDS.as_json(),
            "standin": EPICS_WORDS.as_json(),
        },
        "configured_services": [],
        "canopy": False,
        "ariel": False,
    }
    assert info["pipeline_type"] == "in_context"


def test_the_descriptor_serves_each_targets_words(start, record: _Record) -> None:
    config = _config({"type": "tango"}, LABELLED)
    config["services"] = {"virtual_accelerator": {"port": 5064}}
    with start(config) as (_app, client):
        on_live = client.get("/api/info").json()["directory"]
        record.move("va", 1)
        on_va = client.get("/api/info").json()["directory"]

    assert (on_live["target"], on_live["label"]) == ("live", "Attributes")
    assert on_live["words"]["live"] == {
        "channel": "attribute",
        "channels": "attributes",
        "server": "device server",
        "servers": "device servers",
        "directory": "Attributes",
        "servers_view": "Device servers",
    }
    assert (on_va["target"], on_va["label"]) == ("va", "All PVs")
    assert on_va["words"] == on_live["words"]


def test_the_label_is_all_channels_on_every_target_whatever_answers(start, record: _Record) -> None:
    config = _config(LIVE_BUILD, LABELLED)
    config["services"] = {"virtual_accelerator": {"port": 5064}}
    with start(config) as (_app, client):
        assert client.get("/api/info").json()["directory"]["label"] == "All PVs"
        record.move("va", 1)
        assert client.get("/api/info").json()["directory"]["label"] == "All PVs"
        record.move("live", 2)
        assert client.get("/api/info").json()["directory"]["label"] == "All PVs"


def test_a_va_only_section_at_live_is_labelled_in_the_neutral_words(start, record: _Record) -> None:
    record.move("live", 1)

    info = _info(start, _config(VA_BUILD, {}))

    assert info["directory"]["label"] == "Channels"


def test_configured_services_follow_the_section(start, tmp_path: Path) -> None:
    replay = tmp_path / "alarms.ndjson"
    replay.write_text("", encoding="utf-8")
    section = {
        **LABELLED,
        "alarm_log": {"type": "alarm_logger", "settings": {"url": "http://alarms.example"}},
        "alarm_state": {"replay_file": "alarms.ndjson"},
        "put_log": {"type": "put_log", "settings": {"url": "http://puts.example"}},
    }

    info = _info(start, _config(LIVE_BUILD, section))

    assert info["directory"]["configured_services"] == ["alarm_log", "alarm_state", "put_log"]


def test_an_archive_serving_a_target_is_a_configured_service(start) -> None:
    appliance = {"type": "epics_archiver", "settings": {"url": "http://archiver.example"}}
    no_address = {"type": "epics_archiver", "settings": {}}

    served = _info(start, _config(LIVE_BUILD, {}, archiver=appliance))["directory"]
    unserved = _info(start, _config(LIVE_BUILD, {}, archiver=no_address))["directory"]
    mock = _info(start, _config(VA_BUILD, {}, archiver={"type": "mock_archiver"}))["directory"]

    assert served["configured_services"] == ["archive"]
    assert unserved["configured_services"] == []
    assert mock["configured_services"] == []


def test_a_deployment_that_keeps_no_history_has_no_archive_service(start) -> None:
    stated = {"type": "no_archiver", "settings": {"url": "http://archiver.example"}}

    on_va = _info(start, _config(VA_BUILD, {}, archiver=stated))["directory"]
    on_live = _info(start, _config(LIVE_BUILD, {}, archiver=stated))["directory"]

    assert on_va["configured_services"] == []
    assert on_live["configured_services"] == []


def test_a_missing_replay_file_still_serves_the_directory(start) -> None:
    section = {"alarm_state": {"replay_file": "replays/not-there.ndjson"}}
    with start(_config(VA_BUILD, section)) as (app, client):
        info = client.get("/api/info").json()
        assert info["directory"]["configured_services"] == ["alarm_state"]
        assert _directory_paths(app) == ["/api/directory/probe"]


# -- canopy and ariel ----------------------------------------------------------


def test_canopy_says_the_panel_is_configured(start) -> None:
    on = _config(VA_BUILD, {}, web={"panels": {"canopy": {}}})
    off = _config(VA_BUILD, {}, web={"panels": {"canopy": {"enabled": False}}})

    assert _info(start, on)["directory"]["canopy"] is True
    assert _info(start, off)["directory"]["canopy"] is False


def test_ariel_needs_the_panel_and_a_section(start) -> None:
    section = {"database": {"url": "postgresql://ariel.example/logbook"}}
    selected = _config(VA_BUILD, {}, web={"panels": {"ariel": True}}, ariel=section)
    not_selected = _config(VA_BUILD, {}, web={"panels": {"canopy": True}}, ariel=section)
    no_section = _config(VA_BUILD, {}, web={"panels": {"ariel": True}})

    descriptor = _info(start, selected)["directory"]
    assert descriptor["ariel"] is True
    assert descriptor["configured_services"] == ["logbook"]
    assert _info(start, not_selected)["directory"]["ariel"] is False
    assert _info(start, no_section)["directory"]["ariel"] is False


# -- the machine state view ----------------------------------------------------

NO_LIST = {"identity": {"code": "demo", "name": "Demo"}}
LIST = {**NO_LIST, "machine_state": [{"channel": "DEMO:MAG:SP"}]}
VIEW_ON = {"panels": {"machine-state": {"enabled": True, "door_only": True}}}
REAL_MACHINE = {"type": "epics", "connector": {"epics": {"gateways": {}, "timeout": 5.0}}}
SIMULATOR_AND_LIVE = {
    "type": "virtual_accelerator",
    "connector": {"epics": {"gateways": {}, "timeout": 5.0}},
}


def _machine_state(
    start,
    render_root: Path,
    *,
    control_system: dict[str, Any] = REAL_MACHINE,
    section: dict[str, Any] | None = None,
    web: dict[str, Any] | None = VIEW_ON,
    document: dict[str, Any] | None = LIST,
) -> Any:
    """The ``machine_state`` answer of a render holding *document*, ``None`` for no file."""
    if document is not None:
        write_facility_document(render_root, document)
    extra = {} if web is None else {"web": web}
    return _info(start, _config(control_system, section, **extra))["machine_state"]


def test_the_view_is_there_with_the_application_a_list_and_the_real_machine(
    start, tmp_path: Path
) -> None:
    assert _machine_state(start, tmp_path) is True


def test_the_view_does_not_follow_the_channel_directory(start, tmp_path: Path) -> None:
    assert _machine_state(start, tmp_path, section=LABELLED) is True
    assert _machine_state(start, tmp_path, section=LABELLED, web=None) is False


def test_a_real_machine_beside_the_simulator_is_enough(start, tmp_path: Path) -> None:
    assert _machine_state(start, tmp_path, control_system=SIMULATOR_AND_LIVE) is True


@pytest.mark.parametrize(
    "missing",
    [
        pytest.param({"web": None}, id="application not enabled"),
        pytest.param(
            {"web": {"panels": {"machine-state": {"enabled": False}}}}, id="application off"
        ),
        pytest.param({"web": {"panels": None}}, id="no panels"),
        pytest.param({"document": NO_LIST}, id="facility without a list"),
        pytest.param({"document": {**NO_LIST, "machine_state": []}}, id="empty list"),
        pytest.param({"document": None}, id="no facility file"),
        pytest.param({"control_system": VA_BUILD}, id="simulator only"),
        pytest.param({"control_system": LIVE_BUILD}, id="real machine without its connector"),
        pytest.param(
            {"control_system": {"type": "standin", "connector": {"standin": {"port": 5064}}}},
            id="stand-in only",
        ),
    ],
)
def test_without_one_of_the_three_there_is_no_view(
    start, tmp_path: Path, missing: dict[str, Any]
) -> None:
    assert _machine_state(start, tmp_path, **missing) is False


def test_the_view_is_told_when_no_pipeline_is_configured(start, tmp_path: Path) -> None:
    write_facility_document(tmp_path, LIST)
    config = _config(REAL_MACHINE, None, web=VIEW_ON)
    del config["channel_finder"]

    info = _info(start, config)

    assert info["pipeline_type"] is None
    assert info["machine_state"] is True


def test_the_facility_file_is_not_read_again_for_a_request(
    start, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_facility_document(tmp_path, LIST)
    checked: list[str] = []
    check_header = reading.check_header

    def counted(document: object, source: str) -> None:
        checked.append(source)
        check_header(document, source)

    monkeypatch.setattr(reading, "check_header", counted)
    with start(_config(REAL_MACHINE, None, web=VIEW_ON)) as (_app, client):
        at_start = len(checked)
        (tmp_path / "facility.json").unlink()
        answers = [client.get("/api/info").json()["machine_state"] for _ in range(2)]

    assert at_start > 0
    assert answers == [True, True]
    assert len(checked) == at_start


# -- the shared routes fixture -------------------------------------------------


def _routes() -> dict[str, Any]:
    return json.loads(_FIXTURE.read_text(encoding="utf-8"))


def test_the_fixture_names_every_json_panel_route() -> None:
    assert set(_routes()) == {
        "search",
        "search no source",
        "count",
        "pv/{name}",
        "ioc/{name}",
        "logbook/availability",
        "alarms",
        "archive",
        "values",
        "fleet",
    }


def test_the_fixture_search_is_a_directory_page() -> None:
    page = _routes()["search"]
    contract = {served: field for field, served in _connectors.SERVED_FIELD.items()}
    rows = [
        DirectoryRow(
            **{
                contract.get(k, k): v
                for k, v in row.items()
                if k not in ("origin", "alarm", "archived")
            }
        )
        for row in page["rows"]
    ]
    states = {row["name"]: AlarmStateRecord(**row["alarm"]) for row in page["rows"] if row["alarm"]}
    held = frozenset(row["name"] for row in page["rows"] if row["archived"])
    served = page["source"]
    source = Source(
        kind="directory",
        target=served["target"],
        service=served["service"],
        rehearsal=served["rehearsal"],
    )
    rebuilt = DirectoryPage(**{**page, "source": source, "rows": rows})
    payload = _connectors.as_payload(rebuilt, {served["target"]: EPICS_WORDS})
    payload["rows"] = [
        service._served_row(row, served["origin"], states, held)
        for row, served in zip(rows, page["rows"], strict=True)
    ]

    assert payload == page


def test_the_fixture_value_rows_carry_int_severity_and_iso_timestamps() -> None:
    values = _routes()["values"]

    assert [ValueRow.from_wire(row).to_wire() for row in values] == values
    found = [row for row in values if row["outcome"] == "found"]
    assert found
    for row in found:
        assert isinstance(row["severity"], int)
        assert datetime.fromisoformat(row["timestamp"]).tzinfo is not None
