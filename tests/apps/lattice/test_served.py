"""Simulated models: a simulated line's channels read fresh, as the single-pass tables."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from lattice_app.catalog import ANALYSES, DECK
from lattice_app.config import Engine, Model, Settings, Setup, load_settings
from lattice_app.served import DEADLINE_S, ServedReader, Wire
from lattice_app.server import create_app

from osprey_connectors.control_system._base import ChannelValue
from osprey_connectors.errors import ConnectorUnavailableError
from osprey_connectors.simulation.engines import Linear
from tests._builds import BuiltProject
from tests.apps.lattice.test_backend import Runner

#: What a pyorbit-like line serves: waveforms sampled on ``s`` and three BPMs.
LINE_QUANTITIES: tuple[dict[str, Any], ...] = (
    {"quantity": "s", "address": "LN:BEAM:S", "s": None, "s_source": "LN:BEAM:S"},
    {"quantity": "energy", "address": "LN:BEAM:ENERGY", "s": None, "s_source": "LN:BEAM:S"},
    {"quantity": "size_x", "address": "LN:BEAM:SIZE:X", "s": None, "s_source": "LN:BEAM:S"},
    {"quantity": "size_y", "address": "LN:BEAM:SIZE:Y", "s": None, "s_source": "LN:BEAM:S"},
    {"quantity": "size_z", "address": "LN:BEAM:SIZE:Z", "s": None, "s_source": "LN:BEAM:S"},
    {"quantity": "bpm_x", "address": "LN:BPM2:POSITION:X", "s": 4.0, "s_source": None},
    {"quantity": "bpm_y", "address": "LN:BPM2:POSITION:Y", "s": 4.0, "s_source": None},
    {"quantity": "bpm_phase", "address": "LN:BPM2:PHASE", "s": 4.0, "s_source": None},
    {"quantity": "bpm_phase_advance", "address": "LN:BPM2:PHASE:ADVANCE", "s": 4.0},
    {"quantity": "bpm_x", "address": "LN:BPM1:POSITION:X", "s": 1.5, "s_source": None},
    {"quantity": "bpm_y", "address": "LN:BPM1:POSITION:Y", "s": 1.5, "s_source": None},
    {"quantity": "bpm_phase_advance", "address": "LN:BPM1:PHASE:ADVANCE", "s": 1.5},
)

VALUES: dict[str, Any] = {
    "LN:BEAM:S": [0.0, 1.5, 4.0],
    "LN:BEAM:ENERGY": [2.5, 2.6, float("nan")],
    "LN:BEAM:SIZE:X": [1e-3, 2e-3, 3e-3],
    "LN:BEAM:SIZE:Y": [1e-3, 1e-3, 1e-3],
    "LN:BEAM:SIZE:Z": [1e-2, 1e-2, 1e-2],
    "LN:BPM1:POSITION:X": 1e-4,
    "LN:BPM1:POSITION:Y": -2e-4,
    "LN:BPM1:PHASE:ADVANCE": float("nan"),
    "LN:BPM2:POSITION:X": 3e-4,
    "LN:BPM2:POSITION:Y": 0.0,
    "LN:BPM2:PHASE:ADVANCE": 42.0,
    "LN:BPM2:PHASE": 17.0,
}

LINE_WIRES = {
    entry["address"]: Wire(element=entry["address"].split(":")[1], curve=None)
    for entry in LINE_QUANTITIES
    if entry["quantity"].startswith("bpm_")
}


class Connector:
    """A connector that answers from a table, counts its reads, and can hang or fail."""

    def __init__(
        self,
        values: Mapping[str, Any] = VALUES,
        *,
        hang: bool = False,
        fail: Exception | None = None,
    ) -> None:
        self.values = dict(values)
        self.hang = hang
        self.fail = fail
        self.reads: list[str] = []
        self.disconnected = False

    async def read_channel(self, address: str, _timeout: float | None = None) -> ChannelValue:
        self.reads.append(address)
        if self.hang:
            await asyncio.Event().wait()
        if self.fail is not None:
            raise self.fail
        if address not in self.values:
            raise ConnectorUnavailableError(f"{address} is not served")
        return ChannelValue(value=self.values[address], timestamp=datetime.now(UTC))

    async def disconnect(self) -> None:
        self.disconnected = True


class ConnectorFor:
    """Builds the one connector, once per build, and records the targets asked for."""

    def __init__(self, connector: Connector | None = None, *, hang: bool = False) -> None:
        self.connector = connector or Connector()
        self.hang = hang
        self.targets: list[str] = []

    async def __call__(self, target: str) -> Connector:
        self.targets.append(target)
        if self.hang:
            await asyncio.Event().wait()
        return self.connector


def _served(
    name: str = "LINE",
    quantities: Sequence[Mapping[str, Any]] = LINE_QUANTITIES,
    analyses: Sequence[str] = ("beam_profile", "bpm_readings"),
) -> Model:
    return Model(
        name=name,
        label=name,
        deck=Path(),
        engine=Engine("pyorbit", (), frozenset()),
        engine_settings={},
        energies_gev=(),
        setups={analysis: Setup(True, {}, 120.0) for analysis in analyses},
        served=True,
        served_quantities=tuple(quantities),
    )


def _reader(
    connector_for: ConnectorFor | None = None,
    *,
    target: str = "va",
    wires: Mapping[str, Wire] | None = None,
    deadline_s: float = DEADLINE_S,
) -> ServedReader:
    def wiring(_model: str) -> Mapping[str, Wire]:
        return LINE_WIRES if wires is None else wires

    return ServedReader(
        connector_for or ConnectorFor(),
        target=lambda: target,
        wiring=wiring,
        deadline_s=deadline_s,
    )


def _client(
    tmp_path: Path,
    reader: ServedReader,
    *models: Model,
    precompute: bool = False,
    runner: Runner | None = None,
) -> TestClient:
    (tmp_path / "sr.lte").write_text("ring: line=(q)\n")
    deck = load_settings({"models": [{"name": "sr", "deck": "sr.lte"}]}, tmp_path).models
    settings = Settings(models=(*deck, *(models or (_served(),))), precompute=precompute)
    app = create_app(settings, cache=tmp_path / "cache", runner=runner or Runner(), served=reader)
    return TestClient(app)


# -- the reader --------------------------------------------------------------------


async def test_beam_profile_is_the_waveforms_sampled_on_s() -> None:
    answer = await _reader().read(_served(), "beam_profile")

    assert answer["status"] == "ready"
    assert answer["read_at"].endswith("Z")
    profile = answer["tables"]["profile"]
    assert profile["columns"] == {
        "s": [0.0, 1.5, 4.0],
        "energy_mev": [2.5, 2.6, None],
        "size_x_m": [1e-3, 2e-3, 3e-3],
        "size_y_m": [1e-3, 1e-3, 1e-3],
        "size_z_m": [1e-2, 1e-2, 1e-2],
    }
    assert profile["units"]["s"] == "m" and profile["units"]["energy_mev"] == "MeV"


async def test_bpm_readings_are_one_row_per_bpm_at_its_device_s() -> None:
    connector_for = ConnectorFor()
    answer = await _reader(connector_for).read(_served(), "bpm_readings")

    columns = answer["tables"]["bpms"]["columns"]
    assert list(columns) == list(ANALYSES["bpm_readings"].columns("bpms"))
    assert columns == {
        "s": [1.5, 4.0],
        "bpm": ["BPM1", "BPM2"],
        "x_m": [1e-4, 3e-4],
        "y_m": [-2e-4, 0.0],
        "phase_advance_deg": [None, 42.0],
    }
    # The absolute phase is not taken as measured, and is never read.
    assert "LN:BPM2:PHASE" not in connector_for.connector.reads


async def test_every_read_is_fresh_and_carries_its_own_time() -> None:
    connector_for = ConnectorFor()
    reader = _reader(connector_for)
    first = await reader.read(_served(), "bpm_readings")
    connector_for.connector.values["LN:BPM1:POSITION:X"] = 5e-4
    second = await reader.read(_served(), "bpm_readings")

    assert first["tables"]["bpms"]["columns"]["x_m"][0] == 1e-4
    assert second["tables"]["bpms"]["columns"]["x_m"][0] == 5e-4
    assert connector_for.targets == ["va"]  # the connector is built once


async def test_a_wired_calibration_turns_the_channel_into_physics_units() -> None:
    wires = {
        address: Wire(wire.element, Linear(gain=0.001, offset=0.0))
        for address, wire in LINE_WIRES.items()
    }
    connector = Connector({**VALUES, "LN:BPM1:POSITION:X": 2.0})

    answer = await _reader(ConnectorFor(connector), wires=wires).read(_served(), "bpm_readings")

    assert answer["tables"]["bpms"]["columns"]["x_m"][0] == pytest.approx(0.002)


async def test_a_model_on_another_default_target_is_unavailable_with_that_reason() -> None:
    connector_for = ConnectorFor()
    answer = await _reader(connector_for, target="live").read(_served(), "bpm_readings")

    assert answer["status"] == "unavailable"
    assert "live" in answer["reason"]
    assert "tables" not in answer
    assert connector_for.targets == []


@pytest.mark.parametrize(
    "fail",
    [ConnectorUnavailableError("the gateway is down"), OSError("no route"), TimeoutError()],
)
async def test_a_connector_failure_is_unavailable(fail: Exception) -> None:
    answer = await _reader(ConnectorFor(Connector(fail=fail))).read(_served(), "beam_profile")

    assert answer["status"] == "unavailable"
    assert answer["reason"]


async def test_a_channel_the_simulator_does_not_serve_is_unavailable() -> None:
    values = {k: v for k, v in VALUES.items() if k != "LN:BEAM:SIZE:Z"}
    answer = await _reader(ConnectorFor(Connector(values))).read(_served(), "beam_profile")

    assert answer["status"] == "unavailable"
    assert "LN:BEAM:SIZE:Z" in answer["reason"]


async def test_waveforms_of_different_lengths_are_unavailable() -> None:
    values = {**VALUES, "LN:BEAM:ENERGY": [1.0, 2.0]}
    answer = await _reader(ConnectorFor(Connector(values))).read(_served(), "beam_profile")

    assert answer["status"] == "unavailable"


async def test_a_model_the_simulator_no_longer_serves_is_unavailable() -> None:
    def wiring(model: str) -> Mapping[str, Wire]:
        raise LookupError(f"the simulator does not serve {model}")

    reader = ServedReader(ConnectorFor(), target=lambda: "va", wiring=wiring)
    answer = await reader.read(_served(), "bpm_readings")

    assert answer["status"] == "unavailable"
    assert "does not serve LINE" in answer["reason"]


@pytest.mark.parametrize("where", ["connect", "read"])
async def test_a_hanging_connector_is_unavailable_in_bounded_time(where: str) -> None:
    connector_for = (
        ConnectorFor(hang=True) if where == "connect" else ConnectorFor(Connector(hang=True))
    )
    reader = _reader(connector_for, deadline_s=0.3)

    started = time.monotonic()
    answer = await reader.read(_served(), "beam_profile")
    probe = await reader.probe(_served())

    assert time.monotonic() - started < 2.0
    assert answer["status"] == "unavailable"
    assert probe is not None and probe["status"] == "unavailable"


def test_the_whole_read_is_bounded_well_under_the_tools_http_bound() -> None:
    from lattice_app.tools import MARGIN_S

    assert 0 < DEADLINE_S <= MARGIN_S / 2


async def test_the_probe_reads_one_channel() -> None:
    connector_for = ConnectorFor()
    assert await _reader(connector_for).probe(_served()) is None
    assert connector_for.connector.reads == ["LN:BEAM:S"]

    bpms_only = [entry for entry in LINE_QUANTITIES if entry["quantity"].startswith("bpm_")]
    connector_for = ConnectorFor()
    assert await _reader(connector_for).probe(_served(quantities=bpms_only)) is None
    assert len(connector_for.connector.reads) == 1


async def test_close_disconnects_the_connector() -> None:
    connector_for = ConnectorFor()
    reader = _reader(connector_for)
    await reader.read(_served(), "bpm_readings")
    await reader.close()

    assert connector_for.connector.disconnected


# -- the routes --------------------------------------------------------------------


def test_the_state_of_a_served_model_lists_only_its_single_pass_analyses(tmp_path: Path) -> None:
    with _client(tmp_path, _reader()) as client:
        state = client.get("/api/state", params={"model": "LINE"}).json()

    names = [analysis["name"] for analysis in state["analyses"]]
    assert "beam_profile" in names and "bpm_readings" in names
    line = next(model for model in state["models"] if model["name"] == "LINE")
    assert line["served"] is True
    assert line["energies_gev"] == [] and line["deck"] is None
    assert line["analyses"] == ["beam_profile", "bpm_readings"]
    assert state["selected"] == {"model": "LINE", "energy_gev": None}
    assert set(state["results"]) == {"beam_profile", "bpm_readings"}
    assert all(entry["status"] == "ready" for entry in state["results"].values())


def test_the_state_of_a_deck_model_never_offers_a_served_analysis(tmp_path: Path) -> None:
    with _client(tmp_path, _reader()) as client:
        state = client.get("/api/state", params={"model": "sr"}).json()

    sr = next(model for model in state["models"] if model["name"] == "sr")
    assert sr["served"] is False
    assert not {"beam_profile", "bpm_readings"} & set(sr["analyses"])
    assert not {"beam_profile", "bpm_readings"} & set(state["results"])


def test_the_state_answers_unavailable_per_analysis_on_a_failed_probe(tmp_path: Path) -> None:
    reader = _reader(ConnectorFor(Connector(fail=ConnectorUnavailableError("down"))))
    with _client(tmp_path, reader) as client:
        response = client.get("/api/state", params={"model": "LINE"})

    assert response.status_code == 200
    for entry in response.json()["results"].values():
        assert entry["status"] == "unavailable" and "down" in entry["reason"]


def test_the_result_is_the_tables_with_their_read_time(tmp_path: Path) -> None:
    with _client(tmp_path, _reader()) as client:
        response = client.get("/api/result", params={"model": "LINE", "analysis": "bpm_readings"})

    answer = response.json()
    assert response.status_code == 200
    assert answer["status"] == "ready" and answer["read_at"]
    assert answer["model"] == "LINE" and answer["engine"] == "pyorbit"
    assert answer["energy_gev"] is None
    assert answer["tables"]["bpms"]["columns"]["bpm"] == ["BPM1", "BPM2"]


def test_an_unavailable_result_is_a_200_naming_the_reason(tmp_path: Path) -> None:
    reader = _reader(ConnectorFor(hang=True), deadline_s=0.3)
    with _client(tmp_path, reader) as client:
        started = time.monotonic()
        response = client.get("/api/result", params={"model": "LINE", "analysis": "beam_profile"})

    assert time.monotonic() - started < 3.0
    assert response.status_code == 200
    answer = response.json()
    assert answer["status"] == "unavailable" and answer["reason"]
    assert "tables" not in answer


@pytest.mark.parametrize("route", ["/api/state", "/api/result", "/api/export"])
def test_an_energy_on_a_served_model_is_refused_by_name(tmp_path: Path, route: str) -> None:
    params = {"model": "LINE", "analysis": "bpm_readings", "energy_gev": 1.0}
    with _client(tmp_path, _reader()) as client:
        response = client.get(route, params=params)

    assert response.status_code == 400
    assert "no energy" in response.json()["detail"]


def test_no_ring_analysis_is_read_from_a_served_model(tmp_path: Path) -> None:
    connector_for = ConnectorFor()
    with _client(tmp_path, _reader(connector_for)) as client:
        response = client.get("/api/result", params={"model": "LINE", "analysis": "optics"})

    assert response.status_code == 400
    assert "does not offer optics" in response.json()["detail"]
    assert connector_for.connector.reads == []


def test_a_served_model_whose_wiring_serves_neither_analysis_says_so(tmp_path: Path) -> None:
    phases = [{"quantity": "bpm_phase", "address": "LN:BPM1:PHASE", "s": 1.5, "s_source": None}]
    bare = _served("BARE", phases, analyses=())
    connector_for = ConnectorFor()
    with _client(tmp_path, _reader(connector_for), bare) as client:
        state = client.get("/api/state", params={"model": "BARE"}).json()
        result = client.get("/api/result", params={"model": "BARE", "analysis": "bpm_readings"})

    described = next(model for model in state["models"] if model["name"] == "BARE")
    assert described["analyses"] == []
    assert "bpm_x" in described["note"] and "energy" in described["note"]
    assert state["results"] == {}
    assert result.status_code == 400 and "bpm_x" in result.json()["detail"]
    assert connector_for.connector.reads == []


def test_the_served_export_is_a_fresh_read_without_an_energy_in_its_name(tmp_path: Path) -> None:
    connector_for = ConnectorFor()
    with _client(tmp_path, _reader(connector_for)) as client:
        csv = client.get("/api/export", params={"model": "LINE", "analysis": "bpm_readings"})
        sdds = client.get(
            "/api/export", params={"model": "LINE", "analysis": "beam_profile", "format": "sdds"}
        )

    assert csv.headers["content-disposition"] == 'attachment; filename="LINE-bpm_readings-bpms.csv"'
    lines = csv.text.splitlines()
    assert "# model = LINE" in lines and any(line.startswith("# read_at = ") for line in lines)
    header = lines.index("s [m],bpm,x_m [m],y_m [m],phase_advance_deg [deg]")
    assert lines[header + 1] == "1.5,BPM1,0.0001,-0.0002,"
    assert '&column name=energy_mev, type=double, units="MeV" &end' in sdds.text
    assert sdds.headers["content-disposition"].endswith('beam_profile-profile.sdds"')
    assert connector_for.connector.reads  # the export read the channels itself


def test_an_unavailable_export_is_refused_with_the_reason(tmp_path: Path) -> None:
    reader = _reader(ConnectorFor(Connector(fail=ConnectorUnavailableError("down"))))
    with _client(tmp_path, reader) as client:
        response = client.get("/api/export", params={"model": "LINE", "analysis": "bpm_readings"})

    assert response.status_code == 409
    assert "unavailable" in response.json()["detail"] and "down" in response.json()["detail"]


def test_precompute_skips_served_models(tmp_path: Path) -> None:
    connector_for, runner = ConnectorFor(), Runner()
    with _client(tmp_path, _reader(connector_for), precompute=True, runner=runner) as client:
        client.get("/api/result", params={"model": "sr", "analysis": "optics", "wait_s": 5})

    # Only the deck model's analyses were started; the served line was neither
    # started as a job nor read.
    assert runner.jobs and all(job["model"] == "sr" for job in runner.jobs)
    assert connector_for.targets == []


def test_the_served_analyses_are_not_deck_analyses() -> None:
    assert all(ANALYSES[name].source != DECK for name in ("beam_profile", "bpm_readings"))


# -- the example facility's pyat line -------------------------------------------------


def test_the_example_bts_line_reads_its_bpms_at_device_s(
    built_demo: BuiltProject, monkeypatch: pytest.MonkeyPatch
) -> None:
    render = built_demo.build_dir
    monkeypatch.setenv("OSPREY_CONFIG", str(render / "config.yml"))
    settings = load_settings({}, render)
    bts = settings.model("BTS")
    assert bts is not None and bts.served
    addresses = [entry["address"] for entry in bts.served_quantities]
    # Every BPM reads 1.5 mm; the wiring's calibration makes it metres.
    connector_for = ConnectorFor(Connector(dict.fromkeys(addresses, 1.5)))
    reader = ServedReader(connector_for, target=lambda: "va")

    answer = asyncio.run(reader.read(bts, "bpm_readings"))

    assert answer["status"] == "ready", answer.get("reason")
    columns = answer["tables"]["bpms"]["columns"]
    device_s = sorted({entry["s"] for entry in bts.served_quantities})
    assert columns["s"] == device_s
    assert len(columns["bpm"]) == len(device_s) and all(columns["bpm"])
    assert columns["x_m"] == pytest.approx([0.0015] * len(device_s))
    assert columns["phase_advance_deg"] == [None] * len(device_s)
