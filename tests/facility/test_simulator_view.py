"""The simulator view: what every render carries under ``data/simulator/``.

``render_facility_outputs`` writes ``simulated_models.json`` (the models the
render's ``simulation.models`` serves, texture last), ``addresses.json`` (every
channel address of the facility file, one status address per served physics
model and the IOC health addresses of every simulated model, texture included), ``decks/<model><suffix>`` (a byte copy of each deck-bearing model's
deck under its own suffix, served or not), ``variables.json`` (every model with its wiring and every
channel with its write facts), ``behaviours.json`` (each channel's seed record) and
``scenarios.json`` (every scenario's writes, with a byte copy of each file
its logbook entries attach under ``scenarios/<name>/``) into each render's
``data/simulator/``.
"""

from __future__ import annotations

import copy
import hashlib
import json
import shutil
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest
import yaml
from click.testing import CliRunner

from osprey.facility.settings import BENCHMARK_DATASET_PATH
from osprey.facility.views import view_bytes
from osprey.facility.views.outputs import render_facility_outputs
from osprey.utils.workspace import TIERS_DIRNAME
from osprey_connectors.simulation.engines import record_addresses, wired_channels
from osprey_connectors.simulation.view import (
    BEHAVIOURS_SCHEMA,
    SCENARIOS_SCHEMA,
    SERVER_HEALTH_SIGNALS,
    VARIABLES_FILE,
    SimulatorView,
)
from osprey_facility import TEXTURE
from osprey_facility.errors import FacilityBuildError
from osprey_facility.pairing import simulated_pairs
from osprey_facility.records import FacilityRecords
from osprey_facility.render import FACILITY_FILE
from osprey_facility.scenario_channels import channel_faults
from tests._builds import copy_build, init_project, run_build
from tests._simulator_view import channel_record

if TYPE_CHECKING:
    from tests.facility.conftest import BuiltProject

pytestmark = [pytest.mark.slow]

SERVED = "data/simulator/simulated_models.json"
ADDRESSES = "data/simulator/addresses.json"
DECK = "data/simulator/decks/SR.json"
#: The booster's deck and the single-pass transfer lines'.
OTHER_DECKS = (
    "data/simulator/decks/BR.json",
    "data/simulator/decks/BTS.json",
    "data/simulator/decks/LTB.json",
)
VARIABLES = "data/simulator/variables.json"
SEEDS = "data/simulator/behaviours.json"
FOLLOWS = "data/simulator/follows.json"
SCENARIOS = "data/simulator/scenarios.json"
SCENARIO_FILES = (
    "data/simulator/scenarios/bpm-polarity/plots/corrector_bump_test.png",
    "data/simulator/scenarios/nominal/plots/orbit_rms.json",
    "data/simulator/scenarios/rf-thermal/plots/cavity_temperatures.json",
)
LIMITS = "data/channel_limits.json"
FACTS = ("data/facility_facts.json", "data/facility_facts.md")
BLUESKY = "data/bluesky_devices.yml"
#: The hierarchical channel index, written only into a render that selects the
#: hierarchical channel-finder pipeline.
CHANNEL_INDEX = "data/channel_finder/hierarchical.json"
GRAPH = "data/graph/facility.ttl"
PYAML = (
    "data/pyaml/BR/configuration.yaml",
    "data/pyaml/BR/lattice.json",
    "data/pyaml/BTS/configuration.yaml",
    "data/pyaml/LTB/configuration.yaml",
    "data/pyaml/SR/configuration.yaml",
    "data/pyaml/SR/crm.json",
    "data/pyaml/SR/lattice.json",
    "data/pyaml/SR/trm.json",
)


def _render_simulator(
    render_dir: Path, facility: dict[str, Any], config: Mapping[str, Any], facility_dir: Path
) -> list[Path]:
    """``render_facility_outputs`` with the simulator view alone in the view table.

    Every case of this module reads the simulator view only, and the render
    writes the facility file and resolves the simulated models before any view,
    so the other views are left out. The table is narrowed for the one call:
    ``built_demo`` may be built in this module, and its render needs them all.
    """
    from osprey.facility import views

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(
            views, "VIEWS", tuple(view for view in views.VIEWS if view.name == "simulator")
        )
        return render_facility_outputs(render_dir, facility, config, facility_dir)


def _render(
    tmp_path: Path, built: BuiltProject, config: dict[str, Any], name: str = "render"
) -> Path:
    render_dir = tmp_path / name
    render_dir.mkdir()
    _render_simulator(render_dir, built.facility, config, built.facility_dir)
    return render_dir


def test_every_render_writes_the_simulator_files_beside_the_limits(
    built_demo: BuiltProject,
) -> None:
    assert built_demo.outputs
    for outputs in built_demo.outputs:
        assert sorted(set(outputs.files) - {BLUESKY, CHANNEL_INDEX}) == sorted(
            [
                FACILITY_FILE,
                ADDRESSES,
                DECK,
                *OTHER_DECKS,
                SCENARIOS,
                *SCENARIO_FILES,
                SEEDS,
                FOLLOWS,
                SERVED,
                VARIABLES,
                LIMITS,
                *FACTS,
                GRAPH,
                *PYAML,
                BENCHMARK_DATASET_PATH,
            ]
        )
    # The deployment's render runs a Bluesky lane; a render without one has no view.
    assert BLUESKY in built_demo.outputs[0].files
    # Only the channel-finder login's render selects the hierarchical pipeline,
    # once in its own render and once in its image.
    assert [
        outputs.render_dir.name for outputs in built_demo.outputs if CHANNEL_INDEX in outputs.files
    ] == ["demo-channel-finder"] * 2


def test_addresses_are_the_facility_file_channels_and_the_served_status(
    built_demo: BuiltProject,
) -> None:
    addresses = json.loads((built_demo.build_dir / ADDRESSES).read_bytes())
    facility = built_demo.facility

    assert addresses["schema"] == "osprey.facility.addresses/1"
    assert addresses["channels"] == sorted(channel["id"] for channel in facility["channels"])
    assert addresses["status"] == [f"erf:SIM:{name}:STATUS" for name in ("BR", "BTS", "LTB", "SR")]


def test_every_served_model_lists_its_server_health_addresses_texture_last(
    built_demo: BuiltProject,
) -> None:
    addresses = json.loads((built_demo.build_dir / ADDRESSES).read_bytes())

    assert addresses["server_health"] == [
        f"erf:SIM:{name}:{signal}"
        for name in ("BR", "BTS", "LTB", "SR", TEXTURE)
        for signal in ("HEARTBEAT", "UPTIME", "ENGINEER")
    ]


def test_a_render_with_a_channel_directory_section_lists_the_same_server_health_addresses(
    tmp_path: Path, built_demo: BuiltProject
) -> None:
    plain = _render(tmp_path, built_demo, {}, "plain")
    with_directory = _render(
        tmp_path, built_demo, {"channel_directory": {"type": "channelfinder"}}, "with-directory"
    )

    assert (with_directory / ADDRESSES).read_bytes() == (plain / ADDRESSES).read_bytes()


def test_the_reader_groups_the_written_server_health_addresses_by_model(
    tmp_path: Path, built_demo: BuiltProject
) -> None:
    render_dir = _render(tmp_path, built_demo, {"simulation": {"models": ["SR"]}})

    view = SimulatorView.open(render_dir / "data" / "simulator")

    assert view.server_health_by_model() == {
        name: {signal: f"erf:SIM:{name}:{signal}" for signal in SERVER_HEALTH_SIGNALS}
        for name in ("SR", TEXTURE)
    }


def test_the_demo_serves_its_deck_models_then_texture(
    built_demo: BuiltProject,
) -> None:
    served = json.loads((built_demo.build_dir / SERVED).read_bytes())

    assert served == {
        "schema": "osprey.facility.simulated_models/1",
        "models": ["BR", "BTS", "LTB", "SR", TEXTURE],
    }


def test_the_deck_is_a_byte_copy_that_pyat_loads(built_demo: BuiltProject) -> None:
    import at

    copy = built_demo.build_dir / DECK
    source = built_demo.facility_dir / "simulation" / "decks" / "SR.json"

    assert hashlib.sha256(copy.read_bytes()).hexdigest() == (
        hashlib.sha256(source.read_bytes()).hexdigest()
    )
    assert len(at.load_lattice(str(copy))) == 802


@pytest.mark.parametrize("models", [[], [TEXTURE]])
def test_no_physics_serves_texture_alone_and_keeps_the_deck(
    tmp_path: Path, built_demo: BuiltProject, models: list[str]
) -> None:
    render_dir = _render(tmp_path, built_demo, {"simulation": {"models": models}})

    served = json.loads((render_dir / SERVED).read_bytes())
    addresses = json.loads((render_dir / ADDRESSES).read_bytes())
    assert served["models"] == [TEXTURE]
    assert addresses["status"] == []
    assert addresses["server_health"] == [
        f"erf:SIM:{TEXTURE}:{signal}" for signal in ("HEARTBEAT", "UPTIME", "ENGINEER")
    ]
    assert (render_dir / DECK).read_bytes() == (built_demo.build_dir / DECK).read_bytes()


def test_render_writes_are_sorted_and_deterministic(
    tmp_path: Path, built_demo: BuiltProject
) -> None:
    config = yaml.safe_load((built_demo.build_dir / "config.yml").read_text())
    first = _render(tmp_path, built_demo, config, "first")
    second = _render(tmp_path, built_demo, config, "second")

    for relative in (SERVED, ADDRESSES, DECK, VARIABLES, SEEDS, SCENARIOS):
        assert (first / relative).read_bytes() == (second / relative).read_bytes()
        assert (first / relative).read_bytes() == (built_demo.build_dir / relative).read_bytes()


def test_two_in_process_renders_differing_only_in_the_key_render_different_lists(
    tmp_path: Path, built_demo: BuiltProject
) -> None:
    from osprey.cli.build_profile_archiver import _expand_dotted
    from osprey.cli.build_profile_load import load_profile_document

    repo = tmp_path / "repo"
    (repo / "data").mkdir(parents=True)
    (repo / "profile.yml").write_text(
        "name: demo\nconfig:\n  control_system.type: virtual_accelerator\n"
        "  control_system.connector.virtual_accelerator.serving: in_process\n"
        "  simulation.models: null\n"
    )
    (repo / TIERS_DIRNAME).mkdir()
    for name, models in (("physics", "[SR]"), ("plain", "[texture]")):
        (repo / TIERS_DIRNAME / f"{name}.yml").write_text(
            f"name: {name}\nconfig:\n  simulation.models: {models}\n"
        )

    rendered = {}
    for name in ("physics", "plain"):
        document = load_profile_document(repo / TIERS_DIRNAME / f"{name}.yml")
        config = _expand_dotted(document.profile.config)
        assert config["control_system"]["type"] == "virtual_accelerator"
        render_dir = _render(tmp_path, built_demo, config, name)
        rendered[name] = (render_dir / SERVED).read_bytes()

    assert json.loads(rendered["physics"])["models"] == ["SR", TEXTURE]
    assert json.loads(rendered["plain"])["models"] == [TEXTURE]
    assert rendered["physics"] != rendered["plain"]


def test_an_omitted_view_is_named_on_stderr_alone(
    tmp_path: Path,
    built_demo: BuiltProject,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from osprey.facility import views

    stub = views.View(
        name="stub",
        path="stub",
        written_when=lambda _inputs: (False, "stub.enabled"),
        write=lambda _root, _inputs: pytest.fail("an omitted view is never written"),
    )
    monkeypatch.setattr(views, "VIEWS", (*views.VIEWS, stub))
    render_dir = tmp_path / "render"
    render_dir.mkdir()

    render_facility_outputs(render_dir, built_demo.facility, {}, built_demo.facility_dir)

    captured = capsys.readouterr()
    assert captured.out == ""
    assert "view stub not written: stub.enabled" in captured.err
    assert not (render_dir / "data" / "stub").exists()
    assert (render_dir / SERVED).is_file()


def test_validate_names_an_unknown_served_model(tmp_path: Path) -> None:
    """The stop is the served-model resolution's, so the smallest preset's tree meets it."""
    from osprey.cli.main import cli

    repo = init_project(tmp_path, "hello-world", "demo")
    profile = repo / "profile.yml"
    document = yaml.safe_load(profile.read_text(encoding="utf-8"))
    document.setdefault("config", {})["simulation.models"] = ["NOPE"]
    profile.write_text(yaml.safe_dump(document, sort_keys=False), encoding="utf-8")

    result = CliRunner().invoke(cli, ["facility", "validate", "--repo", str(repo)])

    assert result.exit_code == 1, result.output
    assert result.stdout == ""
    stop = result.stderr.splitlines()[-1]
    assert stop.startswith("facility: profile-invalid: path simulation.models — ")
    assert "`NOPE`" in stop


MODEL_KEYS = {"name", "engine", "simulated", "settings", "deck", "wiring"}
CHANNEL_KEYS = {
    "address",
    "role",
    "pair",
    "value_type",
    "unit",
    "description",
    "writable",
    "value_range",
    "owner",
    "on",
}
CHANNEL_OPTIONAL = {"options", "shape", "precision", "started_by"}
SCENARIO_SLOTS = ("description", "drivers", "couple", "noise", "still", "channel_faults")
BUILT_IN_DESCRIPTION = "Every reading serves without drift, couplings or noise."
UNLISTED_SETPOINT = "SR:MAG:QF:01:CURRENT:SP"


def _float_channels(root: Path) -> list[str]:
    """The float channel addresses of the render at ``root``, as its view lists them."""
    view = SimulatorView.open(root / "data" / "simulator")
    return [a for a in view.channels() if view.channel(a).value_type == "float"]


def _built_in_still(root: Path) -> dict[str, Any]:
    """The built-in scenario of the render at ``root``: every float channel, listed."""
    return {"name": "still", "description": BUILT_IN_DESCRIPTION, "still": _float_channels(root)}


def _view(root: Path, relative: str) -> dict[str, Any]:
    document: dict[str, Any] = json.loads((root / relative).read_bytes())
    return document


def _limits(mode: str) -> dict[str, Any]:
    return {"control_system": {"limits_checking": {"enabled": True, "mode": mode}}}


def _channel(variables: dict[str, Any], address: str) -> dict[str, Any]:
    (found,) = [channel for channel in variables["channels"] if channel["address"] == address]
    return found


def test_variables_carries_its_schema_and_key_sets(built_demo: BuiltProject) -> None:
    variables = _view(built_demo.build_dir, VARIABLES)
    facility = built_demo.facility

    assert set(variables) == {"schema", "code", "models", "channels"}
    assert variables["schema"] == "osprey.facility.simulator/5"
    assert variables["code"] == facility["identity"]["code"]
    assert [model["name"] for model in variables["models"]] == sorted(
        model["name"] for model in facility["models"]
    )
    for model in variables["models"]:
        assert set(model) == MODEL_KEYS, model["name"]
    addresses = [channel["address"] for channel in variables["channels"]]
    assert addresses == sorted(str(channel["id"]) for channel in facility["channels"])
    for channel in variables["channels"]:
        assert CHANNEL_KEYS <= set(channel) <= CHANNEL_KEYS | CHANNEL_OPTIONAL, channel["address"]
        assert isinstance(channel["writable"], bool), channel["address"]


#: The demo's served waveform channel: the SEK injection septum's current pulse.
SEK_WAVEFORM = "SR:MAG:SEPTUM:01:CURRENT:WAVEFORM"


def test_the_septum_waveform_is_a_texture_waveform_of_500_samples(
    built_demo: BuiltProject,
) -> None:
    variables = _view(built_demo.build_dir, VARIABLES)
    sek = _channel(variables, SEK_WAVEFORM)

    assert sek["value_type"] == "waveform"
    assert sek["shape"] == [500]
    assert sek["unit"] == "A"
    assert sek["role"] == "readback"
    assert sek["writable"] is False
    assert sek["owner"] == TEXTURE
    assert "500 samples" in sek["description"]


def test_the_septum_waveform_seed_is_its_pulse(built_demo: BuiltProject) -> None:
    seeds = _view(built_demo.build_dir, SEEDS)["behaviours"]

    assert seeds[SEK_WAVEFORM] == {
        "pulse": {
            "driver": "SR:MAG:SEPTUM:01:CURRENT:SP",
            "enable": "SR:MAG:SEPTUM:01:STATUS:ON",
        }
    }
    assert seeds["SR:MAG:SEPTUM:01:CURRENT:SP"]["start"] == 3000.0


def test_the_demo_wiring_is_simulator_wiring_serialised(
    built_demo: BuiltProject,
) -> None:
    from osprey.facility.views.simulator import simulator_wiring

    variables = _view(built_demo.build_dir, VARIABLES)
    facility = built_demo.facility
    models = {model["name"]: model for model in variables["models"]}

    for name, model in models.items():
        assert model["wiring"] == simulator_wiring(FacilityRecords(facility), name), name
    assert len(models["SR"]["wiring"]) > 0
    assert models["SR"] | {"wiring": None} == {
        "name": "SR",
        "engine": "pyat",
        "simulated": True,
        "settings": {"pyat": {"solve": "periodic"}},
        "deck": "decks/SR.json",
        "wiring": None,
    }


DESCRIPTION_KEYS = ("engine_role", "plane", "refresh")


def test_every_wiring_entry_carries_the_engines_description(
    built_demo: BuiltProject,
) -> None:
    from osprey.simulation.engines import pyat

    variables = _view(built_demo.build_dir, VARIABLES)
    (sr,) = [model for model in variables["models"] if model["name"] == "SR"]

    roles = set()
    for entry in wired_channels(sr["wiring"]):
        record = {key: value for key, value in entry.items() if key not in DESCRIPTION_KEYS}
        described = pyat.describe(channel_record(record))
        assert {key: entry[key] for key in DESCRIPTION_KEYS} == {
            key: described[key] for key in DESCRIPTION_KEYS
        }
        assert "kind" not in entry
        roles.add(entry["engine_role"])
    assert roles == {"setpoint", "readback", "monitor", "output"}
    facility_sr = next(m for m in built_demo.facility["models"] if m["name"] == "SR")
    assert {k: facility_sr["wiring"][0][k] for k in DESCRIPTION_KEYS} == {
        k: sr["wiring"][0][k] for k in DESCRIPTION_KEYS
    }


def test_a_model_without_wiring_records_has_empty_wiring(
    built_demo: BuiltProject,
) -> None:
    variables = _view(built_demo.build_dir, VARIABLES)
    (texture,) = [model for model in variables["models"] if model["name"] == TEXTURE]

    assert texture["wiring"] == []
    assert texture["deck"] is None
    assert texture["simulated"] is True


def test_an_unserved_model_is_listed_as_not_served(
    tmp_path: Path, built_demo: BuiltProject
) -> None:
    render_dir = _render(tmp_path, built_demo, {"simulation": {"models": [TEXTURE]}})
    models = {m["name"]: m for m in _view(render_dir, VARIABLES)["models"]}

    assert models["SR"]["simulated"] is False
    assert models["SR"]["deck"] == "decks/SR.json"
    assert models[TEXTURE]["simulated"] is True


def test_a_deck_keeps_its_suffix(tmp_path: Path, built_demo: BuiltProject) -> None:
    import at

    facility_dir = tmp_path / "facility"
    shutil.copytree(built_demo.facility_dir, facility_dir)
    source = facility_dir / "simulation" / "decks" / "SR.mat"
    at.save_lattice(
        at.load_lattice(str(facility_dir / "simulation" / "decks" / "SR.json")), str(source)
    )
    facility = copy.deepcopy(built_demo.facility)
    (sr,) = [model for model in facility["models"] if model["name"] == "SR"]
    sr["deck"] = "simulation/decks/SR.mat"
    render_dir = tmp_path / "render"
    render_dir.mkdir()
    _render_simulator(render_dir, facility, {}, facility_dir)

    served = render_dir / "data" / "simulator" / "decks"
    assert sorted(path.name for path in served.iterdir()) == [
        "BR.json",
        "BTS.json",
        "LTB.json",
        "SR.mat",
    ]
    assert (served / "SR.mat").read_bytes() == source.read_bytes()
    models = {m["name"]: m for m in _view(render_dir, VARIABLES)["models"]}
    assert models["SR"]["deck"] == "decks/SR.mat"


def test_channel_owner_is_the_wiring_model_else_texture(
    built_demo: BuiltProject,
) -> None:
    variables = _view(built_demo.build_dir, VARIABLES)
    wired = {
        entry["address"]: model["name"]
        for model in variables["models"]
        for entry in wired_channels(model["wiring"])
    }

    for channel in variables["channels"]:
        assert channel["owner"] == wired.get(channel["address"], TEXTURE), channel["address"]
    assert {channel["owner"] for channel in variables["channels"]} == {
        "BR",
        "BTS",
        "LTB",
        "SR",
        TEXTURE,
    }


#: The example's stage setpoint and its start command, which the texture serves.
STAGE_SETPOINT, STAGE_MOVE = "ES1:MOT:STAGE:01:POSITION:SP", "ES1:MOT:STAGE:01:MOVE:SP"


def _started(built: BuiltProject, setpoint: str) -> dict[str, Any]:
    """The demo's facility file with ``setpoint`` started by the stage's move command."""
    facility = copy.deepcopy(built.facility)
    (channel,) = [c for c in facility["channels"] if c["id"] == setpoint]
    channel["started_by"] = STAGE_MOVE
    return facility


def test_a_setpoint_stating_started_by_carries_it_to_the_view(
    tmp_path: Path, built_demo: BuiltProject
) -> None:
    render_dir = tmp_path / "render"
    render_dir.mkdir()
    _render_simulator(render_dir, _started(built_demo, STAGE_SETPOINT), {}, built_demo.facility_dir)

    variables = SimulatorView.open(render_dir / "data" / "simulator").document(VARIABLES_FILE)
    started = {c["address"]: c["started_by"] for c in variables["channels"] if "started_by" in c}
    assert started == {STAGE_SETPOINT: STAGE_MOVE}


def test_started_by_on_a_setpoint_a_served_model_wires_stops_the_build(
    tmp_path: Path, built_demo: BuiltProject
) -> None:
    render_dir = tmp_path / "render"
    render_dir.mkdir()

    with pytest.raises(FacilityBuildError) as stopped:
        _render_simulator(
            render_dir, _started(built_demo, UNLISTED_SETPOINT), {}, built_demo.facility_dir
        )

    assert stopped.value.kind == "command-invalid"
    assert stopped.value.record_id == UNLISTED_SETPOINT
    assert stopped.value.sources == ("records/channels.yaml",)
    assert stopped.value.detail == (
        f"`started_by` on {UNLISTED_SETPOINT}, which simulated model SR wires"
    )
    assert stopped.value.remedy == (
        f"serve {UNLISTED_SETPOINT} from the behaviour model in this render, or remove `started_by`; "
        "a model's setpoint is not started by a command in the simulation"
    )


def test_started_by_on_a_setpoint_of_an_unserved_model_is_written(
    tmp_path: Path, built_demo: BuiltProject
) -> None:
    render_dir = tmp_path / "render"
    render_dir.mkdir()
    _render_simulator(
        render_dir,
        _started(built_demo, UNLISTED_SETPOINT),
        {"simulation": {"models": [TEXTURE]}},
        built_demo.facility_dir,
    )

    view = SimulatorView.open(render_dir / "data" / "simulator")
    assert _channel(view.document(VARIABLES_FILE), UNLISTED_SETPOINT)["started_by"] == STAGE_MOVE


def test_channel_on_is_the_facility_records_on(built_demo: BuiltProject) -> None:
    variables = _view(built_demo.build_dir, VARIABLES)
    records = {str(channel["id"]): channel for channel in built_demo.facility["channels"]}

    for channel in variables["channels"]:
        assert channel["on"] == records[channel["address"]].get("on"), channel["address"]
    assert any(channel["on"] is not None for channel in variables["channels"])


def test_channel_facts_come_from_the_facility_record(
    built_demo: BuiltProject,
) -> None:
    variables = _view(built_demo.build_dir, VARIABLES)
    records = {str(channel["id"]): channel for channel in built_demo.facility["channels"]}
    followed = {setpoint: readback for readback, setpoint in simulated_pairs(records).items()}

    for channel in variables["channels"]:
        record = records[channel["address"]]
        assert channel["role"] == record["role"]
        assert channel["value_type"] == record["value_type"]
        assert channel["unit"] == record.get("unit")
        assert channel["description"] == record.get("description")
        assert channel.get("options") == record.get("options")
        assert channel.get("shape") == record.get("shape")
        if record["role"] == "setpoint":
            assert channel["pair"] == followed.get(channel["address"], channel["address"])
        else:
            assert channel["pair"] is None


def test_writable_and_value_range_come_from_the_limits_records(
    built_demo: BuiltProject,
) -> None:
    variables = _view(built_demo.build_dir, VARIABLES)

    bounded = _channel(variables, "SR:MAG:HCM:01:CURRENT:SP")
    stepped = _channel(variables, "SR:RF:CAVITY:01:FREQUENCY:SP")
    blocked = _channel(variables, "SR:VAC:ION-PUMP:01:VOLTAGE:SP")
    assert (bounded["writable"], bounded["value_range"]) == (True, [-12.0, 12.0])
    assert (stepped["writable"], stepped["value_range"]) == (True, [500.0, 500.8])
    assert (blocked["writable"], blocked["value_range"]) == (False, None)
    for channel in variables["channels"]:
        if channel["role"] != "setpoint":
            assert channel["writable"] is False, channel["address"]


def test_a_stated_writable_setpoint_without_bounds_is_writable_in_the_view(
    tmp_path: Path, built_demo: BuiltProject
) -> None:
    paddle = "BR:DIAG:TV:01:PADDLE:SP"
    facility = copy.deepcopy(built_demo.facility)
    facility["limits"]["records"].append({"address": paddle, "writable": True, "confirm": False})
    render_dir = tmp_path / "render"
    render_dir.mkdir()
    _render_simulator(render_dir, facility, {}, built_demo.facility_dir)

    channel = _channel(_view(render_dir, VARIABLES), paddle)

    assert (channel["value_type"], channel["role"]) == ("bool", "setpoint")
    assert (channel["writable"], channel["value_range"]) == (True, None)


@pytest.mark.parametrize(
    ("config", "writable"),
    [(_limits("optional"), True), (_limits("exclusive"), False), ({}, False)],
    ids=["optional", "exclusive", "unstated"],
)
def test_a_setpoint_absent_from_limits_is_writable_only_under_optional(
    tmp_path: Path,
    built_demo: BuiltProject,
    config: dict[str, Any],
    writable: bool,
) -> None:
    listed = {record["address"] for record in built_demo.facility["limits"]["records"]}
    assert UNLISTED_SETPOINT not in listed

    render_dir = _render(tmp_path, built_demo, config)
    channel = _channel(_view(render_dir, VARIABLES), UNLISTED_SETPOINT)

    assert channel["role"] == "setpoint"
    assert channel["writable"] is writable
    assert channel["value_range"] is None


def test_a_per_type_limits_block_decides_for_the_simulated_target(
    tmp_path: Path, built_demo: BuiltProject
) -> None:
    config = {
        "control_system": {
            "type": "virtual_accelerator",
            "limits_checking": {"enabled": True, "mode": "optional"},
            "connector": {
                "virtual_accelerator": {
                    "serving": "in_process",
                    "limits_checking": {"enabled": True, "mode": "exclusive"},
                }
            },
        }
    }
    render_dir = _render(tmp_path, built_demo, config)

    assert _channel(_view(render_dir, VARIABLES), UNLISTED_SETPOINT)["writable"] is False


def test_seeds_are_each_channel_seed_record(built_demo: BuiltProject) -> None:
    """Each seed is its record's; a responding status's also reads its ``idle`` and states its act."""
    seeds = _view(built_demo.build_dir, SEEDS)
    records = {str(channel["id"]): channel for channel in built_demo.facility["channels"]}
    expected = {
        address: channel["simulation"]
        for address, channel in records.items()
        if channel.get("simulation") is not None
    }
    responding = {address for address, seed in expected.items() if "responds" in seed}

    assert set(seeds) == {"schema", "behaviours"}
    assert seeds["schema"] == BEHAVIOURS_SCHEMA
    assert list(seeds["behaviours"]) == sorted(expected)
    assert {a: s for a, s in seeds["behaviours"].items() if a not in responding} == {
        a: s for a, s in expected.items() if a not in responding
    }
    assert responding
    for address in responding:
        served, record = seeds["behaviours"][address], records[address]
        assert served["start"] == record["idle"]
        assert served["responds"].items() >= record["simulation"]["responds"].items()
        assert served["responds"]["value"] != record["idle"]


def test_scenarios_carry_every_scenario_and_its_blocks(
    built_demo: BuiltProject,
) -> None:
    scenarios = _view(built_demo.build_dir, SCENARIOS)
    source = built_demo.facility_dir / "simulation" / "scenarios"
    names = sorted([*(path.stem for path in source.glob("*.yaml")), "still"])

    assert set(scenarios) == {"schema", "scenarios"}
    assert scenarios["schema"] == SCENARIOS_SCHEMA
    assert [entry["name"] for entry in scenarios["scenarios"]] == names
    for entry in scenarios["scenarios"]:
        if entry["name"] == "still":
            assert entry == _built_in_still(built_demo.build_dir)
            continue
        authored = yaml.safe_load((source / f"{entry['name']}.yaml").read_text())
        assert entry["description"] == authored["description"], entry["name"]
        for block in (
            "overrides",
            "archiver",
            "logbook",
            "sessions",
            "requests",
            "drivers",
            "couple",
            "noise",
        ):
            assert entry.get(block) == authored.get(block), (entry["name"], block)
        if "channel_faults" in authored:
            resolved = channel_faults(FacilityRecords(built_demo.facility), authored)
            assert resolved and entry["channel_faults"] == resolved, entry["name"]
        assert "faults" not in entry, entry["name"]
        for error in entry.get("errors", {}).values():
            assert set(error) <= {"targets", "stated", "inactive"}, entry["name"]
    (live,) = [entry for entry in scenarios["scenarios"] if entry["name"] == "rf-thermal-live"]
    authored = yaml.safe_load((source / "rf-thermal-live.yaml").read_text())
    for block in ("drivers", "couple", "noise"):
        assert live[block] == authored[block]


def test_a_scenarios_requests_survive_osprey_build_into_the_view(
    tmp_path: Path, built_demo: BuiltProject
) -> None:
    requests = [
        {
            "kind": "machine_data",
            "title": "Archive the RF cavity temperatures",
            "text": "Please add the cavity temperatures to the archiver.",
            "sender": "alice",
            "when": {"days_ago": 3, "time": "14:20:00"},
            "facts": {"channel": "SR:RF:VOLT"},
            "origin": "limits",
            "thread": [
                {"author": "bob", "when": {"days_ago": 2, "time": "08:05:00"}, "text": "Done."}
            ],
            "outcome": {"state": "declined", "by": "bob", "reason": "Already archived."},
        },
        {
            "kind": "notice",
            "title": "Archiver maintenance Thursday",
            "text": "The archiver is read-only from 08:00 to 10:00.",
            "sender": "bob",
            "when": {"days_ago": 1, "time": "17:00:00"},
        },
    ]
    repo = copy_build(built_demo.repo, tmp_path)
    facility_dir = repo / built_demo.facility_dir.relative_to(built_demo.repo)
    scenario = facility_dir / "simulation" / "scenarios" / "requests-only.yaml"
    scenario.write_text(
        yaml.safe_dump({"description": "Requests only.", "requests": requests}, sort_keys=False),
        encoding="utf-8",
    )

    result = run_build(repo, "--skip-lifecycle")

    assert result.exit_code == 0, result.output
    (entry,) = [
        e
        for e in _view(repo / built_demo.build_dir.relative_to(built_demo.repo), SCENARIOS)[
            "scenarios"
        ]
        if e["name"] == "requests-only"
    ]
    assert entry == {"name": "requests-only", "description": "Requests only.", "requests": requests}


def test_each_attached_file_is_a_byte_copy_beside_the_scenarios(
    built_demo: BuiltProject,
) -> None:
    source = built_demo.facility_dir
    for relative in SCENARIO_FILES:
        copied = built_demo.build_dir / relative
        assert (
            copied.read_bytes()
            == (source / "simulation" / relative.removeprefix("data/simulator/")).read_bytes()
        )


def test_a_render_leaves_out_the_copy_of_a_file_no_entry_attaches_any_more(
    tmp_path: Path, built_demo: BuiltProject
) -> None:
    """Once nominal's entries attach nothing, its copy is not written; the others still are.

    A rebuild replaces ``build/`` wholesale (``tests/cli/test_build_swap.py``,
    ``test_the_second_build_replaces_the_first_wholesale``), so the render decides.
    """
    facility = copy.deepcopy(built_demo.facility)
    (nominal,) = [s for s in facility["scenarios"] if s["name"] == "nominal"]
    assert any(entry.get("attachments") for entry in nominal["logbook"])
    for entry in nominal["logbook"]:
        entry.pop("attachments", None)
    render_dir = tmp_path / "render"
    render_dir.mkdir()

    written = _render_simulator(render_dir, facility, {}, built_demo.facility_dir)

    copies = [
        path.relative_to(render_dir).as_posix()
        for path in written
        if path.relative_to(render_dir).as_posix().startswith("data/simulator/scenarios/")
    ]
    assert copies == [relative for relative in SCENARIO_FILES if "/nominal/" not in relative]
    assert not (render_dir / "data/simulator/scenarios/nominal").exists()


def test_a_file_two_entries_attach_is_copied_and_listed_once(
    tmp_path: Path, built_demo: BuiltProject
) -> None:
    facility = copy.deepcopy(built_demo.facility)
    (nominal,) = [s for s in facility["scenarios"] if s["name"] == "nominal"]
    (attached,) = [e for e in nominal["logbook"] if e.get("attachments")]
    twin = {**copy.deepcopy(attached), "entry_id": "TWIN"}
    nominal["logbook"].append(twin)
    render_dir = tmp_path / "render"
    render_dir.mkdir()

    written = _render_simulator(render_dir, facility, {}, built_demo.facility_dir)

    copied = render_dir / "data/simulator/scenarios/nominal/plots/orbit_rms.json"
    assert written.count(copied) == 1


def test_a_withdrawn_scenario_is_neither_listed_nor_copied(
    tmp_path: Path, built_demo: BuiltProject
) -> None:
    from osprey.facility.views.simulator import withdraw_scenarios

    render_dir = _render(tmp_path, built_demo, {})
    view = render_dir / "data/simulator"
    listed = [entry["name"] for entry in _view(render_dir, SCENARIOS)["scenarios"]]
    others = sorted(
        path for path in view.rglob("*") if path.is_file() and "scenarios/nominal" not in str(path)
    )
    before = {path: path.read_bytes() for path in others if path.name != "scenarios.json"}

    withdraw_scenarios(view, ["nominal"])

    document = _view(render_dir, SCENARIOS)
    assert document["schema"] == SCENARIOS_SCHEMA
    assert [entry["name"] for entry in document["scenarios"]] == [
        name for name in listed if name != "nominal"
    ]
    assert not (view / "scenarios" / "nominal").exists()
    assert {path: path.read_bytes() for path in before} == before


def test_withdrawing_an_unlisted_scenario_withdraws_nothing(
    tmp_path: Path, built_demo: BuiltProject
) -> None:
    from osprey.facility.views.simulator import withdraw_scenarios

    render_dir = _render(tmp_path, built_demo, {})
    view = render_dir / "data/simulator"
    listing = (render_dir / SCENARIOS).read_bytes()

    with pytest.raises(KeyError, match="no-such-scenario"):
        withdraw_scenarios(view, ["nominal", "no-such-scenario"])

    assert (render_dir / SCENARIOS).read_bytes() == listing
    assert (view / "scenarios" / "nominal").is_dir()


def test_a_bad_attachment_in_any_scenario_stops_before_any_file_is_copied(
    tmp_path: Path, built_demo: BuiltProject
) -> None:
    facility = copy.deepcopy(built_demo.facility)
    (vacuum,) = [s for s in facility["scenarios"] if s["name"] == "vacuum-burst"]
    vacuum["logbook"] = [
        {
            "entry_id": "E-1",
            "when": {"days_ago": 1, "time": "02:00:00"},
            "author": "A. Author",
            "title": "Title",
            "text": "Body",
            "attachments": [{"plot": "plots/absent.json"}],
        }
    ]
    render_dir = tmp_path / "render"
    render_dir.mkdir()

    with pytest.raises(ValueError, match="plots/absent.json"):
        _render_simulator(render_dir, facility, {}, built_demo.facility_dir)

    assert not (render_dir / "data/simulator/scenarios").exists()


def test_an_attachment_naming_a_missing_file_is_refused(
    tmp_path: Path, built_demo: BuiltProject
) -> None:
    facility = copy.deepcopy(built_demo.facility)
    entry = {
        "entry_id": "E-1",
        "when": {"days_ago": 1, "time": "02:00:00"},
        "author": "A. Author",
        "title": "Title",
        "text": "Body",
        "attachments": [{"plot": "plots/absent.json"}],
    }
    facility["scenarios"] = [{"name": "bare", "logbook": [entry]}]
    render_dir = tmp_path / "render"
    render_dir.mkdir()

    with pytest.raises(ValueError, match="plots/absent.json"):
        _render_simulator(render_dir, facility, {}, built_demo.facility_dir)


def test_the_example_errors_resolve_to_their_targets(built_demo: BuiltProject) -> None:
    scenarios = {e["name"]: e for e in _view(built_demo.build_dir, SCENARIOS)["scenarios"]}

    assert scenarios["orm-dual-error"]["errors"] == {
        "SR": {
            "targets": {
                "SR:DIAG:BPM:17:POSITION:X": {"polarity": -1},
                "SR:DIAG:BPM:17:POSITION:Y": {"polarity": -1},
                "SR:MAG:HCM:01:CURRENT:SP": {"cal_factor": 0.5},
            },
            "stated": [
                "channels.SR:DIAG:BPM:17:POSITION:X",
                "channels.SR:DIAG:BPM:17:POSITION:Y",
                "channels.SR:MAG:HCM:01:CURRENT:SP",
            ],
        }
    }


def test_an_error_on_an_unserved_model_is_inactive(
    tmp_path: Path, built_demo: BuiltProject
) -> None:
    served = {entry["name"]: entry for entry in _view(built_demo.build_dir, SCENARIOS)["scenarios"]}
    render_dir = _render(tmp_path, built_demo, {"simulation": {"models": [TEXTURE]}})
    unserved = {entry["name"]: entry for entry in _view(render_dir, SCENARIOS)["scenarios"]}

    assert "inactive" not in served["orm-dual-error"]["errors"]["SR"]
    assert unserved["orm-dual-error"]["errors"]["SR"]["inactive"] == "model not simulated"
    assert (
        unserved["orm-dual-error"]["errors"]["SR"]["targets"]
        == served["orm-dual-error"]["errors"]["SR"]["targets"]
    )
    assert "inactive" not in str(unserved["rf-thermal-live"])


def test_a_scenario_stating_none_of_the_optional_slots_carries_none_of_them(
    tmp_path: Path, built_demo: BuiltProject
) -> None:
    facility = copy.deepcopy(built_demo.facility)
    facility["scenarios"] = [{"name": "bare", "overrides": {UNLISTED_SETPOINT: 1.0}}]
    render_dir = tmp_path / "render"
    render_dir.mkdir()
    _render_simulator(render_dir, facility, {}, built_demo.facility_dir)

    (entry,) = [e for e in _view(render_dir, SCENARIOS)["scenarios"] if e["name"] == "bare"]
    assert entry == {"name": "bare", "overrides": {UNLISTED_SETPOINT: 1.0}}
    assert not set(SCENARIO_SLOTS) & set(entry)


def _rendered_scenarios(
    tmp_path: Path,
    built: BuiltProject,
    scenarios: list[dict[str, Any]],
    config: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    facility = copy.deepcopy(built.facility)
    facility["scenarios"] = scenarios
    render_dir = tmp_path / "render"
    render_dir.mkdir()
    _render_simulator(render_dir, facility, config or {}, built.facility_dir)
    return _view(render_dir, SCENARIOS)["scenarios"]


def test_the_built_in_still_is_listed_when_no_file_defines_one(
    tmp_path: Path, built_demo: BuiltProject
) -> None:
    scenarios = _rendered_scenarios(tmp_path, built_demo, [{"name": "zeta"}, {"name": "alpha"}])

    built_in = _built_in_still(tmp_path / "render")
    assert built_in["still"]
    assert scenarios == [{"name": "alpha"}, built_in, {"name": "zeta"}]


def test_a_channel_fault_on_a_texture_address_is_written_by_address(
    tmp_path: Path, built_demo: BuiltProject
) -> None:
    texture = next(
        record["address"]
        for record in _view(built_demo.build_dir, VARIABLES)["channels"]
        if record["owner"] == TEXTURE and record["role"] == "readback"
    )
    scenario = {"name": "cut", "channel_faults": {"disconnected": [texture]}}

    (entry,) = [
        e for e in _rendered_scenarios(tmp_path, built_demo, [scenario]) if e["name"] == "cut"
    ]
    assert entry == {"name": "cut", "channel_faults": {texture: "disconnected"}}


def test_a_files_still_replaces_the_built_in(tmp_path: Path, built_demo: BuiltProject) -> None:
    own = {"name": "still", "description": "Monitors only.", "still": ["SR:DIAG:BPM:01:POSITION"]}

    assert _rendered_scenarios(tmp_path, built_demo, [own]) == [own]


def _still_of(scenarios: list[dict[str, Any]], name: str) -> list[str]:
    return next(entry["still"] for entry in scenarios if entry["name"] == name)


def _physics_monitors(root: Path) -> dict[str, list[str]]:
    """Each physics model's float monitor addresses, sorted, in the view at ``root``."""
    view = SimulatorView.open(root / "data" / "simulator")
    monitors: dict[str, list[str]] = {}
    for binding in view.bindings(engine_role="monitor", served_only=False):
        if view.channel(binding.address).value_type == "float":
            monitors.setdefault(binding.model, []).append(binding.address)
    return {model: sorted(addresses) for model, addresses in monitors.items()}


def test_an_authored_all_renders_every_float_channel(
    tmp_path: Path, built_demo: BuiltProject
) -> None:
    scenarios = _rendered_scenarios(tmp_path, built_demo, [{"name": "hush", "still": "all"}])

    assert _still_of(scenarios, "hush") == _float_channels(tmp_path / "render")


def test_a_still_selection_renders_the_float_addresses_of_its_place_and_engine_role(
    tmp_path: Path, built_demo: BuiltProject
) -> None:
    model, monitors = next(iter(_physics_monitors(built_demo.build_dir).items()))

    scenarios = _rendered_scenarios(
        tmp_path,
        built_demo,
        [{"name": "quiet", "still": [{"place": model, "engine_role": "monitor"}]}],
    )

    assert _still_of(scenarios, "quiet") == monitors


def test_a_still_selection_of_a_place_takes_the_places_below_it(
    tmp_path: Path, built_demo: BuiltProject
) -> None:
    facility = built_demo.facility
    place_ids = [str(place["id"]) for place in facility["places"]]
    device_place = {str(device["id"]): device.get("place") for device in facility["devices"]}
    held = {
        str(device_place.get(str(on.get("device"))) or on.get("place"))
        for channel in facility["channels"]
        if (on := channel.get("on") or {})
    }
    # A parent some channel sits below: a place of racks alone holds no channel.
    parent = next(p for p in place_ids if any(q.startswith(f"{p}/") for q in held))

    def sits_on_parent(channel: dict[str, Any]) -> bool:
        on = channel.get("on") or {}
        place = device_place.get(str(on.get("device"))) or on.get("place")
        return place is not None and (place == parent or str(place).startswith(f"{parent}/"))

    expected = sorted(
        str(channel["id"])
        for channel in facility["channels"]
        if channel.get("value_type", "float") == "float" and sits_on_parent(channel)
    )

    scenarios = _rendered_scenarios(
        tmp_path, built_demo, [{"name": "quiet", "still": [{"place": parent}]}]
    )

    assert expected
    assert _still_of(scenarios, "quiet") == expected


def test_a_still_selection_of_an_unserved_models_place_still_resolves(
    tmp_path: Path, built_demo: BuiltProject
) -> None:
    monitors = _physics_monitors(built_demo.build_dir)
    assert len(monitors) > 1
    served, unserved = sorted(monitors)[:2]

    scenarios = _rendered_scenarios(
        tmp_path,
        built_demo,
        [{"name": "quiet", "still": [{"place": unserved, "engine_role": "monitor"}]}],
        {"simulation": {"models": [served]}},
    )

    view = SimulatorView.open(tmp_path / "render" / "data" / "simulator")
    assert [
        model.name for model in view.models() if model.simulated and model.name == unserved
    ] == []
    assert _still_of(scenarios, "quiet") == monitors[unserved]


def test_a_still_mixes_addresses_and_selections_sorted_without_repeats(
    tmp_path: Path, built_demo: BuiltProject
) -> None:
    model, monitors = next(iter(_physics_monitors(built_demo.build_dir).items()))
    assert len(monitors) > 1

    scenarios = _rendered_scenarios(
        tmp_path,
        built_demo,
        [{"name": "quiet", "still": [monitors[-1], {"place": model, "engine_role": "monitor"}]}],
    )

    assert _still_of(scenarios, "quiet") == monitors


def test_a_still_selection_matching_no_float_channel_stops_the_build(
    tmp_path: Path, built_demo: BuiltProject
) -> None:
    model = next(iter(_physics_monitors(built_demo.build_dir)))
    selection = {"place": model, "signal": "no signal states this"}

    with pytest.raises(FacilityBuildError) as caught:
        _rendered_scenarios(tmp_path, built_demo, [{"name": "quiet", "still": [selection]}])

    error = caught.value
    assert error.kind == "value-invalid"
    assert (error.record_kind, error.record_id) == ("scenario", "quiet")
    assert error.sources == ("simulation/scenarios/quiet.yaml",)
    assert repr(selection) in error.detail


@pytest.mark.parametrize(
    ("slot", "block"),
    [("noise", {"absolute": 0.1}), ("couple", [{"driver": "d", "gain": 1.0}])],
)
def test_a_still_selection_meeting_the_scenarios_own_motion_stops_the_build(
    tmp_path: Path, built_demo: BuiltProject, slot: str, block: Any
) -> None:
    model, monitors = next(iter(_physics_monitors(built_demo.build_dir).items()))
    scenario = {
        "name": "quiet",
        "still": [{"place": model, "engine_role": "monitor"}],
        slot: {monitors[0]: block},
    }

    with pytest.raises(FacilityBuildError) as caught:
        _rendered_scenarios(tmp_path, built_demo, [scenario])

    error = caught.value
    assert error.kind == "value-invalid"
    assert error.sources == ("simulation/scenarios/quiet.yaml",)
    assert f"`{slot}.{monitors[0]}`" in error.detail


def _render_channels(
    tmp_path: Path, built: BuiltProject, edit: dict[str, dict[str, Any]], drop: tuple[str, ...]
) -> dict[str, Any]:
    facility = copy.deepcopy(built.facility)
    for record in facility["channels"]:
        if str(record["id"]) in edit:
            for key in drop:
                record.pop(key, None)
            record.update(edit[str(record["id"])])
    render_dir = tmp_path / "render"
    render_dir.mkdir()
    _render_simulator(render_dir, facility, {}, built.facility_dir)
    return _view(render_dir, VARIABLES)


def test_a_channel_omitting_role_and_value_type_takes_their_defaults(
    tmp_path: Path, built_demo: BuiltProject
) -> None:
    readback = next(
        str(record["id"])
        for record in built_demo.facility["channels"]
        if record.get("role") == "readback"
    )
    variables = _render_channels(tmp_path, built_demo, {readback: {}}, ("role", "value_type"))

    channel = _channel(variables, readback)
    assert (channel["role"], channel["value_type"], channel["pair"]) == ("readback", "float", None)


def test_a_float_channel_stating_precision_carries_it(
    tmp_path: Path, built_demo: BuiltProject
) -> None:
    variables = _render_channels(tmp_path, built_demo, {UNLISTED_SETPOINT: {"precision": 3}}, ())

    assert _channel(variables, UNLISTED_SETPOINT)["precision"] == 3


def test_a_setpoint_stating_a_null_pair_pairs_with_itself(
    tmp_path: Path, built_demo: BuiltProject
) -> None:
    variables = _render_channels(tmp_path, built_demo, {UNLISTED_SETPOINT: {"pair": None}}, ())

    assert _channel(variables, UNLISTED_SETPOINT)["pair"] == UNLISTED_SETPOINT


def test_a_readback_several_setpoints_name_is_driven_by_none_of_them(
    tmp_path: Path, built_demo: BuiltProject
) -> None:
    setpoint, readback = next(
        (str(record["id"]), str(record["pair"]))
        for record in built_demo.facility["channels"]
        if record.get("role") == "setpoint"
        and record.get("pair") not in (None, record["id"])
        and record["id"] != UNLISTED_SETPOINT
    )
    variables = _render_channels(tmp_path, built_demo, {UNLISTED_SETPOINT: {"pair": readback}}, ())

    # the simulation follows a readback only where it is that readback's one setpoint
    assert _channel(variables, setpoint)["pair"] == setpoint
    assert _channel(variables, UNLISTED_SETPOINT)["pair"] == UNLISTED_SETPOINT


def _render_follows(
    tmp_path: Path, built: BuiltProject, edit: dict[str, dict[str, Any]]
) -> tuple[dict[str, Any], dict[str, Any]]:
    """The variables and follows documents of a render whose channels take ``edit``."""
    variables = _render_channels(tmp_path, built, edit, ())
    return variables, _view(tmp_path / "render", FOLLOWS)


def _a_followed_pair(built: BuiltProject) -> tuple[str, str]:
    from osprey_facility.pairing import FOLLOWED_DEFAULT, pair_follows

    channels = {str(c["id"]): c for c in built.facility["channels"]}
    return next(
        (follow.setpoint, follow.readback)
        for follow in pair_follows(channels)
        if follow.follow == FOLLOWED_DEFAULT
    )


def test_follows_says_for_each_pair_whether_the_simulation_follows_it(
    built_demo: BuiltProject,
) -> None:
    from osprey_facility.pairing import pair_follows

    follows = _view(built_demo.build_dir, FOLLOWS)
    channels = {str(c["id"]): c for c in built_demo.facility["channels"]}
    expected = [
        {key: value for key, value in follow._asdict().items() if value is not None}
        for follow in pair_follows(channels)
    ]
    assert {pair.get("copy") for pair in expected} <= {"value", None}
    assert all(("copy" in pair) == (pair["follow"] != "not followed") for pair in expected)
    assert follows["schema"] == "osprey.facility.follows/1"
    assert follows["pairs"] == expected
    assert follows["totals"] == {
        word: sum(1 for pair in expected if pair["follow"] == word)
        for word in ("default", "behaviour", "not followed")
    }
    assert follows["totals"]["default"] > 0
    variables = _view(built_demo.build_dir, VARIABLES)
    followed = {p["setpoint"]: p["readback"] for p in expected if p["follow"] != "not followed"}
    for pair in expected:
        assert _channel(variables, pair["setpoint"])["pair"] == followed.get(
            pair["setpoint"], pair["setpoint"]
        )


def _a_command_status_pair(built: BuiltProject) -> tuple[str, str]:
    """A followed two-state setpoint and readback of the demo that no other seed or scenario names."""
    channels = {str(c["id"]): c for c in built.facility["channels"]}
    named = json.dumps(
        [c.get("simulation") for c in built.facility["channels"]]
        + list(built.facility.get("scenarios", []))
    )

    def keep(sp: str, rb: str) -> bool:
        return channels[sp].get("value_type") == "bool" and sp not in named and rb not in named

    return _a_followed_pair_where(built, keep)


def _a_followed_pair_where(built: BuiltProject, keep: Any) -> tuple[str, str]:
    from osprey_facility.pairing import FOLLOWED_DEFAULT, pair_follows

    channels = {str(c["id"]): c for c in built.facility["channels"]}
    return next(
        (follow.setpoint, follow.readback)
        for follow in pair_follows(channels)
        if follow.follow == FOLLOWED_DEFAULT and keep(follow.setpoint, follow.readback)
    )


def test_a_setpoint_of_other_labels_is_followed_by_index_into_the_texture(
    tmp_path: Path, built_demo: BuiltProject
) -> None:
    from osprey_connectors.simulation.texture import TextureModel

    setpoint, readback = _a_command_status_pair(built_demo)
    variables, follows = _render_follows(
        tmp_path,
        built_demo,
        {
            setpoint: {"options": ["Clear", "Set"], "simulation": None},
            readback: {"options": ["Off", "On"], "simulation": {"follows": setpoint}},
        },
    )
    entry = next(p for p in follows["pairs"] if p["readback"] == readback)
    assert (entry["follow"], entry["copy"]) == ("behaviour", "index")
    assert entry["labels"] == [["Clear", "Off"], ["Set", "On"]]
    assert _channel(variables, setpoint)["pair"] == readback

    seeds = _view(tmp_path / "render", SEEDS)
    # A command may be read-only in the demo's limits; the copy is under test, not the limit.
    _channel(variables, setpoint)["writable"] = True
    model = TextureModel(variables, seeds)
    assert model.get([setpoint, readback]) == {setpoint: "Clear", readback: "Off"}
    model.set({setpoint: "Set"})
    assert model.get([setpoint, readback]) == {setpoint: "Set", readback: "On"}


def test_a_readback_seed_following_none_stops_the_simulation_following_it(
    tmp_path: Path, built_demo: BuiltProject
) -> None:
    setpoint, readback = _a_followed_pair(built_demo)
    variables, follows = _render_follows(
        tmp_path, built_demo, {readback: {"simulation": {"follows": "none"}}}
    )

    assert _channel(variables, setpoint)["pair"] == setpoint
    assert {
        "setpoint": setpoint,
        "readback": readback,
        "follow": "not followed",
        "why": "the readback's behaviour follows none",
    } in follows["pairs"]


def test_seeds_leave_out_follows_which_the_pair_already_carries(
    tmp_path: Path, built_demo: BuiltProject
) -> None:
    readbacks = [
        str(c["id"])
        for c in built_demo.facility["channels"]
        if c.get("role", "readback") == "readback"
    ]
    seeded = next(a for a in readbacks if _seed_of(built_demo, a) is not None)
    unseeded = next(a for a in readbacks if _seed_of(built_demo, a) is None)
    seed = _seed_of(built_demo, seeded)
    _render_follows(
        tmp_path,
        built_demo,
        {
            seeded: {"simulation": {**seed, "follows": "none"}},
            unseeded: {"simulation": {"follows": "none"}},
        },
    )
    seeds = _view(tmp_path / "render", SEEDS)["behaviours"]

    assert seeds[seeded] == seed
    assert unseeded not in seeds


def _seed_of(built: BuiltProject, address: str) -> dict[str, Any] | None:
    record = next(c for c in built.facility["channels"] if str(c["id"]) == address)
    return record.get("simulation")


def test_a_readback_seed_naming_its_setpoint_makes_the_simulation_follow_it(
    tmp_path: Path, built_demo: BuiltProject
) -> None:
    setpoint, readback = _a_followed_pair(built_demo)
    variables, follows = _render_follows(
        tmp_path, built_demo, {readback: {"simulation": {"follows": setpoint}}}
    )

    assert _channel(variables, setpoint)["pair"] == readback
    entry = next(p for p in follows["pairs"] if p["readback"] == readback)
    assert entry["follow"] == "behaviour"


def _with_channels(built: BuiltProject, *addresses: str) -> dict[str, Any]:
    facility = copy.deepcopy(built.facility)
    facility["channels"].extend({"id": address} for address in addresses)
    return facility


#: Addresses an archive once refused as field names: a dot, a leading ``$``, a ``%``.
ODD_ADDRESSES = ("BPM1.X", "$LAB:TEMP", "LAB%TEMP")


@pytest.mark.parametrize(
    "config",
    [
        {"deployed_services": ["archiver_recorder"]},
        {"services": {"archiver_recorder": {"path": "./services/archiver_recorder"}}},
    ],
    ids=["deployed", "projected"],
)
def test_a_configured_recorder_serves_any_address(
    tmp_path: Path, built_demo: BuiltProject, config: dict[str, Any]
) -> None:
    """Every view renders the odd addresses, and the simulator lists each one.

    The render keeps every view, so no view's stop on such an address goes unseen.
    """
    facility = _with_channels(built_demo, *ODD_ADDRESSES)

    render_facility_outputs(tmp_path, facility, config, built_demo.facility_dir)

    channels = _view(tmp_path, ADDRESSES)["channels"]
    assert [address for address in ODD_ADDRESSES if address in channels] == list(ODD_ADDRESSES)


def _with_inputs(built: BuiltProject, inputs: dict[str, Any]) -> dict[str, Any]:
    """The demo facility with ``inputs`` (model name -> its ``inputs`` key) set."""
    facility = copy.deepcopy(built.facility)
    for model in facility["models"]:
        if str(model["name"]) in inputs:
            model["inputs"] = copy.deepcopy(inputs[str(model["name"])])
    return facility


def _wired_by(built: BuiltProject, name: str, count: int) -> list[str]:
    (model,) = [model for model in built.facility["models"] if model["name"] == name]
    return [record_addresses(record)[0] for record in model["wiring"][:count]]


def _thawed(value: Any) -> Any:
    """A value the connectors reader froze, as plain dicts and lists again."""
    if isinstance(value, Mapping):
        return {key: _thawed(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_thawed(item) for item in value]
    return value


def _render_facility(
    tmp_path: Path, built: BuiltProject, facility: dict[str, Any], name: str = "render"
) -> Path:
    render_dir = tmp_path / name
    render_dir.mkdir()
    _render_simulator(render_dir, facility, {}, built.facility_dir)
    return render_dir


def test_a_model_declaring_inputs_carries_them_in_declared_order(
    tmp_path: Path, built_demo: BuiltProject
) -> None:
    second, first = _wired_by(built_demo, "BTS", 2)
    declared = [
        {"address": first, "engine": {"take": "x", "scale": [1.0, 2.0]}},
        {"address": second},
    ]
    root = _render_facility(tmp_path, built_demo, _with_inputs(built_demo, {"SR": declared}))

    models = {model["name"]: model for model in _view(root, VARIABLES)["models"]}
    assert models["SR"]["inputs"] == declared
    assert set(models["SR"]) == MODEL_KEYS | {"inputs"}
    for name, model in models.items():
        if name != "SR":
            assert set(model) == MODEL_KEYS, name

    view = SimulatorView.open(root / "data" / "simulator")
    assert [_thawed(item) for item in view.model("SR").inputs] == declared
    assert view.model("BTS").inputs == ()


def test_inputs_are_the_only_difference_a_declaration_makes(
    tmp_path: Path, built_demo: BuiltProject
) -> None:
    (address,) = _wired_by(built_demo, "BTS", 1)
    plain = _render_facility(tmp_path, built_demo, built_demo.facility, "plain")
    root = _render_facility(
        tmp_path, built_demo, _with_inputs(built_demo, {"SR": [{"address": address}]})
    )

    document = _view(root, VARIABLES)
    for model in document["models"]:
        model.pop("inputs", None)
    assert view_bytes(document) == (plain / VARIABLES).read_bytes()


def test_an_empty_inputs_list_is_written_as_no_inputs(
    tmp_path: Path, built_demo: BuiltProject
) -> None:
    plain = _render_facility(tmp_path, built_demo, built_demo.facility, "plain")
    root = _render_facility(tmp_path, built_demo, _with_inputs(built_demo, {"SR": []}))

    assert (root / VARIABLES).read_bytes() == (plain / VARIABLES).read_bytes()


def _bts_setpoints(built: BuiltProject) -> list[str]:
    """The BTS current setpoints of the demo facility file, by its channel records."""
    return sorted(
        str(channel["id"])
        for channel in built.facility["channels"]
        if channel.get("signal") == "current_setpoint" and str(channel["id"]).startswith("BTS:")
    )


#: A scenario that makes the BTS current setpoints give no answer, by selection.
BTS_GONE = {
    "name": "bts-gone",
    "channel_faults": {"unreachable": [{"place": "BTS", "signal": "current_setpoint"}]},
}


@pytest.mark.parametrize(
    "config",
    [
        {},
        {"simulation": {"models": ["SR"]}},
        {"simulation": {"models": [TEXTURE], "default_scenarios": ["bts-gone"]}},
    ],
    ids=["every-model-simulated", "another-model-simulated", "texture-only-default"],
)
def test_a_channel_fault_selection_is_written_resolved_by_address(
    tmp_path: Path, built_demo: BuiltProject, config: dict[str, Any]
) -> None:
    """The view states each channel the selection reaches, whichever models are simulated."""
    setpoints = _bts_setpoints(built_demo)

    (entry,) = [
        e
        for e in _rendered_scenarios(tmp_path, built_demo, [BTS_GONE], config)
        if e["name"] == "bts-gone"
    ]
    assert len(setpoints) > 1
    assert entry == {"name": "bts-gone", "channel_faults": dict.fromkeys(setpoints, "unreachable")}


def _model(facility: dict[str, Any], name: str) -> dict[str, Any]:
    (model,) = [m for m in facility["models"] if m["name"] == name]
    return model


def _ltb_setpoint_record(facility: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """The first LTB wiring record with a current setpoint input, and that input."""
    setpoints = {
        str(c["id"]) for c in facility["channels"] if c.get("signal") == "current_setpoint"
    }
    return next(
        (record, entry)
        for record in _model(facility, "LTB")["wiring"]
        for entry in record.get("inputs") or []
        if entry["address"] in setpoints
    )


def test_a_channel_fault_applies_on_a_model_that_is_not_simulated(
    tmp_path: Path, built_demo: BuiltProject
) -> None:
    """SR alone simulated: LTB's own address and its ``also`` address both give no answer.

    The behaviour model answers each of the two as a channel of its own, so
    each fault is listed under the address the scenario states and applied.
    """
    from osprey_connectors.simulation.composite import Composite
    from osprey_connectors.simulation.state import write_active_state

    facility = copy.deepcopy(built_demo.facility)
    _record, setpoint = _ltb_setpoint_record(facility)
    own, further = setpoint["address"], f"{setpoint['address']}:ALT"
    (channel,) = [c for c in facility["channels"] if c["id"] == own]
    facility["channels"].append({**channel, "id": further})
    setpoint["also"] = [further]
    facility["scenarios"] = [
        {"name": "line-gone", "channel_faults": {"unreachable": [own, further]}}
    ]
    render_dir = tmp_path / "render"
    render_dir.mkdir()
    _render_simulator(
        render_dir, facility, {"simulation": {"models": ["SR"]}}, built_demo.facility_dir
    )

    (entry,) = [e for e in _view(render_dir, SCENARIOS)["scenarios"] if e["name"] == "line-gone"]
    assert entry == {
        "name": "line-gone",
        "channel_faults": {own: "unreachable", further: "unreachable"},
    }

    state_dir = tmp_path / "state"
    state_dir.mkdir()
    write_active_state(
        state_dir / "active_scenarios",
        {"line-gone": {own, further}},
        ["line-gone"],
        applied_at=datetime.now(UTC),
    )
    simulator = Composite(render_dir / "data" / "simulator", state_dir=state_dir)
    assert {own, further} <= set(simulator.stopped())


def test_relative_noise_on_an_also_address_is_taken_of_the_start_value_of_its_record(
    tmp_path: Path, built_demo: BuiltProject
) -> None:
    """SR alone simulated: an LTB reading's ``also`` address is a channel of its own.

    Its start value is its wiring record's, as the ``address`` beside it has.
    """
    from osprey_connectors.simulation.view import SimulatorView

    facility = copy.deepcopy(built_demo.facility)
    read = next(
        entry
        for record in _model(facility, "LTB")["wiring"]
        for entry in record.get("reads") or []
        if entry.get("default")
    )
    own, further = read["address"], f"{read['address']}:ALT"
    (channel,) = [c for c in facility["channels"] if c["id"] == own]
    channel.pop("simulation", None)
    facility["channels"].append({**channel, "id": further})
    read["also"] = [further]
    noise = {address: {"relative": 0.001} for address in (own, further)}
    facility["scenarios"] = [{"name": "loud", "noise": noise}]
    render_dir = tmp_path / "render"
    render_dir.mkdir()
    _render_simulator(
        render_dir, facility, {"simulation": {"models": ["SR"]}}, built_demo.facility_dir
    )

    view = SimulatorView.open(render_dir / "data" / "simulator")

    expected = pytest.approx(6 * 0.001 * abs(read["default"]))
    assert view.motion_envelope(own, active=("loud",)) == expected
    assert view.motion_envelope(further, active=("loud",)) == expected


@pytest.mark.parametrize("clock", ["wall", "passes"])
def test_a_scenarios_clock_is_carried_verbatim(
    tmp_path: Path, built_demo: BuiltProject, clock: str
) -> None:
    scenario = {"name": "counted", "clock": clock}

    (entry,) = [
        e for e in _rendered_scenarios(tmp_path, built_demo, [scenario]) if e["name"] == "counted"
    ]
    assert entry == scenario


def test_a_scenarios_writes_of_a_step_are_carried_verbatim(
    tmp_path: Path, built_demo: BuiltProject
) -> None:
    scenario = {"name": "written", "clock": "passes", "writes_per_step": 2}

    (entry,) = [
        e for e in _rendered_scenarios(tmp_path, built_demo, [scenario]) if e["name"] == "written"
    ]
    assert entry == scenario
