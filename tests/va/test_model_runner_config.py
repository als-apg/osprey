"""The model runner's configuration, decided from a hand-built simulator view.

``apply_safety`` takes a configuration shaped as ``Runner.generate_config``
returns it and fixes the five write-path keys, each setpoint's band and each
variable's PV mode; ``periodic_addresses`` names the channels whose binding
refreshes ``periodic``; ``setting_records`` and ``pass_readback`` name what a
write pass of physics settings reads back. All read the view through
``SimulatorView`` and are pure, so these run on any host.
"""

from __future__ import annotations

import ast
import copy
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest

from osprey.services.virtual_accelerator.serving import runner_config
from osprey.services.virtual_accelerator.serving.runner_config import (
    FLOAT_PRECISION,
    apply_safety,
)
from osprey_connectors.simulation.engines import record_addresses, wired_channels
from osprey_connectors.simulation.passes import PassRoster
from osprey_connectors.simulation.passes import readback as pass_readback
from osprey_connectors.simulation.view import (
    ADDRESSES_FILE,
    BEHAVIOURS_FILE,
    SCHEMAS,
    VARIABLES_FILE,
    SimulatorView,
)
from tests._builds import BuiltProject
from tests._simulator_view import view_channel

STATUS = "T:SIM:M:STATUS"


def event_addresses(view: SimulatorView) -> frozenset[str]:
    return PassRoster.of(view).event


def fast_addresses(view: SimulatorView) -> frozenset[str]:
    return PassRoster.of(view).fast


def periodic_addresses(view: SimulatorView) -> frozenset[str]:
    return PassRoster.of(view).periodic


def setting_records(view: SimulatorView) -> Mapping[str, frozenset[str]]:
    return PassRoster.of(view).writes


def stream_addresses(view: SimulatorView) -> tuple[frozenset[str], frozenset[str]]:
    roster = PassRoster.of(view)
    return roster.streams, roster.counters


def _binding(record: dict[str, Any], role: str, plane: str | None, refresh: str) -> dict[str, Any]:
    """A wiring record stamped as the build stamps it."""
    return {**record, "engine_role": role, "plane": plane, "refresh": refresh}


VIEW: dict[str, Any] = {
    "schema": SCHEMAS[VARIABLES_FILE],
    "code": "T",
    "models": [
        {
            "name": "M",
            "engine": "pyat",
            "simulated": True,
            "settings": {},
            "deck": None,
            "wiring": [
                _binding(
                    {
                        "id": "1",
                        "inputs": [{"address": "M:HCM:SP"}],
                        "direction": "write",
                        "element": "HCM1",
                        "engine": {"attribute": "KickAngle", "index": 0},
                    },
                    "setpoint",
                    "x",
                    "pass",
                ),
                _binding(
                    {
                        "id": "2",
                        "reads": [{"address": "M:BPM:X"}],
                        "element": "BPM1",
                        "engine": {"axis": "x"},
                    },
                    "monitor",
                    "x",
                    "pass",
                ),
                _binding(
                    {
                        "id": "3",
                        "reads": [{"address": "M:TUNE:X"}],
                        "engine": {"attribute": "tune", "axis": "x"},
                    },
                    "output",
                    "x",
                    "pass",
                ),
                _binding(
                    {
                        "id": "4",
                        "reads": [{"address": "M:CHROM:X"}],
                        "engine": {"attribute": "chromaticity", "axis": "x"},
                    },
                    "output",
                    "x",
                    "periodic",
                ),
                _binding(
                    {
                        "id": "5",
                        "reads": [{"address": "M:CHROM:Y"}],
                        "engine": {"attribute": "chromaticity", "index": 1},
                    },
                    "output",
                    "y",
                    "periodic",
                ),
                _binding(
                    {
                        "id": "6",
                        "reads": [{"address": "M:CHROM"}],
                        "engine": {"attribute": "chromaticity"},
                    },
                    "output",
                    None,
                    "periodic",
                ),
                _binding(
                    {
                        "id": "7",
                        "reads": [{"address": "M:SLICED"}],
                        "slices": [{"element": "Q1"}],
                        "engine": {"attribute": "chromaticity"},
                    },
                    "readback",
                    None,
                    "pass",
                ),
            ],
        },
        {
            "name": "texture",
            "engine": "texture",
            "simulated": True,
            "settings": {},
            "deck": None,
            "wiring": [],
        },
    ],
    "channels": [
        view_channel("M:BPM:X", owner="M"),
        view_channel("M:CHROM", owner="M", value_type="waveform", shape=[2]),
        view_channel("M:CHROM:X", owner="M"),
        view_channel("M:CHROM:Y", owner="M"),
        view_channel(
            "M:HCM:SP",
            owner="M",
            role="setpoint",
            writable=True,
            value_range=[-2.0, 2.0],
            precision=4,
        ),
        view_channel("T:COUNT", value_type="int", precision=2),
        view_channel("M:SLICED", owner="M"),
        view_channel("M:TUNE:X", owner="M"),
        view_channel("T:LOCKED:SP", role="setpoint", writable=False, value_range=[0.0, 1.0]),
        view_channel("T:OPEN:SP", role="setpoint", writable=True),
        view_channel("T:RB"),
    ],
}


def _write_view(directory: Path, variables: dict[str, Any]) -> Path:
    """Write ``variables``, its ``addresses.json`` and no behaviours as a view under ``directory``."""
    addresses = {
        "schema": SCHEMAS[ADDRESSES_FILE],
        "channels": sorted(channel["address"] for channel in variables["channels"]),
        "status": [STATUS],
    }
    directory.mkdir(parents=True, exist_ok=True)
    (directory / ADDRESSES_FILE).write_text(json.dumps(addresses), encoding="utf-8")
    (directory / VARIABLES_FILE).write_text(json.dumps(variables), encoding="utf-8")
    (directory / BEHAVIOURS_FILE).write_text(
        json.dumps({"schema": SCHEMAS[BEHAVIOURS_FILE], "behaviours": {}}), encoding="utf-8"
    )
    return directory


@pytest.fixture
def view(tmp_path: Path) -> SimulatorView:
    return SimulatorView.open(_write_view(tmp_path / "view", VIEW))


def _generated(addresses: list[str]) -> dict[str, Any]:
    """A configuration in ``Runner.generate_config``'s shape over ``addresses``."""
    return {
        "description": "",
        "prefix": "",
        "max_array_bytes": "80000000",
        "variables": {
            address: {"name": address, "pv": address, "mode": "rw"} for address in addresses
        },
    }


#: The served addresses of :data:`VIEW`'s composite.
ADDRESSES = [channel["address"] for channel in VIEW["channels"]] + [STATUS]


def test_the_five_write_path_keys_are_set(view: SimulatorView) -> None:
    config = apply_safety(_generated(ADDRESSES), view)

    assert config["update_rate"] == 0.0
    assert config["echo_unconfirmed_writes"] is False
    assert config["alarm_on_refused_write"] is True
    assert config["clamp_writes"] is False
    assert config["control_pvs"] is False


def test_max_array_bytes_stays_a_string(view: SimulatorView) -> None:
    config = apply_safety(_generated(ADDRESSES), view)

    assert isinstance(config["max_array_bytes"], str)
    assert config["max_array_bytes"] == "80000000"


def test_every_setpoint_carries_the_view_band(view: SimulatorView) -> None:
    config = apply_safety(_generated(ADDRESSES), view)

    setpoints = [channel for channel in VIEW["channels"] if channel["role"] == "setpoint"]
    assert len(setpoints) == 3
    for channel in setpoints:
        assert config["variables"][channel["address"]]["value_range"] == channel["value_range"]


def test_a_non_setpoint_carries_no_band(view: SimulatorView) -> None:
    config = apply_safety(_generated(ADDRESSES), view)

    assert "value_range" not in config["variables"]["M:BPM:X"]
    assert "value_range" not in config["variables"][STATUS]


def test_only_a_writable_setpoint_is_read_write(view: SimulatorView) -> None:
    config = apply_safety(_generated(ADDRESSES), view)

    modes = {address: entry["mode"] for address, entry in config["variables"].items()}
    assert {address for address, mode in modes.items() if mode == "rw"} == {
        "M:HCM:SP",
        "T:OPEN:SP",
    }
    assert set(modes.values()) == {"rw", "ro"}
    assert modes[STATUS] == "ro"
    assert modes["T:LOCKED:SP"] == "ro"


def test_the_given_configuration_is_left_as_it_was(view: SimulatorView) -> None:
    given = _generated(ADDRESSES)
    before = copy.deepcopy(given)

    apply_safety(given, view)

    assert given == before


def test_a_float_channel_stating_precision_hands_it_to_the_runner(view: SimulatorView) -> None:
    config = apply_safety(_generated(ADDRESSES), view)

    assert config["variables"]["M:HCM:SP"]["precision"] == 4


def test_a_float_channel_stating_no_precision_is_served_the_default(
    view: SimulatorView,
) -> None:
    config = apply_safety(_generated(ADDRESSES), view)

    floats = {
        channel["address"]
        for channel in VIEW["channels"]
        if channel["value_type"] == "float" and "precision" not in channel
    }
    assert floats
    for address in floats:
        assert config["variables"][address]["precision"] == FLOAT_PRECISION, address


def test_a_stated_precision_wins_over_the_default(tmp_path: Path) -> None:
    document = copy.deepcopy(VIEW)
    stated = next(c for c in document["channels"] if c["address"] == "M:TUNE:X")
    stated["precision"] = 0

    config = apply_safety(
        _generated(ADDRESSES), SimulatorView.open(_write_view(tmp_path, document))
    )

    assert config["variables"]["M:TUNE:X"]["precision"] == 0


def test_only_float_channels_carry_a_precision(view: SimulatorView) -> None:
    config = apply_safety(_generated(ADDRESSES), view)

    floats = {c["address"] for c in VIEW["channels"] if c["value_type"] == "float"}
    carrying = {address for address, entry in config["variables"].items() if "precision" in entry}
    assert carrying == floats


def test_the_default_float_precision_shows_a_tune_and_a_small_kick() -> None:
    # A tune is read to 1e-4 and a corrector kick in mrad to a microradian;
    # both must survive the display rather than round to 0.
    assert f"{0.2186:.{FLOAT_PRECISION}f}" == "0.2186"
    assert float(f"{0.05:.{FLOAT_PRECISION}f}") == 0.05
    assert 0 <= FLOAT_PRECISION <= 17


def test_periodic_addresses_are_the_bindings_refreshing_periodic(view: SimulatorView) -> None:
    assert periodic_addresses(view) == {"M:CHROM", "M:CHROM:X", "M:CHROM:Y"}


def test_a_view_without_periodic_bindings_names_none(tmp_path: Path) -> None:
    document = copy.deepcopy(VIEW)
    document["models"][0]["wiring"] = document["models"][0]["wiring"][:3]

    assert periodic_addresses(SimulatorView.open(_write_view(tmp_path, document))) == frozenset()


def _restamped(tmp_path: Path, refresh: dict[str, str]) -> SimulatorView:
    """The test view with the bindings at ``refresh``'s addresses stamped anew."""
    document = copy.deepcopy(VIEW)
    for record in document["models"][0]["wiring"]:
        for address in record_addresses(record):
            record["refresh"] = refresh.get(address, record["refresh"])
    return SimulatorView.open(_write_view(tmp_path, document))


def test_a_view_with_neither_class_names_none_and_needs_no_timed_pass(
    view: SimulatorView,
) -> None:
    assert fast_addresses(view) == frozenset()
    assert event_addresses(view) == frozenset()


def test_fast_and_event_addresses_are_the_bindings_refreshing_each(tmp_path: Path) -> None:
    view = _restamped(tmp_path, {"M:TUNE:X": "fast", "M:BPM:X": "event", "M:SLICED": "event"})

    assert fast_addresses(view) == {"M:TUNE:X"}
    assert event_addresses(view) == {"M:BPM:X", "M:SLICED"}
    assert periodic_addresses(view) == {"M:CHROM", "M:CHROM:X", "M:CHROM:Y"}


def _seeded(tmp_path: Path, seeds: dict[str, Any]) -> SimulatorView:
    """The test view with a camera's channels and ``seeds`` as its ``behaviours.json``."""
    document = copy.deepcopy(VIEW)
    document["channels"] += [
        view_channel("CAM1:image", value_type="waveform", shape=[4, 6], element_type="uint16"),
        view_channel("CAM1:count", value_type="int"),
        view_channel("CAM1:other", value_type="int"),
    ]
    directory = _write_view(tmp_path, document)
    (directory / BEHAVIOURS_FILE).write_text(
        json.dumps({"schema": SCHEMAS[BEHAVIOURS_FILE], "behaviours": seeds}), encoding="utf-8"
    )
    return SimulatorView.open(directory)


def test_a_view_whose_seeds_state_no_stream_names_none(tmp_path: Path) -> None:
    view = _seeded(tmp_path, {"CAM1:image": {"start": [0] * 24}, "CAM1:count": {"start": 3}})

    assert stream_addresses(view) == (frozenset(), frozenset())


def test_stream_addresses_are_the_posted_waveforms_and_the_channels_that_count_them(
    tmp_path: Path,
) -> None:
    seeds = {
        "CAM1:image": {"stream": {"rate_hz": 1.0}},
        "CAM1:count": {"counts": "CAM1:image"},
        "CAM1:other": {"counts": "M:TUNE:X"},
        "M:TUNE:X": {"stream": {"rate_hz": 1.0}},
        "GONE:image": {"stream": {"rate_hz": 1.0}},
    }

    assert stream_addresses(_seeded(tmp_path, seeds)) == ({"CAM1:image"}, {"CAM1:count"})


@pytest.mark.parametrize("refresh", ["fast", "event"])
def test_either_class_alone_needs_timed_passes(tmp_path: Path, refresh: str) -> None:
    view = _restamped(tmp_path, {"M:TUNE:X": refresh})

    assert fast_addresses(view) | event_addresses(view) == {"M:TUNE:X"}


def _demo_view(built: BuiltProject) -> tuple[SimulatorView, dict[str, Any], dict[str, Any]]:
    """The built demo's view, and its ``variables.json`` and ``addresses.json`` as written."""
    view = SimulatorView.of_render(built.build_dir)
    variables = json.loads((view.path / VARIABLES_FILE).read_text(encoding="utf-8"))
    addresses = json.loads((view.path / ADDRESSES_FILE).read_text(encoding="utf-8"))
    return view, variables, addresses


def test_apply_safety_modes_unchanged_on_the_built_demo(
    built_demo: BuiltProject,
) -> None:
    view, variables, addresses = _demo_view(built_demo)
    served = [*addresses["channels"], *addresses["status"]]

    config = apply_safety(_generated(served), view)

    writable = {
        channel["address"]
        for channel in variables["channels"]
        if channel["role"] == "setpoint" and channel["writable"] is True
    }
    assert writable
    assert {address for address, entry in config["variables"].items() if entry["mode"] == "rw"} == (
        writable
    )


def test_periodic_addresses_equal_the_chromaticity_and_moving_health_on_the_demo(
    built_demo: BuiltProject,
) -> None:
    view, variables, addresses = _demo_view(built_demo)

    chromaticity = {
        record["address"]
        for model in variables["models"]
        for record in wired_channels(model.get("wiring") or [])
        if record.get("element") is None
        and not record.get("slices")
        and (record.get("engine") or {}).get("attribute") == "chromaticity"
    }
    moving_health = {
        address
        for address in addresses["server_health"]
        if address.endswith((":HEARTBEAT", ":UPTIME"))
    }
    assert chromaticity
    assert moving_health
    assert periodic_addresses(view) == chromaticity | moving_health


def test_a_setting_reads_back_itself_its_readback_and_its_models_computed_records_on_the_demo(
    built_demo: BuiltProject,
) -> None:
    view, variables, addresses = _demo_view(built_demo)
    hcm, vcm = "SR:MAG:HCM:01:CURRENT:SP", "SR:MAG:VCM:01:CURRENT:SP"
    sr = [channel for channel in variables["channels"] if channel["owner"] == "SR"]
    paired = {channel["pair"] for channel in sr if channel["role"] == "setpoint"}
    computed = {
        channel["address"]
        for channel in sr
        if channel["role"] != "setpoint" and channel["address"] not in paired
    }
    served = {*addresses["channels"], *addresses["status"]}

    records = setting_records(view)
    readback = pass_readback(records, [hcm])

    assert {"SR:DIAG:BPM:01:POSITION:X", "SR:DIAG:TUNE:X"} <= computed
    assert readback == {hcm, "SR:MAG:HCM:01:CURRENT:RB", *computed, view.status_addresses()["SR"]}
    assert len(readback) * 10 < len(served)
    assert pass_readback(records, [hcm, vcm]) == readback | {vcm, "SR:MAG:VCM:01:CURRENT:RB"}


def test_a_pass_writing_a_texture_setting_reads_no_model_alone_on_the_demo(
    built_demo: BuiltProject,
) -> None:
    view, variables, _ = _demo_view(built_demo)
    texture = sorted(
        channel["address"]
        for channel in variables["channels"]
        if channel["owner"] == "texture" and channel["role"] == "setpoint"
    )
    records = setting_records(view)

    assert texture
    assert pass_readback(records, texture[:1]) is None
    assert pass_readback(records, [texture[0], "SR:MAG:HCM:01:CURRENT:SP"]) is None
    assert pass_readback(records, []) is None


def test_the_module_imports_no_server_library() -> None:
    tree = ast.parse(Path(runner_config.__file__).read_text(encoding="utf-8"))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module)

    roots = {name.split(".")[0] for name in imported}
    assert roots.isdisjoint({"lume_pva_apg", "pcaspy", "p4p"})


def test_the_failed_pass_tolerance_is_a_runner_config_field() -> None:
    assert runner_config.HEALTH_KEYS == {"failed_pass_tolerance": 3}
    assert "HEALTH_KEYS" in runner_config.__all__
