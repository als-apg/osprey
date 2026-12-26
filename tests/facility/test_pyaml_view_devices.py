"""The devices of a pyAML view: magnets, BPMs, the RF plant and the tune monitor.

A magnet is one device on the setpoint of its strength, named after the device,
of the pyAML type the device's class is, driving every deck element the
setpoint's wiring slices put on it; a BPM is one device with the
readbacks the model wires on it as monitors, each reference carrying its
channel's unit; the RF plant drives the ``instruments.rf`` address; the tune
monitor reads the ``instruments.tune`` output on both planes.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

from osprey.facility.views.pyaml import CONFIGURATION_FILE
from osprey_connectors.simulation.engines import record_addresses
from tests.facility._pyaml_trees import (
    measured_tree,
    view_inputs,
    with_written_input,
    write_view,
)
from tests.facility._synthetic_trees import unwired


def _devices(tmp_path: Path, tree: dict[str, Any], model: str) -> dict[str, dict[str, Any]]:
    directory, _ = write_view(tmp_path, tree)
    configuration = yaml.safe_load((directory / model / CONFIGURATION_FILE).read_text())
    return {device["name"]: device for device in configuration["devices"]}


def test_each_corrector_plane_is_one_magnet_on_the_shared_element(tmp_path: Path) -> None:
    devices = _devices(tmp_path, measured_tree(), "LINE")
    assert devices["LINE_COR1_h"]["type"] == "pyaml.magnet.hcorrector"
    assert devices["LINE_COR1_v"]["type"] == "pyaml.magnet.vcorrector"
    assert devices["LINE_COR1_h"]["lattice_names"] == "list(COR1)"
    assert devices["LINE_COR1_v"]["lattice_names"] == "list(COR1)"
    assert devices["LINE_COR1_h"]["model"]["powerconverter"] == "LCOR:H:SP"
    assert devices["LINE_COR1_v"]["model"]["powerconverter"] == "LCOR:V:SP"


def test_a_split_magnet_drives_every_slice_element(tmp_path: Path) -> None:
    devices = _devices(tmp_path, measured_tree(), "SR")
    assert devices["SR_QF"]["type"] == "pyaml.magnet.quadrupole"
    assert devices["SR_QF"]["lattice_names"] == "list(QFA,QFB)"


def test_a_paired_setpoint_reads_its_readback(tmp_path: Path) -> None:
    devices = _devices(tmp_path, measured_tree(), "SR")
    assert devices["SR_QF"]["model"]["powerconverter"] == "(QF:RB, QF:SP)"
    assert devices["SR_QD"]["model"]["powerconverter"] == "QD:SP"


@pytest.mark.parametrize(
    "device",
    [
        pytest.param(
            {
                "type": "pyaml.diagnostics.bpm",
                "name": "SR_BPM1",
                "lattice_names": "list(BPM1)",
                "x_pos": "BPM1:X[mm]",
                "y_pos": "BPM1:Y[mm]",
            },
            id="bpm-in-its-channels-unit",
        ),
        pytest.param(
            {
                "type": "pyaml.diagnostics.tune_monitor",
                "name": "BETATRON_TUNE",
                "tune_h": "SR:TUNE:X",
                "tune_v": "SR:TUNE:Y",
            },
            id="tune-paired-with-the-other-plane",
        ),
    ],
)
def test_a_diagnostic_is_written_whole(tmp_path: Path, device: dict[str, str]) -> None:
    assert _devices(tmp_path, measured_tree(), "SR")[device["name"]] == device


def test_a_vertical_tune_instrument_still_reads_x_first(tmp_path: Path) -> None:
    tree = measured_tree()
    tree["simulation/measurement/SR.yaml"]["instruments"]["tune"] = "SR:TUNE:Y"
    monitor = _devices(tmp_path, tree, "SR")["BETATRON_TUNE"]
    assert (monitor["tune_h"], monitor["tune_v"]) == ("SR:TUNE:X", "SR:TUNE:Y")


def test_a_whole_tune_waveform_is_read_by_element(tmp_path: Path) -> None:
    tree = measured_tree()
    channels = tree["records/channels.yaml"]
    channels[:] = [c for c in channels if not str(c["id"]).startswith("SR:TUNE")]
    channels.append(
        {"id": "SR:TUNES", "value_type": "waveform", "shape": [3], "on": {"place": "SR"}}
    )
    (sr,) = [model for model in tree["simulation/models.yaml"] if model["name"] == "SR"]
    sr["wiring"] = unwired(sr["wiring"], "SR:TUNE*")
    sr["wiring"].append({"reads": [{"address": "SR:TUNES"}], "engine": {"attribute": "tune"}})
    tree["simulation/measurement/SR.yaml"]["instruments"]["tune"] = "SR:TUNES"
    monitor = _devices(tmp_path, tree, "SR")["BETATRON_TUNE"]
    assert (monitor["tune_h"], monitor["tune_v"]) == ("SR:TUNES@0", "SR:TUNES@1")


def test_the_rf_plant_drives_the_rf_instrument_in_its_unit(tmp_path: Path) -> None:
    tree = measured_tree()
    tree["records/devices.yaml"].append({"id": "SR/CAV", "class": "AcceleratingCavity"})
    tree["records/channels.yaml"].append(
        {"id": "RF:SP", "role": "setpoint", "unit": "MHz", "on": {"device": "SR/CAV"}}
    )
    tree["simulation/measurement/SR.yaml"]["instruments"]["rf"] = "RF:SP"
    devices = _devices(tmp_path, tree, "SR")
    assert devices["DEFAULT_RF_PLANT"] == {
        "type": "pyaml.rf.rf_plant",
        "name": "DEFAULT_RF_PLANT",
        "masterclock": "RF:SP[MHz]",
    }
    assert devices["BETATRON_TUNE"]["rf_plant_name"] == "DEFAULT_RF_PLANT"


def _shared_supply_tree() -> dict[str, Any]:
    tree = measured_tree()
    channels = tree["records/channels.yaml"]
    channels[:] = [c for c in channels if c["id"] not in ("QF:SP", "QF:RB", "QD:SP")]
    channels.append(
        {
            "id": "Q:FAMILY:SP",
            "role": "setpoint",
            "endpoint_of": ["SR/QF", "SR/QD"],
            "on": {"place": "SR"},
        }
    )
    (sr,) = [model for model in tree["simulation/models.yaml"] if model["name"] == "SR"]
    sr["wiring"] = unwired(sr["wiring"], "QF:SP", "QF:RB", "QD:SP")
    sr["wiring"].append(
        {
            "inputs": [{"address": "Q:FAMILY:SP"}],
            "slices": [
                {"element": "QFA", "device": "SR/QF"},
                {"element": "QD", "device": "SR/QD"},
                {"element": "QFB", "device": "SR/QF"},
            ],
            "engine": {"attribute": "PolynomB", "index": 1},
        }
    )
    return tree


def test_a_supply_shared_by_two_devices_is_one_magnet_per_device(tmp_path: Path) -> None:
    """Each device a shared setpoint supplies is a magnet on that setpoint, over its own slices."""
    devices = _devices(tmp_path, _shared_supply_tree(), "SR")
    magnets = [name for name, device in devices.items() if "model" in device]
    assert magnets == ["SR_QD", "SR_QF"]
    assert devices["SR_QF"]["lattice_names"] == "list(QFA,QFB)"
    assert devices["SR_QD"]["lattice_names"] == "list(QD)"
    for name in magnets:
        assert devices[name]["model"]["powerconverter"] == "Q:FAMILY:SP"


def test_a_shared_supply_s_magnets_each_scale_by_their_own_slices(tmp_path: Path) -> None:
    directory, _ = write_view(tmp_path, _shared_supply_tree())
    configuration = yaml.safe_load((directory / "SR" / CONFIGURATION_FILE).read_text())
    brho = configuration["energy"] / 299792458.0
    factors = {
        device["name"]: device["model"]["calibration_factor"]
        for device in configuration["devices"]
        if "model" in device
    }
    # QFA and QFB are 0.25 m each and QD is 0.5 m; the three together are 1 m.
    assert factors == {"SR_QD": pytest.approx(0.5 * brho), "SR_QF": pytest.approx(0.5 * brho)}


def test_a_shared_supply_s_magnets_are_all_in_the_role_s_array(tmp_path: Path) -> None:
    directory, _ = write_view(tmp_path, _shared_supply_tree())
    configuration = yaml.safe_load((directory / "SR" / CONFIGURATION_FILE).read_text())
    (quads,) = [array for array in configuration["arrays"] if array["name"] == "SR_Q"]
    assert quads["elements"] == ["SR_QD", "SR_QF"]


def _with_octupole(tree: dict[str, Any], klass: str | None = "Octupole") -> dict[str, Any]:
    """The SR ring with its ``QD`` supplied as a device of ``klass`` that no group role names."""
    device = {"id": "SR/OCT1"} if klass is None else {"id": "SR/OCT1", "class": klass}
    tree["records/devices.yaml"].append(device)
    tree["records/groups.yaml"].append({"id": "SR/OCT", "members": ["SR/OCT1"]})
    for channel in tree["records/channels.yaml"]:
        if channel["id"] == "QD:SP":
            channel["on"] = {"device": "SR/OCT1"}
    for group in tree["records/groups.yaml"]:
        if group["id"] == "SR/Q":
            group["members"] = ["SR/QF"]
    return tree


def test_a_wired_device_no_role_names_is_a_magnet_of_its_class(tmp_path: Path) -> None:
    devices = _devices(tmp_path, _with_octupole(measured_tree()), "SR")
    assert devices["SR_OCT1"]["type"] == "pyaml.magnet.octupole"
    assert devices["SR_OCT1"]["model"]["unit"] == "1/m**3"
    assert devices["SR_OCT1"]["model"]["powerconverter"] == "QD:SP"


def test_a_facility_class_is_the_magnet_its_parent_is(tmp_path: Path) -> None:
    tree = _with_octupole(measured_tree(), "OCT")
    tree["vocabulary/classes.yaml"] = [{"class": "OCT", "parent": "Octupole"}]
    devices = _devices(tmp_path, tree, "SR")
    assert devices["SR_OCT1"]["type"] == "pyaml.magnet.octupole"


def test_every_group_holding_an_element_is_an_array(tmp_path: Path) -> None:
    tree = _with_octupole(measured_tree())
    tree["records/groups.yaml"].append({"id": "SR/ALL", "members": ["SR/OCT1", "SR/BPM1"]})
    tree["records/groups.yaml"].append({"id": "SR/EMPTY", "members": []})
    directory, _ = write_view(tmp_path, tree)
    configuration = yaml.safe_load((directory / "SR" / CONFIGURATION_FILE).read_text())
    arrays = {array["name"]: array for array in configuration["arrays"]}
    assert list(arrays) == ["SR_BPM", "SR_Q", "SR_ALL", "SR_OCT"]
    assert arrays["SR_OCT"] == {
        "type": "pyaml.arrays.magnet",
        "name": "SR_OCT",
        "elements": ["SR_OCT1"],
    }
    assert arrays["SR_ALL"]["type"] == "pyaml.arrays.element"
    assert sorted(arrays["SR_ALL"]["elements"]) == ["SR_BPM1", "SR_OCT1"]


def test_pyaml_loads_a_view_with_an_octupole_and_a_mixed_array(tmp_path: Path) -> None:
    from pyaml.accelerator import Accelerator

    tree = _with_octupole(measured_tree())
    tree["records/groups.yaml"].append({"id": "SR/ALL", "members": ["SR/OCT1", "SR/BPM1"]})
    directory, _ = write_view(tmp_path, tree)
    sr = Accelerator.load(str(directory / "SR" / CONFIGURATION_FILE))
    assert sr.design.magnet.get("SR_OCT1").get_name() == "SR_OCT1"
    assert sorted(sr.design.get_array("SR_ALL").names()) == ["SR_BPM1", "SR_OCT1"]
    assert sr.design.get_array("SR_OCT").names() == ["SR_OCT1"]


def test_a_device_of_a_class_pyaml_has_no_magnet_for_is_no_element(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A dipole is outside what the view holds, as a valve is: nothing is left out to name."""
    devices = _devices(tmp_path, _with_octupole(measured_tree(), "Dipole"), "SR")
    assert "SR_OCT1" not in devices
    assert "OCT1" not in capsys.readouterr().err


def _renamed(value: Any, old: str, new: str) -> Any:
    if isinstance(value, dict):
        return {_renamed(k, old, new): _renamed(v, old, new) for k, v in value.items()}
    if isinstance(value, list):
        return [_renamed(item, old, new) for item in value]
    return new if value == old else value


def test_a_setpoint_whose_address_no_channel_reference_holds_is_left_out_with_a_note(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A reference is ``ADDR`` or ``(RB, SP)``, so an address holding a comma has none."""
    from pyaml.accelerator import Accelerator

    tree = _renamed(_with_octupole(measured_tree()), "QD:SP", "QD,1:SP")
    directory, _ = write_view(tmp_path, tree)
    configuration = yaml.safe_load((directory / "SR" / CONFIGURATION_FILE).read_text())
    assert "SR_OCT1" not in {device["name"] for device in configuration["devices"]}
    assert "SR_OCT" not in {array["name"] for array in configuration["arrays"]}
    assert (
        "view pyaml: SR has 1 setpoint whose address a pyAML channel reference cannot hold, "
        "left out: QD,1:SP"
    ) in capsys.readouterr().err
    Accelerator.load(str(directory / "SR" / CONFIGURATION_FILE))


def test_a_device_stating_no_class_is_the_corrector_of_the_plane_it_steers(
    tmp_path: Path,
) -> None:
    tree = measured_tree()
    for device in tree["records/devices.yaml"]:
        if device["id"] == "LINE/COR1":
            del device["class"]
    devices = _devices(tmp_path, tree, "LINE")
    assert devices["LINE_COR1_h"]["type"] == "pyaml.magnet.hcorrector"
    assert devices["LINE_COR1_v"]["type"] == "pyaml.magnet.vcorrector"


def test_a_role_naming_a_device_the_view_has_no_magnet_for_stops_the_build(
    tmp_path: Path,
) -> None:
    from osprey_facility.errors import FacilityBuildError

    tree = measured_tree()
    for device in tree["records/devices.yaml"]:
        if device["id"] == "SR/QD":
            del device["class"]
    with pytest.raises(FacilityBuildError, match="view-unsupported") as stopped:
        view_inputs_checked(tmp_path, tree)
    assert (
        "group role quad of model SR names QD:SP on device SR/QD, whose class "
        "(none stated) is no magnet class the view renders"
    ) in str(stopped.value)


def test_a_written_input_on_a_magnet_naming_no_element_is_no_member_of_its_role(
    tmp_path: Path,
) -> None:
    """The quadrupole's summed trim sets no magnet: the view has one magnet for the device."""
    tree = with_written_input(measured_tree())
    view_inputs_checked(tmp_path / "checked", tree)
    directory, _ = write_view(tmp_path / "written", tree)
    configuration = yaml.safe_load((directory / "SR" / CONFIGURATION_FILE).read_text())
    devices = {device["name"]: device for device in configuration["devices"]}
    arrays = {array["name"]: array["elements"] for array in configuration["arrays"]}
    assert devices["SR_QD"]["model"]["powerconverter"] == "QD:SP"
    assert "QD:TRIM" not in yaml.safe_dump(configuration)
    assert sorted(arrays["SR_Q"]) == ["SR_QD", "SR_QF"]


def test_a_role_naming_a_setpoint_that_supplies_a_device_of_no_magnet_class_names_that_device(
    tmp_path: Path,
) -> None:
    """The stop blames the device the setpoint supplies, not the one its channel is on."""
    from osprey_facility.errors import FacilityBuildError

    tree = measured_tree()
    tree["records/devices.yaml"].append({"id": "SR/B1", "class": "Dipole"})
    (sr,) = [model for model in tree["simulation/models.yaml"] if model["name"] == "SR"]
    (strength,) = [entry for entry in sr["wiring"] if "QD:SP" in record_addresses(entry)]
    del strength["element"]
    strength["slices"] = [{"element": "QD", "device": "SR/B1"}]
    with pytest.raises(FacilityBuildError, match="view-unsupported") as stopped:
        view_inputs_checked(tmp_path, tree)
    assert (
        "group role quad of model SR names QD:SP, which supplies device SR/B1, whose class "
        "(Dipole) is no magnet class the view renders"
    ) in str(stopped.value)


def test_two_strengths_on_one_device_that_are_not_its_two_planes_stop_the_build(
    tmp_path: Path,
) -> None:
    from osprey_facility.errors import FacilityBuildError

    tree = measured_tree()
    for channel in tree["records/channels.yaml"]:
        if channel["id"] == "QD:SP":
            channel["on"] = {"device": "SR/QF"}
    with pytest.raises(FacilityBuildError, match="view-unsupported") as stopped:
        view_inputs_checked(tmp_path, tree)
    assert (
        "device SR/QF has 2 strength setpoints in model SR (QD:SP, QF:SP) that are not "
        "one per corrector plane"
    ) in str(stopped.value)
    assert not (tmp_path / "view").exists()


def view_inputs_checked(tmp_path: Path, tree: dict[str, Any]) -> None:
    """Run the stops a render runs before it writes its pyAML view."""
    from osprey.facility.views.pyaml import check_measured_decks, check_view_elements

    inputs = view_inputs(tmp_path, tree)
    check_measured_decks(inputs)
    check_view_elements(inputs)
