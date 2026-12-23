"""The mml layer's identity model on the nsls2 and spear3 fixture exports.

A device is the export's ``CommonNames`` entry at its slot's position, or
what the mapping's ``devices`` answer says where the export names none; an
address bound by several devices is one channel naming each of them in
``endpoint_of``, and slots naming one device, within a family or across the
export's systems, are one record.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Callable
from functools import reduce
from itertools import permutations
from pathlib import Path
from typing import Any

import pytest
import yaml

from osprey_facility.errors import ImportStop
from osprey_facility.layers.mml.family import FamilyView
from osprey_facility.layers.mml.identity import (
    axis_twins,
    common_class,
    device_ids,
    endpoints,
)
from osprey_facility.layers.mml.importer import LAYER_DIR, import_mml
from osprey_facility.layers.mml.mapping import MAPPING_FILE, Coordinates, SameAs
from osprey_facility.validate import run_stages
from tests._builds import FRAMEWORK_CHECKS
from tests.facility._mml_built import MmlImport, load_yaml, read_yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
FIXTURES = REPO_ROOT / "tests" / "fixtures" / "mml"

TREES: dict[str, tuple[str, ...]] = {
    "spear3": ("spear3.storagering",),
    "nsls2": ("nsls2.storagering", "nsls2.ltb"),
}


def _rows(facility: Path, name: str) -> list[dict[str, Any]]:
    """The layer's record file ``name``, parsed once; the caller only reads it."""
    rows: list[dict[str, Any]] = read_yaml(facility / LAYER_DIR / name)
    return rows


def _by_id(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {row["id"]: row for row in rows}


def _ao(stem: str) -> dict[str, Any]:
    tree = stem.split(".", 1)[0]
    return json.loads((FIXTURES / tree / f"{stem}.ao.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module", params=sorted(TREES))
def imported(request: pytest.FixtureRequest, mml_imported: Callable[[str], MmlImport]) -> Path:
    """Each tree's one import of the run; the cases only read it."""
    return mml_imported(request.param).facility


@pytest.fixture(scope="module")
def spear3(mml_imported: Callable[[str], MmlImport]) -> Path:
    return mml_imported("spear3").facility


@pytest.fixture(scope="module")
def nsls2(mml_imported: Callable[[str], MmlImport]) -> Path:
    return mml_imported("nsls2").facility


# -- CommonName by position ---------------------------------------------------


def test_no_device_id_is_a_family_ordinal(imported: Path) -> None:
    devices = [row["id"] for row in _rows(imported, "devices.yaml")]
    tokens = {group["id"] for group in _rows(imported, "groups.yaml")}
    ordinal = re.compile(rf"/(?:{'|'.join(map(re.escape, sorted(tokens)))})_\d+$")
    assert [device for device in devices if ordinal.search(device)] == []
    assert len(devices) == len(set(devices))


def test_each_device_is_its_common_name_at_its_slot(spear3: Path) -> None:
    ao = _ao("spear3.storagering")
    channels = _by_id(_rows(spear3, "channels.yaml"))
    devices = _by_id(_rows(spear3, "devices.yaml"))
    for name, address in zip(
        ao["BPMx"]["CommonNames"], ao["BPMx"]["Monitor"]["ChannelNames"], strict=True
    ):
        device = f"StorageRing/{name}"
        assert devices[device]["label"] == name
        assert "names" not in devices[device]
        assert channels[address.strip()]["on"] == {"device": device}


def test_a_family_answered_address_is_named_by_its_addresses(spear3: Path) -> None:
    ao = _ao("spear3.storagering")
    devices = _by_id(_rows(spear3, "devices.yaml"))
    channels = _by_id(_rows(spear3, "channels.yaml"))
    gauges = [address.strip() for address in ao["IonGauge"]["Monitor"]["ChannelNames"]]
    owners = [channels[address]["on"]["device"] for address in gauges]
    assert len(set(owners)) == len(gauges)
    assert owners[0] == "StorageRing/VG01_AM1"
    assert all(owner in devices and "names" not in devices[owner] for owner in owners)


def test_families_naming_one_device_share_it(nsls2: Path) -> None:
    """Both corrector planes of one CommonName are one combined device."""
    ao = _ao("nsls2.storagering")
    devices = _by_id(_rows(nsls2, "devices.yaml"))
    channels = _by_id(_rows(nsls2, "channels.yaml"))
    groups = _by_id(_rows(nsls2, "groups.yaml"))
    name = ao["HCM"]["CommonNames"][0]
    device = f"StorageRing/{name}"
    for family in ("HCM", "VCM"):
        setpoint = ao[family]["Setpoint"]["ChannelNames"][0].strip()
        assert channels[setpoint]["on"] == {"device": device}
        assert device in groups[family]["members"]
    assert devices[device]["class"] == "Corrector"


# -- shared endpoints ---------------------------------------------------------


def test_each_address_is_written_once(imported: Path) -> None:
    ids = Counter(row["id"] for row in _rows(imported, "channels.yaml"))
    assert [address for address, count in ids.items() if count > 1] == []


def test_a_shared_address_names_every_owner(imported: Path) -> None:
    devices = _by_id(_rows(imported, "devices.yaml"))
    shared = [row for row in _rows(imported, "channels.yaml") if "endpoint_of" in row]
    assert shared
    for row in shared:
        # A wired shared address is on the one device the import adds to hold it.
        holder = (row.get("on") or {}).get("device")
        if holder is not None:
            assert holder not in row["endpoint_of"]
            assert row["id"] in devices[holder]["description"]
            assert "class" not in devices[holder]
        assert "slices" not in row
        assert len(row["endpoint_of"]) > 1
        assert row["endpoint_of"] == sorted(set(row["endpoint_of"]))
        assert all(device in devices for device in row["endpoint_of"])


def test_one_supply_is_an_endpoint_of_every_magnet_on_it(spear3: Path) -> None:
    ao = _ao("spear3.storagering")
    channels = _by_id(_rows(spear3, "channels.yaml"))
    bends = sorted({f"StorageRing/{name}" for name in ao["BEND"]["CommonNames"]})
    address = ao["BEND"]["Monitor"]["ChannelNames"][0].strip()
    assert channels[address]["endpoint_of"] == bends


def test_a_family_folded_into_another_binds_that_family_s_devices(nsls2: Path) -> None:
    """Each position monitor is one device carrying both axes' channels."""
    channels = _by_id(_rows(nsls2, "channels.yaml"))
    groups = _by_id(_rows(nsls2, "groups.yaml"))
    for stem, model, count in (("nsls2.storagering", "StorageRing", 180), ("nsls2.ltb", "LTB", 7)):
        ao = _ao(stem)
        devices = [f"{model}/{name}" for name in ao["BPMx"]["CommonNames"]]
        assert len(devices) == count
        for family in ("BPMx", "BPMy"):
            addresses = ao[family]["Monitor"]["ChannelNames"]
            assert len(addresses) == count
            bound = [(a.strip(), d) for a, d in zip(addresses, devices, strict=True) if a.strip()]
            assert bound
            assert [channels[address]["on"]["device"] for address, _ in bound] == [
                device for _, device in bound
            ]
    assert {"BPMx", "BPMy"} <= set(groups["BPM"]["names"])
    assert len(groups["BPM"]["members"]) == 187


def test_an_address_both_axes_of_one_device_bind_is_on_that_device(nsls2: Path) -> None:
    ao = _ao("nsls2.ltb")
    channels = _by_id(_rows(nsls2, "channels.yaml"))
    address = ao["BPMx"]["Sum"]["ChannelNames"][0].strip()
    assert address == ao["BPMy"]["Sum"]["ChannelNames"][0].strip()
    assert channels[address]["on"] == {"device": f"LTB/{ao['BPMx']['CommonNames'][0]}"}


# -- dedup --------------------------------------------------------------------


def test_slots_repeating_a_common_name_are_one_device(nsls2: Path) -> None:
    ao = _ao("nsls2.storagering")
    groups = _by_id(_rows(nsls2, "groups.yaml"))
    channels = _by_id(_rows(nsls2, "channels.yaml"))
    names = ao["SQ"]["CommonNames"]
    assert len(names) > len(set(names))
    assert groups["SQ"]["members"] == sorted({f"StorageRing/{name}" for name in names})
    address = ao["SQ"]["Setpoint"]["ChannelNames"][0].strip()
    assert channels[address]["on"] == {"device": f"StorageRing/{names[0]}"}


def test_the_imported_tree_states_no_id_twice(imported: Path) -> None:
    report = run_stages(imported, project_name="demo", extra_checks=FRAMEWORK_CHECKS)
    assert [e.format_message() for e in report.errors if e.kind == "layer-duplicate"] == []
    assert report.failed != "load"


def _view(system: str, family: str, names: list[str], addresses: list[str]) -> FamilyView:
    body = {"CommonNames": names, "Setpoint": {"ChannelNames": addresses}}
    return FamilyView(system, family, body)


def test_a_device_listed_under_two_systems_is_one_record() -> None:
    """A slot whose address and name carry another system's token is that system's device."""
    views = [
        _view("Up", "Q", ["Up_Q1", "Down_Q1"], ["Up:Q1:SP", "Down:Q1:SP"]),
        _view("Down", "Q", ["Down_Q1", "Down Q2"], ["Down:Q1:SP", "Down:Q2:SP"]),
    ]
    ids = device_ids(views, {"Up": "First", "Down": "Second"})
    assert ids == [["First/Q1", "Second/Q1"], ["Second/Q1", "Second/Q2"]]
    assert endpoints(views, ids) == {
        "Up:Q1:SP": ["First/Q1"],
        "Down:Q1:SP": ["Second/Q1"],
        "Down:Q2:SP": ["Second/Q2"],
    }


def test_an_address_two_devices_bind_names_both() -> None:
    views = [
        _view("Up", "A", ["A1", "A2"], ["Up:S:SP", "Up:S:SP"]),
        _view("Up", "B", ["B1"], ["Up:S:SP"]),
    ]
    ids = device_ids(views, {"Up": "First"})
    assert endpoints(views, ids) == {"Up:S:SP": ["First/A1", "First/A2", "First/B1"]}


# -- what the mapping decides -------------------------------------------------


def _stop(views: list[FamilyView], devices: dict[str, Any] | None = None) -> ImportStop:
    with pytest.raises(ImportStop) as stop:
        device_ids(views, {"Up": "First"}, devices)
    return stop.value


def test_a_family_naming_no_device_stops_until_the_mapping_decides() -> None:
    views = [
        _view("Up", "G", [], ["Up:VG1/AM1", "Up:VG2/AM1"]),
        _view("Up", "Q", ["Q1"], ["Up:Q1:SP"]),
        _view("Up", "H", ["H1", ""], ["Up:H1:SP", "Up:H2:SP"]),
    ]
    stop = _stop(views)
    assert stop.problem == "mapping-undecided"
    assert stop.format_message().splitlines() == [
        "import mml: mapping-undecided: families.G.devices: "
        "write address, a list of names, {coordinates: <stem>} or {same_as: <family>}",
        "import mml: mapping-undecided: families.H.devices: "
        "write address, a list of names, {coordinates: <stem>} or {same_as: <family>}",
    ]


def test_names_on_a_family_naming_no_device_is_invalid() -> None:
    stop = _stop([_view("Up", "H", ["H1", ""], ["Up:H1:SP", "Up:H2:SP"])], {"H": "names"})
    assert stop.format_message() == (
        "import mml: mapping-invalid: families.H.devices: H in Up names no device 2; "
        "write address, a list of names, {coordinates: <stem>} or {same_as: <family>}"
    )


def test_address_names_each_slot_by_its_address_token() -> None:
    views = [_view("Up", "G", [], ["Up:VG1/AM1", "Up:VG1/AM1:B"])]
    ids = device_ids(views, {"Up": "First"}, {"G": "address"})
    assert ids == [["First/VG1_AM1", "First/VG1_AM1_1"]]


def test_address_overrides_the_names_the_export_states() -> None:
    views = [_view("Up", "Q", ["Q1", "Q2"], ["Up:MA:SP", "Up:MB:SP"])]
    assert device_ids(views, {"Up": "First"}, {"Q": "address"}) == [["First/MA", "First/MB"]]


def test_an_address_id_is_never_handed_to_two_slots() -> None:
    views = [
        _view("Up", "A", [], ["Up:X:A", "Up:X:B"]),
        _view("Up", "C", [], ["Up:W:A", "Up:X:D"]),
    ]
    ids = device_ids(views, {"Up": "First"}, {"A": "address", "C": "address"})
    assert ids == [["First/X", "First/X_1"], ["First/W", "First/X_2"]]


def test_a_braced_address_names_its_device_through_the_brace() -> None:
    views = [
        _view("SR", "B", [], ["SR:C30-BI{BPM:1}Pos:Y-I", "SR:C30-BI{BPM:5}Pos:Y-I"]),
        _view("SR", "L", [], ["LTB-BI{BPM:1}Pos:X-I", "LTB-BI{BPM:2}Pos:X-I"]),
    ]
    ids = device_ids(views, {"SR": "First"}, {"B": "address", "L": "address"})
    assert ids == [
        ["First/C30_BI_BPM_1", "First/C30_BI_BPM_5"],
        ["First/LTB_BI_BPM_1", "First/LTB_BI_BPM_2"],
    ]


def test_a_list_names_each_slot_in_order() -> None:
    views = [_view("Up", "G", [], ["Up:VG1/AM1", "Up:VG2/AM1"])]
    ids = device_ids(views, {"Up": "First"}, {"G": ("Gauge_A", "Gauge_B")})
    assert ids == [["First/Gauge_A", "First/Gauge_B"]]


def test_a_list_of_another_length_than_the_devices_is_invalid() -> None:
    stop = _stop([_view("Up", "G", [], ["Up:VG1/AM1", "Up:VG2/AM1"])], {"G": ("Gauge_A",)})
    assert stop.format_message() == (
        "import mml: mapping-invalid: families.G.devices: lists 1 names and G has 2 devices in Up"
    )


def _axes() -> list[FamilyView]:
    return [
        _view("Up", "Py", [], ["Up{P:1}Pos:Y", "Up{P:2}Pos:Y"]),
        _view("Up", "Px", ["P1", "P2"], ["Up{P:1}Pos:X", "Up{P:2}Pos:X"]),
    ]


def test_same_as_gives_each_slot_the_named_family_s_device() -> None:
    views = _axes()
    ids = device_ids(views, {"Up": "First"}, {"Py": SameAs("Px")})
    assert ids == [["First/P1", "First/P2"], ["First/P1", "First/P2"]]
    assert endpoints(views, ids)["Up{P:1}Pos:Y"] == ["First/P1"]


def test_same_as_follows_a_list_too() -> None:
    views = [
        _view("Up", "Py", [], ["Up{P:1}Pos:Y"]),
        _view("Up", "Px", [], ["Up{P:1}Pos:X"]),
    ]
    ids = device_ids(views, {"Up": "First"}, {"Py": SameAs("Px"), "Px": ("Monitor_1",)})
    assert ids == [["First/Monitor_1"], ["First/Monitor_1"]]


@pytest.mark.parametrize(
    ("answers", "line"),
    [
        (
            {"Py": SameAs("Pz"), "Pz": SameAs("Px")},
            "Pz is itself a same_as; name the family it names",
        ),
        ({"Py": SameAs("Other")}, "Up carries no family Other"),
        ({"Py": SameAs("Q")}, "Py has 2 devices in Up and Q has 1"),
    ],
)
def test_same_as_a_family_that_cannot_lend_its_devices_is_invalid(
    answers: dict[str, Any], line: str
) -> None:
    views = [*_axes(), _view("Up", "Q", ["Q1"], ["Up:Q1:SP"])]
    stop = _stop(views, answers)
    assert stop.format_message().splitlines() == [
        f"import mml: mapping-invalid: families.Py.devices: {line}"
    ]


def test_same_as_may_name_an_address_family() -> None:
    views = _axes()
    ids = device_ids(views, {"Up": "First"}, {"Py": SameAs("Px"), "Px": "address"})
    assert ids == [["First/Up_P_1", "First/Up_P_2"], ["First/Up_P_1", "First/Up_P_2"]]


def test_same_as_without_device_lists_stays_positional() -> None:
    views = [
        _view("Up", "Py", [], ["Up:B2:Y", "Up:B1:Y"]),
        _listed("Up", "Px", ["B1", "B2"], ["Up:B1:X", "Up:B2:X"], [[1, 1], [1, 2]]),
    ]
    ids = device_ids(views, {"Up": "First"}, {"Py": SameAs("Px")})
    assert ids == [["First/B1", "First/B2"], ["First/B1", "First/B2"]]


def _listed(
    system: str, family: str, names: list[str], addresses: list[str], rows: Any
) -> FamilyView:
    body = {
        "DeviceList": rows,
        "CommonNames": names,
        "Monitor": {"ChannelNames": addresses},
    }
    return FamilyView(system, family, body)


def _bpms(rows: list[list[int]]) -> list[FamilyView]:
    """BPMx answered by coordinates over four cells, and BPM over ``rows``."""
    cells = [[1, 1], [2, 1], [3, 1], [4, 1]]
    return [
        _listed("Up", "BPMx", [], [f"Up:BPM{s}:X" for s, _ in cells], cells),
        _listed("Up", "BPM", [], [f"Up:BPM{s}:X" for s, _ in rows], rows),
    ]


def test_coordinates_name_each_slot_by_its_sector_and_device() -> None:
    views = [_listed("Up", "B", [], ["Up:B1:X", "Up:B2:X"], [[1, 2], [3, 10]])]
    ids = device_ids(views, {"Up": "First"}, {"B": Coordinates("BPM")})
    assert ids == [["First/BPM_1_2", "First/BPM_3_10"]]
    views = [_listed("Up", "B", [], ["Up:B1:X", "Up:B2:X"], [[1.0, 2.0], [1, 2]])]
    assert device_ids(views, {"Up": "First"}, {"B": Coordinates("BPM")}) == [
        ["First/BPM_1_2", "First/BPM_1_2"]
    ]


def test_coordinates_give_the_id_a_sibling_s_common_names_give() -> None:
    views = [
        _listed("Up", "BPMx", [], ["Up:BPM1:X", "Up:BPM2:X"], [[1, 2], [2, 2]]),
        _listed(
            "Up", "BPM", ["BPM(1,2)", "BPM(2,2)"], ["Up:BPM1:X", "Up:BPM2:X"], [[1, 2], [2, 2]]
        ),
    ]
    ids = device_ids(views, {"Up": "First"}, {"BPMx": Coordinates("BPM"), "BPM": "names"})
    assert ids[0] == ids[1] == ["First/BPM_1_2", "First/BPM_2_2"]
    assert endpoints(views, ids) == {
        "Up:BPM1:X": ["First/BPM_1_2"],
        "Up:BPM2:X": ["First/BPM_2_2"],
    }


@pytest.mark.parametrize(
    ("rows", "line"),
    [
        (None, "B in Up states no DeviceList"),
        ([[1, 1], [1, -1]], "B device 2 in Up states no [sector, device]"),
        ([[1, 1.5], [1, 2]], "B device 1 in Up states no [sector, device]"),
        ([[1, 1], [True, 2]], "B device 2 in Up states no [sector, device]"),
    ],
)
def test_coordinates_on_a_family_without_a_device_list_are_invalid(rows: Any, line: str) -> None:
    stop = _stop([_listed("Up", "B", [], ["Up:B1:X", "Up:B2:X"], rows)], {"B": Coordinates("B")})
    assert stop.format_message() == (
        f"import mml: mapping-invalid: families.B.devices: {line}; "
        "write address, a list of names, {coordinates: <stem>} or {same_as: <family>}"
    )


def test_same_as_matches_by_coordinate_and_may_be_a_subset() -> None:
    views = _bpms([[3, 1], [1, 1]])
    ids = device_ids(views, {"Up": "First"}, {"BPMx": Coordinates("BPM"), "BPM": SameAs("BPMx")})
    assert ids[1] == ["First/BPM_3_1", "First/BPM_1_1"]
    assert endpoints(views, ids)["Up:BPM3:X"] == ["First/BPM_3_1"]


def test_same_as_a_coordinate_the_named_family_lacks_is_invalid() -> None:
    stop = _stop(_bpms([[1, 1], [5, 1]]), {"BPMx": Coordinates("BPM"), "BPM": SameAs("BPMx")})
    assert stop.format_message() == (
        "import mml: mapping-invalid: families.BPM.devices: BPM device [5, 1] in Up is no "
        "device of BPMx; name a family that carries every device of BPM"
    )


@pytest.mark.parametrize(
    ("answer", "names"),
    [
        ("address", []),
        (("A", "B", "C"), []),
        ("names", ["A", "B", "C"]),
        (None, ["A", "B", "C"]),
    ],
)
def test_same_as_a_row_the_named_family_states_for_two_devices_is_invalid(
    answer: Any, names: list[str]
) -> None:
    views = [
        _listed("Up", "P", names, ["Up:A:X", "Up:B:X", "Up:C:X"], [[1, 1], [1, 1], [2, 1]]),
        _listed("Up", "Q", [], ["Up:A:Y"], [[1, 1]]),
    ]
    devices: dict[str, Any] = {"Q": SameAs("P")}
    if answer is not None:
        devices["P"] = answer
    stop = _stop(views, devices)
    assert stop.format_message() == (
        "import mml: mapping-invalid: families.Q.devices: "
        "P states [1, 1] at slots that are different devices"
    )


def test_same_as_a_row_the_named_family_states_twice_under_one_name_is_matched() -> None:
    views = [
        _listed(
            "Up", "P", ["A", "A", "C"], ["Up:A:X", "Up:B:X", "Up:C:X"], [[1, 1], [1, 1], [2, 1]]
        ),
        _listed("Up", "Q", [], ["Up:A:Y"], [[1, 1]]),
    ]
    ids = device_ids(views, {"Up": "First"}, {"P": "names", "Q": SameAs("P")})
    assert ids[1] == ["First/A"]


def test_families_binding_the_two_axes_of_one_address_are_twins() -> None:
    py, px = _axes()
    assert axis_twins(py, px)
    assert not axis_twins(py, py)
    assert not axis_twins(py, _view("Up", "Q", ["Q1", "Q2"], ["Up{Q:1}Pos:X", "Up{P:2}Pos:X"]))
    assert not axis_twins(py, _view("Up", "Q", ["Q1"], ["Up{P:1}Pos:X"]))


def test_a_nameless_family_the_mapping_leaves_out_stops_the_import(tmp_path: Path) -> None:
    facility = tmp_path / "facility"
    target = facility / MAPPING_FILE
    target.parent.mkdir(parents=True)
    document = load_yaml(FIXTURES / "nsls2" / MAPPING_FILE)
    del document["families"]["BPMy"]["devices"]
    target.write_text(yaml.safe_dump(document, sort_keys=False), encoding="utf-8")
    with pytest.raises(ImportStop) as stop:
        import_mml(
            [FIXTURES / "nsls2" / f"nsls2.{stem}.ao.json" for stem in ("storagering", "ltb")],
            facility,
        )
    assert stop.value.format_message() == (
        "import mml: mapping-undecided: families.BPMy.devices: "
        "write address, a list of names, {coordinates: <stem>} or {same_as: <family>}"
    )
    assert not (facility / LAYER_DIR / "devices.yaml").exists()


def test_a_device_class_does_not_depend_on_family_order() -> None:
    branches = {"Left": "LeftRoot", "Right": "RightRoot", "Under": "LeftRoot"}
    folded = {
        reduce(lambda a, b: common_class(a, b, branches), order)
        for order in permutations(("Left", "Right", "Under"))
    }
    assert folded == {None}
