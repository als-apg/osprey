"""Every name a pyAML view holds maps to one address or id, and back."""

from __future__ import annotations

import pytest

from pyaml_cs_osprey.names import (
    NAME_RE,
    RF_PLANT_NAME,
    TUNE_MONITOR_NAME,
    UnmappedName,
    ViewNames,
    pyaml_name,
)

#: The demo SR model: two correctors, a BPM device, its groups and its RF setpoint.
SR_HCOR = "SR:MAG:HCM:01:CURRENT:SP"
SR_VCOR = "SR:MAG:VCM:01:CURRENT:SP"
SR_RF = "SR:RF:CAVITY:01:FREQUENCY:SP"
SR_GROUPS = {"bpm": ["SR/BPM"], "hcor": ["SR/HCM"], "vcor": ["SR/VCM"]}
SR_MAGNETS = [("SR/HCM01", SR_HCOR, "x"), ("SR/VCM01", SR_VCOR, "y")]

#: One NSLS-II transfer-line corrector: one device steered in both planes.
NSLS2_DEVICE = "LTB/Cor{1}"
NSLS2_H = "LTB-MG{Cor:1}I:Sp1-SP"
NSLS2_V = "LTB-MG{Cor:1}I:Sp2-SP"


def _sr() -> ViewNames:
    return ViewNames.build(magnets=SR_MAGNETS, bpms=["SR/BPM01"], groups=SR_GROUPS, rf=SR_RF)


@pytest.mark.parametrize(
    ("identifier", "name"),
    [
        ("SR:MAG:HCM:01:CURRENT:SP", "SR:MAG:HCM:01:CURRENT:SP"),
        ("SR/BPM", "SR_BPM"),
        ("LQ:SP", "LQ:SP"),
        ("SR:C02-MG{PS:QH1A}I:Sp1-SP", "SR:C02-MG_PS:QH1A_I:Sp1-SP"),
        ("10G-COR1H:CurrSetpt", "10G-COR1H:CurrSetpt"),
    ],
)
def test_a_name_keeps_name_characters_and_folds_the_rest(identifier: str, name: str) -> None:
    assert pyaml_name(identifier) == name
    assert NAME_RE.fullmatch(name)


@pytest.mark.parametrize("identifier", ["", "{}", "//"])
def test_an_identifier_with_no_name_character_is_refused(identifier: str) -> None:
    with pytest.raises(ValueError, match="pyAML name"):
        pyaml_name(identifier)


def test_sr_model_names_round_trip() -> None:
    names = _sr()
    for device, address, _ in SR_MAGNETS:
        name = names.magnet_name(device, address)
        assert names.magnet_address(name) == address
        assert names.magnet_device(name) == device
        assert names.magnet_names(address) == (name,)
    assert names.bpm_device(names.bpm_name("SR/BPM01")) == "SR/BPM01"
    assert names.rf_address(names.rf_plant_name(SR_RF)) == SR_RF
    assert names.rf_plant_name(SR_RF) == RF_PLANT_NAME


def test_the_sr_model_group_arrays_map_back_to_their_ids() -> None:
    names = _sr()
    arrays = {role: names.array_name(role) for role in SR_GROUPS}
    assert arrays == {"bpm": "SR_BPM", "hcor": "SR_HCM", "vcor": "SR_VCM"}
    for role, array in arrays.items():
        assert "/" not in array
        assert NAME_RE.fullmatch(array)
        assert names.array_groups(array) == tuple(SR_GROUPS[role])


def test_a_magnet_is_named_after_its_device() -> None:
    names = _sr()
    assert names.magnet_name("SR/HCM01", SR_HCOR) == "SR_HCM01"
    assert names.magnet_name("SR/VCM01", SR_VCOR) == "SR_VCM01"


def test_a_line_setpoint_round_trips() -> None:
    names = ViewNames.build(
        magnets=[("LINE/Q1", "LQ:SP", None)], bpms=["LINE/BPM1"], groups={"quad": ["LINE/Q"]}
    )
    assert names.magnet_name("LINE/Q1", "LQ:SP") == "LINE_Q1"
    assert names.magnet_address("LINE_Q1") == "LQ:SP"
    assert names.array_groups(names.array_name("quad")) == ("LINE/Q",)
    assert names.rf is None


def test_a_role_naming_several_groups_is_one_array_named_after_the_role() -> None:
    names = ViewNames.build(groups={"bpm": ["SR/BPM"], "quad": ["SR/QF", "SR/QD"]})
    assert names.array_name("quad") == "quad"
    assert names.array_groups("quad") == ("SR/QF", "SR/QD")
    assert names.groups["quad"] == ("SR/QF", "SR/QD")
    assert names.array_name("bpm") == "SR_BPM"


def test_a_group_inside_two_roles_lists_is_refused_naming_it() -> None:
    with pytest.raises(ValueError, match="group SR/X is named as quad and sext"):
        ViewNames.build(groups={"quad": ["SR/QF", "SR/X"], "sext": ["SR/X", "SR/SF"]})


def test_a_combined_corrector_gets_one_magnet_per_plane() -> None:
    """Both planes of one NSLS-II corrector device are two magnets, its id and the plane."""
    names = ViewNames.build(
        magnets=[(NSLS2_DEVICE, NSLS2_V, "y"), (NSLS2_DEVICE, NSLS2_H, "x")],
        groups={"hcor": ["HCM"], "vcor": ["VCM"]},
    )
    h, v = names.magnet_name(NSLS2_DEVICE, NSLS2_H), names.magnet_name(NSLS2_DEVICE, NSLS2_V)
    assert (h, v) == ("LTB_Cor_1__h", "LTB_Cor_1__v")
    assert (names.magnet_address(h), names.magnet_address(v)) == (NSLS2_H, NSLS2_V)
    assert names.magnet_device(h) == names.magnet_device(v) == NSLS2_DEVICE
    assert all(NAME_RE.fullmatch(name) for name in (h, v))


@pytest.mark.parametrize("planes", [(None, None), ("x", "x"), ("x", None), ("y", "y")], ids=str)
def test_two_strengths_of_one_device_other_than_its_two_planes_are_refused(
    planes: tuple[str | None, str | None],
) -> None:
    with pytest.raises(ValueError, match="device SR/QS1 has 2 strength setpoints, QS1:K and QS1:S"):
        ViewNames.build(magnets=[("SR/QS1", "QS1:K", planes[0]), ("SR/QS1", "QS1:S", planes[1])])


def test_three_strengths_of_one_device_are_refused() -> None:
    with pytest.raises(ValueError, match="device SR/C1 has 3 strength setpoints"):
        ViewNames.build(
            magnets=[("SR/C1", "C1:H", "x"), ("SR/C1", "C1:V", "y"), ("SR/C1", "C1:S", None)]
        )


def test_a_setpoint_shared_by_several_devices_is_one_magnet_per_device() -> None:
    names = ViewNames.build(magnets=[("SR/Q1", "PS:SP", None), ("SR/Q2", "PS:SP", None)])
    assert names.magnet_names("PS:SP") == ("SR_Q1", "SR_Q2")
    assert names.magnet_address("SR_Q1") == names.magnet_address("SR_Q2") == "PS:SP"
    assert (names.magnet_device("SR_Q1"), names.magnet_device("SR_Q2")) == ("SR/Q1", "SR/Q2")


def test_every_group_with_elements_is_an_array_named_after_it() -> None:
    names = ViewNames.build(
        groups={
            "bpm": ["SR/BPM"],
            "quad": ["SR/QF", "SR/QD"],
            "hcor": ["SR/COR"],
            "vcor": ["SR/COR"],
        },
        arrays=["SR/OCT", "SR/BPM", "SR/QF", "SR/QD", "SR/COR"],
    )
    assert dict(names.group_arrays) == {
        "SR/OCT": "SR_OCT",
        "SR/QF": "SR_QF",
        "SR/QD": "SR_QD",
        "SR/COR": "SR_COR",
    }
    assert names.array_groups("SR_OCT") == ("SR/OCT",)
    assert names.array_groups("SR_BPM") == ("SR/BPM",)
    assert names.array_groups("quad") == ("SR/QF", "SR/QD")


def test_a_group_array_and_a_role_array_sharing_a_name_are_refused() -> None:
    with pytest.raises(ValueError, match="groups SR/QF, SR/QD and quad would both be named quad"):
        ViewNames.build(groups={"quad": ["SR/QF", "SR/QD"]}, arrays=["quad"])


def test_one_group_named_for_both_corrector_planes_is_one_array_per_plane() -> None:
    names = ViewNames.build(groups={"bpm": ["SR/BPM"], "hcor": ["SR/COR"], "vcor": ["SR/COR"]})
    horizontal = names.array_name("hcor")
    vertical = names.array_name("vcor")
    assert (horizontal, vertical) == ("SR_COR_h", "SR_COR_v")
    assert names.array_groups(horizontal) == names.array_groups(vertical) == ("SR/COR",)
    assert names.array_name("bpm") == "SR_BPM"


def test_a_plane_array_name_another_group_would_take_is_refused() -> None:
    with pytest.raises(ValueError, match="SR/COR_h and SR/COR would both be named SR_COR_h"):
        ViewNames.build(groups={"bpm": ["SR/COR_h"], "hcor": ["SR/COR"], "vcor": ["SR/COR"]})


@pytest.mark.parametrize(
    ("groups", "roles"),
    [
        ({"quad": ["SR/M"], "sext": ["SR/M"]}, "quad and sext"),
        ({"bpm": ["SR/M"], "hcor": ["SR/M"]}, "bpm and hcor"),
        ({"hcor": ["SR/M"], "vcor": ["SR/M"], "quad": ["SR/M"]}, "hcor, vcor and quad"),
    ],
)
def test_one_group_named_by_two_roles_other_than_the_corrector_planes_is_refused(
    groups: dict[str, list[str]], roles: str
) -> None:
    with pytest.raises(ValueError, match=f"group SR/M is named as {roles}"):
        ViewNames.build(groups=groups)


def test_an_array_is_looked_up_by_a_role_the_view_names() -> None:
    with pytest.raises(UnmappedName, match="quad") as refused:
        _sr().array_name("quad")
    assert refused.value.key == "quad"


@pytest.mark.parametrize(
    ("lookup", "key"),
    [
        ("magnet_names", "SR:MAG:QF:01:CURRENT:SP"),
        ("bpm_name", "SR/BPM02"),
        ("rf_plant_name", "SR:RF:CAVITY:02:FREQUENCY:SP"),
        ("magnet_address", "SR_QF01"),
        ("magnet_device", "SR_QF01"),
        ("bpm_device", "SR_BPM02"),
        ("array_groups", "SR_QF"),
        ("rf_address", TUNE_MONITOR_NAME),
    ],
)
def test_an_unmapped_address_id_or_name_is_refused_naming_it(lookup: str, key: str) -> None:
    with pytest.raises(UnmappedName, match=key.replace("{", r"\{")) as refused:
        getattr(_sr(), lookup)(key)
    assert refused.value.key == key


def test_a_magnet_is_looked_up_by_its_device_and_its_setpoint() -> None:
    with pytest.raises(UnmappedName, match="SR/HCM01") as refused:
        _sr().magnet_name("SR/HCM01", SR_VCOR)
    assert refused.value.key == "SR/HCM01"


def test_a_view_without_rf_maps_no_rf_address() -> None:
    names = ViewNames.build(magnets=SR_MAGNETS[:1])
    with pytest.raises(UnmappedName, match=SR_RF):
        names.rf_plant_name(SR_RF)


def test_two_devices_sharing_a_name_are_refused_naming_both() -> None:
    with pytest.raises(ValueError, match=r"devices A\{1\} and A_1_ would both be named A_1_"):
        ViewNames.build(magnets=[("A{1}", "A:SP", None), ("A_1_", "B:SP", None)])


def test_a_plane_magnet_name_another_device_would_take_is_refused() -> None:
    with pytest.raises(ValueError, match="devices SR/C1 and SR/C1_h would both be named SR_C1_h"):
        ViewNames.build(
            magnets=[("SR/C1", "C1:H", "x"), ("SR/C1", "C1:V", "y"), ("SR/C1_h", "C2:H", "x")]
        )


def test_a_magnet_and_a_bpm_sharing_a_name_are_refused() -> None:
    with pytest.raises(ValueError, match="devices SR_X and SR/X would both be named SR_X"):
        ViewNames.build(magnets=[("SR_X", "X:SP", None)], bpms=["SR/X"])


def test_a_name_pyaml_reserves_is_refused() -> None:
    with pytest.raises(ValueError, match="pyAML reserves"):
        ViewNames.build(magnets=[(RF_PLANT_NAME, "X:SP", None)])


def test_a_repeated_magnet_is_one_magnet() -> None:
    names = ViewNames.build(magnets=[SR_MAGNETS[0], SR_MAGNETS[0]])
    assert dict(names.magnets) == {("SR/HCM01", SR_HCOR): "SR_HCM01"}
