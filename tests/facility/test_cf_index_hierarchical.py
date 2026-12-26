"""The hierarchical channel-finder index: the facility file as a tree of tree levels.

``data/channel_finder/hierarchical.json`` carries
``"schema": "osprey.facility.channel_finder/1"``, a ``hierarchy`` whose levels
are the facility's place level words, then ``class``, ``device`` and ``leaf``,
and a ``tree`` in which every channel sits at the same depth: an absent level
is the node ``-``. Each leaf's ``_channel_part`` is the full address, so the
hierarchical loader reads every channel back as exactly its address.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest

from osprey_facility.records import FacilityRecords
from tests._builds import FRAMEWORK_CHECKS
from tests._facility_file import FACILITY_V7

if TYPE_CHECKING:
    from tests.facility.conftest import BuiltProject


def _load(path: Path) -> Any:
    from osprey.services.channel_finder.databases.hierarchical import (
        HierarchicalChannelDatabase,
    )

    return HierarchicalChannelDatabase(str(path))


def _leaf(address: str) -> dict[str, Any]:
    return {"_channel_part": address}


# --- the loader --------------------------------------------------------------------


def test_a_bare_placeholder_pattern_loads_each_address_byte_for_byte(tmp_path: Path) -> None:
    addresses = (
        "SR04U___GDS1PS_AC00",
        "SR04U___GDS1PS_AM00",
        "SR01C___QF1____AM00",
        "BTS:HCM1:AC",
    )
    document = {
        "hierarchy": {
            "levels": [{"name": name, "type": "tree"} for name in ("class", "device", "leaf")],
            "naming_pattern": "{class}{device}{leaf}",
        },
        "tree": {
            "-": {
                "_channel_part": "",
                "_description": "no class",
                "-": {
                    "_channel_part": "",
                    "_description": "no device",
                    **{address: _leaf(address) for address in addresses},
                },
            }
        },
    }
    path = tmp_path / "hierarchical.json"
    path.write_text(json.dumps(document), encoding="utf-8")

    database = _load(path)

    assert {row["channel"] for row in database.get_all_channels()} == set(addresses)
    for address in addresses:
        assert database.channel_map[address]["path"] == {"class": "", "device": "", "leaf": address}


# --- the document ------------------------------------------------------------------


def _inputs(doc: dict[str, Any], rendered_config: dict[str, Any] | None = None) -> Any:
    from osprey.facility.views import ViewInputs

    return ViewInputs(
        records=FacilityRecords(doc),
        rendered_config=rendered_config or {},
        facility_dir=Path("."),
        simulated=[],
    )


def _written(tmp_path: Path, doc: dict[str, Any]) -> tuple[dict[str, Any], Any]:
    from osprey.facility.views.channel_finder import write_hierarchical

    (target,) = write_hierarchical(tmp_path / "channel_finder", _inputs(doc))
    return json.loads(target.read_bytes()), _load(target)


def _assert_every_channel_is_its_address(database: Any, levels: int) -> None:
    for name, entry in database.channel_map.items():
        assert entry["channel"] == name
        assert len(entry["path"]) == levels
        assert entry["path"]["leaf"] == name


def test_two_bare_addresses_sit_under_no_class_and_no_device(tmp_path: Path) -> None:
    document, database = _written(
        tmp_path, {"channels": [{"id": "LAB:TEMP:01"}, {"id": "LAB:TEMP:02"}]}
    )

    assert document["hierarchy"] == {
        "levels": [
            {"name": "class", "type": "tree"},
            {"name": "device", "type": "tree"},
            {"name": "leaf", "type": "tree"},
        ],
        "naming_pattern": "{class}{device}{leaf}",
    }
    assert document["tree"] == {
        "-": {
            "_channel_part": "",
            "_description": "no class",
            "-": {
                "_channel_part": "",
                "_description": "no device",
                "LAB:TEMP:01": {"_channel_part": "LAB:TEMP:01"},
                "LAB:TEMP:02": {"_channel_part": "LAB:TEMP:02"},
            },
        }
    }
    assert document["count"] == 2
    assert sorted(database.channel_map) == ["LAB:TEMP:01", "LAB:TEMP:02"]
    _assert_every_channel_is_its_address(database, 3)


#: A synthetic facility: a machine with sectors, a place-less device, a device
#: with no class, and a channel ``on`` a place.
SYNTHETIC: dict[str, Any] = {
    "places": [
        {"id": "M", "level": "machine", "description": "the machine"},
        {"id": "M/S1", "level": "sector", "description": "sector one"},
        {"id": "N", "level": "machine"},
    ],
    "devices": [
        {"id": "M/Q1", "class": "Quadrupole", "place": "M/S1"},
        {"id": "M/Q2", "class": "Quadrupole", "place": "M/S1", "description": "the second"},
        {"id": "FLOAT", "class": "Gauge"},
        {"id": "N/X", "place": "N"},
    ],
    "groups": [
        {
            "id": "M/QUAD",
            "description": "the quadrupoles",
            "members": ["M/Q1", "M/Q2"],
        },
        {"id": "M/ALL", "description": "everything", "members": ["M/Q1", "M/Q2", "FLOAT"]},
    ],
    "channels": [
        {
            "id": "M:Q1:CURRENT:SP",
            "on": {"device": "M/Q1"},
            "signal": "current_setpoint",
            "role": "setpoint",
            "description": "own",
        },
        {
            "id": "M:Q1:CURRENT:RB",
            "on": {"device": "M/Q1"},
            "signal": "current_readback",
            "role": "readback",
            "description": "q1 readback",
        },
        {"id": "M:Q2:STATUS:A", "on": {"device": "M/Q2"}, "signal": "status", "role": "readback"},
        {"id": "M:Q2:STATUS:B", "on": {"device": "M/Q2"}, "signal": "status", "role": "readback"},
        {
            "id": "M:Q2:CURRENT",
            "on": {"device": "M/Q2"},
            "signal": "current_readback",
            "role": "readback",
        },
        {
            "id": "M:Q2:CURRENT:SET",
            "on": {"device": "M/Q2"},
            "signal": "current_readback",
            "role": "setpoint",
        },
        {
            "id": "FLOAT:P",
            "on": {"device": "FLOAT"},
            "signal": "pressure",
            "description": "float pressure",
        },
        {"id": "M:TUNE", "on": {"place": "M"}, "description": "the tune"},
        {"id": "N:X:V", "on": {"device": "N/X"}, "signal": "voltage"},
    ],
}


def test_every_channel_of_a_synthetic_tree_sits_at_one_depth(tmp_path: Path) -> None:
    document, database = _written(tmp_path, SYNTHETIC)

    assert [level["name"] for level in document["hierarchy"]["levels"]] == [
        "machine",
        "sector",
        "class",
        "device",
        "leaf",
    ]
    assert sorted(database.channel_map) == sorted(c["id"] for c in SYNTHETIC["channels"])
    _assert_every_channel_is_its_address(database, 5)


def test_the_count_is_the_number_of_leaves_the_loader_reads(tmp_path: Path) -> None:
    document, database = _written(tmp_path, SYNTHETIC)

    assert document["count"] == len(database.channel_map) == len(SYNTHETIC["channels"])


def test_the_options_at_each_level_build_back_each_address(tmp_path: Path) -> None:
    document, database = _written(tmp_path, SYNTHETIC)
    levels = [level["name"] for level in document["hierarchy"]["levels"]]
    built: list[str] = []

    def descend(selections: dict[str, str]) -> None:
        level = levels[len(selections)]
        for option in database.get_options_at_level(level, selections):
            chosen = {**selections, level: option["name"]}
            if len(chosen) < len(levels):
                descend(chosen)
                continue
            (channel,) = database.build_channels_from_selections(chosen)
            assert database.validate_channel(channel)
            built.append(channel)

    descend({})
    assert sorted(built) == sorted(c["id"] for c in SYNTHETIC["channels"])
    assert database.build_channels_from_selections(
        {
            "machine": "M",
            "sector": "S1",
            "class": "Quadrupole",
            "device": "M/Q1",
            "leaf": "current_setpoint",
        }
    ) == ["M:Q1:CURRENT:SP"]


def test_a_placeless_device_sits_under_no_place_at_every_place_level(tmp_path: Path) -> None:
    document, database = _written(tmp_path, SYNTHETIC)

    no_machine = document["tree"]["-"]
    assert no_machine["_description"] == "no machine"
    assert no_machine["-"]["_description"] == "no sector"
    assert no_machine["-"]["Gauge"]["FLOAT"]["pressure"] == {
        "_channel_part": "FLOAT:P",
        "_description": "float pressure",
    }
    assert database.build_channels_from_selections(
        {"machine": "", "sector": "", "class": "", "device": "", "leaf": "FLOAT:P"}
    ) == ["FLOAT:P"]
    assert [option["name"] for option in database.get_options_at_level("machine", {})] == [
        "-",
        "M",
        "N",
    ]


def test_a_class_query_without_a_sector_names_the_sector(tmp_path: Path) -> None:
    _, database = _written(tmp_path, SYNTHETIC)

    with pytest.raises(ValueError, match="sector"):
        database.get_options_at_level("class", {"machine": "N"})
    assert [
        option["name"] for option in database.get_options_at_level("sector", {"machine": "N"})
    ] == ["-"]
    assert [
        option["name"]
        for option in database.get_options_at_level("class", {"machine": "N", "sector": "-"})
    ] == ["-"]


def test_a_deviceless_channel_on_a_place_sits_under_no_class_and_no_device(
    tmp_path: Path,
) -> None:
    document, _database = _written(tmp_path, SYNTHETIC)

    machine = document["tree"]["M"]
    assert machine["_description"] == "the machine"
    assert machine["-"]["_description"] == "no sector"
    assert machine["-"]["-"]["_description"] == "no class"
    assert machine["-"]["-"]["-"] == {
        "_channel_part": "",
        "_description": "no device",
        "M:TUNE": {"_channel_part": "M:TUNE", "_description": "the tune"},
    }


def test_a_device_with_no_class_sits_under_no_class(tmp_path: Path) -> None:
    document, _database = _written(tmp_path, SYNTHETIC)

    assert document["tree"]["N"]["-"]["-"]["N/X"]["voltage"] == {"_channel_part": "N:X:V"}


def _class_text(name: str) -> str:
    from osprey_facility.validate import vocabulary

    (row,) = [row for row in vocabulary()["classes"] if row["name"] == name]
    return str(row["description"])


def test_the_levels_are_described_by_their_records(tmp_path: Path) -> None:
    document, _database = _written(tmp_path, SYNTHETIC)

    sector = document["tree"]["M"]["S1"]
    assert sector["_description"] == "sector one"
    assert sector["Quadrupole"]["_description"] == _class_text("Quadrupole")
    assert "_description" not in sector["Quadrupole"]["M/Q1"]
    assert sector["Quadrupole"]["M/Q2"]["_description"] == "the second"
    gauge = document["tree"]["-"]["-"]["Gauge"]
    assert gauge["_description"] == _class_text("Gauge")


def test_a_leaf_is_keyed_by_signal_then_signal_and_role_then_address(tmp_path: Path) -> None:
    document, _database = _written(tmp_path, SYNTHETIC)

    q2 = document["tree"]["M"]["S1"]["Quadrupole"]["M/Q2"]
    assert sorted(key for key in q2 if not key.startswith("_")) == [
        "M:Q2:STATUS:A",
        "M:Q2:STATUS:B",
        "current_readback:readback",
        "current_readback:setpoint",
    ]
    q1 = document["tree"]["M"]["S1"]["Quadrupole"]["M/Q1"]
    assert sorted(key for key in q1 if not key.startswith("_")) == [
        "current_readback",
        "current_setpoint",
    ]


def test_a_leaf_takes_its_channel_s_description(tmp_path: Path) -> None:
    document, _database = _written(tmp_path, SYNTHETIC)

    q1 = document["tree"]["M"]["S1"]["Quadrupole"]["M/Q1"]
    assert q1["current_setpoint"]["_description"] == "own"
    assert q1["current_readback"]["_description"] == "q1 readback"
    q2 = document["tree"]["M"]["S1"]["Quadrupole"]["M/Q2"]
    assert "_description" not in q2["current_readback:readback"]
    assert "_description" not in q2["M:Q2:STATUS:A"]


def test_two_level_words_at_one_depth_stop_with_view_unsupported() -> None:
    from osprey.facility.views.channel_finder import hierarchical_document
    from osprey_facility.errors import FacilityBuildError

    with pytest.raises(FacilityBuildError) as caught:
        hierarchical_document(
            FacilityRecords(
                {
                    "places": [{"id": "A", "level": "machine"}, {"id": "B", "level": "line"}],
                    "devices": [{"id": "DA", "place": "A"}, {"id": "DB", "place": "B"}],
                    "channels": [
                        {"id": "A:DA", "on": {"device": "DA"}},
                        {"id": "B:DB", "on": {"device": "DB"}},
                    ],
                }
            )
        )

    assert caught.value.kind == "view-unsupported"
    assert caught.value.format_message().startswith("facility: view-unsupported: place A — ")
    assert "`line` and `machine` both first appear at depth 0" in caught.value.detail
    assert "in the trees `A` and `B`" in caught.value.detail
    assert "one level word per depth" in caught.value.remedy
    assert "another channel_finder_mode" in caught.value.remedy


def test_level_words_of_places_holding_no_channel_are_not_counted(tmp_path: Path) -> None:
    from osprey.facility.views.channel_finder import channel_places, hierarchy_levels

    doc = {
        "places": [
            {"id": "A", "level": "machine"},
            {"id": "A/S1", "level": "sector"},
            {"id": "B", "level": "line"},
            {"id": "C", "level": "device"},
        ],
        "devices": [{"id": "DA", "class": "Gauge", "place": "A/S1"}],
        "channels": [
            {"id": "A:DA", "on": {"device": "DA"}},
            {"id": "B:P", "on": {"place": "A"}},
        ],
    }

    document, database = _written(tmp_path, doc)

    levels = [level["name"] for level in document["hierarchy"]["levels"]]
    assert levels == ["machine", "sector", "class", "device", "leaf"]
    records = FacilityRecords(doc)
    assert [place["id"] for place in channel_places(records)] == ["A", "A/S1"]
    assert hierarchy_levels(records) == ["machine", "sector"]
    _assert_every_channel_is_its_address(database, len(levels))


def test_a_level_word_that_is_a_tail_level_stops_with_view_unsupported() -> None:
    from osprey.facility.views.channel_finder import hierarchical_document
    from osprey_facility.errors import FacilityBuildError

    with pytest.raises(FacilityBuildError) as caught:
        hierarchical_document(
            FacilityRecords(
                {
                    "places": [{"id": "A", "level": "device"}],
                    "channels": [{"id": "A:P", "on": {"place": "A"}}],
                }
            )
        )

    stop = caught.value
    assert (stop.kind, stop.record_kind, stop.record_id) == ("view-unsupported", "place", "A")
    assert stop.detail == "level `device` cannot name a hierarchical level"
    assert stop.remedy == (
        "use a level word of letters, digits and `_` other than class, device, leaf, "
        "or select another channel_finder_mode"
    )


def test_a_place_without_a_level_word_is_no_node(tmp_path: Path) -> None:
    document, database = _written(
        tmp_path,
        {
            "places": [{"id": "M", "level": "machine"}, {"id": "M/X"}],
            "devices": [{"id": "D", "class": "Gauge", "place": "M/X"}],
            "channels": [{"id": "M:X:D:P", "on": {"device": "D"}}],
        },
    )

    assert sorted(document["tree"]["M"]["Gauge"]["D"]) == ["M:X:D:P", "_channel_part"]
    _assert_every_channel_is_its_address(database, 4)


def test_zero_channels_write_an_empty_tree(tmp_path: Path) -> None:
    from osprey.facility.views.channel_finder import write_hierarchical

    (target,) = write_hierarchical(tmp_path, _inputs({"channels": []}))

    document = json.loads(target.read_bytes())
    assert document["tree"] == {}
    assert document["count"] == 0


@pytest.mark.parametrize(
    ("doc", "record"),
    [
        (
            {
                "places": [{"id": "_M", "level": "machine"}],
                "devices": [{"id": "D", "class": "Gauge", "place": "_M"}],
                "channels": [{"id": "A", "on": {"device": "D"}}],
            },
            "place _M — its tree key `_M`",
        ),
        (
            {
                "devices": [{"id": "_D", "class": "Gauge"}],
                "channels": [{"id": "A", "on": {"device": "_D"}}],
            },
            "device _D — its tree key `_D`",
        ),
        (
            {
                "devices": [{"id": "D", "class": "Gauge"}],
                "channels": [{"id": "A", "on": {"device": "D"}, "signal": "_raw"}],
            },
            "channel A — its tree key `_raw`",
        ),
        (
            {"channels": [{"id": "_A"}]},
            "channel _A — its tree key `_A`",
        ),
    ],
    ids=["place", "device", "signal", "address"],
)
def test_a_tree_key_beginning_with_an_underscore_stops_with_view_unsupported(
    doc: dict[str, Any], record: str
) -> None:
    from osprey.facility.views.channel_finder import hierarchical_document
    from osprey_facility.errors import FacilityBuildError

    with pytest.raises(FacilityBuildError) as caught:
        hierarchical_document(FacilityRecords(doc))

    assert caught.value.kind == "view-unsupported"
    message = caught.value.format_message()
    assert message.startswith(f"facility: view-unsupported: {record} begins with `_`")
    assert "a key beginning with `_` is a meta key of the hierarchical index" in message


def _shared_leaf_key(device: str | None) -> dict[str, Any]:
    """Three channels whose second-pass leaf keys meet: one address is another's signal."""
    on = {"device": device} if device else {"place": "M"}
    return {
        "places": [{"id": "M"}],
        "devices": [{"id": device}] if device else [],
        "channels": [
            {"id": "current_setpoint", "on": on, "signal": "current_readback"},
            {"id": "current_readback", "on": on},
            {"id": "M:X", "on": on, "signal": "current_setpoint"},
        ],
    }


@pytest.mark.parametrize(
    ("device", "line"),
    [
        (
            "M/Q1",
            "facility: view-unsupported: device M/Q1 — its channels `M:X` and "
            "`current_setpoint` take the one leaf key `current_setpoint` of the hierarchical "
            "index; ",
        ),
        (
            None,
            "facility: view-unsupported: channel current_setpoint — it and channel `M:X` take "
            "the one leaf key `current_setpoint` under no device of the hierarchical index; ",
        ),
    ],
    ids=["device", "no-device"],
)
def test_two_channels_on_one_leaf_key_stop_with_view_unsupported(
    device: str | None, line: str
) -> None:
    from osprey.facility.views.channel_finder import hierarchical_document
    from osprey_facility.errors import FacilityBuildError

    with pytest.raises(FacilityBuildError) as caught:
        hierarchical_document(FacilityRecords(_shared_leaf_key(device)))

    assert caught.value.format_message() == (
        f"{line}fix: give one of them a signal or address that differs, "
        "or select another channel_finder_mode"
    )


# --- the predicate and the registry ------------------------------------------------


@pytest.mark.parametrize(
    ("rendered_config", "selected"),
    [
        ({"channel_finder": {"pipeline_mode": "hierarchical"}}, True),
        ({"channel_finder": {"pipeline_mode": "in_context"}}, False),
        ({"channel_finder": None}, False),
        ({}, False),
    ],
)
def test_the_view_is_written_when_hierarchical_is_selected(
    rendered_config: dict[str, Any], selected: bool
) -> None:
    from osprey.facility.views.channel_finder import hierarchical_selected

    assert hierarchical_selected(_inputs({"channels": []}, rendered_config)) is selected


def test_the_view_is_registered_under_channel_finder() -> None:
    from osprey.facility.views import VIEWS

    (view,) = [view for view in VIEWS if view.name == "hierarchical"]
    assert (view.path, view.selected_by) == ("channel_finder", "channel_finder.pipeline_mode")
    assert view.written_when(_inputs({"channels": []}, {})) == (
        False,
        "channel_finder.pipeline_mode",
    )


def test_a_render_that_selects_another_index_names_none(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from osprey.facility import views
    from osprey.facility.views.outputs import render_facility_outputs
    from osprey_facility.render import FACILITY_FILE

    (view,) = [view for view in views.VIEWS if view.name == "hierarchical"]
    monkeypatch.setattr(views, "VIEWS", (view,))

    written = render_facility_outputs(
        tmp_path,
        {"schema": FACILITY_V7, "channels": []},
        {"channel_finder": {"pipeline_mode": "graph"}},
        tmp_path,
    )

    assert written == [tmp_path / FACILITY_FILE]
    assert capsys.readouterr() == ("", "")


def test_the_writer_writes_the_index_with_its_header(tmp_path: Path) -> None:
    from osprey.facility.views.channel_finder import (
        CHANNEL_FINDER_SCHEMA,
        HIERARCHICAL_FILE,
        write_hierarchical,
    )

    root = tmp_path / "data" / "channel_finder"
    written = write_hierarchical(root, _inputs({"channels": [{"id": "A:RB"}]}))

    assert written == [root / HIERARCHICAL_FILE]
    raw = written[0].read_bytes()
    assert raw.endswith(b"}\n")
    assert json.loads(raw)["schema"] == CHANNEL_FINDER_SCHEMA


# --- the demo ----------------------------------------------------------------------


def _group(doc: dict[str, Any], group_id: str) -> dict[str, Any]:
    (group,) = [group for group in doc["groups"] if group["id"] == group_id]
    return group


def _leaf_of(document: dict[str, Any], address: str) -> dict[str, Any]:
    found: list[dict[str, Any]] = []

    def walk(node: dict[str, Any]) -> None:
        for key, child in node.items():
            if key.startswith("_"):
                continue
            if child.get("_channel_part") == address:
                found.append(child)
            else:
                walk(child)

    walk(document["tree"])
    (leaf,) = found
    return leaf


@pytest.mark.slow
def test_the_demo_index_holds_every_channel_at_one_depth(
    built_demo: BuiltProject, tmp_path: Path
) -> None:
    facility = built_demo.facility
    document, database = _written(tmp_path, facility)
    levels = [level["name"] for level in document["hierarchy"]["levels"]]

    assert levels == ["system", "sector", "class", "device", "leaf"]
    assert document["count"] == len(facility["channels"])
    assert sorted(database.channel_map) == sorted(c["id"] for c in facility["channels"])
    _assert_every_channel_is_its_address(database, len(levels))
    assert [
        option["name"] for option in database.get_options_at_level("sector", {"system": "BR"})
    ] == ["-"]
    with pytest.raises(ValueError, match="sector"):
        database.get_options_at_level("class", {"system": "BR"})
    br_classes = [
        option["name"]
        for option in database.get_options_at_level("class", {"system": "BR", "sector": "-"})
    ]
    assert br_classes
    assert "-" not in br_classes


@pytest.mark.slow
def test_a_demo_leaf_takes_its_channel_s_description(
    built_demo: BuiltProject, tmp_path: Path
) -> None:
    from tests.facility.test_cf_view_parity import golden_leaf_sentences

    facility = built_demo.facility
    document, _database = _written(tmp_path, facility)
    channels = {channel["id"]: channel for channel in facility["channels"]}
    sentences = golden_leaf_sentences()

    def setpoint(group_id: str) -> str:
        member = _group(facility, group_id)["members"][0]
        (address,) = [
            channel["id"]
            for channel in facility["channels"]
            if (channel.get("on") or {}).get("device") == member
            and channel["id"].endswith(":CURRENT:SP")
        ]
        return address

    for group_id in ("SR/SF", "BTS/HCM"):
        address = setpoint(group_id)
        description = _leaf_of(document, address)["_description"]
        assert description == channels[address]["description"], group_id
        assert sentences[address][1] in description, group_id


@pytest.mark.slow
def test_a_hierarchical_build_writes_the_index(built_demo: BuiltProject, tmp_path: Path) -> None:
    """The shared build's deployment rendered selecting hierarchical: that index, no other."""
    from osprey.facility.views.channel_finder import (
        CHANNEL_FINDER_SCHEMA,
        HIERARCHICAL_FILE,
        IN_CONTEXT_FILE,
        MIDDLE_LAYER_FILE,
    )
    from tests.facility._built_render import render_built

    written = render_built(built_demo, tmp_path / "render", "hierarchical")

    indexes = tmp_path / "render" / "data" / "channel_finder"
    assert indexes / HIERARCHICAL_FILE in written
    assert json.loads((indexes / HIERARCHICAL_FILE).read_bytes())["schema"] == CHANNEL_FINDER_SCHEMA
    assert not {indexes / IN_CONTEXT_FILE, indexes / MIDDLE_LAYER_FILE} & set(written)


@pytest.mark.parametrize(
    ("stated_in", "sources"),
    [
        ("provenance/fixes.yaml", ("provenance/fixes.yaml",)),
        ("records/channels.yaml", ("records/channels.yaml",)),
    ],
)
def test_a_view_stop_names_the_file_that_states_its_record(
    tmp_path: Path, stated_in: str, sources: tuple[str, ...]
) -> None:
    from osprey.facility.views.channel_finder import hierarchical_document
    from osprey_facility.build import build_facility
    from osprey_facility.combine import FIXES_HEADER
    from osprey_facility.errors import FacilityBuildError
    from tests.facility._synthetic_trees import plain_tree, write_tree

    tree = plain_tree()
    channel = {"id": "_LAB:TEMP"}
    if stated_in == "provenance/fixes.yaml":
        fix = {"op": "add", "kind": "channel", "id": channel["id"], "record": {}, "why": "A lab."}
        tree["provenance/fixes.yaml"] = {"schema": FIXES_HEADER, "fixes": [fix]}
    else:
        tree["records/channels.yaml"].append(channel)
    document = build_facility(
        write_tree(tmp_path / "facility", tree), project_name="demo", extra_checks=FRAMEWORK_CHECKS
    )

    with pytest.raises(FacilityBuildError) as caught:
        hierarchical_document(FacilityRecords(document))

    assert (caught.value.kind, caught.value.record_id) == ("view-unsupported", "_LAB:TEMP")
    assert caught.value.sources == sources


# --- level words per channel-holding tree (Appendix A) -------------------------------


def _appendix_a_with_channels(tmp_path: Path, *devices: str) -> dict[str, Any]:
    """The Appendix A facility, built, with one channel on each of ``devices``."""
    from tests.facility._appendix_a import appendix_a_tree, build_appendix_a

    tree = appendix_a_tree()
    tree["records/channels.yaml"] = [
        {"id": f"{device.replace('/', ':')}:CH", "on": {"device": device}} for device in devices
    ]
    return build_appendix_a(tmp_path / "facility", tree=tree)


def test_a_rack_tree_holding_no_channel_leaves_the_hierarchy(tmp_path: Path) -> None:
    facility = _appendix_a_with_channels(tmp_path, "SR/QF05", "SR/BPM13")
    places = {place["id"]: place for place in facility["places"]}
    assert places["HALL"]["level"] == "building"

    document, database = _written(tmp_path, facility)

    levels = [level["name"] for level in document["hierarchy"]["levels"]]
    assert levels == ["system", "sector", "class", "device", "leaf"]
    assert sorted(document["tree"]) == ["SR"]
    _assert_every_channel_is_its_address(database, len(levels))


def test_a_channelled_device_projected_into_a_rack_stops_with_the_trees_and_words(
    tmp_path: Path,
) -> None:
    from osprey.facility.views.channel_finder import hierarchical_document
    from osprey_facility.errors import FacilityBuildError

    facility = _appendix_a_with_channels(tmp_path, "SR/QF05", "SR/BPM13-EL")
    (chassis,) = [device for device in facility["devices"] if device["id"] == "SR/BPM13-EL"]
    assert chassis["place"] == "HALL/ROW3/RK08"

    with pytest.raises(FacilityBuildError) as caught:
        hierarchical_document(FacilityRecords(facility))

    assert caught.value.kind == "view-unsupported"
    assert caught.value.format_message().startswith("facility: view-unsupported: place SR — ")
    assert caught.value.detail == (
        "levels `building` and `system` both first appear at depth 0 "
        "among the places that hold channels, in the trees `HALL` and `SR`"
    )
    assert caught.value.remedy == (
        "use one level word per depth across the places of the trees `HALL` and `SR` "
        "that hold channels, keep channels out of one of them, "
        "or select another channel_finder_mode"
    )
