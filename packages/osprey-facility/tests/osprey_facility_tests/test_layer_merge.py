"""Stage S1 (per-file load) and stage S2's layer merge on synthetic trees."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

from osprey_facility.combine import CombineResult, combine
from osprey_facility.errors import FacilityBuildError
from osprey_facility.provenance import add_defaults, build_provenance, set_place_from
from osprey_facility.sources import load_sources


def _write(root: Path, files: dict[str, Any]) -> Path:
    for rel, data in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        text = data if isinstance(data, str) else yaml.safe_dump(data, sort_keys=False)
        path.write_text(text, encoding="utf-8")
    return root


def _load_errors(tmp_path: Path, files: dict[str, Any]) -> list[FacilityBuildError]:
    return load_sources(_write(tmp_path, files)).errors


def _build(tmp_path: Path, files: dict[str, Any]) -> CombineResult:
    loaded = load_sources(_write(tmp_path, files))
    assert [e.format_message() for e in loaded.errors] == []
    return combine(loaded.sources)


def _one(errors: list[FacilityBuildError]) -> FacilityBuildError:
    assert len(errors) == 1, [e.format_message() for e in errors]
    return errors[0]


def _record(result: CombineResult, plural: str, rid: str) -> dict[str, Any]:
    key = "name" if plural == "models" else "id"
    (record,) = [r for r in result.document[plural] if r[key] == rid]
    return record


class TestSourcesLoad:
    def test_missing_directory_is_no_sources(self, tmp_path: Path) -> None:
        loaded = load_sources(tmp_path / "absent")
        assert loaded.errors == []
        assert loaded.sources.records == []

    def test_on_key_is_not_read_as_a_boolean(self, tmp_path: Path) -> None:
        text = "- id: SR:BPM1:X\n  on: {device: BPM1}\n"
        loaded = load_sources(_write(tmp_path, {"records/channels.yaml": text}))
        assert loaded.errors == []
        (record,) = loaded.sources.records
        assert record.fields == {"on": {"device": "BPM1"}}
        assert (record.kind, record.layer, record.file) == (
            "channel",
            "authored",
            "records/channels.yaml",
        )

    def test_imported_directory_is_its_own_layer(self, tmp_path: Path) -> None:
        loaded = load_sources(
            _write(tmp_path, {"imported/mml/devices.yaml": [{"id": "Q1", "class": "Quad"}]})
        )
        (record,) = loaded.sources.records
        assert (record.layer, record.file) == ("mml", "imported/mml/devices.yaml")

    def test_wiring_id_is_model_node_and_quantity(self, tmp_path: Path) -> None:
        record = {"inputs": [{"address": "A/B/C"}], "element": "Q"}
        models = [{"name": "lattice", "engine": "pyat", "wiring": [record]}]
        loaded = load_sources(_write(tmp_path, {"simulation/models.yaml": models}))
        assert [(r.kind, r.id) for r in loaded.sources.records] == [
            ("model", "lattice"),
            ("wiring", "lattice/A/B/C/Q"),
        ]

    def test_parse_failure_is_source_invalid(self, tmp_path: Path) -> None:
        err = _one(_load_errors(tmp_path, {"records/devices.yaml": "- id: [unclosed\n"}))
        assert err.kind == "source-invalid"
        assert err.record_kind == "path"
        assert err.sources == ("records/devices.yaml",)

    @pytest.mark.parametrize(
        ("file", "rows", "named", "detail"),
        [
            pytest.param(
                "records/devices.yaml",
                [{"id": "Q1", "colour": "red"}],
                ("source-invalid", "device", "Q1"),
                "unknown key `colour`",
                id="unknown_key_is_source_invalid",
            ),
            pytest.param(
                "imported/csv/channels.yaml",
                [{"id": "SR:X", "on": {"device": "Q1", "place": "SR"}}],
                ("source-invalid", "channel", "SR:X"),
                "both a device and a place",
                id="on_naming_both_kinds_is_source_invalid",
            ),
            pytest.param(
                "imported/mml/devices.yaml",
                [{"id": "Q1"}, {"id": "Q1", "class": "Quad"}],
                ("layer-duplicate", "device", "Q1"),
                "layer mml",
                id="id_twice_in_one_layer_is_layer_duplicate",
            ),
        ],
    )
    def test_a_refused_row_is_named(self, tmp_path: Path, file, rows, named, detail) -> None:
        err = _one(_load_errors(tmp_path, {file: rows}))
        assert (err.kind, err.record_kind, err.record_id) == named
        assert detail in err.detail

    @pytest.mark.parametrize("slot", ["ordinalInPlace", "ordinalInModel", "groups"])
    def test_computed_device_slot_is_source_invalid(self, tmp_path: Path, slot: str) -> None:
        rows = [{"id": "Q1", slot: 1}]
        err = _one(_load_errors(tmp_path, {"imported/mml/devices.yaml": rows}))
        assert (err.kind, err.record_id) == ("source-invalid", "Q1")
        assert f"`{slot}` is computed by the build" in err.detail

    @pytest.mark.parametrize("slot", ["direction", "unit", "default", "value_range"])
    def test_computed_wiring_slot_is_source_invalid(self, tmp_path: Path, slot: str) -> None:
        entry: dict[str, Any] = {"address": "SR:Q1"}
        record: dict[str, Any] = {"inputs": [entry], "element": "Q"}
        (entry if slot in ("unit", "default") else record)[slot] = 1
        models = [{"name": "lattice", "wiring": [record]}]
        err = _one(_load_errors(tmp_path, {"simulation/models.yaml": models}))
        assert (err.kind, err.record_kind, err.record_id) == (
            "source-invalid",
            "wiring",
            "lattice/SR:Q1/Q",
        )

    def test_model_name_outside_pn_local_is_source_invalid(self, tmp_path: Path) -> None:
        err = _one(
            _load_errors(tmp_path, {"simulation/models.yaml": [{"name": "storage-lattice"}]})
        )
        assert (err.kind, err.record_kind, err.record_id) == (
            "source-invalid",
            "model",
            "storage-lattice",
        )

    def test_model_names_equal_but_for_case_are_source_invalid(self, tmp_path: Path) -> None:
        err = _one(
            _load_errors(
                tmp_path,
                {
                    "simulation/models.yaml": [{"name": "Lattice"}],
                    "imported/mml/models.yaml": [{"name": "lattice"}],
                },
            )
        )
        assert err.kind == "source-invalid"
        assert "Lattice, lattice" in err.detail
        assert err.sources == ("simulation/models.yaml", "imported/mml/models.yaml")

    def test_identity_code_outside_pn_local_is_source_invalid(self, tmp_path: Path) -> None:
        err = _one(_load_errors(tmp_path, {"identity.yaml": {"code": "bad-code"}}))
        assert (err.kind, err.record_id) == ("source-invalid", "identity.yaml.code")

    def test_reserved_layer_directory_names_the_directory(self, tmp_path: Path) -> None:
        rows = [{"id": "Q1"}]
        err = _one(_load_errors(tmp_path, {"imported/authored/devices.yaml": rows}))
        assert (err.kind, err.record_id) == ("source-invalid", "imported/authored")
        assert err.sources == ("imported/authored",)

    def test_unknown_file_under_a_layer_is_not_a_layer_file(self, tmp_path: Path) -> None:
        err = _one(_load_errors(tmp_path, {"imported/mml/extra.yaml": [{"id": "Q1"}]}))
        assert (err.kind, err.record_id) == ("source-invalid", "imported/mml/extra.yaml")
        assert "is not a layer file" in err.detail

    def test_a_layer_keeps_its_own_decisions_file(self, tmp_path: Path) -> None:
        errors = _load_errors(
            tmp_path,
            {
                "imported/mml/mapping.yaml": {"models": {}},
                "imported/mml/devices.yaml": [{"id": "Q1"}],
            },
        )
        assert [e.format_message() for e in errors] == []

    @pytest.mark.parametrize(
        "files",
        [
            pytest.param(
                {
                    "records/devices.yaml": [{"id": "Q1"}],
                    "imported/mml/devices.yaml": [{"id": "Q1"}],
                },
                id="same-id-in-two-layers",
            ),
            pytest.param(
                {"records/places.yaml": [{"id": "A/B"}], "records/devices.yaml": [{"id": "A/B"}]},
                id="ids-repeat-across-kinds",
            ),
        ],
    )
    def test_a_repeated_id_is_not_a_duplicate(self, tmp_path: Path, files) -> None:
        errors = _load_errors(tmp_path, files)
        assert errors == []

    def test_every_stop_is_collected(self, tmp_path: Path) -> None:
        errors = _load_errors(
            tmp_path,
            {
                "records/devices.yaml": [{"id": "Q1", "ordinalInPlace": 1}],
                "records/channels.yaml": [{"id": "X", "bogus": 1}],
            },
        )
        assert [e.record_id for e in errors] == ["X", "Q1"]


class TestLayerMerge:
    def test_fields_are_collected_per_layer(self, tmp_path: Path) -> None:
        result = _build(
            tmp_path,
            {
                "records/channels.yaml": [{"id": "SR:X", "description": "Horizontal position"}],
                "imported/mml/channels.yaml": [{"id": "SR:X", "unit": "mm"}],
            },
        )
        assert result.errors == []
        channel = _record(result, "channels", "SR:X")
        assert channel["description"] == "Horizontal position"
        assert channel["unit"] == "mm"
        assert channel["provenance"]["sources"] == [
            {"layer": "authored", "file": "records/channels.yaml", "fields": ["description"]},
            {"layer": "mml", "file": "imported/mml/channels.yaml", "fields": ["unit"]},
        ]

    def test_equal_values_do_not_conflict(self, tmp_path: Path) -> None:
        result = _build(
            tmp_path,
            {
                "records/channels.yaml": [{"id": "SR:X", "unit": "mm"}],
                "imported/mml/channels.yaml": [{"id": "SR:X", "unit": "mm"}],
            },
        )
        assert result.errors == []

    def test_unequal_values_are_layer_conflict(self, tmp_path: Path) -> None:
        result = _build(
            tmp_path,
            {
                "records/channels.yaml": [{"id": "SR:X", "unit": "mm"}],
                "imported/mml/channels.yaml": [{"id": "SR:X", "unit": "m"}],
            },
        )
        err = _one(result.errors)
        assert (err.kind, err.record_kind, err.record_id) == ("layer-conflict", "channel", "SR:X")
        assert err.detail == "`unit` differs: authored=mm; mml=m"
        assert err.sources == ("imported/mml/channels.yaml", "records/channels.yaml")

    @pytest.mark.parametrize(
        ("name", "authored", "imported"),
        [
            pytest.param(
                "devices",
                {"id": "Q1", "properties": {"on": True}},
                {"id": "Q1", "properties": {"on": 1}},
                id="a_boolean_never_equals_a_number",
            ),
            pytest.param(
                "channels",
                {"id": "SR:X", "value_type": "enum", "options": ["b", "a"]},
                {"id": "SR:X", "value_type": "enum", "options": ["a", "b"]},
                id="ordered_lists_compare_in_source_order",
            ),
        ],
    )
    def test_values_that_only_look_equal_are_layer_conflict(
        self, tmp_path: Path, name, authored, imported
    ) -> None:
        result = _build(
            tmp_path,
            {f"records/{name}.yaml": [authored], f"imported/mml/{name}.yaml": [imported]},
        )
        assert _one(result.errors).kind == "layer-conflict"

    def test_map_slot_compares_whole(self, tmp_path: Path) -> None:
        result = _build(
            tmp_path,
            {
                "simulation/models.yaml": [
                    {"name": "lattice", "settings": {"pyat": {"twiss_in": [1, 2]}}}
                ],
                "imported/mml/models.yaml": [
                    {"name": "lattice", "settings": {"pyat": {"solve": "closed"}}}
                ],
            },
        )
        err = _one(result.errors)
        assert (err.kind, err.record_kind, err.record_id) == ("layer-conflict", "model", "lattice")
        assert err.detail.startswith("`settings` differs:")

    def test_a_seed_is_joined_per_key(self, tmp_path: Path) -> None:
        result = _build(
            tmp_path,
            {
                "simulation/behaviours.yaml": {"SR:X": {"start": 1.5, "noise": {"absolute": 0.1}}},
                "imported/pairs/channels.yaml": [{"id": "SR:X", "simulation": {"follows": "none"}}],
            },
        )
        assert result.errors == []
        channel = _record(result, "channels", "SR:X")
        assert channel["simulation"] == {
            "start": 1.5,
            "noise": {"absolute": 0.1},
            "follows": "none",
        }

    def test_one_seed_key_two_layers_state_differently_is_layer_conflict(
        self, tmp_path: Path
    ) -> None:
        result = _build(
            tmp_path,
            {
                "simulation/behaviours.yaml": {"SR:X": {"start": 1.5, "follows": "none"}},
                "imported/pairs/channels.yaml": [{"id": "SR:X", "simulation": {"follows": "SR:S"}}],
            },
        )
        err = _one(result.errors)
        assert (err.kind, err.record_kind, err.record_id) == ("layer-conflict", "channel", "SR:X")
        assert err.detail == "`simulation.follows` differs: authored=none; pairs=SR:S"

    def test_one_seed_key_two_layers_state_alike_is_no_conflict(self, tmp_path: Path) -> None:
        result = _build(
            tmp_path,
            {
                "simulation/behaviours.yaml": {"SR:X": {"start": 1.5, "noise": {"absolute": 0.1}}},
                "imported/pairs/channels.yaml": [
                    {"id": "SR:X", "simulation": {"start": 1.5, "follows": "none"}}
                ],
            },
        )
        assert result.errors == []
        assert _record(result, "channels", "SR:X")["simulation"] == {
            "start": 1.5,
            "noise": {"absolute": 0.1},
            "follows": "none",
        }

    def test_differing_on_is_layer_conflict(self, tmp_path: Path) -> None:
        result = _build(
            tmp_path,
            {
                "records/channels.yaml": [{"id": "SR:X", "on": {"device": "BPM1"}}],
                "imported/csv/channels.yaml": [{"id": "SR:X", "on": {"place": "SR/S01"}}],
            },
        )
        err = _one(result.errors)
        assert err.kind == "layer-conflict"
        assert err.detail.startswith("`on` differs:")

    def test_role_less_list_and_mml_import_build(self, tmp_path: Path) -> None:
        result = _build(
            tmp_path,
            {
                "imported/csv/channels.yaml": [{"id": "SR:Q1:SP", "on": {"device": "Q1"}}],
                "imported/mml/channels.yaml": [{"id": "SR:Q1:SP", "role": "setpoint"}],
            },
        )
        assert result.errors == []
        channel = _record(result, "channels", "SR:Q1:SP")
        assert channel["role"] == "setpoint"
        assert channel["pair"] == "SR:Q1:SP"
        assert "role" not in channel["provenance"]["defaults"]
        assert "pair" in channel["provenance"]["defaults"]

    def test_role_less_address_in_two_lists_takes_the_default(self, tmp_path: Path) -> None:
        result = _build(
            tmp_path,
            {
                "imported/csv/channels.yaml": [{"id": "SR:X", "unit": "mm"}],
                "imported/mml/channels.yaml": [{"id": "SR:X", "role": "readback"}],
                "records/channels.yaml": [{"id": "SR:Y"}],
            },
        )
        assert result.errors == []
        assert "role" not in _record(result, "channels", "SR:X")["provenance"]["defaults"]
        other = _record(result, "channels", "SR:Y")
        assert other["role"] == "readback"
        assert other["value_type"] == "float"
        assert "on" not in other
        assert other["provenance"]["defaults"] == ["on", "role", "value_type"]

    def test_slice_weight_default_is_filled_before_comparison(self, tmp_path: Path) -> None:
        result = _build(
            tmp_path,
            {
                "simulation/models.yaml": [
                    {
                        "name": "lattice",
                        "wiring": [
                            {"reads": [{"address": "SR:Q1"}], "slices": [{"element": "Q1"}]}
                        ],
                    }
                ],
                "imported/mml/models.yaml": [
                    {
                        "name": "lattice",
                        "wiring": [
                            {
                                "reads": [{"address": "SR:Q1"}],
                                "slices": [{"element": "Q1", "weight": 1}],
                            }
                        ],
                    }
                ],
            },
        )
        assert result.errors == []
        (wiring,) = _record(result, "models", "lattice")["wiring"]
        assert wiring["slices"] == [{"element": "Q1", "weight": 1}]

    def test_slices_keep_source_order(self, tmp_path: Path) -> None:
        slices = [{"element": "B", "weight": 2}, {"element": "A"}]
        result = _build(
            tmp_path,
            {
                "records/channels.yaml": [{"id": "SR:Q:SP", "on": {"device": "Q"}}],
                "simulation/models.yaml": [
                    {
                        "name": "lattice",
                        "wiring": [{"inputs": [{"address": "SR:Q:SP"}], "slices": slices}],
                    }
                ],
            },
        )
        assert result.errors == []
        (wiring,) = _record(result, "models", "lattice")["wiring"]
        assert wiring["slices"] == [
            {"element": "B", "weight": 2, "device": "Q"},
            {"element": "A", "weight": 1, "device": "Q"},
        ]
        assert wiring["provenance"]["defaults"] == ["on", "slices.device", "slices.weight"]

    @pytest.mark.parametrize(
        ("field", "authored", "imported", "merged"),
        [
            pytest.param("tags", ["orbit", "bpm"], ["bpm", "orbit"], ["bpm", "orbit"], id="tags"),
            pytest.param("names", ["b", "a"], ["a", "b"], ["a", "b"], id="names"),
        ],
    )
    def test_set_valued_lists_compare_sorted(
        self, tmp_path: Path, field, authored, imported, merged
    ) -> None:
        result = _build(
            tmp_path,
            {
                "records/channels.yaml": [{"id": "SR:X", field: authored}],
                "imported/mml/channels.yaml": [{"id": "SR:X", field: imported}],
            },
        )
        assert result.errors == []
        assert _record(result, "channels", "SR:X")[field] == merged

    def test_bool_options_default(self, tmp_path: Path) -> None:
        result = _build(
            tmp_path, {"records/channels.yaml": [{"id": "SR:ON", "value_type": "bool"}]}
        )
        channel = _record(result, "channels", "SR:ON")
        assert channel["options"] == ["FALSE", "TRUE"]
        assert "options" in channel["provenance"]["defaults"]

    def test_seed_merges_as_the_channel_simulation(self, tmp_path: Path) -> None:
        result = _build(
            tmp_path,
            {
                "imported/mml/channels.yaml": [{"id": "SR:X"}],
                "simulation/behaviours.yaml": {"SR:X": {"start": 0.5}},
            },
        )
        channel = _record(result, "channels", "SR:X")
        assert channel["simulation"] == {"start": 0.5}
        assert {
            "layer": "authored",
            "file": "simulation/behaviours.yaml",
            "fields": ["simulation"],
        } in channel["provenance"]["sources"]

    def test_emission_order(self, tmp_path: Path) -> None:
        result = _build(
            tmp_path,
            {
                "records/devices.yaml": [{"id": "Q2"}, {"id": "Q1"}],
                "simulation/models.yaml": [
                    {"name": "texture"},
                    {
                        "name": "lattice",
                        "wiring": [
                            {"reads": [{"address": "Z"}], "element": "Z1"},
                            {"reads": [{"address": "A"}], "element": "A1"},
                        ],
                    },
                    {"name": "booster"},
                ],
                "vocabulary/classes.yaml": [{"class": "Quad"}, {"class": "BPM"}],
            },
        )
        document = result.document
        assert [d["id"] for d in document["devices"]] == ["Q1", "Q2"]
        assert [m["name"] for m in document["models"]] == ["booster", "lattice", "texture"]
        lattice = _record(result, "models", "lattice")
        assert [w["id"] for w in lattice["wiring"]] == ["lattice/A/A1", "lattice/Z/Z1"]
        assert list(lattice)[-2:] == ["wiring", "provenance"]
        assert [c["class"] for c in document["classes"]] == ["BPM", "Quad"]


class TestProvenance:
    def test_sources_are_joined_and_sorted(self) -> None:
        block = build_provenance(
            sources=[
                ("mml", "b.yaml", ["unit"]),
                ("authored", "a.yaml", ["x"]),
                ("mml", "b.yaml", ["on"]),
            ]
        )
        assert block == {
            "sources": [
                {"layer": "authored", "file": "a.yaml", "fields": ["x"]},
                {"layer": "mml", "file": "b.yaml", "fields": ["on", "unit"]},
            ],
            "fixes": [],
            "defaults": [],
        }

    def test_defaults_and_place_from(self) -> None:
        block = add_defaults(build_provenance(defaults=["role"]), ["on", "role"])
        assert block["defaults"] == ["on", "role"]
        assert set_place_from(block, "span")["place_from"] == "span"
        with pytest.raises(ValueError, match="place_from"):
            set_place_from(block, "guess")


class TestClaimBasis:
    """A layer record may say what the fields it states rest on: ``basis`` and ``rule``."""

    def test_an_inferred_record_s_fields_carry_its_basis_and_rule(self, tmp_path: Path) -> None:
        result = _build(
            tmp_path,
            {
                "records/channels.yaml": [
                    {"id": "SR:A-SP", "role": "setpoint", "on": {"device": "D1"}},
                    {"id": "SR:A-RB", "on": {"device": "D1"}, "unit": "A"},
                ],
                "imported/names/channels.yaml": [
                    {
                        "id": "SR:A-SP",
                        "pair": "SR:A-RB",
                        "signal": "current_setpoint",
                        "basis": "inferred",
                        "rule": "-SP pairs with -RB",
                    }
                ],
            },
        )
        assert result.errors == []
        channel = _record(result, "channels", "SR:A-SP")
        assert channel["pair"] == "SR:A-RB" and "basis" not in channel and "rule" not in channel
        assert channel["provenance"]["sources"] == [
            {"layer": "authored", "file": "records/channels.yaml", "fields": ["on", "role"]},
            {
                "layer": "names",
                "file": "imported/names/channels.yaml",
                "fields": ["pair", "signal"],
                "basis": "inferred",
                "rule": "-SP pairs with -RB",
            },
        ]
        assert "pair" not in channel["provenance"]["defaults"]

    def test_a_pair_the_build_derives_names_the_build_s_rule(self, tmp_path: Path) -> None:
        from osprey_facility.pairing import PAIR_RULE

        result = _build(
            tmp_path,
            {
                "records/channels.yaml": [
                    {"id": "SR:C-SP", "role": "setpoint", "signal": "current_setpoint"},
                    {"id": "SR:C-RB", "signal": "current_readback"},
                    {"id": "SR:D-SP", "role": "setpoint"},
                ],
            },
        )
        derived = _record(result, "channels", "SR:C-SP")["provenance"]
        assert derived["rules"] == [{"fields": ["pair"], "rule": PAIR_RULE}]
        assert "pair" in derived["defaults"]
        alone = _record(result, "channels", "SR:D-SP")["provenance"]  # its own pair: no rule
        assert "rules" not in alone and "pair" in alone["defaults"]

    @pytest.mark.parametrize(
        ("row", "says"),
        [
            ({"basis": "inferred"}, "`rule`"),
            ({"basis": "stated", "rule": "r"}, "`rule`"),
            ({"rule": "r"}, "`rule`"),
            ({"basis": "guessed", "rule": "r"}, "`basis`"),
            ({"basis": "inferred", "rule": ""}, "`rule`"),
        ],
    )
    def test_a_basis_without_its_rule_or_a_rule_without_inferred_is_refused(
        self, tmp_path: Path, row: dict[str, Any], says: str
    ) -> None:
        rows = [{"id": "SR:E", "unit": "mm", **row}]
        err = _one(_load_errors(tmp_path, {"records/channels.yaml": rows}))
        assert (err.kind, err.record_id) == ("source-invalid", "SR:E")
        assert says in err.format_message()

    def test_a_relation_claim_keeps_its_own_basis_and_rule(self, tmp_path: Path) -> None:
        loaded = load_sources(
            _write(
                tmp_path,
                {
                    "records/relations.yaml": [
                        {
                            "id": "r1",
                            "type": "cabled_to",
                            "subject": {"device": "A"},
                            "object": {"device": "B"},
                            "basis": "inferred",
                            "rule": "r",
                        }
                    ]
                },
            )
        )
        (record,) = [r for r in loaded.sources.records if r.kind == "relation"]
        assert (record.fields["basis"], record.fields["rule"]) == ("inferred", "r")
        assert (record.basis, record.rule) == (None, None)
