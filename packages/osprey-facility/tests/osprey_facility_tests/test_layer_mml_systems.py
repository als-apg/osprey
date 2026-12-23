"""Tests for system-token resolution and the multi-input merge.

The resolution rules are ordered, so each rule has a case showing it wins over
the rules after it. The merge cases pin the shape every later stage reads:
``{system: {family: body}}`` with ``_exports`` and ``_import_order`` beside it.
"""

from __future__ import annotations

import copy
from pathlib import Path

import pytest

from osprey_facility.errors import FacilityUsageError
from osprey_facility.layers.mml.loaders import LoadedInput
from osprey_facility.layers.mml.loaders.json_any import load_json
from osprey_facility.layers.mml.loaders.mat import load_mat
from osprey_facility.layers.mml.systems import (
    EXPORTS_KEY,
    IMPORT_ORDER_KEY,
    input_systems,
    merge_inputs,
    resolve_system,
)
from osprey_facility_tests._harness import REPO_ROOT

FIXTURES = REPO_ROOT / "tests" / "fixtures" / "mml"

_BPM = {
    "FamilyName": "BPM",
    "DeviceList": [[1, 1], [1, 2]],
    "Status": [True, False],
    "X": {"ChannelNames": ["SR:BPM1:X", "  "], "Handles": [1, 2]},
}
_ZERO = {"FamilyName": "BEND", "DeviceList": [[1, 1]], "Setpoint": {"Units": "Hardware"}}


def _flat(
    ao: dict | None = None,
    *,
    ad: dict | None = None,
    export: dict | None = None,
    name: str = "flat.json",
) -> LoadedInput:
    return LoadedInput(
        ao=ao if ao is not None else {"BPM": _BPM},
        ad=ad,
        export=export,
        system_keyed=False,
        source=Path(name),
    )


def _keyed(ao: dict, *, ad: dict | None = None, export: dict | None = None) -> LoadedInput:
    return LoadedInput(ao=ao, ad=ad, export=export, system_keyed=True, source=Path("keyed.json"))


class TestResolveSystem:
    """The ordered rules of FR1."""

    def test_system_keyed_input_has_no_single_token(self):
        """A system-keyed input resolves to None: its keys are its systems."""
        assert resolve_system(_keyed({"SR": {"BPM": _BPM}}), None) is None

    @pytest.mark.parametrize(
        ("loaded", "explicit", "match"),
        [
            # Rule 1: --system on a system-keyed input is a usage error naming the file.
            pytest.param(
                _keyed({"SR": {"BPM": _BPM}}),
                "SR",
                r"keyed\.json",
                id="system_keyed_input_refuses_explicit_system",
            ),
            # Rule 4: nothing yields a token.
            pytest.param(
                _flat(ad={"Machine": "Quokka"}, name="orphan.json"),
                None,
                r"orphan\.json",
                id="no_rule_applies_is_usage_error_naming_file",
            ),
            # A token starting with '_' would be skipped by every reader.
            pytest.param(
                _flat(), "_hidden", "Invalid system token '_hidden'", id="underscore_token_refused"
            ),
        ],
    )
    def test_an_input_with_no_usable_token_is_refused(self, loaded, explicit, match):
        with pytest.raises(FacilityUsageError, match=match):
            resolve_system(loaded, explicit)

    @pytest.mark.parametrize(
        ("export", "ad", "explicit", "expected"),
        [
            # Rule 2 precedes rule 3.
            pytest.param(
                {"submachine": "EXP"},
                {"SubMachine": "ADS"},
                "LTB",
                "LTB",
                id="explicit_system_wins_over_export_and_ad",
            ),
            # Rule 3 reads _export.submachine before AD.SubMachine.
            pytest.param(
                {"submachine": "EXP"},
                {"SubMachine": "ADS"},
                None,
                "EXP",
                id="export_submachine_wins_over_ad",
            ),
            # An _export block without submachine falls through to the AD.
            pytest.param(
                {"exporter": "mml_export 1.0.0"},
                {"SubMachine": "ADS"},
                None,
                "ADS",
                id="ad_submachine_when_export_names_none",
            ),
            # A blank _export.submachine falls through to AD.SubMachine.
            pytest.param(
                {"submachine": "  "},
                {"SubMachine": "ADS"},
                None,
                "ADS",
                id="blank_submachine_is_not_a_token",
            ),
        ],
    )
    def test_the_token_comes_from_the_first_rule_that_yields_one(
        self, export, ad, explicit, expected
    ):
        """Rules 2 and 3 in order: --system, then _export.submachine, then AD.SubMachine."""
        assert resolve_system(_flat(export=export, ad=ad), explicit) == expected

    def test_paired_fixture_resolves_from_sibling_ad(self):
        """The exporter's paired output takes AD.SubMachine."""
        loaded = load_json(FIXTURES / "paired" / "quokka.ring.ao.json")
        assert resolve_system(loaded, None) == "RING"

    def test_mat_fixture_resolves_from_its_ad(self):
        """A .mat with an AD variable needs no --system."""
        loaded = load_mat(FIXTURES / "mat" / "quokka_booster.mat")
        assert resolve_system(loaded, None) == "BOOSTER"

    def test_flat_fixture_without_ad_needs_system(self):
        """A flat export with no AD falls to rule 4, or takes --system."""
        loaded = load_json(FIXTURES / "tango" / "export.json")
        with pytest.raises(FacilityUsageError):
            resolve_system(loaded, None)
        assert resolve_system(loaded, "RING") == "RING"


class TestInputSystems:
    """The systems one input contributes."""

    def test_system_keyed_keys_in_file_order_skipping_underscore(self):
        """File order is kept and '_'-prefixed keys are not systems."""
        loaded = _keyed({"_note": "x", "SR": {"BPM": _BPM}, "BR": {"BPM": _BPM}})
        assert input_systems(loaded, None) == ["SR", "BR"]

    def test_flat_input_contributes_one_token(self):
        assert input_systems(_flat(), "LTB") == ["LTB"]


class TestMergeInputs:
    """The merged AO and AD."""

    def test_dialect_fixture_keeps_file_order_and_description(self):
        """The system-keyed fixture merges RING then BOOST, _description intact."""
        ao, _ad = merge_inputs([(load_json(FIXTURES / "dialect" / "export.json"), None)])
        assert ao[IMPORT_ORDER_KEY] == ["RING", "BOOST"]
        assert isinstance(ao["RING"]["_description"], str)
        assert "BEND" in ao["RING"]

    def test_import_order_is_file_order_then_command_line_order(self):
        """Non-alphabetical order survives across and within inputs."""
        keyed = _keyed({"SR": {"BPM": _BPM}, "BR": {"BPM": _BPM}, "GTL": {"BPM": _BPM}})
        ao, _ad = merge_inputs([(keyed, None), (_flat(name="ltb.json"), "LTB"), (_flat(), "BTS")])
        assert ao[IMPORT_ORDER_KEY] == ["SR", "BR", "GTL", "LTB", "BTS"]
        assert isinstance(ao[IMPORT_ORDER_KEY], list)

    def test_every_body_is_normalised(self):
        """Bodies pass through normalize_family: logicals, blanks, Handles."""
        ao, _ad = merge_inputs([(_flat(), "SR")])
        body = ao["SR"]["BPM"]
        assert body["Status"] == [1, 0]
        assert [type(value) for value in body["Status"]] == [int, int]
        assert body["X"]["ChannelNames"] == ["SR:BPM1:X", None]
        assert "Handles" not in body["X"]

    def test_family_without_channel_key_is_kept(self):
        """A zero-channel family is never dropped."""
        ao, _ad = merge_inputs([(_flat({"BPM": _BPM, "BEND": _ZERO}), "SR")])
        assert ao["SR"]["BEND"] == _ZERO

    def test_input_is_not_mutated(self):
        ao = {
            "BPM": {
                "Status": [True, False],
                "X": {"ChannelNames": ["SR:BPM1:X", "  "], "Handles": [1, 2]},
            }
        }
        before = copy.deepcopy(ao)
        merge_inputs([(_flat(ao), "SR")])
        assert ao == before
        assert [type(value) for value in ao["BPM"]["Status"]] == [bool, bool]

    @pytest.mark.parametrize(
        ("inputs", "match"),
        [
            # Two inputs resolving to one system is a usage error naming both files.
            pytest.param(
                [(_flat(name="a.json"), "SR"), (_flat(name="b.json"), "SR")],
                r"a\.json.*b\.json",
                id="duplicate_token_across_inputs",
            ),
            pytest.param(
                [(_keyed({"SR": {"BPM": _BPM}}), None), (_flat(), "SR")],
                "SR",
                id="duplicate_between_keyed_and_flat",
            ),
            pytest.param(
                [(_keyed({"SR": {"BPM": _BPM}}), "SR")],
                "is keyed by system",
                id="explicit_system_on_keyed_input",
            ),
            pytest.param([(_flat(), None)], r"flat\.json", id="unresolvable_flat_input"),
        ],
    )
    def test_inputs_that_do_not_merge_are_refused(self, inputs, match):
        with pytest.raises(FacilityUsageError, match=match):
            merge_inputs(inputs)

    def test_exports_stored_per_system(self):
        """Each system gets its input's _export block; systems without one get none."""
        export = {"exporter": "mml_export 1.0.0", "machine": "Quokka"}
        keyed = _keyed({"SR": {"BPM": _BPM}, "BR": {"BPM": _BPM}}, export=export)
        ao, _ad = merge_inputs([(keyed, None), (_flat(), "LTB")])
        assert ao[EXPORTS_KEY] == {"SR": export, "BR": export}

    def test_exports_key_always_present(self):
        ao, _ad = merge_inputs([(_flat(), "SR")])
        assert ao[EXPORTS_KEY] == {}

    def test_ad_keyed_by_system_without_export_block(self):
        """The AD lands under its system, with its own _export block removed."""
        loaded = load_json(FIXTURES / "paired" / "quokka.ring.ao.json")
        ao, ad = merge_inputs([(loaded, None)])
        assert list(ad) == ["RING"]
        assert ad["RING"]["Machine"] == "Quokka"
        assert "_export" not in ad["RING"]
        assert ao[EXPORTS_KEY]["RING"]["exporter"] == "mml_export 1.0.0"
        assert "_export" not in ao["RING"]

    def test_system_keyed_ad_split_per_system(self):
        """A system-keyed AD contributes each system's own entry."""
        keyed = _keyed(
            {"SR": {"BPM": _BPM}, "BR": {"BPM": _BPM}},
            ad={"SR": {"SubMachine": "SR"}, "BR": {"SubMachine": "BR"}},
        )
        _ao, ad = merge_inputs([(keyed, None)])
        assert ad == {"SR": {"SubMachine": "SR"}, "BR": {"SubMachine": "BR"}}

    def test_systems_without_ad_are_absent_from_ad(self):
        _ao, ad = merge_inputs([(_flat(), "SR")])
        assert ad == {}

    def test_mixed_fixture_inputs_merge(self):
        """A paired JSON, a .mat and a flat export with --system merge together."""
        ao, ad = merge_inputs(
            [
                (load_json(FIXTURES / "paired" / "quokka.ring.ao.json"), None),
                (load_mat(FIXTURES / "mat" / "quokka_booster.mat"), None),
                (load_json(FIXTURES / "tango" / "export.json"), "TANGO"),
            ]
        )
        assert ao[IMPORT_ORDER_KEY] == ["RING", "BOOSTER", "TANGO"]
        assert set(ad) == {"RING", "BOOSTER"}
        systems = [key for key in ao if not key.startswith("_")]
        assert systems == ["RING", "BOOSTER", "TANGO"]
