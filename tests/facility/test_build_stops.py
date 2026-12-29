"""Every stop of the facility build: one synthetic tree, one line, exit 1.

``STOP_SENTENCES`` lists each sentence of the error table once with its kind.
Each case is a minimal tree that breaks exactly that rule. It replaces the
``facility`` tree of a demo repo, beside any profile edit the
case makes, and runs through ``osprey facility validate``, which must print the
case's line byte for byte on stderr and exit 1. ``osprey build --skip-deps``
must print the same line; it runs every case whose stop is not the facility
stages' alone, and one case of each other kind (``BUILD_IDS``). A render is
checked by the build alone, so a case that breaks one runs through
``osprey build --skip-deps`` only.
"""

from __future__ import annotations

import ast
import copy
import itertools
import json
import re
import shutil
from collections.abc import Callable
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest
import yaml
from click.testing import CliRunner

import osprey.facility
import osprey_facility
from osprey.cli.main import cli
from osprey.facility.settings import NO_READBACK_WARNING
from osprey.facility.views import VIEWS, ViewInputs
from osprey.utils.workspace import TIERS_DIRNAME
from osprey_connectors.simulation.state import STILL_SCENARIO
from osprey_facility.build import build_facility
from osprey_facility.errors import KINDS, FacilityBuildError
from osprey_facility.format_stamp import FORMAT_STAMP_NAME
from osprey_facility.records import FacilityRecords
from tests._builds import FRAMEWORK_CHECKS, init_project, run_build
from tests._facility_file import FACILITY_V7
from tests.facility._synthetic_trees import (
    BPM,
    LINE_TWISS,
    QUAD,
    READING,
    deck_tree,
    model,
    plain_tree,
    sr_deck,
    write_tree,
)

PROJECT = "demo"

#: Every build here skips the demo preset's ``pre_build`` hook, the child process
#: that stages the canopy payload before the facility build: no stop line or
#: exit code here depends on it.
SKIP_LIFECYCLE = "--skip-lifecycle"

Tree = dict[str, Any]
Edit = Callable[[Tree], None]


# --- tree edits ------------------------------------------------------------------------


def _plain(*edits: Edit) -> Callable[[], Tree]:
    return _from(plain_tree, edits)


#: Another quantity of an element than ``SETTING``, for a second record that writes it.
OTHER_QUANTITY = {"attribute": "PolynomA", "index": 1}


def _deck(*edits: Edit) -> Callable[[], Tree]:
    return _from(deck_tree, edits)


#: The injection fixture's facility tree: its engine marks the request a command.
INJECTION = Path(__file__).resolve().parent / "fixtures" / "injection"


def _injection_tree() -> Tree:
    return {
        rel: yaml.safe_load((INJECTION / rel).read_text(encoding="utf-8"))
        for rel in (
            "simulation/models.yaml",
            "limits.yaml",
            "records/channels.yaml",
            "records/devices.yaml",
        )
    }


def _injection(*edits: Edit) -> Callable[[], Tree]:
    return _from(_injection_tree, edits)


def _from(base: Callable[[], Tree], edits: tuple[Edit, ...]) -> Callable[[], Tree]:
    def make() -> Tree:
        tree = base()
        for edit in edits:
            edit(tree)
        return tree

    return make


def put(rel: str, data: Any) -> Edit:
    """Write a whole file."""

    def edit(tree: Tree) -> None:
        tree[rel] = copy.deepcopy(data)

    return edit


def append(rel: str, *rows: Any) -> Edit:
    """Append rows to a list file, creating it when absent."""

    def edit(tree: Tree) -> None:
        tree.setdefault(rel, []).extend(copy.deepcopy(list(rows)))

    return edit


def update(rel: str, index: int, **slots: Any) -> Edit:
    """Set slots on one row of a list file."""

    def edit(tree: Tree) -> None:
        tree[rel][index].update(copy.deepcopy(slots))

    return edit


def drop_file(rel: str) -> Edit:
    """Remove one file from the tree."""

    def edit(tree: Tree) -> None:
        del tree[rel]

    return edit


def drop_slot(rel: str, index: int, slot: str) -> Edit:
    """Remove one slot from one row of a list file."""

    def edit(tree: Tree) -> None:
        del tree[rel][index][slot]

    return edit


def on_model(name: str, change: Callable[[dict[str, Any]], None]) -> Edit:
    """Change one model record of ``models.yaml``."""

    def edit(tree: Tree) -> None:
        change(model(tree, name))

    return edit


def wiring(name: str, index: int, **slots: Any) -> Edit:
    """Set slots on one wiring record of a model."""

    def change(record: dict[str, Any]) -> None:
        record["wiring"][index].update(copy.deepcopy(slots))

    return on_model(name, change)


def also(name: str, index: int, *addresses: str) -> Edit:
    """State further addresses on the first channel of one wiring record of a model."""

    def change(record: dict[str, Any]) -> None:
        stated = record["wiring"][index]
        entry = (stated.get("inputs") or stated["reads"])[0]
        entry["also"] = list(addresses)

    return on_model(name, change)


def wire(name: str, *records: dict[str, Any]) -> Edit:
    """Append wiring records to a model."""

    def change(record: dict[str, Any]) -> None:
        record["wiring"].extend(copy.deepcopy(list(records)))

    return on_model(name, change)


def _powered(rid: str, **slots: Any) -> dict[str, Any]:
    """A sound ``powered_by`` claim on the deck tree, with ``slots`` replacing its own."""
    return {
        "id": rid,
        "type": "powered_by",
        "subject": {"device": "SR/QF"},
        "object": {"device": "SR/BPM1"},
        **slots,
    }


#: A documents.yaml declaring one document, so S4 checks every citation.
_DOCUMENTS = [{"id": "spec-1", "title": "Magnet list"}]


def fixes(*entries: dict[str, Any]) -> Edit:
    return put("provenance/fixes.yaml", {"fixes": list(entries)})


def limits(*records: dict[str, Any]) -> Edit:
    return put("limits.yaml", {"records": list(records)})


def seeds(**by_address: dict[str, Any]) -> Edit:
    return put("simulation/behaviours.yaml", by_address)


def scenario(name: str, body: dict[str, Any]) -> Edit:
    return put(f"simulation/scenarios/{name}.yaml", body)


def logged(name: str, *attachments: dict[str, Any]) -> Edit:
    """A scenario narrating one logbook entry, ``E-1``, that attaches ``attachments``."""
    entry = {
        "entry_id": "E-1",
        "when": {"days_ago": 1, "time": "02:00:00"},
        "author": "A. Author",
        "title": "Title",
        "text": "Body",
        "attachments": list(attachments),
    }
    return scenario(name, {"logbook": [entry]})


#: A second reading of model SR's BPM1, so the monitor is read on both axes.
BPM1_Y = {"id": "BPM1:Y", "on": {"device": "SR/BPM1"}}


def monitor_axes() -> tuple[Edit, ...]:
    """Read model SR's BPM1 as a monitor on x (BPM1:X) and y (BPM1:Y)."""
    return (
        append("records/channels.yaml", BPM1_Y),
        wiring("SR", 2, engine={"axis": "x"}),
        wire("SR", {"reads": [{"address": "BPM1:Y"}], "element": "BPM1", "engine": {"axis": "y"}}),
    )


def _set_slice(where: str, element: str) -> Edit:
    """Point one wired element of model SR at ``element``."""
    if where == "element":
        return wiring("SR", 1, element=element)
    if where == "first slice":
        return wiring("SR", 0, slices=[{"element": element}, {"element": "QFB"}])
    if where == "later slice":
        return wiring(
            "SR", 0, slices=[{"element": "QFA"}, {"element": "QFB"}, {"element": element}]
        )
    return wiring("SR", 2, element=element)


#: The files of a second layer, ``mml``.
MML_CHANNELS = "imported/mml/channels.yaml"
MML_MODELS = "imported/mml/models.yaml"
#: An unwired setpoint beside the plain tree's pair.
EXTRA_SP = {"id": "Q2:SP", "role": "setpoint", "on": {"device": "SR/Q1"}}
#: A model without a deck, wiring the plain tree's setpoint.
NO_DECK = {
    "name": "optics",
    "engine": "pyat",
    "wiring": [{"inputs": [{"address": "Q1:SP"}], "element": "Q1"}],
}


#: A command on the plain tree's quadrupole that states a bound, and the idle status it pairs with.
COMMAND_ON = {
    "id": "Q1:ON",
    "role": "setpoint",
    "signal": "power_on_command",
    "value_type": "bool",
    "options": ["OFF", "ON"],
    "timeout_s": 5.0,
    "on": {"device": "SR/Q1"},
}
COMMAND_STATE = {
    "id": "Q1:STATE",
    "signal": "power_on_status",
    "value_type": "bool",
    "options": ["OFF", "ON"],
    "idle": "OFF",
    "on": {"device": "SR/Q1"},
}


def commanded(on: dict[str, Any] | None = None, state: dict[str, Any] | None = None) -> Edit:
    """Append ``COMMAND_ON`` and ``COMMAND_STATE`` with slots changed; a slot set to None is dropped."""

    def changed(record: dict[str, Any], slots: dict[str, Any] | None) -> dict[str, Any]:
        merged = {**record, **(slots or {})}
        return {key: value for key, value in merged.items() if value is not None}

    return append("records/channels.yaml", changed(COMMAND_ON, on), changed(COMMAND_STATE, state))


def responding(**slots: Any) -> dict[str, Any]:
    """``COMMAND_STATE``'s seed, ``responds`` to ``COMMAND_ON`` with ``slots`` changed."""
    return {"simulation": {"responds": {"to": "Q1:ON", "for_s": 0.5, **slots}}}


def momentary(**slots: Any) -> dict[str, Any]:
    """A command's seed stating ``momentary`` with ``slots`` changed."""
    return {"momentary": {"for_s": 0.5, **slots}}


#: A second command on the plain tree's quadrupole, and the idle status it pairs with.
RESET_COMMAND = {
    "id": "Q1:RESET",
    "role": "setpoint",
    "signal": "reset_command",
    "value_type": "bool",
    "options": ["OFF", "ON"],
    "pair": "Q1:FAULT",
    "timeout_s": 1.0,
    "on": {"device": "SR/Q1"},
}
RESET_STATE = {
    "id": "Q1:FAULT",
    "value_type": "bool",
    "options": ["OFF", "ON"],
    "idle": "OFF",
    "on": {"device": "SR/Q1"},
}


#: The groups file, and the group holding both of the deck tree's SR quadrupoles.
GROUPS_FILE = "records/groups.yaml"
QUAD_GROUP = {"id": "SR/Q", "members": ["SR/QF", "SR/QD"]}

#: The step key a tune response measurement needs.
TRM_STEP = {"quad_delta": 0.001}


#: Where the mml layer keeps model SR's deck once SR is imported.
MML_DECK = "imported/mml/decks/SR.json"


def imported_sr(tree: Tree) -> None:
    """Move model SR and its deck into the mml layer."""
    record = model(tree, "SR")
    tree["simulation/models.yaml"].remove(record)
    record["deck"] = MML_DECK
    tree.setdefault(MML_MODELS, []).append(record)
    tree[MML_DECK] = tree.pop("simulation/decks/sr.json")


def imported_wiring(index: int, **slots: Any) -> Edit:
    """Set slots on one wiring record of the imported model SR."""

    def edit(tree: Tree) -> None:
        model(tree, "SR", MML_MODELS)["wiring"][index].update(copy.deepcopy(slots))

    return edit


def _cavity(at: Any) -> Any:
    cavity = at.RFCavity("RFC", 0.0, 1e6, 5e8, 300, 3e9)
    cavity.PassMethod = "IdentityPass"
    return cavity


# --- the table -------------------------------------------------------------------------

#: Each sentence of the error table once: (case id, kind, sentence).
STOP_SENTENCES: tuple[tuple[str, str, str], ...] = (
    ("source_invalid__pydantic_failure", "source-invalid", "a pydantic failure"),
    ("source_invalid__unknown_key", "source-invalid", "an unknown key such as `kind:`"),
    ("source_invalid__group_signals", "source-invalid", "a group stating `signals`"),
    ("source_invalid__on_both_kinds", "source-invalid", "an `on` naming both kinds"),
    (
        "source_invalid__list_row_device_and_place",
        "source-invalid",
        "a list row with both `device` and `place`",
    ),
    ("source_invalid__identity_code", "source-invalid", "identity `code` not PN_LOCAL"),
    ("source_invalid__model_name", "source-invalid", "a model name not PN_LOCAL"),
    (
        "source_invalid__model_names_casefold",
        "source-invalid",
        "two model names equal case-insensitively",
    ),
    ("source_invalid__computed_slot", "source-invalid", "a layer writes a computed slot"),
    ("source_invalid__bare_noise", "source-invalid", "a bare-float seed `noise`"),
    ("source_invalid__seed_noise_abs", "source-invalid", "a seed `noise` stating `noise_abs`"),
    (
        "source_invalid__machine_state_kind",
        "source-invalid",
        "machine_state.yaml entry with an unknown `kind`",
    ),
    (
        "source_invalid__machine_state_twice",
        "source-invalid",
        "machine_state.yaml channel listed twice",
    ),
    (
        "source_invalid__machine_state_limit",
        "source-invalid",
        "machine_state.yaml `limit` other than one positive number",
    ),
    (
        "layer_conflict__map_slot",
        "layer-conflict",
        "unequal layer values, a map slot compared whole",
    ),
    ("layer_conflict__on", "layer-conflict", "differing `on` across layers"),
    ("layer_duplicate__id_twice", "layer-duplicate", "an id twice in one layer"),
    ("fix_missing__no_target", "fix-missing", "a fix naming no record"),
    ("fix_stale__was", "fix-stale", "a `set` whose `was` no longer holds"),
    ("fix_duplicate__two_fixes", "fix-duplicate", "two fixes on one record"),
    ("fix_computed__set", "fix-computed", "a `set` of a computed slot"),
    ("fix_authored__authored_only", "fix-authored", "a fix of an authored-only record"),
    ("fix_referenced__device", "fix-referenced", "a drop of a device still referenced"),
    ("fix_referenced__model", "fix-referenced", "a drop of a model still referenced"),
    ("fix_referenced__group", "fix-referenced", "a drop of a group still referenced"),
    ("reference_missing__on_device", "reference-missing", "channel `on.device`"),
    ("reference_missing__on_place", "reference-missing", "channel `on.place`"),
    ("reference_missing__pair", "reference-missing", "channel `pair`"),
    ("reference_missing__endpoint_of", "reference-missing", "channel `endpoint_of`"),
    ("reference_missing__linear_input", "reference-missing", "`linear` input"),
    ("reference_missing__responds_to", "reference-missing", "`responds.to`"),
    ("reference_missing__group_member", "reference-missing", "group `members`"),
    ("reference_missing__wiring_address", "reference-missing", "wiring address"),
    ("reference_missing__slice_device", "reference-missing", "`slices[].device`"),
    ("reference_missing__span_model", "reference-missing", "span model"),
    ("reference_missing__device_place", "reference-missing", "device place"),
    ("reference_missing__device_model", "reference-missing", "device model"),
    ("reference_missing__place_parent", "reference-missing", "place parent path"),
    ("reference_missing__seed_address", "reference-missing", "behaviours.yaml address"),
    ("reference_missing__limit_address", "reference-missing", "limits.yaml record address"),
    (
        "reference_missing__machine_state_channel",
        "reference-missing",
        "machine_state.yaml `channel`",
    ),
    ("reference_missing__override", "reference-missing", "scenario `overrides` address"),
    ("reference_missing__archiver", "reference-missing", "scenario `archiver` channel"),
    (
        "reference_missing__error_location",
        "reference-missing",
        "a scenario `errors` channel, device or place",
    ),
    ("reference_missing__couple", "reference-missing", "scenario `couple` address"),
    ("reference_missing__noise", "reference-missing", "scenario `noise` address"),
    (
        "reference_missing__attachment_file",
        "reference-missing",
        "a scenario logbook attachment naming a missing file",
    ),
    (
        "reference_missing__measurement_model",
        "reference-missing",
        "a measurement file naming a missing model",
    ),
    (
        "reference_missing__measurement_group",
        "reference-missing",
        "a measurement file naming a missing group",
    ),
    (
        "reference_missing__measurement_instrument",
        "reference-missing",
        "a measurement file naming a missing instrument",
    ),
    (
        "reference_missing__measurement_kind_member",
        "reference-missing",
        "a measurement kind whose group or instrument the file does not name",
    ),
    (
        "reference_missing__measurement_unwired",
        "reference-missing",
        "a measurement instrument its model does not wire",
    ),
    (
        "reference_missing__measurement_single_pass",
        "reference-missing",
        "a measurement kind other than orm on a single_pass model",
    ),
    ("reference_missing__relation_subject", "reference-missing", "relation `subject` end"),
    ("reference_missing__relation_object", "reference-missing", "relation `object` end"),
    ("reference_missing__relation_source", "reference-missing", "relation `source.document`"),
    ("reference_missing__citation_document", "reference-missing", "`citations[].document`"),
    (
        "reference_missing__scheme_name_source",
        "reference-missing",
        "`scheme_names[].source.document`",
    ),
    ("relation_invalid__end_no_kind", "relation-invalid", "a claim end naming no kind"),
    ("relation_invalid__end_two_kinds", "relation-invalid", "a claim end naming two kinds"),
    ("relation_invalid__unit_off_place", "relation-invalid", "`unit` on an end naming no place"),
    ("relation_invalid__kind_not_allowed", "relation-invalid", "an end kind the type refuses"),
    ("relation_invalid__inferred_no_rule", "relation-invalid", "`basis: inferred` without `rule`"),
    ("relation_invalid__missing_medium", "relation-invalid", "supplied_by without a medium"),
    ("relation_invalid__same_end", "relation-invalid", "subject and object the same end"),
    (
        "class_unknown__device_class",
        "class-unknown",
        "device class in neither vocabulary nor classes.yaml",
    ),
    ("class_unknown__parent", "class-unknown", "a `parent` that is neither"),
    ("pair_invalid__pair_on_readback", "pair-invalid", "a `pair` on a readback channel"),
    ("pair_invalid__pair_on_none", "pair-invalid", "a `pair` on a `none` channel"),
    ("pair_invalid__type_mismatch", "pair-invalid", "pair type mismatch"),
    ("pair_invalid__unit_mismatch", "pair-invalid", "pair unit mismatch"),
    ("pair_invalid__element_and_slices", "pair-invalid", "`element` and `slices` both present"),
    ("pair_invalid__weight_zero", "pair-invalid", "a slice weight zero"),
    ("pair_invalid__weight_non_finite", "pair-invalid", "a slice weight non-finite"),
    (
        "pair_invalid__factor_not_above_zero",
        "pair-invalid",
        "a slice factor not a finite number above 0",
    ),
    (
        "pair_invalid__endpoint_unnamed",
        "pair-invalid",
        "a wired `endpoint_of` device named by no slice",
    ),
    ("command_invalid__bound_on_no_command", "command-invalid", "`timeout_s` on no command"),
    ("command_invalid__bound_not_positive", "command-invalid", "`timeout_s` not > 0"),
    (
        "command_invalid__bound_without_idle",
        "command-invalid",
        "`timeout_s` on a command whose status states no `idle`",
    ),
    (
        "command_invalid__bound_on_own_pair",
        "command-invalid",
        "`timeout_s` on a command that is its own pair",
    ),
    (
        "command_invalid__idle_without_bound",
        "command-invalid",
        "a command whose status states `idle` states no `timeout_s`",
    ),
    ("command_invalid__idle_on_setpoint", "command-invalid", "`idle` on a setpoint"),
    ("command_invalid__idle_type", "command-invalid", "`idle` not of its channel's type"),
    ("command_invalid__idle_on_waveform", "command-invalid", "`idle` on a waveform channel"),
    (
        "command_invalid__bound_on_waveform_status",
        "command-invalid",
        "`timeout_s` on a command whose status is a waveform channel",
    ),
    (
        "command_invalid__idle_unpaired",
        "command-invalid",
        "`idle` on a readback no command pairs with",
    ),
    (
        "command_invalid__idle_followed",
        "command-invalid",
        "`follows` naming a setpoint on a status that states `idle`",
    ),
    (
        "command_invalid__confirm_on_bound",
        "command-invalid",
        "`confirm: true` on a command that states `timeout_s`",
    ),
    (
        "command_invalid__on_further_address",
        "command-invalid",
        "`timeout_s` or `idle` on a further address of a wiring record",
    ),
    (
        "command_invalid__confirm_on_further_address",
        "command-invalid",
        "`confirm: true` on a further address of a command that states `timeout_s`",
    ),
    (
        "detector_invalid__acquire_without_results",
        "detector-invalid",
        "`acquire` without `results`",
    ),
    (
        "value_invalid__measurement_step_key",
        "value-invalid",
        "a step or settle key a measurement kind needs, missing",
    ),
    ("value_invalid__nominal_float", "value-invalid", "coercion refusal: float nominal"),
    ("value_invalid__nominal_bool", "value-invalid", "coercion refusal: bool nominal label"),
    ("value_invalid__nominal_enum", "value-invalid", "coercion refusal: enum nominal index"),
    ("value_invalid__nominal_string", "value-invalid", "coercion refusal: string nominal"),
    ("value_invalid__nominal_waveform", "value-invalid", "coercion refusal: waveform nominal"),
    ("value_invalid__override", "value-invalid", "coercion refusal of a scenario override"),
    ("value_invalid__error_not_a_map", "value-invalid", "a scenario error that is not a map"),
    (
        "value_invalid__error_field_unknown",
        "value-invalid",
        "an error field the channel does not carry",
    ),
    ("value_invalid__error_field_value", "value-invalid", "coercion refusal of an error field"),
    (
        "value_invalid__error_channel_unwired",
        "value-invalid",
        "an error on a channel no model wires",
    ),
    (
        "value_invalid__error_device_unwired",
        "value-invalid",
        "an error on a device with no wired lattice element",
    ),
    (
        "value_invalid__error_place_two_models",
        "value-invalid",
        "an error under a place that leads to two models",
    ),
    (
        "value_invalid__error_element_unknown",
        "value-invalid",
        "an element error on an element that carries none",
    ),
    (
        "value_invalid__error_element_nothing_close",
        "value-invalid",
        "an element error on an element close to none that carries errors",
    ),
    (
        "value_invalid__error_on_monitor",
        "value-invalid",
        "an element error other than `roll` on a monitor",
    ),
    (
        "value_invalid__error_target_twice",
        "value-invalid",
        "two error locations reaching one target",
    ),
    (
        "value_invalid__attachment_outside",
        "value-invalid",
        "a scenario logbook attachment leaving its scenario directory",
    ),
    (
        "value_invalid__attachment_picture_bytes",
        "value-invalid",
        "a scenario logbook picture whose bytes do not match its suffix",
    ),
    (
        "value_invalid__attachment_plot_suffix",
        "value-invalid",
        "a scenario logbook plot spec that is not a .json file",
    ),
    ("value_invalid__roll_on_reading", "value-invalid", "`roll` on a monitor's reading"),
    ("value_invalid__options_presence", "value-invalid", "`options` presence wrong"),
    ("value_invalid__shape_presence", "value-invalid", "`shape` presence wrong"),
    ("value_invalid__motion_non_float", "value-invalid", "motion on non-float"),
    ("value_invalid__noise_both_terms", "value-invalid", "a seed `noise` stating both terms"),
    (
        "value_invalid__scenario_noise_abs",
        "value-invalid",
        "a scenario `noise` entry stating `noise_abs`",
    ),
    (
        "value_invalid__scenario_noise_both_terms",
        "value-invalid",
        "a scenario `noise` entry stating both terms",
    ),
    ("value_invalid__still_shape", "value-invalid", "a `still` neither `all` nor a list"),
    ("value_invalid__still_non_float", "value-invalid", "a `still` listing a non-float"),
    (
        "value_invalid__still_with_motion",
        "value-invalid",
        "a scenario setting the motion of a reading it stills",
    ),
    ("value_invalid__tolerance_not_setpoint", "value-invalid", "`tolerance` on a non-setpoint"),
    ("value_invalid__tolerance_non_float", "value-invalid", "`tolerance` on a non-float"),
    ("value_invalid__tolerance_no_unit", "value-invalid", "`tolerance` on a channel with no unit"),
    (
        "value_invalid__tolerance_pair_no_unit",
        "value-invalid",
        "a tolerance whose pair states no unit",
    ),
    ("value_invalid__tolerance_both_terms", "value-invalid", "a `tolerance` stating both terms"),
    ("value_invalid__tolerance_not_finite", "value-invalid", "a `tolerance` not finite"),
    (
        "value_invalid__tolerance_relative_without_nominal",
        "value-invalid",
        "a relative `tolerance` on a setpoint without a seed `start`",
    ),
    (
        "value_invalid__tolerance_on_further_address",
        "value-invalid",
        "`tolerance` on a further address of a wiring record",
    ),
    ("value_invalid__enum_bounds", "value-invalid", "enum bounds"),
    ("value_invalid__linear_wired", "value-invalid", "`linear` inputs wired"),
    ("value_invalid__linear_cyclic", "value-invalid", "`linear` inputs cyclic"),
    ("value_invalid__linear_nominal", "value-invalid", "`linear` with `start`"),
    ("value_invalid__linear_non_float", "value-invalid", "`linear` on a non-float"),
    ("value_invalid__drift_period", "value-invalid", "`drift.period_s` <= 0"),
    (
        "value_invalid__limit_bounds_non_numeric",
        "value-invalid",
        "limit `min/max/max_step` on a non-numeric channel",
    ),
    ("value_invalid__clamp_order", "value-invalid", "`clamp` lo > hi"),
    ("value_invalid__clamp_non_float", "value-invalid", "`clamp` on a non-float"),
    ("value_invalid__channel_fault_role", "value-invalid", "a channel fault on a role it skips"),
    ("value_invalid__channel_fault_word", "value-invalid", "a channel fault word not in the table"),
    (
        "value_invalid__archiver_days_ago_negative",
        "value-invalid",
        "archiver event `at_when.days_ago` negative",
    ),
    (
        "value_invalid__archiver_time_offset",
        "value-invalid",
        "archiver event time with a timezone offset",
    ),
    (
        "value_invalid__responds_status_type",
        "value-invalid",
        "`responds` on a float or waveform status",
    ),
    ("value_invalid__responds_for_s", "value-invalid", "`responds.for_s` not > 0"),
    (
        "value_invalid__responds_value_type",
        "value-invalid",
        "`responds.value` not of its channel's type",
    ),
    ("seed_invalid__nominal_out_of_band", "behaviour-invalid", "nominal out of band"),
    ("seed_invalid__nominal_wired", "behaviour-invalid", "nominal on a wired channel"),
    ("seed_invalid__motion_on_setpoint", "behaviour-invalid", "noise/drift on a setpoint"),
    (
        "seed_invalid__relative_noise_without_nominal",
        "behaviour-invalid",
        "a relative `noise` on a seed without a `start`",
    ),
    (
        "seed_invalid__seed_beyond_tolerance",
        "behaviour-invalid",
        "a readback's motion beyond its setpoint's tolerance",
    ),
    ("seed_invalid__paired_seed", "behaviour-invalid", "paired seed disagrees"),
    ("seed_invalid__int_nominal", "behaviour-invalid", "non-integral nominal on an int channel"),
    ("seed_invalid__int_override", "behaviour-invalid", "non-integral override on an int channel"),
    ("seed_invalid__override_out_of_band", "behaviour-invalid", "a scenario override out of band"),
    (
        "seed_invalid__override_locked",
        "behaviour-invalid",
        "a scenario override on a locked setpoint",
    ),
    (
        "seed_invalid__override_wired_output",
        "behaviour-invalid",
        "a scenario override on a channel any model wires as output",
    ),
    ("seed_invalid__error_out_of_range", "behaviour-invalid", "an error out of range"),
    ("seed_invalid__responds_wired", "behaviour-invalid", "`responds` on a wired channel"),
    (
        "seed_invalid__responds_without_idle",
        "behaviour-invalid",
        "`responds` on a status that states no `idle`",
    ),
    (
        "seed_invalid__responds_beside_own_value",
        "behaviour-invalid",
        "`responds` beside `start` or a value of the seed's own",
    ),
    (
        "seed_invalid__responds_to_further_address",
        "behaviour-invalid",
        "`responds.to` naming a further address of a wiring record",
    ),
    (
        "seed_invalid__responds_to_no_command",
        "behaviour-invalid",
        "`responds.to` naming no command",
    ),
    (
        "seed_invalid__responds_to_other_status",
        "behaviour-invalid",
        "`responds.to` naming a command paired with another channel",
    ),
    (
        "seed_invalid__responds_value_missing",
        "behaviour-invalid",
        "`responds` without `value` on a status not of two labels",
    ),
    ("seed_invalid__responds_value_idle", "behaviour-invalid", "`responds.value` equal to `idle`"),
    ("seed_invalid__momentary_wired", "behaviour-invalid", "`momentary` on a wired channel"),
    (
        "seed_invalid__momentary_no_command",
        "behaviour-invalid",
        "`momentary` on a channel that is no command",
    ),
    (
        "seed_invalid__momentary_beside_own_value",
        "behaviour-invalid",
        "`momentary` beside `responds` or a value of the seed's own",
    ),
    (
        "value_invalid__momentary_type",
        "value-invalid",
        "`momentary` on a string or waveform command",
    ),
    ("value_invalid__momentary_for_s", "value-invalid", "`momentary.for_s` not > 0"),
    (
        "value_invalid__machine_state_limit",
        "value-invalid",
        "machine_state.yaml `limit` on a channel that is not numeric",
    ),
    (
        "value_invalid__machine_state_array",
        "value-invalid",
        "machine_state.yaml listing a waveform channel",
    ),
    (
        "seed_missing__band_excludes_zero",
        "behaviour-missing",
        "an unseeded setpoint whose limits band excludes 0",
    ),
    ("limit_invalid__writable", "limit-invalid", "writable on a non-setpoint"),
    ("limit_invalid__int_bound", "limit-invalid", "non-integral bound on an int channel"),
    (
        "limit_invalid__writable_without_bounds",
        "limit-invalid",
        "writable on a numeric setpoint without both bounds",
    ),
    (
        "place_conflict__imported_place",
        "place-conflict",
        "an imported place contradicting its span",
    ),
    ("place_conflict__stated_s", "place-conflict", "a wired device's stated s off its deck"),
    (
        "place_conflict__stated_model",
        "place-conflict",
        "a wired device's stated model not its wiring's",
    ),
    ("place_conflict__s_outside_deck", "place-conflict", "a stated s outside a single-pass deck"),
    ("span_invalid__overlap", "span-invalid", "overlapping spans"),
    ("span_invalid__marker_absent", "span-invalid", "a marker absent"),
    ("span_invalid__marker_not_unique", "span-invalid", "a marker not unique"),
    ("span_invalid__no_deck", "span-invalid", "no deck"),
    ("wiring_conflict__device_two_models", "wiring-conflict", "a device wired in two models"),
    ("wiring_conflict__address_twice", "wiring-conflict", "an address wired twice"),
    (
        "wiring_conflict__address_twice_on_device",
        "wiring-conflict",
        "an address on a device wired twice",
    ),
    (
        "wiring_conflict__repeated_element",
        "wiring-conflict",
        "a wired `element` repeated in its deck",
    ),
    (
        "wiring_conflict__repeated_first_slice",
        "wiring-conflict",
        "a wired first slice repeated in its deck",
    ),
    (
        "wiring_conflict__repeated_later_slice",
        "wiring-conflict",
        "a wired later slice repeated in its deck",
    ),
    (
        "wiring_conflict__repeated_readback",
        "wiring-conflict",
        "a wired readback element repeated in its deck",
    ),
    ("engine_missing__no_plugin", "engine-missing", "no plug-in"),
    ("engine_invalid__single_pass_twiss", "engine-invalid", "`single_pass` without `twiss_in`"),
    ("engine_invalid__twiss_length", "engine-invalid", "wrong `twiss_in` length"),
    ("engine_invalid__periodic_twiss", "engine-invalid", "`twiss_in` on a periodic model"),
    (
        "engine_invalid__single_pass_tunes",
        "engine-invalid",
        "a tune or chromaticity record wired to a `single_pass` model",
    ),
    (
        "engine_invalid__frozen_cavity",
        "engine-invalid",
        "periodic deck with an `RFCavity` whose `longt_motion` is False",
    ),
    ("engine_invalid__repeated_monitors", "engine-invalid", "repeated monitor names"),
    (
        "engine_invalid__imported_frozen_cavity",
        "engine-invalid",
        "an imported periodic deck with an `RFCavity` whose `longt_motion` is False",
    ),
    (
        "engine_invalid__imported_repeated_monitors",
        "engine-invalid",
        "repeated monitor names in an imported deck",
    ),
    ("engine_invalid__missing_element", "engine-invalid", "`locate` of an unknown `element`"),
    (
        "engine_invalid__imported_missing_element",
        "engine-invalid",
        "`locate` of an unknown `element` in an imported deck",
    ),
    (
        "engine_invalid__missing_first_slice",
        "engine-invalid",
        "`locate` of an unknown first slice",
    ),
    (
        "engine_invalid__missing_later_slice",
        "engine-invalid",
        "`locate` of an unknown later slice",
    ),
    (
        "engine_invalid__missing_readback",
        "engine-invalid",
        "`locate` of an unknown readback element",
    ),
    (
        "engine_invalid__table_without_inverse",
        "engine-invalid",
        "a calibration table without `inverse` on a setpoint",
    ),
    ("engine_invalid__linear_gain_zero", "engine-invalid", "a linear gain of 0 on a setpoint"),
    (
        "engine_invalid__non_float_wired",
        "engine-invalid",
        "a non-float channel wired to an engine-pyat model",
    ),
    (
        "engine_invalid__monitor_table_without_inverse",
        "engine-invalid",
        "a calibration table without `inverse` on a monitor",
    ),
    (
        "engine_invalid__monitor_linear_gain_zero",
        "engine-invalid",
        "a linear gain of 0 on a monitor",
    ),
    ("model_conflict__texture", "model-conflict", "a layer declares a model named texture"),
    (
        "model_conflict__status_address",
        "model-conflict",
        "a facility channel equals a status address",
    ),
    (
        "view_unsupported__in_context_no_channel",
        "view-unsupported",
        "an in_context selection with no channel",
    ),
    (
        "view_unsupported__hierarchical_meta_key",
        "view-unsupported",
        "a hierarchical tree key beginning with `_`",
    ),
    (
        "view_unsupported__hierarchical_shared_leaf_key",
        "view-unsupported",
        "two channels of one device on one hierarchical leaf key",
    ),
    (
        "view_unsupported__hierarchical_two_level_words",
        "view-unsupported",
        "two level words at one depth among channel-holding places",
    ),
    (
        "view_unsupported__middle_layer_no_groups",
        "view-unsupported",
        "a middle_layer selection with no group and no classed device",
    ),
    (
        "view_unsupported__middle_layer_meta_key",
        "view-unsupported",
        "a middle-layer System or Family key beginning with `_`",
    ),
    (
        "view_unsupported__middle_layer_schema_key",
        "view-unsupported",
        "a top place whose id is `schema`",
    ),
    (
        "view_unsupported__middle_layer_shared_field_key",
        "view-unsupported",
        "an address equal to the signal of another channel's Field in one Family",
    ),
    ("profile_invalid__mirrored_facility_file", "profile-invalid", "`project/facility.json`"),
    (
        "profile_invalid__mirrored_simulator_view",
        "profile-invalid",
        "`project/data/simulator/x.json`",
    ),
    (
        "profile_invalid__mirrored_facts_view",
        "profile-invalid",
        "`project/data/facility_facts.json`",
    ),
    (
        "profile_invalid__mirrored_channel_finder_view",
        "profile-invalid",
        "`project/data/channel_finder/in_context.json`",
    ),
    (
        "profile_invalid__mirrored_graph_view",
        "profile-invalid",
        "`project/data/graph/facility.ttl`",
    ),
    (
        "profile_invalid__mirrored_limits",
        "profile-invalid",
        "`project/data/channel_limits.json`",
    ),
    (
        "profile_invalid__unknown_served_model",
        "profile-invalid",
        "`simulation.models` names a model the facility file lacks",
    ),
    (
        "profile_invalid__render_served_models",
        "profile-invalid",
        "a render on a VA target sets `simulation.models`",
    ),
    ("profile_invalid__tier", "profile-invalid", "a profile `tier` field"),
    (
        "profile_invalid__simulation_tick_s",
        "profile-invalid",
        "a `simulation.tick_s` at or below zero",
    ),
    (
        "profile_invalid__simulation_fast_tick_s",
        "profile-invalid",
        "a `simulation.fast_tick_s` at or below zero",
    ),
    (
        "profile_invalid__default_scenarios_not_a_list",
        "profile-invalid",
        "a `simulation.default_scenarios` that is not a list",
    ),
    (
        "profile_invalid__default_scenarios_entry_not_a_string",
        "profile-invalid",
        "a `simulation.default_scenarios` entry that is not a string",
    ),
    (
        "profile_invalid__default_scenarios_entry_empty",
        "profile-invalid",
        "an empty `simulation.default_scenarios` entry",
    ),
    (
        "profile_invalid__limits_database_path",
        "profile-invalid",
        "a profile-stated `control_system.limits_checking.database_path`",
    ),
    (
        "profile_invalid__per_type_limits_database_path",
        "profile-invalid",
        "a per-type `limits_checking.database_path`",
    ),
    (
        "profile_invalid__served_probe_channel",
        "profile-invalid",
        "a served block's `probe_channel` the facility file does not hold",
    ),
    (
        "profile_invalid__freshness_channel",
        "profile-invalid",
        "a stated `va_archiver.freshness_channel` the facility file does not hold",
    ),
    (
        "profile_invalid__default_scenarios",
        "profile-invalid",
        "a stated `simulation.default_scenarios` name the facility file does not hold",
    ),
    (
        "profile_invalid__approval_hook_not_selected",
        "profile-invalid",
        "a guarded tool put to a human while the profile does not select the `approval` hook",
    ),
    (
        "machine_missing__no_identity",
        "machine-missing",
        "a `machine:` root holding no `identity.yaml`",
    ),
    (
        "machine_restated__deployment_record",
        "machine-restated",
        "a mounted deployment's `facility/` restating a machine file",
    ),
)

#: Each case: the tree that breaks the rule, and the one line it stops with.
CASES: dict[str, tuple[Callable[[], Tree], str]] = {
    "source_invalid__pydantic_failure": (
        _plain(append("records/channels.yaml", {"id": "T", "value_type": "complex"})),
        (
            "facility: source-invalid: path channels.3.value_type — records/channels.yaml: input "
            "should be 'float', 'int', 'bool', 'enum', 'string' or 'waveform'; fix: correct "
            "`value_type` in records/channels.yaml"
        ),
    ),
    "source_invalid__unknown_key": (
        _plain(update("records/devices.yaml", 0, kind="magnet")),
        (
            "facility: source-invalid: device SR/Q1 — unknown key `kind`; fix: remove `kind` from "
            "records/devices.yaml"
        ),
    ),
    "source_invalid__group_signals": (
        _plain(
            put(
                "records/groups.yaml",
                [{"id": "QUADS", "members": ["SR/Q1"], "signals": {"SP": "x"}}],
            )
        ),
        (
            "facility: source-invalid: group QUADS — unknown key `signals`; fix: remove "
            "`signals` from records/groups.yaml"
        ),
    ),
    "source_invalid__on_both_kinds": (
        _plain(
            append("records/places.yaml", {"id": "SR"}),
            update("records/channels.yaml", 2, on={"device": "SR/BPM1", "place": "SR"}),
        ),
        (
            "facility: source-invalid: channel BPM1:X — `on` names both a device and a place; "
            "fix: keep one of `device` and `place` in records/channels.yaml"
        ),
    ),
    "source_invalid__list_row_device_and_place": (
        _plain(
            append("records/places.yaml", {"id": "SR"}),
            append(
                "imported/list/channels.yaml",
                {"id": "BPM1:Y", "on": {"device": "SR/BPM1", "place": "SR"}},
            ),
        ),
        (
            "facility: source-invalid: channel BPM1:Y — `on` names both a device and a place; "
            "fix: keep one of `device` and `place` in imported/list/channels.yaml"
        ),
    ),
    "source_invalid__identity_code": (
        _plain(put("identity.yaml", {"code": "9lives"})),
        (
            "facility: source-invalid: path identity.yaml.code — code '9lives' does not match "
            "[A-Za-z_][A-Za-z0-9_]*; fix: rename the code"
        ),
    ),
    "source_invalid__model_name": (
        _plain(put("simulation/models.yaml", [{**NO_DECK, "name": "optics-1"}])),
        (
            "facility: source-invalid: model optics-1 — the name does not match "
            "[A-Za-z_][A-Za-z0-9_]*; fix: rename the model"
        ),
    ),
    "source_invalid__model_names_casefold": (
        _plain(
            put("simulation/models.yaml", [NO_DECK]),
            put(MML_MODELS, [{"name": "Optics", "engine": "pyat"}]),
        ),
        (
            "facility: source-invalid: model Optics — model names Optics, optics differ only in "
            "case; fix: use one spelling"
        ),
    ),
    "source_invalid__computed_slot": (
        _plain(update("records/devices.yaml", 0, ordinalInPlace=1)),
        (
            "facility: source-invalid: device SR/Q1 — `ordinalInPlace` is computed by the build; "
            "fix: remove `ordinalInPlace` from records/devices.yaml"
        ),
    ),
    "source_invalid__bare_noise": (
        _plain(seeds(**{"BPM1:X": {"noise": 0.1}})),
        (
            "facility: source-invalid: path channels.0.simulation.noise — simulation/behaviours.yaml: input "
            "should be a valid dictionary or instance of Noise; fix: correct `noise` in simulation/behaviours.yaml"
        ),
    ),
    "source_invalid__seed_noise_abs": (
        _plain(seeds(**{"BPM1:X": {"noise": {"noise_abs": 0.1}}})),
        (
            "facility: source-invalid: path channels.0.simulation.noise.noise_abs — simulation/behaviours.yaml: "
            "extra inputs are not permitted; fix: remove `noise_abs` from simulation/behaviours.yaml"
        ),
    ),
    "source_invalid__machine_state_kind": (
        _plain(put("machine_state.yaml", [{"channel": "Q1:SP", "kind": "knob"}])),
        (
            "facility: source-invalid: channel Q1:SP — machine_state.yaml `kind`: input should "
            "be 'setting', 'switch' or 'reading'; fix: correct `kind` in machine_state.yaml"
        ),
    ),
    "source_invalid__machine_state_twice": (
        _plain(
            put(
                "machine_state.yaml",
                [{"channel": "Q1:SP"}, {"channel": "Q1:RB"}, {"channel": "Q1:SP"}],
            )
        ),
        (
            "facility: source-invalid: channel Q1:SP — machine_state.yaml lists the channel "
            "twice (entries 0 and 2); fix: keep one entry for Q1:SP"
        ),
    ),
    "source_invalid__machine_state_limit": (
        _plain(put("machine_state.yaml", [{"channel": "Q1:SP", "limit": {"absolute": 0}}])),
        (
            "facility: source-invalid: channel Q1:SP — machine_state.yaml `limit.absolute` is 0, "
            "not a number greater than 0; fix: write `limit: {absolute: <x>}` or "
            "`limit: {relative: <fraction>}`"
        ),
    ),
    "layer_conflict__map_slot": (
        _plain(
            put(
                "simulation/models.yaml",
                [{**NO_DECK, "settings": {"pyat": {"solve": "single_pass"}}}],
            ),
            put(
                MML_MODELS,
                [{"name": "optics", "settings": {"pyat": {"twiss_in": {"beta": [1.0, 1.0]}}}}],
            ),
        ),
        (
            "facility: layer-conflict: model optics — `settings` differs: authored={pyat: {solve: "
            "single_pass}}; mml={pyat: {twiss_in: {beta: [1.0, 1.0]}}}; fix: add a `set` fix for "
            "`settings` to provenance/fixes.yaml"
        ),
    ),
    "layer_conflict__on": (
        _plain(
            append("records/places.yaml", {"id": "SR"}),
            put(MML_CHANNELS, [{"id": "BPM1:X", "on": {"place": "SR"}}]),
        ),
        (
            "facility: layer-conflict: channel BPM1:X — `on` differs: authored={device: SR/BPM1}; "
            "mml={place: SR}; fix: add a `set` fix for `on` to provenance/fixes.yaml"
        ),
    ),
    "layer_duplicate__id_twice": (
        _plain(append("records/devices.yaml", {"id": "SR/Q1", "class": QUAD})),
        (
            "facility: layer-duplicate: device SR/Q1 — layer authored states it twice "
            "(records/devices.yaml, records/devices.yaml); fix: keep one record per id in layer "
            "authored"
        ),
    ),
    "fix_missing__no_target": (
        _plain(fixes({"op": "drop", "kind": "device", "id": "SR/Q9", "why": "gone"})),
        (
            "facility: fix-missing: device SR/Q9 — no device SR/Q9 exists; fix: remove the fix "
            "from provenance/fixes.yaml"
        ),
    ),
    "fix_stale__was": (
        _plain(
            put(MML_CHANNELS, [{"id": "BPM1:X", "unit": "mm"}]),
            fixes(
                {
                    "op": "set",
                    "kind": "channel",
                    "id": "BPM1:X",
                    "fields": {"unit": "um"},
                    "was": {"unit": {"mml": "m"}},
                    "why": "The export rounds the unit.",
                }
            ),
        ),
        (
            "facility: fix-stale: channel BPM1:X — `was` does not match the layers; fix: replace "
            "the fix with {fields: {unit: um}, id: 'BPM1:X', kind: channel, op: set, was: {unit: "
            "{mml: mm}}, why: The export rounds the unit.}"
        ),
    ),
    "fix_duplicate__two_fixes": (
        _plain(
            put(MML_CHANNELS, [{"id": "BPM1:X", "unit": "mm"}]),
            fixes(
                {"op": "drop", "kind": "channel", "id": "BPM1:X", "why": "a"},
                {
                    "op": "set",
                    "kind": "channel",
                    "id": "BPM1:X",
                    "fields": {"unit": "um"},
                    "was": {"unit": {"mml": "mm"}},
                    "why": "b",
                },
            ),
        ),
        (
            "facility: fix-duplicate: channel BPM1:X — provenance/fixes.yaml has `drop` and `set` for it; "
            "fix: keep one fix per record in provenance/fixes.yaml"
        ),
    ),
    "fix_computed__set": (
        _plain(
            put("imported/mml/devices.yaml", [{"id": "SR/Q1", "class": QUAD}]),
            fixes(
                {
                    "op": "set",
                    "kind": "device",
                    "id": "SR/Q1",
                    "fields": {"ordinalInModel": 1},
                    "why": "x",
                }
            ),
        ),
        (
            "facility: fix-computed: device SR/Q1 — `set` names `ordinalInModel`, which the build "
            "computes; fix: remove `ordinalInModel` from the fix"
        ),
    ),
    "fix_authored__authored_only": (
        _plain(
            fixes(
                {
                    "op": "set",
                    "kind": "device",
                    "id": "SR/BPM1",
                    "fields": {"description": "the first BPM"},
                    "why": "x",
                }
            ),
        ),
        (
            "facility: fix-authored: device SR/BPM1 — `set` targets a record only authored "
            "sources state; fix: edit facility/records/devices.yaml"
        ),
    ),
    "fix_referenced__device": (
        _plain(
            put("imported/mml/devices.yaml", [{"id": "SR/BPM1", "class": BPM}]),
            fixes({"op": "drop", "kind": "device", "id": "SR/BPM1", "why": "x"}),
        ),
        (
            "facility: fix-referenced: device SR/BPM1 — `drop` leaves 1 referrer(s): channel "
            "BPM1:X (on); fix: drop or re-point each referrer by a fix"
        ),
    ),
    "fix_referenced__model": (
        _plain(
            put(MML_MODELS, [{"name": "optics", "engine": "pyat", "wiring": []}]),
            put(
                "records/places.yaml",
                [{"id": "SR", "span": {"model": "optics", "from_marker": "M"}}],
            ),
            fixes({"op": "drop", "kind": "model", "id": "optics", "why": "x"}),
        ),
        (
            "facility: fix-referenced: model optics — `drop` leaves 1 referrer(s): place SR "
            "(span); fix: drop or re-point each referrer by a fix"
        ),
    ),
    "fix_referenced__group": (
        _plain(
            put(MML_MODELS, [{"name": "optics", "engine": "pyat", "wiring": []}]),
            put("imported/mml/groups.yaml", [{"id": "SR/BPMS", "members": ["SR/BPM1"]}]),
            put(
                "simulation/measurement/optics.yaml",
                {"kinds": ["orm"], "groups": {"bpm": "SR/BPMS"}},
            ),
            fixes({"op": "drop", "kind": "group", "id": "SR/BPMS", "why": "x"}),
        ),
        (
            "facility: fix-referenced: group SR/BPMS — `drop` leaves 1 referrer(s): "
            "simulation/measurement/optics.yaml (groups); fix: drop or re-point each referrer by a fix"
        ),
    ),
    "reference_missing__on_device": (
        _plain(update("records/channels.yaml", 2, on={"device": "SR/BPM9"})),
        (
            "facility: reference-missing: channel BPM1:X — records/channels.yaml `on.device` "
            "names device SR/BPM9, which does not exist; fix: add device SR/BPM9 or correct "
            "`on.device`"
        ),
    ),
    "reference_missing__on_place": (
        _plain(update("records/channels.yaml", 2, on={"place": "SR"})),
        (
            "facility: reference-missing: channel BPM1:X — records/channels.yaml `on.place` names "
            "place SR, which does not exist; fix: add place SR or correct `on.place`"
        ),
    ),
    "reference_missing__pair": (
        _plain(
            append("records/channels.yaml", {"id": "Q2:SP", "role": "setpoint", "pair": "Q2:RB"})
        ),
        (
            "facility: reference-missing: channel Q2:SP — records/channels.yaml `pair` names "
            "channel Q2:RB, which does not exist; fix: add channel Q2:RB or correct `pair`"
        ),
    ),
    "reference_missing__endpoint_of": (
        _plain(update("records/channels.yaml", 2, endpoint_of=["SR/Q9"])),
        (
            "facility: reference-missing: channel BPM1:X — records/channels.yaml `endpoint_of` "
            "names device SR/Q9, which does not exist; fix: add device SR/Q9 or correct "
            "`endpoint_of`"
        ),
    ),
    "reference_missing__linear_input": (
        _plain(seeds(**{"BPM1:X": {"linear": {"Q9:SP": 1.0}}})),
        (
            "facility: reference-missing: channel BPM1:X — simulation/behaviours.yaml `simulation.linear` names "
            "channel Q9:SP, which does not exist; fix: add channel Q9:SP or correct "
            "`simulation.linear`"
        ),
    ),
    "reference_missing__responds_to": (
        _plain(commanded(state=responding(to="Q9:ON"))),
        (
            "facility: reference-missing: channel Q1:STATE — records/channels.yaml "
            "`simulation.responds.to` names channel Q9:ON, which does not exist; fix: add channel "
            "Q9:ON or correct `simulation.responds.to`"
        ),
    ),
    "reference_missing__group_member": (
        _plain(put("records/groups.yaml", [{"id": "SR/QUADS", "members": ["SR/Q9"]}])),
        (
            "facility: reference-missing: group SR/QUADS — records/groups.yaml `members` names "
            "device SR/Q9, which does not exist; fix: add device SR/Q9 or correct `members`"
        ),
    ),
    "reference_missing__wiring_address": (
        _plain(
            put(
                "simulation/models.yaml",
                [{**NO_DECK, "wiring": [{"inputs": [{"address": "Q9:SP"}], "element": "Q9"}]}],
            )
        ),
        (
            "facility: reference-missing: wiring optics/Q9:SP/Q9 — simulation/models.yaml `inputs.address` names "
            "channel Q9:SP, which does not exist; fix: add channel Q9:SP or correct `inputs.address`"
        ),
    ),
    "reference_missing__slice_device": (
        _plain(
            put(
                "simulation/models.yaml",
                [
                    {
                        **NO_DECK,
                        "wiring": [
                            {
                                "inputs": [{"address": "Q1:SP"}],
                                "slices": [{"element": "Q1A", "device": "SR/Q9"}],
                            }
                        ],
                    }
                ],
            )
        ),
        (
            "facility: reference-missing: wiring optics/SR/Q1/Q1A — simulation/models.yaml `slices.device` names "
            "device SR/Q9, which does not exist; fix: add device SR/Q9 or correct `slices.device`"
        ),
    ),
    "reference_missing__span_model": (
        _plain(
            put(
                "records/places.yaml",
                [{"id": "SR", "span": {"model": "optics", "from_marker": "M"}}],
            )
        ),
        (
            "facility: reference-missing: place SR — records/places.yaml `span.model` names model "
            "optics, which does not exist; fix: add model optics or correct `span.model`"
        ),
    ),
    "reference_missing__device_place": (
        _plain(update("records/devices.yaml", 0, place="SR")),
        (
            "facility: reference-missing: device SR/Q1 — records/devices.yaml `place` names place "
            "SR, which does not exist; fix: add place SR or correct `place`"
        ),
    ),
    "reference_missing__device_model": (
        _plain(update("records/devices.yaml", 0, model="Nope", s=1.0)),
        (
            "facility: reference-missing: device SR/Q1 — records/devices.yaml `model` names model "
            "Nope, which does not exist; fix: add model Nope or correct `model`"
        ),
    ),
    "reference_missing__place_parent": (
        _plain(put("records/places.yaml", [{"id": "SR/S01"}])),
        (
            "facility: reference-missing: place SR/S01 — records/places.yaml `id` names place SR, "
            "which does not exist; fix: add place SR or correct `id`"
        ),
    ),
    "reference_missing__seed_address": (
        _plain(seeds(**{"Q9:RB": {"start": 1.0}})),
        (
            "facility: reference-missing: seed Q9:RB — simulation/behaviours.yaml `address` names channel Q9:RB, "
            "which does not exist; fix: add channel Q9:RB or correct `address`"
        ),
    ),
    "reference_missing__limit_address": (
        _plain(limits({"address": "Q9:SP", "min_value": 0.0, "max_value": 1.0})),
        (
            "facility: reference-missing: limit Q9:SP — limits.yaml `records.address` names "
            "channel Q9:SP, which does not exist; fix: add channel Q9:SP or correct "
            "`records.address`"
        ),
    ),
    "reference_missing__machine_state_channel": (
        _plain(put("machine_state.yaml", [{"channel": "Q9:SP"}])),
        (
            "facility: reference-missing: channel Q9:SP — machine_state.yaml `channel` names "
            "channel Q9:SP, which does not exist; fix: add channel Q9:SP or correct `channel`"
        ),
    ),
    "reference_missing__override": (
        _plain(scenario("warm", {"overrides": {"Q9:SP": 1.0}})),
        (
            "facility: reference-missing: scenario warm — simulation/scenarios/warm.yaml `overrides` names "
            "channel Q9:SP, which does not exist; fix: add channel Q9:SP or correct `overrides`"
        ),
    ),
    "reference_missing__archiver": (
        _plain(scenario("warm", {"archiver": [{"channel": "Q9:RB"}]})),
        (
            "facility: reference-missing: scenario warm — simulation/scenarios/warm.yaml `archiver.channel` "
            "names channel Q9:RB, which does not exist; fix: add channel Q9:RB or correct "
            "`archiver.channel`"
        ),
    ),
    "reference_missing__error_location": (
        _plain(scenario("warm", {"errors": {"channels": {"Q9:RB": {"offset": 1.0}}}})),
        (
            "facility: reference-missing: scenario warm — simulation/scenarios/warm.yaml "
            "`errors.channels` names channel Q9:RB, which does not exist; fix: add channel Q9:RB or "
            "correct `errors.channels`"
        ),
    ),
    "reference_missing__couple": (
        _plain(scenario("warm", {"couple": {"Q9:RB": [{"driver": "d", "gain": 1.0}]}})),
        (
            "facility: reference-missing: scenario warm — simulation/scenarios/warm.yaml `couple` names "
            "channel Q9:RB, which does not exist; fix: add channel Q9:RB or correct `couple`"
        ),
    ),
    "reference_missing__noise": (
        _plain(scenario("warm", {"noise": {"Q9:RB": {"absolute": 0.1}}})),
        (
            "facility: reference-missing: scenario warm — simulation/scenarios/warm.yaml `noise` names "
            "channel Q9:RB, which does not exist; fix: add channel Q9:RB or correct `noise`"
        ),
    ),
    "reference_missing__attachment_file": (
        _plain(logged("warm", {"path": "plots/absent.png"})),
        (
            "facility: reference-missing: scenario warm — `logbook.E-1.attachments` names "
            "simulation/scenarios/warm/plots/absent.png, which does not exist; fix: add "
            "simulation/scenarios/warm/plots/absent.png or correct `logbook.E-1.attachments`"
        ),
    ),
    "reference_missing__measurement_model": (
        _plain(put("simulation/measurement/optics.yaml", {"kinds": ["orm"]})),
        (
            "facility: reference-missing: measurement optics — simulation/measurement/optics.yaml `file "
            "name` names model optics, which does not exist; fix: add model optics or correct "
            "`file name`"
        ),
    ),
    "reference_missing__measurement_group": (
        _plain(
            put("simulation/models.yaml", [NO_DECK]),
            put(
                "simulation/measurement/optics.yaml",
                {"kinds": ["orm"], "groups": {"bpm": "SR/BPMS"}},
            ),
        ),
        (
            "facility: reference-missing: measurement optics — simulation/measurement/optics.yaml "
            "`groups.bpm` names group SR/BPMS, which does not exist; fix: add group SR/BPMS or "
            "correct `groups.bpm`"
        ),
    ),
    "reference_missing__measurement_instrument": (
        _plain(
            put("simulation/models.yaml", [NO_DECK]),
            put(
                "simulation/measurement/optics.yaml",
                {"kinds": ["orm"], "instruments": {"rf": "RF:FREQ"}},
            ),
        ),
        (
            "facility: reference-missing: measurement optics — simulation/measurement/optics.yaml "
            "`instruments.rf` names channel RF:FREQ, which does not exist; fix: add channel "
            "RF:FREQ or correct `instruments.rf`"
        ),
    ),
    "reference_missing__measurement_kind_member": (
        _deck(
            put(GROUPS_FILE, [QUAD_GROUP]),
            put(
                "simulation/measurement/SR.yaml",
                {"kinds": ["trm"], "groups": {"quad": "SR/Q"}, **TRM_STEP},
            ),
        ),
        (
            "facility: reference-missing: measurement SR — kind trm needs `instruments.tune`, "
            "which the file does not name; fix: name `instruments.tune`, or remove trm from "
            "`kinds`"
        ),
    ),
    "reference_missing__measurement_unwired": (
        _deck(
            put(GROUPS_FILE, [QUAD_GROUP]),
            put(
                "simulation/measurement/SR.yaml",
                {
                    "kinds": ["trm"],
                    "groups": {"quad": "SR/Q"},
                    "instruments": {"tune": "LQ:SP"},
                    **TRM_STEP,
                },
            ),
        ),
        (
            "facility: reference-missing: measurement SR — kind trm needs `instruments.tune`; "
            "model SR does not wire LQ:SP; fix: wire LQ:SP in model SR, or name a channel it "
            "wires as `instruments.tune`"
        ),
    ),
    "reference_missing__measurement_single_pass": (
        _deck(put("simulation/measurement/LINE.yaml", {"kinds": ["trm"], **TRM_STEP})),
        (
            "facility: reference-missing: measurement LINE — kind trm needs a periodic solve; "
            "model LINE solves single_pass; fix: remove trm from `kinds`; a single_pass model "
            "allows orm alone"
        ),
    ),
    "reference_missing__relation_subject": (
        _deck(put("records/relations.yaml", [_powered("qf-power", subject={"device": "SR/Q9"})])),
        (
            "facility: reference-missing: relation qf-power — records/relations.yaml "
            "`subject.device` names device SR/Q9, which does not exist; fix: add device SR/Q9 "
            "or correct `subject.device`"
        ),
    ),
    "reference_missing__relation_object": (
        _deck(put("records/relations.yaml", [_powered("qf-power", object={"place": "SR/S09"})])),
        (
            "facility: reference-missing: relation qf-power — records/relations.yaml "
            "`object.place` names place SR/S09, which does not exist; fix: add place SR/S09 or "
            "correct `object.place`"
        ),
    ),
    "reference_missing__relation_source": (
        _deck(
            put("provenance/documents.yaml", _DOCUMENTS),
            put("records/relations.yaml", [_powered("qf-power", source={"document": "spec-9"})]),
        ),
        (
            "facility: reference-missing: relation qf-power — records/relations.yaml "
            "`source.document` names document spec-9, which does not exist; fix: add document "
            "spec-9 or correct `source.document`"
        ),
    ),
    "reference_missing__citation_document": (
        _deck(
            put("provenance/documents.yaml", _DOCUMENTS),
            update("records/devices.yaml", 0, citations=[{"document": "spec-9"}]),
        ),
        (
            "facility: reference-missing: device SR/QF — records/devices.yaml "
            "`citations.document` names document spec-9, which does not exist; fix: add "
            "document spec-9 or correct `citations.document`"
        ),
    ),
    "reference_missing__scheme_name_source": (
        _deck(
            put("provenance/documents.yaml", _DOCUMENTS),
            update(
                "records/devices.yaml",
                0,
                scheme_names=[{"name": "QF1", "scheme": "lattice", "source": {"document": "x"}}],
            ),
        ),
        (
            "facility: reference-missing: device SR/QF — records/devices.yaml "
            "`scheme_names.source.document` names document x, which does not exist; fix: add "
            "document x or correct `scheme_names.source.document`"
        ),
    ),
    "relation_invalid__end_no_kind": (
        _deck(put("records/relations.yaml", [_powered("qf-power", subject={"port": "IN"})])),
        (
            "facility: relation-invalid: relation qf-power — `subject` names no device, place or "
            "group; fix: name one of `device`, `place`, `group` in `subject`"
        ),
    ),
    "relation_invalid__end_two_kinds": (
        _deck(
            put(
                "records/relations.yaml",
                [_powered("qf-power", subject={"device": "SR/QF", "place": "SR"})],
            )
        ),
        (
            "facility: relation-invalid: relation qf-power — `subject` names more than one of "
            "device, place, group; fix: keep one of `device`, `place`, `group` in `subject`"
        ),
    ),
    "relation_invalid__unit_off_place": (
        _deck(
            put(
                "records/relations.yaml",
                [_powered("qf-power", object={"device": "SR/BPM1", "unit": 2})],
            )
        ),
        (
            "facility: relation-invalid: relation qf-power — `object` gives `unit` on an end "
            "that names no place; fix: drop `unit` from `object`, or name the place it counts in"
        ),
    ),
    "relation_invalid__kind_not_allowed": (
        _deck(put("records/relations.yaml", [_powered("qf-in-sr", type="located_in")])),
        (
            "facility: relation-invalid: relation qf-in-sr — `object` names a device; "
            "located_in allows place there; fix: name a place as the object of located_in"
        ),
    ),
    "relation_invalid__inferred_no_rule": (
        _deck(put("records/relations.yaml", [_powered("qf-power", basis="inferred")])),
        (
            "facility: relation-invalid: relation qf-power — `basis` is inferred and `rule` is "
            "missing; fix: name the rule that derived the claim in `rule`, or drop "
            "`basis: inferred`"
        ),
    ),
    "relation_invalid__missing_medium": (
        _deck(put("records/relations.yaml", [_powered("qf-water", type="supplied_by")])),
        (
            "facility: relation-invalid: relation qf-water — supplied_by gives no "
            "`attributes.medium`; fix: state the medium in `attributes.medium`"
        ),
    ),
    "relation_invalid__same_end": (
        _deck(put("records/relations.yaml", [_powered("qf-power", object={"device": "SR/QF"})])),
        (
            "facility: relation-invalid: relation qf-power — `subject` and `object` name the "
            "same end; fix: name two different ends, or tell them apart by `port`"
        ),
    ),
    "class_unknown__device_class": (
        _plain(update("records/devices.yaml", 0, **{"class": "Warp"})),
        (
            "facility: class-unknown: device SR/Q1 — class Warp is in neither the vocabulary nor "
            "vocabulary/classes.yaml; fix: use a vocabulary class or add it to vocabulary/classes.yaml"
        ),
    ),
    "class_unknown__parent": (
        _plain(put("vocabulary/classes.yaml", [{"class": "Septum2", "parent": "Warp"}])),
        (
            "facility: class-unknown: class Septum2 — vocabulary/classes.yaml `parent` Warp is neither a "
            "vocabulary class nor an earlier facility-added class; fix: name a vocabulary class "
            "or a class listed earlier in vocabulary/classes.yaml"
        ),
    ),
    "pair_invalid__pair_on_readback": (
        _plain(update("records/channels.yaml", 2, pair="Q1:RB")),
        (
            "facility: pair-invalid: channel BPM1:X — a `pair` on a readback channel; fix: remove "
            "`pair`; only a setpoint names its readback"
        ),
    ),
    "pair_invalid__pair_on_none": (
        _plain(append("records/channels.yaml", {"id": "T", "role": "none", "pair": "Q1:RB"})),
        (
            "facility: pair-invalid: channel T — a `pair` on a none channel; fix: remove `pair`; "
            "only a setpoint names its readback"
        ),
    ),
    "pair_invalid__type_mismatch": (
        _plain(
            update("records/channels.yaml", 0, signal="current_setpoint"),
            update("records/channels.yaml", 1, signal="current_readback", value_type="int"),
        ),
        (
            "facility: pair-invalid: channel Q1:SP — setpoint and pair Q1:RB differ in "
            "`value_type`; fix: give Q1:SP and Q1:RB the same `value_type`"
        ),
    ),
    "pair_invalid__unit_mismatch": (
        _plain(
            update("records/channels.yaml", 0, unit="A"),
            update("records/channels.yaml", 1, unit="mA"),
        ),
        (
            "facility: pair-invalid: channel Q1:SP — `unit` A differs from its pair Q1:RB's mA; "
            "fix: give Q1:SP and Q1:RB the same `unit`"
        ),
    ),
    "pair_invalid__element_and_slices": (
        _plain(
            put(
                "simulation/models.yaml",
                [
                    {
                        **NO_DECK,
                        "wiring": [
                            {
                                "inputs": [{"address": "Q1:SP"}],
                                "element": "Q1",
                                "slices": [{"element": "Q1"}],
                            }
                        ],
                    }
                ],
            )
        ),
        (
            "facility: pair-invalid: wiring optics/SR/Q1/Q1 — states both `element` and `slices`; "
            "fix: keep one of `element` and `slices`"
        ),
    ),
    "pair_invalid__weight_zero": (
        _plain(
            put(
                "simulation/models.yaml",
                [
                    {
                        **NO_DECK,
                        "wiring": [
                            {
                                "inputs": [{"address": "Q1:SP"}],
                                "slices": [{"element": "Q1", "weight": 0}],
                            }
                        ],
                    }
                ],
            )
        ),
        (
            "facility: pair-invalid: wiring optics/SR/Q1/Q1 — slice weight 0 is zero or not finite; "
            "fix: give every slice a finite, non-zero weight"
        ),
    ),
    "pair_invalid__weight_non_finite": (
        _plain(
            put(
                "simulation/models.yaml",
                [
                    {
                        **NO_DECK,
                        "wiring": [
                            {
                                "inputs": [{"address": "Q1:SP"}],
                                "slices": [{"element": "Q1", "weight": float("inf")}],
                            }
                        ],
                    }
                ],
            )
        ),
        (
            "facility: pair-invalid: wiring optics/SR/Q1/Q1 — slice weight inf is zero or not "
            "finite; fix: give every slice a finite, non-zero weight"
        ),
    ),
    "pair_invalid__factor_not_above_zero": (
        _plain(
            put(
                "simulation/models.yaml",
                [
                    {
                        **NO_DECK,
                        "wiring": [
                            {
                                "inputs": [{"address": "Q1:SP"}],
                                "slices": [{"element": "Q1", "factor": -1.0}],
                            }
                        ],
                    }
                ],
            )
        ),
        (
            "facility: pair-invalid: wiring optics/SR/Q1/Q1 — slice factor -1.0 is not a finite "
            "number above 0; fix: give the factor as what the magnet gives of its design, 1 as "
            "designed; a magnet wound the other way states a negative weight"
        ),
    ),
    "pair_invalid__endpoint_unnamed": (
        _plain(
            update("records/channels.yaml", 0, endpoint_of=["SR/BPM1"]),
            put("simulation/models.yaml", [NO_DECK]),
        ),
        (
            "facility: pair-invalid: wiring optics/SR/Q1/Q1 — `endpoint_of` device SR/BPM1 is named "
            "by no slice; fix: name each `endpoint_of` device in a slice, or remove it from "
            "`endpoint_of`"
        ),
    ),
    "command_invalid__bound_on_no_command": (
        _plain(update("records/channels.yaml", 0, timeout_s=1.0)),
        (
            "facility: command-invalid: channel Q1:SP — `timeout_s` on a channel that is no "
            "command; fix: remove `timeout_s`; only a command states how long one act may take"
        ),
    ),
    "command_invalid__bound_not_positive": (
        _plain(commanded(on={"timeout_s": 0})),
        (
            "facility: command-invalid: channel Q1:ON — `timeout_s` 0 is not a finite number > 0; "
            "fix: state `timeout_s` as the longest one act may take, in seconds"
        ),
    ),
    "command_invalid__bound_without_idle": (
        _plain(commanded(state={"idle": None})),
        (
            "facility: command-invalid: channel Q1:ON — `timeout_s` on a command whose status "
            "Q1:STATE states no `idle`; fix: state `idle` on Q1:STATE"
        ),
    ),
    "command_invalid__bound_on_own_pair": (
        _plain(commanded(on={"pair": "Q1:ON"}, state={"idle": None})),
        (
            "facility: command-invalid: channel Q1:ON — `timeout_s` on a command that is its own "
            "pair; fix: name the readback that reads the act as `pair`, and state `idle` on it"
        ),
    ),
    "command_invalid__idle_without_bound": (
        _plain(commanded(on={"timeout_s": None})),
        (
            "facility: command-invalid: channel Q1:ON — a command whose status Q1:STATE states "
            "`idle` states no `timeout_s`; fix: state `timeout_s` on Q1:ON"
        ),
    ),
    "command_invalid__idle_on_setpoint": (
        _plain(update("records/channels.yaml", 0, idle=0.0)),
        (
            "facility: command-invalid: channel Q1:SP — `idle` on a setpoint channel; fix: remove "
            "`idle`; only a readback a command pairs with states it"
        ),
    ),
    "command_invalid__idle_type": (
        _plain(commanded(state={"idle": "MAYBE"})),
        (
            "facility: command-invalid: channel Q1:STATE — `idle` of bool channel Q1:STATE is "
            "'MAYBE', not a label; fix: type `idle` by the channel: a label on a bool or enum "
            "channel, an integer on an int, a number on a float, text on a string; a waveform "
            "channel is never a status"
        ),
    ),
    "command_invalid__idle_on_waveform": (
        _plain(
            commanded(
                on={"timeout_s": None},
                state={"value_type": "waveform", "options": None, "shape": [3], "idle": 0},
            )
        ),
        (
            "facility: command-invalid: channel Q1:STATE — `idle` on waveform channel Q1:STATE; "
            "a waveform channel is never a status; fix: type `idle` by the channel: a label on a "
            "bool or enum channel, an integer on an int, a number on a float, text on a string; "
            "a waveform channel is never a status"
        ),
    ),
    "command_invalid__bound_on_waveform_status": (
        _plain(
            commanded(state={"value_type": "waveform", "options": None, "shape": [3], "idle": None})
        ),
        (
            "facility: command-invalid: channel Q1:ON — `timeout_s` on a command whose status "
            "Q1:STATE is a waveform channel; fix: pair Q1:ON with a status that is no waveform, "
            "or remove `timeout_s`"
        ),
    ),
    "command_invalid__idle_unpaired": (
        _plain(update("records/channels.yaml", 1, idle=0.0)),
        (
            "facility: command-invalid: channel Q1:RB — `idle` on a readback no command pairs "
            "with; fix: remove `idle`, or name Q1:RB as a command's `pair`"
        ),
    ),
    "command_invalid__idle_followed": (
        _plain(commanded(state={"simulation": {"follows": "Q1:ON"}})),
        (
            "facility: command-invalid: channel Q1:STATE — `follows` names Q1:ON on a status that "
            "states `idle`; a followed status holds each write to Q1:ON and never returns to "
            "`idle` by itself; fix: remove `follows`; a status that states `idle` is never followed"
        ),
    ),
    "command_invalid__confirm_on_bound": (
        _plain(commanded(), limits({"address": "Q1:ON", "writable": True, "confirm": True})),
        (
            "facility: command-invalid: limit Q1:ON — `confirm: true` on a command that states "
            "`timeout_s`; fix: remove `confirm`; the wait for Q1:STATE confirms the write"
        ),
    ),
    "command_invalid__on_further_address": (
        _deck(
            also("SR", 1, "RACK:QD:SP"),
            append(
                "records/channels.yaml",
                {
                    "id": "RACK:QD:SP",
                    "timeout_s": 2.0,
                    "on": {"device": "SR/QD"},
                },
            ),
        ),
        (
            "facility: command-invalid: channel RACK:QD:SP — `timeout_s` on RACK:QD:SP, which "
            "wiring record SR/SR/QD/QD.PolynomB[1] states under `also`; fix: state `timeout_s` on QD:SP only; it "
            "holds under each of its addresses"
        ),
    ),
    "command_invalid__confirm_on_further_address": (
        _injection(
            update("records/channels.yaml", 0, pair="INJ:SHOT:BUSY", timeout_s=2.0),
            update("records/channels.yaml", 13, idle=0.0),
            append("records/channels.yaml", {"id": "INJ:RACK:REQ"}),
            also("CHAIN", 0, "INJ:RACK:REQ"),
            limits(
                {
                    "address": "INJ:RACK:REQ",
                    "writable": True,
                    "min_value": 0,
                    "max_value": 1,
                    "confirm": True,
                },
            ),
        ),
        (
            "facility: command-invalid: limit INJ:RACK:REQ — `confirm: true` on a further "
            "address of a command that states `timeout_s`; fix: remove `confirm`; the wait for "
            "INJ:SHOT:BUSY confirms the write"
        ),
    ),
    "detector_invalid__acquire_without_results": (
        _plain(commanded(), update("records/devices.yaml", 0, acquire="Q1:ON")),
        (
            "facility: detector-invalid: device SR/Q1 — `acquire` without `results`; fix: state "
            "`acquire` and `results` together"
        ),
    ),
    "value_invalid__measurement_step_key": (
        _deck(
            put(GROUPS_FILE, [QUAD_GROUP]),
            put(
                "simulation/measurement/SR.yaml",
                {"kinds": ["trm"], "groups": {"quad": "SR/Q"}, "instruments": {"tune": "BPM1:X"}},
            ),
        ),
        (
            "facility: value-invalid: measurement SR — kind trm needs `quad_delta`, which the "
            "file does not state; fix: state `quad_delta`, or remove trm from `kinds`"
        ),
    ),
    "value_invalid__nominal_float": (
        _plain(seeds(**{"BPM1:X": {"start": "high"}})),
        (
            "facility: value-invalid: channel BPM1:X — `start` of channel BPM1:X: value 'high' "
            "is not a valid float: expected a finite int or float; fix: write a float value for "
            "`start`"
        ),
    ),
    "value_invalid__nominal_bool": (
        _plain(
            append(
                "records/channels.yaml", {"id": "T", "value_type": "bool", "options": ["OFF", "ON"]}
            ),
            seeds(T={"start": "MAYBE"}),
        ),
        (
            "facility: value-invalid: channel T — `start` of channel T: value 'MAYBE' is not a "
            "valid bool: label not in ['OFF', 'ON']; fix: write a bool value for `start`"
        ),
    ),
    "value_invalid__nominal_enum": (
        _plain(
            append(
                "records/channels.yaml",
                {"id": "T", "value_type": "enum", "options": ["A", "B", "C"]},
            ),
            seeds(T={"start": 5}),
        ),
        (
            "facility: value-invalid: channel T — `start` of channel T: value 5 is not a valid "
            "enum: index outside 0..2; fix: write a enum value for `start`"
        ),
    ),
    "value_invalid__nominal_string": (
        _plain(
            append("records/channels.yaml", {"id": "T", "value_type": "string"}),
            seeds(T={"start": 3}),
        ),
        (
            "facility: value-invalid: channel T — `start` of channel T: value 3 is not a valid "
            "string: expected a str; fix: write a string value for `start`"
        ),
    ),
    "value_invalid__nominal_waveform": (
        _plain(
            append("records/channels.yaml", {"id": "T", "value_type": "waveform", "shape": [3]}),
            seeds(T={"start": [1.0, 2.0]}),
        ),
        (
            "facility: value-invalid: channel T — `start` of channel T: value [1.0, 2.0] is not "
            "a valid waveform: expected 3 values for shape [3]; fix: write a waveform value for "
            "`start`"
        ),
    ),
    "value_invalid__override": (
        _plain(scenario("warm", {"overrides": {"BPM1:X": "high"}})),
        (
            "facility: value-invalid: scenario warm — `overrides.BPM1:X` of channel BPM1:X: value "
            "'high' is not a valid float: expected a finite int or float; fix: write a float "
            "value for `overrides.BPM1:X`"
        ),
    ),
    "value_invalid__error_not_a_map": (
        _plain(
            put("simulation/models.yaml", [NO_DECK]),
            scenario("warm", {"errors": {"channels": {"Q1:SP": 2.0}}}),
        ),
        (
            "facility: value-invalid: scenario warm — `errors.channels.Q1:SP` is 2.0, not a "
            "map of error fields; fix: state a start value under `overrides`, and an error as "
            "`{<field>: <value>}`"
        ),
    ),
    "value_invalid__error_field_unknown": (
        _deck(
            *monitor_axes(), scenario("warm", {"errors": {"channels": {"BPM1:X": {"tilt": 1.0}}}})
        ),
        (
            "facility: value-invalid: scenario warm — `errors.channels.BPM1:X.tilt` is not an "
            "error field of BPM1:X; fix: use one of gain, noise, offset, polarity"
        ),
    ),
    "value_invalid__error_field_value": (
        _deck(
            *monitor_axes(),
            scenario("warm", {"errors": {"channels": {"BPM1:X": {"offset": "high"}}}}),
        ),
        (
            "facility: value-invalid: scenario warm — `errors.channels.BPM1:X.offset`: value "
            "'high' is not a valid float: expected a finite int or float; fix: write a float "
            "value for `errors.channels.BPM1:X.offset`"
        ),
    ),
    "value_invalid__error_channel_unwired": (
        _deck(
            append("records/channels.yaml", {"id": "QF:RB", "on": {"device": "SR/QF"}}),
            scenario("warm", {"errors": {"channels": {"QF:RB": {"offset": 0.1}}}}),
        ),
        (
            "facility: value-invalid: scenario warm — `errors.channels.QF:RB` names QF:RB, which "
            "no model wires; fix: state an error on a channel a model wires; the value of a "
            "channel no model wires is an override, under `overrides`"
        ),
    ),
    "value_invalid__error_device_unwired": (
        _deck(
            append("records/devices.yaml", {"id": "SR/QX", "class": QUAD}),
            scenario("warm", {"errors": {"devices": {"SR/QX": {"dx": 1e-5}}}}),
        ),
        (
            "facility: value-invalid: scenario warm — `errors.devices.SR/QX` names device SR/QX, "
            "which has no lattice element a model wires; fix: state the error on a channel of the "
            "device under `errors.channels`, or wire the device's element"
        ),
    ),
    "value_invalid__error_place_two_models": (
        _deck(
            append("records/devices.yaml", {"id": "SR/LQ", "class": QUAD, "place": "SR"}),
            update("records/channels.yaml", 3, on={"device": "SR/LQ"}),
            scenario("warm", {"errors": {"elements": {"SR": {"QD": {"dx": 1e-5}}}}}),
        ),
        (
            "facility: value-invalid: scenario warm — `errors.elements.SR` names place SR, which "
            "leads to models LINE and SR; fix: name a place under it that leads to one model"
        ),
    ),
    "value_invalid__error_element_unknown": (
        _deck(scenario("warm", {"errors": {"elements": {"SR": {"QDD": {"dx": 1e-5}}}}})),
        (
            "facility: value-invalid: scenario warm — `errors.elements.SR.QDD.dx`: QDD carries "
            "no error of model SR; fix: name a lattice element of model SR that carries errors; "
            "closest: QD"
        ),
    ),
    "value_invalid__error_element_nothing_close": (
        _deck(scenario("warm", {"errors": {"elements": {"SR": {"ZZZZ": {"dx": 1e-5}}}}})),
        (
            "facility: value-invalid: scenario warm — `errors.elements.SR.ZZZZ.dx`: ZZZZ carries "
            "no error of model SR; fix: name a lattice element of model SR that carries errors"
        ),
    ),
    "value_invalid__error_on_monitor": (
        _deck(
            *monitor_axes(),
            scenario("warm", {"errors": {"elements": {"SR": {"BPM1": {"dx": 1e-5}}}}}),
        ),
        (
            "facility: value-invalid: scenario warm — `errors.elements.SR.BPM1.dx` is an element "
            "error on the monitor BPM1; fix: a monitor takes readout errors: `roll` on its device, "
            "the others on its readings under `errors.channels`"
        ),
    ),
    "value_invalid__error_target_twice": (
        _deck(
            scenario(
                "warm",
                {
                    "errors": {
                        "devices": {"SR/QD": {"dx": 1e-5}},
                        "elements": {"SR": {"QD": {"dy": 1e-5}}},
                    }
                },
            )
        ),
        (
            "facility: value-invalid: scenario warm — `errors.devices.SR/QD` and "
            "`errors.elements.SR.QD` both reach QD of model SR; fix: state the errors of QD once"
        ),
    ),
    "value_invalid__attachment_outside": (
        _plain(logged("warm", {"path": "../trend.png"})),
        (
            "facility: value-invalid: scenario warm — `logbook.E-1.attachments` path "
            "../trend.png leaves simulation/scenarios/warm/; fix: name a file inside simulation/scenarios/warm/"
        ),
    ),
    "value_invalid__attachment_picture_bytes": (
        _plain(
            logged("warm", {"path": "plots/trend.png"}),
            put("simulation/scenarios/warm/plots/trend.png", "not a picture\n"),
        ),
        (
            "facility: value-invalid: scenario warm — `logbook.E-1.attachments` path "
            "plots/trend.png does not hold .png image data; fix: replace "
            "simulation/scenarios/warm/plots/trend.png with a .png picture"
        ),
    ),
    "value_invalid__attachment_plot_suffix": (
        _plain(
            logged("warm", {"plot": "plots/trend.txt"}),
            put("simulation/scenarios/warm/plots/trend.txt", "{}\n"),
        ),
        (
            "facility: value-invalid: scenario warm — `logbook.E-1.attachments` plot "
            "plots/trend.txt is not a .json plot spec; fix: name a .json plot spec, or attach "
            "the picture as `path`"
        ),
    ),
    "value_invalid__roll_on_reading": (
        _deck(
            *monitor_axes(), scenario("warm", {"errors": {"channels": {"BPM1:Y": {"roll": 0.01}}}})
        ),
        (
            "facility: value-invalid: scenario warm — `errors.channels.BPM1:Y.roll` is not an "
            "error field of BPM1:Y; fix: state `roll` on the monitor's device: "
            "`errors.devices.SR/BPM1`"
        ),
    ),
    "value_invalid__options_presence": (
        _plain(update("records/channels.yaml", 2, options=["A", "B"])),
        (
            "facility: value-invalid: channel BPM1:X — a float channel carries `options`; fix: "
            "state `options` only on bool and enum channels, and `shape` only on waveforms and on "
            "a string channel that holds long text"
        ),
    ),
    "value_invalid__shape_presence": (
        _plain(append("records/channels.yaml", {"id": "T", "value_type": "waveform"})),
        (
            "facility: value-invalid: channel T — a waveform channel needs `shape`, a list of "
            "positive ints; fix: state `options` only on bool and enum channels, and `shape` only "
            "on waveforms and on a string channel that holds long text"
        ),
    ),
    "value_invalid__motion_non_float": (
        _plain(
            append("records/channels.yaml", {"id": "T", "value_type": "int"}),
            seeds(T={"noise": {"absolute": 1.0}}),
        ),
        (
            "facility: value-invalid: channel T — a int channel carries `noise`; motion, `clamp`, "
            "`linear` and `alarm_limits` apply to float channels only; fix: remove `noise`"
        ),
    ),
    "value_invalid__noise_both_terms": (
        _plain(seeds(**{"BPM1:X": {"start": 1.0, "noise": {"absolute": 0.1, "relative": 0.01}}})),
        (
            "facility: value-invalid: channel BPM1:X — `noise` states both `absolute` and "
            "`relative`; fix: write `noise: {absolute: <sigma>}` or `noise: {relative: "
            "<fraction>}`"
        ),
    ),
    "value_invalid__scenario_noise_abs": (
        _plain(scenario("warm", {"noise": {"BPM1:X": {"noise": 0.0, "noise_abs": 0.1}}})),
        (
            "facility: value-invalid: scenario warm — `noise.BPM1:X` states `noise`, `noise_abs`; "
            "fix: write `BPM1:X: {absolute: <sigma>}`"
        ),
    ),
    "value_invalid__scenario_noise_both_terms": (
        _plain(scenario("warm", {"noise": {"BPM1:X": {"absolute": 0.1, "relative": 0.01}}})),
        (
            "facility: value-invalid: scenario warm — `noise.BPM1:X` states both `absolute` and "
            "`relative`; fix: write `BPM1:X: {absolute: <sigma>}` or `BPM1:X: {relative: "
            "<fraction>}`"
        ),
    ),
    "value_invalid__still_shape": (
        _plain(scenario("warm", {"still": "everything"})),
        (
            "facility: value-invalid: scenario warm — `still` is 'everything', neither `all` "
            "nor a list of addresses and selections; fix: write `still: all` or a list of "
            "addresses and selections"
        ),
    ),
    "value_invalid__still_non_float": (
        _plain(
            append("records/channels.yaml", {"id": "T", "value_type": "int"}),
            scenario("warm", {"still": ["T"]}),
        ),
        (
            "facility: value-invalid: scenario warm — `still` lists T, a int channel; fix: "
            "remove T from `still`; only a float reading moves"
        ),
    ),
    "value_invalid__still_with_motion": (
        _plain(scenario("warm", {"still": "all", "noise": {"BPM1:X": {"absolute": 0.1}}})),
        (
            "facility: value-invalid: scenario warm — `noise.BPM1:X` sets the motion of a "
            "reading `still` stills; fix: a scenario either stills a reading or sets its motion"
        ),
    ),
    "value_invalid__tolerance_not_setpoint": (
        _plain(update("records/channels.yaml", 1, unit="A", tolerance={"absolute": 0.1})),
        (
            "facility: value-invalid: channel Q1:RB — a `tolerance` on a readback channel; fix: "
            "remove `tolerance`; only a float setpoint carries one"
        ),
    ),
    "value_invalid__tolerance_non_float": (
        _plain(
            append(
                "records/channels.yaml",
                {
                    "id": "T:SP",
                    "role": "setpoint",
                    "value_type": "int",
                    "unit": "A",
                    "tolerance": {"absolute": 1.0},
                },
            )
        ),
        (
            "facility: value-invalid: channel T:SP — a `tolerance` on a int channel; fix: remove "
            "`tolerance`; only a float setpoint carries one"
        ),
    ),
    "value_invalid__tolerance_no_unit": (
        _plain(update("records/channels.yaml", 0, tolerance={"absolute": 0.1})),
        (
            "facility: value-invalid: channel Q1:SP — a `tolerance` on a channel that states no "
            "`unit`; fix: state the channel's `unit`; the tolerance is in it"
        ),
    ),
    "value_invalid__tolerance_pair_no_unit": (
        _plain(update("records/channels.yaml", 0, unit="A", tolerance={"absolute": 0.1})),
        (
            "facility: value-invalid: channel Q1:SP — its pair Q1:RB states no `unit`; "
            "fix: state Q1:RB's `unit`; the tolerance is in it"
        ),
    ),
    "value_invalid__tolerance_both_terms": (
        _plain(
            update(
                "records/channels.yaml", 0, unit="A", tolerance={"absolute": 0.1, "relative": 0.01}
            ),
            update("records/channels.yaml", 1, unit="A"),
        ),
        (
            "facility: value-invalid: channel Q1:SP — `tolerance` states both `absolute` and "
            "`relative`; fix: write `tolerance: {absolute: <x>}` or `tolerance: {relative: "
            "<fraction>}`"
        ),
    ),
    "value_invalid__tolerance_not_finite": (
        _plain(
            update("records/channels.yaml", 0, unit="A", tolerance={"absolute": float("inf")}),
            update("records/channels.yaml", 1, unit="A"),
        ),
        (
            "facility: value-invalid: channel Q1:SP — `tolerance.absolute` is inf, not a finite "
            "number; fix: write `tolerance: {absolute: <x>}` or `tolerance: {relative: "
            "<fraction>}`"
        ),
    ),
    "value_invalid__tolerance_relative_without_nominal": (
        _plain(
            update("records/channels.yaml", 0, unit="A", tolerance={"relative": 0.01}),
            update("records/channels.yaml", 1, unit="A"),
        ),
        (
            "facility: value-invalid: channel Q1:SP — a relative `tolerance` is taken of the "
            "setpoint's `start`, which it does not state; fix: state `absolute`, or give "
            "the setpoint's behaviour a `start`"
        ),
    ),
    "value_invalid__tolerance_on_further_address": (
        _deck(
            also("SR", 1, "RACK:QD:SP"),
            append(
                "records/channels.yaml",
                {
                    "id": "RACK:QD:SP",
                    "tolerance": {"absolute": 0.1},
                    "on": {"device": "SR/QD"},
                },
            ),
        ),
        (
            "facility: value-invalid: channel RACK:QD:SP — `tolerance` on RACK:QD:SP, which "
            "wiring record SR/SR/QD/QD.PolynomB[1] states under `also`; fix: state `tolerance` on QD:SP only; it "
            "holds under each of its addresses"
        ),
    ),
    "value_invalid__enum_bounds": (
        _plain(
            append("records/channels.yaml", {"id": "T", "value_type": "enum", "options": ["ONLY"]})
        ),
        (
            "facility: value-invalid: channel T — an enum channel has fewer than 2 `options`; "
            "fix: state `options` only on bool and enum channels, and `shape` only on waveforms "
            "and on a string channel that holds long text"
        ),
    ),
    "value_invalid__linear_wired": (
        _plain(
            put("simulation/models.yaml", [NO_DECK]),
            seeds(**{"BPM1:X": {"linear": {"Q1:SP": 1.0}}}),
        ),
        (
            "facility: value-invalid: channel BPM1:X — `linear` input Q1:SP is wired; fix: take "
            "`linear` inputs from unwired float channels and drop `start`"
        ),
    ),
    "value_invalid__linear_cyclic": (
        _plain(
            append("records/channels.yaml", {"id": "T"}),
            seeds(**{"BPM1:X": {"linear": {"T": 1.0}}, "T": {"linear": {"BPM1:X": 1.0}}}),
        ),
        (
            "facility: value-invalid: channel BPM1:X — `linear` inputs form a cycle: BPM1:X -> T "
            "-> BPM1:X; fix: break the cycle"
        ),
    ),
    "value_invalid__linear_nominal": (
        _plain(seeds(**{"BPM1:X": {"start": 1.0, "linear": {"Q1:RB": 1.0}}})),
        (
            "facility: value-invalid: channel BPM1:X — carries `start` beside `linear`; fix: "
            "take `linear` inputs from unwired float channels and drop `start`"
        ),
    ),
    "value_invalid__linear_non_float": (
        _plain(
            append("records/channels.yaml", {"id": "T", "value_type": "int"}),
            seeds(T={"linear": {"BPM1:X": 1.0}}),
        ),
        (
            "facility: value-invalid: channel T — a int channel carries `linear`; motion, `clamp`, "
            "`linear` and `alarm_limits` apply to float channels only; fix: remove `linear`"
        ),
    ),
    "value_invalid__drift_period": (
        _plain(seeds(**{"BPM1:X": {"drift": {"amplitude": 1.0, "period_s": 0}}})),
        (
            "facility: value-invalid: channel BPM1:X — `drift.period_s` is 0, not above 0; fix: "
            "set `drift.period_s` above 0"
        ),
    ),
    "value_invalid__limit_bounds_non_numeric": (
        _plain(
            append(
                "records/channels.yaml", {"id": "T", "role": "setpoint", "value_type": "string"}
            ),
            limits({"address": "T", "max_step": 1.0}),
        ),
        (
            "facility: value-invalid: limit T — `max_step` on a string channel; fix: remove "
            "`max_step`; a string channel carries `writable` and `confirm` only"
        ),
    ),
    "value_invalid__clamp_order": (
        _plain(seeds(**{"BPM1:X": {"clamp": [2.0, 1.0]}})),
        (
            "facility: value-invalid: channel BPM1:X — `clamp` low 2.0 is above high 1.0; fix: "
            "write `clamp` as [low, high] with low <= high; either side may be null"
        ),
    ),
    "value_invalid__clamp_non_float": (
        _plain(
            append("records/channels.yaml", {"id": "T", "value_type": "int"}),
            seeds(T={"clamp": [0, 1]}),
        ),
        (
            "facility: value-invalid: channel T — a int channel carries `clamp`; motion, `clamp`, "
            "`linear` and `alarm_limits` apply to float channels only; fix: remove `clamp`"
        ),
    ),
    "value_invalid__channel_fault_role": (
        _plain(scenario("warm", {"channel_faults": {"stuck": ["BPM1:X"]}})),
        (
            "facility: value-invalid: scenario warm — `channel_faults.stuck` BPM1:X is a "
            "readback channel; fix: `stuck` faults a setpoint, `frozen` a reading, "
            "`disconnected` and `unreachable` any channel"
        ),
    ),
    "value_invalid__channel_fault_word": (
        _plain(scenario("warm", {"channel_faults": {"offline": ["BPM1:X"]}})),
        (
            "facility: value-invalid: scenario warm — `channel_faults.offline` is no channel "
            "fault; fix: use one of `stuck`, `frozen`, `disconnected`, `unreachable`"
        ),
    ),
    "value_invalid__archiver_days_ago_negative": (
        _plain(
            scenario(
                "warm",
                {
                    "archiver": [
                        {
                            "channel": "BPM1:X",
                            "events": [
                                {
                                    "shape": "step",
                                    "at_when": {"days_ago": -1, "time": "08:00"},
                                    "to": 1.0,
                                }
                            ],
                        }
                    ]
                },
            )
        ),
        (
            "facility: value-invalid: scenario warm — simulation/scenarios/warm.yaml `archiver` event 1 of "
            "channel BPM1:X has `at_when` {'days_ago': -1, 'time': '08:00'}; days_ago must be a "
            "non-negative integer; fix: write `days_ago` as 0 or more"
        ),
    ),
    "value_invalid__archiver_time_offset": (
        _plain(
            scenario(
                "warm",
                {
                    "archiver": [
                        {
                            "channel": "BPM1:X",
                            "events": [{"shape": "step", "at_time": "08:00+02:00", "to": 1.0}],
                        }
                    ]
                },
            )
        ),
        (
            "facility: value-invalid: scenario warm — simulation/scenarios/warm.yaml `archiver` event 1 of "
            "channel BPM1:X has `at_time` '08:00+02:00'; time is local time and must not carry "
            "a timezone offset; fix: write `at_time` as HH:MM:SS without an offset"
        ),
    ),
    "value_invalid__responds_status_type": (
        _plain(
            commanded(
                state={"value_type": "float", "options": None, "idle": 0.0, **responding(value=1.0)}
            )
        ),
        (
            "facility: value-invalid: channel Q1:STATE — a float channel carries `responds`; fix: "
            "state `responds` on a bool, enum, int or string status"
        ),
    ),
    "value_invalid__responds_for_s": (
        _plain(commanded(state=responding(for_s=0))),
        (
            "facility: value-invalid: channel Q1:STATE — `responds.for_s` 0 is not a finite "
            "number > 0; fix: state `responds.for_s` as the seconds the status reads its act"
        ),
    ),
    "value_invalid__responds_value_type": (
        _plain(commanded(state=responding(value="MAYBE"))),
        (
            "facility: value-invalid: channel Q1:STATE — `responds.value` of bool channel "
            "Q1:STATE is 'MAYBE', not a label; fix: type `responds.value` by the channel, as "
            "`idle`"
        ),
    ),
    "seed_invalid__nominal_out_of_band": (
        _plain(
            append("records/channels.yaml", EXTRA_SP),
            seeds(**{"Q2:SP": {"start": 5.0}}),
            limits({"address": "Q2:SP", "min_value": 0.0, "max_value": 1.0}),
        ),
        (
            "facility: behaviour-invalid: channel Q2:SP — start value 5 lies above `max_value` 1; fix: "
            "move the start value inside [min_value, max_value], or widen the limits record"
        ),
    ),
    "seed_invalid__nominal_wired": (
        _plain(put("simulation/models.yaml", [NO_DECK]), seeds(**{"Q1:SP": {"start": 1.0}})),
        (
            "facility: behaviour-invalid: channel Q1:SP — a `start` on a channel model optics wires; "
            "fix: remove `start`; the start value comes from the engine"
        ),
    ),
    "seed_invalid__motion_on_setpoint": (
        _plain(seeds(**{"Q1:SP": {"noise": {"absolute": 0.1}}})),
        (
            "facility: behaviour-invalid: channel Q1:SP — a setpoint carries `noise`; fix: remove "
            "`noise`; a setpoint holds the value written to it"
        ),
    ),
    "seed_invalid__relative_noise_without_nominal": (
        _plain(seeds(**{"BPM1:X": {"noise": {"relative": 0.01}}})),
        (
            "facility: behaviour-invalid: channel BPM1:X — a relative `noise` is taken of the "
            "behaviour's `start`, which this behaviour does not state; fix: state `absolute`, or "
            "give the behaviour a `start`"
        ),
    ),
    "seed_invalid__seed_beyond_tolerance": (
        _plain(
            update("records/channels.yaml", 0, unit="A", tolerance={"absolute": 0.01}),
            update("records/channels.yaml", 1, unit="A"),
            seeds(**{"Q1:RB": {"noise": {"absolute": 0.01}}}),
        ),
        (
            "facility: behaviour-invalid: channel Q1:SP — the simulated readback Q1:RB moves up to "
            "0.06 A, more than Q1:SP settles within (0.01 A); fix: lower the behaviour's "
            "`noise`/`drift`, or widen `tolerance`"
        ),
    ),
    "seed_invalid__paired_seed": (
        _plain(seeds(**{"Q1:SP": {"start": 1.0}, "Q1:RB": {"start": 2.0}})),
        (
            "facility: behaviour-invalid: channel Q1:RB — `start` 2.0 differs from its setpoint "
            "Q1:SP's 1.0; fix: remove `start` from Q1:RB; a paired readback starts at its "
            "setpoint's value"
        ),
    ),
    "seed_invalid__int_nominal": (
        _plain(
            append("records/channels.yaml", {"id": "T", "value_type": "int"}),
            seeds(T={"start": 1.5}),
        ),
        (
            "facility: behaviour-invalid: channel T — `start` of int channel T is 1.5, not integral; "
            "fix: write an integral `start`"
        ),
    ),
    "seed_invalid__int_override": (
        _plain(
            append("records/channels.yaml", {"id": "T", "value_type": "int"}),
            scenario("warm", {"overrides": {"T": 1.5}}),
        ),
        (
            "facility: behaviour-invalid: scenario warm — `overrides.T` of int channel T is 1.5, not "
            "integral; fix: write an integral `overrides.T`"
        ),
    ),
    "seed_invalid__override_out_of_band": (
        _plain(
            limits({"address": "Q1:SP", "min_value": 0.0, "max_value": 1.0}),
            scenario("warm", {"overrides": {"Q1:SP": 5.0}}),
        ),
        (
            "facility: behaviour-invalid: scenario warm — `overrides.Q1:SP` 5 lies above `max_value` "
            "1; fix: write a value inside [min_value, max_value], or widen the limits record"
        ),
    ),
    "seed_invalid__override_locked": (
        _plain(
            limits({"address": "Q1:SP", "writable": False}),
            scenario("warm", {"overrides": {"Q1:SP": 0.5}}),
        ),
        (
            "facility: behaviour-invalid: scenario warm — `overrides.Q1:SP` writes Q1:SP, which "
            "limits.yaml locks; fix: remove `overrides.Q1:SP`, or make Q1:SP writable in "
            "limits.yaml"
        ),
    ),
    "seed_invalid__override_wired_output": (
        _deck(scenario("warm", {"overrides": {"BPM1:X": 0.5}})),
        (
            "facility: behaviour-invalid: scenario warm — `overrides.BPM1:X` names an output of model "
            "SR; fix: state an error on it under `errors.channels`; model SR simulates it"
        ),
    ),
    "seed_invalid__error_out_of_range": (
        _deck(
            *monitor_axes(), scenario("warm", {"errors": {"channels": {"BPM1:X": {"gain": 20.0}}}})
        ),
        (
            "facility: behaviour-invalid: scenario warm — `errors.channels.BPM1:X.gain` 20 lies above "
            "its range [0.1, 10]; fix: write a value inside [0.1, 10]"
        ),
    ),
    "seed_invalid__responds_wired": (
        _injection(
            update("records/channels.yaml", 0, pair="INJ:SHOT:BUSY", timeout_s=2.0),
            update(
                "records/channels.yaml",
                13,
                idle=0.0,
                simulation={"responds": {"to": "INJ:SHOT:REQ", "for_s": 0.5}},
            ),
        ),
        (
            "facility: behaviour-invalid: channel INJ:SHOT:BUSY — `responds` on a channel model CHAIN "
            "wires; fix: remove `responds`; the model gives the channel its value"
        ),
    ),
    "seed_invalid__responds_without_idle": (
        _plain(commanded(on={"timeout_s": None}, state={"idle": None, **responding()})),
        (
            "facility: behaviour-invalid: channel Q1:STATE — `responds` on a status that states no "
            "`idle`; fix: state `idle` on Q1:STATE"
        ),
    ),
    "seed_invalid__responds_beside_own_value": (
        _plain(
            commanded(
                state={"simulation": {**responding()["simulation"], "start": "OFF"}},
            )
        ),
        (
            "facility: behaviour-invalid: channel Q1:STATE — `responds` beside `start`; fix: remove "
            "`start`; a responding status reads its `idle` when no act runs"
        ),
    ),
    "seed_invalid__responds_to_further_address": (
        _injection(
            update("records/channels.yaml", 0, pair="INJ:SHOT:STATE", timeout_s=2.0),
            append(
                "records/channels.yaml",
                {
                    "id": "INJ:SHOT:STATE",
                    "value_type": "int",
                    "idle": 0,
                    "simulation": {"responds": {"to": "INJ:RACK:REQ", "for_s": 0.5, "value": 1}},
                },
                {"id": "INJ:RACK:REQ"},
            ),
            also("CHAIN", 0, "INJ:RACK:REQ"),
        ),
        (
            "facility: behaviour-invalid: channel INJ:SHOT:STATE — `responds.to` names INJ:RACK:REQ, "
            "which wiring record CHAIN/INJ/SHOT/request states under `also`; fix: name INJ:SHOT:REQ; "
            "a command is named by its record's address"
        ),
    ),
    "seed_invalid__responds_to_no_command": (
        _plain(commanded(state=responding(to="Q1:SP"))),
        (
            "facility: behaviour-invalid: channel Q1:STATE — `responds.to` names Q1:SP, which is no "
            "command; fix: name in `responds.to` a command whose `pair` is Q1:STATE"
        ),
    ),
    "seed_invalid__responds_to_other_status": (
        _plain(
            commanded(state=responding(to="Q1:RESET")),
            append("records/channels.yaml", RESET_COMMAND, RESET_STATE),
        ),
        (
            "facility: behaviour-invalid: channel Q1:STATE — `responds.to` names command Q1:RESET, "
            "whose `pair` is Q1:FAULT; fix: name in `responds.to` a command whose `pair` is "
            "Q1:STATE"
        ),
    ),
    "seed_invalid__responds_value_missing": (
        _plain(
            commanded(
                on={"value_type": "enum", "options": ["IDLE", "RAMPING", "FAULT"]},
                state={
                    "value_type": "enum",
                    "options": ["IDLE", "RAMPING", "FAULT"],
                    "idle": "IDLE",
                    **responding(),
                },
            )
        ),
        (
            "facility: behaviour-invalid: channel Q1:STATE — `responds` states no `value` on a status "
            "without exactly two labels; fix: state `responds.value`"
        ),
    ),
    "seed_invalid__responds_value_idle": (
        _plain(commanded(state=responding(value="OFF"))),
        (
            "facility: behaviour-invalid: channel Q1:STATE — `responds.value` 'OFF' is the status's "
            "`idle`; fix: state as `responds.value` a value other than `idle`"
        ),
    ),
    "seed_invalid__momentary_wired": (
        _injection(
            update("records/channels.yaml", 0, simulation={"momentary": {"for_s": 0.5}}),
        ),
        (
            "facility: behaviour-invalid: channel INJ:SHOT:REQ — `momentary` on a channel model CHAIN "
            "wires; fix: remove `momentary`; the model gives the channel its value"
        ),
    ),
    "seed_invalid__momentary_no_command": (
        _plain(update("records/channels.yaml", 0, simulation=momentary())),
        (
            "facility: behaviour-invalid: channel Q1:SP — `momentary` on a channel that is no "
            "command; fix: remove `momentary`; only a command falls back from a written value"
        ),
    ),
    "seed_invalid__momentary_beside_own_value": (
        _plain(
            commanded(
                on={
                    "value_type": "float",
                    "options": None,
                    "simulation": {**momentary(), "linear": {"BPM1:X": 1.0}},
                }
            )
        ),
        (
            "facility: behaviour-invalid: channel Q1:ON — `momentary` beside `linear`; fix: remove "
            "`linear`; a momentary command reads its `start` once its time has run out"
        ),
    ),
    "value_invalid__momentary_type": (
        _plain(
            commanded(
                on={"value_type": "string", "options": None, "simulation": momentary()},
            )
        ),
        (
            "facility: value-invalid: channel Q1:ON — a string channel carries `momentary`; fix: "
            "state `momentary` on a bool, enum, int or float command"
        ),
    ),
    "value_invalid__momentary_for_s": (
        _plain(commanded(on={"simulation": momentary(for_s=0)})),
        (
            "facility: value-invalid: channel Q1:ON — `momentary.for_s` 0 is not a finite "
            "number > 0; fix: state `momentary.for_s` as the seconds the command reads a "
            "written value"
        ),
    ),
    "value_invalid__machine_state_limit": (
        _plain(
            append("records/channels.yaml", {"id": "T", "value_type": "bool"}),
            put("machine_state.yaml", [{"channel": "T", "limit": {"absolute": 1}}]),
        ),
        (
            "facility: value-invalid: channel T — machine_state.yaml states a `limit` on a bool "
            "channel; fix: remove `limit`; only a float or int channel carries one"
        ),
    ),
    "value_invalid__machine_state_array": (
        _plain(
            append("records/channels.yaml", {"id": "T", "value_type": "waveform", "shape": [4]}),
            put("machine_state.yaml", [{"channel": "T"}]),
        ),
        (
            "facility: value-invalid: channel T — machine_state.yaml lists a waveform channel; "
            "fix: remove the entry; the list holds channels of one value"
        ),
    ),
    "seed_missing__band_excludes_zero": (
        _plain(
            append("records/channels.yaml", EXTRA_SP),
            limits({"address": "Q2:SP", "min_value": 1.0, "max_value": 2.0}),
        ),
        (
            "facility: behaviour-missing: channel Q2:SP — limits band [1, 2] excludes 0 and the "
            "channel has no start value; fix: add a `start` for it in facility/simulation/behaviours.yaml"
        ),
    ),
    "limit_invalid__writable": (
        _plain(limits({"address": "Q1:RB", "writable": True})),
        (
            "facility: limit-invalid: limit Q1:RB — `writable: true` on a readback channel; fix: "
            "remove `writable`; only a setpoint is writable"
        ),
    ),
    "limit_invalid__int_bound": (
        _plain(
            append("records/channels.yaml", {"id": "T", "role": "setpoint", "value_type": "int"}),
            limits({"address": "T", "min_value": 0, "max_value": 2.5}),
        ),
        (
            "facility: limit-invalid: limit T — `max_value` 2.5 on an int channel is not "
            "integral; fix: write integral bounds"
        ),
    ),
    "limit_invalid__writable_without_bounds": (
        _plain(limits({"address": "Q1:SP", "writable": True, "max_value": 1.0})),
        (
            "facility: limit-invalid: limit Q1:SP — `writable: true` on a float setpoint "
            "without `min_value`; fix: state `min_value`"
        ),
    ),
    "place_conflict__imported_place": (
        _deck(
            append(
                "records/places.yaml",
                {"id": "SR/A", "span": {"model": "SR", "from_marker": "M1", "to_marker": "M2"}},
                {"id": "SR/B", "span": {"model": "SR", "from_marker": "M2", "to_marker": "M1"}},
            ),
            put("imported/mml/devices.yaml", [{"id": "SR/QD", "place": "SR/B"}]),
        ),
        (
            "facility: place-conflict: device SR/QD — layer mml states place SR/B, but the span "
            "of place SR/A holds the device at s 1.25 in model SR; fix: drop `place` from the "
            "layer, or add a fix `set` of place SR/B"
        ),
    ),
    "place_conflict__stated_s": (
        _deck(put("imported/mml/devices.yaml", [{"id": "SR/QD", "s": 99.0}])),
        (
            "facility: place-conflict: device SR/QD — layer mml states s 99 in model SR, but the "
            "deck puts the device at s 1.25; fix: drop `s` from the layer, or add a fix `set` of "
            "the deck's value"
        ),
    ),
    "place_conflict__stated_model": (
        _deck(put("imported/mml/devices.yaml", [{"id": "SR/QD", "model": "LINE"}])),
        (
            "facility: place-conflict: device SR/QD — layer mml states model LINE, but the deck "
            "wires the device in model SR; fix: drop `model` from the layer, or add a fix `set` of "
            "the deck's value"
        ),
    ),
    "place_conflict__s_outside_deck": (
        _deck(
            append("records/devices.yaml", {"id": "SR/SPARE", "class": QUAD}),
            put("imported/mml/devices.yaml", [{"id": "SR/SPARE", "model": "LINE", "s": 9.0}]),
        ),
        (
            "facility: place-conflict: device SR/SPARE — layer mml states s 9 in model LINE, "
            "outside its deck of length 2.2; fix: state an s inside the deck, or drop it"
        ),
    ),
    "span_invalid__overlap": (
        _deck(
            append(
                "records/places.yaml", {"id": "SR2", "span": {"model": "SR", "from_marker": "M2"}}
            )
        ),
        (
            "facility: span-invalid: place SR2 — span overlaps place SR's span in model SR; fix: "
            "make the spans of one level disjoint"
        ),
    ),
    "span_invalid__marker_absent": (
        _deck(update("records/places.yaml", 0, span={"model": "SR", "from_marker": "NOPE"})),
        (
            "facility: span-invalid: place SR — `span.from_marker`: element NOPE is not in the "
            "deck of model SR; fix: name a marker that appears once in the deck"
        ),
    ),
    "span_invalid__marker_not_unique": (
        _deck(update("records/places.yaml", 0, span={"model": "SR", "from_marker": "D"})),
        (
            "facility: span-invalid: place SR — `span.from_marker`: element D appears 3 times in "
            "the deck of model SR; fix: name a marker that appears once in the deck"
        ),
    ),
    "span_invalid__no_deck": (
        _deck(
            append("simulation/models.yaml", {"name": "BOOST", "engine": "pyat", "wiring": []}),
            append(
                "records/places.yaml", {"id": "BR", "span": {"model": "BOOST", "from_marker": "M0"}}
            ),
        ),
        (
            "facility: span-invalid: place BR — `span.model` BOOST has no deck to place the span "
            "in; fix: name a model with a deck, or place the devices by hand"
        ),
    ),
    "wiring_conflict__device_two_models": (
        _deck(
            append(
                "records/channels.yaml",
                {"id": "QD2:SP", "role": "setpoint", "on": {"device": "SR/QD"}},
            ),
            wire(
                "LINE",
                {"inputs": [{"address": "QD2:SP"}], "element": "Q1", "engine": OTHER_QUANTITY},
            ),
        ),
        (
            "facility: wiring-conflict: device SR/QD — models LINE, SR each wire an element of "
            "the device; fix: wire the device's elements in one model"
        ),
    ),
    "wiring_conflict__address_twice": (
        _deck(
            append("records/channels.yaml", {"id": "TUNE:X", "on": {"device": "SR/BPM1"}}),
            wire("SR", {"reads": [{"address": "TUNE:X"}], "element": "QD", "engine": READING}),
            wire("LINE", {"reads": [{"address": "TUNE:X"}], "element": "Q1", "engine": READING}),
        ),
        (
            "facility: wiring-conflict: channel TUNE:X — models LINE, SR each wire the address; "
            "fix: wire the address in one model"
        ),
    ),
    "wiring_conflict__address_twice_on_device": (
        _deck(
            append(
                "records/channels.yaml",
                {"id": "QD2:SP", "role": "setpoint", "on": {"device": "SR/QD"}},
            ),
            wire(
                "SR",
                {
                    "inputs": [{"address": "QD2:SP"}],
                    "element": "QD",
                    "engine": {"attribute": "PolynomA", "index": 1},
                },
            ),
            wire(
                "LINE",
                {"inputs": [{"address": "QD2:SP"}], "element": "Q1", "engine": OTHER_QUANTITY},
            ),
        ),
        (
            "facility: wiring-conflict: channel QD2:SP — models LINE, SR each wire the address; "
            "fix: wire the address in one model"
        ),
    ),
    "wiring_conflict__repeated_element": (
        _deck(_set_slice("element", "D")),
        (
            "facility: wiring-conflict: wiring SR/SR/QD/D.PolynomB[1] — element D appears 3 times in the deck "
            "of model SR; fix: give the element a unique name in the deck"
        ),
    ),
    "wiring_conflict__repeated_first_slice": (
        _deck(_set_slice("first slice", "D")),
        (
            "facility: wiring-conflict: wiring SR/SR/QF/D+1.PolynomB[1] — element D appears 3 times in the deck "
            "of model SR; fix: give the element a unique name in the deck"
        ),
    ),
    "wiring_conflict__repeated_later_slice": (
        _deck(_set_slice("later slice", "D")),
        (
            "facility: wiring-conflict: wiring SR/SR/QF/QFA+2.PolynomB[1] — element D appears 3 times in the deck "
            "of model SR; fix: give the element a unique name in the deck"
        ),
    ),
    "wiring_conflict__repeated_readback": (
        _deck(_set_slice("readback", "D")),
        (
            "facility: wiring-conflict: wiring SR/SR/BPM1/D.PolynomB[0] — element D appears 3 times in the deck "
            "of model SR; fix: give the element a unique name in the deck"
        ),
    ),
    "engine_missing__no_plugin": (
        _deck(
            on_model(
                "LINE", lambda record: record.update(engine="warpcore", settings={"warpcore": {}})
            )
        ),
        (
            "facility: engine-missing: model LINE — engine warpcore is not registered under "
            "osprey_connectors.simulation.engines; fix: install the engine's package, or name an "
            "engine the environment registers"
        ),
    ),
    "engine_invalid__single_pass_twiss": (
        _deck(
            on_model(
                "LINE", lambda record: record.update(settings={"pyat": {"solve": "single_pass"}})
            )
        ),
        (
            "facility: engine-invalid: model LINE — settings key pyat.twiss_in is required when "
            "solve is single_pass; fix: state twiss_in with beta and alpha"
        ),
    ),
    "engine_invalid__twiss_length": (
        _deck(
            on_model(
                "LINE",
                lambda record: record.update(
                    settings={
                        "pyat": {
                            "solve": "single_pass",
                            "twiss_in": {"beta": [5.0, 3.0, 1.0], "alpha": [0.0, 0.0]},
                        }
                    }
                ),
            )
        ),
        (
            "facility: engine-invalid: model LINE — settings key pyat.twiss_in.beta must be 2 "
            "finite numbers; fix: give twiss_in.beta 2 numbers"
        ),
    ),
    "engine_invalid__periodic_twiss": (
        _deck(
            on_model(
                "SR", lambda record: record.update(settings={"pyat": {"twiss_in": LINE_TWISS}})
            )
        ),
        (
            "facility: engine-invalid: model SR — settings key pyat.twiss_in is set on a periodic "
            "model; fix: remove twiss_in or set solve to single_pass"
        ),
    ),
    "engine_invalid__single_pass_tunes": (
        _deck(
            append("records/channels.yaml", {"id": "LTUNE:X", "on": {"place": "LINE"}}),
            wire(
                "LINE",
                {"reads": [{"address": "LTUNE:X"}], "engine": {"attribute": "tune", "axis": "x"}},
            ),
        ),
        (
            "facility: engine-invalid: wiring LINE/LINE/tune.x — a single_pass model serves "
            "no tunes or chromaticity; fix: remove the record from the model's wiring"
        ),
    ),
    "engine_invalid__frozen_cavity": (
        _deck(put("simulation/decks/sr.json", sr_deck(_cavity))),
        (
            "facility: engine-invalid: model SR — cavity RFC has no longitudinal motion in a "
            "periodic deck; fix: give the cavity a longitudinal pass method such as RFCavityPass"
        ),
    ),
    "engine_invalid__repeated_monitors": (
        _deck(put("simulation/decks/sr.json", sr_deck(lambda at: at.Monitor("BPM1")))),
        (
            "facility: engine-invalid: model SR — monitor names repeat in the deck: BPM1; fix: "
            "give every monitor a unique name in the deck"
        ),
    ),
    "engine_invalid__imported_frozen_cavity": (
        _deck(imported_sr, put(MML_DECK, sr_deck(_cavity))),
        (
            "facility: engine-invalid: model SR — cavity RFC has no longitudinal motion in a "
            "periodic deck; fix: give the cavity a longitudinal pass method such as RFCavityPass"
        ),
    ),
    "engine_invalid__imported_repeated_monitors": (
        _deck(imported_sr, put(MML_DECK, sr_deck(lambda at: at.Monitor("BPM1")))),
        (
            "facility: engine-invalid: model SR — monitor names repeat in the deck: BPM1; fix: "
            "give every monitor a unique name in the deck"
        ),
    ),
    "engine_invalid__missing_element": (
        _deck(_set_slice("element", "GHOST")),
        (
            "facility: engine-invalid: wiring SR/SR/QD/GHOST.PolynomB[1] — element GHOST is not in the deck of "
            "model SR; fix: name an element the deck holds"
        ),
    ),
    "engine_invalid__imported_missing_element": (
        _deck(imported_sr, imported_wiring(1, element="GHOST")),
        (
            "facility: engine-invalid: wiring SR/SR/QD/GHOST.PolynomB[1] — element GHOST is not in the deck of "
            "model SR; fix: name an element the deck holds"
        ),
    ),
    "engine_invalid__missing_first_slice": (
        _deck(_set_slice("first slice", "GHOST")),
        (
            "facility: engine-invalid: wiring SR/SR/QF/GHOST+1.PolynomB[1] — element GHOST is not in the deck of "
            "model SR; fix: name an element the deck holds"
        ),
    ),
    "engine_invalid__missing_later_slice": (
        _deck(_set_slice("later slice", "GHOST")),
        (
            "facility: engine-invalid: wiring SR/SR/QF/QFA+2.PolynomB[1] — element GHOST is not in the deck of "
            "model SR; fix: name an element the deck holds"
        ),
    ),
    "engine_invalid__missing_readback": (
        _deck(_set_slice("readback", "GHOST")),
        (
            "facility: engine-invalid: wiring SR/SR/BPM1/GHOST.PolynomB[0] — element GHOST is not in the deck of "
            "model SR; fix: name an element the deck holds"
        ),
    ),
    "engine_invalid__table_without_inverse": (
        _deck(
            wiring(
                "SR",
                1,
                calibration={"curve": {"table": {"grid": [0.0, 1.0], "values": [0.0, 2.0]}}},
            )
        ),
        (
            "facility: engine-invalid: wiring SR/SR/QD/QD.PolynomB[1] — a table calibration has no inverse to "
            "derive the start value; fix: add calibration.inverse"
        ),
    ),
    "engine_invalid__linear_gain_zero": (
        _deck(wiring("SR", 1, calibration={"curve": {"linear": {"gain": 0.0, "offset": 0.0}}})),
        (
            "facility: engine-invalid: wiring SR/SR/QD/QD.PolynomB[1] — the linear calibration's gain is 0, so "
            "it has no inverse; fix: give the calibration a non-zero gain"
        ),
    ),
    "engine_invalid__non_float_wired": (
        _deck(update("records/channels.yaml", 0, value_type="waveform", shape=[3])),
        (
            "facility: engine-invalid: wiring SR/SR/QF/QFA+1.PolynomB[1] — QF:SP is waveform; pyat drives float "
            "channels only; fix: wire a float channel, or leave the channel unwired"
        ),
    ),
    "engine_invalid__monitor_table_without_inverse": (
        _deck(
            wiring(
                "SR",
                2,
                engine={"axis": "x"},
                calibration={"curve": {"table": {"grid": [-1.0, 1.0], "values": [-1e-3, 1e-3]}}},
            )
        ),
        (
            "facility: engine-invalid: wiring SR/SR/BPM1/BPM1.x — a table calibration has no inverse to "
            "serve the reading; fix: add calibration.inverse"
        ),
    ),
    "engine_invalid__monitor_linear_gain_zero": (
        _deck(
            wiring(
                "SR",
                2,
                engine={"axis": "x"},
                calibration={"curve": {"linear": {"gain": 0.0, "offset": 0.0}}},
            )
        ),
        (
            "facility: engine-invalid: wiring SR/SR/BPM1/BPM1.x — the linear calibration's gain is 0, so "
            "it has no inverse; fix: give the calibration a non-zero gain"
        ),
    ),
    "model_conflict__texture": (
        _plain(
            put("simulation/models.yaml", [{"name": "texture", "engine": "texture", "wiring": []}])
        ),
        (
            "facility: model-conflict: model texture — a source declares model texture, which the "
            "build provides; fix: remove model texture; every channel no model wires is texture's"
        ),
    ),
    "model_conflict__status_address": (
        _plain(
            put("simulation/models.yaml", [NO_DECK]),
            append("records/channels.yaml", {"id": "demo:SIM:optics:STATUS"}),
        ),
        (
            "facility: model-conflict: channel demo:SIM:optics:STATUS — the address is model "
            "optics's status channel; fix: rename the channel; the simulator serves the status "
            "address itself"
        ),
    ),
    "view_unsupported__in_context_no_channel": (
        _plain(drop_file("records/channels.yaml")),
        (
            "facility: view-unsupported: path channel_finder.pipeline_mode — selects in_context "
            "and the facility has no channel; fix: add a channel, or select another "
            "channel_finder_mode"
        ),
    ),
    "view_unsupported__hierarchical_meta_key": (
        _plain(append("records/channels.yaml", {"id": "_LAB:TEMP"})),
        (
            "facility: view-unsupported: channel _LAB:TEMP — its tree key `_LAB:TEMP` begins "
            "with `_`, and a key beginning with `_` is a meta key of the hierarchical index; "
            "fix: give the channel a key that does not begin with `_`, or select another "
            "channel_finder_mode"
        ),
    ),
    "view_unsupported__hierarchical_shared_leaf_key": (
        _plain(
            append(
                "records/channels.yaml",
                {"id": "current_setpoint", "on": {"device": "SR/Q1"}, "signal": "current_readback"},
                {"id": "current_readback", "on": {"device": "SR/Q1"}},
                {"id": "Q1:X", "on": {"device": "SR/Q1"}, "signal": "current_setpoint"},
            )
        ),
        (
            "facility: view-unsupported: device SR/Q1 — its channels `Q1:X` and "
            "`current_setpoint` take the one leaf key `current_setpoint` of the hierarchical index; fix: "
            "give one of them a signal or address that differs, or select another "
            "channel_finder_mode"
        ),
    ),
    "view_unsupported__hierarchical_two_level_words": (
        _plain(
            put(
                "records/places.yaml",
                [{"id": "A", "level": "machine"}, {"id": "B", "level": "line"}],
            ),
            update("records/devices.yaml", 0, place="A"),
            update("records/devices.yaml", 1, place="B"),
        ),
        (
            "facility: view-unsupported: place A — levels `line` and `machine` both first "
            "appear at depth 0 among the places that hold channels, in the trees `A` and `B`; "
            "fix: use one level word per depth across the places of the trees `A` and `B` "
            "that hold channels, keep channels out of one of them, or select another "
            "channel_finder_mode"
        ),
    ),
    "view_unsupported__middle_layer_no_groups": (
        _plain(
            drop_slot("records/devices.yaml", 0, "class"),
            drop_slot("records/devices.yaml", 1, "class"),
        ),
        (
            "facility: view-unsupported: path channel_finder.pipeline_mode — selects "
            "middle_layer and no device with a channel is in a group or has a class; fix: add "
            "a group or give the devices a class, or select another channel_finder_mode"
        ),
    ),
    "view_unsupported__middle_layer_meta_key": (
        _plain(
            put("records/places.yaml", [{"id": "SR"}]),
            update("records/devices.yaml", 0, place="SR"),
            put(
                "records/groups.yaml",
                [{"id": "SR/_X", "members": ["SR/Q1"]}],
            ),
        ),
        (
            "facility: view-unsupported: group SR/_X — its tree key `_X` begins with `_`, and a "
            "key beginning with `_` is a meta key of the middle-layer index; fix: give the group "
            "a key that does not begin with `_`, or select another channel_finder_mode"
        ),
    ),
    "view_unsupported__middle_layer_schema_key": (
        _plain(
            put("records/places.yaml", [{"id": "schema"}]),
            update("records/devices.yaml", 0, place="schema"),
            put(
                "records/groups.yaml",
                [{"id": "QUADS", "members": ["SR/Q1"]}],
            ),
        ),
        (
            "facility: view-unsupported: place schema — its System key `schema` is a document "
            "key of the middle-layer index; fix: give the place an id other than `schema`, or "
            "select another channel_finder_mode"
        ),
    ),
    "view_unsupported__middle_layer_shared_field_key": (
        _plain(
            append(
                "records/channels.yaml",
                {"id": "Q1:I", "on": {"device": "SR/Q1"}, "signal": "current_setpoint"},
                {"id": "current_setpoint", "on": {"device": "SR/Q1"}},
            )
        ),
        (
            f"facility: view-unsupported: class {QUAD} — its Family `{QUAD}` under System `-` "
            "gives channels `Q1:I` and `current_setpoint` the one Field key `current_setpoint` "
            "of the middle-layer index; fix: give one of them a signal or address that differs, "
            "or select another channel_finder_mode"
        ),
    ),
    "profile_invalid__mirrored_facility_file": (
        _plain(),
        (
            "facility: profile-invalid: path ops/project/facility.json — the ops/project/ mirror writes "
            "facility.json, which the build writes from facility/; fix: remove "
            "ops/project/facility.json and author the facility in facility/"
        ),
    ),
    "profile_invalid__mirrored_simulator_view": (
        _plain(),
        (
            "facility: profile-invalid: path ops/project/data/simulator/x.json — the ops/project/ "
            "mirror writes data/simulator/x.json, which the build writes from facility/; "
            "fix: remove ops/project/data/simulator/x.json and author the facility in facility/"
        ),
    ),
    "profile_invalid__mirrored_facts_view": (
        _plain(),
        (
            "facility: profile-invalid: path ops/project/data/facility_facts.json — the ops/project/ "
            "mirror writes data/facility_facts.json, which the build writes from facility/; "
            "fix: remove ops/project/data/facility_facts.json and author the facility in "
            "facility/"
        ),
    ),
    "profile_invalid__mirrored_channel_finder_view": (
        _plain(),
        (
            "facility: profile-invalid: path ops/project/data/channel_finder/in_context.json — the "
            "ops/project/ mirror writes data/channel_finder/in_context.json, which the build writes "
            "from facility/; fix: remove ops/project/data/channel_finder/in_context.json and "
            "author the facility in facility/"
        ),
    ),
    "profile_invalid__mirrored_graph_view": (
        _plain(),
        (
            "facility: profile-invalid: path ops/project/data/graph/facility.ttl — the "
            "ops/project/ mirror writes data/graph/facility.ttl, which the build writes "
            "from facility/; fix: remove ops/project/data/graph/facility.ttl and "
            "author the facility in facility/"
        ),
    ),
    "profile_invalid__mirrored_limits": (
        _plain(),
        (
            "facility: profile-invalid: path ops/project/data/channel_limits.json — the build "
            "writes data/channel_limits.json from facility/limits.yaml; fix: move its "
            "limits into facility/limits.yaml and remove ops/project/data/channel_limits.json"
        ),
    ),
    "profile_invalid__unknown_served_model": (
        _deck(),
        (
            "facility: profile-invalid: path simulation.models — `NOPE` is not a model in the "
            "facility file; its models are `LINE`, `SR`, `texture`; fix: name only models the "
            "facility file holds in `simulation.models`"
        ),
    ),
    "profile_invalid__render_served_models": (
        _plain(),
        (
            f"facility: profile-invalid: path {TIERS_DIRNAME}/reader.yml — a render on the `va` target "
            "sets `simulation.models`, and that target serves the deployment's list; fix: remove "
            f"`simulation.models` from {TIERS_DIRNAME}/reader.yml"
        ),
    ),
    "profile_invalid__tier": (
        _plain(),
        (
            "facility: profile-invalid: path tier — `tier` is not a profile key; the "
            "`in_context` tag on a channel selects the in_context subset; fix: remove `tier` "
            "from the profile"
        ),
    ),
    "profile_invalid__simulation_tick_s": (
        _plain(),
        (
            "facility: profile-invalid: path simulation.tick_s — simulation.tick_s must be a "
            "number of seconds greater than 0 (got 0); fix: set `simulation.tick_s` to a "
            "number of seconds greater than 0"
        ),
    ),
    "profile_invalid__simulation_fast_tick_s": (
        _plain(),
        (
            "facility: profile-invalid: path simulation.fast_tick_s — simulation.fast_tick_s "
            "must be a number of seconds greater than 0 (got 0); fix: set "
            "`simulation.fast_tick_s` to a number of seconds greater than 0"
        ),
    ),
    "profile_invalid__default_scenarios_not_a_list": (
        _plain(),
        (
            "facility: profile-invalid: path simulation.default_scenarios — "
            "simulation.default_scenarios must be a list of scenario names, got 'rf-thermal'; "
            "fix: set `simulation.default_scenarios` to a list of scenario names, or to a "
            "mapping with such a list under `va` and under `standin`"
        ),
    ),
    "profile_invalid__default_scenarios_entry_not_a_string": (
        _plain(),
        (
            "facility: profile-invalid: path simulation.default_scenarios — "
            "simulation.default_scenarios must be a list of scenario names, got [1]; "
            "fix: set `simulation.default_scenarios` to a list of scenario names, or to a "
            "mapping with such a list under `va` and under `standin`"
        ),
    ),
    "profile_invalid__default_scenarios_entry_empty": (
        _plain(),
        (
            "facility: profile-invalid: path simulation.default_scenarios — "
            "simulation.default_scenarios must be a list of scenario names, got ['']; "
            "fix: set `simulation.default_scenarios` to a list of scenario names, or to a "
            "mapping with such a list under `va` and under `standin`"
        ),
    ),
    "profile_invalid__limits_database_path": (
        _plain(),
        (
            "facility: profile-invalid: path control_system.limits_checking.database_path — "
            "the build writes data/channel_limits.json from facility/limits.yaml and names "
            "it as the limits database; fix: move its limits into facility/limits.yaml and "
            "remove control_system.limits_checking.database_path from the profile"
        ),
    ),
    "profile_invalid__per_type_limits_database_path": (
        _plain(),
        (
            "facility: profile-invalid: path "
            "control_system.connector.epics.limits_checking.database_path — the build writes "
            "data/channel_limits.json from facility/limits.yaml and names it as the limits "
            "database; fix: move its limits into facility/limits.yaml and remove "
            "control_system.connector.epics.limits_checking.database_path from the profile"
        ),
    ),
    "profile_invalid__served_probe_channel": (
        _plain(),
        (
            "facility: profile-invalid: path "
            "control_system.connector.virtual_accelerator.probe_channel — `NOPE:RB` is not a "
            "channel of the facility file; fix: set "
            "`control_system.connector.virtual_accelerator.probe_channel` to a readback the "
            "facility file holds, such as `BPM1:X`"
        ),
    ),
    "profile_invalid__freshness_channel": (
        _plain(),
        (
            "facility: profile-invalid: path va_archiver.freshness_channel — `NOPE:RB` is not a "
            "channel of the facility file; fix: set it to a readback the facility file holds, "
            "such as `BPM1:X`, or remove it"
        ),
    ),
    "profile_invalid__default_scenarios": (
        _plain(scenario("warm", {}), scenario("cold", {})),
        (
            "facility: profile-invalid: path simulation.default_scenarios — `rf-thermal` is not "
            "a scenario the facility serves; fix: set `simulation.default_scenarios` to `[]` or "
            "to scenarios it serves: `cold`, `still`, `warm`"
        ),
    ),
    "profile_invalid__approval_hook_not_selected": (
        _plain(),
        (
            "facility: profile-invalid: path approval.enabled — governed tool `execute` is put "
            "to a human by the write switch but the profile does not select the `approval` "
            "hook, so nothing would ask; fix: add `approval` to `hooks:` in profile.yml"
        ),
    ),
    "machine_missing__no_identity": (
        _plain(),
        (
            "facility: machine-missing: path machine/identity.yaml — the machine root "
            "'machine' (resolved: <repo>/machine) holds no identity.yaml, so there is no "
            "machine to build; fix: point `machine:` at the machine repository's facility "
            "directory (the one holding identity.yaml); for a git submodule, run "
            "`git submodule update --init`; a machine repository holds it at "
            "`<machine>/facility` or `<machine>/data/facility`"
        ),
    ),
    "machine_restated__deployment_record": (
        _plain(),
        (
            "facility: machine-restated: path facility/records/channels.yaml — the "
            "mounted machine states machine/records/channels.yaml, and a mounted "
            "deployment's facility/ holds only knowledge/, ariel/, benchmarks/; fix: "
            "remove facility/records/channels.yaml; edit machine/records/channels.yaml "
            "in the machine repository instead"
        ),
    ),
}

#: The files a case puts in the profile's ``project/`` mirror, beside a clean tree.
MIRRORED: dict[str, tuple[str, ...]] = {
    "profile_invalid__mirrored_facility_file": ("facility.json",),
    "profile_invalid__mirrored_simulator_view": ("data/simulator/x.json",),
    "profile_invalid__mirrored_facts_view": ("data/facility_facts.json",),
    "profile_invalid__mirrored_channel_finder_view": ("data/channel_finder/in_context.json",),
    "profile_invalid__mirrored_graph_view": ("data/graph/facility.ttl",),
    "profile_invalid__mirrored_limits": ("data/channel_limits.json",),
}


def _edit_profile(change: Callable[[dict[str, Any]], None]) -> Callable[[Path], None]:
    """An edit that applies ``change`` to the repo's parsed ``profile.yml``."""

    def edit(repo: Path) -> None:
        profile = repo / "profile.yml"
        data = yaml.safe_load(profile.read_text(encoding="utf-8"))
        change(data)
        profile.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")

    return edit


def _set_config(key: str, value: Any) -> Callable[[Path], None]:
    """An edit that states ``key`` in the profile's ``config`` block."""
    return _edit_profile(lambda data: data.setdefault("config", {}).update({key: value}))


def _select_index(mode: str) -> Callable[[Path], None]:
    return _edit_profile(lambda data: data.update(channel_finder_mode=mode))


def _select_in_context(repo: Path) -> None:
    _select_index("in_context")(repo)
    # An in_context render binds the facility-knowledge bundle, which the
    # synthetic tree does not lay down.
    (repo / "facility" / "knowledge").mkdir(parents=True, exist_ok=True)


#: The simulator's probe key; the build derives it, so a case states it only to stop on it.
VA_PROBE_KEY = "control_system.connector.virtual_accelerator.probe_channel"


def _watch(address: str) -> Callable[[Path], None]:
    return _edit_profile(
        lambda data: data.setdefault("va_archiver", {}).update(freshness_channel=address)
    )


_drop_approval_hook = _edit_profile(lambda data: data["hooks"].remove("approval"))


def _disable_approval(repo: Path) -> None:
    """Turn approval off, and writes with it: armed writes need the approval hook installed.

    The tier renders that allow writes on their own are pinned ``never`` too.
    """
    _set_config("approval.enabled", False)(repo)
    _set_config("control_system.writes", "never")(repo)
    armed = "control_system.writes: allowed"
    renders = sorted((repo / TIERS_DIRNAME).glob("*.yml"))
    assert any(armed in render.read_text(encoding="utf-8") for render in renders), (
        f"fixture precondition: some tier render under {TIERS_DIRNAME}/ allows writes"
    )
    for render in renders:
        text = render.read_text(encoding="utf-8")
        render.write_text(text.replace(armed, "control_system.writes: never"), encoding="utf-8")


def _render_serves_models(repo: Path) -> None:
    render = repo / TIERS_DIRNAME / "reader.yml"
    render.parent.mkdir(parents=True, exist_ok=True)
    render.write_text("name: reader\nconfig:\n  simulation.models: [texture]\n", encoding="utf-8")


#: The machine root a mounting case names, relative to the repo.
MACHINE_DIR = "machine"

#: A machine root's identity: what the machine-missing stop looks for.
MACHINE_IDENTITY = "code: erf\nname: Mounted Machine\n"


_state_machine = _edit_profile(lambda data: data.update(machine=MACHINE_DIR))


def _mount_uninitialised(repo: Path) -> None:
    """Name a machine root that is an empty directory, as an uninitialised submodule."""
    (repo / MACHINE_DIR).mkdir()
    _state_machine(repo)


def _mount_and_restate(repo: Path) -> None:
    """Move the machine facts into a mounted root and leave one record file behind."""
    facility = repo / "facility"
    machine = repo / MACHINE_DIR
    machine.mkdir()
    for entry in sorted(facility.iterdir()):
        if entry.name not in {"knowledge", "ariel", "benchmarks"}:
            shutil.move(str(entry), machine / entry.name)
    (machine / "identity.yaml").write_text(MACHINE_IDENTITY, encoding="utf-8")
    restated = facility / "records" / "channels.yaml"
    restated.parent.mkdir(parents=True)
    shutil.copy2(machine / "records" / "channels.yaml", restated)
    _state_machine(repo)


#: The profile edit a case makes beside a clean tree.
PROFILE_EDITS: dict[str, Callable[[Path], None]] = {
    "view_unsupported__in_context_no_channel": _select_in_context,
    "view_unsupported__hierarchical_meta_key": _select_index("hierarchical"),
    "view_unsupported__hierarchical_shared_leaf_key": _select_index("hierarchical"),
    "view_unsupported__hierarchical_two_level_words": _select_index("hierarchical"),
    "view_unsupported__middle_layer_no_groups": _select_index("middle_layer"),
    "view_unsupported__middle_layer_meta_key": _select_index("middle_layer"),
    "view_unsupported__middle_layer_schema_key": _select_index("middle_layer"),
    "view_unsupported__middle_layer_shared_field_key": _select_index("middle_layer"),
    "profile_invalid__unknown_served_model": _set_config("simulation.models", ["NOPE"]),
    "profile_invalid__render_served_models": _render_serves_models,
    "profile_invalid__tier": _edit_profile(lambda data: data.update(tier=1)),
    "profile_invalid__simulation_tick_s": _set_config("simulation.tick_s", 0),
    "profile_invalid__simulation_fast_tick_s": _set_config("simulation.fast_tick_s", 0),
    "profile_invalid__default_scenarios_not_a_list": _set_config(
        "simulation.default_scenarios", "rf-thermal"
    ),
    "profile_invalid__default_scenarios_entry_not_a_string": _set_config(
        "simulation.default_scenarios", [1]
    ),
    "profile_invalid__default_scenarios_entry_empty": _set_config(
        "simulation.default_scenarios", [""]
    ),
    "profile_invalid__limits_database_path": _set_config(
        "control_system.limits_checking.database_path", "data/my_limits.json"
    ),
    "profile_invalid__per_type_limits_database_path": _set_config(
        "control_system.connector.epics.limits_checking.database_path", "data/my_limits.json"
    ),
    "profile_invalid__served_probe_channel": _set_config(VA_PROBE_KEY, "NOPE:RB"),
    "profile_invalid__freshness_channel": _watch("NOPE:RB"),
    "profile_invalid__default_scenarios": _set_config(
        "simulation.default_scenarios", ["rf-thermal"]
    ),
    "profile_invalid__approval_hook_not_selected": _drop_approval_hook,
    "machine_missing__no_identity": _mount_uninitialised,
    "machine_restated__deployment_record": _mount_and_restate,
}

#: Cases only ``osprey build`` stops on: validate checks the main profile render, and
#: renders are checked by the build. ``osprey facility validate`` does not resolve a
#: mounted machine root yet, so the ``machine:`` cases are the build's alone.
BUILD_ONLY: frozenset[str] = frozenset(
    {
        "profile_invalid__render_served_models",
        "machine_missing__no_identity",
        "machine_restated__deployment_record",
    }
)

#: Cases a view raises while the render writes it: the views written before it have
#: already noted, once each, what they omit.
VIEW_STAGE: frozenset[str] = frozenset(
    case for case in CASES if case.startswith("view_unsupported__")
)

#: The view inputs of a render whose config sets nothing.
_NO_CONFIG = ViewInputs(
    records=FacilityRecords({}), rendered_config={}, facility_dir=Path(), simulated=[]
)

#: The lines a build may print before a stop in a render: the main render has
#: written its views and noted, once each, the views it omits that no mode selects.
MAIN_RENDER_NOTES = frozenset(
    f"  view {view.name} not written: {view.written_when(_NO_CONFIG)[1]}"
    for view in VIEWS
    if view.selected_by is None
)

IDS = list(CASES)


def _kind_of(line: str) -> str:
    return line.split(": ", 2)[1]


#: The cases whose stop the build reaches by more than the facility stages: a
#: profile edit, a file in the profile's mirror, a stop only the build makes, or
#: a stop while a view is written.
BUILD_REACHES = frozenset(PROFILE_EDITS) | frozenset(MIRRORED) | BUILD_ONLY | VIEW_STAGE


def _build_ids() -> list[str]:
    """Every ``BUILD_REACHES`` case, and the first case in ``IDS`` of each other kind.

    Every other case stops in the facility stages: the one ``run_stages`` call
    the build makes is the call ``osprey facility validate`` makes, and
    ``test_validate_prints_the_one_line`` holds that case's line byte for byte.
    What the build adds over validate, the stop handed to stderr, is one path
    for every kind, which the first case of each kind runs.
    """
    kinds: set[str] = set()
    ids = []
    for case in IDS:
        kind = _kind_of(CASES[case][1])
        if case in BUILD_REACHES or kind not in kinds:
            ids.append(case)
        if case not in BUILD_REACHES:
            kinds.add(kind)
    return ids


#: The cases ``test_build_stops_on_the_line`` runs through ``osprey build``.
BUILD_IDS = _build_ids()


def _write(tmp_path: Path, case: str) -> Path:
    make, _line = CASES[case]
    tree = make()
    if any(rel.startswith(("simulation/decks/", "imported/mml/decks/")) for rel in tree):
        pytest.importorskip("at")
    return write_tree(tmp_path / "facility", tree)


# --- every stop ------------------------------------------------------------------------


@pytest.fixture(scope="module")
def initialised(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A demo repo named for the project, stating no start set a tree must hold."""
    repo = init_project(tmp_path_factory.mktemp("ca"), "demo", PROJECT)
    _set_config("simulation.default_scenarios", [])(repo)
    return repo


def _clear_facility_records(facility: Path) -> None:
    """Remove the bundled machine from ``facility``, its knowledge pages included.

    A knowledge page links records of the machine it ships with, so it leaves
    with that machine; a case that tests a page link writes its own page. The
    ``knowledge`` directory stays, empty: the profile binds it. The format stamp
    stays too: a case's tree is written in the current format, so no format
    notice precedes its line.
    """
    for entry in facility.iterdir():
        if entry.is_dir() and not entry.is_symlink():
            shutil.rmtree(entry)
        elif entry.name != FORMAT_STAMP_NAME:
            entry.unlink()
    (facility / "knowledge").mkdir()


def _repo(initialised: Path, tmp_path: Path, case: str) -> Path:
    """A copy of the initialised repo whose facility description is the case's tree.

    The case's ``project/`` mirror files and profile edit are applied beside it.
    """
    repo = tmp_path / PROJECT
    shutil.copytree(initialised, repo, symlinks=True)
    _clear_facility_records(repo / "facility")
    _write(repo, case)
    for rel in MIRRORED.get(case, ()):
        mirrored = repo / "ops" / "project" / rel
        mirrored.parent.mkdir(parents=True, exist_ok=True)
        # The build refuses the mirror by its path, whatever it holds.
        mirrored.write_text(json.dumps({"schema": FACILITY_V7}) + "\n", encoding="utf-8")
    edit = PROFILE_EDITS.get(case)
    if edit is not None:
        edit(repo)
    return repo


@pytest.mark.slow
@pytest.mark.parametrize("case", BUILD_IDS)
def test_build_stops_on_the_line(initialised: Path, tmp_path: Path, case: str) -> None:
    repo = _repo(initialised, tmp_path, case)

    result = run_build(repo, SKIP_LIFECYCLE)

    assert result.exit_code == 1, result.output
    # A stop naming a resolved path shows it under the repo, which is a fresh
    # temporary directory on every run.
    stderr = result.stderr.replace(str(repo.resolve()), "<repo>")
    if case not in BUILD_ONLY | VIEW_STAGE:
        assert stderr == CASES[case][1] + "\n"
        return
    _assert_notes_then_stop(stderr, case)


@pytest.mark.parametrize(
    ("case", "kind"),
    [
        ("profile_invalid__served_probe_channel", "channels"),
        ("profile_invalid__freshness_channel", "channels"),
        ("profile_invalid__default_scenarios", "scenarios"),
    ],
)
def test_an_override_stop_names_what_the_tree_holds(tmp_path: Path, case: str, kind: str) -> None:
    document = build_facility(
        _write(tmp_path, case), project_name=PROJECT, extra_checks=FRAMEWORK_CHECKS
    )
    slot = "name" if kind == "scenarios" else "id"
    held = {str(record[slot]) for record in document[kind]}
    if kind == "scenarios":
        held.add(STILL_SCENARIO)
    remedy = CASES[case][1].split("; fix: ", 1)[1]
    named = re.findall(r"`([^`]+)`", remedy)
    assert held & set(named)
    assert (
        not set(named)
        - held
        - {
            "control_system.connector.virtual_accelerator.probe_channel",
            "simulation.default_scenarios",
            "[]",
        }
    )


def _assert_notes_then_stop(stderr: str, case: str) -> None:
    """``stderr`` is render notes, each once, then the case's one line."""
    *notes, last = stderr.splitlines()
    assert last == CASES[case][1]
    assert set(notes) <= MAIN_RENDER_NOTES | {NO_READBACK_WARNING}
    assert len(notes) == len(set(notes))


@pytest.mark.slow
@pytest.mark.parametrize("case", [case for case in IDS if case not in BUILD_ONLY])
def test_validate_prints_the_one_line(initialised: Path, tmp_path: Path, case: str) -> None:
    repo = _repo(initialised, tmp_path, case)

    result = CliRunner().invoke(cli, ["facility", "validate", "--repo", str(repo)])

    assert result.exit_code == 1, result.output
    assert result.stdout == ""
    if case in VIEW_STAGE:
        _assert_notes_then_stop(result.stderr, case)
        return
    assert result.stderr == CASES[case][1] + "\n"


# The demo profile building with its approval hook selected is ``built_demo``'s
# build, which ``tests/_builds.py::build_demo`` holds to exit 0.
@pytest.mark.slow
@pytest.mark.parametrize(
    "edits",
    [
        pytest.param((_disable_approval,), id="approval-disabled"),
    ],
)
def test_an_asking_profile_builds_with_approval_off(
    initialised: Path, tmp_path: Path, edits: tuple[Callable[[Path], None], ...]
) -> None:
    repo = tmp_path / PROJECT
    shutil.copytree(initialised, repo, symlinks=True)
    _clear_facility_records(repo / "facility")
    write_tree(repo / "facility", plain_tree())
    for edit in edits:
        edit(repo)

    result = run_build(repo, SKIP_LIFECYCLE)

    assert result.exit_code == 0, result.output


@pytest.mark.slow
def test_approval_off_does_not_excuse_a_missing_hook_for_a_governed_tool(
    initialised: Path, tmp_path: Path
) -> None:
    """``approval.enabled: false`` has no say over a governed tool: the write
    switch still puts it to a human, so the build stops without the hook."""
    repo = tmp_path / PROJECT
    shutil.copytree(initialised, repo, symlinks=True)
    _clear_facility_records(repo / "facility")
    write_tree(repo / "facility", plain_tree())
    _drop_approval_hook(repo)
    _disable_approval(repo)

    result = run_build(repo, SKIP_LIFECYCLE)

    assert result.exit_code == 1, result.output
    assert result.stderr.splitlines()[-1] == CASES["profile_invalid__approval_hook_not_selected"][1]


@pytest.mark.slow
@pytest.mark.parametrize(
    ("channels", "slot"),
    [
        ({"BPM1:X": {"polarity": 0}}, "errors.channels.BPM1:X.polarity"),
        ({"BPM1:X": {"polarity": 0.5}}, "errors.channels.BPM1:X.polarity"),
        ({"BPM1:X": {"polarity": -1}}, None),
        ({"BPM1:X": {"polarity": 1}}, None),
    ],
)
def test_an_error_polarity_is_one_of_its_options(
    initialised: Path, tmp_path: Path, channels: dict[str, Any], slot: str | None
) -> None:
    tree = _deck(*monitor_axes(), scenario("warm", {"errors": {"channels": channels}}))()
    if slot is None:
        # The polarity is a facility stage's check: the facility builds.
        build_facility(
            write_tree(tmp_path / "facility", tree),
            project_name=PROJECT,
            extra_checks=FRAMEWORK_CHECKS,
        )
        return
    repo = tmp_path / PROJECT
    shutil.copytree(initialised, repo, symlinks=True)
    _clear_facility_records(repo / "facility")
    write_tree(repo / "facility", tree)

    result = run_build(repo, SKIP_LIFECYCLE)

    (value,) = (v["polarity"] for v in channels.values())
    assert result.exit_code == 1, result.output
    assert result.stderr == (
        f"facility: behaviour-invalid: scenario warm — `{slot}` {float(value):g} is not one of "
        "-1, 1; fix: write one of -1, 1\n"
    )


@pytest.mark.parametrize("for_s", [-1, float("nan")])
def test_a_responds_time_below_zero_or_not_a_number_stops(tmp_path: Path, for_s: float) -> None:
    """``value_invalid__responds_for_s`` holds for a negative and a non-finite ``for_s`` too."""
    tree = _plain(commanded(state=responding(for_s=for_s)))()

    with pytest.raises(FacilityBuildError) as stopped:
        build_facility(
            write_tree(tmp_path / "facility", tree),
            project_name=PROJECT,
            extra_checks=FRAMEWORK_CHECKS,
        )

    assert stopped.value.format_message() == (
        f"facility: value-invalid: channel Q1:STATE — `responds.for_s` {for_s!r} is not a finite "
        "number > 0; fix: state `responds.for_s` as the seconds the status reads its act"
    )


# --- the table and the cases agree -------------------------------------------------


def test_the_case_ids_are_the_stop_sentences() -> None:
    assert IDS == [case for case, _kind, _sentence in STOP_SENTENCES]


def test_each_case_stops_with_its_sentence_kind() -> None:
    kinds = {case: kind for case, kind, _sentence in STOP_SENTENCES}
    assert {case: _kind_of(line) for case, (_make, line) in CASES.items()} == kinds


def test_every_kind_has_a_case() -> None:
    covered = {kind for _case, kind, _sentence in STOP_SENTENCES}
    assert [kind for kind in KINDS if kind not in covered] == []


def test_each_sentence_is_listed_once() -> None:
    sentences = [(kind, sentence) for _case, kind, sentence in STOP_SENTENCES]
    assert len(sentences) == len(set(sentences))


#: The calls that take a stop's or a warning's remedy, wrapper helpers included.
_REMEDY_CALLS = frozenset(
    {
        "stop",
        "refuse",
        "_error",
        "_path_error",
        "_invalid",
        "FacilityBuildError",
        "FacilityBuildWarning",
    }
)

_RECORDS_FILE = re.compile(r"records/[A-Za-z_]+\.yaml")


def _remedy_literals(package: ModuleType) -> list[tuple[str, str]]:
    """The literal text of every argument of a remedy call in ``package``, each with its ``file:line``.

    Every argument, because the calls place the remedy differently.
    """
    found: list[tuple[str, str]] = []
    root = Path(str(package.__file__)).parent
    for path in sorted(root.rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", None)
            if name not in _REMEDY_CALLS:
                continue
            where = f"{path.relative_to(root)}:{node.lineno}"
            found.extend(
                (where, part.value)
                for argument in (*node.args, *(keyword.value for keyword in node.keywords))
                for part in ast.walk(argument)
                if isinstance(part, ast.Constant) and isinstance(part.value, str)
            )
    return found


@pytest.mark.parametrize("package", [osprey.facility, osprey_facility], ids=lambda p: p.__name__)
def test_no_literal_remedy_names_a_records_file(package: ModuleType) -> None:
    """A literal remedy names only files authored in every tree.

    A literal cannot know which layer a record lives in, so it names
    ``behaviours.yaml``, ``limits.yaml``, ``fixes.yaml``, ``classes.yaml``,
    ``mapping.yaml`` or the profile. A remedy that must name the record's own
    file interpolates it.
    """
    literals = _remedy_literals(package)
    assert literals
    assert [(where, text) for where, text in literals if _RECORDS_FILE.search(text)] == []


# --- what builds ---------------------------------------------------------------------

#: Fixes of every op, on records a second layer states.
PERMUTED_FIXES: tuple[dict[str, Any], ...] = (
    {
        "op": "set",
        "kind": "channel",
        "id": "BPM1:X",
        "fields": {"unit": "um"},
        "was": {"unit": {"mml": "mm"}},
        "why": "The export rounds the unit.",
    },
    {"op": "add", "kind": "device", "id": "SR/Q9", "record": {"class": QUAD}, "why": "a"},
    {"op": "drop", "kind": "device", "id": "SR/SPARE", "why": "b"},
    {"op": "drop", "kind": "channel", "id": "SPARE:X", "why": "c"},
)


@pytest.mark.slow
def test_a_seeded_setpoint_whose_band_excludes_zero_validates(
    initialised: Path, tmp_path: Path
) -> None:
    repo = tmp_path / PROJECT
    shutil.copytree(initialised, repo, symlinks=True)
    _clear_facility_records(repo / "facility")
    make, _line = CASES["seed_missing__band_excludes_zero"]
    tree = make()
    tree["simulation/behaviours.yaml"] = {"Q2:SP": {"start": 1.5}}
    write_tree(repo / "facility", tree)

    # Validate runs the build's facility stages and renders every view in memory.
    validated = CliRunner().invoke(cli, ["facility", "validate", "--repo", str(repo)])

    assert validated.exit_code == 0, validated.output


def test_a_scenario_stating_errors_by_location_builds(tmp_path: Path) -> None:
    pytest.importorskip("at")
    errors = {
        "channels": {"QF:SP": {"cal_factor": 1.1}, "BPM1:X": {"offset": 1e-4}},
        "devices": {"SR/BPM1": {"roll": 0.01}},
    }
    tree = _deck(*monitor_axes(), scenario("warm", {"errors": errors}))()
    document = build_facility(
        write_tree(tmp_path / "facility", tree), project_name=PROJECT, extra_checks=FRAMEWORK_CHECKS
    )
    assert [s["errors"] for s in document["scenarios"]] == [errors]


def test_permuted_fixes_build_a_byte_equal_file(tmp_path: Path) -> None:
    documents = set()
    for index, order in enumerate(itertools.permutations(PERMUTED_FIXES)):
        tree = _plain(
            put(MML_CHANNELS, [{"id": "BPM1:X", "unit": "mm"}, {"id": "SPARE:X"}]),
            put("imported/mml/devices.yaml", [{"id": "SR/SPARE", "class": BPM}]),
            fixes(*order),
        )()
        root = write_tree(tmp_path / str(index) / "facility", tree)
        documents.add(
            json.dumps(build_facility(root, project_name=PROJECT, extra_checks=FRAMEWORK_CHECKS))
        )
    assert len(documents) == 1


def test_two_layers_stating_and_defaulting_a_slot_build(tmp_path: Path) -> None:
    tree = _plain(
        put(MML_CHANNELS, [{"id": "BPM1:X", "role": "readback", "value_type": "float"}]),
        put(
            "simulation/models.yaml",
            [
                {
                    **NO_DECK,
                    "wiring": [{"inputs": [{"address": "Q1:SP"}], "slices": [{"element": "Q1"}]}],
                }
            ],
        ),
        put(
            MML_MODELS,
            [
                {
                    "name": "optics",
                    "wiring": [
                        {
                            "inputs": [{"address": "Q1:SP"}],
                            "slices": [{"element": "Q1", "weight": 1}],
                        }
                    ],
                }
            ],
        ),
    )()
    document = build_facility(
        write_tree(tmp_path / "facility", tree), project_name=PROJECT, extra_checks=FRAMEWORK_CHECKS
    )
    channel = next(c for c in document["channels"] if c["id"] == "BPM1:X")
    assert (channel["role"], channel["value_type"]) == ("readback", "float")
    (record,) = next(m for m in document["models"] if m["name"] == "optics")["wiring"]
    assert [(piece["element"], piece["weight"]) for piece in record["slices"]] == [("Q1", 1)]


def test_limits_records_without_a_defaults_block_build(tmp_path: Path) -> None:
    tree = _plain(limits({"address": "Q1:SP", "min_value": 0.0, "max_value": 1.0}))()
    document = build_facility(
        write_tree(tmp_path / "facility", tree), project_name=PROJECT, extra_checks=FRAMEWORK_CHECKS
    )
    assert document["limits"] == {
        "records": [{"address": "Q1:SP", "min_value": 0.0, "max_value": 1.0}]
    }


#: A bool command setpoint on the plain tree's quadrupole, with no bounds.
GO_SP = {"id": "GO:SP", "role": "setpoint", "value_type": "bool", "on": {"device": "SR/Q1"}}


def test_an_override_on_a_stated_writable_bool_setpoint_builds(tmp_path: Path) -> None:
    tree = _plain(
        append("records/channels.yaml", GO_SP),
        limits({"address": "GO:SP", "writable": True}),
        scenario("warm", {"overrides": {"GO:SP": 1}}),
    )()

    document = build_facility(
        write_tree(tmp_path / "facility", tree), project_name=PROJECT, extra_checks=FRAMEWORK_CHECKS
    )

    assert [s["overrides"] for s in document["scenarios"]] == [{"GO:SP": 1}]


def test_an_override_on_a_bool_setpoint_with_a_bare_record_stops(tmp_path: Path) -> None:
    tree = _plain(
        append("records/channels.yaml", GO_SP),
        limits({"address": "GO:SP", "confirm": False}),
        scenario("warm", {"overrides": {"GO:SP": 1}}),
    )()

    with pytest.raises(FacilityBuildError) as stopped:
        build_facility(
            write_tree(tmp_path / "facility", tree),
            project_name=PROJECT,
            extra_checks=FRAMEWORK_CHECKS,
        )

    assert str(stopped.value) == (
        "facility: behaviour-invalid: scenario warm — `overrides.GO:SP` writes GO:SP, which "
        "limits.yaml locks; fix: remove `overrides.GO:SP`, or make GO:SP writable in "
        "limits.yaml"
    )


def test_a_tree_without_limits_builds(tmp_path: Path) -> None:
    root = write_tree(tmp_path / "facility", plain_tree())
    assert not (root / "limits.yaml").exists()
    assert "limits" not in build_facility(root, project_name=PROJECT, extra_checks=FRAMEWORK_CHECKS)


# --- the prepare contract ----------------------------------------------------------


def _engine_module(name: str) -> Any:
    from importlib.metadata import entry_points

    from osprey_connectors.simulation.engines import ENGINE_GROUP

    return entry_points(group=ENGINE_GROUP)[name].load()


def _prepare_sr_returns(monkeypatch: pytest.MonkeyPatch, returned: Any) -> None:
    """Make ``pyat.prepare`` return ``returned`` for model SR, as written otherwise."""
    pyat = _engine_module("pyat")
    original = pyat.prepare

    def prepare(deck: Any, settings: Any, *, model: str | None = None) -> Any:
        if model == "SR":
            return returned
        return original(deck, settings, model=model)

    monkeypatch.setattr(pyat, "prepare", prepare)


@pytest.mark.parametrize(
    ("returned", "detail"),
    [
        (SimpleNamespace(solve="periodic"), "no `length_m`"),
        (SimpleNamespace(length_m=12.0), "no `solve`"),
        (SimpleNamespace(solve=1, length_m=12.0), "`solve` 1, which is not a str"),
        (
            SimpleNamespace(solve="periodic", length_m="12"),
            "`length_m` '12', which is not a number of metres",
        ),
        (
            SimpleNamespace(solve="periodic", length_m=0.0),
            "`length_m` 0.0, which is not a finite number > 0",
        ),
        (
            SimpleNamespace(solve="periodic", length_m=float("nan")),
            "`length_m` nan, which is not a finite number > 0",
        ),
        (None, "no `solve`"),
    ],
    ids=["no-length", "no-solve", "solve-int", "length-str", "length-zero", "length-nan", "none"],
)
def test_a_prepare_return_off_the_contract_stops_engine_invalid(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, returned: Any, detail: str
) -> None:
    pytest.importorskip("at")
    _prepare_sr_returns(monkeypatch, returned)

    with pytest.raises(FacilityBuildError) as stopped:
        build_facility(
            write_tree(tmp_path / "facility", deck_tree()),
            project_name=PROJECT,
            extra_checks=FRAMEWORK_CHECKS,
        )

    assert stopped.value.format_message() == (
        f"facility: engine-invalid: model SR — the prepare of engine pyat for model SR returns "
        f"{detail}; fix: make `pyat.prepare` return solve and length_m"
    )


def test_a_prepare_return_carrying_more_builds(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    pytest.importorskip("at")
    pyat = _engine_module("pyat")
    original = pyat.prepare
    lengths: dict[str, float] = {}

    def prepare(deck: Any, settings: Any, *, model: str | None = None) -> Any:
        prepared = original(deck, settings, model=model)
        if model != "SR":
            return prepared
        lengths["SR"] = prepared.length_m
        # An int length and further fields are inside the contract.
        return SimpleNamespace(solve="periodic", length_m=int(prepared.length_m) or 1, extra=1)

    monkeypatch.setattr(pyat, "prepare", prepare)

    document = build_facility(
        write_tree(tmp_path / "facility", deck_tree()),
        project_name=PROJECT,
        extra_checks=FRAMEWORK_CHECKS,
    )

    sr = next(record for record in document["models"] if record["name"] == "SR")
    assert sr["periodic"] is True
    assert sr["length"] == float(int(lengths["SR"]) or 1)


def test_a_deckless_model_is_never_prepared(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def prepare(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("prepare called for a deckless model")

    monkeypatch.setattr(_engine_module("pyat"), "prepare", prepare)
    tree = _plain(put("simulation/models.yaml", [NO_DECK]))()

    document = build_facility(
        write_tree(tmp_path / "facility", tree), project_name=PROJECT, extra_checks=FRAMEWORK_CHECKS
    )

    assert "optics" in [record["name"] for record in document["models"]]


def test_a_deck_on_the_injection_engine_stops_with_the_engines_text(tmp_path: Path) -> None:
    pytest.importorskip("at")
    tree = _deck(
        on_model("SR", lambda record: record.update(engine="injection", wiring=[])),
    )()

    with pytest.raises(FacilityBuildError) as stopped:
        build_facility(
            write_tree(tmp_path / "facility", tree),
            project_name=PROJECT,
            extra_checks=FRAMEWORK_CHECKS,
        )

    assert stopped.value.kind == "engine-invalid"
    assert "the injection engine reads no deck" in str(stopped.value)


def test_preparing_a_deck_on_the_injection_engine_keeps_the_engines_stop(tmp_path: Path) -> None:
    """The prepare step itself: the engine's own stop, never an ``AttributeError``."""
    from osprey_facility import compute

    run = compute._Run(
        document={
            "models": [
                {"name": "CHAIN", "engine": "injection", "deck": "simulation/decks/sr.json"},
                {"name": "QUIET", "engine": "injection"},
            ]
        },
        facility_dir=tmp_path,
        fixes=[],
    )

    assert compute._prepare_decks(run) == {}
    (stop,) = run.errors
    assert stop.format_message() == (
        "facility: engine-invalid: model CHAIN — the injection engine reads no deck, so it "
        "prepares none; fix: drop the model's deck"
    )
