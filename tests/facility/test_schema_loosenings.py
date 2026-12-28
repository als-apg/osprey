"""The facility schema modules and the NARAD seeds they start from.

The seeds are vendored byte for byte, so their digests are pinned here and in
the seeds README; a copy that drifted from the recorded upstream commit fails
before anything is built on it.
"""

from __future__ import annotations

import hashlib
import importlib.util
import re
from pathlib import Path

import pytest
import yaml

from osprey_facility.sources import SET_VALUED_SLOTS

REPO_ROOT = Path(__file__).resolve().parents[2]
TOOLS_DIR = REPO_ROOT / "packages" / "osprey-facility" / "tools" / "facility_schema"
SEEDS_DIR = TOOLS_DIR / "seeds"
SCHEMA_DIR = REPO_ROOT / "packages" / "osprey-facility" / "src" / "osprey_facility" / "schema"

#: The upstream commit the seeds were copied from.
SEED_COMMIT = "02f64d5"

#: sha256 of each vendored seed at :data:`SEED_COMMIT`.
SEED_DIGESTS = {
    "canonical_ingest.yaml": "2efa863505615c555449d575343534463eda7ed23fe296760eeeed78776e9a91",
    "facility_bindings.yaml": "252208465d48ef582b031fc61be2371754eab6dec10582c933e42b54e53c6849",
    "concept_vocabulary.yaml": "48b1dc6cf7b96721706e9b0bdfc286a6224e59f6fa123d2275ffda86dee14b64",
    "shared_semantics.yaml": "f1836e33402f1ffb63d7518ef966374beb2581780cfbf7f3a3b57710717f6629",
}

#: The top-level slots of the facility file, in order.
FACILITY_SLOTS = [
    "schema",
    "identity",
    "classes",
    "signals",
    "relation_types",
    "places",
    "devices",
    "channels",
    "groups",
    "models",
    "limits",
    "scenarios",
    "relations",
    "documents",
    "machine_state",
]

#: Words that name one facility, matched case-sensitively. Each is spelled with
#: a character class so this module does not name the facility itself.
FACILITY_WORDS = (
    r"\bA[L]S\b",
    r"\bl[b]l\b",
    r"\bLBN[L]\b",
    r"\bSPEA[R]\d*\b",
    r"\bNSL[S]\b",
    r"\bUIT[F]\b",
    r"\bJLa[b]\b",
    r"\bCEBA[F]\b",
    r"\bSLA[C]\b",
)

#: Accelerator words the core module never uses, matched case-insensitively.
#: The measurement block's pyAML words (bpm, hcor, vcor, quad, sext, tune,
#: chromaticity, rf and the step keys) are that outside format's own and exempt.
ACCELERATOR_WORDS = (
    r"\baccelerators?\b",
    r"\bbeam(line)?s?\b",
    r"\bmagnets?\b",
    r"\bquadrupoles?\b",
    r"\bsextupoles?\b",
    r"\bdipoles?\b",
    r"\bcorrectors?\b",
    r"\bsynchrotrons?\b",
    r"\bboosters?\b",
    r"\blinacs?\b",
    r"\bstorage\b",
    r"\belectrons?\b",
)

#: The classes the vocabulary adds to the seed's class tree, each with its
#: parent and whether it is abstract.
VOCABULARY_ADDITIONS = {
    "Septum": ("Magnet", False),
    "Kicker": ("Magnet", False),
    "SkewQuadrupole": ("Quadrupole", False),
    "SkewSextupole": ("Sextupole", False),
    "SkewOctupole": ("Octupole", False),
    "CombinedFunctionMagnet": ("Magnet", False),
    "Infrastructure": ("AcceleratorDevice", True),
    "PowerSupply": ("Infrastructure", False),
    "ElectronicsChassis": ("Infrastructure", False),
    "Host": ("Infrastructure", False),
    "NetworkSwitch": ("Infrastructure", False),
    "ControlApplication": ("Infrastructure", False),
    "Circuit": ("Infrastructure", False),
    "UtilityLoop": ("Infrastructure", False),
    "Unidentified": ("AcceleratorDevice", False),
}


def _load(name: str) -> dict:
    return yaml.safe_load((SCHEMA_DIR / name).read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def core() -> dict:
    return _load("core.yaml")


@pytest.fixture(scope="module")
def vocabulary() -> dict:
    return _load("vocabulary.yaml")


def _attrs(core: dict, cls: str) -> dict:
    return core["classes"][cls]["attributes"]


# --- the vendored seeds -------------------------------------------------------


@pytest.mark.parametrize("seed", sorted(SEED_DIGESTS))
def test_vendored_seed_matches_its_pinned_digest(seed: str) -> None:
    digest = hashlib.sha256((SEEDS_DIR / seed).read_bytes()).hexdigest()
    assert digest == SEED_DIGESTS[seed]


def test_seeds_dir_holds_exactly_the_four_seeds_and_the_readme() -> None:
    names = sorted(path.name for path in SEEDS_DIR.iterdir())
    assert names == sorted([*SEED_DIGESTS, "README.md"])


def test_readme_records_the_commit_and_every_digest() -> None:
    readme = (SEEDS_DIR / "README.md").read_text(encoding="utf-8")
    assert f"commit `{SEED_COMMIT}`" in readme
    for seed, digest in SEED_DIGESTS.items():
        assert f"| `{seed}` | `{digest}` |" in readme


# --- the schema modules -------------------------------------------------------


def test_module_names(core: dict, vocabulary: dict) -> None:
    assert core["name"] == "osprey.facility.core"
    assert vocabulary["name"] == "osprey.facility.vocabulary"
    assert "vocabulary" in core["imports"]


def test_schema_view_resolves_core_with_its_vocabulary() -> None:
    from linkml_runtime.utils.schemaview import SchemaView

    view = SchemaView(str(SCHEMA_DIR / "core.yaml"))
    assert "Facility" in view.all_classes()
    assert "BeamPositionMonitor" in view.all_classes()
    assert "signal_role_enum" in view.all_enums()


def test_facility_is_the_one_tree_root_with_exactly_the_twelve_slots(core: dict) -> None:
    roots = [name for name, cls in core["classes"].items() if cls.get("tree_root")]
    assert roots == ["Facility"]
    assert list(_attrs(core, "Facility")) == FACILITY_SLOTS


def test_channel_declares_an_optional_signal(core: dict) -> None:
    signal = _attrs(core, "Channel")["signal"]
    assert not signal.get("required")
    assert not signal.get("multivalued")
    assert signal.get("range", core["default_range"]) == "string"


def test_a_group_has_no_signals_slot(core: dict) -> None:
    assert "signals" not in _attrs(core, "Group")
    assert "SignalSentence" not in core["classes"]


def test_device_attributes_is_a_free_map(core: dict) -> None:
    assert _attrs(core, "Device")["attributes"]["range"] == "Any"
    assert core["classes"]["Any"]["class_uri"] == "linkml:Any"


def test_scenario_record_shape(core: dict) -> None:
    scenario = _attrs(core, "Scenario")
    assert list(scenario) == [
        "name",
        "description",
        "overrides",
        "errors",
        "channel_faults",
        "archiver",
        "logbook",
        "sessions",
        "requests",
        "drivers",
        "couple",
        "noise",
        "still",
        "clock",
        "writes_per_step",
    ]
    errors = scenario["errors"]
    assert errors["range"] == "Any" and not errors.get("multivalued")
    for part in (
        "`channels` `{<address>: {<field>: <value>}}`",
        "`devices` `{<device>: {<field>: <value>}}`",
        "`elements` `{<place>: {<element>: {<field>: <value>}}}`",
        "`places` `{<place>: {<field>: <value>}}`",
    ):
        assert part in errors["description"]
    assert "stuck" not in errors["description"]
    channel_faults = scenario["channel_faults"]
    assert channel_faults["range"] == "Any" and not channel_faults.get("multivalued")
    for word in ("stuck", "frozen", "disconnected", "unreachable"):
        assert f"`{word}`" in channel_faults["description"]


def test_measurement_block(core: dict) -> None:
    measurement = _attrs(core, "Measurement")
    assert list(measurement)[:3] == ["kinds", "groups", "instruments"]
    kinds = measurement["kinds"]
    assert kinds.get("multivalued") and not kinds.get("list_elements_ordered")
    for slot in ("groups", "instruments"):
        assert measurement[slot]["range"] == "Any" and not measurement[slot].get("multivalued")
    assert not any(slot and slot.get("required") for slot in measurement.values())


def test_wiring_drives_element_or_slices_with_an_engine_block(core: dict) -> None:
    wiring = _attrs(core, "Wiring")
    for slot in ("id", "on", "inputs", "reads", "element", "slices", "engine", "calibration"):
        assert slot in wiring
    assert "address" not in wiring
    for entry in ("WiringInput", "WiringRead"):
        assert "address" in _attrs(core, entry)
    for computed in ("direction", "value_range"):
        assert not wiring[computed].get("required")
    for entry in ("WiringInput", "WiringRead"):
        for computed in ("unit", "default"):
            assert not _attrs(core, entry)[computed].get("required")
    assert set(_attrs(core, "Slice")) == {"element", "weight", "factor", "device", "curve"}
    assert set(_attrs(core, "Calibration")) == {"curve", "inverse", "energy_scaling"}


def test_limits_are_records_only(core: dict) -> None:
    assert set(_attrs(core, "Limits")) == {"records"}
    assert "LimitDefaults" not in core["classes"]
    record = _attrs(core, "LimitRecord")
    assert set(record) - {"address"} == {
        "min_value",
        "max_value",
        "max_step",
        "writable",
        "confirm",
    }


def test_the_machine_state_list_names_channels_and_requires_nothing_else(core: dict) -> None:
    section = _attrs(core, "Facility")["machine_state"]
    assert section["range"] == "MachineStateEntry" and not section.get("required")
    entry = _attrs(core, "MachineStateEntry")
    assert list(entry) == ["channel", "system", "kind", "limit"]
    assert [name for name, slot in entry.items() if slot.get("required")] == ["channel"]
    assert list(core["enums"][entry["kind"]["range"]]["permissible_values"]) == [
        "setting",
        "switch",
        "reading",
    ]
    limit = _attrs(core, "MachineStateLimit")
    assert {name: slot["range"] for name, slot in limit.items()} == {
        "absolute": "float",
        "relative": "float",
    }


def test_every_record_kind_carries_provenance(core: dict) -> None:
    for cls in ("Place", "Device", "Channel", "Group", "Model", "Wiring", "Relation"):
        assert _attrs(core, cls)["provenance"]["range"] == "Provenance"
    assert set(_attrs(core, "Provenance")) == {
        "sources",
        "fixes",
        "defaults",
        "place_from",
        "rules",
    }


def test_every_multivalued_slot_but_the_sets_keeps_source_order(core: dict) -> None:
    ordered, unordered = set(), set()
    for cls_name, cls in core["classes"].items():
        for slot_name, slot in (cls.get("attributes") or {}).items():
            if slot and slot.get("multivalued"):
                target = ordered if slot.get("list_elements_ordered") else unordered
                target.add((cls_name, slot_name))
    assert unordered == SET_VALUED_SLOTS
    for named in ("slices", "options", "shape", "clamp"):
        assert any(slot == named for _, slot in ordered), named


def test_seed_declares_pulse_and_gate(core: dict) -> None:
    seed = _attrs(core, "Behaviour")
    assert seed["pulse"]["range"] == "Pulse" and seed["pulse"]["inlined"]
    assert seed["gate"]["range"] == "Gate" and seed["gate"]["inlined"]
    assert set(_attrs(core, "Pulse")) == {"driver", "enable"}
    assert all(slot.get("required") for slot in _attrs(core, "Pulse").values())
    gate = _attrs(core, "Gate")
    assert set(gate) == {"inputs", "gated"}
    assert gate["inputs"]["range"] == "GateInput" and gate["gated"]["range"] == "Any"
    assert set(_attrs(core, "GateInput")) == {"address", "blocking_label"}


def _seed(**keys: object):
    from osprey_facility.schema import core as model

    return model.Behaviour.model_validate(keys)


def test_a_seed_with_a_pulse_loads() -> None:
    seed = _seed(start=[0.0] * 4, pulse={"driver": "SEK:SP", "enable": "SEK:ON"})
    assert (seed.pulse.driver, seed.pulse.enable) == ("SEK:SP", "SEK:ON")


def test_a_seed_with_a_gate_beside_start_loads() -> None:
    seed = _seed(start=1.0, gate={"inputs": {"STOP:A": "Closed", "STOP:B": "In"}, "gated": 0.1})
    inputs = seed.gate.inputs
    assert list(inputs) == ["STOP:A", "STOP:B"]
    labels = [term if isinstance(term, str) else term.blocking_label for term in inputs.values()]
    assert labels == ["Closed", "In"]
    assert seed.gate.gated == 0.1
    assert (
        _seed(start="On", gate={"inputs": {"STOP:A": "Closed"}, "gated": "Off"}).gate.gated == "Off"
    )


@pytest.mark.parametrize(
    ("keys", "type_", "loc"),
    [
        (
            {"pulse": {"driver": "A", "enable": "B", "rise": 3}},
            "extra_forbidden",
            ("pulse", "rise"),
        ),
        ({"pulse": {"driver": "A"}}, "missing", ("pulse", "enable")),
        ({"pulse": {"enable": "B"}}, "missing", ("pulse", "driver")),
        (
            {"gate": {"inputs": {"A": "Closed"}, "gated": 0.1, "delay": 2}},
            "extra_forbidden",
            ("gate", "delay"),
        ),
        ({"gate": {"inputs": {"A": "Closed"}}}, "missing", ("gate", "gated")),
        ({"gate": {"gated": 0.1}}, "missing", ("gate", "inputs")),
    ],
)
def test_unknown_or_missing_pulse_and_gate_keys_are_refused(
    keys: dict, type_: str, loc: tuple[str, str]
) -> None:
    from pydantic import ValidationError

    with pytest.raises(ValidationError) as caught:
        _seed(start=1.0, **keys)
    assert [(error["type"], error["loc"]) for error in caught.value.errors()] == [(type_, loc)]


@pytest.mark.parametrize(
    ("pattern", "flags"),
    [(word, 0) for word in FACILITY_WORDS] + [(word, re.IGNORECASE) for word in ACCELERATOR_WORDS],
)
def test_core_names_no_facility_or_accelerator_word(pattern: str, flags: int) -> None:
    text = (SCHEMA_DIR / "core.yaml").read_text(encoding="utf-8")
    hits = [line for line in text.splitlines() if re.search(pattern, line, flags)]
    assert hits == []


def test_the_word_checks_would_catch_a_hit() -> None:
    assert re.search(ACCELERATOR_WORDS[1], "a Beam line", re.IGNORECASE)
    assert re.search(FACILITY_WORDS[0], "the " + "A" + "LS demo")


def test_vocabulary_keeps_the_seed_class_tree_and_signal_roles(vocabulary: dict) -> None:
    seed = yaml.safe_load((SEEDS_DIR / "shared_semantics.yaml").read_text(encoding="utf-8"))
    wrappers = {"SemanticDataset", "SemanticDeviceRecord"}
    seed_tree = {
        name: (cls.get("is_a"), bool(cls.get("abstract")))
        for name, cls in seed["classes"].items()
        if name not in wrappers
    }
    tree = {
        name: (cls.get("is_a"), bool(cls.get("abstract")))
        for name, cls in vocabulary["classes"].items()
    }
    assert {name: tree[name] for name in seed_tree} == seed_tree
    assert {
        name: kind for name, kind in tree.items() if name not in seed_tree
    } == VOCABULARY_ADDITIONS
    seed_roles = seed["enums"]["semantic_signal_enum"]["permissible_values"]
    roles = vocabulary["enums"]["signal_role_enum"]["permissible_values"]
    assert list(roles)[: len(seed_roles)] == list(seed_roles)


def test_vocabulary_carries_aliases_and_property_names(vocabulary: dict) -> None:
    classes = vocabulary["classes"]
    assert "BPM" in classes["BeamPositionMonitor"]["aliases"]
    roles = vocabulary["enums"]["signal_role_enum"]["permissible_values"]
    assert roles["current_setpoint"]["aliases"]
    properties = vocabulary["enums"]["property_name_enum"]["permissible_values"]
    assert {"betax", "betay", "etax", "s_position", "length"} <= set(properties)
    assert all(value["aliases"] for value in properties.values())


# --- the loosenings table -----------------------------------------------------

_SCRIPT = TOOLS_DIR / "loosenings.py"
_spec = importlib.util.spec_from_file_location("facility_schema_loosenings", _SCRIPT)
assert _spec and _spec.loader
loosenings = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(loosenings)


@pytest.fixture(scope="module")
def rows() -> list[dict]:
    return _load("loosenings.yaml")["rows"]


def _required_seed_slots() -> set[tuple[str, str]]:
    """Every required slot of the seeds, read here without the script."""
    pairs = set()
    for seed in SEED_DIGESTS:
        schema = yaml.safe_load((SEEDS_DIR / seed).read_text(encoding="utf-8"))
        for name, slot in (schema.get("slots") or {}).items():
            if isinstance(slot, dict) and slot.get("required") is True:
                pairs.add((seed, name))
    return pairs


def test_committed_table_is_what_the_script_writes() -> None:
    committed = (SCHEMA_DIR / "loosenings.yaml").read_text(encoding="utf-8")
    assert committed == loosenings.render()


def test_every_required_seed_slot_has_exactly_one_row(rows: list[dict]) -> None:
    keys = [(row["seed"], row["slot"]) for row in rows]
    assert len(keys) == len(set(keys))
    assert set(keys) == _required_seed_slots()
    assert len(keys) == 40
    assert sum(seed == "canonical_ingest.yaml" for seed, _ in keys) == 22


def test_every_fate_is_one_of_the_four_shapes(rows: list[dict]) -> None:
    shape = re.compile(r"^(dropped|optional|header|renamed:[A-Za-z_][A-Za-z0-9_]*)$")
    assert [row for row in rows if not shape.match(row["fate"])] == []
    assert all(row["why"] for row in rows)


def test_every_renamed_slot_exists_in_core(rows: list[dict], core: dict) -> None:
    slots = {name for cls in core["classes"].values() for name in (cls.get("attributes") or {})}
    renamed = {row["fate"].split(":", 1)[1] for row in rows if row["fate"].startswith("renamed:")}
    assert renamed - slots == set()


def test_headline_loosenings(rows: list[dict]) -> None:
    fate = {(row["seed"], row["slot"]): row["fate"] for row in rows}
    assert fate["canonical_ingest.yaml", "beamline_sections"] == "optional"
    assert fate["canonical_ingest.yaml", "devices"] == "optional"
    assert fate["canonical_ingest.yaml", "raw_type"] == "dropped"
    assert fate["canonical_ingest.yaml", "source_section_id"] == "optional"
    assert fate["canonical_ingest.yaml", "unit"] == "optional"
    assert fate["facility_bindings.yaml", "control_system"] == "dropped"
    assert fate["facility_bindings.yaml", "binding_id"] == "renamed:id"
    assert fate["facility_bindings.yaml", "canonical_device_id"] == "renamed:on"
    for seed in ("canonical_ingest.yaml", "facility_bindings.yaml", "shared_semantics.yaml"):
        assert fate[seed, "facility"] == "header"


def test_script_refuses_a_required_slot_it_does_not_decide(tmp_path: Path) -> None:
    for seed in SEED_DIGESTS:
        (tmp_path / seed).write_bytes((SEEDS_DIR / seed).read_bytes())
    extra = tmp_path / "canonical_ingest.yaml"
    extra.write_text(
        extra.read_text(encoding="utf-8") + "\n  new_slot:\n    required: true\n",
        encoding="utf-8",
    )
    with pytest.raises(SystemExit, match="undecided required slot: canonical_ingest.yaml new_slot"):
        loosenings.render(tmp_path)


def test_script_reads_only_the_vendored_seeds() -> None:
    source = _SCRIPT.read_text(encoding="utf-8")
    assert "narad-uitf" not in source
    assert loosenings.SEEDS_DIR == SEEDS_DIR
    assert set(loosenings.SEED_FILES) == set(SEED_DIGESTS)
