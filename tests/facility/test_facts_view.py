"""The agent facts view: what every render carries as ``data/facility_facts.*``.

``render_facility_outputs`` writes ``facility_facts.json`` (the identity, the
place levels, the places with the devices at or under each, each device class
with its count, aliases and groups, the roles and signals the channels use,
each model with whether the render serves it, and the channel count) and
``facility_facts.md`` (the same facts as one page) into each render's
``data/``. The agent context reads the name and the facts from that file, and
reads a render without one as a facility with no sources.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest
import yaml

from osprey.cli.templates import claude_code
from osprey.cli.templates.manager import TemplateManager
from osprey.facility.views.facts import (
    FACTS_FILE,
    FACTS_PAGE,
    FACTS_SCHEMA,
    FACTS_TEMPLATE,
    facts_document,
    hook_measurement,
    parsed_facility_file,
    read_facts,
    render_facts_page,
    zero_source_facts,
)
from osprey.facility.views.outputs import render_facility_outputs
from osprey_facility import TEXTURE
from osprey_facility.build import build_facility
from osprey_facility.errors import FacilityFileError
from osprey_facility.records import FacilityRecords
from osprey_facility.validate import FACILITY_HEADER, vocabulary
from tests._builds import FRAMEWORK_CHECKS
from tests._facility_file import FACILITY_V5, write_facility_document, write_facility_v4
from tests.facility._pyaml_trees import measured_tree
from tests.facility._synthetic_trees import BPM, QUAD, plain_tree, write_tree

if TYPE_CHECKING:
    from tests.facility.conftest import BuiltProject, MachinelessBuild

pytestmark = [pytest.mark.slow]

FACTS = f"data/{FACTS_FILE}"
PAGE = f"data/{FACTS_PAGE}"
NO_CHANNELS = "The facility file holds no channels yet."

ZERO_MODELS = [
    {"name": TEXTURE, "engine": TEXTURE, "simulated": True, "solve": None, "periodic": None}
]


def _built_facts(built: BuiltProject) -> dict[str, Any]:
    facts: dict[str, Any] = json.loads((built.build_dir / FACTS).read_bytes())
    return facts


def _context(render_root: Path, config: dict[str, Any]) -> dict[str, Any]:
    manager = TemplateManager()
    return claude_code.build_claude_code_context(
        manager.template_root, manager.jinja_env, render_root, config
    )


def _rendered_config(built: BuiltProject) -> dict[str, Any]:
    config: dict[str, Any] = yaml.safe_load(
        (built.build_dir / "config.yml").read_text(encoding="utf-8")
    )
    return config


# --- the written files ---------------------------------------------------------------


def test_every_render_writes_the_facts_and_their_page(
    built_demo: BuiltProject,
) -> None:
    assert built_demo.outputs
    for outputs in built_demo.outputs:
        facts = json.loads(outputs.files[FACTS])
        assert sorted(facts) == [
            "channel_count",
            "device_classes",
            "hierarchy_levels",
            "identity",
            "measurement_kinds",
            "measurement_models",
            "models",
            "place_levels",
            "places",
            "schema",
            "served_quantities",
            "snapshot",
            "unplaced_devices",
            "vocabulary",
        ]
        assert FACTS_SCHEMA == "osprey.facility.facility_facts/4"
        assert facts["schema"] == FACTS_SCHEMA
        page = outputs.files[PAGE].decode("utf-8")
        assert page == render_facts_page(facts)
        assert page.startswith(f"schema: {FACTS_SCHEMA}\n")
        assert page.endswith("\n") and not page.endswith("\n\n")


def test_the_facts_are_the_facility_files(built_demo: BuiltProject) -> None:
    facility = built_demo.facility
    facts = _built_facts(built_demo)

    assert facts["identity"] == {
        "code": facility["identity"]["code"],
        "name": facility["identity"]["name"],
        "description": facility["identity"]["description"],
    }
    assert facts["identity"]["description"]
    assert facts["place_levels"] == ["building", "system", "row", "sector", "girder", "rack"]
    assert facts["hierarchy_levels"] == ["system", "sector"]
    assert facts["channel_count"] == len(facility["channels"])
    assert list(facts["measurement_models"]) == ["BR", "BTS", "LTB", "SR"]
    for model, record in facts["measurement_models"].items():
        assert record["path"] == f"data/pyaml/{model}/configuration.yaml"
    assert facts["snapshot"] is None
    assert facts["models"] == [
        {"name": "BR", "engine": "pyat", "simulated": True, "solve": "periodic", "periodic": True},
        {
            "name": "BTS",
            "engine": "pyat",
            "simulated": True,
            "solve": "single_pass",
            "periodic": False,
        },
        {
            "name": "LTB",
            "engine": "pyat",
            "simulated": True,
            "solve": "single_pass",
            "periodic": False,
        },
        {"name": "SR", "engine": "pyat", "simulated": True, "solve": "periodic", "periodic": True},
        {"name": TEXTURE, "engine": TEXTURE, "simulated": True, "solve": None, "periodic": None},
    ]
    assert sorted(facts["served_quantities"]) == ["BTS", "LTB"]
    devices = {device["id"]: device for device in facility["devices"]}
    for line, entries in facts["served_quantities"].items():
        assert [entry["quantity"] for entry in entries] == ["bpm_x", "bpm_y"] * 6
        for entry in entries:
            bpm = entry["address"].split(":")[3]
            assert entry["s"] == devices[f"{line}/BPM{bpm}"]["s"]
            assert entry["s_source"] is None and entry["accepted"] is True


def _models_of(facts: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {model["name"]: model for model in facts["models"]}


def test_a_ring_with_no_stated_solve_is_periodic_and_a_single_pass_line_is_not(
    tmp_path: Path,
) -> None:
    from tests.facility._pyaml_trees import built_document

    document, _ = built_document(tmp_path / "tree", measured_tree())
    models = _models_of(facts_document(FacilityRecords(document), ["SR", "LINE"], "demo"))

    assert models["SR"]["solve"] is None
    assert models["SR"]["periodic"] is True
    assert models["LINE"]["solve"] == "single_pass"
    assert models["LINE"]["periodic"] is False
    assert models[TEXTURE]["periodic"] is None


def test_a_pyorbit_model_is_single_pass(tmp_path: Path) -> None:
    import shutil

    from osprey import repo_layout

    fixture = Path(__file__).resolve().parents[1] / "fixtures" / "pyorbit_machine"
    facility_dir = tmp_path / repo_layout.entry("facility").path
    shutil.copytree(fixture, facility_dir)
    document = build_facility(facility_dir, project_name="p", extra_checks=FRAMEWORK_CHECKS)

    models = _models_of(facts_document(FacilityRecords(document), ["LINE"], "p"))

    assert models["LINE"]["engine"] == "pyorbit"
    assert models["LINE"]["periodic"] is False


def _page_models(facts: dict[str, Any]) -> str:
    page = render_facts_page(facts)
    return page[page.index("## Models") : page.index("## Device classes")]


def test_the_page_shows_the_path_only_when_a_served_model_is_single_pass() -> None:
    facts = zero_source_facts({"code": "lab", "name": "lab", "description": None})
    ring = {"engine": "pyat", "simulated": True, "solve": None, "periodic": True}
    line = {"engine": "pyat", "simulated": True, "solve": "single_pass", "periodic": False}

    facts["models"] = [{"name": "SR", **ring}, *ZERO_MODELS]
    ring_only = _page_models(facts)
    assert ring_only == (
        "## Models\n\n"
        "| Model | Engine | Served | Solve |\n"
        "|---|---|---|---|\n"
        "| `SR` | pyat | yes | - |\n"
        f"| `{TEXTURE}` | {TEXTURE} | yes | - |\n"
        "\n"
    )

    facts["models"] = [{"name": "SR", **ring}, {"name": "LINE", **line, "simulated": False}]
    assert _page_models(facts) == (
        "## Models\n\n"
        "| Model | Engine | Served | Solve |\n"
        "|---|---|---|---|\n"
        "| `SR` | pyat | yes | - |\n"
        "| `LINE` | pyat | no | single_pass |\n"
        "\n"
    )

    facts["models"] = [{"name": "SR", **ring}, {"name": "LINE", **line}, *ZERO_MODELS]
    assert _page_models(facts) == (
        "## Models\n\n"
        "| Model | Engine | Served | Solve | Path |\n"
        "|---|---|---|---|---|\n"
        "| `SR` | pyat | yes | - | periodic |\n"
        "| `LINE` | pyat | yes | single_pass | single pass |\n"
        f"| `{TEXTURE}` | {TEXTURE} | yes | - | - |\n"
        "\n"
        "A periodic model's path closes on itself; a single-pass model's path does not, "
        "so it has no closed orbit, tunes or chromaticity.\n"
        "\n"
    )


def test_a_schema_3_file_is_read_as_zero_sources(tmp_path: Path) -> None:
    (tmp_path / "data").mkdir()
    older = zero_source_facts({"code": "other", "name": "Other", "description": None})
    older["schema"] = "osprey.facility.facility_facts/3"
    (tmp_path / "data" / FACTS_FILE).write_text(json.dumps(older), encoding="utf-8")

    assert read_facts(tmp_path, "lab") == zero_source_facts(
        {"code": "lab", "name": "lab", "description": None}
    )


def test_only_a_file_with_no_channel_says_it_holds_none(
    built_machineless: MachinelessBuild, built_demo: BuiltProject
) -> None:
    assert built_machineless.exit_code == 0, built_machineless.output

    page = (built_machineless.repo / "build" / PAGE).read_text(encoding="utf-8")
    assert NO_CHANNELS in page
    assert "# machineless\n" in page
    built_page = (built_demo.repo / "build" / PAGE).read_text(encoding="utf-8")
    assert NO_CHANNELS not in built_page


def test_each_device_class_carries_its_count_aliases_and_groups(
    built_demo: BuiltProject,
) -> None:
    facility = built_demo.facility
    classes = _built_facts(built_demo)["device_classes"]

    class_of = {device["id"]: device["class"] for device in facility["devices"]}
    assert list(classes) == sorted(set(class_of.values()))
    authored: dict[str, list[str]] = {}
    for row in vocabulary()["classes"]:
        authored.setdefault(row["name"], []).extend(row.get("aliases") or [])
    for row in facility["classes"]:
        authored.setdefault(row["class"], []).extend(row.get("aliases") or [])
    for name, entry in classes.items():
        members = {device for device, cls in class_of.items() if cls == name}
        assert entry == {
            "count": len(members),
            "aliases": sorted(authored.get(name, [])),
            "groups": sorted(
                group["id"] for group in facility["groups"] if members & set(group["members"])
            ),
        }
    assert "SR/BPM" in classes["BeamPositionMonitor"]["groups"]
    assert classes["Quadrupole"]["aliases"]
    assert classes["Quadrupole"]["groups"]
    assert {"BPM", "PM"} <= set(classes["BeamPositionMonitor"]["aliases"])


def test_the_booster_and_ring_septa_are_a_septum_class(
    built_demo: BuiltProject,
) -> None:
    facts = _built_facts(built_demo)

    septum = facts["device_classes"]["Septum"]
    assert septum["count"] == 4
    assert septum["groups"] == ["BR/SEPTUM", "SR/SEPTUM"]
    assert "injection septum" in septum["aliases"]


def test_the_septum_waveform_signal_is_in_the_vocabulary(
    built_demo: BuiltProject,
) -> None:
    signal = _built_facts(built_demo)["vocabulary"]["signals"]["pulse_waveform"]

    assert signal["count"] == 1
    assert signal["roles"] == {"readback": 1}
    assert signal["description"]


def _class_count(devices: list[dict[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for device in devices:
        name = device.get("class") or "-"
        counts[name] = counts.get(name, 0) + 1
    return counts


def test_the_place_tree_counts_each_class_at_or_under_each_place(
    built_demo: BuiltProject,
) -> None:
    facility = built_demo.facility
    facts = _built_facts(built_demo)
    devices = facility["devices"]

    assert [place["id"] for place in facts["places"]] == sorted(
        place["id"] for place in facility["places"]
    )
    for place in facts["places"]:
        here = place["id"]
        under = [
            device
            for device in devices
            if device.get("place") in (here,)
            or str(device.get("place") or "").startswith(f"{here}/")
        ]
        assert place["devices"] == _class_count(under)
        assert place["names"] == sorted(set(place["names"]))
    top = [place for place in facts["places"] if "/" not in place["id"]]
    total = sum(n for place in top for n in place["devices"].values())
    assert total + sum(facts["unplaced_devices"].values()) == len(devices)
    assert facts["unplaced_devices"] == _class_count(
        [device for device in devices if device.get("place") is None]
    )


def test_the_vocabulary_counts_every_channel(built_demo: BuiltProject) -> None:
    facility = built_demo.facility
    facts = _built_facts(built_demo)
    used = facts["vocabulary"]
    channels = facility["channels"]

    assert sum(used["roles"].values()) == facts["channel_count"]
    assert (
        sum(entry["count"] for entry in used["signals"].values()) + used["unsigned_channels"]
        == facts["channel_count"]
    )
    for name, entry in used["signals"].items():
        recount: dict[str, int] = {}
        for channel in channels:
            if channel.get("signal") == name:
                role = channel.get("role") or "readback"
                recount[role] = recount.get(role, 0) + 1
        assert entry["roles"] == recount
    assert used["paired_setpoints"] == sum(
        1
        for channel in channels
        if channel.get("role") == "setpoint" and channel.get("pair") not in (None, channel["id"])
    )
    described = {row["name"]: row.get("description") for row in facility["signals"]}
    assert used["signals"]
    for name, entry in used["signals"].items():
        assert entry["description"] == described.get(name)
    assert any(entry["description"] for entry in used["signals"].values())


def _keys(value: Any) -> list[str]:
    if isinstance(value, dict):
        return [str(key) for key in value] + [k for item in value.values() for k in _keys(item)]
    if isinstance(value, list):
        return [k for item in value for k in _keys(item)]
    return []


def test_no_key_of_the_facts_is_a_middle_layer_word(
    built_demo: BuiltProject,
) -> None:
    facts = _built_facts(built_demo)
    pattern = re.compile(r"(?i)famil|field|subfield|devicelist|elementlist")

    assert [key for key in _keys(facts) if pattern.search(key)] == []


def test_places_classes_and_roles_read_off_a_hand_built_document() -> None:
    document = {
        "identity": {"code": "lab"},
        "places": [
            {"id": "A", "level": "area", "names": ["Zed", "Alpha", "Zed"]},
            {"id": "A/1"},
        ],
        "devices": [
            {"id": "A/1/Q", "class": QUAD, "place": "A/1"},
            {"id": "A/X", "place": "A"},
            {"id": "LOOSE", "class": BPM},
        ],
        "channels": [
            {"id": "Q:SP", "role": "setpoint", "signal": "current_setpoint"},
            {"id": "Q:SELF", "role": "setpoint", "pair": "Q:SELF"},
            {"id": "Q:RB", "signal": "current_readback"},
            {"id": "X:STAT", "role": "none"},
        ],
    }

    facts = facts_document(FacilityRecords(document), [TEXTURE], "lab")

    assert facts["places"] == [
        {"id": "A", "level": "area", "names": ["Alpha", "Zed"], "devices": {"-": 1, QUAD: 1}},
        {"id": "A/1", "level": None, "names": [], "devices": {QUAD: 1}},
    ]
    assert facts["unplaced_devices"] == {BPM: 1}
    used = facts["vocabulary"]
    assert used["roles"] == {"none": 1, "readback": 1, "setpoint": 2}
    assert used["paired_setpoints"] == 0
    assert used["unsigned_channels"] == 2
    assert {name: entry["roles"] for name, entry in used["signals"].items()} == {
        "current_readback": {"readback": 1},
        "current_setpoint": {"setpoint": 1},
    }


def test_two_renders_differing_in_served_models_write_different_facts(
    tmp_path: Path, built_demo: BuiltProject
) -> None:
    served = {}
    for name, models in (("all", None), ("none", [TEXTURE])):
        render_dir = tmp_path / name
        render_dir.mkdir()
        config = {"project_name": "demo", "simulation": {"models": models}}
        render_facility_outputs(
            render_dir,
            built_demo.facility,
            config,
            built_demo.facility_dir,
        )
        facts = json.loads((render_dir / FACTS).read_bytes())
        served[name] = {model["name"]: model["simulated"] for model in facts["models"]}

    assert served == {
        "all": {"BR": True, "BTS": True, "LTB": True, "SR": True, TEXTURE: True},
        "none": {"BR": False, "BTS": False, "LTB": False, "SR": False, TEXTURE: True},
    }


# --- facility-added classes ----------------------------------------------------------


def test_a_facility_added_class_reaches_the_facts_with_its_aliases(tmp_path: Path) -> None:
    tree = plain_tree()
    declared = {
        "class": "SkewQuad",
        "parent": QUAD,
        "aliases": ["Skew Quad", " skew quad ", "skew"],
    }
    tree["vocabulary/classes.yaml"] = [declared, {"class": "Spare", "parent": QUAD}]
    devices = tree["records/devices.yaml"]
    quad = next(device for device in devices if device["class"] == QUAD)
    quad["class"] = "SkewQuad"

    document = build_facility(
        write_tree(tmp_path / "facility", tree), project_name="p", extra_checks=FRAMEWORK_CHECKS
    )
    classes = facts_document(FacilityRecords(document), [TEXTURE], "p")["device_classes"]

    assert declared in document["classes"]
    assert list(classes) == sorted([BPM, "SkewQuad", "Spare"])
    assert classes["SkewQuad"]["count"] == 1
    assert classes["SkewQuad"]["aliases"] == ["Skew Quad", "skew"]
    assert classes["Spare"] == {"count": 0, "aliases": [], "groups": []}
    assert QUAD not in classes


def test_both_groups_over_the_same_device_are_listed(tmp_path: Path) -> None:
    tree = plain_tree()
    tree["records/groups.yaml"] = [
        {"id": "SR/QF", "members": ["SR/Q1"]},
        {"id": "SR/MAG", "members": ["SR/Q1"]},
    ]

    document = build_facility(
        write_tree(tmp_path / "facility", tree), project_name="p", extra_checks=FRAMEWORK_CHECKS
    )
    classes = facts_document(FacilityRecords(document), [TEXTURE], "p")["device_classes"]

    assert classes[QUAD]["groups"] == ["SR/MAG", "SR/QF"]
    assert classes[BPM]["groups"] == []


def test_every_group_holding_a_device_is_listed(tmp_path: Path) -> None:
    tree = plain_tree()
    tree["records/groups.yaml"] = [{"id": "SR/MAG", "members": ["SR/Q1"]}]

    document = build_facility(
        write_tree(tmp_path / "facility", tree), project_name="p", extra_checks=FRAMEWORK_CHECKS
    )
    classes = facts_document(FacilityRecords(document), [TEXTURE], "p")["device_classes"]

    assert classes[QUAD]["groups"] == ["SR/MAG"]


# --- zero sources --------------------------------------------------------------------


def test_a_facility_with_no_sources_has_the_zero_source_facts(tmp_path: Path) -> None:
    document = build_facility(
        tmp_path / "absent", project_name="my proj", extra_checks=FRAMEWORK_CHECKS
    )

    facts = facts_document(FacilityRecords(document), [TEXTURE], "my proj")

    assert facts == zero_source_facts({"code": "my_proj", "name": "my proj", "description": None})
    assert facts["device_classes"] == {}
    assert facts["models"] == ZERO_MODELS
    assert facts["measurement_models"] == {}
    assert "This facility's build holds no device class.\n" in render_facts_page(facts)


def test_a_render_with_no_facts_file_is_read_as_zero_sources(tmp_path: Path) -> None:
    assert read_facts(tmp_path, "1st-lab") == zero_source_facts(
        {"code": "x1st_lab", "name": "1st-lab", "description": None}
    )


def test_a_render_with_only_a_facility_file_takes_its_identity(tmp_path: Path) -> None:
    identity = {"code": "demo", "name": "Demo Lab", "description": "A demonstration."}
    (tmp_path / "facility.json").write_text(
        json.dumps({"schema": FACILITY_HEADER, "identity": identity}),
        encoding="utf-8",
    )

    assert read_facts(tmp_path, "other-project") == zero_source_facts(identity)


def test_an_unreadable_facts_file_is_read_as_zero_sources(tmp_path: Path) -> None:
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / FACTS_FILE).write_text("{", encoding="utf-8")

    assert read_facts(tmp_path, "lab")["device_classes"] == {}


def test_a_facts_file_missing_a_key_is_read_as_zero_sources(tmp_path: Path) -> None:
    (tmp_path / "data").mkdir()
    partial = zero_source_facts({"code": "other", "name": "Other", "description": None})
    del partial["measurement_models"]
    (tmp_path / "data" / FACTS_FILE).write_text(json.dumps(partial), encoding="utf-8")

    assert read_facts(tmp_path, "lab") == zero_source_facts(
        {"code": "lab", "name": "lab", "description": None}
    )


def test_a_schema_1_file_is_read_as_zero_sources(tmp_path: Path) -> None:
    (tmp_path / "data").mkdir()
    older = zero_source_facts({"code": "other", "name": "Other", "description": None})
    older["schema"] = "osprey.facility.facility_facts/1"
    (tmp_path / "data" / FACTS_FILE).write_text(json.dumps(older), encoding="utf-8")

    assert read_facts(tmp_path, "lab") == zero_source_facts(
        {"code": "lab", "name": "lab", "description": None}
    )


# --- the agent context ---------------------------------------------------------------


def test_an_unbuilt_project_context_carries_the_zero_source_facts(tmp_path: Path) -> None:
    # A framework-default render pins writes `never` with python's read/write
    # tools on, which the write-gate lint refuses unless writes-check is selected.
    (tmp_path / ".osprey-manifest.json").write_text(
        json.dumps({"artifacts": {"hooks": ["writes-check"]}}), encoding="utf-8"
    )
    ctx = _context(tmp_path, {"project_name": "lab", "facility": {"name": "Configured"}})

    assert ctx["facility_facts"] == zero_source_facts(
        {"code": "lab", "name": "lab", "description": None}
    )
    assert ctx["facility_name"] == "lab"
    assert ctx["pyaml_view_present"] is False
    assert ctx["measurement"] == {}


def test_the_built_context_reads_the_written_facts(built_demo: BuiltProject) -> None:
    facts = _built_facts(built_demo)

    ctx = _context(built_demo.build_dir, _rendered_config(built_demo))

    assert ctx["facility_facts"] == facts
    assert ctx["facility_name"] == facts["identity"]["name"]
    assert ctx["pyaml_view_present"] is True
    records = facts["measurement_models"]
    assert ctx["measurement"] == hook_measurement(facts, built_demo.build_dir)
    assert list(ctx["measurement"]) == ["BR", "BTS", "LTB", "SR"]
    for model, record in records.items():
        assert ctx["measurement"][model]["view_sha256"] == record["sha256"]


def test_the_context_renders_the_builds_page_byte_for_byte(
    built_demo: BuiltProject,
) -> None:
    manager = TemplateManager()
    ctx = claude_code.build_claude_code_context(
        manager.template_root,
        manager.jinja_env,
        built_demo.build_dir,
        _rendered_config(built_demo),
    )

    rendered = manager.jinja_env.get_template(FACTS_TEMPLATE).render(**ctx)

    assert rendered.encode("utf-8") == (built_demo.build_dir / PAGE).read_bytes()


def test_a_dry_run_regeneration_after_the_build_changes_no_file(
    built_demo: BuiltProject,
) -> None:
    from osprey.deployment.status_display import _artifact_drift

    drift = _artifact_drift(
        built_demo.repo,
        built_demo.build_dir,
        _rendered_config(built_demo),
    )

    assert drift is not None
    assert drift["changed"] == []


def test_the_measurement_block_reads_each_view_the_facts_record(tmp_path: Path) -> None:
    from osprey_facility.measurement_groups import measurement_groups
    from tests.facility._pyaml_trees import built_document

    document, facility = built_document(tmp_path / "tree", measured_tree())
    render = tmp_path / "render"
    render.mkdir()
    render_facility_outputs(render, document, {}, facility)
    facts = json.loads((render / "data" / FACTS_FILE).read_text(encoding="utf-8"))

    block = hook_measurement(facts, render)

    line = measurement_groups(FacilityRecords(document), "LINE")
    sr = measurement_groups(FacilityRecords(document), "SR")
    assert block == {
        "LINE": {
            "kinds": {"orm": {"hcor": "LINE_HCM", "vcor": "LINE_VCM"}},
            "groups": {role: line[role] for role in ("bpm", "hcor", "vcor")},
            "rf": [],
            "by_kinds": [],
            "corrector_roles": {"orm": ["hcor", "vcor"]},
            "view_sha256": facts["measurement_models"]["LINE"]["sha256"],
        },
        "SR": {
            "kinds": {"trm": {"quad": "SR_Q"}},
            "groups": {"quad": sr["quad"]},
            "rf": [],
            "by_kinds": ["trm"],
            "corrector_roles": {},
            "view_sha256": facts["measurement_models"]["SR"]["sha256"],
        },
    }


def test_no_measurement_view_is_an_empty_block_that_reads_no_file(tmp_path: Path) -> None:
    facts = zero_source_facts({"code": "lab", "name": "lab", "description": None})

    assert hook_measurement(facts, tmp_path / "absent") == {}


def test_hierarchy_levels_count_only_channel_holding_places_and_never_stop() -> None:
    document = {
        "identity": {"code": "lab"},
        "places": [
            {"id": "SR", "level": "machine"},
            {"id": "SR/S1", "level": "sector"},
            {"id": "HALL", "level": "building"},
            {"id": "HALL/ROW3", "level": "row"},
        ],
        "devices": [{"id": "SR/Q1", "place": "SR/S1"}, {"id": "HALL/PS", "place": "HALL/ROW3"}],
        "channels": [{"id": "Q1:SP", "on": {"device": "SR/Q1"}}],
    }

    facts = facts_document(FacilityRecords(document), [TEXTURE], "lab")

    assert facts["place_levels"] == ["building", "machine", "row", "sector"]
    assert facts["hierarchy_levels"] == ["machine", "sector"]

    document["channels"].append({"id": "PS:I", "on": {"device": "HALL/PS"}})
    facts = facts_document(FacilityRecords(document), [TEXTURE], "lab")

    assert facts["place_levels"] == ["building", "machine", "row", "sector"]
    assert facts["hierarchy_levels"] == ["building", "machine", "row", "sector"]


def test_zero_source_facts_carry_no_hierarchy_level() -> None:
    assert zero_source_facts({"code": "lab"})["hierarchy_levels"] == []


# --- the shared parse of the facility file -------------------------------------------

V3 = "osprey.facility.facility/3"


@pytest.mark.foreign_header
def test_the_shared_parse_refuses_a_v3_document(tmp_path: Path) -> None:
    path = write_facility_document(tmp_path, {"channels": []}, schema=V3)

    with pytest.raises(FacilityFileError) as raised:
        parsed_facility_file(path)

    assert str(raised.value) == (
        f"{path} is {V3}; this reader reads {FACILITY_V5} -- rebuild with osprey build"
    )


@pytest.mark.foreign_header
def test_the_shared_parse_refuses_a_v3_document_it_has_parsed_before(tmp_path: Path) -> None:
    # The digest memo hands back the document it parsed last; the check runs
    # after it, so a second read of the same bytes is refused all the same.
    path = write_facility_document(tmp_path, {"channels": []}, schema=V3)
    for _ in range(2):
        with pytest.raises(FacilityFileError, match="rebuild with osprey build"):
            parsed_facility_file(path)


@pytest.mark.foreign_header
def test_the_shared_parse_refuses_a_header_less_document(tmp_path: Path) -> None:
    path = write_facility_document(tmp_path, {"channels": []}, schema=None)

    with pytest.raises(FacilityFileError) as raised:
        parsed_facility_file(path)

    assert str(raised.value) == (
        f"{path} is a document without a schema header; this reader reads "
        f"{FACILITY_V5} -- rebuild with osprey build"
    )


@pytest.mark.foreign_header
def test_the_shared_parse_refuses_a_non_object(tmp_path: Path) -> None:
    path = write_facility_document(tmp_path, [1, 2])

    with pytest.raises(FacilityFileError) as raised:
        parsed_facility_file(path)

    assert str(raised.value) == (
        f"{path} is a list, not a JSON object -- rebuild with osprey build"
    )


def test_the_shared_parse_reads_a_v4_document_as_before(tmp_path: Path) -> None:
    document = {"identity": {"code": "lab"}, "channels": [{"id": "A:SP"}]}
    path = write_facility_v4(tmp_path, document)

    assert parsed_facility_file(path) == {**document, "schema": FACILITY_V5}


def test_the_shared_parse_lets_absence_through(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        parsed_facility_file(tmp_path / "facility.json")


def test_read_facts_without_a_facts_file_refuses_an_unreadable_facility_file(
    tmp_path: Path,
) -> None:
    (tmp_path / "facility.json").write_text("{", encoding="utf-8")

    with pytest.raises(FacilityFileError, match="is not JSON"):
        read_facts(tmp_path, "lab")
