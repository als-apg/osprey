"""Channel-finder view parity against the frozen pre-LINE goldens.

The goldens under ``tests/facility/golden/`` were captured from the demo's
committed sources. Each states in its ``_reproduce`` line the command that
rewrites it, or that it is frozen and none does. This module's loader
reads them, and the tests below hold the frozen invariants every later
comparison relies on: the fingerprint's size, role split and pinned sha256,
the in_context size, the limits projection and
the byte identity of the pre-LINE channel-finder index copies.

The copies are read to prove nothing was lost, never to fix the index's shape.
What the demo stopped serving is declared, row by row with its reason, in
``demo_fingerprint_retired.json``: the frozen files keep those rows, and every
comparison below subtracts exactly that set.
The parity tests hold the hierarchical and middle-layer views, called as pure
functions on the shared demo build's facility file, to those
copies: the same address set plus the declared fingerprint additions each
view files (the middle-layer view files those a device holds, and leaves
out those bound only to a place), the
machine, system and family descriptions kept, every field and subfield
sentence on the channels it described, every benchmark target indexed, and no
fewer benchmark queries answerable by whole index cells than the copies answer. The in_context view,
called the same way, holds the in_context golden's address set plus the
declared in_context additions, and every
in_context benchmark target is one of its rows. Each query file is checked
against the indexes its pipeline scores.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict
from collections.abc import Iterable, Iterator
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest

from osprey_facility.records import FacilityRecords
from tests._census import census
from tests._facility_file import FACILITY_V6

if TYPE_CHECKING:
    from tests.facility.conftest import BuiltProject

REPO_ROOT = Path(__file__).resolve().parents[2]
GOLDEN_DIR = Path(__file__).resolve().parent / "golden"
CF_INDEX_DIR = GOLDEN_DIR / "cf_index_pre_line"

QUERY_DIR = REPO_ROOT / "src/osprey/templates/facilities/example/benchmarks/channel_finder"

#: The benchmark queries the pre-LINE tree indexes are scored against; every
#: query names the addresses it targets in ``targeted_pv``.
PRE_LINE_QUERIES = QUERY_DIR / "tree_queries.json"

#: The benchmark queries the in_context index is scored against.
IN_CONTEXT_QUERIES = QUERY_DIR / "in_context_queries.json"

#: The channel-finder pipelines with an index file, keyed by their index name.
PRE_LINE_INDEXES = ("hierarchical", "in_context", "middle_layer")

#: The tree queries whose targets all sit in one injector section, by
#: section: about one query per 49 channels a section
#: adds, and the booster-to-storage line keeps its three earlier queries.
INJECTOR_QUERIES = {"GTL": 2, "LN": 2, "LTB": 3, "BTS": 5}

#: The machines whose description grows with the channels the injector adds
#: to them; each keeps the name its pre-LINE description opens with.
REDESCRIBED_MACHINES = frozenset({"BTS"})

#: The pre-LINE families, by (machine, family), whose description narrows once
#: the injector adds a sibling family; each names its family code in parentheses.
REDESCRIBED_FAMILIES = frozenset({("BTS", "QF")})

#: The pre-LINE families, by (machine, family), whose magnets share one supply
#: and have no channel of their own: each is still a group with its frozen
#: description, and a channel index holds no family for it.
CHANNELLESS_FAMILIES = frozenset({("BR", "DIPOLE"), ("BR", "QD"), ("BR", "QF")})

#: The element table, whose ``legacy_pv`` column names the channels the demo's
#: injector channels stand in for; no benchmark query names one.
ELEMENT_TABLE = REPO_ROOT / "scripts/facility_demo/injector_elements.tsv"

#: The tree queries that ask for a whole family, by ``user_query``: each names
#: the families it reads as (address prefix, field and subfield). Its targets
#: hold every channel of each family the build has, and may name more.
FAMILY_AGGREGATES: dict[str, tuple[tuple[str, str], ...]] = {
    "Show me the golden orbit values for all BPMs in the horizontal plane": (
        ("SR:DIAG:BPM", "GOLDEN:X"),
    ),
    "What are all the dipole current readbacks in the storage ring?": (
        ("SR:MAG:DIPOLE", "CURRENT:RB"),
    ),
    "List all booster ring horizontal corrector setpoints": (("BR:MAG:HCM", "CURRENT:SP"),),
    "Show all BPM horizontal positions in the booster-to-storage transfer line": (
        ("BTS:DIAG:BPM", "POSITION:X"),
    ),
    "Show me the booster-to-storage transfer line corrector setpoints for both planes": (
        ("BTS:MAG:HCM", "CURRENT:SP"),
        ("BTS:MAG:VCM", "CURRENT:SP"),
    ),
    "Show me the BTS quadrupole current readbacks and the booster beam current": (
        ("BTS:MAG:QF", "CURRENT:RB"),
        ("BTS:MAG:QD", "CURRENT:RB"),
    ),
    "Give me the gun-to-linac line solenoid current readbacks.": (("GTL:MAG:SOL", "CURRENT:RB"),),
    "What are the linac solenoid current setpoints?": (("LN:MAG:SOL", "CURRENT:SP"),),
    "What are the linac-to-booster transfer line bend setpoints?": (
        ("LTB:MAG:DIPOLE", "CURRENT:SP"),
    ),
}

#: The storage ring BPM channels whose unit moved from metres to millimetres
#: after the pre-LINE capture: their field sentence names the unit, and the
#: frozen capture keeps the old word.
SR_BPM_MM = re.compile(r"SR:DIAG:BPM:\d+:(POSITION|GOLDEN|OFFSET):[XY]")


def restated(address: str, sentence: str) -> str:
    """A pre-LINE sentence as the build states it: an SR BPM's unit in millimetres."""
    if SR_BPM_MM.fullmatch(address):
        return sentence.replace("(meters)", "(millimeters)")
    return sentence


#: The pre-LINE families, by (machine, family), whose description states a
#: device count that has since changed: the frozen words and the build's.
RECOUNTED_FAMILIES: dict[tuple[str, str], tuple[str, str]] = {
    ("BR", "BPM"): ("8 BPMs", "20 BPMs"),
}


def recounted(family: tuple[str, str], description: str) -> str:
    """A pre-LINE family description as the build states it: its device count as it is now."""
    if family in RECOUNTED_FAMILIES:
        old, new = RECOUNTED_FAMILIES[family]
        assert old in description, family
        return description.replace(old, new)
    return description


#: How many frozen rows the demo has retired; a retirement changes the census.
RETIRED_COUNT = census("retired")

FINGERPRINT_SHA256 = "644f41850784e0251ac4be0081c6891b7f933b119efc037a7455ebe89c54e9c0"
FINGERPRINT_ROW_KEYS = ["address", "role", "value_type", "names", "description"]


@cache
def load_golden(name: str) -> Any:
    """Parse ``tests/facility/golden/<name>``."""
    return json.loads((GOLDEN_DIR / name).read_text(encoding="utf-8"))


def fingerprint_rows() -> list[dict[str, Any]]:
    """The frozen demo fingerprint rows, sorted by address."""
    return load_golden("demo_fingerprint.json")["rows"]


def fingerprint_addresses() -> set[str]:
    return {row["address"] for row in fingerprint_rows()}


def retired_rows() -> list[dict[str, str]]:
    """The frozen rows the demo declares it no longer serves, each with its reason."""
    return load_golden("demo_fingerprint_retired.json")["rows"]


def retired_addresses() -> set[str]:
    return {row["address"] for row in retired_rows()}


def served_fingerprint_rows() -> list[dict[str, Any]]:
    """The frozen rows the demo still serves: every one but the retired."""
    retired = retired_addresses()
    return [row for row in fingerprint_rows() if row["address"] not in retired]


def in_context_golden_addresses() -> set[str]:
    """The addresses of the frozen in_context golden."""
    return {row["address"] for row in load_golden("in_context_size.json")["rows"]}


#: The in_context rows beyond the frozen golden, each with its cause: records
#: added since its capture and tagged ``in_context``.
IN_CONTEXT_ADDITIONS = {
    "SR:DIAG:DCCT:01:LIFETIME:RB": "the beam lifetime, read off the top-off current's decay",
    "SR:OPS:MODE:RB": "the storage ring's operation mode",
}


@cache
def pre_line_index(index: str) -> Any:
    """Parse the frozen pre-LINE channel-finder index ``index``."""
    return json.loads((CF_INDEX_DIR / f"{index}.json").read_text(encoding="utf-8"))


@cache
def pre_line_queries() -> list[dict[str, Any]]:
    """The benchmark queries the pre-LINE indexes answer."""
    return json.loads(PRE_LINE_QUERIES.read_text(encoding="utf-8"))


@cache
def in_context_queries() -> list[dict[str, Any]]:
    """The benchmark queries the in_context index answers."""
    return json.loads(IN_CONTEXT_QUERIES.read_text(encoding="utf-8"))


def addition_addresses() -> set[str]:
    """The addresses the demo declares beyond the frozen fingerprint."""
    return {row["address"] for row in load_golden("demo_fingerprint_additions.json")["rows"]}


def legacy_channel_names() -> set[str]:
    """Every non-blank ``legacy_pv`` of the element table."""
    names: set[str] = set()
    lines = ELEMENT_TABLE.read_text(encoding="utf-8").splitlines()
    for line in lines[1:]:
        if line and not line.startswith("#"):
            legacy = line.split("\t", 1)[0].strip()
            if legacy:
                names.add(legacy)
    return names


def _in_family(address: str, family: tuple[str, str]) -> bool:
    """Whether ``address`` is a channel of ``family``, given as (address prefix, field:subfield)."""
    parts = address.split(":")
    prefix, signal = family
    return ":".join(parts[:3]) == prefix and ":".join(parts[4:]) == signal


def family_aggregate_gaps(
    targets: Iterable[str], families: Iterable[tuple[str, str]], channels: set[str]
) -> dict[str, list[str]]:
    """How an aggregate query's ``targets`` differ from its families' channels in ``channels``.

    ``missing`` lists the family channels the targets leave out, ``extra`` the
    family-shaped targets the build has no channel for; empty when they agree.
    """
    families = tuple(families)
    wanted = {
        address for address in channels if any(_in_family(address, family) for family in families)
    }
    named = {address for address in targets if any(_in_family(address, f) for f in families)}
    gaps = {"missing": sorted(wanted - named), "extra": sorted(named - wanted)}
    return {key: value for key, value in gaps.items() if value}


def _children(node: dict[str, Any]) -> Iterator[tuple[str, dict[str, Any]]]:
    for key, child in node.items():
        if not key.startswith("_") and isinstance(child, dict):
            yield key, child


def _instances(expansion: dict[str, Any]) -> list[str]:
    if expansion["_type"] == "list":
        return list(expansion["_instances"])
    low, high = expansion["_range"]
    return [expansion["_pattern"].format(number) for number in range(low, high + 1)]


def hierarchical_leaves(index: dict[str, Any]) -> list[tuple[tuple[str, ...], str]]:
    """Every leaf of a hierarchical index as (its node path, its address).

    A level of type ``instances`` expands its ``_expansion`` node into one path
    step per instance. A leaf's address is its ``_channel_part`` when that is
    non-empty, else the naming pattern filled with its path.
    """
    hierarchy = index["hierarchy"]
    levels = hierarchy["levels"]
    leaves: list[tuple[tuple[str, ...], str]] = []

    def walk(node: dict[str, Any], path: tuple[str, ...]) -> None:
        if len(path) == len(levels):
            names = {level["name"]: step for level, step in zip(levels, path, strict=True)}
            address = node.get("_channel_part") or hierarchy["naming_pattern"].format(**names)
            leaves.append((path, address))
            return
        if levels[len(path)]["type"] == "instances":
            for _key, container in _children(node):
                for instance in _instances(container["_expansion"]):
                    walk(container, (*path, instance))
        else:
            for key, child in _children(node):
                walk(child, (*path, key))

    walk(index["tree"], ())
    return leaves


def hierarchical_channel_parts(index: dict[str, Any]) -> set[str]:
    """The non-empty ``_channel_part`` of every leaf of a hierarchical index."""
    depth = len(index["hierarchy"]["levels"])
    parts: set[str] = set()

    def walk(node: dict[str, Any], level: int) -> None:
        if level == depth:
            if node.get("_channel_part"):
                parts.add(node["_channel_part"])
            return
        for _key, child in _children(node):
            walk(child, level + 1)

    walk(index["tree"], 0)
    return parts


def hierarchical_subtrees(index: dict[str, Any]) -> list[list[frozenset[str]]]:
    """For each level of a hierarchical index, the address set of each node at it."""
    leaves = hierarchical_leaves(index)
    subtrees: list[list[frozenset[str]]] = []
    for depth in range(1, len(index["hierarchy"]["levels"]) + 1):
        nodes: dict[tuple[str, ...], set[str]] = defaultdict(set)
        for path, address in leaves:
            nodes[path[:depth]].add(address)
        subtrees.append([frozenset(addresses) for addresses in nodes.values()])
    return subtrees


def middle_layer_cells(index: dict[str, Any]) -> list[frozenset[str]]:
    """The address set of every ``ChannelNames`` list of a middle-layer index."""
    cells: list[frozenset[str]] = []

    def walk(node: dict[str, Any]) -> None:
        for _key, child in _children(node):
            if "ChannelNames" in child:
                cells.append(frozenset(child["ChannelNames"]))
            else:
                walk(child)

    walk(index)
    return cells


def middle_layer_families(index: dict[str, Any]) -> Iterator[tuple[str, str, dict[str, Any]]]:
    """Every (System, Family, Family node) of a middle-layer index."""
    for system, system_node in _children(index):
        for family, family_node in _children(system_node):
            yield system, family, family_node


def is_union_of(target: frozenset[str], cells: Iterable[frozenset[str]]) -> bool:
    """Whether ``target`` is exactly a union of whole ``cells``."""
    covered: set[str] = set()
    for cell in cells:
        if cell <= target:
            covered |= cell
    return covered == target


def answerable_count(hierarchical: dict[str, Any], middle_layer: dict[str, Any]) -> int:
    """How many tree benchmark queries both indexes answer with whole cells.

    A query counts when its ``targeted_pv`` is a union of whole middle-layer
    ``ChannelNames`` cells and a union of whole hierarchical subtrees at some
    level.
    """
    cells = middle_layer_cells(middle_layer)
    subtrees = hierarchical_subtrees(hierarchical)
    count = 0
    for query in pre_line_queries():
        target = frozenset(query["targeted_pv"])
        if is_union_of(target, cells) and any(is_union_of(target, nodes) for nodes in subtrees):
            count += 1
    return count


def golden_family_descriptions() -> dict[tuple[str, str], str]:
    """Each pre-LINE family's description by (machine, family).

    The hierarchical copy keeps them at the family level, under a system level
    the middle-layer copy does not have.
    """
    tree = pre_line_index("hierarchical")["tree"]
    return {
        (machine, family): node["_description"]
        for machine, machine_node in _children(tree)
        for _system, system_node in _children(machine_node)
        for family, node in _children(system_node)
    }


def golden_leaf_sentences() -> dict[str, tuple[str, str]]:
    """Each pre-LINE leaf's (field sentence, subfield sentence) by address.

    A leaf of the hierarchical copy sits at machine/system/family/device
    instance/field/subfield; the field and subfield nodes carry the sentences.
    """
    index = pre_line_index("hierarchical")
    pattern = index["hierarchy"]["naming_pattern"]
    out: dict[str, tuple[str, str]] = {}
    for ring, ring_node in _children(index["tree"]):
        for system, system_node in _children(ring_node):
            for family, family_node in _children(system_node):
                for _key, container in _children(family_node):
                    for device in _instances(container["_expansion"]):
                        for field, field_node in _children(container):
                            for subfield, leaf in _children(field_node):
                                address = leaf.get("_channel_part") or pattern.format(
                                    ring=ring,
                                    system=system,
                                    family=family,
                                    device=device,
                                    field=field,
                                    subfield=subfield,
                                )
                                out[address] = (
                                    field_node["_description"],
                                    leaf["_description"],
                                )
    return out


def golden_system_descriptions() -> dict[tuple[str, str], str]:
    """Each pre-LINE system's description by (machine, system).

    The hierarchical copy keeps them at the system level; the middle-layer
    index files each system's group as a Family of its machine.
    """
    tree = pre_line_index("hierarchical")["tree"]
    return {
        (machine, system): node["_description"]
        for machine, machine_node in _children(tree)
        for system, node in _children(machine_node)
    }


def golden_machine_descriptions() -> dict[str, str]:
    """Each pre-LINE machine's description by machine."""
    tree = pre_line_index("hierarchical")["tree"]
    return {machine: node["_description"] for machine, node in _children(tree)}


def keeps_machine_description(machine: str, golden: str, description: str | None) -> bool:
    """Whether a view's ``description`` of ``machine`` keeps its pre-LINE ``golden`` one.

    A machine in ``REDESCRIBED_MACHINES`` keeps the name its golden description
    opens with, up to the first colon; every other machine keeps it whole.
    """
    if machine in REDESCRIBED_MACHINES:
        name = golden.split(":", 1)[0] + ":"
        return description is not None and description.startswith(name)
    return description == golden


def _rows_sha256(rows: list[dict[str, Any]]) -> str:
    compact = json.dumps(rows, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(compact.encode("utf-8")).hexdigest()


def _golden_files() -> list[str]:
    return sorted(
        path.relative_to(GOLDEN_DIR).as_posix()
        for path in GOLDEN_DIR.rglob("*.json")
        if path.parent != CF_INDEX_DIR or path.name == "MANIFEST.json"
    )


@pytest.mark.parametrize("name", _golden_files())
def test_every_golden_names_its_reproduce_command(name: str) -> None:
    golden = load_golden(name)
    assert isinstance(golden, dict)
    assert golden.get("_reproduce"), f"{name} has no _reproduce line"


def test_fingerprint_is_frozen() -> None:
    golden = load_golden("demo_fingerprint.json")
    rows = fingerprint_rows()
    assert len(rows) == golden["count"] == 2908
    assert [row["address"] for row in rows] == sorted(fingerprint_addresses())
    assert all(list(row) == FINGERPRINT_ROW_KEYS for row in rows)
    roles = {"setpoint": 0, "readback": 0}
    for row in rows:
        roles[row["role"]] += 1
    assert roles == golden["roles"] == {"setpoint": 396, "readback": 2512}
    assert {row["value_type"] for row in rows} == {"bool", "float"}
    assert sum(row["value_type"] == "bool" for row in rows) == 1246
    assert _rows_sha256(rows) == golden["sha256"] == FINGERPRINT_SHA256


def test_fingerprint_additions_are_new_addresses_in_the_row_shape() -> None:
    rows = load_golden("demo_fingerprint_additions.json")["rows"]
    addresses = [row["address"] for row in rows]
    assert addresses == sorted(set(addresses))
    assert all(list(row) == FINGERPRINT_ROW_KEYS for row in rows)
    assert not set(addresses) & fingerprint_addresses()


def test_the_retired_rows_are_frozen_rows_each_with_its_reason_and_successor() -> None:
    golden = load_golden("demo_fingerprint_retired.json")
    rows = retired_rows()
    addresses = [row["address"] for row in rows]
    assert len(rows) == golden["count"] == RETIRED_COUNT
    assert addresses == sorted(set(addresses))
    assert set(addresses) <= fingerprint_addresses()
    assert all(list(row) == ["address", "reason", "superseded_by"] for row in rows)
    assert all(row["reason"] for row in rows)
    assert {row["superseded_by"] for row in rows} <= addition_addresses()


def test_in_context_size_is_frozen() -> None:
    golden = load_golden("in_context_size.json")
    assert golden["size"] == len(golden["rows"]) == 569
    assert {row["address"] for row in golden["rows"]} <= fingerprint_addresses()


def test_limits_name_only_setpoints_of_the_fingerprint() -> None:
    golden = load_golden("limits.json")
    channels = golden["channels"]
    assert "defaults" not in golden
    assert golden["count"] == len(channels) == 217
    rows = fingerprint_rows() + load_golden("demo_fingerprint_additions.json")["rows"]
    setpoints = {row["address"] for row in rows if row["role"] == "setpoint"}
    assert set(channels) <= setpoints
    assert all(
        list(record) == ["min_value", "max_value", "max_step", "writable", "confirm"]
        for record in channels.values()
    )


def test_pre_line_index_copies_match_their_manifest() -> None:
    manifest = load_golden("cf_index_pre_line/MANIFEST.json")["files"]
    assert sorted(manifest) == [f"{index}.json" for index in PRE_LINE_INDEXES]
    for name, entry in manifest.items():
        content = (CF_INDEX_DIR / name).read_bytes()
        assert hashlib.sha256(content).hexdigest() == entry["sha256"], name


def test_pre_line_in_context_index_holds_the_fingerprint_addresses() -> None:
    rows = pre_line_index("in_context")["channels"]
    assert {row["address"] for row in rows} == fingerprint_addresses()


def test_pre_line_queries_target_fingerprint_or_addition_addresses() -> None:
    queries = pre_line_queries()
    assert len(queries) == 70
    addresses = (fingerprint_addresses() - retired_addresses()) | addition_addresses()
    for query in queries:
        assert query["targeted_pv"], query["user_query"]
        assert set(query["targeted_pv"]) <= addresses, query["user_query"]


def test_the_tree_queries_hold_the_proportional_injector_split() -> None:
    within: dict[str, int] = defaultdict(int)
    for query in pre_line_queries():
        sections = {address.split(":", 1)[0] for address in query["targeted_pv"]}
        if len(sections) == 1:
            within[sections.pop()] += 1
    assert {section: within[section] for section in INJECTOR_QUERIES} == INJECTOR_QUERIES


def test_no_tree_query_names_a_legacy_channel() -> None:
    legacy = legacy_channel_names()
    assert legacy
    for query in pre_line_queries():
        text = " ".join([query["user_query"], *query["targeted_pv"]])
        assert not [name for name in legacy if name in text], query["user_query"]


def test_every_family_aggregate_names_a_tree_query() -> None:
    queries = {query["user_query"] for query in pre_line_queries()}
    assert set(FAMILY_AGGREGATES) <= queries


@pytest.mark.slow
def test_every_family_aggregate_targets_its_whole_family_in_the_build(
    built_demo: BuiltProject,
) -> None:
    channels = {channel["id"] for channel in built_demo.facility["channels"]}
    for query in pre_line_queries():
        families = FAMILY_AGGREGATES.get(query["user_query"])
        if families is None:
            continue
        assert family_aggregate_gaps(query["targeted_pv"], families, channels) == {}, query[
            "user_query"
        ]


@pytest.mark.slow
def test_the_family_aggregate_guard_names_a_dropped_family_member(
    built_demo: BuiltProject,
) -> None:
    channels = {channel["id"] for channel in built_demo.facility["channels"]}
    for query in pre_line_queries():
        families = FAMILY_AGGREGATES.get(query["user_query"])
        if families is None:
            continue
        dropped = query["targeted_pv"][-1]
        if not any(_in_family(dropped, family) for family in families):
            dropped = next(
                address
                for address in query["targeted_pv"]
                if any(_in_family(address, family) for family in families)
            )
        kept = [address for address in query["targeted_pv"] if address != dropped]
        gaps = family_aggregate_gaps(kept, families, channels)
        assert gaps == {"missing": [dropped]}, query["user_query"]


def test_in_context_queries_target_in_context_golden_addresses() -> None:
    queries = in_context_queries()
    assert len(queries) == 20
    addresses = in_context_golden_addresses()
    for query in queries:
        assert query["targeted_pv"], query["user_query"]
        assert set(query["targeted_pv"]) <= addresses, query["user_query"]


@pytest.fixture(scope="module")
def hierarchical_view(built_demo: BuiltProject) -> dict[str, Any]:
    from osprey.facility.views.channel_finder import hierarchical_document

    return hierarchical_document(FacilityRecords(built_demo.facility))


@pytest.fixture(scope="module")
def middle_layer_view(built_demo: BuiltProject) -> dict[str, Any]:
    from osprey.facility.views.channel_finder import middle_layer_document

    document, _left_out, _keyed = middle_layer_document(FacilityRecords(built_demo.facility))
    return document


@pytest.fixture(scope="module")
def in_context_view(built_demo: BuiltProject) -> dict[str, Any]:
    from osprey.facility.views.channel_finder import in_context_document

    return in_context_document(FacilityRecords(built_demo.facility))


def test_the_pre_line_copies_hold_the_fingerprint_addresses() -> None:
    hierarchical = {
        address for _path, address in hierarchical_leaves(pre_line_index("hierarchical"))
    }
    middle_layer = set().union(*middle_layer_cells(pre_line_index("middle_layer")))
    assert hierarchical == middle_layer == fingerprint_addresses()


def test_the_pre_line_copies_describe_three_machines_and_28_families() -> None:
    families = golden_family_descriptions()
    assert len(golden_machine_descriptions()) == 3
    assert len(families) == 28
    middle_layer = pre_line_index("middle_layer")
    assert {
        (system, family) for system, family, _node in middle_layer_families(middle_layer)
    } == set(families)


def test_the_pre_line_copy_holds_161_field_sentences() -> None:
    sentences = golden_leaf_sentences()
    assert set(sentences) == fingerprint_addresses()
    assert len({sentence for pair in sentences.values() for sentence in pair}) == 161


@pytest.mark.slow
def test_every_pre_line_field_sentence_survives_on_its_channels(
    built_demo: BuiltProject,
) -> None:
    from osprey_facility.validate import vocabulary

    roles = {row["name"]: row.get("description") for row in vocabulary()["signal_roles"]}
    channels = {channel["id"]: channel for channel in built_demo.facility["channels"]}
    lost = [
        (address, sentence)
        for address, pair in golden_leaf_sentences().items()
        if address not in retired_addresses()
        for sentence in pair
        if restated(address, sentence) not in channels[address]["description"]
        and sentence != roles.get(channels[address].get("signal"))
    ]
    assert lost == []


@pytest.mark.slow
def test_every_pre_line_family_description_survives_on_a_group_or_its_devices(
    built_demo: BuiltProject,
) -> None:
    facility = built_demo.facility
    groups = {group["description"] for group in facility["groups"] if "description" in group}
    devices = facility["devices"]
    for family, frozen in golden_family_descriptions().items():
        description = recounted(family, frozen)
        if description in groups:
            continue
        holders = [device for device in devices if device.get("description") == description]
        assert holders, family
        assert all(device["id"].startswith(f"{family[0]}/") for device in holders), family


@pytest.mark.slow
def test_the_hierarchical_view_holds_the_pre_line_addresses(
    hierarchical_view: dict[str, Any],
) -> None:
    golden = {address for _path, address in hierarchical_leaves(pre_line_index("hierarchical"))}
    view = {address for _path, address in hierarchical_leaves(hierarchical_view)}
    assert view == (golden - retired_addresses()) | addition_addresses()


@pytest.mark.slow
def test_the_middle_layer_view_holds_the_pre_line_addresses(
    built_demo: BuiltProject,
    middle_layer_view: dict[str, Any],
) -> None:
    golden = set().union(*middle_layer_cells(pre_line_index("middle_layer")))
    view = set().union(*middle_layer_cells(middle_layer_view))
    held = {
        channel["id"]
        for channel in built_demo.facility["channels"]
        if "device" in channel.get("on", {})
    }
    assert view == (golden - retired_addresses()) | (addition_addresses() & held)


@pytest.mark.slow
def test_the_in_context_view_holds_the_golden_addresses(in_context_view: dict[str, Any]) -> None:
    view = {row["address"] for row in in_context_view["channels"]}
    assert set(IN_CONTEXT_ADDITIONS) <= addition_addresses()
    assert not set(IN_CONTEXT_ADDITIONS) & in_context_golden_addresses()
    assert view == in_context_golden_addresses() | set(IN_CONTEXT_ADDITIONS)


@pytest.mark.slow
def test_the_hierarchical_view_keeps_the_machine_descriptions(
    hierarchical_view: dict[str, Any],
) -> None:
    machines = {key: node.get("_description") for key, node in _children(hierarchical_view["tree"])}
    for machine, description in golden_machine_descriptions().items():
        assert keeps_machine_description(machine, description, machines[machine]), machine


@pytest.mark.slow
def test_the_middle_layer_view_keeps_the_machine_and_family_descriptions(
    built_demo: BuiltProject, middle_layer_view: dict[str, Any]
) -> None:
    kept = {group["id"] for group in built_demo.facility["groups"]}
    for machine, description in golden_machine_descriptions().items():
        kept_description = middle_layer_view[machine]["_description"]
        assert keeps_machine_description(machine, description, kept_description), machine
    for (system, family), description in golden_family_descriptions().items():
        if f"{system}/{family}" not in kept or (system, family) in CHANNELLESS_FAMILIES:
            continue
        kept_family = middle_layer_view[system][family]["_description"]
        if (system, family) in REDESCRIBED_FAMILIES:
            assert f"({family})" in kept_family, (system, family)
        else:
            assert kept_family == recounted((system, family), description), (system, family)


@pytest.mark.slow
def test_a_channelless_family_is_a_described_group_and_no_family_of_the_index(
    built_demo: BuiltProject, middle_layer_view: dict[str, Any]
) -> None:
    facility = built_demo.facility
    groups = {group["id"]: group for group in facility["groups"]}
    bound = {(channel.get("on") or {}).get("device") for channel in facility["channels"]}
    frozen = golden_family_descriptions()
    for system, family in sorted(CHANNELLESS_FAMILIES):
        group = groups[f"{system}/{family}"]
        assert group["description"] == frozen[(system, family)], (system, family)
        assert group["members"] and not set(group["members"]) & bound, (system, family)
        assert family not in middle_layer_view[system], (system, family)


@pytest.mark.slow
def test_the_middle_layer_view_keeps_the_system_descriptions_as_families(
    middle_layer_view: dict[str, Any],
) -> None:
    systems = golden_system_descriptions()
    assert len(systems) == 8
    for (machine, system), description in systems.items():
        assert middle_layer_view[machine][system]["_description"] == description, (machine, system)


@pytest.mark.slow
def test_every_benchmark_target_is_a_tree_leaf_and_a_middle_layer_channel(
    hierarchical_view: dict[str, Any], middle_layer_view: dict[str, Any]
) -> None:
    leaves = hierarchical_channel_parts(hierarchical_view)
    channels = set().union(*middle_layer_cells(middle_layer_view))
    for query in [*pre_line_queries(), *in_context_queries()]:
        targets = set(query["targeted_pv"])
        assert targets <= leaves, query["user_query"]
        assert targets <= channels, query["user_query"]


@pytest.mark.slow
def test_every_in_context_benchmark_target_is_an_in_context_row(
    in_context_view: dict[str, Any],
) -> None:
    rows = {row["address"] for row in in_context_view["channels"]}
    for query in in_context_queries():
        assert set(query["targeted_pv"]) <= rows, query["user_query"]


def _digit_key(text: str) -> list[tuple[int, int | str]]:
    """``text`` split into digit runs compared as numbers and other runs compared as text."""
    return [(0, int(run)) if run.isdigit() else (1, run) for run in re.split(r"(\d+)", text) if run]


def _sibling_indices(facility: dict[str, Any]) -> dict[str, int]:
    """Each place's 1-based rank among same-level siblings, for a place that has siblings."""
    lowest: dict[str, float] = {}
    for device in facility["devices"]:
        parts = str(device.get("place") or "").split("/")
        for depth in range(1, len(parts) + 1):
            if "s" in device and parts[0]:
                key = "/".join(parts[:depth])
                lowest[key] = min(lowest.get(key, device["s"]), device["s"])
    siblings: dict[tuple[str, Any], list[str]] = defaultdict(list)
    for place in facility["places"]:
        if "/" in place["id"]:
            siblings[(place["id"].rsplit("/", 1)[0], place.get("level"))].append(place["id"])
    index: dict[str, int] = {}
    for ids in siblings.values():
        ranked = sorted(ids, key=lambda i: (i not in lowest, lowest.get(i, 0.0), _digit_key(i)))
        index.update({i: n for n, i in enumerate(ranked, 1) if len(ids) > 1})
    return index


def _member_order(device: dict[str, Any]) -> tuple[bool, float, str]:
    return (device.get("s") is None, device.get("s", 0.0), device["id"])


def _derived_rows(members: list[dict[str, Any]], index: dict[str, int]) -> list[list[int]]:
    """A Family's ``DeviceList`` for ``members`` in member order, from their places."""
    seen: dict[str, int] = defaultdict(int)
    unindexed = 0
    rows = []
    for device in members:
        place = device.get("place")
        if place in index:
            seen[place] += 1
            rows.append([index[place], seen[place]])
        else:
            unindexed += 1
            rows.append([0, unindexed])
    return rows


def _derived_places(members: list[dict[str, Any]]) -> list[str | None]:
    """A Family's ``PlaceList`` for ``members`` in member order: each one's place, else ``None``."""
    return [device.get("place") or None for device in members]


def _derived_device_lists(
    facility: dict[str, Any],
) -> dict[tuple[str, str], tuple[list[list[int]], list[str | None]]]:
    """Each (System, group id)'s ``DeviceList`` and ``PlaceList``, derived from the records."""
    index = _sibling_indices(facility)
    devices = {device["id"]: device for device in facility["devices"]}
    out: dict[tuple[str, str], tuple[list[list[int]], list[str | None]]] = {}
    for group in facility["groups"]:
        by_system: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for member in group["members"]:
            device = devices[member]
            by_system[str(device.get("place") or "-").split("/")[0]].append(device)
        for system, members in by_system.items():
            ordered = sorted(members, key=_member_order)
            out[(system, group["id"])] = (_derived_rows(ordered, index), _derived_places(ordered))
    return out


@pytest.mark.slow
def test_every_pre_line_family_s_device_list_is_derived_from_places(
    built_demo: BuiltProject, middle_layer_view: dict[str, Any]
) -> None:
    derived = _derived_device_lists(built_demo.facility)
    for system, family, _golden in middle_layer_families(pre_line_index("middle_layer")):
        if (system, f"{system}/{family}") not in derived:
            continue
        if (system, family) in CHANNELLESS_FAMILIES:
            continue
        setup = middle_layer_view[system][family]["_setup"]
        assert len(setup["DeviceList"]) == len(setup["CommonNames"]), (system, family)
        rows, places = derived[(system, f"{system}/{family}")]
        assert setup["DeviceList"] == rows, (system, family)
        assert setup["PlaceList"] == places, (system, family)


@pytest.mark.slow
def test_the_views_answer_no_fewer_tree_queries_than_the_pre_line_copies(
    hierarchical_view: dict[str, Any], middle_layer_view: dict[str, Any]
) -> None:
    golden = answerable_count(pre_line_index("hierarchical"), pre_line_index("middle_layer"))
    assert golden > 0
    assert answerable_count(hierarchical_view, middle_layer_view) >= golden


#: The demo's served waveform channel: the SEK injection septum's current pulse.
SEK_WAVEFORM = "SR:MAG:SEPTUM:01:CURRENT:WAVEFORM"


@pytest.mark.slow
def test_the_in_context_view_rows_the_septum_waveform_once_it_is_tagged(
    built_demo: BuiltProject, in_context_view: dict[str, Any]
) -> None:
    from osprey.facility.views.channel_finder import IN_CONTEXT_TAG, in_context_document

    assert SEK_WAVEFORM not in {row["address"] for row in in_context_view["channels"]}
    (sek,) = [c for c in built_demo.facility["channels"] if c["id"] == SEK_WAVEFORM]
    tagged = {"channels": [sek | {"tags": [IN_CONTEXT_TAG]}]}

    assert in_context_document(FacilityRecords(tagged))["channels"] == [
        {"channel": SEK_WAVEFORM, "address": SEK_WAVEFORM, "description": sek["description"]}
    ]
    assert "500 samples" in sek["description"]


@pytest.mark.slow
def test_the_hierarchical_view_files_the_septum_waveform_under_the_septum_class(
    hierarchical_view: dict[str, Any],
) -> None:
    levels = [level["name"] for level in hierarchical_view["hierarchy"]["levels"]]
    (path,) = [
        path for path, address in hierarchical_leaves(hierarchical_view) if address == SEK_WAVEFORM
    ]
    assert dict(zip(levels, path, strict=True))["class"] == "Septum"


@pytest.mark.slow
def test_the_middle_layer_view_holds_the_septum_waveform(
    middle_layer_view: dict[str, Any],
) -> None:
    assert any(SEK_WAVEFORM in cell for cell in middle_layer_cells(middle_layer_view))


# --- the registry ------------------------------------------------------------------


@pytest.mark.parametrize("name", PRE_LINE_INDEXES)
def test_the_view_is_registered_under_channel_finder(name: str) -> None:
    from osprey.facility.views import VIEWS, ViewInputs

    (view,) = [view for view in VIEWS if view.name == name]
    assert (view.path, view.selected_by) == ("channel_finder", "channel_finder.pipeline_mode")
    inputs = ViewInputs(
        records=FacilityRecords({"channels": []}),
        rendered_config={},
        facility_dir=Path("."),
        simulated=[],
    )
    assert view.written_when(inputs) == (False, "channel_finder.pipeline_mode")


@pytest.mark.parametrize("name", PRE_LINE_INDEXES)
def test_a_render_that_selects_another_index_names_none(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], name: str
) -> None:
    from osprey.facility import views
    from osprey.facility.views.outputs import render_facility_outputs
    from osprey_facility.render import FACILITY_FILE

    (view,) = [view for view in views.VIEWS if view.name == name]
    monkeypatch.setattr(views, "VIEWS", (view,))

    written = render_facility_outputs(
        tmp_path,
        {"schema": FACILITY_V6, "channels": []},
        {"channel_finder": {"pipeline_mode": "graph"}},
        tmp_path,
    )

    assert written == [tmp_path / FACILITY_FILE]
    assert capsys.readouterr() == ("", "")
