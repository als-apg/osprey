"""The facility pages' snippets are facility files the build accepts.

``describe-your-facility.rst`` walks the tree ``osprey init --preset
demo`` writes, so each of its YAML blocks is checked against that
preset's bundled facility, ``templates/facilities/example``:

* a block that states whole records is pasted into one scratch copy of the
  preset, at the file it belongs to; the relation tables are imported into that
  copy first, the way ``osprey facility import relations`` does it; and the copy
  must pass the facility validator (the checks of ``osprey facility validate``);
* a block that shows part of a preset record (the top-off seed, the ``BTS``
  model) must be a subset of that record as the preset states it;
* the channel list the page includes is imported the way ``osprey facility
  import list`` does it, into the preset with its bundled files replaced, and
  the page's fixes are applied on top; that facility must pass the validator;
* the shipped files the page includes exist and are bundled files.

``import-mml-export.rst`` shows fragments of an MML import's ``mapping.yaml``;
their keys are keys the mapping reads and their answers parse.

Every block on both pages is in one of these tables or in :data:`SKIPPED`, so
a new block has to be placed in one.
"""

from __future__ import annotations

import re
import shutil
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from io import BytesIO, StringIO
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml

from osprey_connectors.simulation.engines import record_addresses
from osprey_facility.source_tree import path as source_path
from osprey_facility.sources import read_yaml
from tests._builds import FRAMEWORK_CHECKS

REPO_ROOT = Path(__file__).resolve().parents[2]
HOW_TO = REPO_ROOT / "docs/source/how-to"
FACILITY_PAGE = HOW_TO / "describe-your-facility.rst"
MML_PAGE = HOW_TO / "import-mml-export.rst"
TEMPLATE_ROOT = REPO_ROOT / "src/osprey/templates"
PRESET = TEMPLATE_ROOT / "facilities/example"

#: A block with no facility file to check, keyed by page name and first line.
SKIPPED: dict[tuple[str, str], str] = {
    ("describe-your-facility.rst", "facility/"): "a directory tree, not a file",
    ("describe-your-facility.rst", "osprey facility validate"): "commands, not a facility file",
    (
        "describe-your-facility.rst",
        "osprey facility import relations cables.csv --layer cables --places racks.csv --names names.csv",
    ): "a command; its tables are checked",
    ("describe-your-facility.rst", "- name: SR"): (
        "a record two layers state, and the preset has one layer; "
        "tests/facility/test_wiring_layers.py builds this tree"
    ),
    ("import-mml-export.rst", "osprey facility import mml --print-exporter > mml_export.m"): (
        "a command; needs MATLAB"
    ),
    (
        "import-mml-export.rst",
        "osprey facility import mml mymachine.storagering.ao.json mymachine.booster.ao.json",
    ): "a command; needs MATLAB export files",
    ("import-mml-export.rst", "osprey facility validate"): "a command, not a facility file",
}

_DIRECTIVE = re.compile(
    r"^(?P<indent>\s*)\.\. (?P<kind>code-block|literalinclude):: (?P<arg>.+?)\s*$"
)
_OPTION = re.compile(r"^\s+:(?P<name>[\w-]+):\s*(?P<value>.*)$")


@dataclass(frozen=True)
class Block:
    """One code block or ``literalinclude`` of a page."""

    page: str
    line: int
    kind: str
    arg: str
    options: dict[str, str]
    text: str

    @property
    def first(self) -> str:
        """The block's key in the tables below: its first non-blank line.

        A block of wiring records opens with ``- inputs:`` or ``- reads:``,
        which names no record; its key is ``wiring:`` and each ``address`` it
        states, in order.
        """
        first = next((line for line in self.text.splitlines() if line.strip()), "")
        if first in ("- inputs:", "- reads:"):
            return "wiring: " + " ".join(re.findall(r"address: ([^\s,}]+)", self.text))
        return first

    @property
    def data(self) -> Any:
        return read_yaml(self.text)


def _blocks(page: Path) -> list[Block]:
    """Every ``code-block`` and ``literalinclude`` of *page*, its body dedented."""
    lines = page.read_text(encoding="utf-8").splitlines()
    found: list[Block] = []
    index = 0
    while index < len(lines):
        match = _DIRECTIVE.match(lines[index])
        if not match:
            index += 1
            continue
        start, indent = index, len(match["indent"])
        options: dict[str, str] = {}
        index += 1
        while index < len(lines) and (option := _OPTION.match(lines[index])):
            options[option["name"]] = option["value"]
            index += 1
        body: list[str] = []
        while index < len(lines) and (
            not lines[index].strip() or len(lines[index]) - len(lines[index].lstrip()) > indent
        ):
            body.append(lines[index])
            index += 1
        depth = min((len(x) - len(x.lstrip()) for x in body if x.strip()), default=0)
        text = "\n".join(x[depth:] for x in body).strip("\n") + "\n"
        found.append(Block(page.name, start + 1, match["kind"], match["arg"], options, text))
    return found


def _block(page: Path, first: str) -> Block:
    matches = [block for block in _blocks(page) if block.first == first]
    assert len(matches) == 1, f"{page.name}: {len(matches)} blocks open with {first!r}"
    return matches[0]


# --- pasting into the preset ------------------------------------------------------


def _load(path: Path) -> Any:
    return read_yaml(path.read_text(encoding="utf-8"))


def _dump(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8")


def _wired_in(model: str) -> Callable[[Path, Any], None]:
    """``models.yaml`` with each of *block*'s records added to *model*'s wiring."""

    def paste(path: Path, block: Any) -> None:
        models = _load(path)
        (named,) = [row for row in models if row.get("name") == model]
        named["wiring"].extend(block)
        _dump(path, models)

    return paste


def _record_of(model: dict[str, Any], block: dict[str, Any]) -> dict[str, Any]:
    """The wiring record of *model* that names the first address *block* names."""
    first = record_addresses(block)[0]
    (wired,) = [row for row in model["wiring"] if first in record_addresses(row)]
    return wired


def _slices_restated_in(model: str) -> Callable[[Path, Any], None]:
    """``models.yaml`` with each slice of *block*'s records replacing *model*'s slice of that element."""

    def paste(path: Path, block: Any) -> None:
        models = _load(path)
        (named,) = [row for row in models if row.get("name") == model]
        for record in block:
            wired = _record_of(named, record)
            for restated in record["slices"]:
                (index,) = [
                    i
                    for i, held in enumerate(wired["slices"])
                    if held["element"] == restated["element"]
                ]
                wired["slices"][index] = restated
        _dump(path, models)

    return paste


def _update(path: Path, block: Any) -> None:
    """A mapping file with *block*'s keys replacing the file's."""
    data = _load(path) if path.exists() else {}
    data.update(block)
    _dump(path, data)


def _by(key: str) -> Callable[[Path, Any], None]:
    """A list file with each of *block*'s records replacing the one of the same *key*."""

    def paste(path: Path, block: Any) -> None:
        records = _load(path) if path.exists() else []
        for record in block:
            records = [row for row in records if row.get(key) != record[key]]
            records.append(record)
        _dump(path, records)

    return paste


def _wiring_of(model: str) -> Callable[[Path, Any], None]:
    """``models.yaml`` with each of *block*'s slots stated on *model*'s record of that quantity."""

    def paste(path: Path, block: Any) -> None:
        models = _load(path)
        (named,) = [row for row in models if row.get("name") == model]
        for record in block:
            _record_of(named, record).update(record)
        _dump(path, models)

    return paste


#: Blocks that state whole records, by first line: the preset file they belong
#: to and how they go into it.
PASTED: dict[str, tuple[str, Callable[[Path, Any], None]]] = {
    "code: erf": ("identity.yaml", _update),
    "- id: SR/SECT1": ("records/places.yaml", _by("id")),
    "- id: SR:MAG:QF:01:CURRENT:SP": ("records/channels.yaml", _by("id")),
    "- id: BTS:RACK:03:UNIT:01:X": ("records/channels.yaml", _by("id")),
    "wiring: BTS:DIAG:BPM:01:POSITION:X": (source_path("models"), _wiring_of("BTS")),
    "- class: Undulator": (source_path("classes"), _by("class")),
    "- name: taper_setpoint": (source_path("signals"), _by("name")),
    "# facility/imported/names/channels.yaml": (
        "imported/names/channels.yaml",
        _by("id"),
    ),
    "BR:DIAG:DCCT:01:CURRENT:RB:": (source_path("behaviours"), _update),
    "SR:MAG:SEPTUM:01:CURRENT:WAVEFORM:": (source_path("behaviours"), _update),
    "GTL:DIAG:BPM:01:SUM:RB:": (source_path("behaviours"), _update),
    "SR:VAC:VALVE:01:POSITION:OPEN:": (source_path("behaviours"), _update),
    "ES1:DET:MCA:01:SPECTRUM:WAVEFORM:": (source_path("behaviours"), _update),
    "ES1:MOT:STAGE:01:STOP:SP:": (source_path("behaviours"), _update),
    "- id: ES1:DET:MCA:01:SPECTRUM:WAVEFORM": ("records/channels.yaml", _by("id")),
    "# the same channel, its start value from an array file": (source_path("behaviours"), _update),
    "- id: ES1:DET:MCA:01:FRAMES:RB": ("records/channels.yaml", _by("id")),
    "ES1:DET:MCA:01:FRAMES:RB:": (source_path("behaviours"), _update),
    "- id: ES1:DET:CAM:01:IMAGE:RB": ("records/channels.yaml", _by("id")),
    "ES1:DET:CAM:01:IMAGE:RB:": (source_path("behaviours"), _update),
    "- id: SR:MAG:QF:01:VOLTAGE:RB": ("records/channels.yaml", _by("id")),
    "wiring: SR:MAG:QF:01:CURRENT:SP SR:MAG:QF:01:CURRENT:RB SR:MAG:QF:01:VOLTAGE:RB": (
        source_path("models"),
        _wiring_of("SR"),
    ),
    "wiring: BR:MAG:DIPOLE-RAMP:01:CURRENT:SP": (
        source_path("models"),
        _slices_restated_in("BR"),
    ),
    "- id: SR/BEND-PS": ("records/devices.yaml", _by("id")),
    "- id: SR:MAG:BEND:CURRENT:SP": ("records/channels.yaml", _by("id")),
    "wiring: SR:MAG:BEND:CURRENT:SP SR:MAG:BEND:VOLTAGE:RB": (
        source_path("models"),
        _wired_in("SR"),
    ),
    "- id: SR/SH1": ("records/devices.yaml", _by("id")),
    "- id: SH1-S-part-of-SH1": ("records/relations.yaml", _by("id")),
}


def _array_file(array: np.ndarray) -> bytes:
    """*array* as the bytes of a NumPy array file."""
    held = BytesIO()
    np.save(held, array)
    return held.getvalue()


#: The files a pasted block names that the page does not show, by path in the tree.
TREE_FILES: dict[str, str | bytes] = {
    "simulation/values/mca_spectrum.csv": "0.0\n" * 1024,
    "simulation/values/mca_spectrum.npy": _array_file(np.zeros(1024, dtype=np.uint32)),
    "simulation/values/cam_dark.npy": _array_file(np.zeros((480, 640), dtype=np.uint16)),
    "simulation/values/cam_screen.npy": _array_file(np.zeros((480, 640), dtype=np.uint16)),
}

#: Blocks that show part of a preset record, by first line: the preset file.
SUBSETS: dict[str, str] = {
    "SR:DIAG:DCCT:01:CURRENT:RB:": source_path("behaviours"),
    "SR:VAC:GAUGE:SR03:PRESSURE:RB:": source_path("behaviours"),
    "ES1:MOT:STAGE:01:STATUS:MOVE:": source_path("behaviours"),
    "- name: BTS": source_path("models"),
    "- id: ES1-MCA01": source_path("devices"),
}

#: Blocks that show a wiring record of the preset, by key: the model that holds it.
WIRING_SUBSETS: dict[str, str] = {
    "wiring: SR:MAG:QF:01:CURRENT:SP SR:MAG:QF:01:CURRENT:RB": "SR",
}

#: The block of a record that sums further setpoints onto its own, by first line.
SUMMING = "- setpoint: SR:MAG:QF:01:CURRENT:SP"

#: The fixes block, applied on top of the imported channel list.
FIXES = "schema: osprey.facility.fixes/1"

#: The relation tables, by first line: the ``import_relations`` argument each is.
RELATION_TABLES: dict[str, str] = {
    "type,subject,object,object_kind,object_class,document,version,locator": "table",
    "place,within,document,version": "places",
    "thing,name,scheme,document": "names",
}

#: The channel list the page includes, relative to the page.
CHANNEL_LIST = "examples/facility/channels.csv"


def _validates(facility_dir: Path) -> str:
    """The validator's output for *facility_dir*; empty-handed when it passes."""
    from osprey.cli.facility_report import validate_facility

    out = StringIO()
    code = validate_facility(
        facility_dir, project_name="ca", file=out, extra_checks=FRAMEWORK_CHECKS
    )
    return "" if code == 0 else out.getvalue() or f"exit {code}"


def _subset(part: Any, whole: Any) -> bool:
    """Whether *part* states only what *whole* states.

    A mapping is a subset when each of its keys is in *whole* with a subset
    value; a list when each of its items is a subset of some item of *whole*.
    """
    if isinstance(part, dict):
        return isinstance(whole, dict) and all(
            key in whole and _subset(value, whole[key]) for key, value in part.items()
        )
    if isinstance(part, list):
        return isinstance(whole, list) and all(
            any(_subset(item, candidate) for candidate in whole) for item in part
        )
    return bool(part == whole)


def _facility_blocks() -> list[Block]:
    return [block for block in _blocks(FACILITY_PAGE) if block.kind == "code-block"]


def test_every_block_on_the_facility_page_is_checked() -> None:
    placed = {*PASTED, *SUBSETS, *WIRING_SUBSETS, *RELATION_TABLES, FIXES, SUMMING}
    skipped = {first for page, first in SKIPPED if page == FACILITY_PAGE.name}
    unplaced = [
        f"{block.line}: {block.first}"
        for block in _facility_blocks()
        if block.first not in placed | skipped
    ]
    assert unplaced == []
    present = {block.first for block in _facility_blocks()}
    assert sorted((placed | skipped) - present) == []


def _import_relation_tables(facility: Path, tmp_path: Path) -> set[str]:
    """Import the page's relation tables into *facility*; the ids of the records they make."""
    from osprey_facility.layers.relations import import_relations

    tables: dict[str, Path] = {}
    for first, argument in RELATION_TABLES.items():
        path = tmp_path / f"{argument}.csv"
        path.write_text(_block(FACILITY_PAGE, first).text, encoding="utf-8")
        tables[argument] = path

    table = tables.pop("table")
    written = import_relations(table, facility, "cables", **tables)

    layer = facility / "imported/cables"
    assert {path.name for path in written} >= {"relations.yaml", "devices.yaml", "places.yaml"}
    assert [record["id"] for record in _load(layer / "places.yaml")] == ["BR/RK01"]
    assert _load(layer / "devices.yaml")[0]["class"] == "PowerSupply"
    assert len(_load(layer / "relations.yaml")) == 3
    return {
        record["id"] for name in ("places.yaml", "devices.yaml") for record in _load(layer / name)
    }


def _strings(node: Any) -> set[str]:
    """Every string *node* holds, as a key or a value."""
    if isinstance(node, dict):
        return _strings([*node, *node.values()])
    if isinstance(node, list):
        return {text for item in node for text in _strings(item)}
    return {node} if isinstance(node, str) else set()


def test_no_pasted_block_states_a_record_the_relation_tables_name() -> None:
    """Else a paste could stand in for a record the tables need of the preset."""
    tables = "".join(_block(FACILITY_PAGE, first).text for first in RELATION_TABLES)
    named = {cell for line in tables.splitlines() for cell in line.split(",") if cell}
    pasted = {
        record["id"]
        for first in PASTED
        if isinstance(data := _block(FACILITY_PAGE, first).data, list)
        for record in data
        if "id" in record
    }
    assert pasted and pasted.isdisjoint(named)


@pytest.mark.slow  # validating the whole preset takes a few seconds
def test_the_relation_tables_and_the_pasted_blocks_build_on_the_preset(tmp_path: Path) -> None:
    facility = tmp_path / "facility"
    shutil.copytree(PRESET, facility)
    made = _import_relation_tables(facility, tmp_path)
    for first, (relative, paste) in PASTED.items():
        block = _block(FACILITY_PAGE, first).data
        # A block must stand on the preset, not on a record only the tables bring.
        assert made.isdisjoint(_strings(block)), first
        paste(facility / relative, block)
    for relative, held in TREE_FILES.items():
        (facility / relative).parent.mkdir(parents=True, exist_ok=True)
        (facility / relative).write_bytes(held.encode() if isinstance(held, str) else held)
    assert _validates(facility) == ""


@pytest.mark.parametrize("first", sorted(SUBSETS))
def test_a_partial_block_is_a_subset_of_the_preset_record(first: str) -> None:
    block = _block(FACILITY_PAGE, first).data
    preset = _load(PRESET / SUBSETS[first])
    if isinstance(block, dict):
        assert _subset(block, preset), f"{first} states what the preset's record does not"
    else:
        for record in block:
            key = "name" if "name" in record else "id"
            named = [row for row in preset if row.get(key) == record[key]]
            assert len(named) == 1, f"the preset has no single record {record[key]}"
            assert _subset(record, named[0]), f"{first} states what the preset's record does not"


@pytest.mark.parametrize("first", sorted(WIRING_SUBSETS))
def test_a_wiring_block_is_a_record_of_the_preset(first: str) -> None:
    models = _load(PRESET / source_path("models"))
    (model,) = [row for row in models if row.get("name") == WIRING_SUBSETS[first]]
    for record in _block(FACILITY_PAGE, first).data:
        assert _subset(record, _record_of(model, record)), (
            f"{first} states what the preset's record does not"
        )


@pytest.mark.slow  # validating the whole preset takes a few seconds
def test_the_summing_record_builds_on_the_preset_with_its_stated_setpoint(tmp_path: Path) -> None:
    """The preset's record with the block's further inputs, their channels beside its setpoint."""
    from osprey_connectors.simulation.engines import wired_channels

    (block,) = _block(FACILITY_PAGE, SUMMING).data
    facility = tmp_path / "facility"
    shutil.copytree(PRESET, facility)
    channels = _load(facility / source_path("channels"))
    (own,) = [row for row in channels if row["id"] == block["setpoint"]]
    further = [entry["address"] for entry in block["inputs"] if entry["address"] != own["id"]]
    for address in further:
        channels.append({"id": address, "role": "setpoint", "unit": own["unit"], "on": own["on"]})
    _dump(facility / source_path("channels"), channels)
    models = _load(facility / source_path("models"))
    (model,) = [row for row in models if row.get("name") == "SR"]
    record = _record_of(model, block)
    assert _subset({k: v for k, v in block.items() if k not in ("inputs", "setpoint")}, record)
    record.update(inputs=block["inputs"], setpoint=block["setpoint"])
    _dump(facility / source_path("models"), models)

    assert _validates(facility) == ""
    served = wired_channels([record])
    assert served[0]["address"] == block["setpoint"] and not served[0].get("mixed")
    assert [entry["address"] for entry in served if entry.get("held")] == further


def test_the_channel_list_and_its_fixes_build_on_the_preset(tmp_path: Path) -> None:
    """``osprey facility import list`` replaces the bundled preset, then imports."""
    import click

    from osprey.cli.facility_cmd import _replace_or_refuse
    from osprey_facility.layers.list import import_list
    from osprey_facility.roots import FacilityRoots

    facility = tmp_path / "facility"
    shutil.copytree(PRESET, facility)
    with click.Context(click.Command("list")) as ctx:
        _replace_or_refuse(ctx, "list", FacilityRoots.single(facility), tmp_path)

    import_list(HOW_TO / CHANNEL_LIST, facility)
    _dump(facility / source_path("fixes"), _block(FACILITY_PAGE, FIXES).data)

    assert _validates(facility) == ""


def test_the_page_includes_the_channel_list() -> None:
    includes = [block.arg for block in _blocks(FACILITY_PAGE) if block.kind == "literalinclude"]
    assert CHANNEL_LIST in includes


def _includes() -> Iterator[Block]:
    for block in _blocks(FACILITY_PAGE):
        if block.kind == "literalinclude" and block.arg != CHANNEL_LIST:
            yield block


@pytest.mark.parametrize("block", list(_includes()), ids=lambda block: block.arg)
def test_an_included_preset_file_is_a_bundled_file(block: Block) -> None:
    """The page shows the shipped file after the line that marks it bundled."""
    from osprey.facility.bundled import bundled_origin, header_line

    path = (HOW_TO / block.arg).resolve()
    assert path.is_relative_to(PRESET), f"{block.arg} is not a file of the preset"
    assert bundled_origin(path) == "example"
    marker = header_line("example").split(". ", 1)[1]
    assert block.options.get("start-after") == marker


# --- the MML mapping fragments ---------------------------------------------------


def test_the_mapping_fragments_hold_keys_the_mapping_reads() -> None:
    from osprey_facility.layers.mml import mapping

    blocks = [block for block in _blocks(MML_PAGE) if block.first == "families:"]
    assert blocks, f"{MML_PAGE.name}: no block opens with 'families:'"
    for block in blocks:
        for raw, body in block.data["families"].items():
            path = f"families.{raw}"
            assert set(body) <= mapping._FAMILY_REQUIRED | mapping._FAMILY_OPTIONAL, path
            if "devices" in body:
                mapping._devices(body, path)
            if "fields" in body:
                mapping._fields(body["fields"], f"{path}.fields")

    models = _block(MML_PAGE, "models:").data["models"]
    for raw, body in models.items():
        path = f"models.{raw}"
        assert set(body) <= mapping._MODEL_REQUIRED | mapping._MODEL_OPTIONAL, path
        mapping._places(body["places"], f"{path}.places")


def test_every_block_on_the_mml_page_is_checked() -> None:
    placed = {"families:", "models:"}
    skipped = {first for page, first in SKIPPED if page == MML_PAGE.name}
    firsts = [block.first for block in _blocks(MML_PAGE)]
    assert sorted(set(firsts) - placed - skipped) == []
    assert sorted((placed | skipped) - set(firsts)) == []
