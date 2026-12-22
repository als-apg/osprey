"""The retired ``schema:`` source header: refused by name, deleted by ``osprey upgrade``.

A facility source states no format; the stamp at the root of the facility tree
records it. A source in the header set that still carries a top-level
``schema`` key is refused at the parse point with the file named and the fix,
never as an unknown key. ``or run `osprey upgrade``` is added only while the
tree's stamp is below format 3, the format whose entry deletes the header.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

import pytest

from osprey_facility.combine import combine
from osprey_facility.format_stamp import (
    FACILITY_ENTRIES,
    FORMAT_STAMP_NAME,
    current_facility_format,
    write_facility_stamp,
)
from osprey_facility.ledger import _verify_examples, load_ledger
from osprey_facility.sources import Sources, load_sources

ENTRY = FACILITY_ENTRIES / "003-retire-source-headers"
TEMPLATES = Path(__file__).resolve().parents[4] / "src" / "osprey" / "templates" / "facilities"
UPGRADE = "or run `osprey upgrade`"


def _step() -> ModuleType:
    spec = importlib.util.spec_from_file_location("retire_headers_step", ENTRY / "step.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write(root: Path, rel: str, data: bytes | str) -> Path:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(data, str):
        data = data.encode("utf-8")
    path.write_bytes(data)
    return path


# --- the entry ----------------------------------------------------------------


def test_the_entry_examples_hold() -> None:
    entries, problems = load_ledger(FACILITY_ENTRIES, "facility")
    assert problems == []
    [entry] = [e for e in entries if e.slug == "retire-source-headers"]
    assert (entry.format, entry.kind, entry.warn_from) == (3, "automatic", None)
    assert _verify_examples(entry) == []
    assert current_facility_format() == 3


def test_the_example_carries_a_header_in_the_format_2_behaviours_and_a_scenario() -> None:
    before = ENTRY / "example" / "before"
    for rel in ("simulation/seeds.yaml", "simulation/scenarios/warm.yaml"):
        assert "schema:" in (before / rel).read_text(encoding="utf-8")


# --- the step -----------------------------------------------------------------


@pytest.mark.parametrize(
    "rel",
    [
        "identity.yaml",
        "limits.yaml",
        "seeds.yaml",
        "simulation/seeds.yaml",
        "simulation/behaviours.yaml",
        "fixes.yaml",
        "provenance/fixes.yaml",
        "policy.yaml",
        "provenance/policy.yaml",
        "scenarios/warm.yaml",
        "simulation/scenarios/warm.yaml",
        "measurement/ring.yaml",
        "simulation/measurement/ring.yaml",
    ],
)
def test_the_step_deletes_the_header_line_and_keeps_every_other_byte(
    tmp_path: Path, rel: str
) -> None:
    _write(tmp_path, rel, "# Kept.\r\nschema: osprey.facility.x/1\r\nkey: 1  # also kept\r\n")
    assert _step().plan(tmp_path) == {rel: b"# Kept.\r\nkey: 1  # also kept\r\n"}


def test_the_step_deletes_a_header_continued_on_indented_lines(tmp_path: Path) -> None:
    _write(tmp_path, "identity.yaml", "schema:\n  osprey.facility.identity/1\ncode: demo\n")
    assert _step().plan(tmp_path) == {"identity.yaml": b"code: demo\n"}


def test_a_header_only_file_becomes_comments_only(tmp_path: Path) -> None:
    _write(tmp_path, "limits.yaml", "# Limits are opt-in.\nschema: osprey.facility.limits/1\n")
    assert _step().plan(tmp_path) == {"limits.yaml": b"# Limits are opt-in.\n"}


def test_a_header_the_line_edit_cannot_remove_stops_the_plan(tmp_path: Path) -> None:
    _write(tmp_path, "provenance/fixes.yaml", "{schema: osprey.facility.fixes/1, fixes: []}\n")
    with pytest.raises(ValueError, match=r"provenance/fixes\.yaml"):
        _step().plan(tmp_path)


def test_the_step_leaves_files_outside_the_set_and_nested_keys_alone(tmp_path: Path) -> None:
    _write(tmp_path, "imported/mml/mapping.yaml", "schema: osprey.facility.mml/1\n")
    _write(tmp_path, "records/channels.yaml", "- id: A\n")
    _write(tmp_path, "knowledge/notes.yaml", "schema: x\n")
    _write(tmp_path, "provenance/policy.yaml", "relations:\n  schema: x\n")
    _write(tmp_path, "identity.yaml", "code: [unclosed\n")
    _write(tmp_path, "simulation/scenarios/list.yaml", "- schema: x\n")
    assert _step().plan(tmp_path) == {}


@pytest.mark.parametrize("name", ["example", "hello_world"])
def test_the_bundled_facilities_carry_no_header(name: str) -> None:
    assert _step().plan(TEMPLATES / name) == {}


# --- the readers --------------------------------------------------------------


def _header_error(root: Path):
    loaded = load_sources(root)
    [error] = loaded.errors
    assert (error.kind, error.record_kind) == ("source-invalid", "path")
    assert "unknown key" not in error.detail
    return error


@pytest.mark.parametrize(
    "rel",
    [
        "identity.yaml",
        "limits.yaml",
        "simulation/behaviours.yaml",
        "provenance/policy.yaml",
        "provenance/fixes.yaml",
        "simulation/scenarios/warm.yaml",
        "simulation/measurement/ring.yaml",
    ],
)
def test_a_header_is_refused_by_name_with_the_upgrade_below_format_3(
    tmp_path: Path, rel: str
) -> None:
    _write(tmp_path, rel, "schema: osprey.facility.x/1\n")
    error = _header_error(tmp_path)
    assert error.record_id == f"{rel}.schema"
    assert error.remedy == f"remove the `schema:` line from {rel} {UPGRADE}"


def test_a_tree_stamped_at_format_3_is_not_sent_to_the_upgrade(tmp_path: Path) -> None:
    _write(tmp_path, "identity.yaml", "schema: osprey.facility.identity/1\ncode: demo\n")
    write_facility_stamp(tmp_path, 3)
    error = _header_error(tmp_path)
    assert error.remedy == "remove the `schema:` line from identity.yaml"


def test_a_tree_stamped_below_format_3_is_sent_to_the_upgrade(tmp_path: Path) -> None:
    _write(tmp_path, "identity.yaml", "schema: osprey.facility.identity/1\ncode: demo\n")
    write_facility_stamp(tmp_path, 2)
    assert _header_error(tmp_path).remedy.endswith(UPGRADE)


def test_an_unreadable_stamp_gives_no_upgrade_hint(tmp_path: Path) -> None:
    _write(tmp_path, "identity.yaml", "schema: osprey.facility.identity/1\ncode: demo\n")
    _write(tmp_path, FORMAT_STAMP_NAME, "facility: [\n")
    assert _header_error(tmp_path).remedy == "remove the `schema:` line from identity.yaml"


def test_a_fixes_header_is_reported_once_through_the_build(tmp_path: Path) -> None:
    _write(tmp_path, "provenance/fixes.yaml", "schema: osprey.facility.fixes/1\nfixes: []\n")
    loaded = load_sources(tmp_path)
    assert [e.record_id for e in loaded.errors] == ["provenance/fixes.yaml.schema"]
    assert combine(loaded.sources).errors == []


def test_combine_refuses_a_fixes_header_by_name() -> None:
    result = combine(Sources(fixes={"schema": "osprey.facility.fixes/1", "fixes": []}))
    [error] = result.errors
    assert error.record_id == "provenance/fixes.yaml.schema"
    assert "unknown key" not in error.detail
    assert error.remedy == "remove the `schema:` line from provenance/fixes.yaml"


def test_fixes_without_a_header_combine_cleanly() -> None:
    assert combine(Sources(fixes={"fixes": []})).errors == []
