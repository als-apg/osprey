"""The retired ``schema:`` source header: deleted by ``osprey upgrade``, a key no source has.

A facility source states no format; the stamp at the root of the facility tree
records it. The entry deletes the header line from every source that carried
one, and the build refuses a top-level ``schema`` key as it refuses any key a
source does not have.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

import pytest

from osprey_facility.combine import combine
from osprey_facility.format_stamp import (
    FACILITY_ENTRIES,
    current_facility_format,
)
from osprey_facility.ledger import load_ledger, verify_examples
from osprey_facility.sources import Sources, load_sources
from osprey_facility_tests._entry_trees import write_file

ENTRY = FACILITY_ENTRIES / "004-retire-source-headers"
TEMPLATES = Path(__file__).resolve().parents[4] / "src" / "osprey" / "templates" / "facilities"


def _step() -> ModuleType:
    spec = importlib.util.spec_from_file_location("retire_headers_step", ENTRY / "step.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# --- the entry ----------------------------------------------------------------


def test_the_entry_examples_hold() -> None:
    entries, problems = load_ledger(FACILITY_ENTRIES, "facility")
    assert problems == []
    [entry] = [e for e in entries if e.slug == "retire-source-headers"]
    assert (entry.format, entry.kind, entry.warn_from) == (4, "automatic", None)
    assert verify_examples(entry) == []
    assert current_facility_format() == 27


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
    write_file(tmp_path, rel, "# Kept.\r\nschema: osprey.facility.x/1\r\nkey: 1  # also kept\r\n")
    assert _step().plan(tmp_path) == {rel: b"# Kept.\r\nkey: 1  # also kept\r\n"}


def test_the_step_deletes_a_header_continued_on_indented_lines(tmp_path: Path) -> None:
    write_file(tmp_path, "identity.yaml", "schema:\n  osprey.facility.identity/1\ncode: demo\n")
    assert _step().plan(tmp_path) == {"identity.yaml": b"code: demo\n"}


def test_a_header_only_file_becomes_comments_only(tmp_path: Path) -> None:
    write_file(tmp_path, "limits.yaml", "# Limits are opt-in.\nschema: osprey.facility.limits/1\n")
    assert _step().plan(tmp_path) == {"limits.yaml": b"# Limits are opt-in.\n"}


def test_a_header_the_line_edit_cannot_remove_stops_the_plan(tmp_path: Path) -> None:
    write_file(tmp_path, "provenance/fixes.yaml", "{schema: osprey.facility.fixes/1, fixes: []}\n")
    with pytest.raises(ValueError, match=r"provenance/fixes\.yaml"):
        _step().plan(tmp_path)


@pytest.mark.parametrize("rel", ["scenarios/.draft.yaml", "simulation/measurement/.ring.yaml"])
def test_the_step_deletes_the_header_of_a_hidden_keyed_file_the_reader_reads(
    tmp_path: Path, rel: str
) -> None:
    write_file(tmp_path, rel, "schema: osprey.facility.x/1\nkey: 1\n")
    assert _step().plan(tmp_path) == {rel: b"key: 1\n"}


@pytest.mark.parametrize("through", ["file", "directory"])
def test_a_symlinked_source_with_a_header_is_named(tmp_path: Path, through: str) -> None:
    root = tmp_path / "facility"
    elsewhere = write_file(tmp_path, "elsewhere/warm.yaml", "schema: osprey.facility.x/1\nkey: 1\n")
    (root / "simulation").mkdir(parents=True)
    if through == "file":
        (root / "simulation" / "scenarios").mkdir()
        (root / "simulation" / "scenarios" / "warm.yaml").symlink_to(elsewhere)
    else:
        (root / "simulation" / "scenarios").symlink_to(elsewhere.parent, target_is_directory=True)
    with pytest.raises(ValueError, match="^simulation/scenarios/warm.yaml .* a symbolic link"):
        _step().plan(root)
    write_file(tmp_path, "elsewhere/warm.yaml", "key: 1\n")
    assert _step().plan(root) == {}


def test_the_step_leaves_files_outside_the_set_and_nested_keys_alone(tmp_path: Path) -> None:
    write_file(tmp_path, "imported/mml/mapping.yaml", "schema: osprey.facility.mml/1\n")
    write_file(tmp_path, "records/channels.yaml", "- id: A\n")
    write_file(tmp_path, "knowledge/notes.yaml", "schema: x\n")
    write_file(tmp_path, "provenance/policy.yaml", "relations:\n  schema: x\n")
    write_file(tmp_path, "identity.yaml", "code: [unclosed\n")
    write_file(tmp_path, "simulation/scenarios/list.yaml", "- id: x\n")
    assert _step().plan(tmp_path) == {}


@pytest.mark.parametrize(
    "data",
    [
        b"schema: osprey.facility.x/1\ncode: [unclosed\n",
        b"schema: osprey.facility.x/1\nname: Z\xfcrich\n",
        b"schema: osprey.facility.x/1\nx: 2026-13-45\n",
        b"- schema: osprey.facility.x/1\n",
        b"{code: X, schema: osprey.facility.x/1\n",
        b"code: [\n  schema: x\n",
    ],
    ids=["no-yaml", "no-utf8", "impossible-date", "a-list", "in-braces", "indented"],
)
def test_a_source_that_cannot_be_read_and_seems_to_carry_a_header_is_named(
    tmp_path: Path, data: bytes
) -> None:
    (tmp_path / "identity.yaml").write_bytes(data)
    with pytest.raises(ValueError, match="^identity.yaml cannot be read and seems to carry"):
        _step().plan(tmp_path)


@pytest.mark.parametrize("text", ["# schema: x\ncode: [\n", "code: [schema, x\n"])
def test_a_source_that_cannot_be_read_and_carries_no_header_is_not_named(
    tmp_path: Path, text: str
) -> None:
    write_file(tmp_path, "identity.yaml", text)
    assert _step().plan(tmp_path) == {}


@pytest.mark.parametrize("name", ["example", "hello_world"])
def test_the_bundled_facilities_carry_no_header(name: str) -> None:
    assert _step().plan(TEMPLATES / name) == {}


# --- the readers --------------------------------------------------------------


@pytest.mark.parametrize(
    "rel",
    [
        "identity.yaml",
        "limits.yaml",
        "provenance/policy.yaml",
        "simulation/scenarios/warm.yaml",
        "simulation/measurement/ring.yaml",
    ],
)
def test_a_header_is_refused_as_an_unknown_key(tmp_path: Path, rel: str) -> None:
    write_file(tmp_path, rel, "schema: osprey.facility.x/1\n")
    [error] = load_sources(tmp_path).errors
    assert error.kind == "source-invalid"
    assert "unknown key `schema`" in error.detail
    assert rel in error.remedy


def test_a_behaviours_header_is_refused(tmp_path: Path) -> None:
    """Every top-level key there is an address, so the header is an address with no mapping."""
    write_file(tmp_path, "simulation/behaviours.yaml", "schema: osprey.facility.x/1\n")
    [error] = load_sources(tmp_path).errors
    assert (error.kind, error.record_id) == (
        "source-invalid",
        "simulation/behaviours.yaml.schema",
    )


def test_a_fixes_header_is_refused_as_an_unknown_key(tmp_path: Path) -> None:
    write_file(tmp_path, "provenance/fixes.yaml", "schema: osprey.facility.fixes/1\nfixes: []\n")
    loaded = load_sources(tmp_path)
    assert loaded.errors == []
    [error] = combine(loaded.sources).errors
    assert error.record_id == "provenance/fixes.yaml.schema"
    assert error.detail == "is an unknown key"


def test_fixes_without_a_header_combine_cleanly() -> None:
    assert combine(Sources(fixes={"fixes": []})).errors == []
