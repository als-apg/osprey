"""The deployment-root declaration: its invariants, its accessors, and its reach.

The derivation section applies the rules every table module follows to the
declaration and runs the pins of ``tests/test_repo_layout_tables.py`` against the
result, so the declaration provably carries every value those tables hold,
order included, before any table is computed from it.
"""

from __future__ import annotations

import subprocess
import sys
import types
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import pytest

import tests.test_repo_layout_tables as table_pins
from osprey import repo_layout
from osprey.repo_layout import (
    FORMER_BOOT_HOOK,
    FORMER_BOOT_UNIT,
    FORMER_FACILITY_DIR,
    PROTECTED_FORMER_NAMES,
    EntryKind,
    InitRole,
    RenderedSource,
    RootChild,
    RootEntry,
    Zone,
    check_layout,
    child_display_path,
    child_path,
    convention_rows,
    display_path,
    entry,
    image_excluded_rows,
    layer_rows,
    listing_name,
    non_convention_source_rows,
    paths,
    rows_in_zone,
    rows_with_init,
    top_level_names,
    watchdogs_source_dir,
    with_paths,
    zoned_rows,
)
from osprey.upgrade.stamp import DEPLOYMENT_ENTRIES
from osprey.utils import workspace
from osprey_facility.ledger import load_entry_function
from tests._former_root_layout import FORMER_LOGIN_DIR, FORMER_PATHS

#: A layout with entries nested under two new top-level directories: four
#: agent-facing entries under ``agent/`` (one renamed) and the scripts under
#: ``ops/``.
NESTED_PATHS: dict[str, str] = {
    "rules": "agent/rules",
    "watchdogs": "agent/watchdogs",
    "mcp_servers": "agent/mcp_servers",
    "web-terminal-context": "agent/context",
    "scripts": "ops/scripts",
}


@pytest.fixture
def nested_layout(monkeypatch: pytest.MonkeyPatch) -> tuple[RootEntry, ...]:
    rows = with_paths(NESTED_PATHS)
    monkeypatch.setattr(repo_layout, "ROOT_ENTRIES", rows)
    return rows


# --- invariants ------------------------------------------------------------------


def test_the_declared_layout_is_consistent() -> None:
    check_layout(repo_layout.ROOT_ENTRIES, repo_layout.ROOT_CHILDREN)


def test_keys_and_paths_are_unique_and_relative_posix() -> None:
    rows = repo_layout.ROOT_ENTRIES
    assert len({row.key for row in rows}) == len(rows)
    assert len({row.path for row in rows}) == len(rows)
    for path in [*paths(rows), *(c.path for c in repo_layout.ROOT_CHILDREN)]:
        assert path and not path.startswith("/") and not path.endswith("/"), path
        assert "\\" not in path and ".." not in path.split("/"), path


def test_every_key_equals_its_path_or_its_name_but_one() -> None:
    """The context row keeps the key profiles spell while its directory is ``context``."""
    assert {
        row.key: row.path
        for row in repo_layout.ROOT_ENTRIES
        if row.key not in (row.path, row.path.rsplit("/", 1)[-1])
    } == {"web-terminal-context": "agent/context"}


def test_every_row_states_its_purpose() -> None:
    for item in (*repo_layout.ROOT_ENTRIES, *repo_layout.ROOT_CHILDREN):
        assert item.purpose and item.purpose == item.purpose.strip(), item.key


def test_a_convention_purpose_is_the_convention_description() -> None:
    """The convention directory's description is the row's purpose, stated nowhere else."""
    assert {row.path: row.purpose for row in convention_rows()} == {
        pin["source"]: pin["description"] for pin in table_pins._CONVENTION_DIR_ROWS
    }


#: The rows that are directories; ``.git`` is the one row that may be either, and
#: every other row is a file.
_DIRECTORY_KEYS = frozenset(
    {
        "facility",
        "web",
        "tiers",
        "users",
        "apps",
        ".osprey",
        "rules",
        "skills",
        "stylelib",
        "agents",
        "commands",
        "output-styles",
        "hooks",
        "web-terminal-context",
        "watchdogs",
        "code_review",
        "mcp_servers",
        "services",
        "project",
        "profiles",
        "scripts",
        "var",
        "build",
        ".claude",
    }
)


def test_every_row_declares_its_kind() -> None:
    kinds = {row.key: row.kind for row in repo_layout.ROOT_ENTRIES}
    assert {key for key, kind in kinds.items() if kind is EntryKind.DIRECTORY} == _DIRECTORY_KEYS
    assert {key for key, kind in kinds.items() if kind is EntryKind.EITHER} == {".git"}


def test_child_keys_name_roles() -> None:
    keys = {(item.parent, item.key) for item in repo_layout.ROOT_CHILDREN}
    assert keys == {
        ("scripts", "verify-script"),
        ("scripts", "boot-hook"),
        ("web", "canopy-library"),
        ("web", "canopy-collections"),
        ("web", "canopy-theme"),
        ("web", "landing"),
        ("var", "runtime"),
    }
    for _, key in keys:
        assert key == key.lower() and "_" not in key and "/" not in key and "." not in key, key


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda rows: (*rows, rows[0]), "duplicate keys"),
        (lambda rows: (*rows, replace(rows[0], key="other")), "paths declared twice"),
        (lambda rows: (replace(rows[0], path="/profile.yml"), *rows[1:]), "leading or trailing"),
        (lambda rows: (replace(rows[0], path="profile.yml/"), *rows[1:]), "leading or trailing"),
        (lambda rows: (replace(rows[0], path=""), *rows[1:]), "'' is empty"),
        (lambda rows: (replace(rows[0], path="a//b"), *rows[1:]), "empty, '.' or '..' segment"),
        (lambda rows: (replace(rows[0], path="a/../b"), *rows[1:]), "'..' segment"),
        (lambda rows: (replace(rows[0], path="a/./b"), *rows[1:]), "empty, '.' or '..' segment"),
        (lambda rows: (replace(rows[0], path="a\\b"), *rows[1:]), "not a POSIX path"),
        (
            lambda rows: (*rows, RootEntry("inside", "web/inside", EntryKind.DIRECTORY, "x.")),
            "'web/inside' lies inside 'web'",
        ),
        (
            lambda rows: tuple(
                replace(row, zone=Zone.SECRETS) if row.key == "rules" else row for row in rows
            ),
            "'rules' is a convention or layer row outside the source zone",
        ),
        (
            lambda rows: tuple(
                replace(row, kind=EntryKind.FILE) if row.key == "skills" else row for row in rows
            ),
            "'skills' is a convention or layer row that is not a directory",
        ),
        (
            lambda rows: tuple(
                replace(row, kind=EntryKind.FILE) if row.key == "tiers" else row for row in rows
            ),
            "'tiers' is a convention or layer row that is not a directory",
        ),
    ],
)
def test_a_broken_layout_is_refused(
    change: Callable[[tuple[RootEntry, ...]], tuple[RootEntry, ...]], message: str
) -> None:
    with pytest.raises(ValueError, match="inconsistent deployment-root layout") as caught:
        check_layout(change(repo_layout.ROOT_ENTRIES), repo_layout.ROOT_CHILDREN)
    assert message in str(caught.value)


def test_a_misplaced_convention_file_is_reported_for_its_kind_alone() -> None:
    rows = tuple(
        replace(row, kind=EntryKind.FILE) if row.key == "skills" else row
        for row in repo_layout.ROOT_ENTRIES
    )
    with pytest.raises(ValueError) as caught:
        check_layout(rows, repo_layout.ROOT_CHILDREN)
    assert "outside the source zone" not in str(caught.value)


def test_an_image_excluded_row_must_be_one_segment() -> None:
    rows = tuple(
        replace(row, path="state/var") if row.key == "var" else row
        for row in repo_layout.ROOT_ENTRIES
    )
    with pytest.raises(ValueError) as caught:
        check_layout(rows, repo_layout.ROOT_CHILDREN)
    assert "'state/var' must be a single segment" in str(caught.value)


def test_an_overlap_is_reported_once() -> None:
    rows = (*repo_layout.ROOT_ENTRIES, RootEntry("inside", "web/inside", EntryKind.FILE, "x"))
    with pytest.raises(ValueError) as caught:
        check_layout(rows, repo_layout.ROOT_CHILDREN)
    assert str(caught.value).count("web/inside") == 1


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        (RootChild("profile.yml", "x", "x", "x"), "names 'profile.yml', not a directory row"),
        (RootChild("web", "elsewhere", "../x", "x"), "child path '../x' has an empty"),
        (RootChild("web", "landing", "other", "x"), "duplicate children ['web:landing']"),
        (
            RootChild("web", "second-landing", "landing", "x"),
            "children of 'web' share the path(s) ['landing']",
        ),
        (
            RootChild("web", "landing-part", "landing/part", "x"),
            "child path 'landing/part' of 'web' lies inside 'landing'",
        ),
    ],
)
def test_a_broken_child_is_refused(extra: RootChild, message: str) -> None:
    with pytest.raises(ValueError, match="inconsistent deployment-root layout") as caught:
        check_layout(repo_layout.ROOT_ENTRIES, (*repo_layout.ROOT_CHILDREN, extra))
    assert message in str(caught.value)


def test_children_of_different_parents_may_share_a_path() -> None:
    check_layout(
        repo_layout.ROOT_ENTRIES,
        (*repo_layout.ROOT_CHILDREN, RootChild("tiers", "facility", "facility", "x")),
    )


# --- former names ----------------------------------------------------------------


def test_the_protected_former_names_are_exactly_these() -> None:
    """Dropping one lets an agent write what ``osprey upgrade`` carries into live sources."""
    assert PROTECTED_FORMER_NAMES == (
        "personas",  # retired-spelling
        "data",
        "rules",
        "skills",
        "agents",
        "commands",
        "output-styles",
        "hooks",
        "web-terminal-context",
        "watchdogs",
        "mcp_servers",
        "services",
        "project",
        "scripts",
        "osprey.service",
        "ci-extra.yml",
    )


def test_the_protected_former_names_are_the_old_places_the_upgrade_moves_from() -> None:
    """What the upgrade carries into the live sources was closed to the agent before the move."""
    step = load_entry_function(
        DEPLOYMENT_ENTRIES / "002-regroup-deployment-root" / "step.py", "plan"
    ).__globals__
    olds = {step["_DATA"], *(old.split("/", 1)[0] for old, _new in step["_ROOT_MOVES"])}
    assert olds == {old.split("/", 1)[0] for old, _new, _is_dir in FORMER_PATHS}
    assert {*olds, FORMER_LOGIN_DIR} == set(PROTECTED_FORMER_NAMES)


def test_no_protected_former_name_is_a_live_source_name() -> None:
    live = top_level_names(rows_in_zone(Zone.SOURCE))
    assert set(live).isdisjoint(PROTECTED_FORMER_NAMES)
    assert workspace.source_zone_entries() == (*live, *PROTECTED_FORMER_NAMES)


def test_a_live_row_at_a_former_name_is_protected_once(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(repo_layout, "ROOT_ENTRIES", with_paths({"rules": "rules"}))
    entries = workspace.source_zone_entries()
    assert entries.count("rules") == 1
    assert set(PROTECTED_FORMER_NAMES) <= set(entries)


def test_the_former_locations_the_host_and_other_checkouts_still_name() -> None:
    assert FORMER_FACILITY_DIR == "data/facility"
    assert FORMER_BOOT_UNIT == "osprey.service"
    assert FORMER_BOOT_HOOK == "scripts/osprey-boot-hook.sh"


# --- render paths --------------------------------------------


def test_the_rendered_sources_are_the_facility_and_web_rows() -> None:
    assert repo_layout.rendered_sources() == (
        RenderedSource("facility", "facility", "data/facility"),
        RenderedSource("web:canopy-library", "web/canopy/library", "data/canopy/library"),
        RenderedSource(
            "web:canopy-collections", "web/canopy/collections", "data/canopy/collections"
        ),
        RenderedSource("web:canopy-theme", "web/canopy/theme", "data/canopy/theme"),
        RenderedSource("web:landing", "web/landing", "data/landing"),
    )


def test_a_render_path_is_the_one_its_row_or_child_declares() -> None:
    assert repo_layout.render_path("facility") == "data/facility"
    assert repo_layout.child_render_path("web", "landing") == "data/landing"
    with pytest.raises(KeyError):
        repo_layout.render_path("web")
    with pytest.raises(KeyError):
        repo_layout.child_render_path("scripts", "verify")


def test_the_rendered_sources_follow_a_moved_row(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(repo_layout, "ROOT_ENTRIES", with_paths({"web": "site"}))
    assert [(s.key, s.source_rel) for s in repo_layout.rendered_sources()][1:] == [
        ("web:canopy-library", "site/canopy/library"),
        ("web:canopy-collections", "site/canopy/collections"),
        ("web:canopy-theme", "site/canopy/theme"),
        ("web:landing", "site/landing"),
    ]


def _with_render(key: str, render: str | None) -> tuple[RootChild, ...]:
    return tuple(
        replace(item, render=render) if item.key == key else item
        for item in repo_layout.ROOT_CHILDREN
    )


@pytest.mark.parametrize(
    ("children", "rows", "message"),
    [
        (
            lambda: _with_render("landing", "data/facility"),
            lambda: repo_layout.ROOT_ENTRIES,
            "render paths declared twice ['data/facility']",
        ),
        (
            lambda: _with_render("landing", "data/facility/landing"),
            lambda: repo_layout.ROOT_ENTRIES,
            "render path 'data/facility/landing' lies inside the render path 'data/facility'",
        ),
        (
            lambda: _with_render("canopy-library", "data/canopy"),
            lambda: repo_layout.ROOT_ENTRIES,
            "render path 'data/canopy/collections' lies inside the render path 'data/canopy'",
        ),
        (
            lambda: repo_layout.ROOT_CHILDREN,
            lambda: tuple(
                replace(row, render="/data/facility") if row.key == "facility" else row
                for row in repo_layout.ROOT_ENTRIES
            ),
            "render path '/data/facility' of 'facility' has a leading or trailing slash",
        ),
        (
            lambda: _with_render("landing", "data/../landing"),
            lambda: repo_layout.ROOT_ENTRIES,
            "render path 'data/../landing' of 'web:landing' has an empty, '.' or '..' segment",
        ),
    ],
)
def test_a_broken_render_path_is_refused(
    children: Callable[[], tuple[RootChild, ...]],
    rows: Callable[[], tuple[RootEntry, ...]],
    message: str,
) -> None:
    with pytest.raises(ValueError, match="inconsistent deployment-root layout") as caught:
        check_layout(rows(), children())
    assert message in str(caught.value)


def test_the_live_layout_passes_every_invariant() -> None:
    check_layout(repo_layout.ROOT_ENTRIES, repo_layout.ROOT_CHILDREN)


# --- lookup and accessors --------------------------------------------------------


def test_entry_returns_the_row_and_refuses_an_unknown_key() -> None:
    assert entry("tiers").layer_kind == "tier"
    with pytest.raises(KeyError, match="'nowhere'"):
        entry("nowhere")


def test_accessors_join_the_declared_paths(tmp_path: Path) -> None:
    assert display_path("rules") == "agent/rules"
    assert display_path("rules", "x.md") == "agent/rules/x.md"
    assert child_display_path("scripts", "verify-script") == "ops/scripts/verify.sh"
    assert child_display_path("scripts", "boot-hook") == "ops/scripts/osprey-boot-hook.sh"
    assert display_path("facility") == "facility"
    assert child_display_path("web", "canopy-library") == "web/canopy/library"
    assert child_display_path("web", "canopy-collections") == "web/canopy/collections"
    assert child_display_path("web", "canopy-theme") == "web/canopy/theme"
    assert child_display_path("web", "landing") == "web/landing"
    assert child_display_path("var", "runtime") == "var/runtime"
    assert display_path("code_review", "reviewer.md") == "agent/code_review/reviewer.md"
    assert watchdogs_source_dir(tmp_path) == tmp_path / "agent" / "watchdogs"


def test_a_child_joins_wherever_its_row_resolves(tmp_path: Path) -> None:
    web_dir = tmp_path / "elsewhere"
    assert child_path(web_dir, "web", "landing") == web_dir / "landing"
    assert child_path(web_dir, "web", "canopy-library") == web_dir / "canopy" / "library"
    with pytest.raises(KeyError, match="no child 'nowhere'"):
        child_path(web_dir, "web", "nowhere")


def test_the_data_row_is_gone() -> None:
    with pytest.raises(KeyError, match="'data'"):
        entry("data")


def test_listing_name_marks_only_directories() -> None:
    assert listing_name(entry("rules")) == "agent/rules/"
    assert listing_name(entry("profile.yml")) == "profile.yml"
    assert listing_name(entry(".git")) == ".git"


def test_selection_follows_declaration_order() -> None:
    assert paths(rows_with_init(InitRole.UNTOUCHED)) == ("users", ".env", ".git", "var", "build")
    assert paths(rows_in_zone(Zone.GENERATED)) == ("var", "build")
    assert paths(layer_rows()) == ("tiers",)
    assert top_level_names(convention_rows())[:2] == ("agent", "ops")
    assert paths(zoned_rows())[:2] == ("profile.yml", "providers.yml")
    assert ".gitignore" not in paths(zoned_rows())
    assert "agent/rules" not in paths(non_convention_source_rows())
    assert paths(non_convention_source_rows())[-1] == "ops/ci-extra.yml"


# --- substitution ----------------------------------------------------------------


def test_with_paths_replaces_only_the_named_paths() -> None:
    rows = with_paths({"scripts": "tools/scripts"})
    before = {row.key: row for row in repo_layout.ROOT_ENTRIES}
    assert [row.key for row in rows] == list(before)
    for row in rows:
        expected = (
            replace(before[row.key], path="tools/scripts")
            if row.key == "scripts"
            else before[row.key]
        )
        assert row == expected
    assert entry("scripts").path == "ops/scripts", "the registry itself is not changed"


def test_with_paths_refuses_an_unknown_key_and_a_broken_layout() -> None:
    with pytest.raises(KeyError, match="nowhere"):
        with_paths({"nowhere": "x"})
    with pytest.raises(ValueError, match="paths declared twice"):
        with_paths({"skills": "agent/rules"})
    with pytest.raises(ValueError, match="'agent/rules/skills' lies inside 'agent/rules'"):
        with_paths({"skills": "agent/rules/skills"})


def test_a_nested_layout_passes_the_invariants(nested_layout: tuple[RootEntry, ...]) -> None:
    check_layout(nested_layout, repo_layout.ROOT_CHILDREN)
    assert {row.key for row in nested_layout} == {row.key for row in repo_layout.ROOT_ENTRIES}


@pytest.mark.usefixtures("nested_layout")
def test_lookups_follow_a_rebound_registry(tmp_path: Path) -> None:
    assert entry("rules").path == "agent/rules"
    assert display_path("rules", "x.md") == "agent/rules/x.md"
    assert listing_name(entry("web-terminal-context")) == "agent/context/"
    assert child_display_path("scripts", "verify-script") == "ops/scripts/verify.sh"
    assert child_display_path("web", "landing") == "web/landing"
    assert watchdogs_source_dir(tmp_path) == tmp_path / "agent" / "watchdogs"
    assert paths(rows_with_init(InitRole.SEEDED)) == ("agent/mcp_servers",)


def test_a_nested_layout_changes_the_top_level_names(monkeypatch: pytest.MonkeyPatch) -> None:
    def known_names() -> set[str]:
        return set(top_level_names(zoned_rows()))

    declared = known_names()
    regrouped = {"profiles": "config/profiles", "triggers.yml": "config/triggers.yml"}
    monkeypatch.setattr(repo_layout, "ROOT_ENTRIES", with_paths(regrouped))
    moved = set(regrouped)
    assert moved | {"agent", "ops"} <= declared
    assert "config" not in declared
    assert known_names() == (declared - moved) | {"config"}


# --- reach -----------------------------------------------------------------------


def test_importing_the_declaration_loads_no_cli_module_and_no_yaml() -> None:
    probe = (
        "import sys\n"
        "import osprey.repo_layout\n"
        "print('\\n'.join(sorted(m for m in sys.modules\n"
        "    if m.startswith('osprey.cli') or m.split('.')[0] in ('yaml', 'ruamel', '_ruamel_yaml'))))\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", probe], capture_output=True, text=True, timeout=120
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.split() == []


# --- derivation: the declaration reproduces the pinned tables --------------------


def _derived_tables() -> dict[str, types.SimpleNamespace]:
    """Every pinned table, computed from the declaration by the derivation rules."""
    source = rows_in_zone(Zone.SOURCE)
    source_plain = non_convention_source_rows()
    zoned = zoned_rows()

    # Render attributes keyed by the row's path, walked in declaration order; a
    # path on one side only is an error. The source is the row's path and the
    # description its purpose, so the mapping carries neither.
    by_path = {
        pin["source"]: {
            field: value for field, value in pin.items() if field not in ("source", "description")
        }
        for pin in table_pins._CONVENTION_DIR_ROWS
    }
    assert set(paths(convention_rows())) == set(by_path), (
        "convention rows and render attributes disagree"
    )
    render = {row.key: by_path[row.path] for row in convention_rows()}
    keys = list(render)
    convention_dirs = tuple(
        types.SimpleNamespace(**render[row.key], source=row.path, description=row.purpose)
        for row in convention_rows()
    )

    write_once = rows_with_init(InitRole.WRITE_ONCE)
    ci_emitted = (
        *paths(rows_with_init(InitRole.SCAFFOLDED)),
        child_display_path("scripts", "verify-script"),
    )
    seeded = rows_with_init(InitRole.SEEDED)
    (facility_rule,) = rows_with_init(InitRole.FACILITY_RULE)
    untouched = tuple(listing_name(row) for row in rows_with_init(InitRole.UNTOUCHED))
    layers = layer_rows()

    return {
        "profile_conventions": types.SimpleNamespace(
            _SOURCE_ZONE_ENTRIES=frozenset(top_level_names(source_plain)),
            _SECRETS_ZONE_ENTRIES=frozenset(paths(rows_in_zone(Zone.SECRETS))),
            _GENERATED_ZONE_ENTRIES=frozenset(paths(rows_in_zone(Zone.GENERATED))),
            REPO_CLAUDE_CODE_ENTRIES=frozenset(paths(rows_in_zone(Zone.CLAUDE_CODE))),
            KNOWN_ROOT_ENTRIES=frozenset(top_level_names(zoned)),
            CONVENTION_SOURCES=tuple(keys),
            SELECTED_CONVENTION_SOURCES={
                render[key]["list_field"]: key
                for key in keys
                if render[key]["list_field"] is not None
            },
            CONVENTION_DIRS=convention_dirs,
        ),
        "profile_cmd": types.SimpleNamespace(
            MATERIALIZED_SOURCE_ENTRIES=paths(rows_with_init(InitRole.REPLACED)),
        ),
        "init_cmd": types.SimpleNamespace(
            WRITE_ONCE_FILES=dict.fromkeys(paths(write_once)),
            WRITE_ONCE_DIRS=dict.fromkeys(paths(seeded)),
            CI_EMITTED_PATHS=ci_emitted,
            FACILITY_RULE_DIR=facility_rule.key,
            PRESERVED_BY_FORCE=(
                *untouched,
                *paths(write_once),
                *ci_emitted,
                *(listing_name(row) for row in seeded),
                listing_name(facility_rule),
            ),
        ),
        "build_cmd": types.SimpleNamespace(
            _NON_SOURCE_ROOT_ENTRIES=frozenset(paths(image_excluded_rows())),
        ),
        "workspace": types.SimpleNamespace(
            LAYER_DIR_KINDS={row.path: row.layer_kind for row in layers},
            LAYER_DIRNAMES=paths(layers),
        ),
        "executor": types.SimpleNamespace(
            PROFILE_SOURCE_ENTRIES=(*top_level_names(source), *PROTECTED_FORMER_NAMES),
        ),
    }


_TABLE_PINS = sorted(
    name
    for name, value in vars(table_pins).items()
    if name.startswith("test_") and isinstance(value, types.FunctionType)
)


@pytest.mark.parametrize("pin", _TABLE_PINS)
def test_the_declaration_reproduces_the_pinned_table(pin: str) -> None:
    """Run one table pin with its table modules replaced by the derived values."""
    original = getattr(table_pins, pin)
    derived = _derived_tables()
    # Every module the pin names is a table module and must be replaced. The
    # helpers assertion rewriting adds are not identifiers and are skipped.
    named_modules = {
        name
        for name in original.__code__.co_names
        if name.isidentifier() and isinstance(original.__globals__.get(name), types.ModuleType)
    }
    assert named_modules <= set(derived), f"{pin} reads table modules with no derivation"
    scope = {**original.__globals__, **derived}
    types.FunctionType(original.__code__, scope, original.__name__)()


def test_the_table_pins_are_found() -> None:
    assert "test_profile_source_entries" in _TABLE_PINS


def test_a_pin_reading_an_unreplaced_module_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    """The harness fails a pin whose table module it does not derive, never runs it."""

    def pin() -> None:
        assert unreplaced.VALUE == 1  # type: ignore[name-defined]  # noqa: F821

    monkeypatch.setattr(table_pins, "test_unreplaced", pin, raising=False)
    monkeypatch.setitem(pin.__globals__, "unreplaced", types.ModuleType("unreplaced"))
    with pytest.raises(AssertionError, match="test_unreplaced reads table modules"):
        test_the_declaration_reproduces_the_pinned_table("test_unreplaced")
