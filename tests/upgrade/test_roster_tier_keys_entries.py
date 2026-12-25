"""The entries that respell the roster's retired tier keys and dissolve its catalog.

The entries' own examples cover the plain cases. These cover every spelling of
each key, what a checked-in example cannot hold (a link, a git repository inside
the tree, Windows line ends) and the previous release's catalog, and hold the
guided entry to naming whatever the automatic one leaves.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import Any

import pytest
import yaml

from osprey.cli.build_profile_merge import resolve_profile_document
from osprey.upgrade.stamp import DEPLOYMENT_ENTRIES
from osprey_facility.ledger import load_entry_function
from tests.upgrade.entry_steps import apply_step, write_file

REPO_ROOT = Path(__file__).resolve().parents[2]
OLD = "persona"  # retired-spelling
OLD_DEFAULT = f"default_{OLD}"
CATALOG = f"{OLD}s"
WT = "modules.web_terminals"

plan = load_entry_function(DEPLOYMENT_ENTRIES / "008-roster-keys-to-tier" / "step.py", "plan")
remaining = load_entry_function(
    DEPLOYMENT_ENTRIES / "022-roster-keys-to-tier-by-hand" / "check.py", "remaining"
)


def _read(root: Path, rel: str) -> str:
    return (root / rel).read_bytes().decode("utf-8")


def _rewritten(root: Path, text: str) -> str:
    write_file(root, "profile.yml", text)
    apply_step(plan, root)
    return _read(root, "profile.yml")


def _catalog(*lines: str) -> str:
    """A profile whose catalog holds *lines*, between two other keys."""
    body = "".join(f"      {line}\n" for line in lines)
    return f"config:\n  {WT}:\n    enabled: true\n    {CATALOG}:\n{body}    shared: [logbook]\n"


NO_CATALOG = f"config:\n  {WT}:\n    enabled: true\n    shared: [logbook]\n"


# ── The renamed keys ────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ({f"{WT}.{OLD_DEFAULT}": "ro"}, {f"{WT}.default_tier": "ro"}),
        (
            {"modules": {"web_terminals": {OLD_DEFAULT: "ro"}}},
            {"modules": {"web_terminals": {"default_tier": "ro"}}},
        ),
        (
            {"modules": {f"web_terminals.{OLD_DEFAULT}": "ro"}},
            {"modules": {"web_terminals.default_tier": "ro"}},
        ),
        (
            {f"{WT}.users": [{"name": "a", OLD: "ro"}]},
            {f"{WT}.users": [{"name": "a", "tier": "ro"}]},
        ),
        (
            {"modules": {"web_terminals": {"users": ["b", {OLD: "ro"}]}}},
            {"modules": {"web_terminals": {"users": ["b", {"tier": "ro"}]}}},
        ),
        (
            {f"{WT}.authorization.roles.op.{OLD}": "rw"},
            {f"{WT}.authorization.roles.op.tier": "rw"},
        ),
        (
            {f"{WT}.authorization.roles": {"op": {OLD: "rw"}}},
            {f"{WT}.authorization.roles": {"op": {"tier": "rw"}}},
        ),
        (
            {f"{WT}.authorization": {f"roles.{OLD}.{OLD}": "rw"}},
            {f"{WT}.authorization": {f"roles.{OLD}.tier": "rw"}},
        ),
        ({f"{WT}.{CATALOG}": {"ro": {"build_profile": f"{CATALOG}/ro.yml"}}}, {}),
        ({f"{WT}.{CATALOG}.ro.build_profile": "tiers/ro.yml"}, {}),
        (
            {"modules": {"web_terminals": {"enabled": True, CATALOG: {"ro": None}}}},
            {"modules": {"web_terminals": {"enabled": True}}},
        ),
        ({f"{WT}.{CATALOG}": None}, {}),
    ],
)
@pytest.mark.parametrize("flow", [False, True])
def test_every_spelling_is_rewritten(
    tmp_path: Path, old: dict[str, Any], new: dict[str, Any], flow: bool
) -> None:
    text = yaml.safe_dump({"name": "x", "config": old}, default_flow_style=flow, sort_keys=False)
    write_file(tmp_path, "profile.yml", text)
    assert len(remaining(tmp_path)) == 1

    assert yaml.safe_load(_rewritten(tmp_path, text)) == {"name": "x", "config": new}
    assert remaining(tmp_path) == []


@pytest.mark.parametrize(
    "document",
    [
        {"name": "x", OLD: "kept"},
        {"config": {OLD: "unrelated", f"web.{OLD}": 1, f"{WT}.landing.{OLD}": 2}},
        {"config": {WT: {"users": "not-a-list", "authorization": {"roles": ["op"]}}}},
        {"config": {f"{WT}.users": ["alice", "bob"]}},
        {"config": {f"{WT}.renders": {"ro": {"kind": "tier"}}}},
    ],
)
def test_the_word_elsewhere_and_wrong_shapes_are_left(
    tmp_path: Path, document: dict[str, Any]
) -> None:
    text = yaml.safe_dump(document)
    assert _rewritten(tmp_path, text) == text
    assert remaining(tmp_path) == []


def test_a_pair_that_agrees_across_spellings_keeps_the_current_key(tmp_path: Path) -> None:
    current = "  modules:\n    web_terminals:\n      default_tier: ro\n"
    text = f"config:\n  # Old.\n  {WT}.{OLD_DEFAULT}: 'ro'\n\n{current}"
    assert _rewritten(tmp_path, text) == f"config:\n\n{current}"


def test_only_the_pair_that_disagrees_stays_and_is_listed(tmp_path: Path) -> None:
    both = f"    users:\n      - {{name: a, {OLD}: ro, tier: rw}}\n"
    text = f"config:\n  {WT}:\n    {OLD_DEFAULT}: ro\n{both}"
    assert _rewritten(tmp_path, text) == f"config:\n  {WT}:\n    default_tier: ro\n{both}"

    (sentence,) = remaining(tmp_path)
    assert sentence.startswith("`profile.yml` line 5 ")
    assert "`a`" in sentence


def test_a_retired_key_first_in_its_list_item_goes_without_the_dash(tmp_path: Path) -> None:
    text = f"config:\n  {WT}.users:\n    - {OLD}: ro\n      tier: ro\n      name: a\n"
    after = f"config:\n  {WT}.users:\n    - tier: ro\n      name: a\n"
    assert _rewritten(tmp_path, text) == after


def test_users_sharing_text_by_alias_are_renamed_once(tmp_path: Path) -> None:
    text = f"config:\n  {WT}.users:\n    - &a {{name: a, {OLD}: ro}}\n    - {{<<: *a, name: b}}\n    - *a\n"
    assert _rewritten(tmp_path, text) == text.replace(OLD, "tier")


@pytest.mark.parametrize(
    ("shared", "body", "named"),
    [
        (f"{OLD}: ro", ".users: [{<<: *s, name: a}]", f"states `users[].{OLD}` for user `a`"),
        (f"{OLD}: ro", ".users: [{name: a, <<: [{x: 1}, *s]}]", "for user `a`: rename"),
        (f"{OLD}: ro, name: b", ".users: [{name: a, <<: *s}]", "for user `a`: rename"),
        (f"{OLD}: ro", ".users: [{<<: *s, name: a, tier: rw}]", "states both"),
        (f"{OLD}: ro", ".authorization.roles.op: {<<: *s}", f"`modules.*.{OLD}`: rename"),
        (f"op: {{{OLD}: ro}}", ".authorization.roles: {<<: *s}", f"`modules.*.{OLD}`: rename"),
        (f"{OLD_DEFAULT}: ro", ": {<<: *s}", f"`{WT}.{OLD_DEFAULT}`: rename"),
        (f"users: [{{name: a, {OLD}: ro}}]", ": {<<: *s}", "for user `a`: rename"),
        (f"{CATALOG}: {{ro: {{image: x}}}}", ": {<<: *s}", f"`{CATALOG}.ro.image`"),
        ("ro: {image: x}", f".{CATALOG}: {{<<: *s}}", f"`{CATALOG}.ro.image`"),
        ("image: x", f".{CATALOG}: {{ro: {{<<: *s}}}}", f"`{CATALOG}.ro.image`"),
    ],
)
def test_a_key_that_a_merge_brings_in_is_left_and_listed_where_it_stands(
    tmp_path: Path, shared: str, body: str, named: str
) -> None:
    write_file(tmp_path, "tiers/ro.yml", "name: RO\n")
    text = f"name: x\nx-shared: &s {{{shared}}}\nconfig:\n  {WT}{body}\n"
    assert _rewritten(tmp_path, text) == text

    (sentence,) = remaining(tmp_path)
    assert sentence.startswith("`profile.yml` line 2 ")
    assert all(part in sentence for part in named.split("*"))


@pytest.mark.parametrize(
    "body",
    [
        f".users: [{{<<: *s, name: a, {OLD}: rw}}]",
        f".users: [&a {{name: a, {OLD}: rw}}, {{<<: *a, name: b, tier: ro}}]",
        f".authorization.roles.op: {{<<: *s, {OLD}: rw}}",
        f": {{<<: *s, {OLD_DEFAULT}: rw}}",
    ],
)
def test_a_merge_never_decides_between_two_values(tmp_path: Path, body: str) -> None:
    text = f"x-shared: &s {{tier: ro, default_tier: ro}}\nconfig:\n  {WT}{body}\n"
    assert _rewritten(tmp_path, text) == text
    assert any("states both" in sentence for sentence in remaining(tmp_path))


def test_a_merged_value_the_user_overrides_is_no_second_value(tmp_path: Path) -> None:
    text = (
        f"x-shared: &s {{tier: ro}}\nconfig:\n  {WT}.users:\n"
        f"    - {{<<: *s, {OLD}: rw, tier: rw}}\n"
    )
    assert _rewritten(tmp_path, text) == text.replace(f"{OLD}: rw, ", "")
    assert remaining(tmp_path) == []


# ── The catalog ─────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("stated", "written"),
    [
        (["ro:", "  image: x:1  # pinned"], "image: x:1  # pinned\n"),
        (["ro: {image: 'x:1'}"], "image: 'x:1'\n"),
        (["ro.image: x:1"], "image: x:1\n"),
        (
            ["ro:", "  # Why.", "  seed_base: |", "    a", "     b"],
            "# Why.\nseed_base: |\n  a\n   b\n",
        ),
        (
            ["ro:", "  extra_mounts:", "  - /a:/a", "  image: y"],
            "extra_mounts:\n- /a:/a\nimage: y\n",
        ),
    ],
)
def test_a_field_moves_under_the_login_files_name(
    tmp_path: Path, stated: list[str], written: str
) -> None:
    write_file(tmp_path, "tiers/ro.yml", "# Head.\nname: RO  # shown\n\n# Config.\nconfig: {}\n")

    assert _rewritten(tmp_path, _catalog(*stated)) == NO_CATALOG
    assert _read(tmp_path, "tiers/ro.yml") == (
        f"# Head.\nname: RO  # shown\n{written}\n# Config.\nconfig: {{}}\n"
    )
    assert remaining(tmp_path) == []


def test_a_field_stated_through_an_alias_moves_as_its_value(tmp_path: Path) -> None:
    write_file(tmp_path, "tiers/ro.yml", "name: RO")
    shared = "x-mounts: &m [/a:/a]\n"
    text = shared + _catalog("ro:", "  extra_mounts: *m")

    assert _rewritten(tmp_path, text) == shared + NO_CATALOG
    assert yaml.safe_load(_read(tmp_path, "tiers/ro.yml")) == {
        "name": "RO",
        "extra_mounts": ["/a:/a"],
    }


def test_a_login_file_is_respelled_and_takes_its_field_in_one_run(tmp_path: Path) -> None:
    write_file(tmp_path, "tiers/ro.yml", f"name: RO\r\nconfig:\r\n  {WT}.{OLD_DEFAULT}: ro\r\n")

    _rewritten(tmp_path, _catalog("ro:", "  image: x"))

    assert _read(tmp_path, "tiers/ro.yml") == (
        f"name: RO\r\nimage: x\r\nconfig:\r\n  {WT}.default_tier: ro\r\n"
    )


def test_a_field_the_login_file_already_states_alike_goes(tmp_path: Path) -> None:
    login = "name: RO\nimage: x\n"
    write_file(tmp_path, "tiers/ro.yml", login)
    assert _rewritten(tmp_path, _catalog("ro: {image: x}")) == NO_CATALOG
    assert _read(tmp_path, "tiers/ro.yml") == login


@pytest.mark.parametrize("login", [None, "link", "nested", "name: RO\nimage: y\n", "name: [\n", ""])
def test_a_field_stays_in_the_catalog_when_the_login_file_cannot_take_it(
    tmp_path: Path, login: str | None
) -> None:
    root = tmp_path / "repo"
    if login == "link":
        (root / "tiers").mkdir(parents=True)
        os.symlink(write_file(tmp_path, "outside.yml", "name: RO\n"), root / "tiers" / "ro.yml")
    elif login == "nested":
        write_file(root, "tiers/ro.yml", "name: RO\n")
        (root / "tiers" / ".git").mkdir()
    elif login is not None:
        write_file(root, "tiers/ro.yml", login)
    text = _catalog("ro:", "  image: x")

    assert _rewritten(root, text) == text
    (sentence,) = remaining(root)
    assert "ro.image" in sentence


def test_catalog_entries_sharing_text_by_alias_are_left(tmp_path: Path) -> None:
    write_file(tmp_path, "tiers/ro.yml", "name: RO\n")
    text = _catalog("ro: &r {image: x}", "rw: *r")
    assert _rewritten(tmp_path, text) == text
    assert len(remaining(tmp_path)) == 2


def test_a_catalog_entry_merged_into_another_one_is_left(tmp_path: Path) -> None:
    write_file(tmp_path, "tiers/ro.yml", "name: RO\n")
    text = _catalog("ro: &r {image: x}", "rw: {<<: *r}")
    assert _rewritten(tmp_path, text) == text
    assert len(remaining(tmp_path)) == 2


# ── Which documents ─────────────────────────────────────────────────────────


def test_what_the_step_may_not_write_is_left_and_listed(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    work = f"config:\n  {WT}.{OLD_DEFAULT}: ro\n"
    write_file(root, "profile.yml", "extends: vendor/base.yml\n")
    write_file(root, "vendor/base.yml", work)
    (root / "vendor" / ".git").mkdir()
    write_file(root, "tiers/broken.yml", work + "x: [\n")
    write_file(root, "tiers/prose.yml", f"about: [the {OLD}  # {OLD}: x\n")
    (root / "tiers" / "binary.yml").write_bytes(b"\xff\xfe\x00")
    os.symlink(write_file(tmp_path, "outside.yml", work), root / "tiers" / "linked.yml")
    write_file(root, ".osprey/preset-base/presets/demo.yml", work)

    assert plan(root) == {}
    assert [sentence.split("`")[1] for sentence in remaining(root)] == [
        "tiers/broken.yml",
        "tiers/linked.yml",
        "vendor/base.yml",
    ]


RETIRED_BASE = f"config:\n  {WT}:\n    {OLD_DEFAULT}: ro\n    users: [{{name: a, {OLD}: ro}}]\n"
CURRENT_BASE = f"config:\n  {WT}:\n    default_tier: ro\n    users: [{{name: a, tier: ro}}]\n"


@pytest.mark.parametrize(
    "extends",
    [
        "extends: shared/night.yml\n",
        "# Base.\r\n'extends': 'shared/night.yml'  # why\r\n",
        "{extends: shared/night.yml}\n",
        "extends: &b shared/night.yml\nx: *b\n",
        "x: &s {extends: shared/night.yml}\n<<: *s\n",
        "extends: [shared/night.yml]\n",
        "extends: shared/night.yml\nwhen: 2026-99-99\n",
        "extends: shared/night.yml\nx: !site y\n",
        "extends: shared/night.yml  # why\nx: [\n",
        "extends: ../shared/night.yml\n",
    ],
)
@pytest.mark.parametrize("suffix", [".yml", ".yaml"])
def test_a_base_only_a_variant_names_is_rewritten(
    tmp_path: Path, extends: str, suffix: str
) -> None:
    write_file(tmp_path, "profile.yml", "name: x\n")
    write_file(tmp_path, f"profiles/night{suffix}", extends)
    write_file(tmp_path, "shared/night.yml", "extends: deep/base.yml\n" + RETIRED_BASE)
    write_file(tmp_path, "shared/deep/base.yml", RETIRED_BASE)
    assert len(remaining(tmp_path)) == 4

    apply_step(plan, tmp_path)

    assert _read(tmp_path, f"profiles/night{suffix}") == extends
    assert _read(tmp_path, "shared/night.yml") == "extends: deep/base.yml\n" + CURRENT_BASE
    assert _read(tmp_path, "shared/deep/base.yml") == CURRENT_BASE
    assert remaining(tmp_path) == []


def test_the_build_reads_the_variants_base_the_step_rewrote(tmp_path: Path) -> None:
    profile = write_file(tmp_path, "profile.yml", "name: x\n")
    night = {"extends": "shared/night.yml"}
    write_file(tmp_path, "profiles/night.yml", yaml.safe_dump(night))
    write_file(tmp_path, "shared/night.yml", RETIRED_BASE)
    apply_step(plan, tmp_path)

    resolved = resolve_profile_document({"name": "x"}, profile, root_overlays=[night]).raw

    assert resolved["config"][WT]["default_tier"] == "ro"


def test_a_variants_base_in_another_repository_is_left_and_listed(tmp_path: Path) -> None:
    write_file(tmp_path, "profile.yml", "name: x\n")
    write_file(tmp_path, "profiles/night.yml", "extends: vendor/night.yml\n")
    write_file(tmp_path, "vendor/night.yml", RETIRED_BASE)
    (tmp_path / "vendor" / ".git").mkdir()

    assert plan(tmp_path) == {}
    assert [sentence.split(" states")[0] for sentence in remaining(tmp_path)] == [
        "`vendor/night.yml` line 3",
        "`vendor/night.yml` line 4",
    ]


@pytest.mark.parametrize("linked_root", [False, True])
def test_a_base_reached_through_a_link_names_its_own_base_from_where_it_lies(
    tmp_path: Path, linked_root: bool
) -> None:
    root = tmp_path / "repo"
    write_file(root, "profile.yml", "name: x\n")
    write_file(root, "profiles/night.yml", "extends: shared/night.yml\n")
    write_file(root, "real/night.yml", "extends: base.yml\n" + RETIRED_BASE)
    write_file(root, "real/base.yml", RETIRED_BASE)
    (root / "shared").mkdir()
    os.symlink("../real/night.yml", root / "shared" / "night.yml")
    if linked_root:
        os.symlink(root, tmp_path / "link")
        root = tmp_path / "link"

    apply_step(plan, root)

    assert (root / "shared" / "night.yml").is_symlink()
    assert _read(root, "real/night.yml") == "extends: base.yml\n" + CURRENT_BASE
    assert _read(root, "real/base.yml") == CURRENT_BASE
    assert remaining(root) == []


def test_bases_outside_the_repository_are_listed_by_the_link_to_them(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    write_file(root, "profile.yml", "name: x\n")
    write_file(root, "profiles/night.yml", "extends: shared/night.yml\n")
    write_file(tmp_path, "outside/night.yml", "extends: base.yml\n" + RETIRED_BASE)
    write_file(tmp_path, "outside/base.yml", RETIRED_BASE)
    os.symlink(tmp_path / "outside", root / "shared")

    assert plan(root) == {}
    assert {sentence.split("`")[1] for sentence in remaining(root)} == {
        "shared/night.yml",
        "shared/base.yml",
    }


def test_bases_that_name_each_other_or_nothing_end_the_walk(tmp_path: Path) -> None:
    write_file(tmp_path, "profile.yml", "extends:\n")
    write_file(tmp_path, "profiles/night.yml", "extends: shared/a.yml\n")
    write_file(tmp_path, "shared/a.yml", "extends: b.yml\n" + RETIRED_BASE)
    write_file(tmp_path, "shared/b.yml", "extends: a.yml\n")
    write_file(tmp_path, "profiles/lab.yml", "extends: control-assistant\n")
    assert list(plan(tmp_path)) == ["shared/a.yml"]
    assert len(remaining(tmp_path)) == 2


def test_windows_line_ends_and_a_missing_last_newline_are_kept(tmp_path: Path) -> None:
    text = _catalog("ro:", "  project: x").replace("\n", "\r\n") + "name: Demo  # é"
    assert _rewritten(tmp_path, text) == NO_CATALOG.replace("\n", "\r\n") + "name: Demo  # é"


def test_the_catalog_the_previous_release_wrote_keeps_only_its_landing_groups(
    tmp_path: Path,
) -> None:
    source = REPO_ROOT / "tests" / "fixtures" / "previous_release_repo" / CATALOG
    shutil.copytree(source, tmp_path / "tiers")
    text = _catalog(
        f"# `osprey build` builds one of these per file in {CATALOG}/, into build/.",
        "readonly:",
        f"  build_profile: {CATALOG}/readonly.yml",
        "logbook:",
        f"  build_profile: {CATALOG}/logbook.yml",
        "  # Puts these users under their own landing-page heading.",
        "  landing_group: Standalone deployments",
    )

    after = yaml.safe_load(_rewritten(tmp_path, text))["config"][WT][CATALOG]

    assert after == {"logbook": {"landing_group": "Standalone deployments"}}
    # The login files themselves state keys the build refuses; the catalog leaves one line.
    left = remaining(tmp_path)
    (sentence,) = [line for line in left if not line.startswith("`tiers/")]
    assert f"`{CATALOG}.logbook.landing_group`" in sentence
