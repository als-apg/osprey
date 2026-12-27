"""The entries that state both endings of a server's heartbeat and uptime channels.

What a deployment looks up is asked of the build's own merge and render and of
today's reader; what it looked up in 2026.11.1 is that release's rule, kept
here. After the step the two are equal wherever one block states the setting, and
the guided entry then lists nothing. What several files state together is listed
until both roles are stated.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

from osprey.cli.build_profile_merge import resolve_profile_document
from osprey.cli.variant_selection import known_variants
from osprey.services.channel_directory.health_suffixes import health_suffixes
from osprey.upgrade.stamp import DEPLOYMENT_ENTRIES
from osprey.utils.config_writer import config_update_fields
from osprey_facility.ledger import load_entry_function, load_ledger, verify_examples
from tests.upgrade.entry_steps import apply_step, git_repository, write_file, write_files

STEP = DEPLOYMENT_ENTRIES / "048-server-health-suffixes"
BY_HAND = DEPLOYMENT_ENTRIES / "049-server-health-suffixes-by-hand"
KEY = "channel_directory.display.server_health_suffixes"
DEFAULTS = {"heartbeat": "HEARTBEAT", "uptime": "UPTIME"}

plan = load_entry_function(STEP / "step.py", "plan")
remaining = load_entry_function(BY_HAND / "check.py", "remaining")


def _looked_up_in_2026_11(display: Any) -> dict[str, str]:
    """The endings 2026.11.1 looks up for the block *display*."""
    value = display.get("server_health_suffixes") if isinstance(display, dict) else None
    listed = {
        role: ending
        for role, ending in (value.items() if isinstance(value, dict) else ())
        if role in ("heartbeat", "uptime", "engineer") and isinstance(ending, str) and ending
    }
    return listed or DEFAULTS


def _display(root: Path, variant: str | None) -> Any:
    """The ``channel_directory.display`` the build of *root* under *variant* renders."""
    profile = root / "profile.yml"
    overlays = [root / "profiles" / f"{variant}.yml"] if variant else []
    resolved = resolve_profile_document(
        yaml.safe_load(profile.read_text(encoding="utf-8")),
        profile,
        warn=False,
        root_overlays=[yaml.safe_load(path.read_text(encoding="utf-8")) for path in overlays],
    )
    rendered = root.parent / f"{root.name}-config.yml"
    rendered.write_text("project_name: x\n", encoding="utf-8")
    config_update_fields(rendered, resolved.raw.get("config") or {})
    section = yaml.safe_load(rendered.read_text(encoding="utf-8")).get("channel_directory")
    return section.get("display") if isinstance(section, dict) else None


def _builds(root: Path) -> list[str | None]:
    return [None, *known_variants(root)]


def _before(root: Path) -> dict[str | None, dict[str, str]]:
    return {build: _looked_up_in_2026_11(_display(root, build)) for build in _builds(root)}


def _now(root: Path) -> dict[str | None, dict[str, str]]:
    return {build: health_suffixes(_display(root, build)) for build in _builds(root)}


def _nested(endings: Any) -> dict[str, Any]:
    return {"channel_directory": {"display": {"server_health_suffixes": endings}}}


def _leaves(endings: dict[str, Any]) -> dict[str, Any]:
    return {f"{KEY}.{role}": ending for role, ending in endings.items()}


def _profile(config: dict[str, Any], base: str | None = None) -> str:
    document: dict[str, Any] = {"name": "x", **({"extends": base} if base else {})}
    return yaml.safe_dump({**document, "config": config}, sort_keys=False)


@pytest.fixture
def root(tmp_path: Path) -> Path:
    path = tmp_path / "repo"
    path.mkdir()
    return path


def test_the_examples_of_both_entries_hold() -> None:
    entries, problems = load_ledger(DEPLOYMENT_ENTRIES, "deployment")
    assert problems == []
    found = {entry.path: entry for entry in entries}
    assert (found[STEP].format, found[STEP].kind) == (48, "automatic")
    assert (found[BY_HAND].format, found[BY_HAND].kind) == (49, "guided")
    assert verify_examples(found[STEP]) == []
    assert verify_examples(found[BY_HAND]) == []


# --- one block ---------------------------------------------------------------

#: What a block states, and what the step makes of it; the rest means what it did.
CHANGED: list[tuple[dict[str, Any], dict[str, Any]]] = [
    ({"heartbeat": ":HB"}, {"heartbeat": ":HB", "uptime": None}),
    ({"uptime": ":UP"}, {"uptime": ":UP", "heartbeat": None}),
    ({"engineer": ":E"}, {"engineer": ":E", "heartbeat": None, "uptime": None}),
    ({"heartbeat": ":HB", "uptime": ""}, {"heartbeat": ":HB", "uptime": None}),
    ({"heartbeat": ":HB", "uptime": 5}, {"heartbeat": ":HB", "uptime": None}),
    ({"heartbeat": 5, "uptime": ":UP"}, {"heartbeat": None, "uptime": ":UP"}),
    (
        {"heartbeat": ":HB", "engineer": None},
        {"heartbeat": ":HB", "engineer": None, "uptime": None},
    ),
    ({"heartbeat": None}, DEFAULTS),
    ({"uptime": None}, DEFAULTS),
    ({"heartbeat": None, "uptime": None}, DEFAULTS),
    ({"heartbeat": None, "uptime": ""}, DEFAULTS),
    ({"heartbeat": None, "uptime": 5}, DEFAULTS),
    ({"heartbeat": None, "engineer": None}, {**DEFAULTS, "engineer": None}),
]
UNCHANGED: list[Any] = [
    None,
    {},
    "HB",
    5,
    {"other": ":X"},
    {"heartbeat": ""},
    {"heartbeat": 5, "uptime": ""},
    {"engineer": None},
    {"heartbeat": None, "uptime": ":UP"},
    {"heartbeat": ":HB", "uptime": None},
    {"heartbeat": ":HB", "uptime": ":UP"},
    {"heartbeat": ":HB", "uptime": ":UP", "engineer": ":E"},
]
BASES = pytest.mark.parametrize("base", [None, "demo", "control-assistant", "hello-world"])


@BASES
@pytest.mark.parametrize(
    "spelled", [lambda e: {KEY: e}, _nested, _leaves], ids=["dotted", "nested", "leaves"]
)
@pytest.mark.parametrize(("endings", "wanted"), CHANGED, ids=str)
def test_one_block_keeps_its_meaning(
    root: Path, endings: dict[str, Any], wanted: dict[str, Any], spelled: Any, base: str | None
) -> None:
    write_file(root, "profile.yml", _profile(spelled(endings), base))
    before = _before(root)
    assert _now(root) != before
    assert apply_step(plan, root) == ["profile.yml"]
    document = yaml.safe_load((root / "profile.yml").read_text(encoding="utf-8"))
    assert document["config"] == spelled(wanted)
    assert _now(root) == before
    assert remaining(root) == []


@BASES
@pytest.mark.parametrize("spelled", [lambda e: {KEY: e}, _nested], ids=["dotted", "nested"])
@pytest.mark.parametrize("endings", UNCHANGED, ids=str)
def test_a_block_that_means_what_it_did_is_left(
    root: Path, endings: Any, spelled: Any, base: str | None
) -> None:
    write_file(root, "profile.yml", _profile(spelled(endings), base))
    assert _now(root) == _before(root)
    assert plan(root) == {}
    assert remaining(root) == []


@pytest.mark.parametrize(
    ("before", "after"),
    [
        ('{heartbeat: ":HB"}', '{heartbeat: ":HB", uptime: null}'),
        ('{"heartbeat":":HB","uptime":""}', '{"heartbeat":":HB","uptime":null}'),
        ("{heartbeat}", "{heartbeat: HEARTBEAT, uptime: UPTIME}"),
        ("{heartbeat, uptime}", "{heartbeat: HEARTBEAT, uptime: UPTIME}"),
        ("{heartbeat:, uptime:}", "{heartbeat: HEARTBEAT, uptime: UPTIME}"),
        (
            '{\n    uptime: ":UP",  # seconds\n  }',
            '{\n    uptime: ":UP", heartbeat: null,  # seconds\n  }',
        ),
        ("\n    heartbeat:\n", "\n    heartbeat: HEARTBEAT\n    uptime: UPTIME\n"),
        (
            "\n    # beats\n    heartbeat: ':HB'  # every second\n    uptime: ~  # none\n",
            None,
        ),
        (
            "\n    # beats\n    heartbeat: ':HB'  # every second\n\n  other: 1\n",
            "\n    # beats\n    heartbeat: ':HB'  # every second\n    uptime: null\n\n  other: 1\n",
        ),
        ("\n    heartbeat: ':HB'", "\n    heartbeat: ':HB'\n    uptime: null"),
        ("\r\n    heartbeat: ':HB'\r\n", "\r\n    heartbeat: ':HB'\r\n    uptime: null\r\n"),
        ("\n    uptime: |-\n      :UP\n", "\n    uptime: |-\n      :UP\n    heartbeat: null\n"),
        ("&own {heartbeat: ':HB'}\n", "&own {heartbeat: ':HB', uptime: null}\n"),
    ],
)
def test_every_other_byte_stays(root: Path, before: str, after: str | None) -> None:
    head = f"\ufeffname: Zürich\nconfig:\n  {KEY}: "
    write_file(root, "profile.yml", head + before)
    meant = _before(root)
    apply_step(plan, root)
    assert (root / "profile.yml").read_bytes().decode("utf-8") == head + (after or before)
    assert _now(root) == meant
    assert remaining(root) == []


def test_a_block_in_a_base_or_an_overlay_is_edited_where_it_stands(root: Path) -> None:
    write_files(
        root,
        {
            "profile.yml": "name: x\nextends: shared/base.yml\n",
            "shared/base.yml": f"extends: demo\nconfig:\n  {KEY}: {{uptime: ':UP'}}\n",
            "profiles/night.yml": "config:\n  channel_directory.display.filter_cap: 5\n",
            "profiles/other.yml": "extends: shared/other.yml\n",
            "shared/other.yml": "name: y\n",
        },
    )
    before = _before(root)
    assert before["night"] == {"uptime": ":UP"} and before["other"] == DEFAULTS
    assert apply_step(plan, root) == ["shared/base.yml"]
    assert _now(root) == before
    assert remaining(root) == []


def test_a_link_to_a_file_of_this_repository_needs_nothing(root: Path) -> None:
    write_file(root, "profile.yml", "name: x\n")
    write_file(root, "shared/night.yml", f"config:\n  {KEY}: {{heartbeat: ':HB'}}\n")
    (root / "profiles").mkdir()
    for name in ("night.yml", "day.yml"):
        (root / "profiles" / name).symlink_to("../shared/night.yml")
    before = _before(root)
    assert apply_step(plan, root) == ["shared/night.yml"]
    assert _now(root) == before
    assert remaining(root) == []


def test_a_file_no_build_reads_is_left(root: Path) -> None:
    text = f"config:\n  {KEY}: {{heartbeat: ':HB'}}\n"
    write_files(root, {"profile.yml": "name: x\n", "tiers/ro.yml": text, "old/profile.yml": text})
    assert plan(root) == {}
    assert remaining(root) == []


def test_a_spelling_no_build_reads_is_left(root: Path) -> None:
    config = {"channel_directory": {"display.server_health_suffixes": {"heartbeat": ":HB"}}}
    write_file(root, "profile.yml", _profile(config))
    assert _now(root) == _before(root) == {None: DEFAULTS}
    assert plan(root) == {}
    assert remaining(root) == []


# --- several blocks ----------------------------------------------------------


def _needs(place: str, words: str, builds: str) -> str:
    file, line = place.split(":")
    return (
        f"`{file}` line {line} sets `{KEY}`, which needs {words} there: without it, the build "
        f"of {builds} looks up other channels than before."
    )


def test_an_overlay_with_an_empty_ending_is_listed_until_both_are_stated(root: Path) -> None:
    profile, night = f"config:\n  {KEY}:\n    heartbeat: ':HB'\n", f"config:\n  {KEY}:\n"
    write_files(
        root,
        {"profile.yml": profile, "profiles/night.yml": f"{night}    uptime: ''\n"},
    )
    before = _before(root)
    assert plan(root) == {}
    assert remaining(root) == [
        _needs("profile.yml:2", "`uptime: null`", "`profile.yml` alone"),
        _needs("profiles/night.yml:2", "`uptime: null`", "`profiles/night.yml`"),
    ]
    write_file(root, "profile.yml", f"{profile}    uptime: null\n")
    assert remaining(root) == [
        _needs("profiles/night.yml:2", "`uptime: null`", "`profiles/night.yml`")
    ]
    write_file(root, "profiles/night.yml", f"{night}    uptime: null\n")
    assert remaining(root) == []
    assert _now(root) == before


def test_an_overlay_that_inherits_the_other_ending_is_not_changed(root: Path) -> None:
    write_files(
        root,
        {
            "profile.yml": f"config:\n  {KEY}: {{heartbeat: ':HB', uptime: ':UP'}}\n",
            "profiles/night.yml": f"config:\n  {KEY}: {{heartbeat: ':X'}}\n",
        },
    )
    assert _now(root) == _before(root)
    assert plan(root) == {}
    assert remaining(root) == []


def test_builds_that_need_the_same_line_share_a_sentence(root: Path) -> None:
    write_files(
        root,
        {
            "profile.yml": "extends: base.yml\n",
            "base.yml": f"config:\n  {KEY}.heartbeat: ':HB'\n",
            "profiles/a.yml": "name: a\n",
            "profiles/b.yml": f"config:\n  {KEY}.uptime: ':UP'\n",
        },
    )
    assert plan(root) == {}
    assert remaining(root) == [
        _needs("base.yml:2", "`uptime: null`", "`profile.yml` alone and `profiles/a.yml`")
    ]


def test_null_without_an_ending_over_files_gets_the_default_endings(root: Path) -> None:
    write_files(
        root,
        {
            "profile.yml": f"config:\n  {KEY}: {{uptime: ''}}\n",
            "profiles/night.yml": f"config:\n  {KEY}: {{heartbeat: null}}\n",
        },
    )
    before = _before(root)
    assert remaining(root) == [
        _needs(
            "profiles/night.yml:2",
            "`heartbeat: HEARTBEAT` and `uptime: UPTIME`",
            "`profiles/night.yml`",
        )
    ]
    write_file(
        root, "profiles/night.yml", f"config:\n  {KEY}: {{heartbeat: HEARTBEAT, uptime: UPTIME}}\n"
    )
    assert remaining(root) == []
    assert _now(root) == before


def test_two_nulls_over_files_are_the_accepted_remainder(root: Path) -> None:
    """They used to mean the default endings, and now cannot be told from "neither"."""
    write_files(
        root,
        {
            "profile.yml": f"config:\n  {KEY}: {{uptime: null}}\n",
            "profiles/night.yml": f"config:\n  {KEY}: {{heartbeat: null, uptime: null}}\n",
        },
    )
    assert _before(root)["night"] == DEFAULTS
    assert _now(root)["night"] == {}
    assert plan(root) == {}
    assert [line for line in remaining(root) if "profiles/night.yml" in line] == []
    entries, _problems = load_ledger(DEPLOYMENT_ENTRIES, "deployment")
    [note] = [entry.note for entry in entries if entry.path == STEP]
    assert "several files or a shared block set both to `null`" in " ".join(note.split())


@BASES
def test_two_spellings_are_judged_as_the_build_writes_them(root: Path, base: str | None) -> None:
    nested = yaml.safe_dump({"config": _nested({"uptime": ":UP"})})
    dotted = {KEY: {"heartbeat": ":HB", "uptime": None}}
    write_files(root, {"profile.yml": _profile(dotted, base), "profiles/night.yml": nested})
    assert plan(root) == {}
    before, now = _before(root), _now(root)
    assert (before == now) == (base in ("demo", "control-assistant"))
    assert bool(remaining(root)) == (before != now)


# --- what cannot be edited ---------------------------------------------------


def test_a_block_another_shares_is_left_and_listed(root: Path) -> None:
    text = f"x-endings: &e {{heartbeat: ':HB'}}\nconfig:\n  {KEY}: *e\n"
    write_file(root, "profile.yml", text)
    assert plan(root) == {}
    assert remaining(root) == [_needs("profile.yml:3", "`uptime: null`", "`profile.yml` alone")]
    text = f"config:\n  {KEY}: &e {{heartbeat: ':HB'}}\nx-endings: *e\n"
    write_file(root, "profile.yml", text)
    assert plan(root) == {}
    assert len(remaining(root)) == 1


def test_a_merged_block_is_left_and_listed(root: Path) -> None:
    text = f"x: &e\n  {KEY}: {{heartbeat: ':HB'}}\nconfig:\n  <<: *e\n"
    write_file(root, "profile.yml", text)
    assert plan(root) == {}
    assert remaining(root) == [_needs("profile.yml:2", "`uptime: null`", "`profile.yml` alone")]


@pytest.mark.parametrize("nested", [True, False], ids=["nested-repository", "outside"])
def test_a_file_of_another_repository_is_left_and_listed(root: Path, nested: bool) -> None:
    site = root / "site" if nested else root.parent / "site"
    git_repository(site)
    base = "site/base.yml" if nested else "../site/base.yml"
    write_file(site, "base.yml", f"config:\n  {KEY}: {{heartbeat: ':HB'}}\n")
    write_file(root, "profile.yml", f"extends: {base}\n")
    assert plan(root) == {}
    assert remaining(root) == [_needs(f"{base}:2", "`uptime: null`", "`profile.yml` alone")]


@pytest.mark.parametrize("base", ["gone.yml", "profile.yml", "[a, b]"])
@pytest.mark.parametrize("stated", ["heartbeat: ':HB'", "engineer: 5"])
def test_a_build_without_its_base_is_judged_by_what_it_states(
    root: Path, base: str, stated: str
) -> None:
    text = f"extends: {base}\nconfig:\n  {KEY}:\n    {stated}\n"
    write_file(root, "profile.yml", text)
    assert plan(root) == {}
    [line] = remaining(root)
    assert line.startswith(f"`profile.yml` line 3 sets `{KEY}`, which leaves ")
    assert "`profile.yml` extends a base that " in line
    both = f"{text}    uptime: null\n".replace("engineer: 5", "heartbeat: ':HB'")
    write_file(root, "profile.yml", both)
    assert remaining(root) == []
    write_file(root, "profile.yml", f"extends: {base}\n")
    assert remaining(root) == []


@pytest.mark.parametrize("fault", [b"x: [\n", "x: Zürich\n".encode("latin-1"), b"x: 2026-13-45\n"])
@pytest.mark.parametrize("holds", [True, False])
def test_an_unreadable_overlay_stops_the_step_only_when_it_names_the_key(
    root: Path, fault: bytes, holds: bool
) -> None:
    write_file(root, "profile.yml", f"config:\n  {KEY}: {{heartbeat: ':HB'}}\n")
    said = f"config:\n  {KEY}: {{uptime: ':UP'}}\n" if holds else f"# {KEY}\n"
    write_file(root, "profiles/night.yml", said)
    path = root / "profiles/night.yml"
    path.write_bytes(path.read_bytes() + fault)
    if not holds:
        assert apply_step(plan, root) == ["profile.yml"]
        assert remaining(root) == []
        return
    assert plan(root) == {}
    named = [line for line in remaining(root) if line.startswith("`profiles/night.yml`")]
    assert len(named) == 1
    assert named[0].startswith("`profiles/night.yml` line 2 names `server_health_suffixes`, and")
    assert named[0].endswith("repair the file first.")


@pytest.mark.parametrize(
    ("text", "said"),
    [
        (
            f"config:\n  {KEY}: [{{heartbeat: ':HB'}}]\n",
            f"line 2 sets `{KEY}` to a list: write it as a block.",
        ),
        (
            "config:\n  channel_directory:\n    display: [{server_health_suffixes: {uptime: U}}]\n",
            "line 3 sets `display` to a list: write it as a block.",
        ),
        (
            f"config:\n  {KEY}: {{heartbeat: [':HB']}}\n",
            f"line 2 sets the `heartbeat` of `{KEY}` to a list: write the ending as text, "
            "or `null`.",
        ),
        (
            f"config:\n  {KEY}: {{heartbeat: ':HB', uptime: []}}\n",
            f"line 2 sets the `uptime` of `{KEY}` to a list: write the ending as text, or `null`.",
        ),
        (
            f"config:\n  {KEY}: {{heartbeat: ':HB', uptime: {{}}}}\n",
            f"line 2 sets the `uptime` of `{KEY}` to a block: write the ending as text, or `null`.",
        ),
        (
            f"config:\n  {KEY}.uptime: {{ending: ':UP'}}\n",
            f"line 2 sets the `uptime` of `{KEY}` to a block: write the ending as text, or `null`.",
        ),
    ],
)
def test_a_value_of_the_wrong_shape_is_left_and_named(root: Path, text: str, said: str) -> None:
    write_file(root, "profile.yml", text)
    assert plan(root) == {}
    assert remaining(root) == [f"`profile.yml` {said}"]


def test_a_list_that_has_nothing_to_do_with_the_key_is_not_named(root: Path) -> None:
    write_file(root, "profile.yml", "config:\n  channel_directory.display: [a]\n")
    assert plan(root) == {}
    assert remaining(root) == []


def test_a_repository_without_a_profile_has_no_work(root: Path) -> None:
    assert plan(root) == {}
    assert remaining(root) == []
