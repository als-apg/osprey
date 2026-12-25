"""The entries that take ``response_delay_ms`` from where the simulator does not run in process.

The build says which deployments refuse the key, so the tests ask it: after the
step no build refuses a key the step could judge, and no build that reads the
key in process has lost it. What the step leaves and a build refuses, the guided
entry names, and each remedy of its guide is one the build accepts.
"""

from __future__ import annotations

import itertools
from pathlib import Path
from typing import Any

import pytest
import yaml

from osprey.cli.build_profile_deploy import limits_block_errors
from osprey.cli.build_profile_load import _apply_connector_shorthand
from osprey.cli.build_profile_merge import resolve_profile_document
from osprey.cli.variant_selection import known_variants
from osprey.upgrade.stamp import DEPLOYMENT_ENTRIES
from osprey_facility.ledger import load_entry_function, load_ledger, verify_examples
from tests.upgrade.entry_steps import apply_step, git_repository, write_file, write_files

STEP = DEPLOYMENT_ENTRIES / "040-response-delay"
BY_HAND = DEPLOYMENT_ENTRIES / "041-response-delay-by-hand"

VA = "control_system.connector.virtual_accelerator"
STANDIN = "control_system.connector.standin"
DELAY = f"{VA}.response_delay_ms"
TYPE = "  control_system.type: virtual_accelerator\n"
IN_PROCESS = f"  {VA}.serving: in_process\n"
CONTAINER = f"  {VA}.serving: container\n"
KEY = f"  {DELAY}: 25\n"

plan = load_entry_function(STEP / "step.py", "plan")
remaining = load_entry_function(BY_HAND / "check.py", "remaining")


def _errors(root: Path, variant: str | None = None) -> list[str]:
    """What the build of *root* under *variant* says against its ``control_system`` keys."""
    profile = root / "profile.yml"
    overlays = [root / "profiles" / f"{variant}.yml"] if variant else []
    resolved = resolve_profile_document(
        yaml.safe_load(profile.read_text(encoding="utf-8")),
        profile,
        warn=False,
        root_overlays=[yaml.safe_load(path.read_text(encoding="utf-8")) for path in overlays],
    )
    config = _apply_connector_shorthand(resolved.raw).get("config", {})
    return limits_block_errors(config)


def _refused(root: Path, variant: str | None = None) -> list[str]:
    """What the build of *root* under *variant* says against ``response_delay_ms``."""
    return [
        error
        for error in _errors(root, variant)
        if "response_delay_ms" in error and "in process only" in error
    ]


def _refusing(root: Path) -> list[str | None]:
    """Each build of *root* that refuses the key: a variant, or ``None`` for the profile alone."""
    return [variant for variant in (None, *known_variants(root)) if _refused(root, variant)]


def test_the_step_examples_hold() -> None:
    entries, problems = load_ledger(DEPLOYMENT_ENTRIES, "deployment")
    assert problems == []
    (entry,) = [entry for entry in entries if entry.path == STEP]
    assert (entry.format, entry.kind) == (40, "automatic")
    assert verify_examples(entry) == []


@pytest.mark.parametrize("case", ["container-preset", "bases-and-overlays"])
def test_the_build_refuses_an_example_before_the_step_and_not_after(case: str) -> None:
    assert _refusing(STEP / "example" / case / "before")
    assert _refusing(STEP / "example" / case / "after") == []


# --- one build ---------------------------------------------------------------


@pytest.mark.parametrize("preset", ["demo", "control-assistant", "control_assistant"])
def test_the_key_goes_over_a_preset_that_runs_the_container(tmp_path: Path, preset: str) -> None:
    write_file(tmp_path, "profile.yml", f"extends: {preset}\nconfig:\n{KEY}")
    assert _refusing(tmp_path) == [None]
    assert apply_step(plan, tmp_path) == ["profile.yml"]
    assert _refusing(tmp_path) == []


@pytest.mark.parametrize("preset", ["hello-world", "hello_world"])
def test_the_key_stays_over_a_preset_that_runs_in_process(tmp_path: Path, preset: str) -> None:
    write_file(tmp_path, "profile.yml", f"extends: {preset}\nconfig:\n{KEY}")
    assert plan(tmp_path) == {}
    assert _refusing(tmp_path) == []


@pytest.mark.parametrize(
    "venue",
    [
        {},
        {"control_system.type": "virtual_accelerator"},
        {"control_system.type": None},
        {"control_system": {"type": "epics"}},
        {"control_system.type": "virtual_accelerator", f"{VA}.serving": "container"},
        {"control_system.type": "virtual_accelerator", f"{VA}.serving": "in_process"},
        {
            "control_system.type": "virtual_accelerator",
            f"{VA}.serving": "container",
            "control_system.connector": {"virtual_accelerator": {"serving": "in_process"}},
        },
        {f"{VA}.serving": "container"},
    ],
)
@pytest.mark.parametrize(
    "delay",
    [
        {DELAY: 25},
        {VA: {"response_delay_ms": 25, "timeout_s": 5.0}},
        {"control_system.connector": {"virtual_accelerator.response_delay_ms": 25}},
        {DELAY: None},
    ],
    ids=["dotted", "mapping", "mixed", "null"],
)
def test_the_step_deletes_what_the_build_refuses_and_nothing_else(
    tmp_path: Path, venue: dict[str, Any], delay: dict[str, Any]
) -> None:
    write_file(tmp_path, "profile.yml", yaml.safe_dump({"config": {**venue, **delay}}))
    refused = _refused(tmp_path)
    assert bool(plan(tmp_path)) == bool(refused)
    apply_step(plan, tmp_path)
    assert _refused(tmp_path) == []


def test_the_type_written_short_counts(tmp_path: Path) -> None:
    write_file(tmp_path, "profile.yml", f"connector: virtual_accelerator\nconfig:\n{KEY}")
    assert _refusing(tmp_path) == [None]
    assert apply_step(plan, tmp_path) == ["profile.yml"]


@pytest.mark.parametrize(
    "block",
    [
        f"  {STANDIN}.response_delay_ms: 25\n",
        f"  {STANDIN}:\n    response_delay_ms: 25\n",
        "  control_system: {connector: {standin: {response_delay_ms: 25}}}\n",
    ],
    ids=["dotted", "mapping", "flow"],
)
def test_the_key_under_the_stand_in_always_goes(tmp_path: Path, block: str) -> None:
    text = f"extends: hello-world\nconfig:\n{KEY}{block}"
    path = write_file(tmp_path, "profile.yml", text)
    assert apply_step(plan, tmp_path) == ["profile.yml"]
    assert path.read_text(encoding="utf-8") == f"extends: hello-world\nconfig:\n{KEY}"


# --- several builds ----------------------------------------------------------

_VENUES = {"container": TYPE + CONTAINER, "in-process": TYPE + IN_PROCESS, "silent": ""}


@pytest.mark.parametrize(
    ("profile", "variant", "holder"),
    itertools.product(_VENUES, _VENUES, ["profile.yml", "profiles/lab.yml"]),
)
def test_a_key_goes_only_when_every_build_that_reads_it_runs_the_container(
    tmp_path: Path, profile: str, variant: str, holder: str
) -> None:
    files = {
        "profile.yml": f"config:\n  a: 1\n{_VENUES[profile]}",
        "profiles/lab.yml": f"config:\n  a: 1\n{_VENUES[variant]}",
    }
    files[holder] += KEY
    write_files(tmp_path, files)
    readers = [None, "lab"] if holder == "profile.yml" else ["lab"]
    changed = [holder] if _refusing(tmp_path) == readers else []
    assert apply_step(plan, tmp_path) == changed


def test_an_overlay_that_names_its_own_base_leaves_the_profile_one(tmp_path: Path) -> None:
    write_files(
        tmp_path,
        {
            "profile.yml": "extends: bases/container.yml\nname: x\n",
            "profiles/lab.yml": "extends: bases/laptop.yml\n",
            "bases/container.yml": f"config:\n{TYPE}{KEY}",
            "bases/laptop.yml": f"config:\n{TYPE}{IN_PROCESS}{KEY}",
        },
    )
    assert _refusing(tmp_path) == [None]
    assert apply_step(plan, tmp_path) == ["bases/container.yml"]
    assert _refusing(tmp_path) == []


def test_an_overlay_can_drop_the_base(tmp_path: Path) -> None:
    write_files(
        tmp_path,
        {
            "profile.yml": f"extends: demo\nconfig:\n{KEY}",
            "profiles/lab.yml": "extends: null\n",
        },
    )
    assert _refusing(tmp_path) == [None]
    assert plan(tmp_path) == {}


def test_a_null_block_takes_the_place_of_the_one_below(tmp_path: Path) -> None:
    write_files(
        tmp_path,
        {
            "profile.yml": f"extends: base.yml\nconfig:\n  control_system:\n    type: epics\n{KEY}",
            "base.yml": "extends: root.yml\nconfig: null\n",
            "root.yml": f"config:\n{IN_PROCESS}",
        },
    )
    assert _refusing(tmp_path) == [None]
    assert apply_step(plan, tmp_path) == ["profile.yml"]


# --- what the step cannot judge ----------------------------------------------


@pytest.mark.parametrize(
    "base", ["../elsewhere/site.yml", "no-such-preset", "broken.yml", "loop.yml", "[a, b]", "''"]
)
def test_the_key_stays_when_a_base_that_decides_cannot_be_read(tmp_path: Path, base: str) -> None:
    write_files(
        tmp_path,
        {
            "profile.yml": f"extends: {base}\nconfig:\n{TYPE}{KEY}",
            "broken.yml": "config: [\n",
            "loop.yml": "extends: loop.yml\n",
        },
    )
    assert plan(tmp_path) == {}


def test_a_venue_stated_above_the_base_is_enough(tmp_path: Path) -> None:
    write_file(tmp_path, "profile.yml", f"extends: ../site.yml\nconfig:\n{TYPE}{CONTAINER}{KEY}")
    assert apply_step(plan, tmp_path) == ["profile.yml"]


def test_a_base_outside_the_repository_is_read_and_not_changed(tmp_path: Path) -> None:
    write_file(tmp_path, "site.yml", f"config:\n{TYPE}{KEY}")
    root = tmp_path / "repo"
    write_file(root, "profile.yml", f"extends: ../site.yml\nconfig:\n{KEY}")
    assert apply_step(plan, root) == ["profile.yml"]


def test_an_overlay_that_cannot_be_read_holds_the_key_in_place(tmp_path: Path) -> None:
    write_files(
        tmp_path,
        {
            "profile.yml": f"extends: base.yml\nconfig:\n{KEY}",
            "base.yml": f"config:\n{TYPE}{KEY}  {STANDIN}.response_delay_ms: 5\n",
            "profiles/lab.yml": "config: [\n",
        },
    )
    assert apply_step(plan, tmp_path) == ["base.yml"]
    assert (tmp_path / "base.yml").read_text(encoding="utf-8") == f"config:\n{TYPE}{KEY}"


# --- the files ---------------------------------------------------------------


def test_logins_and_files_no_build_reads_are_left(tmp_path: Path) -> None:
    key = f"config:\n{TYPE}  {STANDIN}.response_delay_ms: 25\n"
    write_files(
        tmp_path,
        {
            "profile.yml": "name: x\n",
            "tiers/ops.yml": key,
            "profiles/lab.yaml": key,
            "notes/unread.yml": key,
        },
    )
    assert plan(tmp_path) == {}


def test_a_login_does_not_change_the_answer(tmp_path: Path) -> None:
    write_files(
        tmp_path,
        {
            "profile.yml": f"extends: demo\nconfig:\n{KEY}",
            "tiers/ops.yml": f"config:\n{IN_PROCESS}",
        },
    )
    assert apply_step(plan, tmp_path) == ["profile.yml"]


def test_a_link_and_a_file_of_another_repository_are_left(tmp_path: Path) -> None:
    text = f"config:\n{TYPE}{KEY}"
    write_files(
        tmp_path,
        {
            "profile.yml": "extends: linked.yml\n",
            "real.yml": f"extends: site/base.yml\n{text}",
            "site/base.yml": text,
        },
    )
    (tmp_path / "linked.yml").symlink_to("real.yml")
    git_repository(tmp_path / "site")
    assert plan(tmp_path) == {}


def test_a_file_one_build_reaches_through_a_link_is_judged_with_that_build(tmp_path: Path) -> None:
    write_files(
        tmp_path,
        {
            "profile.yml": "extends: base.yml\n",
            "base.yml": f"config:\n{TYPE}{KEY}",
            "profiles/lab.yml": f"extends: linked.yml\nconfig:\n{IN_PROCESS}",
        },
    )
    (tmp_path / "linked.yml").symlink_to("base.yml")
    assert plan(tmp_path) == {}


def test_a_repository_without_a_profile_has_no_work(tmp_path: Path) -> None:
    write_file(tmp_path, "profiles/lab.yml", f"config:\n{TYPE}{KEY}")
    assert plan(tmp_path) == {}


# --- the text ----------------------------------------------------------------


def test_every_other_byte_stays(tmp_path: Path) -> None:
    before = (
        "config:  # ours\r\n"
        "  control_system.type:   epics # the machine\r\n"
        "  # How slow the\r\n"
        "  # simulator is.\r\n"
        f"  {DELAY}: 25   # ms\r\n"
        "\r\n"
        f"  {VA}.timeout_s: 5.0"
    )
    path = write_file(tmp_path, "profile.yml", before)
    apply_step(plan, tmp_path)
    assert path.read_bytes().decode("utf-8") == (
        "config:  # ours\r\n"
        "  control_system.type:   epics # the machine\r\n"
        "\r\n"
        f"  {VA}.timeout_s: 5.0"
    )


def test_a_commented_key_is_no_key(tmp_path: Path) -> None:
    write_file(tmp_path, "profile.yml", f"extends: demo\nconfig:\n  a: 1\n  # {DELAY}: 10\n")
    assert plan(tmp_path) == {}


@pytest.mark.parametrize(
    "text",
    [
        f"x-slow: &slow\n  {DELAY}: 25\nconfig:\n  <<: *slow\n{TYPE}",
        f"config:\n{TYPE}  {DELAY}: &ms 25\n  other: *ms\n",
    ],
    ids=["merge", "anchor"],
)
def test_a_key_another_block_holds_stays(tmp_path: Path, text: str) -> None:
    write_file(tmp_path, "profile.yml", text)
    assert plan(tmp_path) == {}


def test_a_block_that_holds_itself_ends(tmp_path: Path) -> None:
    write_files(
        tmp_path,
        {
            "profile.yml": f"extends: base.yml\nconfig: &c\n{TYPE}{KEY}  self: *c\n",
            "base.yml": "config: &c\n  self: *c\n",
        },
    )
    assert plan(tmp_path) == {}


def test_the_note_says_when_the_key_stays() -> None:
    note = yaml.safe_load((STEP / "entry.yml").read_text(encoding="utf-8"))["note"]
    for name in ("in process", "cannot be read", "anchor", "merge", "link", "another repository"):
        assert name in note


# --- by hand -----------------------------------------------------------------

_LEFT = {"overlay-in-container", "base-not-here", "shared-block"}


def _before(case: str) -> dict[str, str]:
    """The files of an example of the guided entry, before it."""
    root = BY_HAND / "example" / case / "before"
    return {
        path.relative_to(root).as_posix(): path.read_text(encoding="utf-8")
        for path in root.rglob("*.yml")
    }


def _settled(root: Path) -> None:
    """Every build of *root* takes its ``control_system`` keys, and nothing is left to do."""
    for variant in (None, *known_variants(root)):
        assert _errors(root, variant) == []
    assert plan(root) == {}
    assert remaining(root) == []


def test_the_guided_examples_hold() -> None:
    entries, problems = load_ledger(DEPLOYMENT_ENTRIES, "deployment")
    assert problems == []
    (entry,) = [entry for entry in entries if entry.path == BY_HAND]
    assert (entry.format, entry.kind) == (41, "guided")
    assert verify_examples(entry) == []


def test_the_guided_examples_are_trees_the_step_leaves() -> None:
    left = set()
    for case in (BY_HAND / "example").iterdir():
        assert plan(case / "before") == {}
        if remaining(case / "before"):
            left.add(case.name)
    assert left == _LEFT


def test_the_guided_examples_are_what_the_build_says() -> None:
    examples = BY_HAND / "example"
    assert _refusing(examples / "overlay-in-container" / "before") == ["control-room"]
    assert _refusing(examples / "overlays-in-process" / "before") == []
    assert _refusing(examples / "shared-block" / "before") == [None]


@pytest.mark.parametrize("case", sorted(path.name for path in (STEP / "example").iterdir()))
def test_the_step_leaves_only_what_a_build_refuses(case: str) -> None:
    after = STEP / "example" / case / "after"
    assert bool(remaining(after)) == bool(_refusing(after)) == (case == "builds-differ")


@pytest.mark.parametrize(
    ("profile", "variant", "holder"),
    itertools.product(_VENUES, _VENUES, ["profile.yml", "profiles/lab.yml", "base.yml"]),
)
def test_a_key_is_named_when_a_build_refuses_it(
    tmp_path: Path, profile: str, variant: str, holder: str
) -> None:
    files = {
        "profile.yml": f"extends: base.yml\nconfig:\n  a: 1\n{_VENUES[profile]}",
        "profiles/lab.yml": f"config:\n  a: 1\n{_VENUES[variant]}",
        "base.yml": "config:\n  a: 1\n",
    }
    files[holder] += KEY
    write_files(tmp_path, files)
    left = remaining(tmp_path)
    assert bool(left) == bool(_refusing(tmp_path))
    line = files[holder].count("\n")
    assert all(entry.startswith(f"`{holder}` line {line} states `{DELAY}`") for entry in left)
    apply_step(plan, tmp_path)
    assert bool(remaining(tmp_path)) == bool(_refusing(tmp_path))


def test_a_sentence_says_which_builds_disagree(tmp_path: Path) -> None:
    write_files(
        tmp_path,
        {
            "profile.yml": f"extends: demo\nconfig:\n{IN_PROCESS}{KEY}",
            "profiles/a.yml": f"config:\n{CONTAINER}",
            "profiles/b.yml": "name: b\n",
            "profiles/c.yml": f"config:\n{CONTAINER}",
        },
    )
    assert remaining(tmp_path) == [
        f"`profile.yml` line 4 states `{DELAY}`, which only the simulator in process reads: "
        "`profile.yml` alone and `profiles/b.yml` run it in process; `profiles/a.yml` and "
        "`profiles/c.yml` run it in its container. "
        "Keep the key only where the simulator runs in process."
    ]


def test_an_overlay_that_drops_the_block_does_not_inherit_the_key(tmp_path: Path) -> None:
    write_files(
        tmp_path,
        {
            "profile.yml": f"config:\n{TYPE}  {VA}:\n    serving: in_process\n"
            "    response_delay_ms: 25\n",
            "profiles/lab.yml": f"config:\n  {VA}: null\n",
        },
    )
    assert _refusing(tmp_path) == []
    assert remaining(tmp_path) == []


def test_a_block_the_overlay_states_again_is_still_inherited(tmp_path: Path) -> None:
    write_files(
        tmp_path,
        {
            "profile.yml": f"extends: base.yml\nconfig:\n  {VA}: null\n",
            "profiles/lab.yml": f"config:\n  {VA}:\n    timeout_s: 5.0\n",
            "base.yml": f"config:\n{TYPE}  {VA}:\n    response_delay_ms: 25\n",
        },
    )
    assert _refusing(tmp_path) == ["lab"]
    (left,) = remaining(tmp_path)
    assert left.startswith(f"`base.yml` line 4 states `{DELAY}`")


# --- what is missing ---------------------------------------------------------


@pytest.mark.parametrize(
    ("base", "missing"),
    [
        (
            "../elsewhere/site.yml",
            "`profile.yml` extends `../elsewhere/site.yml`, which is not here",
        ),
        ("no-such-preset", "`profile.yml` extends `no-such-preset`, which is not here"),
        ("broken.yml", "`broken.yml` is not valid YAML"),
        ("list.yml", "`list.yml` holds no mapping"),
        ("latin.yml", "`latin.yml` is not UTF-8 text"),
        ("loop.yml", "`loop.yml` extends `loop.yml`, which leads back to itself"),
        ("profile.yml", "`profile.yml` extends `profile.yml`, which leads back to itself"),
        ("[a, b]", "the `extends` of `profile.yml` is not one name"),
    ],
)
def test_a_sentence_names_the_missing_fact(tmp_path: Path, base: str, missing: str) -> None:
    write_files(
        tmp_path,
        {
            "profile.yml": f"extends: {base}\nconfig:\n{KEY}",
            "broken.yml": "config: [\n",
            "list.yml": "- a\n",
            "loop.yml": "extends: loop.yml\n",
        },
    )
    (tmp_path / "latin.yml").write_bytes(b"name: M\xfcnchen\n")
    assert plan(tmp_path) == {}
    assert remaining(tmp_path) == [
        f"`profile.yml` line 3 states `{DELAY}`, which only the simulator in process reads: "
        f"where `profile.yml` alone runs it is not known, because {missing}. "
        "Keep the key only where the simulator runs in process."
    ]
    # The guide's remedies: say so where it runs in process, delete the key where it does not.
    write_file(tmp_path, "profile.yml", f"extends: {base}\nconfig:\n{IN_PROCESS}{KEY}")
    assert remaining(tmp_path) == []
    write_file(tmp_path, "profile.yml", f"extends: {base}\nconfig:\n  a: 1\n")
    assert remaining(tmp_path) == []


def test_a_broken_overlay_is_the_missing_fact_and_its_own_key_is_named(tmp_path: Path) -> None:
    write_files(
        tmp_path,
        {
            "profile.yml": f"extends: hello-world\nconfig:\n{KEY}",
            "profiles/lab.yml": f"extends: base.yml\nconfig: [\n{KEY}  # {DELAY}: 5\n",
            "base.yml": f"config:\n{TYPE}{KEY}",
        },
    )
    unknown = "where `profiles/lab.yml` runs it is not known, because `profiles/lab.yml` is not"
    base, profile, overlay = remaining(tmp_path)
    assert base.startswith("`base.yml` line 3 ") and unknown in base
    assert profile.startswith("`profile.yml` line 3 ") and unknown in profile
    assert "`profile.yml` alone runs it in process" in profile
    assert overlay == (
        "`profiles/lab.yml` line 3 states `response_delay_ms`, and the file is not valid YAML: "
        "repair the file, and keep the key only where the simulator runs in process."
    )


def test_a_block_that_holds_itself_is_the_missing_fact(tmp_path: Path) -> None:
    write_files(
        tmp_path,
        {
            "profile.yml": f"extends: base.yml\nconfig: &c\n{TYPE}{KEY}  self: *c\n",
            "base.yml": "config: &c\n  self: *c\n",
        },
    )
    (left,) = remaining(tmp_path)
    assert "a YAML block in its files holds itself" in left


# --- what no build may read --------------------------------------------------


@pytest.mark.parametrize(
    ("text", "line"),
    [
        (f"x-slow: &slow\n  {DELAY}: 25\nconfig:\n  <<: *slow\n{TYPE}", 2),
        (f"config:\n{TYPE}  {DELAY}: &ms 25\n  other: *ms\n", 3),
    ],
    ids=["merge", "anchor"],
)
def test_a_key_another_block_holds_is_named_where_it_stands(
    tmp_path: Path, text: str, line: int
) -> None:
    write_file(tmp_path, "profile.yml", text)
    assert remaining(tmp_path) == [
        f"`profile.yml` line {line} states `{DELAY}`, and every build that reads it runs the "
        "simulator in its container: delete it."
    ]


def test_a_key_behind_a_link_or_in_another_repository_is_named(tmp_path: Path) -> None:
    text = f"config:\n{TYPE}{KEY}"
    root = tmp_path / "repo"
    write_files(
        root,
        {
            "profile.yml": "extends: linked.yml\n",
            "real.yml": f"extends: site/base.yml\n{text}",
            "site/base.yml": f"extends: ../../outside.yml\n{text}",
        },
    )
    write_file(tmp_path, "outside.yml", text)
    (root / "linked.yml").symlink_to("real.yml")
    git_repository(root / "site")
    assert plan(root) == {}
    assert [left.partition(" states ")[0] for left in remaining(root)] == [
        "`../outside.yml` line 3",
        "`linked.yml` line 4",
        "`site/base.yml` line 4",
    ]


def test_the_key_of_the_stand_in_is_named_also_beside_a_simulator_in_process(
    tmp_path: Path,
) -> None:
    write_file(
        tmp_path,
        "profile.yml",
        f"extends: hello-world\nconfig:\n  {VA}: &v {{response_delay_ms: 25, timeout_s: 5.0}}\n  {STANDIN}: *v\n",
    )
    assert plan(tmp_path) == {}
    assert remaining(tmp_path) == [
        f"`profile.yml` line 3 states `{STANDIN}.response_delay_ms`, and the stand-in always runs "
        "in its container: delete it."
    ]


def test_logins_and_files_no_build_reads_are_not_named(tmp_path: Path) -> None:
    key = f"config:\n{TYPE}{KEY}"
    write_files(
        tmp_path,
        {
            "profile.yml": "name: x\n",
            "tiers/ops.yml": key,
            "profiles/lab.yaml": key,
            "notes/unread.yml": key,
        },
    )
    assert remaining(tmp_path) == []


# --- the remedies of the guide -----------------------------------------------


def test_deleting_the_key_settles_it(tmp_path: Path) -> None:
    files = _before("overlay-in-container")
    files["profile.yml"] = files["profile.yml"].replace(KEY, "")
    _settled(write_files(tmp_path, files))


def test_moving_the_key_to_the_overlay_in_process_settles_it(tmp_path: Path) -> None:
    files = {
        "profile.yml": f"extends: demo\nconfig:\n  a: 1\n{KEY}",
        "profiles/laptop.yml": f"config:\n{IN_PROCESS}",
    }
    write_files(tmp_path, files)
    assert plan(tmp_path) == {}
    assert len(remaining(tmp_path)) == 1
    files["profile.yml"] = files["profile.yml"].replace(KEY, "")
    files["profiles/laptop.yml"] += KEY
    _settled(write_files(tmp_path, files))


def _overlay_of_the_guide() -> str:
    """The overlay the guide shows, as it stands there."""
    guide = (BY_HAND / "guide.md").read_text(encoding="utf-8")
    (block,) = [part.partition("```")[0] for part in guide.split("```yaml\n")[1:]]
    assert block.startswith("# profiles/in-process.yml\n")
    return block


def test_an_overlay_of_their_own_for_venue_and_key_settles_it(tmp_path: Path) -> None:
    files = _before("overlay-in-container")
    files["profile.yml"] = "name: Light Source\nextends: demo\nconfig:\n  a: 1\n"
    files["profiles/in-process.yml"] = _overlay_of_the_guide()
    _settled(write_files(tmp_path, files))


def test_the_key_alone_moves_when_a_preset_states_the_venue(tmp_path: Path) -> None:
    files = {
        "profile.yml": f"extends: hello-world\nconfig:\n  a: 1\n{KEY}",
        "profiles/control-room.yml": f"config:\n{CONTAINER}",
    }
    write_files(tmp_path, files)
    assert len(remaining(tmp_path)) == 1
    files["profile.yml"] = files["profile.yml"].replace(KEY, "")
    files["profiles/in-process.yml"] = f"config:\n{KEY}"
    _settled(write_files(tmp_path, files))


def test_two_blocks_written_out_settle_a_shared_one(tmp_path: Path) -> None:
    config = f"{VA}:\n    timeout_s: 5.0\n  {STANDIN}:\n    timeout_s: 5.0\n"
    write_file(tmp_path, "profile.yml", f"extends: demo\nconfig:\n  {config}")
    _settled(tmp_path)


def test_null_in_an_overlay_does_not_take_the_key_away(tmp_path: Path) -> None:
    files = _before("overlay-in-container")
    files["profiles/control-room.yml"] += f"  {DELAY}: null\n"
    write_files(tmp_path, files)
    assert _refusing(tmp_path) == ["control-room"]
    assert [left.partition(" states ")[0] for left in remaining(tmp_path)] == [
        "`profile.yml` line 6",
        "`profiles/control-room.yml` line 3",
    ]


def test_the_build_refuses_what_the_guide_warns_of(tmp_path: Path) -> None:
    write_file(tmp_path, "profile.yml", f"config:\n  control_system.type: epics\n{IN_PROCESS}{KEY}")
    assert any("whose own type is" in error for error in _errors(tmp_path))
    nested = "  control_system:\n    type: virtual_accelerator\n"
    write_file(tmp_path, "profile.yml", f"config:\n{nested}{IN_PROCESS}{KEY}")
    assert _errors(tmp_path)


def test_the_guide_says_what_an_overlay_and_a_login_cannot_do() -> None:
    guide = " ".join((BY_HAND / "guide.md").read_text(encoding="utf-8").split())
    assert "An overlay cannot take away a key that `profile.yml` states." in guide
    assert "`null` there does not help" in guide
    assert "A login file in `tiers/` may state neither `serving` nor `response_delay_ms`." in guide
