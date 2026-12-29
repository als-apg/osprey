"""The entry that names each limit in rows on a run's live data.

The build has the last word: the check names a key exactly when a build of the
repository, or a login over it, is refused for it. Each remedy of the guide is applied
and built.
"""

from __future__ import annotations

import itertools
import re
from pathlib import Path
from typing import Any

import pytest
import yaml

from osprey.bluesky_bridge_connection import LANE_KEYS
from osprey.cli.build_injectors import _facility_plan_keys
from osprey.cli.build_profile_load import _parse_profile, load_profile
from osprey.cli.build_profile_merge import resolve_profile_document
from osprey.cli.build_profile_presets import list_presets
from osprey.cli.build_profile_schema import BlueskyConfig
from osprey.services.bluesky_bridge.live_rows import VALUE_BYTES
from osprey.upgrade.stamp import DEPLOYMENT_ENTRIES
from osprey_connectors.errors import BuildProfileError
from osprey_facility.ledger import load_entry_function, load_ledger, verify_examples
from tests.upgrade.entry_steps import write_file, write_files

ENTRY = DEPLOYMENT_ENTRIES / "045-live-rows-to-bytes"
GUIDE = (ENTRY / "guide.md").read_text(encoding="utf-8")
#: The same text with its lines joined, for a sentence that wraps.
SAID = " ".join(GUIDE.split())
KEY = "live_max_rows_per_run"

remaining = load_entry_function(ENTRY / "check.py", "remaining")

#: Every spelling of the limit in a profile, each on its last line.
SPELLINGS = {
    "block": f"bluesky:\n  {KEY}: 10\n",
    "null": f"bluesky:\n  {KEY}:\n",
    "flow": f"bluesky: {{live_max_runs: 5, {KEY}: 10}}\n",
    "quoted": f"bluesky:\n  '{KEY}': 10\n",
    "nested": f"config:\n  services:\n    bluesky:\n      {KEY}: 10\n",
    "half-dotted": f"config:\n  services.bluesky:\n    {KEY}: 10\n",
    "dotted-below": f"config:\n  services:\n    bluesky.{KEY}: 10\n",
    **{lane: f"config:\n  services.{lane}.{KEY}: 10\n" for lane in LANE_KEYS},
}


def _document(root: Path, rel: str, variant: str | None = None) -> dict[str, Any]:
    """What the document at *rel* resolves to in the build of *root* under *variant*."""
    path = root / rel
    overlays = [root / "profiles" / f"{variant}.yml"] if variant else []
    return resolve_profile_document(
        yaml.safe_load(path.read_text(encoding="utf-8")),
        path,
        warn=False,
        root_overlays=[yaml.safe_load(over.read_text(encoding="utf-8")) for over in overlays],
    ).raw


def _refused(root: Path) -> list[str]:
    """The builds of *root* that are refused for the key, by variant, "" for none."""
    refused = []
    for variant in ("", *sorted(path.stem for path in (root / "profiles").glob("*.yml"))):
        try:
            _parse_profile(_document(root, "profile.yml", variant))
        except BuildProfileError as error:
            assert KEY in str(error)
            refused.append(variant)
    return refused


def _places(root: Path) -> list[tuple[str, int]]:
    """The file and the line of each sentence of the check."""
    found = [re.match(r"`(.+?)` line (\d+) sets ", said) for said in remaining(root)]
    return [(match[1], int(match[2])) for match in found if match]


def test_the_examples_hold() -> None:
    entries, problems = load_ledger(DEPLOYMENT_ENTRIES, "deployment")
    assert problems == []
    (entry,) = [entry for entry in entries if entry.path == ENTRY]
    assert (entry.format, entry.kind) == (45, "guided")
    assert verify_examples(entry) == []


@pytest.mark.parametrize("spelling", SPELLINGS.values(), ids=SPELLINGS)
@pytest.mark.parametrize("holder", ["profile.yml", "profiles/lab.yml", "bases/site.yml"])
def test_each_spelling_the_build_refuses_is_named(
    tmp_path: Path, holder: str, spelling: str
) -> None:
    files = {
        "profile.yml": "extends: bases/site.yml\n",
        "profiles/lab.yml": "name: lab\n",
        "bases/site.yml": "extends: demo\nname: x\n",
    }
    write_files(tmp_path, files)
    assert remaining(tmp_path) == []
    text = files[holder] + spelling
    write_file(tmp_path, holder, text)
    assert _refused(tmp_path)
    assert _places(tmp_path) == [(holder, text.count("\n"))]


@pytest.mark.parametrize(
    "text",
    [
        "bluesky:\n  live_max_bytes_per_run: 10\n",
        "config:\n  services.bluesky.live_max_bytes_per_run: 10\n",
        f"# bluesky: {{{KEY}: 10}}\nbluesky: {{}}\n",
        "bluesky:\n",
    ],
)
def test_what_the_build_takes_is_not_named(tmp_path: Path, text: str) -> None:
    write_file(tmp_path, "profile.yml", f"name: x\nextends: demo\n{text}")
    assert _refused(tmp_path) == []
    assert remaining(tmp_path) == []


#: What a file may say of the block, and whether it states the key.
_BLOCKS = {
    "": False,
    "bluesky: {}\n": False,
    "bluesky: null\n": False,
    f"bluesky: {{{KEY}: 1}}\n": True,
    "config: {services.bluesky: null}\n": False,
    f"config: {{services.bluesky: {{{KEY}: 1}}}}\n": True,
}


def test_a_key_is_named_exactly_when_a_build_is_refused_for_it(tmp_path: Path) -> None:
    layers = ("profiles/lab.yml", "profile.yml", "site.yml", "far/deep.yml")
    extends = ("", "extends: site.yml\n", "extends: far/deep.yml\n", "extends: demo\n")
    root = tmp_path / "repo"
    for blocks in itertools.product(_BLOCKS, repeat=len(layers)):
        files = {
            name: f"name: x\n{base}{block}"
            for name, base, block in zip(layers, extends, blocks, strict=True)
        }
        write_files(root, files)
        refused, named = _refused(root), remaining(root)
        assert bool(named) == bool(refused), files
        if not refused:
            continue
        stating = {name for name, block in zip(layers, blocks, strict=True) if _BLOCKS[block]}
        places = {name for name, _line in _places(root)}
        assert places <= stating, files
        for name in places:  # one round settles every build
            write_file(root, name, files[name].replace(f"{KEY}: 1", ""))
        assert _refused(root) == [], files
        if len(refused) == 2:
            continue
        for said in named:
            assert said.startswith("`profiles/lab.yml`") or (
                said.endswith("Read by the build of `profile.yml` alone.")
                if refused == [""]
                else said.endswith("Read by the build of `profiles/lab.yml`.")
            ), files


def test_the_base_an_overlay_names_is_read_from_the_root(tmp_path: Path) -> None:
    files = {
        "profile.yml": "name: x\nextends: demo\n",
        "profiles/lab.yml": "extends: bases/lab.yml\n",
        "profiles/night.yml": "extends: bases/lab.yml\n",
        "bases/lab.yml": f"extends: demo\n{SPELLINGS['block']}",
        "bases/unused.yml": SPELLINGS["block"],
        "profiles/bases/lab.yml": SPELLINGS["block"],
    }
    assert _refused(write_files(tmp_path, files)) == ["lab", "night"]
    (said,) = remaining(tmp_path)
    assert said.startswith("`bases/lab.yml` line 3 sets `bluesky.live_max_rows_per_run`")
    assert said.endswith("Read by the build of `profiles/lab.yml` and `profiles/night.yml`.")


def test_a_file_behind_a_link_or_outside_is_named_once(tmp_path: Path) -> None:
    write_file(tmp_path, "shared/site.yml", SPELLINGS["block"])
    root = write_files(tmp_path / "repo", {"profile.yml": "extends: ../shared/site.yml\n"})
    (root / "profiles").mkdir()
    (root / "profiles" / "lab.yml").symlink_to("../../shared/site.yml")
    assert _places(root) == [("../shared/site.yml", 2)]


def test_a_merged_block_is_named_where_it_is_written(tmp_path: Path) -> None:
    text = f"x: &x\n  {KEY}: 1\nbluesky:\n  <<: *x\n"
    write_file(tmp_path, "profile.yml", text)
    assert _places(tmp_path) == [("profile.yml", 2)]


def test_bases_and_blocks_that_lead_back_to_themselves_end(tmp_path: Path) -> None:
    loop = f"bluesky: &x\n  again: *x\n  {KEY}: 1\nconfig: &y\n  services: *y\n"
    files = {
        "profile.yml": f"{loop}extends: a.yml\n",
        "profiles/lab.yml": loop,
        "a.yml": f"extends: profile.yml\n{loop}",
    }
    write_files(tmp_path, files)
    assert _places(tmp_path) == [("a.yml", 4), ("profile.yml", 3), ("profiles/lab.yml", 3)]


@pytest.mark.parametrize(
    "holder", ["profile.yml", "profiles/lab.yml", "tiers/operator.yml", "site.yml"]
)
def test_a_key_in_a_file_that_does_not_load_is_named(tmp_path: Path, holder: str) -> None:
    files = {"profile.yml": "extends: site.yml\n", "site.yml": "name: x\n"}
    files[holder] = f"# {KEY}: 1\nbluesky:\n  {KEY}: 1\nx: [\n"
    assert remaining(write_files(tmp_path, files)) == [
        f"`{holder}` line 3 sets `{KEY}`, and the file is not valid YAML: repair the file first."
    ]


def test_a_base_that_is_not_here_leaves_the_files_above_it(tmp_path: Path) -> None:
    write_file(tmp_path, "profile.yml", f"extends: ../site/base.yml\n{SPELLINGS['block']}")
    assert _places(tmp_path) == [("profile.yml", 3)]


def test_no_preset_states_the_limit(tmp_path: Path) -> None:
    for preset in list_presets():
        write_file(tmp_path, "profile.yml", f"name: x\nextends: {preset}\n")
        assert _refused(tmp_path) == []
        assert remaining(tmp_path) == []


# --- a login file ------------------------------------------------------------


def test_a_login_is_named_for_its_block_and_not_for_its_config(tmp_path: Path) -> None:
    files = {"profile.yml": "name: x\nextends: demo\n"}
    files["tiers/operator.yml"] = f"name: operator\n{SPELLINGS['nested']}"
    assert remaining(write_files(tmp_path, files)) == []
    by_032 = DEPLOYMENT_ENTRIES / "032-target-switch-keys-to-profile" / "check.py"
    (said,) = load_entry_function(by_032, "remaining")(tmp_path)
    assert f"`services.bluesky.{KEY}`" in said
    write_file(tmp_path, "tiers/operator.yml", f"name: operator\n{SPELLINGS['block']}")
    assert _places(tmp_path) == [("tiers/operator.yml", 3)]


@pytest.mark.parametrize("block", ["bluesky: {}\n", "bluesky:\n  live_max_bytes_per_run: 9\n"])
def test_no_part_of_the_block_may_stay_in_a_login(tmp_path: Path, block: str) -> None:
    files = {"profile.yml": "name: x\nextends: demo\n", "tiers/operator.yml": f"name: o\n{block}"}
    write_files(tmp_path, files)
    with pytest.raises(BuildProfileError, match="bluesky"):
        load_profile(tmp_path / "tiers" / "operator.yml")
    write_file(tmp_path, "tiers/operator.yml", "name: o\n")
    load_profile(tmp_path / "tiers" / "operator.yml")


# --- what the guide says -----------------------------------------------------


def _limit(root: Path, variant: str | None = None) -> int | None:
    """The limit the build of *root* runs with; ``None`` without a Bluesky bridge."""
    bluesky = _parse_profile(_document(root, "profile.yml", variant)).bluesky
    return bluesky.live_max_bytes_per_run if bluesky else None


def test_the_numbers_of_the_guide_are_the_ones_of_the_bridge() -> None:
    default = BlueskyConfig.live_max_bytes_per_run
    assert f"{default:,} bytes" in SAID
    assert f"{default // VALUE_BYTES:,} numbers" in SAID
    assert 10_000 * 62 * VALUE_BYTES <= default < 10_000 * 63 * VALUE_BYTES
    assert "10,000 rows of 62 numbers" in SAID
    assert f"rows × values in a row × {VALUE_BYTES}" in SAID
    assert f"{BlueskyConfig.live_max_runs} by default" in SAID


def test_the_limit_of_the_guide_is_the_one_the_bridge_gets(tmp_path: Path) -> None:
    block = re.search(r"```yaml\n(.*?)```", GUIDE, re.DOTALL)[1]
    write_file(tmp_path, "profile.yml", f"name: x\nextends: demo\n{block}")
    assert _limit(tmp_path) == 50_000 * 20 * VALUE_BYTES
    profile = _parse_profile(_document(tmp_path, "profile.yml"))
    assert _facility_plan_keys(profile.bluesky) == {"live_max_bytes_per_run": 32_000_000}
    assert "50,000 rows of 20 numbers" in SAID


@pytest.mark.parametrize("extends", ["", "extends: demo\n"])
@pytest.mark.parametrize("holder", ["profile.yml", "profiles/lab.yml"])
def test_an_empty_block_keeps_the_bridge_and_an_empty_heading_takes_it_away(
    tmp_path: Path, extends: str, holder: str
) -> None:
    files = {"profile.yml": f"name: x\n{extends}", "profiles/lab.yml": ""}
    variant = "lab" if "lab" in holder else None
    limits = {}
    for left in ("bluesky: {}\n", "bluesky:\n"):
        write_files(tmp_path, {**files, holder: f"name: x\n{files[holder]}{left}"})
        if not variant:
            write_file(tmp_path, "profiles/lab.yml", "name: x\n")
        assert remaining(tmp_path) == []
        limits[left] = _limit(tmp_path, variant)
    assert limits == {"bluesky: {}\n": BlueskyConfig.live_max_bytes_per_run, "bluesky:\n": None}


def test_a_heading_left_empty_under_config_takes_away_what_lies_below(tmp_path: Path) -> None:
    files = {
        "profile.yml": "name: x\nextends: demo\nconfig:\n  services.bluesky: {target: va}\n",
        "profiles/lab.yml": "name: x\nconfig:\n  services.bluesky:\n",
    }
    write_files(tmp_path, files)
    assert _document(tmp_path, "profile.yml", "lab")["config"]["services.bluesky"] is None
    write_file(tmp_path, "profiles/lab.yml", "name: x\nconfig:\n")
    assert _document(tmp_path, "profile.yml", "lab")["config"] is None
    write_file(tmp_path, "profiles/lab.yml", "name: x\n")
    kept = _document(tmp_path, "profile.yml", "lab")["config"]["services.bluesky"]
    assert kept == {"target": "va"}


@pytest.mark.parametrize("case", ["only-in-an-overlay", "only-in-a-login"])
def test_following_the_guide_settles_the_example(tmp_path: Path, case: str) -> None:
    before = ENTRY / "example" / case / "before"
    for path in before.rglob("*.yml"):
        document = yaml.safe_load(path.read_text(encoding="utf-8"))
        if path.parent.name == "tiers":
            del document["bluesky"]
        elif "bluesky" in document:
            del document["bluesky"][KEY]
        write_file(tmp_path, path.relative_to(before).as_posix(), yaml.safe_dump(document))
    assert remaining(tmp_path) == []
    assert _refused(tmp_path) == []
    if (tmp_path / "tiers").is_dir():
        load_profile(tmp_path / "tiers" / "operator.yml")
