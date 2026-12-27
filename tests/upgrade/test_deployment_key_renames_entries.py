"""The entries that respell or delete one deployment key keep every byte they do not own.

``drop-gallery-write-key``, ``live-standin-to-standin`` with its by-hand
remainder, ``serving-served-to-container`` and ``landing-group-type-shared``
read the same documents: ``profile.yml``, the tier files, the variant overlays
and the ``extends:`` bases inside the repository.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest
import yaml

from osprey.upgrade.stamp import DEPLOYMENT_ENTRIES
from osprey_facility.ledger import load_entry_function
from tests.upgrade.entry_steps import write_file

GALLERY = "011-drop-gallery-write-key"
STANDIN = "012-live-standin-to-standin"
SERVING = "013-serving-served-to-container"
LANDING = "019-landing-group-type-shared"

#: One document each entry has work in.
_WORK = {
    GALLERY: "config:\n  web.scaffold_gallery.write_enabled: true\n  web.terminal: true\n",
    STANDIN: "connector: live_standin\n",
    SERVING: "config:\n  control_system.connector.virtual_accelerator.serving: served\n",
    LANDING: "config:\n  modules.web_terminals.landing.groups:\n    - type: apps\n",
}


def _plan(entry: str, root: Path) -> dict[str, bytes | None]:
    plan = load_entry_function(DEPLOYMENT_ENTRIES / entry / "step.py", "plan")
    return plan(root)  # type: ignore[return-value]


def _remaining(root: Path) -> list[str]:
    check = DEPLOYMENT_ENTRIES / "024-live-standin-to-standin-by-hand" / "check.py"
    return load_entry_function(check, "remaining")(root)  # type: ignore[return-value]


def _rewritten(entry: str, root: Path, text: str) -> str:
    """*text* as ``profile.yml`` after *entry*, which then has nothing left to do."""
    path = write_file(root, "profile.yml", text)
    change = _plan(entry, root).get("profile.yml")
    if change is None:
        return text
    path.write_bytes(change)
    assert _plan(entry, root) == {}
    return change.decode("utf-8")


# ── Which documents ─────────────────────────────────────────────────────────


@pytest.mark.parametrize("entry", sorted(_WORK))
def test_every_profile_document_of_the_repository_is_rewritten(tmp_path: Path, entry: str) -> None:
    documents = ["profile.yml", "tiers/ops.yml", "profiles/night.yml", "shared/base.yml"]
    for rel in documents:
        write_file(tmp_path, rel, _WORK[entry])
    write_file(tmp_path, "profiles/night.yml", "extends: ../shared/base.yml\n" + _WORK[entry])
    write_file(tmp_path, ".osprey/preset-base/presets/demo.yml", _WORK[entry])
    write_file(tmp_path, "other.yml", _WORK[entry])

    assert sorted(_plan(entry, tmp_path)) == sorted(documents)


@pytest.mark.parametrize("entry", sorted(_WORK))
def test_a_link_and_a_file_of_another_repository_that_hold_a_key_are_named(
    tmp_path: Path, entry: str
) -> None:
    root = tmp_path / "repo"
    write_file(root, "profile.yml", "extends: vendor/base.yml\n" + _WORK[entry])
    write_file(root, "vendor/base.yml", _WORK[entry])
    (root / "vendor" / ".git").mkdir()
    write_file(root, "tiers/binary.yml", "").write_bytes(b"\xff\xfe\x00")
    os.symlink(write_file(tmp_path, "outside.yml", _WORK[entry]), root / "tiers" / "linked.yml")

    if entry == STANDIN:  # its by-hand twin names them
        assert list(_plan(entry, root)) == ["profile.yml"]
        return
    with pytest.raises(ValueError) as refused:
        _plan(entry, root)
    assert "`vendor/base.yml` holds " in str(refused.value)
    assert "`tiers/linked.yml` holds " in str(refused.value)
    assert "`profile.yml`" not in str(refused.value)


def test_a_broken_file_is_left_to_the_by_hand_twin(tmp_path: Path) -> None:
    write_file(tmp_path, "tiers/broken.yml", _WORK[STANDIN] + "x: [\n")
    assert _plan(STANDIN, tmp_path) == {}


@pytest.mark.parametrize(
    ("text", "named"),
    [
        ("config:\n  a.serving: served\nx: [\n", True),
        ("config:\n  a: {serving: [served]}\nx: [\n", True),
        ("config:\n  a.serving: container  # was served\nx: [\n", False),
        ("config:\n  # serving: served\n  a: 1\nx: [\n", False),
        ("config:\n  a.serving: served_twice\nx: [\n", False),
    ],
)
def test_a_broken_file_that_seems_to_hold_the_old_venue_is_named(
    tmp_path: Path, text: str, named: bool
) -> None:
    write_file(tmp_path, "profile.yml", "extends: [base.yml\n")
    write_file(tmp_path, "base.yml", text)
    if not named:
        assert _plan(SERVING, tmp_path) == {}
        return
    with pytest.raises(ValueError, match="`base.yml` cannot be read and seems to hold `serving"):
        _plan(SERVING, tmp_path)


@pytest.mark.parametrize("entry", sorted(set(_WORK) - {STANDIN}))
def test_a_list_in_place_of_the_profile_that_holds_a_key_is_named(
    tmp_path: Path, entry: str
) -> None:
    listed = yaml.safe_dump([yaml.safe_load(_WORK[entry])], sort_keys=False)
    write_file(tmp_path, "profile.yml", listed)
    with pytest.raises(ValueError, match="`profile.yml` cannot be read and seems to hold"):
        _plan(entry, tmp_path)


@pytest.mark.parametrize("entry", sorted(_WORK))
def test_windows_line_ends_and_a_missing_last_newline_are_kept(tmp_path: Path, entry: str) -> None:
    text = _WORK[entry].replace("\n", "\r\n") + "name: Demo  # é"
    after = _rewritten(entry, tmp_path, text)
    assert after != text
    assert after.endswith("\r\nname: Demo  # é")
    assert after.count("\n") == after.count("\r\n")


# ── drop-gallery-write-key ──────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("spelled", "kept"),
    [
        ("  web.scaffold_gallery.write_enabled: true\n", ""),
        ("  web:\n    scaffold_gallery:\n      write_enabled: true\n", ""),
        ("  web.scaffold_gallery:\n    write_enabled: false\n", ""),
        ("  web:\n    scaffold_gallery.write_enabled: false\n", ""),
        ("  web.scaffold_gallery: {}\n", ""),
        ("  web.scaffold_gallery:\n", ""),
        ("  web: {scaffold_gallery: {write_enabled: true}}\n", ""),
        (
            "  web:\n    terminal: false\n    scaffold_gallery:\n      write_enabled: true\n",
            "  web:\n    terminal: false\n",
        ),
        (
            "  web: {terminal: false, scaffold_gallery: {write_enabled: true}}\n",
            "  web: {terminal: false}\n",
        ),
        (
            "  web: {scaffold_gallery.write_enabled: true, terminal: false}\n",
            "  web: {terminal: false}\n",
        ),
        (
            "  web.scaffold_gallery.write_enabled: true\n  web.scaffold_gallery: {}\n",
            "",
        ),
    ],
)
def test_every_spelling_of_the_gallery_key_goes(tmp_path: Path, spelled: str, kept: str) -> None:
    before = "name: Demo\nconfig:\n  a.b: 1  # one\n"
    after = "\n  # Two.\n  c.d: 2\n"
    assert _rewritten(GALLERY, tmp_path, before + spelled + after) == before + kept + after


def test_a_config_the_deletion_empties_stays_a_mapping(tmp_path: Path) -> None:
    for text in (
        "config:  # settings\n  web:\n    scaffold_gallery:\n      write_enabled: true\n",
        "config: {web.scaffold_gallery.write_enabled: true}\n",
    ):
        after = _rewritten(GALLERY, tmp_path, text)
        assert yaml.safe_load(after) == {"config": {}}


def test_the_comment_of_the_key_goes_and_its_neighbours_keep_theirs(tmp_path: Path) -> None:
    before = "config:\n  a: 1\n  # About a.\n\n"
    own = "  # Off here,\n  # on for admins.\n  web.scaffold_gallery.write_enabled: false  # x\n"
    after = "    # inside the key\n  # About b.\n  b: 2\n"
    assert _rewritten(GALLERY, tmp_path, before + own + after) == before + "  # About b.\n  b: 2\n"


def test_other_gallery_words_are_left(tmp_path: Path) -> None:
    text = "config:\n  web.scaffold_gallery_theme: x  # scaffold_gallery\nweb.scaffold_gallery: 1\n"
    assert _rewritten(GALLERY, tmp_path, text) == text


# ── live-standin-to-standin ─────────────────────────────────────────────────


@pytest.mark.parametrize(
    "text",
    [
        "virtual_accelerator:\n  live_standin: true   # beside live\n",
        "virtual_accelerator.live_standin: true\n",
        "virtual_accelerator:\n  live_standin:\n    port: 5074\n",
        "connector: live_standin  # rehearse\n",
        "config:\n  control_system.type: 'live_standin'\n",
        "config:\n  control_system:\n    type: live_standin\n",
        "config.control_system.type: live_standin\n",
        "config:\n  control_system.connector.live_standin.prefix: 'S:'\n",
        "config:\n  control_system.connector:\n    live_standin:\n      prefix: 'S:'\n",
        "config:\n  services.live_standin.port: 5099\n",
        "config:\n  services: {live_standin: {port: 5099}}\n",
    ],
)
def test_every_spelling_of_the_standin_is_renamed(tmp_path: Path, text: str) -> None:
    write_file(tmp_path, "profile.yml", text)
    assert len(_remaining(tmp_path)) == 1

    assert _rewritten(STANDIN, tmp_path, text) == text.replace("live_standin", "standin")
    assert _remaining(tmp_path) == []


@pytest.mark.parametrize(
    ("old", "new"),
    [
        (
            "  control_system.connector.live_standin.prefix: 'S:'\n",
            "  control_system.connector.standin.prefix: 'T:'\n",
        ),
        (
            "  control_system.connector.live_standin:\n    prefix: 'S:'\n",
            "  control_system.connector:\n    standin:\n      prefix: 'T:'\n",
        ),
        ("  services.live_standin.port: 1\n", "  services:\n    standin:\n      path: x\n"),
    ],
)
def test_a_document_stating_both_names_is_left_whole_and_listed(
    tmp_path: Path, old: str, new: str
) -> None:
    text = "connector: live_standin\nconfig:\n" + new + old
    assert _rewritten(STANDIN, tmp_path, text) == text

    both, single = _remaining(tmp_path)
    assert "the file also states" in both
    assert "line 1 states `connector: live_standin`" in single

    write_file(tmp_path, "profile.yml", "connector: standin\nconfig:\n" + new)
    assert _remaining(tmp_path) == []


def test_the_remainder_names_what_the_step_may_not_write(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    write_file(root, "profile.yml", "extends: vendor/base.yml\n# live_standin\n")
    write_file(root, "vendor/base.yml", _WORK[STANDIN])
    (root / "vendor" / ".git").mkdir()
    write_file(root, "tiers/broken.yml", "connector: [live_standin\n")
    write_file(root, "tiers/comment.yml", "connector: [ # live_standin\n")
    os.symlink(write_file(tmp_path, "outside.yml", _WORK[STANDIN]), root / "tiers" / "linked.yml")

    left = _remaining(root)

    assert [sentence.split("`")[1] for sentence in left] == [
        "tiers/broken.yml",
        "tiers/linked.yml",
        "vendor/base.yml",
    ]


# ── serving-served-to-container ─────────────────────────────────────────────


@pytest.mark.parametrize("name", ["standin", "live_standin"])
@pytest.mark.parametrize("value", ["served", "container", "in_process"])
def test_a_venue_under_the_standin_goes_whatever_it_says(
    tmp_path: Path, name: str, value: str
) -> None:
    block = f"config:\n  control_system:\n    connector:\n      {name}:\n        prefix: 'S:'\n"
    text = block + f"        serving: {value}\n"
    assert _rewritten(SERVING, tmp_path, text) == block


def test_the_simulators_venue_is_respelled_in_place(tmp_path: Path) -> None:
    text = (
        "config:\n  control_system.connector:\n    virtual_accelerator:\n"
        "      serving: 'served'   # over Channel Access\n    standin: {serving: served}\n"
        "  web.serving: served\n"
    )
    assert _rewritten(SERVING, tmp_path, text) == (
        "config:\n  control_system.connector:\n    virtual_accelerator:\n"
        "      serving: 'container'   # over Channel Access\n"
        "  web.serving: served\n"
    )


# ── landing-group-type-shared ───────────────────────────────────────────────


def test_only_the_landing_sections_type_is_respelled(tmp_path: Path) -> None:
    text = (
        "apps:\n  logbook: {type: apps}\nconfig:\n  modules:\n    web_terminals.landing:\n"
        "      type: apps\n      groups:\n        - type: tier\n          tier: apps\n"
        "        - label: Shared  # cards\n          type: apps   # everyone\n"
    )
    assert _rewritten(LANDING, tmp_path, text) == text.replace("type: apps   #", "type: shared   #")


@pytest.mark.parametrize("entry", [GALLERY, SERVING, LANDING])
@pytest.mark.parametrize("merge", ["whole", "config"])
def test_a_key_a_merge_brings_in_stops_the_step(tmp_path: Path, entry: str, merge: str) -> None:
    held = yaml.safe_load(_WORK[entry])
    document = {"<<": held} if merge == "whole" else {"config": {"<<": held["config"]}}
    write_file(tmp_path, "profile.yml", yaml.safe_dump(document).replace("'<<'", "<<"))
    with pytest.raises(ValueError, match="^`profile.yml` holds .* a merge .* by hand$"):
        _plan(entry, tmp_path)


@pytest.mark.parametrize(
    "block",
    ["{<<: {standin: true}, live_standin: false}", "{<<: {standin: true, live_standin: false}}"],
)
def test_a_name_a_merge_brings_in_counts_as_stated(tmp_path: Path, block: str) -> None:
    text = f"connector: live_standin\nvirtual_accelerator: {block}\n"
    assert _rewritten(STANDIN, tmp_path, text) == text
    assert any("the file also states" in sentence for sentence in _remaining(tmp_path))
