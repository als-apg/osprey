"""An accepted change line written into the deployment file it lands in.

Config leaves in ``profile.yml`` go through ``osprey set``'s writer, so a page
line and ``osprey set`` of the same key leave byte-identical files; skill and
watchdog switches and person files are edited with ruamel round-trip; the
limits file has one entry edited, added or removed. Every edit keeps the
file's comments and order, so one key changed is one hunk of diff.
"""

from __future__ import annotations

import difflib
import re
from pathlib import Path
from typing import Any

import pytest
import yaml

from osprey.cli.build_profile_resolve import write_back_cli_overrides
from osprey.facility.bundled import header_line
from osprey.settings_changes.apply import ApplyError, apply_change
from osprey.settings_changes.handles import FileKind
from osprey.settings_changes.model import DraftedBy, Line, RequesterState
from osprey_connectors.errors import BuildProfileError

PROFILE = """\
# The deployment's profile.
name: Demo
# The skills every login gets.
skills:
  - logbook
  - channel-finder
# Watchdogs the deployment declares.
watchdogs:
  beam-dump:
    enabled: true  # on since commissioning
    interval: 60
  vacuum:
    enabled: false
config:
  # The facility's timezone.
  system.timezone: UTC
  approval.enabled: true
  approval.tools.channel_read: always
# The end of the profile.
"""

PERSON = """\
# Alice's own choices.
config:
  approval.tools.channel_read: skip  # she reads a lot
skills:
  - logbook
"""

LIMITS = f"""\
{header_line("hello_world")}
# The limits hook checks every write against these records.
records:
# Focusing quadrupole current: writable, but only within these bounds.
- address: SR:MAG:QF:01:CURRENT:SP
  min_value: 0.0
  max_value: 300.0
  writable: true
# Defocusing quadrupole current: writable, with a tighter ceiling.
- address: SR:MAG:QD:01:CURRENT:SP
  min_value: 0.0
  max_value: 250.0
  max_step: 5.0
  writable: true
  confirm: false
# Beam current: a measurement, so writes are refused outright.
- address: SR:BEAM:CURRENT
  writable: false
"""


def _line(handle: str, new: Any, kind: FileKind, old: Any = None) -> Line:
    """An accepted-shape line on ``handle``, built without a registry lookup."""
    return Line(
        id=handle,
        handle=handle,
        old=old,
        new=new,
        marks=frozenset(),
        reason="",
        drafted_by=DraftedBy.PERSON,
        state=RequesterState.SENT,
        scope=None,
        file_kind=kind,
    )


def _hunks(before: str, after: str) -> int:
    diff = difflib.unified_diff(before.splitlines(), after.splitlines(), n=0, lineterm="")
    return sum(1 for row in diff if row.startswith("@@"))


def _set(tmp_path: Path, text: str, *pairs: str) -> str:
    """The profile ``osprey set`` leaves for ``pairs``."""
    profile = tmp_path / "profile.yml"
    profile.write_text(text, encoding="utf-8")
    write_back_cli_overrides(profile, set_pairs=pairs)
    return profile.read_text(encoding="utf-8")


# -- config leaves in profile.yml ---------------------------------------------


@pytest.mark.parametrize(
    ("handle", "new", "pair"),
    [
        ("system.timezone", "America/Los_Angeles", "config.system.timezone=America/Los_Angeles"),
        ("approval.enabled", False, "config.approval.enabled=false"),
        ("approval.tools.channel_read", "skip", "config.approval.tools.channel_read=skip"),
        ("approval.tools.logbook_write", "always", "config.approval.tools.logbook_write=always"),
    ],
)
def test_a_config_leaf_lands_as_osprey_set_writes_it(
    tmp_path: Path, handle: str, new: Any, pair: str
) -> None:
    after = apply_change(PROFILE, FileKind.PROFILE, [_line(handle, new, FileKind.PROFILE)])
    assert after == _set(tmp_path, PROFILE, pair)


@pytest.mark.parametrize("text", ["true", "12"])
def test_a_text_value_is_never_read_as_yaml(text: str) -> None:
    """A string that YAML would read as a bool or a number stays a string."""
    after = apply_change(
        PROFILE, FileKind.PROFILE, [_line("system.timezone", text, FileKind.PROFILE)]
    )
    assert yaml.safe_load(after)["config"]["system.timezone"] == text


def test_one_config_key_is_one_hunk_and_keeps_comments() -> None:
    after = apply_change(
        PROFILE, FileKind.PROFILE, [_line("system.timezone", "Europe/Berlin", FileKind.PROFILE)]
    )
    assert _hunks(PROFILE, after) == 1
    assert "  # The facility's timezone.\n  system.timezone: Europe/Berlin\n" in after
    assert after.startswith("# The deployment's profile.\n")
    assert after.endswith("# The end of the profile.\n")


@pytest.mark.parametrize(
    ("text", "kind"),
    [
        pytest.param(PROFILE, FileKind.PROFILE, id="profile"),
        pytest.param(PERSON, FileKind.PERSON, id="person-file"),
    ],
)
def test_a_retired_config_spelling_is_never_written(text: str, kind: FileKind) -> None:
    with pytest.raises(BuildProfileError, match="approval.tools.execute"):
        apply_change(text, kind, [_line("approval.tools.execute", "skip", kind)])


def test_no_lines_leave_the_text_unchanged() -> None:
    assert apply_change(PROFILE, FileKind.PROFILE, []) == PROFILE
    assert apply_change(LIMITS, FileKind.LIMITS, []) == LIMITS


# -- skills and watchdogs in profile.yml --------------------------------------


def test_a_skill_turned_on_is_appended_in_one_hunk() -> None:
    after = apply_change(
        PROFILE, FileKind.PROFILE, [_line("skills:setup-mode", True, FileKind.PROFILE)]
    )
    assert yaml.safe_load(after)["skills"] == ["logbook", "channel-finder", "setup-mode"]
    assert _hunks(PROFILE, after) == 1
    assert "# Watchdogs the deployment declares.\nwatchdogs:\n" in after


def test_a_skill_turned_off_is_removed() -> None:
    after = apply_change(
        PROFILE, FileKind.PROFILE, [_line("skills:logbook", False, FileKind.PROFILE)]
    )
    assert yaml.safe_load(after)["skills"] == ["channel-finder"]
    assert _hunks(PROFILE, after) == 1


def test_a_skill_already_in_its_state_changes_nothing() -> None:
    lines = [
        _line("skills:logbook", True, FileKind.PROFILE),
        _line("skills:absent", False, FileKind.PROFILE),
    ]
    assert apply_change(PROFILE, FileKind.PROFILE, lines) == PROFILE


def test_a_profile_without_skills_gets_the_list() -> None:
    text = "name: Demo\n"
    after = apply_change(text, FileKind.PROFILE, [_line("skills:logbook", True, FileKind.PROFILE)])
    assert yaml.safe_load(after) == {"name": "Demo", "skills": ["logbook"]}


@pytest.mark.parametrize(("name", "new"), [("beam-dump", False), ("vacuum", True)])
def test_a_watchdog_switch_is_one_hunk(name: str, new: bool) -> None:
    after = apply_change(
        PROFILE, FileKind.PROFILE, [_line(f"watchdogs.{name}.enabled", new, FileKind.PROFILE)]
    )
    assert yaml.safe_load(after)["watchdogs"][name]["enabled"] is new
    assert _hunks(PROFILE, after) == 1
    assert "interval: 60" in after


def test_the_inline_comment_of_a_watchdog_switch_is_kept() -> None:
    after = apply_change(
        PROFILE, FileKind.PROFILE, [_line("watchdogs.beam-dump.enabled", False, FileKind.PROFILE)]
    )
    assert re.search(r"\n    enabled: false +# on since commissioning\n", after)


def test_config_and_handle_lines_land_together() -> None:
    lines = [
        _line("system.timezone", "Europe/Berlin", FileKind.PROFILE),
        _line("watchdogs.vacuum.enabled", True, FileKind.PROFILE),
    ]
    after = apply_change(PROFILE, FileKind.PROFILE, lines)
    data = yaml.safe_load(after)
    assert data["config"]["system.timezone"] == "Europe/Berlin"
    assert data["watchdogs"]["vacuum"]["enabled"] is True
    assert _hunks(PROFILE, after) == 2


# -- person files --------------------------------------------------------------


def test_a_person_file_is_created_from_nothing() -> None:
    lines = [
        _line("approval.tools.channel_read", "skip", FileKind.PERSON),
        _line("person-skill:logbook", True, FileKind.PERSON),
    ]
    after = apply_change("", FileKind.PERSON, lines)
    assert yaml.safe_load(after) == {
        "config": {"approval.tools.channel_read": "skip"},
        "skills": ["logbook"],
    }


def test_a_person_file_edit_keeps_comments_and_order() -> None:
    after = apply_change(
        PERSON, FileKind.PERSON, [_line("approval.tools.channel_read", "always", FileKind.PERSON)]
    )
    assert re.sub(r" +#", " #", after) == re.sub(
        r" +#", " #", PERSON.replace("channel_read: skip", "channel_read: always")
    )
    assert _hunks(PERSON, after) == 1


def test_a_person_skill_is_added_and_removed() -> None:
    on = apply_change(
        PERSON, FileKind.PERSON, [_line("person-skill:archiver", True, FileKind.PERSON)]
    )
    assert yaml.safe_load(on)["skills"] == ["logbook", "archiver"]
    assert _hunks(PERSON, on) == 1
    off = apply_change(
        PERSON, FileKind.PERSON, [_line("person-skill:logbook", False, FileKind.PERSON)]
    )
    assert yaml.safe_load(off)["skills"] == []
    assert "-logbook" not in off and "~" not in off and "!" not in off


def test_a_new_person_config_key_keeps_the_comment_above_skills() -> None:
    after = apply_change(
        PERSON, FileKind.PERSON, [_line("approval.tools.logbook_write", "skip", FileKind.PERSON)]
    )
    assert yaml.safe_load(after)["config"] == {
        "approval.tools.channel_read": "skip",
        "approval.tools.logbook_write": "skip",
    }
    assert _hunks(PERSON, after) == 1


# -- the limits file -----------------------------------------------------------

QF = "SR:MAG:QF:01:CURRENT:SP"
QD = "SR:MAG:QD:01:CURRENT:SP"
BEAM = "SR:BEAM:CURRENT"


def _records(text: str) -> dict[str, dict[str, Any]]:
    return {row["address"]: row for row in yaml.safe_load(text)["records"]}


def _without_header(text: str) -> str:
    return text.split("\n", 1)[1]


def test_an_edited_entry_keeps_unshown_fields_and_drops_the_header() -> None:
    row = {"min_value": 0.0, "max_value": 200.0, "max_step": 5.0, "writable": True}
    after = apply_change(LIMITS, FileKind.LIMITS, [_line(f"limits:{QD}", row, FileKind.LIMITS)])
    assert not after.startswith(header_line("hello_world"))
    assert after == _without_header(LIMITS).replace("max_value: 250.0", "max_value: 200.0")
    assert _records(after)[QD]["confirm"] is False


def test_a_field_set_to_none_is_removed_and_the_next_comment_stays() -> None:
    row = {
        "min_value": 0.0,
        "max_value": 250.0,
        "max_step": None,
        "writable": True,
        "confirm": None,
    }
    after = apply_change(LIMITS, FileKind.LIMITS, [_line(f"limits:{QD}", row, FileKind.LIMITS)])
    assert _records(after)[QD] == {
        "address": QD,
        "min_value": 0.0,
        "max_value": 250.0,
        "writable": True,
    }
    assert "  writable: true\n# Beam current: a measurement" in after


def test_a_field_added_to_an_entry_stays_inside_it() -> None:
    row = {"writable": False, "confirm": False}
    after = apply_change(LIMITS, FileKind.LIMITS, [_line(f"limits:{BEAM}", row, FileKind.LIMITS)])
    assert _records(after)[BEAM] == {"address": BEAM, "writable": False, "confirm": False}
    assert after.endswith("- address: SR:BEAM:CURRENT\n  writable: false\n  confirm: false\n")


def test_an_added_entry_is_appended() -> None:
    row = {"min_value": -1.0, "max_value": 1.0, "writable": True}
    after = apply_change(LIMITS, FileKind.LIMITS, [_line("limits:SR:RF:01", row, FileKind.LIMITS)])
    assert _records(after)["SR:RF:01"] == {"address": "SR:RF:01", **row}
    assert after.startswith(_without_header(LIMITS))


@pytest.mark.parametrize(
    ("address", "gone", "kept"),
    [
        (QF, "# Focusing quadrupole", ["# Defocusing quadrupole", "# Beam current"]),
        (QD, "# Defocusing quadrupole", ["# Focusing quadrupole", "# Beam current"]),
        (BEAM, "# Beam current", ["# Focusing quadrupole", "# Defocusing quadrupole"]),
    ],
)
def test_a_removed_entry_takes_its_own_comment_and_nothing_else(
    address: str, gone: str, kept: list[str]
) -> None:
    after = apply_change(
        LIMITS, FileKind.LIMITS, [_line(f"limits:{address}", None, FileKind.LIMITS)]
    )
    assert address not in _records(after)
    assert len(_records(after)) == 2
    assert gone not in after
    for comment in kept:
        assert comment in after
    assert "# The limits hook checks every write" in after
    assert _hunks(_without_header(LIMITS), after) == 1


def test_removing_the_last_entry_leaves_an_empty_list() -> None:
    text = "records:\n- address: A\n  writable: false\n"
    after = apply_change(text, FileKind.LIMITS, [_line("limits:A", None, FileKind.LIMITS)])
    assert yaml.safe_load(after) == {"records": []}


def test_a_limits_file_is_created_from_nothing() -> None:
    after = apply_change(
        "", FileKind.LIMITS, [_line("limits:A", {"writable": False}, FileKind.LIMITS)]
    )
    assert yaml.safe_load(after) == {"records": [{"address": "A", "writable": False}]}


# -- instruction text ---------------------------------------------------------

COPY = """\
---
based_on: 0123abcd
---

# Safety

Old words.
More old words.
"""

NEW_PIECE = """\
---
audience: main
read: always
description: Beamline habits.
---
Old habit.
"""


def test_a_text_line_replaces_the_body_and_keeps_the_frontmatter_bytes() -> None:
    after = apply_change(
        COPY,
        FileKind.AGENT,
        [_line("text:safety", "# Safety\n\nNew words.\nMore old words.\n", FileKind.AGENT)],
    )
    assert after == "---\nbased_on: 0123abcd\n---\n\n# Safety\n\nNew words.\nMore old words.\n"
    assert _hunks(COPY, after) == 1


def test_a_new_deployment_piece_keeps_its_own_frontmatter() -> None:
    after = apply_change(
        NEW_PIECE, FileKind.AGENT, [_line("text:beamline-habits", "New habit.\n", FileKind.AGENT)]
    )
    assert after == NEW_PIECE.replace("Old habit.\n", "New habit.\n")


def test_the_first_copy_of_a_bundled_piece_names_the_bundled_source() -> None:
    from osprey.agent_runner.build_artifacts.catalog import instruction_pieces
    from osprey.cli.templates.claude_code import _FRONTMATTER, bundled_base_fact

    after = apply_change("", FileKind.AGENT, [_line("text:safety", "Mine.\n", FileKind.AGENT)])
    hex_ = bundled_base_fact(instruction_pieces().get("safety"))
    assert after == f"---\nbased_on: {hex_}\n---\n\nMine.\n"
    assert _FRONTMATTER.sub("", after, count=1) == "Mine.\n"


def test_the_first_copy_of_the_shared_base_text_names_its_bundled_source() -> None:
    after = apply_change(
        "", FileKind.AGENT, [_line("text:web-terminal-base", "Shared.\n", FileKind.AGENT)]
    )
    assert after.startswith("---\nbased_on: ") and after.endswith("---\n\nShared.\n")


def test_a_persons_own_text_has_no_frontmatter() -> None:
    first = apply_change(
        "", FileKind.AGENT, [_line("person-text:alice", "My notes.\n", FileKind.AGENT)]
    )
    assert first == "My notes.\n"
    again = apply_change(
        first, FileKind.AGENT, [_line("person-text:alice", "Newer.\n", FileKind.AGENT)]
    )
    assert again == "Newer.\n"


# -- lines that are refused ---------------------------------------------------


@pytest.mark.parametrize(
    ("text", "file_kind", "line", "match"),
    [
        # A line lands only in its own file.
        pytest.param(
            PROFILE,
            FileKind.PROFILE,
            _line("person-skill:logbook", True, FileKind.PERSON),
            "lands in the person file, not the profile file",
            id="line-for-another-file",
        ),
        pytest.param(
            PROFILE,
            FileKind.PROFILE,
            _line("text:safety", "x\n", FileKind.AGENT),
            "lands in the agent file, not the profile file",
            id="text-line-for-another-file",
        ),
        pytest.param(
            COPY,
            FileKind.AGENT,
            _line("skills:setup-mode", True, FileKind.AGENT),
            "does not land in an instruction-text file",
            id="switch-line-in-an-instruction-text-file",
        ),
        pytest.param(
            PROFILE,
            FileKind.PROFILE,
            _line("watchdogs.ghost.enabled", True, FileKind.PROFILE),
            "`ghost` is not declared",
            id="undeclared-watchdog",
        ),
        pytest.param(
            PROFILE,
            FileKind.PROFILE,
            _line("skills:logbook", "yes", FileKind.PROFILE),
            "is switched with true or false",
            id="switch-not-true-or-false",
        ),
        pytest.param(
            LIMITS,
            FileKind.LIMITS,
            _line("limits:SR:NOPE", None, FileKind.LIMITS),
            "no entry for `SR:NOPE`",
            id="removing-an-absent-entry",
        ),
        pytest.param(
            LIMITS,
            FileKind.LIMITS,
            _line(f"limits:{QF}", {"address": QD, "writable": False}, FileKind.LIMITS),
            f"`{QF}` names another address",
            id="entry-address-disagrees-with-its-handle",
        ),
        pytest.param(
            "",
            FileKind.AGENT,
            _line("text:no-such-piece", "x\n", FileKind.AGENT),
            "`text:no-such-piece` names no piece",
            id="text-without-a-file-or-a-bundled-piece",
        ),
        pytest.param(
            COPY,
            FileKind.AGENT,
            _line("text:safety", None, FileKind.AGENT),
            "`text:safety` takes the whole text",
            id="body-no-text",
        ),
        pytest.param(
            COPY,
            FileKind.AGENT,
            _line("text:safety", ["a"], FileKind.AGENT),
            "`text:safety` takes the whole text",
            id="body-not-a-string",
        ),
        pytest.param(
            COPY,
            FileKind.AGENT,
            _line("text:safety", "---\nbased_on: ffff\n---\nBody\n", FileKind.AGENT),
            "`text:safety` opens with frontmatter",
            id="body-frontmatter",
        ),
    ],
)
def test_a_line_that_cannot_be_written_is_refused(
    text: str, file_kind: FileKind, line: Line, match: str
) -> None:
    with pytest.raises(ApplyError, match=match):
        apply_change(text, file_kind, [line])
