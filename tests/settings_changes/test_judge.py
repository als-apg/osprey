"""The change judge: which change lines are refused, by which fault, everywhere alike.

Unit cases judge hand-built lines against hand-built :class:`ChangeFacts`. The
parity cases build the checked-in person-layer deployment for real, read the
access level's render through the settings page's own reader, and judge each
line against it, beside the same change written as a person file and judged by
the build's rules and by ``osprey validate``: the same input fires the same
fault in all three.
"""

from __future__ import annotations

import dataclasses
import re
import shutil
from collections.abc import Iterator
from pathlib import Path
from types import MappingProxyType
from typing import Any

import pytest
import yaml
from click.testing import CliRunner

from osprey import settings_registry
from osprey.settings_changes.handles import FileKind
from osprey.settings_changes.judge import (
    LIMITS_MODE,
    SOURCES_FIELD,
    ChangeFacts,
    Fault,
    PieceFact,
    Refusal,
    conflict_key,
    judge_at_accept,
    judge_change,
    judge_line_registry,
    left_by_accept_all,
    needs_typed_name,
    person_choice_registry_fault,
    person_file_possible,
    refusal_of_verdict,
    row_refusal,
    verdict_of,
)
from osprey.settings_changes.model import DraftedBy, Line, RequesterState
from osprey.settings_registry import packaged_manifest_path

CLI_FIXTURES = Path(__file__).resolve().parents[1] / "cli" / "fixtures" / "person_layer"
PROJECT = "pl"
LOGIN = "alice"
ADMIN = "boss"


@pytest.fixture(scope="module")
def reg() -> Iterator[settings_registry.SettingsRegistry]:
    settings_registry.registry.cache_clear()
    try:
        yield settings_registry.registry()
    finally:
        settings_registry.registry.cache_clear()


@pytest.fixture(scope="module")
def fault_copy() -> dict[str, str]:
    manifest = yaml.safe_load(packaged_manifest_path().read_text(encoding="utf-8"))
    return dict(manifest["change_copy"]["faults"])


def _line(handle: str, old: Any, new: Any, **fields: Any) -> Line:
    line = Line.draft(handle, old, new, by=DraftedBy.PERSON)
    return dataclasses.replace(line, **fields) if fields else line


def _raw_line(handle: str, old: Any, new: Any, file_kind: FileKind, **fields: Any) -> Line:
    """A line no draft would build: its file and scope stated, not derived."""
    return Line(
        id=handle,
        handle=handle,
        old=old,
        new=new,
        marks=frozenset(),
        reason="",
        drafted_by=DraftedBy.PERSON,
        state=RequesterState.DRAFT,
        scope=fields.pop("scope", None),
        file_kind=file_kind,
        **fields,
    )


def _line_id(value: Any) -> str | None:
    """A table id for a line, its target and change; pytest names every other value."""
    return f"{value.handle}:{value.old}->{value.new}" if isinstance(value, Line) else None


def _facts(**fields: Any) -> ChangeFacts:
    """A login that can keep a person file, serving ``channel_read``, approval on."""
    base: dict[str, Any] = {
        "config": MappingProxyType({"approval": MappingProxyType({"enabled": True})}),
        "served_tools": frozenset({"channel_read", "archiver_read"}),
        "governed_tools": frozenset({"ramp_supply"}),
        "skills": frozenset({"diagnose"}),
        "watchdogs_on": frozenset({"beam"}),
        "watchdogs_off": frozenset({"vacuum"}),
        "turn_state_hook": True,
        "on_roster": True,
        "setup_door": True,
        "admins": frozenset({ADMIN}),
    }
    base.update(fields)
    return ChangeFacts(**base)


def _fault(refusal: Refusal | None) -> str | None:
    return None if refusal is None else refusal.fault_id.value


# --- the fault table and its page copy ---------------------------------------


def test_every_fault_has_page_copy_and_nothing_else_does(fault_copy) -> None:
    assert {fault.value for fault in Fault} == set(fault_copy)
    assert all(sentence.endswith(".") for sentence in fault_copy.values())


def test_page_copy_names_no_config_key_and_no_file(fault_copy, reg) -> None:
    keys = {dotted for dotted in reg.keys if "." in dotted}
    for fault_id, text in fault_copy.items():
        assert not any(key in text for key in keys), fault_id
        assert not re.search(r"\b[a-z_]+\.[a-z_]+\b", text), (fault_id, text)
        assert not re.search(r"\.(ya?ml|json|md)\b|users/|tiers/|`", text), (fault_id, text)


def test_a_verdict_round_trips_as_json() -> None:
    refusal = Refusal(Fault.NOT_AN_ACTION, {"tool": "x", "close": None})
    assert refusal_of_verdict(verdict_of(refusal)) == refusal
    assert refusal_of_verdict(verdict_of(None)) is None
    assert refusal_of_verdict(None) is None
    assert _fault(refusal_of_verdict({"fault_id": "no-such-fault"})) == "not_proposable"
    assert _fault(refusal_of_verdict("garbage")) == "not_proposable"


# --- forbidden values --------------------------------------------------------


@pytest.mark.parametrize(
    ("line", "fault"),
    [
        (
            _raw_line("control_system.limits_checking.enabled", True, False, FileKind.PROFILE),
            "limits_off",
        ),
        (
            _raw_line(
                "control_system.connector.epics.limits_checking.enabled",
                True,
                False,
                FileKind.PROFILE,
            ),
            "limits_off",
        ),
        (_raw_line("control_system.limits_checking", {}, {}, FileKind.PROFILE), "bulk_limits"),
        (_raw_line("limits:SR:*", None, {"writable": False}, FileKind.LIMITS), "bulk_limits"),
        (_raw_line("limits:A,B", None, {"writable": False}, FileKind.LIMITS), "bulk_limits"),
        (_line("approval.tools.setup_patch", "always", "skip"), "settings_editing_unasked"),
        (_line("approval.tools.setup_patch", "skip", "always"), "settings_editing_unasked"),
    ],
)
def test_forbidden_values_are_refused(reg, line: Line, fault: str) -> None:
    assert _fault(judge_line_registry(reg, line)) == fault
    assert _fault(judge_change(reg, _facts(), LOGIN, line)) == fault


# --- lines the registry alone refuses or passes ------------------------------


@pytest.mark.parametrize(
    ("line", "fault"),
    [
        # Not forbidden; the row is simply not one the page offers.
        (
            _raw_line("control_system.limits_checking.enabled", False, True, FileKind.PROFILE),
            "not_proposable",
        ),
        # Rows the page does not offer.
        (_line("system.timezone", "UTC", "Europe/Berlin"), "not_proposable"),
        (_raw_line("no.such.setting", 1, 2, FileKind.PROFILE), "not_proposable"),
        (_raw_line("control_system.writes", "off", "allowed", FileKind.PROFILE), "not_proposable"),
        # Retired spellings.
        (
            _raw_line("control_system.writes_enabled", None, True, FileKind.PROFILE),
            "retired_spelling",
        ),
        (
            _raw_line("control_system.write_tools", None, ["mcp__site__push"], FileKind.PROFILE),
            "retired_spelling",
        ),
        (_raw_line("approval.tools.execute", None, "skip", FileKind.PROFILE), "retired_spelling"),
        (
            _raw_line(
                "modules.web_terminals.users",
                None,
                [{"name": "bob", "persona": "readonly"}],  # retired-spelling
                FileKind.PROFILE,
            ),
            "retired_spelling",
        ),
        # Values outside the domain.
        (_line("code_review.level", "block", "warn"), "not_in_domain"),
        (_line("code_review.time_limit", 60.0, "soon"), "not_in_domain"),
        (_line("code_review.time_limit", 60.0, True), "not_in_domain"),
        (_line("code_review.enabled", True, "no"), "not_in_domain"),
        (_line("code_review.modes", ["readwrite"], "readonly"), "not_in_domain"),
        (_line("skills:diagnose", False, "on"), "not_in_domain"),
        (_line("watchdogs.beam.enabled", True, 0), "not_in_domain"),
        (_raw_line("limits:SR:RF:01", None, {"speed": 3}, FileKind.LIMITS), "not_in_domain"),
        (
            _raw_line("limits:SR:RF:01", None, {"max_value": "high"}, FileKind.LIMITS),
            "not_in_domain",
        ),
        (_raw_line("limits:SR:RF:01", None, [1, 2], FileKind.LIMITS), "not_in_domain"),
        (_line("text:safety", {"a": 1}, "New words."), "not_in_domain"),
        # A value equal to the one seen.
        (_line("code_review.level", "block", "block"), "value_unchanged"),
        (_line("text:safety", "Same words.", "Same words."), "value_unchanged"),
        # A line in a file its target does not land in.
        (_line("code_review.level", "block", "flag", file_kind=FileKind.PERSON), "not_per_login"),
        (_line("skills:diagnose", False, True, file_kind=FileKind.PERSON), "not_per_login"),
        (_raw_line("text:safety", "Old words.", "New words.", FileKind.PROFILE), "not_proposable"),
        (_raw_line("text:safety", "Old words.", "New words.", FileKind.PERSON), "not_per_login"),
        (
            _raw_line("person-text:alice", "Old words.", "New words.", FileKind.PERSON),
            "not_per_login",
        ),
        # A person skill is an OSPREY library skill; a name that spells a removal is refused.
        (_line("person-skill:skills/own", False, True), "skill_not_shipped"),
        (_line("person-skill:-diagnose", False, True), "skill_turned_off_per_login"),
        # A person's own piece is never a text target.
        (_line("text:person-alice", "x", "y"), "text_person_owned"),
    ],
    ids=_line_id,
)
def test_a_line_the_registry_refuses(reg, line: Line, fault: str) -> None:
    assert _fault(judge_line_registry(reg, line)) == fault


@pytest.mark.parametrize(
    "line",
    [
        _line("code_review.level", "block", "flag"),
        _line("code_review.modes", ["readwrite"], ["readwrite", "readonly"]),
        _line("code_review.time_limit", 60.0, 30),
        _line("approval.tools.channel_read", "always", "skip"),
        _line("approval.tools.any_app_tool", "always", "skip"),
        _raw_line("limits:SR:RF:01", None, {"max_value": 3.0, "confirm": True}, FileKind.LIMITS),
        _raw_line("limits:SR:RF:01", {"writable": True}, None, FileKind.LIMITS),
        _line("watchdogs.vacuum.enabled", False, True),
        _line("person-skill:session-report", False, True),
    ],
)
def test_proposable_lines_pass_the_registry(reg, line: Line) -> None:
    assert judge_line_registry(reg, line) is None


# --- per-login lines ---------------------------------------------------------


@pytest.mark.parametrize("value", ["selective", "ask", "never", True])
def test_a_per_login_choice_is_always_skip_or_refuse(reg, value: Any) -> None:
    line = _line("approval.tools.channel_read", "always", value)
    assert line.file_kind is FileKind.PERSON
    assert _fault(judge_line_registry(reg, line)) == "per_login_choice"


@pytest.mark.parametrize(("old", "new"), [("always", "refuse"), ("refuse", "skip")])
def test_never_runs_is_a_per_login_choice(reg, old: str, new: str) -> None:
    line = _line("approval.tools.channel_read", old, new)
    assert line.file_kind is FileKind.PERSON
    assert judge_line_registry(reg, line) is None
    assert person_choice_registry_fault(reg, "approval.tools.channel_read", new) is None


@pytest.mark.parametrize(
    "facts",
    [
        _facts(shared_login=True),
        _facts(sign_in_decides_level=True),
        _facts(on_roster=False),
    ],
    ids=["shared", "sign-in-decides", "not-on-roster"],
)
@pytest.mark.parametrize(
    "line",
    [
        _line("approval.tools.channel_read", "always", "skip"),
        _line("person-skill:session-report", False, True),
    ],
    ids=["choice", "skill"],
)
def test_a_login_without_a_person_file_has_no_per_login_lines(reg, facts, line) -> None:
    assert not person_file_possible(facts)
    assert _fault(judge_change(reg, facts, LOGIN, line)) == "no_person_file"
    assert _fault(row_refusal(reg, facts, LOGIN, line.handle)) == "no_person_file"


@pytest.mark.parametrize(
    ("facts", "tool", "fault"),
    [
        (_facts(), "ramp_supply", "follows_write_switch"),
        (
            _facts(config=MappingProxyType({"approval": {"enabled": False}})),
            "channel_read",
            "approval_off",
        ),
        (_facts(), "channel_reed", "not_an_action"),
        (_facts(), "channel_read", None),
    ],
)
def test_a_per_login_choice_follows_the_access_level(reg, facts, tool, fault) -> None:
    line = _line(f"approval.tools.{tool}", "always", "skip")
    refusal = judge_change(reg, facts, LOGIN, line)
    assert _fault(refusal) == fault
    if fault == "not_an_action":
        assert refusal.params["close"] == "channel_read"


# --- skills, watchdogs, limits -----------------------------------------------


#: A login whose own person file turned ``session-report`` on.
OWN_SKILL = _facts(
    skills=frozenset({"diagnose", "session-report"}),
    person_skills=frozenset({"session-report"}),
)
#: A login whose access level's file sets the ``channel_read`` choice.
TIER_CHOICE = _facts(sources=MappingProxyType({"approval.tools.channel_read": ("tiers/x.yml:2",)}))


@pytest.mark.parametrize(
    ("facts", "login", "handle", "old", "new", "fault"),
    [
        # Rows for every login stay open to a shared login.
        (_facts(shared_login=True), LOGIN, "code_review.level", "block", "flag", None),
        # A limits entry is judged on its own.
        (
            _facts(shared_login=True),
            LOGIN,
            "limits:SR:RF:01",
            {"writable": True},
            {"writable": False},
            None,
        ),
        # A skill for every login is the admins' to propose.
        (_facts(), LOGIN, "skills:diagnose", True, False, "not_proposable"),
        (_facts(), ADMIN, "skills:diagnose", True, False, None),
        # A person takes back only a skill of their own, and turns on only what is shipped.
        (OWN_SKILL, LOGIN, "person-skill:session-report", True, False, None),
        (OWN_SKILL, LOGIN, "person-skill:diagnose", True, False, "skill_turned_off_per_login"),
        (OWN_SKILL, LOGIN, "person-skill:no-such-skill", False, True, "skill_not_shipped"),
        # The settings-editing skill needs the setup door.
        (
            _facts(setup_door=False),
            LOGIN,
            "person-skill:setup-mode",
            False,
            True,
            "skill_no_setup_door",
        ),
        (_facts(setup_door=True), LOGIN, "person-skill:setup-mode", False, True, None),
        # A watchdog turned on needs the turn-state hook; turned off it does not.
        (
            _facts(turn_state_hook=False),
            LOGIN,
            "watchdogs.vacuum.enabled",
            False,
            True,
            "watchdog_on",
        ),
        (_facts(turn_state_hook=True), LOGIN, "watchdogs.vacuum.enabled", False, True, None),
        (_facts(turn_state_hook=False), LOGIN, "watchdogs.beam.enabled", True, False, None),
        (_facts(), LOGIN, "watchdogs.ghost.enabled", False, True, "not_proposable"),
        # A per-login line is never shadowed by its access level.
        (TIER_CHOICE, LOGIN, "approval.tools.channel_read", "always", "skip", None),
    ],
    ids=[
        "shared-login-row-for-every-login",
        "shared-login-limits-entry",
        "skill-for-every-login-by-a-login",
        "skill-for-every-login-by-an-admin",
        "own-skill-off",
        "access-level-skill-off",
        "unshipped-skill-on",
        "setup-skill-without-the-setup-door",
        "setup-skill-with-the-setup-door",
        "watchdog-on-without-the-turn-state-hook",
        "watchdog-on-with-the-turn-state-hook",
        "watchdog-off-without-the-turn-state-hook",
        "unknown-watchdog",
        "per-login-choice-under-an-access-level-row",
    ],
)
def test_a_line_is_judged_against_the_logins_render(
    reg, facts: ChangeFacts, login: str, handle: str, old: Any, new: Any, fault: str | None
) -> None:
    assert _fault(judge_change(reg, facts, login, _line(handle, old, new))) == fault


# --- the tier row and the limits mode ----------------------------------------


@pytest.mark.parametrize(
    ("sources", "connector_keys", "fault"),
    [
        (("tiers/ops.yml:3",), (), "set_by_access_level"),
        (("profile.yml:4",), (), None),
        ((), (), None),
        ((), ("control_system.connector.epics.limits_checking.mode",), "not_proposable"),
    ],
)
def test_the_limits_mode_row(reg, sources, connector_keys, fault) -> None:
    facts = _facts(
        sources=MappingProxyType({LIMITS_MODE: sources}), limits_mode_keys=connector_keys
    )
    line = _line(LIMITS_MODE, "exclusive", "optional")
    assert _fault(judge_change(reg, facts, LOGIN, line)) == fault
    assert _fault(row_refusal(reg, facts, LOGIN, LIMITS_MODE)) == fault


# --- at accept -----------------------------------------------------------------


def _sent(line: Line, verdict: Refusal | None, sources: tuple[str, ...] = ()) -> Line:
    return dataclasses.replace(
        line,
        state=RequesterState.SENT,
        send_verdict=verdict_of(verdict),
        source_fact={SOURCES_FIELD: list(sources)},
    )


def test_accept_never_reads_the_admins_render(reg, monkeypatch) -> None:
    from osprey.interfaces.web_terminal.settings_page import render_reader

    def refuse(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("judge_at_accept read a render")

    monkeypatch.setattr(render_reader, "read_render", refuse)
    monkeypatch.setattr(render_reader, "change_facts", refuse)
    # A tool only the sender's access level serves: the admin's render could
    # not say so, and is not asked.
    line = _sent(_line("approval.tools.only_alice_serves", "always", "skip"), None)
    assert judge_at_accept(reg, line) is None
    refused = _sent(line, Refusal(Fault.NOT_AN_ACTION, {"tool": "only_alice_serves"}))
    assert _fault(judge_at_accept(reg, refused)) == "not_an_action"


def test_accept_runs_the_registry_checks_again(reg) -> None:
    line = _sent(_line("approval.tools.channel_read", "always", "selective"), None)
    assert _fault(judge_at_accept(reg, line)) == "per_login_choice"


def test_accept_checks_the_tier_row_of_the_recorded_source_fact(reg) -> None:
    line = _line(LIMITS_MODE, "exclusive", "optional")
    assert _fault(judge_at_accept(reg, _sent(line, None, ("tiers/ops.yml:3",)))) == (
        "set_by_access_level"
    )
    assert judge_at_accept(reg, _sent(line, None, ("profile.yml:9",))) is None


@pytest.mark.parametrize(
    ("line", "typed"),
    [
        (_line("code_review.enabled", True, False, marks=frozenset({"loosens"})), True),
        (_line("code_review.enabled", False, True, marks=frozenset({"tightens"})), False),
        (_line("code_review.level", "block", "flag"), False),
        (_raw_line("limits:SR:RF:01", {"writable": True}, None, FileKind.LIMITS), True),
        (
            _raw_line("limits:SR:RF:01", {"writable": True}, {"writable": False}, FileKind.LIMITS),
            False,
        ),
        # Of the instruction pieces, only a safety piece.
        (_line("text:safety", "Old words.", "New words."), True),
        (_line("text:control-system-safety", "Old words.", "New words."), True),
        (_line("text:opcua-safety", "Old words.", "New words."), True),
        (_line("text:task-habits", "Old words.", "New words."), False),
        (_line("text:beamline-notes", "Old words.", "New words."), False),
        (_line("person-text:alice", "Old words.", "New words."), False),
    ],
    ids=_line_id,
)
def test_a_strict_loosening_or_a_safety_piece_needs_the_name_typed_at_accept(
    reg, line: Line, typed: bool
) -> None:
    assert needs_typed_name(reg, line) is typed


# --- instruction text -----------------------------------------------------------

#: The largest text body a line may carry, in bytes of UTF-8.
TEXT_LIMIT = 256 * 1024


def _pieces() -> MappingProxyType:
    return MappingProxyType(
        {
            "safety": PieceFact(kind="authored", owner="osprey", safety=True),
            "task-habits": PieceFact(kind="authored", owner="osprey"),
            "beamline-notes": PieceFact(kind="authored", owner="deployment"),
            "timezone": PieceFact(kind="generated", owner="osprey", settings=("timezone",)),
            "person-alice": PieceFact(kind="authored", owner="person:alice"),
            "own-notes": PieceFact(kind="authored", owner="person"),
        }
    )


@pytest.mark.parametrize(
    "line",
    [
        _line("text:safety", "Old words.", "New words."),
        _line("text:beamline-notes", None, "A first text for a new piece."),
        _line("text:task-habits", "x", "Braces {in prose} and {facility_name} stay legal."),
        _line("text:task-habits", "x", "a" * TEXT_LIMIT),
        _line("person-text:alice", None, "My own notes."),
    ],
    ids=["bundled", "new-piece", "braces", "at-limit", "person-text"],
)
def test_a_whole_authored_body_passes_the_registry(reg, line: Line) -> None:
    assert line.file_kind is FileKind.AGENT and line.reason == ""
    assert judge_line_registry(reg, line) is None


@pytest.mark.parametrize("handle", ["text:safety", "person-text:alice"])
@pytest.mark.parametrize(
    ("new", "fault"),
    [
        ("", "text_empty"),
        ("  \n\t\n", "text_empty"),
        (None, "not_in_domain"),
        (True, "not_in_domain"),
        (5, "not_in_domain"),
        (["a list"], "not_in_domain"),
        ("a" * (TEXT_LIMIT + 1), "text_too_long"),
        # Two bytes each in UTF-8: under the limit in characters, over it in bytes.
        ("é" * (TEXT_LIMIT // 2 + 1), "text_too_long"),
        ("Hello {{ name }}.", "text_not_authored"),
        ("{% if x %}on{% endif %}", "text_not_authored"),
        ("{# a note #}", "text_not_authored"),
        ("---\nbased_on: abc\n---\n\nThe body.", "text_frontmatter"),
    ],
    ids=[
        "empty",
        "blank",
        "none",
        "bool",
        "int",
        "list",
        "over-limit",
        "over-limit-bytes",
        "jinja-expression",
        "jinja-block",
        "jinja-comment",
        "frontmatter",
    ],
)
def test_a_text_value_outside_its_domain_is_refused(reg, handle: str, new: Any, fault: str) -> None:
    assert _fault(judge_line_registry(reg, _line(handle, "Old words.", new))) == fault


@pytest.mark.parametrize(
    "handle",
    [
        "text:../secrets",
        "text:Safety",
        "text:safety/frontmatter",
        "text:safety.based_on",
        "person-text:../alice",
        "person-text:a/b",
        "person-text:.",
    ],
)
def test_a_text_target_that_names_no_piece_or_login_is_refused(reg, handle: str) -> None:
    line = _line(handle, "Old words.", "New words.")
    assert _fault(judge_line_registry(reg, line)) == "not_proposable"


def test_a_generated_piece_is_refused_naming_its_settings(reg) -> None:
    refusal = judge_line_registry(reg, _line("text:target-roster", "x", "y"))
    assert _fault(refusal) == "text_generated"
    assert refusal.params["settings"] == ["writes_tier", "target_switch_enabled"]


@pytest.mark.parametrize(
    ("target", "fault"),
    [
        ("text:safety", None),
        ("text:task-habits", None),
        ("text:beamline-notes", None),
        ("text:timezone", "text_generated"),
        ("text:person-alice", "text_person_owned"),
        # Its name does not say it is a person's own; its owner does.
        ("text:own-notes", "text_person_owned"),
        ("text:not-in-this-render", "not_proposable"),
        ("person-text:alice", None),
        ("person-text:bob", "text_person_owned"),
    ],
)
def test_text_rows_for_a_login(reg, target: str, fault: str | None) -> None:
    # Not an admin: every login may ask for a text change.
    facts = _facts(pieces=_pieces())
    assert _fault(row_refusal(reg, facts, LOGIN, target)) == fault


def test_a_login_without_a_person_file_has_no_text_of_its_own(reg) -> None:
    facts = _facts(pieces=_pieces(), shared_login=True)
    assert _fault(row_refusal(reg, facts, LOGIN, "person-text:alice")) == "no_person_file"
    assert row_refusal(reg, facts, LOGIN, "text:safety") is None


def test_a_text_line_is_judged_end_to_end_with_no_reason(reg) -> None:
    facts = _facts(pieces=_pieces())
    for line in (
        _line("text:safety", "Old words.", "New words."),
        _line("person-text:alice", "Old.", "New."),
    ):
        assert line.reason == ""
        assert judge_change(reg, facts, LOGIN, line) is None
        assert judge_at_accept(reg, _sent(line, None)) is None
    generated = _line("text:timezone", "x", "y")
    assert _fault(judge_change(reg, facts, LOGIN, generated)) == "text_generated"


# ``marks`` replaces the line's own marks; ``None`` keeps them.
@pytest.mark.parametrize(
    ("line", "marks", "left"),
    [
        pytest.param(_line("text:task-habits", "Old.", "New."), None, True, id="text"),
        pytest.param(_line("person-text:alice", "Old.", "New."), None, True, id="person-text"),
        pytest.param(_line("code_review.level", "block", "flag"), None, False, id="unmarked"),
        pytest.param(
            _line("code_review.level", "block", "flag"),
            frozenset({"loosens"}),
            True,
            id="unmarked-recomputed-as-loosening",
        ),
        pytest.param(
            _line("code_review.enabled", True, False, marks=frozenset({"loosens"})),
            None,
            True,
            id="loosening",
        ),
        pytest.param(
            _line("code_review.enabled", True, False, marks=frozenset({"loosens"})),
            frozenset(),
            False,
            id="loosening-recomputed-as-unmarked",
        ),
    ],
)
def test_accept_all_leaves_loosening_lines_and_every_text_line(
    reg, line: Line, marks: frozenset[str] | None, left: bool
) -> None:
    assert left_by_accept_all(reg, line, marks) is left


def test_text_lines_conflict_per_piece() -> None:
    line = _line("text:safety", "Old.", "New.")
    assert conflict_key(line, "alice") == conflict_key(line, "bob") == ("agent", "text:safety")
    assert conflict_key(line, "alice") != conflict_key(_line("text:task-habits", "a", "b"), "alice")


# --- the conflict key ---------------------------------------------------------


def test_per_login_lines_of_different_logins_never_conflict() -> None:
    line = _line("approval.tools.channel_read", "always", "skip")
    assert conflict_key(line, "alice") != conflict_key(line, "bob")
    shared = _line("code_review.level", "block", "flag")
    assert conflict_key(shared, "alice") == conflict_key(shared, "bob")
    assert conflict_key(shared, "alice") == ("profile", "code_review.level")


# --- parity with the build and osprey validate --------------------------------


def _build(repo: Path) -> None:
    from tests._builds import run_build

    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("OSPREY_CANOPY_PAYLOAD_CHECK", "0")
        result = run_build(repo)
    assert result.exit_code == 0, result.output


#: The extra access levels of the parity deployment, beside the fixture's own.
EXTRA_TIERS = {
    "open": "name: Open\nconfig:\n  approval.enabled: false\n",
    "locked": "name: Locked\nconfig:\n  claude_code.permissions.deny:\n"
    "    - mcp__osprey_workspace__setup_patch\n",
}


@pytest.fixture(scope="module")
def parity_repo(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The person-layer deployment, built, with no person file yet."""
    repo = tmp_path_factory.mktemp("judge-parity") / PROJECT
    shutil.copytree(CLI_FIXTURES, repo)
    for stem, text in EXTRA_TIERS.items():
        (repo / "tiers" / f"{stem}.yml").write_text(text, encoding="utf-8")
    _build(repo)
    return repo


def _judge_facts(repo: Path, tier: str) -> ChangeFacts:
    from osprey.interfaces.web_terminal.settings_page.render_reader import (
        change_facts,
        read_render,
    )

    render = read_render(repo / "build" / f"{PROJECT}-{tier}")
    return change_facts(render, LOGIN, {"OSPREY_SETTINGS_ADMINS": ADMIN})


def _build_faults(repo: Path, tier: str, person_text: str) -> list[Any]:
    from osprey.cli.build_profile_load import load_person_document
    from osprey.cli.build_profile_person import access_level_profile, person_layer_faults

    path = repo / "users" / f"{LOGIN}.yml"
    path.parent.mkdir(exist_ok=True)
    path.write_text(person_text, encoding="utf-8")
    try:
        return person_layer_faults(
            load_person_document(path),
            tier_render=access_level_profile(repo, repo / "tiers" / f"{tier}.yml", ()),
            card={"name": LOGIN, "index": 0, "tier": tier},
            registry=settings_registry.registry(),
        )
    finally:
        path.unlink()


#: (access level, person file, the same change as a line, the fault both fire).
PARITY_CASES = [
    (
        "readonly",
        "config:\n  approval.tools.channel_read: selective\n",
        ("approval.tools.channel_read", "skip", "selective"),
        "per_login_choice",
    ),
    (
        "readonly",
        "config:\n  approval.tools.channel_reed: skip\n",
        ("approval.tools.channel_reed", "always", "skip"),
        "not_an_action",
    ),
    (
        "readonly",
        "config:\n  approval.tools.setup_patch: skip\n",
        ("approval.tools.setup_patch", "always", "skip"),
        "settings_editing_unasked",
    ),
    (
        "readonly",
        "config:\n  approval.tools.channel_read: always\n",
        ("approval.tools.channel_read", "skip", "always"),
        None,
    ),
    (
        "open",
        "config:\n  approval.tools.channel_read: always\n",
        ("approval.tools.channel_read", "skip", "always"),
        "approval_off",
    ),
    (
        "readonly",
        "skills:\n  - no-such-skill\n",
        ("person-skill:no-such-skill", False, True),
        "skill_not_shipped",
    ),
    (
        "readonly",
        "skills:\n  - -diagnose\n",
        ("person-skill:diagnose", True, False),
        "skill_turned_off_per_login",
    ),
    (
        "locked",
        "skills:\n  - setup-mode\n",
        ("person-skill:setup-mode", False, True),
        "skill_no_setup_door",
    ),
    (
        "readonly",
        "skills:\n  - session-report\n",
        ("person-skill:session-report", False, True),
        None,
    ),
]


@pytest.mark.parametrize(
    ("tier", "person_text", "change", "fault"),
    PARITY_CASES,
    ids=[f"{case[0]}-{case[3]}" for case in PARITY_CASES],
)
def test_build_validate_and_judge_fire_the_same_fault(
    parity_repo: Path, reg, tier: str, person_text: str, change: tuple, fault: str | None
) -> None:
    from osprey.cli.validate_cmd import validate

    build = _build_faults(parity_repo, tier, person_text)
    assert [item.refusal.fault_id.value for item in build] == ([] if fault is None else [fault])

    handle, old, new = change
    judged = judge_change(reg, _judge_facts(parity_repo, tier), LOGIN, _line(handle, old, new))
    assert _fault(judged) == fault

    if build:
        # validate prints the build's own sentence for the fault, with alice
        # bound to this access level.
        repo = parity_repo.parent / f"validate-{tier}-{fault}"
        shutil.copytree(parity_repo, repo, ignore=shutil.ignore_patterns("build"))
        profile = repo / "profile.yml"
        profile.write_text(
            profile.read_text(encoding="utf-8").replace(
                f"{{name: {LOGIN}, index: 0, tier: readonly}}",
                f"{{name: {LOGIN}, index: 0, tier: {tier}}}",
            ),
            encoding="utf-8",
        )
        (repo / "users").mkdir(exist_ok=True)
        (repo / "users" / f"{LOGIN}.yml").write_text(person_text, encoding="utf-8")
        result = CliRunner().invoke(validate, [str(repo)])
        flat = " ".join(result.output.split())
        assert result.exit_code == 2, result.output
        for item in build:
            assert " ".join(item.sentence.split()) in flat


def test_change_facts_read_the_login_from_its_render(parity_repo: Path) -> None:
    from osprey.interfaces.web_terminal.settings_page.render_reader import (
        change_facts,
        read_render,
    )

    render = read_render(parity_repo / "build" / f"{PROJECT}-readonly")
    facts = change_facts(render, LOGIN, {"OSPREY_SETTINGS_ADMINS": f"{ADMIN}, carol"})
    assert facts.admins == frozenset({ADMIN, "carol"})
    assert facts.on_roster and not facts.shared_login and not facts.sign_in_decides_level
    assert person_file_possible(facts)
    assert "channel_read" in facts.served_tools
    assert not any(tool.startswith("mcp__") for tool in facts.served_tools | facts.governed_tools)
    settings = (render.render_dir / ".claude" / "settings.json").read_text(encoding="utf-8")
    assert facts.turn_state_hook == ("osprey_turn_state.py" in settings)
    assert facts.setup_door
    safety = facts.pieces["safety"]
    assert (safety.kind, safety.owner, safety.safety) == ("authored", "osprey", True)
    assert facts.pieces["timezone"].kind == "authored"
    assert facts.pieces["target-roster"].kind == "generated"

    stranger = change_facts(render, "nobody", {})
    assert not stranger.on_roster and not person_file_possible(stranger)
    assert stranger.admins == frozenset()

    web = dict(render.config["modules"]["web_terminals"])
    cards = [dict(card) for card in web["users"]]
    cards[0]["access"] = "any"
    shared = dataclasses.replace(
        render, config={**render.config, "modules": {"web_terminals": {**web, "users": cards}}}
    )
    assert change_facts(shared, LOGIN, {}).shared_login

    connectors = {"control_system": {"connector": {"epics": {"limits_checking": {"mode": "x"}}}}}
    pinned = dataclasses.replace(render, config={**render.config, **connectors})
    assert change_facts(pinned, LOGIN, {}).limits_mode_keys == (
        "control_system.connector.epics.limits_checking.mode",
    )
