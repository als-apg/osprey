"""``check_approved_call`` for a confirm tool: a person's record, bound to the inputs.

A confirm tool acts outside the control system, so its check reads no write
verdict and no control target. It holds the call to the stamp the approval
hook filed when a person was asked: the tool, a person as approver, a
permission mode that asks a person, and every bound digest recomputed over
the arguments.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

from osprey.apps.sdk import ApprovalRefused, BoundState, check_approved_call
from osprey.apps.sdk._approval import input_digest
from osprey_connectors.workspace import reset_config_cache
from tests._approval_stamp_fixture import ApprovalStamps, use_stamp_dir

APP = "share"
TOOL = "propose_screen"
FULL_NAME = f"mcp__{APP}__{TOOL}"
OVER = ["draft_id", "title"]
ARGS = {"draft_id": "vacuum/overview", "title": "Vacuum overview"}
DIGEST = input_digest(ARGS, OVER)
GUIDANCE = "Ask again."


def _config(**sections: Any) -> dict[str, Any]:
    entry = {
        "prompt": "Propose {{ input.draft_id }}",
        "bind": {"input_digests": [{"field": "approved_request", "over": OVER}]},
        "errors": {"unreachable": "Try again later.", "refused": GUIDANCE},
    }
    return {
        "control_system": {"writes": "never"},
        "apps": {APP: {"confirm": {TOOL: entry}, "approval": {}}},
        **sections,
    }


@pytest.fixture
def stamps(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> ApprovalStamps:
    monkeypatch.setenv("OSPREY_APP_NAME", APP)
    monkeypatch.chdir(tmp_path)

    def write(config: dict[str, Any]) -> None:
        (tmp_path / "config.yml").write_text(yaml.safe_dump(config))
        monkeypatch.setenv("OSPREY_CONFIG", str(tmp_path / "config.yml"))
        reset_config_cache()

    write(_config())
    held = use_stamp_dir(monkeypatch, tmp_path / "stamps")
    held.write_config = write  # type: ignore[attr-defined]
    yield held
    reset_config_cache()


def _confirmed(stamps: ApprovalStamps, **fields: Any):
    fields.setdefault("approver", "human")
    fields.setdefault("permission_mode", "default")
    fields.setdefault("approved_request", DIGEST)
    return stamps.approved(FULL_NAME, **fields)


def _refused(arguments: dict[str, Any]) -> ApprovalRefused:
    with pytest.raises(ApprovalRefused) as info:
        check_approved_call(TOOL, arguments)
    return info.value


@pytest.mark.parametrize("mode", ["default", "auto"])
def test_a_confirmed_call_runs_on_a_read_only_login(stamps, mode):
    with _confirmed(stamps, permission_mode=mode):
        state = check_approved_call(TOOL, {**ARGS, "approved_request": DIGEST})

    assert state == BoundState(
        bound=True,
        approved_target=None,
        state_fields={},
        input_digests={"approved_request": DIGEST},
        approver="human",
    )


@pytest.mark.parametrize("stamped", ["complete", "warned", None])
def test_the_bound_state_says_whether_the_prompt_was_shown_whole(stamps, stamped):
    fields = {} if stamped is None else {"ask_state": stamped}
    with _confirmed(stamps, **fields):
        state = check_approved_call(TOOL, {**ARGS, "approved_request": DIGEST})
    assert state.ask_state == stamped


@pytest.mark.usefixtures("stamps")
def test_a_call_nobody_was_asked_about_is_refused():
    refused = _refused(dict(ARGS))
    assert refused.reason == "approval_missing"
    assert GUIDANCE in refused.message


@pytest.mark.parametrize(
    "approval",
    [{"enabled": False}, {"enabled": True, "default_policy": "skip"}],
    ids=["approval-off", "policy-skip"],
)
def test_no_approval_setting_lifts_the_record(stamps, approval):
    stamps.write_config(_config(approval=approval))
    assert _refused(dict(ARGS)).reason == "approval_missing"


@pytest.mark.parametrize("approver", ["write_switch", "dispatch_policy", "", None])
def test_only_a_person_answers(stamps, approver):
    with _confirmed(stamps, approver=approver):
        assert _refused(dict(ARGS)).reason == "approval_missing"


@pytest.mark.parametrize(
    "mode", ["bypassPermissions", "acceptEdits", "dontAsk", "plan", "someFutureMode", None]
)
def test_a_stamp_from_an_unprompted_mode_is_no_record(stamps, mode):
    with _confirmed(stamps, permission_mode=mode):
        assert _refused(dict(ARGS)).reason == "approval_missing"


def test_a_stamp_the_switch_position_decided_is_no_record(stamps):
    with _confirmed(stamps, position="allowed"):
        assert _refused(dict(ARGS)).reason == "approval_missing"


def test_a_stamp_for_another_tool_is_no_record(stamps):
    with stamps.approved("mcp__share__other", permission_mode="default", approved_request=DIGEST):
        assert _refused(dict(ARGS)).reason == "approval_missing"


def test_arguments_other_than_the_ones_shown_are_refused(stamps):
    with _confirmed(stamps):
        refused = _refused({**ARGS, "title": "Something else"})
    assert refused.reason == "approval_missing"
    assert "`approved_request` differs" in refused.message


def test_a_digest_the_agent_sends_is_never_trusted(stamps):
    other = input_digest({**ARGS, "title": "Something else"}, OVER)
    with _confirmed(stamps, approved_request=other):
        refused = _refused({**ARGS, "approved_request": other})
    assert "`approved_request` differs" in refused.message


def test_a_call_missing_a_bound_argument_is_refused(stamps):
    with _confirmed(stamps):
        assert _refused({"draft_id": "vacuum/overview"}).reason == "approval_missing"


def test_a_declaration_that_binds_state_is_refused(stamps):
    config = _config()
    config["apps"][APP]["confirm"][TOOL]["bind"]["state_fields"] = [
        {"field": "approved_x", "key": "x"}
    ]
    stamps.write_config(config)
    with _confirmed(stamps):
        assert _refused(dict(ARGS)).reason == "approval_config_invalid"


def test_a_tool_the_render_does_not_offer_is_refused(stamps):
    stamps.write_config({"control_system": {"writes": "never"}, "apps": {APP: {}}})
    with _confirmed(stamps):
        assert _refused(dict(ARGS)).reason == "not_offered"
