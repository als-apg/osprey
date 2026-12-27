"""The change-proposals service: who may call it, what it admits, what it opens.

Every case seeds a real request store under ``tmp_path`` through the store's
own writers (as the terminals would), hands the service a fake forge holding a
real deployment at base, and calls the routes through the deployment's gate.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

import osprey.interfaces.change_proposals as package
from osprey.interfaces.change_proposals import app as service
from osprey.interfaces.change_proposals.base import Place, fetch_tree
from osprey.interfaces.change_proposals.prepare import Budget
from osprey.interfaces.common_middleware import OPERATOR_SECRET_HEADER
from osprey.interfaces.web_auth import WebCredentials
from osprey.settings_changes.model import UNCHECKED, DraftedBy, Line
from osprey.settings_changes.store import (
    ADMINS_ENV,
    CHANGES_DIR,
    STORE_ROOT_ENV,
    RequestStore,
)
from tests.interfaces.change_proposals.fakes import FakeForge

# These tests are about whom the gate names, so they present their own credential.
pytestmark = pytest.mark.no_auth_seam

ADMIN = "carol"
SECRET = "login-secret-" + "s" * 32
HEADERS = {OPERATOR_SECRET_HEADER: SECRET}
BRANCH = "settings/req-1"
SINCE = "2026-12-08T10:00:00+00:00"

PROFILE = """\
extends: hello-world
name: Proposals Fixture
project_name: pf
skills:
  - site-notes
config:
  modules.web_terminals.enabled: true
  modules.web_terminals.image_source: local
  modules.web_terminals.default_tier: readonly
  modules.web_terminals.users:
    - {name: alice, index: 0, tier: readonly}
    - {name: bob, index: 1, tier: readonly}
    - {name: carol, index: 2, tier: readonly}
  code_review.enabled: true
watchdogs:
  beam-guard:
    engine: agent
    enabled: true
    tools: []
    timeout_s: 90
    max_cost_usd: 0.25
  quiet-guard:
    engine: agent
    enabled: false
    tools: []
    timeout_s: 90
    max_cost_usd: 0.25
"""

LIMITS = """\
records:
  - address: SR:RF:01
    min_value: 0
    max_value: 10
    writable: true
"""


def deployment(prefix: str = "", **changes: str | None) -> dict[str, str]:
    """A deployment's repository at base, its profile directory at ``prefix``."""
    files: dict[str, str | None] = {
        "profile.yml": PROFILE,
        "tiers/readonly.yml": "name: Read only\n",
        "agent/skills/site-notes/SKILL.md": (
            "---\nname: site-notes\ndescription: Notes about the site.\n---\nBody\n"
        ),
        "agent/watchdogs/beam-guard/instructions.md": "Watch the beam.\n",
        "facility/limits.yaml": LIMITS,
    }
    files.update(changes)
    return {f"{prefix}{path}": text for path, text in files.items() if text is not None}


def client(project: FakeForge, store: Path, **env: str) -> TestClient:
    environment = {STORE_ROOT_ENV: str(store), ADMINS_ENV: ADMIN, **env}
    app = service.create_app(env=environment, forge=lambda: project)
    app.state.web_credentials = WebCredentials(
        operator_secret="own-secret-" + "o" * 32,
        panel_token="panel-token-" + "p" * 32,
        roster_secrets=(SECRET,),
        roster_owners=(ADMIN,),
    )
    return TestClient(app)


@pytest.fixture
def store(tmp_path: Path) -> Path:
    root = tmp_path / "store"
    root.mkdir()
    return root


def _send(
    store: Path, login: str, line: Line, fact: Any = None, by: DraftedBy = DraftedBy.PERSON
) -> str:
    requester = RequestStore(store, login)
    requester.put_line(login, line, by=by)
    sent = requester.send(login, facts={line.id: (fact, {"fault_id": None})})
    return sent.id


def prepared(
    store: Path,
    line: Line,
    *,
    login: str = "alice",
    base_fact: Any = None,
    branch: str = BRANCH,
    state: str = "preparing",
    by: DraftedBy = DraftedBy.PERSON,
) -> dict[str, str]:
    """``line`` sent by ``login``, accepted by the admin and (by default) being prepared."""
    request_id = _send(store, login, line, by=by)
    admin = RequestStore(store, ADMIN, admin=True)
    admin.transition(
        "decision", request_id, line.id, "sent", "accepted", ADMIN, base_fact=base_fact
    )
    if state == "preparing":
        admin.transition(
            "decision",
            request_id,
            line.id,
            "accepted",
            "preparing",
            ADMIN,
            branch=branch,
            preparing_since=SINCE,
        )
    return {"request_id": request_id, "line": line.id}


def review_off(reason: str = "too slow for the night shift") -> Line:
    return Line.draft("code_review.enabled", True, False, marks={"loosens"}, reason=reason)


SET_TRUE = {"set": True, "value": True}


def _propose(project: FakeForge, store: Path, *ids: Mapping[str, str], **env: str):
    return client(project, store, **env).post(
        package.PROPOSALS_ROUTE, json={"lines": list(ids)}, headers=HEADERS
    )


def _nothing_opened(project: FakeForge) -> None:
    assert project.commits_created == []
    assert project.requests_created == []


# ---------------------------------------------------------------------------
# Who may call


def test_health_says_whether_a_forge_is_configured(store: Path) -> None:
    answer = client(FakeForge(deployment()), store).get("/health", headers=HEADERS)
    assert answer.json() == {"status": "ok", "forge_configured": True, "base_branch": "main"}


def test_a_call_without_an_admitted_admin_owner_is_refused(store: Path) -> None:
    project = FakeForge(deployment())
    ids = prepared(store, review_off(), base_fact=SET_TRUE)
    gateless = service.create_app(
        env={STORE_ROOT_ENV: str(store)}, forge=lambda: project, secure=False
    )
    answer = TestClient(gateless).post(package.PROPOSALS_ROUTE, json={"lines": [ids]})
    assert answer.status_code == 403
    no_credential = client(project, store).post(package.PROPOSALS_ROUTE, json={"lines": [ids]})
    assert no_credential.status_code in (401, 403)
    not_an_admin = _propose(project, store, ids, **{ADMINS_ENV: "dave"})
    assert not_an_admin.status_code == 403
    no_admins = _propose(project, store, ids, **{ADMINS_ENV: ""})
    assert no_admins.status_code == 403
    _nothing_opened(project)


def test_a_sender_named_in_the_body_is_ignored(store: Path) -> None:
    project = FakeForge(deployment())
    ids = prepared(store, review_off(), base_fact=SET_TRUE)
    answer = client(project, store).post(
        package.PROPOSALS_ROUTE,
        json={"lines": [ids], "sender": "mallory", "owner": "mallory"},
        headers=HEADERS | {"X-Osprey-Owner": "mallory"},
    )
    assert answer.status_code == 200, answer.text
    [request] = project.requests_created
    assert "alice" in request["title"] and "mallory" not in request["title"]
    assert "mallory" not in request["description"]


# ---------------------------------------------------------------------------
# A pull request


def test_a_prepared_line_opens_one_pull_request_with_the_decision_body(store: Path) -> None:
    project = FakeForge(deployment())
    ids = prepared(store, review_off(), base_fact=SET_TRUE)
    answer = _propose(project, store, ids)
    assert answer.status_code == 200, answer.text
    assert answer.json() == {
        "url": "https://forge.example/mr/1",
        "branch": BRANCH,
        "adopted": False,
        "lines": [ids],
    }
    [commit] = project.commits_created
    assert commit["branch"] == BRANCH and commit["base"] == "main"
    assert "code_review.enabled: false" in commit["files"]["profile.yml"]
    [request] = project.requests_created
    assert request["title"] == "Settings: 1 change from alice"
    body = request["description"]
    assert "`profile.yml` — replaced" in body
    assert "LOOSENS" in body and "sent by `alice`" in body and "accepted by `carol`" in body
    assert "| too slow for the night shift" in body


def test_a_line_without_a_reason_opens_a_pull_request_with_nothing_quoted_under_it(
    store: Path,
) -> None:
    project = FakeForge(deployment())
    ids = prepared(store, review_off(reason=""), base_fact=SET_TRUE)
    answer = _propose(project, store, ids)
    assert answer.status_code == 200, answer.text
    body = project.requests_created[0]["description"]
    assert "LOOSENS" in body and "accepted by `carol`" in body
    assert "reason:" not in body and "| " not in body


def test_a_fixture_with_an_enabled_watchdog_and_its_own_skill_prepares_a_profile_line(
    store: Path,
) -> None:
    project = FakeForge(deployment())
    ids = prepared(store, review_off(), base_fact=SET_TRUE)
    assert _propose(project, store, ids).status_code == 200
    profile = project.commits_created[0]["files"]["profile.yml"]
    assert "beam-guard" in profile and "site-notes" in profile


def test_a_line_the_assistant_drafted_says_so_in_the_pull_request(store: Path) -> None:
    project = FakeForge(deployment())
    line = Line.draft(
        "code_review.enabled", True, False, marks={"loosens"}, reason="r", by=DraftedBy.ASSISTANT
    )
    ids = prepared(store, line, base_fact=SET_TRUE, by=DraftedBy.ASSISTANT)
    assert _propose(project, store, ids).status_code == 200
    assert "drafted by the assistant" in project.requests_created[0]["description"]


def test_the_recorded_branch_is_used_not_a_rederived_one(store: Path) -> None:
    project = FakeForge(deployment())
    ids = prepared(store, review_off(), base_fact=SET_TRUE, branch="settings/recorded-zz")
    assert _propose(project, store, ids).status_code == 200
    assert project.commits_created[0]["branch"] == "settings/recorded-zz"
    assert project.requests_created[0]["branch"] == "settings/recorded-zz"


def test_a_retry_adopts_the_open_request_by_branch_and_opens_no_second(store: Path) -> None:
    project = FakeForge(deployment())
    ids = prepared(store, review_off(), base_fact=SET_TRUE)
    first = _propose(project, store, ids).json()
    again = _propose(project, store, ids)
    assert again.status_code == 200
    assert again.json()["url"] == first["url"] and again.json()["adopted"] is True
    assert len(project.requests_created) == 1 and len(project.commits_created) == 1
    assert project.open_requests_calls == 0


def test_a_profile_in_a_subdirectory_lands_there(store: Path) -> None:
    project = FakeForge(deployment("deploy/site/"))
    ids = prepared(store, review_off(), base_fact=SET_TRUE)
    answer = _propose(project, store, ids, CHANGE_PROPOSALS_PROFILE_DIR="deploy/site")
    assert answer.status_code == 200, answer.text
    assert list(project.commits_created[0]["files"]) == ["deploy/site/profile.yml"]
    assert "`deploy/site/profile.yml`" in project.requests_created[0]["description"]


def test_a_person_line_lands_in_the_senders_person_file_as_added(store: Path) -> None:
    project = FakeForge(deployment())
    line = Line.draft("approval.tools.draft_concept", "always", "skip")
    ids = prepared(store, line, login="bob", base_fact={"set": False, "value": None})
    answer = _propose(project, store, ids)
    assert answer.status_code == 200, answer.text
    [commit] = project.commits_created
    assert commit["added"] == ["users/bob.yml"]
    assert "approval.tools.draft_concept: skip" in commit["files"]["users/bob.yml"]
    assert "`users/bob.yml` — added" in project.requests_created[0]["description"]


def test_a_host_env_variant_is_never_read(store: Path) -> None:
    project = FakeForge(deployment(**{".env.variant": "OSPREY_VARIANT=broken\n"}))
    ids = prepared(store, review_off(), base_fact=SET_TRUE)
    assert _propose(project, store, ids).status_code == 200
    assert not [path for path in project.reads if ".env" in path]


def test_the_profiles_dispatch_triggers_file_is_fetched(tmp_path: Path) -> None:
    profile = PROFILE + "dispatch:\n  triggers: dispatch/triggers.yml\n"
    project = FakeForge(
        deployment(
            "deploy/site/",
            **{"profile.yml": profile, "dispatch/triggers.yml": "triggers: []\n"},
        )
    )
    tree = fetch_tree(project, "main", Place.of("deploy/site"), tmp_path / "tree")
    assert tree.exists("dispatch/triggers.yml")
    assert tree.text("dispatch/triggers.yml") == "triggers: []\n"


@pytest.mark.parametrize("named", ["../outside.yml", "/etc/triggers.yml", "triggers.txt"])
def test_a_triggers_path_leaving_the_profile_directory_is_not_followed(
    tmp_path: Path, named: str
) -> None:
    profile = PROFILE + f"dispatch:\n  triggers: {named}\n"
    project = FakeForge(
        {
            **deployment("deploy/site/", **{"profile.yml": profile}),
            "deploy/outside.yml": "triggers: []\n",
            "etc/triggers.yml": "triggers: []\n",
            "deploy/site/triggers.txt": "triggers: []\n",
        }
    )
    tree = fetch_tree(project, "main", Place.of("deploy/site"), tmp_path / "tree")
    assert not [path for path in project.reads if "outside" in path or "triggers" in path]
    assert not [path for path in tree.present if "triggers" in path or "outside" in path]


# ---------------------------------------------------------------------------
# What is admitted


def test_an_accepted_line_not_being_prepared_is_refused(store: Path) -> None:
    project = FakeForge(deployment())
    ids = prepared(store, review_off(), base_fact=SET_TRUE, state="accepted")
    answer = _propose(project, store, ids)
    assert answer.status_code == 409
    assert answer.json()["detail"]["code"] == "state"
    _nothing_opened(project)


def test_a_withdrawn_line_whose_decision_is_preparing_is_refused(store: Path) -> None:
    project = FakeForge(deployment())
    ids = prepared(store, review_off(), base_fact=SET_TRUE)
    # The line's own agent can rewrite its requester file past the routes.
    path = store / CHANGES_DIR / "alice" / f"{ids['request_id']}.json"
    document = json.loads(path.read_text())
    document["lines"][0]["state"] = "withdrawn"
    path.write_text(json.dumps(document))
    answer = _propose(project, store, ids)
    assert answer.status_code == 409
    _nothing_opened(project)


def test_a_registry_invalid_line_written_into_the_store_is_refused_before_commit(
    store: Path,
) -> None:
    project = FakeForge(deployment())
    line = Line.draft("approval.tools.channel_write", "skip", "always")
    ids = prepared(store, line, base_fact={"set": False, "value": None})
    answer = _propose(project, store, ids)
    assert answer.status_code == 422
    [refused] = answer.json()["detail"]["lines"]
    assert refused["refusal"]["fault_id"] == "retired_spelling"
    _nothing_opened(project)


def test_a_skills_line_for_a_skill_an_access_level_turns_on_is_refused(store: Path) -> None:
    project = FakeForge(
        deployment(**{"tiers/readonly.yml": "name: Read only\nskills:\n  - session-report\n"})
    )
    line = Line.draft("skills:session-report", False, True)
    ids = prepared(store, line, base_fact={"on": False})
    answer = _propose(project, store, ids)
    assert answer.status_code == 422
    [refused] = answer.json()["detail"]["lines"]
    assert refused["refusal"]["fault_id"] == "set_by_access_level"
    _nothing_opened(project)


def test_a_watchdog_turned_on_without_instructions_at_base_is_refused(store: Path) -> None:
    project = FakeForge(deployment())
    line = Line.draft("watchdogs.quiet-guard.enabled", False, True, marks={"tightens"})
    ids = prepared(store, line, base_fact={"on": False})
    answer = _propose(project, store, ids)
    assert answer.status_code == 422
    [refused] = answer.json()["detail"]["lines"]
    assert refused["refusal"]["fault_id"] == "watchdog_on"
    _nothing_opened(project)


def test_a_validate_path_refusal_commits_nothing(store: Path) -> None:
    # The base already names a watchdog the build cannot run: the build refuses
    # the profile the line would produce, so nothing is committed.
    broken = PROFILE.replace("    enabled: false\n", "    enabled: true\n")
    project = FakeForge(deployment(**{"profile.yml": broken}))
    ids = prepared(store, review_off(), base_fact=SET_TRUE)
    answer = _propose(project, store, ids)
    assert answer.status_code == 422
    assert answer.json()["detail"]["code"] == "build_refused"
    _nothing_opened(project)


# ---------------------------------------------------------------------------
# The base


def test_a_moved_base_is_refused_with_its_base_and_recomputed_marks(store: Path) -> None:
    moved_on = PROFILE.replace("code_review.enabled: true", "code_review.enabled: false")
    project = FakeForge(deployment(**{"profile.yml": moved_on}))
    line = Line.draft("code_review.enabled", True, False, marks={"loosens"}, reason="r")
    ids = prepared(store, line, base_fact=SET_TRUE)
    answer = _propose(project, store, ids)
    assert answer.status_code == 409
    detail = answer.json()["detail"]
    assert detail["code"] == "moved"
    [moved] = detail["lines"]
    assert moved["moved"] is True and moved["base"] == {"set": True, "value": False}
    # The base already holds the new value, so the line's own mark no longer applies.
    assert moved["marks"] == []
    _nothing_opened(project)


def test_an_inherited_or_default_leaf_is_not_counted_as_moved(store: Path) -> None:
    project = FakeForge(deployment())
    line = Line.draft("code_review.level", "block", "flag", marks={"loosens"}, reason="r")
    default = {"value": "block", "sources": ["default"]}
    ids = prepared(store, line, base_fact=default)
    answer = _propose(project, store, ids)
    assert answer.status_code == 200, answer.text


def test_an_unchecked_base_is_answered_as_moved(store: Path) -> None:
    project = FakeForge(deployment())
    ids = prepared(store, review_off(), base_fact=UNCHECKED)
    answer = _propose(project, store, ids)
    assert answer.status_code == 409
    [moved] = answer.json()["detail"]["lines"]
    assert moved["moved"] is True and moved["base"] == SET_TRUE
    _nothing_opened(project)


def test_moved_then_sent_then_reaccepted_is_prepared_into_one_pull_request(
    store: Path,
) -> None:
    project = FakeForge(deployment())
    ids = prepared(store, review_off(), base_fact=UNCHECKED)
    first = _propose(project, store, ids)
    [moved] = first.json()["detail"]["lines"]
    admin = RequestStore(store, ADMIN, admin=True)
    # The admin terminal returns the line to sent, and the admin accepts it again.
    admin.transition("decision", ids["request_id"], ids["line"], "preparing", "sent", ADMIN)
    admin.transition(
        "decision",
        ids["request_id"],
        ids["line"],
        "sent",
        "accepted",
        ADMIN,
        base_fact=moved["base"],
        marks=moved["marks"],
    )
    admin.transition(
        "decision",
        ids["request_id"],
        ids["line"],
        "accepted",
        "preparing",
        ADMIN,
        branch=BRANCH,
        preparing_since=SINCE,
    )
    answer = _propose(project, store, ids)
    assert answer.status_code == 200, answer.text
    assert len(project.requests_created) == 1


def test_a_limits_row_with_its_defaults_left_out_is_not_counted_as_moved(store: Path) -> None:
    project = FakeForge(deployment())
    seen = {"min_value": 0, "max_value": 10, "max_step": None, "writable": True, "confirm": True}
    line = Line.draft("limits:SR:RF:01", seen, {**seen, "max_value": 5}, marks={"tightens"})
    ids = prepared(store, line, base_fact={"value": seen})
    answer = _propose(project, store, ids)
    assert answer.status_code == 200, answer.text
    limits = project.commits_created[0]["files"]["facility/limits.yaml"]
    assert "max_value: 5" in limits


def test_limits_of_a_machine_deployment_are_refused(store: Path) -> None:
    project = FakeForge(deployment(**{"profile.yml": PROFILE + "machine: machines/ring\n"}))
    row = {"min_value": 0, "max_value": 10, "writable": True}
    line = Line.draft("limits:SR:RF:01", row, {**row, "max_value": 5}, marks={"tightens"})
    ids = prepared(store, line, base_fact={"value": row})
    answer = _propose(project, store, ids)
    assert answer.status_code == 409
    assert answer.json()["detail"]["code"] == "machine_limits"
    _nothing_opened(project)


def test_a_machine_deployment_without_its_submodule_still_prepares_a_profile_line(
    store: Path,
) -> None:
    project = FakeForge(deployment(**{"profile.yml": PROFILE + "machine: machines/ring\n"}))
    ids = prepared(store, review_off(), base_fact=SET_TRUE)
    answer = _propose(project, store, ids)
    assert answer.status_code == 200, answer.text


# ---------------------------------------------------------------------------
# The budget


def test_a_forge_slower_than_the_budget_opens_nothing_and_leaves_no_branch(
    store: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = FakeForge(deployment())

    def spent_by_the_commit(seconds: float) -> Budget:
        # Each commit takes the whole budget and no more, so a longer one is not spent.
        return Budget(
            seconds, clock=lambda: package.PREPARE_BUDGET_S * len(project.commits_created)
        )

    monkeypatch.setattr(service, "Budget", spent_by_the_commit)
    ids = prepared(store, review_off(), base_fact=SET_TRUE)
    answer = _propose(project, store, ids)
    assert answer.status_code == 504
    assert answer.json()["detail"]["code"] == "timed_out"
    assert project.requests_created == []
    assert len(project.commits_created) == 1
    assert project.branches_deleted == [BRANCH]


# ---------------------------------------------------------------------------
# Preview


def _preview(project: FakeForge, store: Path, *ids: Mapping[str, str]):
    return client(project, store).post(
        package.PREVIEW_ROUTE, json={"lines": list(ids)}, headers=HEADERS
    )


def test_preview_answers_a_sent_line_with_its_file_base_and_marks(store: Path) -> None:
    project = FakeForge(deployment())
    request_id = _send(store, "alice", review_off(), {"value": True, "sources": ["profile.yml:9"]})
    answer = _preview(project, store, {"request_id": request_id, "line": "code_review.enabled"})
    assert answer.status_code == 200, answer.text
    [line] = answer.json()["lines"]
    assert line["file"] == "profile.yml" and line["change"] == "replaced"
    assert line["base"] == SET_TRUE and line["moved"] is False
    assert line["marks"] == ["loosens"] and line["sender"] == "alice"
    _nothing_opened(project)


def test_preview_answers_the_owners_own_draft_and_refuses_another_logins(store: Path) -> None:
    project = FakeForge(deployment())
    own = RequestStore(store, ADMIN, admin=True)
    own.put_line(ADMIN, review_off(), by=DraftedBy.PERSON)
    own_draft = own.draft(ADMIN)
    answer = _preview(project, store, {"request_id": own_draft.id, "line": "code_review.enabled"})
    assert answer.status_code == 200, answer.text
    alice = RequestStore(store, "alice")
    alice.put_line("alice", review_off(), by=DraftedBy.PERSON)
    other = _preview(
        project, store, {"request_id": alice.draft("alice").id, "line": "code_review.enabled"}
    )
    assert other.status_code == 404


#: A limits record that leaves ``writable`` and ``confirm`` to the build, and one
#: that states ``confirm`` itself.
DERIVED_LIMITS = """\
records:
  - address: SR:RF:01
    min_value: 0
    max_value: 10
  - address: SR:RF:02
    min_value: 0
    max_value: 10
    confirm: false
"""


def _served(**over: Any) -> dict[str, Any]:
    """A limits row as a render's table serves it: the build's writable, no confirm."""
    return {"min_value": 0, "max_value": 10, "max_step": None, "writable": True, **over}


def _limit_preview(store: Path, address: str, served: Mapping[str, Any], limits: str) -> Any:
    project = FakeForge(deployment(**{"facility/limits.yaml": limits}))
    line = Line.draft(f"limits:{address}", served, {**served, "max_value": 5}, marks={"tightens"})
    request_id = _send(store, "alice", line, {"entry": dict(served)})
    answer = _preview(project, store, {"request_id": request_id, "line": line.id})
    assert answer.status_code == 200, answer.text
    [previewed] = answer.json()["lines"]
    return previewed


@pytest.mark.parametrize(
    ("address", "limits", "moved", "marks"),
    [
        pytest.param(
            "SR:RF:01", DERIVED_LIMITS, False, ["tightens"], id="writable-left-to-the-build"
        ),
        pytest.param(
            "SR:RF:02", DERIVED_LIMITS, False, ["tightens"], id="confirm-the-render-does-not-show"
        ),
        pytest.param(
            "SR:RF:01",
            DERIVED_LIMITS.replace("max_value: 10\n", "max_value: 8\n", 1),
            True,
            ["tightens"],
            id="bound-changed",
        ),
        pytest.param(
            "SR:RF:01",
            DERIVED_LIMITS.replace("max_value: 10\n", "max_value: 10\n    writable: false\n", 1),
            True,
            # The line sets writable back to true.
            ["loosens", "tightens"],
            id="writable-other-than-the-render-saw",
        ),
    ],
)
def test_a_limits_record_has_moved_only_when_it_states_another_value(
    store: Path, address: str, limits: str, moved: bool, marks: list[str]
) -> None:
    previewed = _limit_preview(store, address, _served(), limits)
    assert previewed["moved"] is moved, previewed
    assert previewed["marks"] == marks
