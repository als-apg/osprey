"""The backend behind its gate: who the author is, what it refuses, what it never says."""

from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any

import pytest
import yaml

from tests.apps.panel_builder.fakes import PNG, FakeForge, screen

pytest.importorskip("osprey.apps.sdk", reason="the application SDK is not in this osprey")
from fastapi.testclient import TestClient
from panel_builder_app import DRAFTS_ROUTE, NOT_SET_UP_STATUS, PROPOSALS_ROUTE, server

from osprey.apps.sdk import forge
from osprey.apps.sdk.forge import OpenRequest
from osprey.interfaces.common_middleware import OPERATOR_SECRET_HEADER
from osprey.interfaces.web_auth import WebCredentials

# The suite's auth seam signs every client in as the process's own login; these
# tests are about who the gate names, so they present their own credential.
pytestmark = pytest.mark.no_auth_seam

OWNER = "bertwistle"
SECRET = "login-secret-" + "s" * 32
HEADERS = {OPERATOR_SECRET_HEADER: SECRET}
TOKEN = "tok-" + "t" * 20
ENV = {
    "PANEL_BUILDER_FORGE": "github",
    "PANEL_BUILDER_TOKEN": TOKEN,
    "PANEL_BUILDER_PROJECT": "group/library",
}


def b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def body(**changes: Any) -> dict[str, Any]:
    request = {
        "draft_id": "rf-overview",
        "area": "rf",
        "title": "RF overview",
        "note": "Reads only.",
        "screen": b64(json.dumps(screen()).encode()),
        "images": {},
    }
    return request | changes


def client(project: FakeForge | None, env: dict[str, str] | None = None) -> TestClient:
    """The backend as a terminal's proxy reaches it: one roster secret, owned by one login."""
    app = server.create_app(
        env=ENV if env is None else env, forge=(lambda: project) if project else None
    )
    app.state.web_credentials = WebCredentials(
        operator_secret="own-secret-" + "o" * 32,
        panel_token="panel-token-" + "p" * 32,
        roster_secrets=(SECRET,),
        roster_owners=(OWNER,),
    )
    return TestClient(app)


def test_a_proposal_is_authored_by_the_login_the_gate_names(project: FakeForge) -> None:
    answer = client(project).post(PROPOSALS_ROUTE, json=body(), headers=HEADERS)
    assert answer.status_code == 200, answer.text
    result = answer.json()
    assert result["author"] == OWNER
    assert result["branch"] == f"panels/{OWNER}/rf-overview"
    assert result["web_url"] == "https://forge.example/mr/7"
    [commit] = project.commits_created
    assert commit["actions"][0]["file_path"] == (
        "web/canopy/library/screens/panels/rf/rf-overview.screen.json"
    )


def test_an_author_in_the_request_is_ignored(project: FakeForge) -> None:
    answer = client(project).post(
        PROPOSALS_ROUTE, json=body(author="alice", owner="alice"), headers=HEADERS
    )
    assert answer.json()["author"] == OWNER


def test_an_owner_header_from_outside_is_not_believed(project: FakeForge) -> None:
    answer = client(project).post(
        PROPOSALS_ROUTE, json=body(), headers=HEADERS | {"X-Osprey-Owner": "alice"}
    )
    assert answer.json()["author"] == OWNER


def test_a_request_with_no_credential_is_refused(project: FakeForge) -> None:
    answer = client(project).post(PROPOSALS_ROUTE, json=body())
    assert answer.status_code in (401, 403)
    assert project.commits_created == []


def test_a_request_that_names_no_login_is_refused(project: FakeForge) -> None:
    app = server.create_app(env=ENV, forge=lambda: project, secure=False)
    answer = TestClient(app).post(PROPOSALS_ROUTE, json=body())
    assert answer.status_code == 403
    assert "no login" in answer.json()["detail"]
    assert project.commits_created == []


def test_images_ride_with_the_screen(project: FakeForge) -> None:
    doc = screen([{"id": "i", "type": "image-view", "props": {"src": "img/pump.png"}}])
    request = body(
        draft_id="ada/rf-overview",
        screen=b64(json.dumps(doc).encode()),
        images={"ada/img/pump.png": b64(PNG)},
    )
    answer = client(project).post(PROPOSALS_ROUTE, json=request, headers=HEADERS)
    assert answer.status_code == 200, answer.text
    assert answer.json()["files"][1].endswith("/panels/rf/img/pump.png")


@pytest.mark.parametrize(
    "changes",
    [
        {"area": "../ops"},
        {"draft_id": "../../etc/passwd"},
        {"title": ""},
        {"screen": "not base64 !"},
        {"screen": None},
        {"screen": b64(b"[1, 2]")},
        {"images": ["a.png"]},
        {"images": {"a.png": "not base64 !"}},
    ],
)
def test_a_request_the_proposal_refuses_is_a_400(
    project: FakeForge, changes: dict[str, Any]
) -> None:
    answer = client(project).post(PROPOSALS_ROUTE, json=body(**changes), headers=HEADERS)
    assert answer.status_code == 400, answer.text
    assert project.commits_created == []


def test_a_body_that_is_not_an_object_is_a_400(project: FakeForge) -> None:
    answer = client(project).post(PROPOSALS_ROUTE, json=[1], headers=HEADERS)
    assert answer.status_code == 400


def test_a_body_over_the_bound_is_refused(
    project: FakeForge, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(server, "MAX_BODY_BYTES", 64)
    answer = client(project).post(PROPOSALS_ROUTE, json=body(), headers=HEADERS)
    assert answer.status_code == 413
    assert project.commits_created == []


def test_a_body_sent_in_chunks_is_counted_while_it_arrives(
    project: FakeForge, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(server, "MAX_BODY_BYTES", 64)

    def chunks() -> Any:
        for _ in range(8):
            yield b"x" * 32

    answer = client(project).post(PROPOSALS_ROUTE, content=chunks(), headers=HEADERS)
    assert answer.status_code == 413
    assert project.commits_created == []


def test_a_forge_refusal_is_a_502_and_carries_no_token() -> None:
    class Refusing(FakeForge):
        name = "GitHub"

        def commit(self, **kw: Any) -> None:
            raise forge.ForgeError(403, "You are not allowed to push into this branch")

    project = Refusing()
    answer = client(project).post(PROPOSALS_ROUTE, json=body(), headers=HEADERS)
    assert answer.status_code == 502
    assert answer.json()["detail"] == (
        "GitHub refused the proposal: You are not allowed to push into this branch"
    )
    assert TOKEN not in answer.text


def test_without_a_forge_proposing_names_the_variables_to_set() -> None:
    api = client(None, env={})
    for answer in (
        api.post(PROPOSALS_ROUTE, json=body(), headers=HEADERS),
        # Said before the draft is looked at: a wrong area is not the news here.
        api.post(PROPOSALS_ROUTE, json=body(area="../ops"), headers=HEADERS),
        api.get(PROPOSALS_ROUTE, headers=HEADERS),
    ):
        assert answer.status_code == NOT_SET_UP_STATUS == 501
        detail = answer.json()["detail"]
        assert "not set up" in detail
        for name in ("PANEL_BUILDER_FORGE", "PANEL_BUILDER_PROJECT", "PANEL_BUILDER_TOKEN"):
            assert name in detail
        assert "apps.panel-builder.services.panel-builder.env" in detail
    assert api.get("/health").json()["forge_configured"] is False


def test_a_forge_missing_one_variable_names_that_one() -> None:
    api = client(None, env={k: v for k, v in ENV.items() if k != "PANEL_BUILDER_TOKEN"})
    detail = api.get(PROPOSALS_ROUTE, headers=HEADERS).json()["detail"]
    assert "not set up on this deployment: PANEL_BUILDER_TOKEN is not set" in detail


def test_health_says_where_proposals_go_and_never_the_token(project: FakeForge) -> None:
    answer = client(project).get("/health")
    assert answer.status_code == 200
    assert answer.json() == {
        "status": "ok",
        "forge_configured": True,
        "target": "web/canopy/library/screens/panels",
        "base_branch": "main",
    }
    assert TOKEN not in answer.text


def test_the_list_is_the_open_merge_requests_of_proposal_branches(project: FakeForge) -> None:
    project.open_rows = [
        OpenRequest(
            "Panel rf/rf-overview: RF\x07 overview",
            "https://forge.example/mr/7",
            "panels/bertwistle/rf-overview",
            "2026-12-01T10:00:00Z",
        ),
        OpenRequest("chore: repin", "x", "chore/repin", None),
        OpenRequest("odd", "y", "panels/a/b/c", None),
        OpenRequest("no branch", None, "", None),
    ]
    answer = client(project).get(PROPOSALS_ROUTE, headers=HEADERS)
    assert answer.status_code == 200
    rows = answer.json()["proposals"]
    assert [row["branch"] for row in rows] == ["panels/bertwistle/rf-overview", "panels/a/b/c"]
    assert rows[0] == {
        "title": "Panel rf/rf-overview: RF overview",
        "web_url": "https://forge.example/mr/7",
        "branch": "panels/bertwistle/rf-overview",
        "author": "bertwistle",
        "created_at": "2026-12-01T10:00:00Z",
    }
    assert rows[1]["author"] is None


def test_the_backend_serves_no_page(project: FakeForge) -> None:
    assert client(project).get("/", headers=HEADERS).status_code == 404


def record(draft: str, author: str = OWNER, area: str = "rf", store: str | None = None) -> str:
    """A request's description as the application writes it: the record, then words."""
    data = json.dumps(
        {"area": area, "author": author, "draft": draft, "store": store or author},
        sort_keys=True,
    )
    return f"<!-- panel-builder: {data} -->\n\nA screen proposed from a CANOPY draft by chat.\n"


def proposal_row(
    draft: str, number: int | None = 41, *, author: str = OWNER, area: str = "rf", **changes: Any
) -> OpenRequest:
    row = {
        "title": f"Panel {area}/{draft}: a screen",
        "web_url": f"https://forge.example/mr/{number}",
        "branch": f"panels/{author}/{draft.rsplit('/', 1)[-1]}",
        "created_at": "2026-12-01T10:00:00Z",
        "number": number,
        "description": record(draft, author, area),
        "opened_by": FakeForge.account_name,
    }
    return OpenRequest(**(row | changes))


def test_a_draft_in_review_is_answered_as_the_viewer_shows_it(project: FakeForge) -> None:
    project.open_rows = [proposal_row("ops/beam-status", area="diagnostics")]
    answer = client(project).get(DRAFTS_ROUTE, headers=HEADERS)
    assert answer.status_code == 200
    assert answer.json() == {
        "items": [
            {
                "screen": "drafts/ops/beam-status",
                "state": "In review",
                "detail": "Panels › diagnostics",
                "href": "https://forge.example/mr/41",
                "hrefLabel": "Open request !41",
                "summary": (
                    f"Proposed by {OWNER} for Panels › diagnostics. It joins the library "
                    "when a maintainer merges the request."
                ),
            }
        ],
        "draftSummary": "Ask the agent to propose it when it is ready for the library.",
    }


def test_the_link_wears_the_forges_own_notation(project: FakeForge) -> None:
    project.request_mark = "#"
    project.open_rows = [
        proposal_row("a"),
        proposal_row("b", None),
        proposal_row("c", web_url="javascript:alert(1)"),
        proposal_row("d", web_url=None),
    ]
    items = client(project).get(DRAFTS_ROUTE, headers=HEADERS).json()["items"]
    assert [item.get("hrefLabel") for item in items] == [
        "Open request #41",
        "Open request",
        None,
        None,
    ]
    assert ["href" in item for item in items] == [True, True, False, False]


def test_only_proposals_from_the_calling_terminals_store_mark_its_drafts(
    project: FakeForge,
) -> None:
    project.open_rows = [proposal_row("beam-status", author="alice"), proposal_row("rf-overview")]
    items = client(project).get(DRAFTS_ROUTE, headers=HEADERS).json()["items"]
    assert [item["screen"] for item in items] == ["drafts/rf-overview"]


def test_a_draft_is_matched_by_its_store_and_the_proposer_is_only_named(
    project: FakeForge,
) -> None:
    by_alice = proposal_row(
        "beam-status", author="alice", description=record("beam-status", "alice", store=OWNER)
    )
    elsewhere = proposal_row("gap-control", description=record("gap-control", store="alice"))
    project.open_rows = [by_alice, elsewhere]
    [item] = client(project).get(DRAFTS_ROUTE, headers=HEADERS).json()["items"]
    assert item["screen"] == "drafts/beam-status"
    assert item["summary"].startswith("Proposed by alice for Panels › rf.")


def test_a_call_that_names_no_login_marks_no_draft(project: FakeForge) -> None:
    project.open_rows = [proposal_row("rf-overview")]
    app = server.create_app(env=ENV, forge=lambda: project, secure=False)
    assert TestClient(app).get(DRAFTS_ROUTE).json()["items"] == []


@pytest.mark.parametrize(
    "changes",
    [
        pytest.param({"description": ""}, id="opened-by-hand"),
        pytest.param({"description": "words\n" + record("rf-overview")}, id="record-not-first"),
        pytest.param({"description": "| " + record("rf-overview")}, id="record-in-a-quote"),
        pytest.param({"description": record("gap-control")}, id="another-drafts-record"),
        pytest.param({"description": record("../rf-overview")}, id="not-a-draft-id"),
        pytest.param({"description": record("rf-overview", area="../ops")}, id="not-an-area"),
        pytest.param({"description": "<!-- panel-builder: {not json} -->"}, id="not-json"),
        pytest.param({"description": "<!-- panel-builder: {} -->"}, id="empty"),
        pytest.param(
            {
                "description": '<!-- panel-builder: {"area": "rf", "author": "'
                + OWNER
                + '", "draft": "rf-overview"} -->'
            },
            id="no-store",
        ),
        pytest.param({"branch": "chore/repin"}, id="not-a-proposal-branch"),
        pytest.param({"branch": "panels/alice/rf-overview"}, id="another-logins-branch"),
    ],
)
def test_a_request_that_does_not_carry_its_own_record_marks_no_draft(
    project: FakeForge, changes: dict[str, Any]
) -> None:
    project.open_rows = [proposal_row("rf-overview", **changes)]
    assert client(project).get(DRAFTS_ROUTE, headers=HEADERS).json()["items"] == []


@pytest.mark.parametrize(
    "changes",
    [
        pytest.param({"opened_by": "mallory"}, id="another-account"),
        pytest.param({"opened_by": None}, id="no-author"),
        pytest.param({"from_fork": True}, id="a-fork"),
    ],
)
def test_a_request_the_application_did_not_open_marks_no_draft(
    project: FakeForge, changes: dict[str, Any]
) -> None:
    project.open_rows = [proposal_row("rf-overview", **changes)]
    assert client(project).get(DRAFTS_ROUTE, headers=HEADERS).json()["items"] == []


def test_a_forge_that_names_no_account_marks_no_draft(project: FakeForge) -> None:
    project.name = "GitLab"
    project.account_name = None
    project.open_rows = [proposal_row("rf-overview", opened_by=None)]
    answer = client(project).get(DRAFTS_ROUTE, headers=HEADERS)
    assert answer.status_code == 200
    assert answer.json() == {
        "items": [],
        "draftSummary": (
            "GitLab is not answering, so whether this draft is in review is not known."
        ),
    }
    # Not remembered: the next call asks again, and marks the draft once it is named.
    project.account_name = "screen-proposals"
    project.open_rows = [proposal_row("rf-overview")]
    assert len(client(project).get(DRAFTS_ROUTE, headers=HEADERS).json()["items"]) == 1


def test_the_account_is_asked_of_the_forge_once(project: FakeForge) -> None:
    project.open_rows = [proposal_row("rf-overview")]
    api = client(project)
    for _ in range(3):
        assert len(api.get(DRAFTS_ROUTE, headers=HEADERS).json()["items"]) == 1
    assert project.account_calls == 1


def test_a_proposal_this_application_opens_marks_its_draft(project: FakeForge) -> None:
    api = client(project)
    request = body(draft_id="ada/rf-overview")
    assert api.post(PROPOSALS_ROUTE, json=request, headers=HEADERS).status_code == 200
    [made] = project.requests_created
    project.open_rows = [
        OpenRequest(
            made["title"],
            "https://forge.example/mr/7",
            made["source_branch"],
            None,
            7,
            made["description"],
            FakeForge.account_name,
        )
    ]
    [item] = api.get(DRAFTS_ROUTE, headers=HEADERS).json()["items"]
    assert item["screen"] == "drafts/ada/rf-overview"
    assert item["detail"] == "Panels › rf"
    assert item["hrefLabel"] == "Open request !7"


def test_a_deployment_that_leaves_the_menu_alone_names_the_folder(project: FakeForge) -> None:
    project.open_rows = [proposal_row("rf-overview")]
    api = client(project, env=ENV | {"PANEL_BUILDER_MENU_GROUP": "none"})
    [item] = api.get(DRAFTS_ROUTE, headers=HEADERS).json()["items"]
    assert item["detail"] == "panels › rf"


def test_of_two_requests_for_one_draft_the_newer_is_kept(project: FakeForge) -> None:
    project.open_rows = [proposal_row("rf-overview", 9), proposal_row("rf-overview", 4)]
    [item] = client(project).get(DRAFTS_ROUTE, headers=HEADERS).json()["items"]
    assert item["hrefLabel"] == "Open request !9"


def test_at_most_the_cap_is_answered(project: FakeForge, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(server, "DRAFT_ITEMS_MAX", 3)
    project.open_rows = [proposal_row(f"screen-{n}", n) for n in range(5)]
    items = client(project).get(DRAFTS_ROUTE, headers=HEADERS).json()["items"]
    assert [item["screen"] for item in items] == [f"drafts/screen-{n}" for n in range(3)]


def test_no_draft_in_review_is_an_empty_list_with_the_hint(project: FakeForge) -> None:
    answer = client(project).get(DRAFTS_ROUTE, headers=HEADERS)
    assert answer.status_code == 200
    assert answer.json() == {
        "items": [],
        "draftSummary": "Ask the agent to propose it when it is ready for the library.",
    }


def test_without_a_forge_every_draft_stays_a_plain_draft() -> None:
    """No item and no sentence: the viewer shows each row as the draft it is."""
    answer = client(None, env={}).get(DRAFTS_ROUTE, headers=HEADERS)
    assert answer.status_code == 200
    assert answer.json() == {"items": []}


def test_a_forge_that_does_not_answer_says_so_and_no_token(project: FakeForge) -> None:
    project.name = "GitHub"
    project.refuse_reads = forge.ForgeError(None, f"timed out with {TOKEN}")
    answer = client(project).get(DRAFTS_ROUTE, headers=HEADERS)
    assert answer.status_code == 200
    assert answer.json() == {
        "items": [],
        "draftSummary": (
            "GitHub is not answering, so whether this draft is in review is not known."
        ),
    }


def test_the_drafts_route_is_refused_without_a_credential(project: FakeForge) -> None:
    assert client(project).get(DRAFTS_ROUTE).status_code in (401, 403)


def test_the_old_section_route_is_gone(project: FakeForge) -> None:
    assert client(project).get("/sections/proposals", headers=HEADERS).status_code == 404


def test_the_manifest_names_the_drafts_route_as_an_annotation() -> None:
    from osprey.apps.manifest import parse_manifest

    app_yml = Path(server.__file__).resolve().parents[1] / "app.yml"
    manifest = parse_manifest(
        yaml.safe_load(app_yml.read_text(encoding="utf-8")), app="panel-builder"
    )
    assert manifest.panel is not None and manifest.panel.door_only
    assert [(s.id, s.label, s.path, s.annotates) for s in manifest.panel.screens_sections] == [
        ("panel-builder", "Panel Builder", DRAFTS_ROUTE, "drafts")
    ]
