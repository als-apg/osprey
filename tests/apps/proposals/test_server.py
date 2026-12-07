"""The backend behind its gate: who the author is, what it refuses, what it never says."""

from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any

import pytest
import yaml

from tests.apps.proposals.fakes import PNG, FakeForge, screen

pytest.importorskip("osprey.apps.sdk", reason="the application SDK is not in this osprey")
from fastapi.testclient import TestClient
from proposals_app import PROPOSALS_ROUTE, SECTION_ROUTE, forge, server
from proposals_app.forge import OpenRequest

from osprey.interfaces.common_middleware import OPERATOR_SECRET_HEADER
from osprey.interfaces.web_auth import WebCredentials

# The suite's auth seam signs every client in as the process's own login; these
# tests are about who the gate names, so they present their own credential.
pytestmark = pytest.mark.no_auth_seam

OWNER = "bertwistle"
SECRET = "login-secret-" + "s" * 32
HEADERS = {OPERATOR_SECRET_HEADER: SECRET}
TOKEN = "tok-" + "t" * 20
ENV = {"PROPOSALS_FORGE": "github", "PROPOSALS_TOKEN": TOKEN, "PROPOSALS_PROJECT": "group/library"}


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


def test_without_a_token_proposing_says_it_is_not_set_up() -> None:
    api = client(None, env={})
    answer = api.post(PROPOSALS_ROUTE, json=body(), headers=HEADERS)
    assert answer.status_code == 503
    assert "not set up" in answer.json()["detail"]
    assert api.get("/health").json()["forge_configured"] is False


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


def test_the_section_lists_the_open_proposals_as_the_viewer_draws_them(
    project: FakeForge,
) -> None:
    project.open_rows = [
        OpenRequest(
            "Panel rf/rf-overview: RF\x07 overview",
            "https://forge.example/mr/7",
            "panels/alice/rf-overview",
            "2026-12-01T10:00:00Z",
        ),
        OpenRequest("chore: repin", "https://forge.example/mr/8", "chore/repin", None),
        OpenRequest("", "javascript:alert(1)", "panels/a/b/c", None),
    ]
    answer = client(project).get(SECTION_ROUTE, headers=HEADERS)
    assert answer.status_code == 200
    assert answer.json() == {
        "items": [
            {
                "label": "Panel rf/rf-overview: RF overview",
                "detail": "proposed by alice · 2026-12-01",
                "href": "https://forge.example/mr/7",
            },
            {"label": "panels/a/b/c"},
        ],
        "note": "2 waiting for review",
    }


def test_the_section_of_no_open_proposal_is_empty_and_says_so(project: FakeForge) -> None:
    answer = client(project).get(SECTION_ROUTE, headers=HEADERS)
    assert answer.status_code == 200
    assert answer.json() == {"items": [], "note": "No screen is waiting for review."}


def test_the_section_draws_at_most_what_the_viewer_draws(project: FakeForge) -> None:
    project.open_rows = [
        OpenRequest("t" * 300, None, f"panels/alice/screen-{n}", None) for n in range(250)
    ]
    answer = client(project).get(SECTION_ROUTE, headers=HEADERS).json()
    assert len(answer["items"]) == 200
    assert len(answer["items"][0]["label"]) == 200
    assert answer["note"] == "250 waiting for review"


def test_the_section_of_a_forge_that_is_not_set_up_says_so() -> None:
    answer = client(None, env={}).get(SECTION_ROUTE, headers=HEADERS)
    assert answer.status_code == 200
    assert answer.json() == {
        "items": [],
        "note": "Proposing a screen is not set up on this deployment.",
    }


def test_the_section_of_a_forge_that_does_not_answer_says_so_and_no_token(
    project: FakeForge,
) -> None:
    project.name = "GitHub"
    project.refuse_reads = forge.ForgeError(None, f"timed out with {TOKEN}")
    answer = client(project).get(SECTION_ROUTE, headers=HEADERS)
    assert answer.status_code == 200
    assert answer.json() == {"items": [], "note": "GitHub is not answering; try again later."}


def test_the_section_is_refused_without_a_credential(project: FakeForge) -> None:
    assert client(project).get(SECTION_ROUTE).status_code in (401, 403)


def test_the_manifest_names_the_section_route() -> None:
    from osprey.apps.manifest import parse_manifest

    app_yml = Path(server.__file__).resolve().parents[1] / "app.yml"
    manifest = parse_manifest(yaml.safe_load(app_yml.read_text(encoding="utf-8")), app="proposals")
    assert manifest.panel is not None and manifest.panel.door_only
    assert [(s.id, s.label, s.path) for s in manifest.panel.screens_sections] == [
        ("proposals", "Proposals", SECTION_ROUTE)
    ]
