"""Unit tests for the optimizer-web sidecar's hidden-runs list.

The router is mounted on a local app whose state directory is ``tmp_path``.
Contracts:

- **Hide and show**: a hidden run is listed, sorted; ``show`` puts it back, and
  in one change ``hide`` applies first, then ``show``.
- **One list per account**: the owner the auth gate matched keys the list, and
  every session that names no account shares one.
- **The file**: one versioned JSON document, read on every request, so a new
  app sees what an earlier one wrote. A file of another shape reads as empty
  and the next change writes a good one over it. Two changes at once both land.
- **Refusals**: a malformed body or id is a 422 with a plain-text ``detail`` and
  leaves the file as it was; no writable state directory is a 503 on a change
  and an empty list on a read.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from pathlib import Path

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from osprey.interfaces.common_middleware import OPERATOR_SECRET_HEADER, WebAuthMiddleware
from osprey.interfaces.optimizer_web import hidden_runs
from osprey.interfaces.web_auth import WebCredentials
from osprey.utils.owner_header import OWNER_HEADER

PATH = "/relay/hidden-runs"
RUN_A = "booster/2026-11-20T10:15:00"
RUN_B = "booster/2026-11-21T08:00:00.250"
RUN_C = "storage-ring/2026-11-22T12:30:00"


def _app() -> FastAPI:
    app = FastAPI()
    app.include_router(hidden_runs.router)
    return app


@pytest.fixture
def state_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("OSPREY_STATE_DIR", str(tmp_path))
    return tmp_path


@pytest.fixture
def client(state_dir: Path) -> TestClient:  # noqa: ARG001 - sets OSPREY_STATE_DIR
    with TestClient(_app()) as test_client:
        yield test_client


def _file(state_dir: Path) -> Path:
    return state_dir / hidden_runs.HIDDEN_RUNS_FILE_NAME


# ---------------------------------------------------------------------------
# Hide and show
# ---------------------------------------------------------------------------


def test_nothing_is_hidden_before_the_first_change(client: TestClient, state_dir: Path) -> None:
    response = client.get(PATH)

    assert response.status_code == 200
    assert response.json() == {"hidden": []}
    assert not _file(state_dir).exists()


def test_hidden_runs_are_listed_sorted(client: TestClient) -> None:
    changed = client.post(PATH, json={"hide": [RUN_C, RUN_A]})
    again = client.post(PATH, json={"hide": [RUN_B, RUN_A]})

    assert changed.status_code == 200
    assert changed.json() == {"hidden": [RUN_A, RUN_C]}
    assert again.json() == {"hidden": [RUN_A, RUN_B, RUN_C]}
    assert client.get(PATH).json() == {"hidden": [RUN_A, RUN_B, RUN_C]}


def test_show_puts_a_run_back(client: TestClient) -> None:
    client.post(PATH, json={"hide": [RUN_A, RUN_B]})

    response = client.post(PATH, json={"show": [RUN_A, RUN_C]})

    assert response.json() == {"hidden": [RUN_B]}
    assert client.get(PATH).json() == {"hidden": [RUN_B]}


def test_one_change_hides_first_then_shows(client: TestClient) -> None:
    response = client.post(PATH, json={"hide": [RUN_A, RUN_B], "show": [RUN_A]})

    assert response.json() == {"hidden": [RUN_B]}


@pytest.mark.parametrize("body", [{}, {"hide": []}, {"show": []}], ids=["empty", "hide", "show"])
def test_a_change_naming_no_run_answers_the_list(client: TestClient, body: dict) -> None:
    client.post(PATH, json={"hide": [RUN_A]})

    response = client.post(PATH, json=body)

    assert response.status_code == 200
    assert response.json() == {"hidden": [RUN_A]}


# ---------------------------------------------------------------------------
# One list per account
# ---------------------------------------------------------------------------

_OP1_SECRET = "op1-roster-secret"
_OP2_SECRET = "op2-roster-secret"
_UNNAMED_SECRET = "roster-secret-nobody-owns"
_UNNAMED_TOO_SECRET = "another-roster-secret-nobody-owns"


def _gated_client() -> TestClient:
    """The router behind the real auth gate, with a known roster."""
    app = _app()
    app.add_middleware(WebAuthMiddleware)
    app.state.web_credentials = WebCredentials(
        operator_secret="deployment-wide-secret",
        panel_token="panel-token",
        roster_secrets=(_OP1_SECRET, _OP2_SECRET, _UNNAMED_SECRET, _UNNAMED_TOO_SECRET),
        roster_owners=("op1", "op2", "", ""),
    )
    return TestClient(app)


def _as(secret: str) -> dict[str, str]:
    # A forged owner header rides along: the list must not follow it.
    return {OPERATOR_SECRET_HEADER: secret, OWNER_HEADER: "op2"}


@pytest.mark.no_auth_seam
def test_each_account_has_its_own_list(state_dir: Path) -> None:
    with _gated_client() as client:
        client.post(PATH, json={"hide": [RUN_A]}, headers=_as(_OP1_SECRET))
        client.post(PATH, json={"hide": [RUN_B]}, headers=_as(_UNNAMED_SECRET))

        op1 = client.get(PATH, headers=_as(_OP1_SECRET)).json()
        op2 = client.get(PATH, headers=_as(_OP2_SECRET)).json()
        unnamed = client.get(PATH, headers=_as(_UNNAMED_SECRET)).json()

    assert op1 == {"hidden": [RUN_A]}
    assert op2 == {"hidden": []}
    assert unnamed == {"hidden": [RUN_B]}
    assert json.loads(_file(state_dir).read_text()) == {
        "version": 1,
        "owners": {"": [RUN_B], "op1": [RUN_A]},
    }


@pytest.mark.no_auth_seam
@pytest.mark.usefixtures("state_dir")
def test_sessions_that_name_no_account_share_one_list() -> None:
    with _gated_client() as client:
        client.post(PATH, json={"hide": [RUN_A]}, headers=_as(_UNNAMED_SECRET))

        response = client.get(PATH, headers=_as(_UNNAMED_TOO_SECRET))

    assert response.json() == {"hidden": [RUN_A]}


def test_a_session_nothing_stamped_uses_the_no_account_list(
    client: TestClient, state_dir: Path
) -> None:
    client.post(PATH, json={"hide": [RUN_A]}, headers={OWNER_HEADER: "op1"})

    assert json.loads(_file(state_dir).read_text())["owners"] == {"": [RUN_A]}


@pytest.mark.no_auth_seam
def test_the_list_is_behind_the_gate(state_dir: Path) -> None:
    with _gated_client() as client:
        read = client.get(PATH)
        change = client.post(PATH, json={"hide": [RUN_A]})

    assert read.status_code == 401
    assert change.status_code == 401
    assert not _file(state_dir).exists()


# ---------------------------------------------------------------------------
# The file
# ---------------------------------------------------------------------------


def test_the_list_outlives_the_app(client: TestClient) -> None:
    client.post(PATH, json={"hide": [RUN_A, RUN_B]})

    with TestClient(_app()) as later:
        assert later.get(PATH).json() == {"hidden": [RUN_A, RUN_B]}


def test_an_emptied_list_leaves_the_file(client: TestClient, state_dir: Path) -> None:
    client.post(PATH, json={"hide": [RUN_A]})
    client.post(PATH, json={"show": [RUN_A]})

    assert json.loads(_file(state_dir).read_text()) == {"version": 1, "owners": {}}


@pytest.mark.parametrize(
    "content",
    [
        "{not json",
        "[]",
        json.dumps({"version": 2, "owners": {"": [RUN_A]}}),
        json.dumps({"version": 1, "owners": [RUN_A]}),
        b"\xff\xfe".decode("latin-1"),
    ],
    ids=["not-json", "not-an-object", "other-version", "owners-not-an-object", "not-utf8"],
)
def test_a_file_of_another_shape_reads_as_empty_and_the_next_change_repairs_it(
    client: TestClient, state_dir: Path, content: str, caplog: pytest.LogCaptureFixture
) -> None:
    _file(state_dir).write_text(content, encoding="latin-1")

    with caplog.at_level(logging.WARNING, logger=hidden_runs.__name__):
        read = client.get(PATH)
    changed = client.post(PATH, json={"hide": [RUN_B]})

    assert read.status_code == 200
    assert read.json() == {"hidden": []}
    assert "hidden-runs file" in caplog.text
    assert changed.status_code == 200
    assert changed.json() == {"hidden": [RUN_B]}
    assert json.loads(_file(state_dir).read_text()) == {"version": 1, "owners": {"": [RUN_B]}}


def test_malformed_entries_in_the_file_are_skipped(client: TestClient, state_dir: Path) -> None:
    document = {"version": 1, "owners": {"": [RUN_A, "../etc", 7], "op1": "not-a-list"}}
    _file(state_dir).write_text(json.dumps(document))

    assert client.get(PATH).json() == {"hidden": [RUN_A]}


@pytest.mark.usefixtures("state_dir")
async def test_two_changes_at_once_both_land(monkeypatch: pytest.MonkeyPatch) -> None:
    # Widen the window between reading the file and writing it: without the
    # lock, each change would read the empty file and the last write would win.
    read = hidden_runs._read

    def slow_read(path: Path | None) -> dict[str, set[str]]:
        lists = read(path)
        time.sleep(0.05)
        return lists

    monkeypatch.setattr(hidden_runs, "_read", slow_read)
    transport = httpx.ASGITransport(app=_app())
    async with httpx.AsyncClient(transport=transport, base_url="http://sidecar") as client:
        first, second = await asyncio.gather(
            client.post(PATH, json={"hide": [RUN_A]}),
            client.post(PATH, json={"hide": [RUN_B]}),
        )
        listed = await client.get(PATH)

    assert first.status_code == second.status_code == 200
    assert listed.json() == {"hidden": [RUN_A, RUN_B]}


# ---------------------------------------------------------------------------
# Refusals
# ---------------------------------------------------------------------------

_BAD_IDS = [
    "booster",
    "booster/2026/11",
    "/2026-11-20T10:15:00",
    "booster/",
    "../2026-11-20",
    "booster/..",
    "booster/.",
    "boo..ster/2026",
    "booster\\x/2026",
    "booster/2026\x00",
    "booster/2026\n",
    "booster/2026\x85",
    "b/" + "x" * hidden_runs.MAX_ID_LENGTH,
    7,
    None,
    ["booster/2026"],
]


@pytest.mark.parametrize("bad_id", _BAD_IDS, ids=[repr(i)[:24] for i in _BAD_IDS])
@pytest.mark.parametrize("key", ["hide", "show"])
def test_a_malformed_id_is_refused_and_changes_nothing(
    client: TestClient, state_dir: Path, key: str, bad_id: object
) -> None:
    client.post(PATH, json={"hide": [RUN_A]})
    before = _file(state_dir).read_bytes()

    response = client.post(PATH, json={key: [RUN_B, bad_id]})

    assert response.status_code == 422
    assert isinstance(response.json()["detail"], str)
    assert _file(state_dir).read_bytes() == before


def _too_many() -> dict:
    half = hidden_runs.MAX_IDS_PER_CHANGE // 2 + 1
    return {
        "hide": [f"booster/h{i}" for i in range(half)],
        "show": [f"booster/s{i}" for i in range(half)],
    }


@pytest.mark.parametrize(
    "content",
    [
        b"",
        b"{not json",
        b"[]",
        b'"booster/2026"',
        json.dumps({"hide": RUN_B}).encode(),
        json.dumps({"show": {RUN_B: True}}).encode(),
        json.dumps({"hide": [RUN_B], "delete": [RUN_A]}).encode(),
        json.dumps(_too_many()).encode(),
        b" " * (hidden_runs.MAX_BODY_BYTES + 1),
    ],
    ids=[
        "empty",
        "not-json",
        "list",
        "string",
        "hide-not-a-list",
        "show-not-a-list",
        "unknown-key",
        "too-many-ids",
        "too-large",
    ],
)
def test_a_malformed_body_is_refused_and_changes_nothing(
    client: TestClient, state_dir: Path, content: bytes
) -> None:
    client.post(PATH, json={"hide": [RUN_A]})
    before = _file(state_dir).read_bytes()

    response = client.post(PATH, content=content, headers={"content-type": "application/json"})

    assert response.status_code == 422
    assert isinstance(response.json()["detail"], str)
    assert _file(state_dir).read_bytes() == before


def test_the_most_ids_one_change_may_name_are_accepted(client: TestClient) -> None:
    ids = [f"booster/t{i:05d}" for i in range(hidden_runs.MAX_IDS_PER_CHANGE)]

    response = client.post(PATH, json={"hide": ids})

    assert response.status_code == 200
    assert response.json() == {"hidden": sorted(ids)}


@pytest.mark.parametrize("value", [None, "", "relative/state"], ids=["unset", "blank", "relative"])
def test_without_a_state_directory_the_list_is_empty_and_a_change_is_refused(
    monkeypatch: pytest.MonkeyPatch, value: str | None
) -> None:
    if value is None:
        monkeypatch.delenv("OSPREY_STATE_DIR", raising=False)
    else:
        monkeypatch.setenv("OSPREY_STATE_DIR", value)

    with TestClient(_app()) as client:
        read = client.get(PATH)
        change = client.post(PATH, json={"hide": [RUN_A]})

    assert read.status_code == 200
    assert read.json() == {"hidden": []}
    assert change.status_code == 503
    assert "OSPREY_STATE_DIR" in change.json()["detail"]


def test_a_missing_state_directory_refuses_a_change_naming_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    missing = tmp_path / "absent"
    monkeypatch.setenv("OSPREY_STATE_DIR", str(missing))

    with TestClient(_app()) as client:
        read = client.get(PATH)
        change = client.post(PATH, json={"hide": [RUN_A]})

    assert read.json() == {"hidden": []}
    assert change.status_code == 503
    assert str(missing) in change.json()["detail"]
    assert not missing.exists()


def test_a_file_that_cannot_be_written_refuses_the_change(
    client: TestClient, state_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client.post(PATH, json={"hide": [RUN_A]})
    before = _file(state_dir).read_bytes()

    def refuse(path: Path, *_args: object, **_kwargs: object) -> None:
        raise PermissionError(13, "Permission denied", str(path))

    monkeypatch.setattr(hidden_runs, "atomic_replace", refuse)
    response = client.post(PATH, json={"hide": [RUN_B]})

    assert response.status_code == 503
    assert "Permission denied" in response.json()["detail"]
    assert str(state_dir) in response.json()["detail"]
    assert _file(state_dir).read_bytes() == before
    assert client.get(PATH).json() == {"hidden": [RUN_A]}


# ---------------------------------------------------------------------------
# The sidecar app
# ---------------------------------------------------------------------------


@pytest.mark.usefixtures("state_dir")
def test_the_sidecar_app_serves_the_list() -> None:
    from osprey.interfaces.optimizer_web.app import app

    client = TestClient(app)
    changed = client.post(PATH, json={"hide": [RUN_A]})

    assert changed.status_code == 200
    assert client.get(PATH).json() == {"hidden": [RUN_A]}
