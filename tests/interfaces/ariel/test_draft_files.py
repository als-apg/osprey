"""The files a logbook draft owns: staging, adding, looking up and removing them."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import pytest
from fastapi import FastAPI, Request
from fastapi.testclient import TestClient

import osprey.interfaces.ariel.api.drafts as drafts_mod
from osprey.interfaces.ariel.api.drafts import (
    DRAFT_TTL_SECONDS,
    draft_router,
    stage_draft_files,
    write_draft,
)
from osprey.interfaces.common_middleware import OWNER_STATE_KEY
from osprey.services.ariel_search.screen_record import MAX_RECORDS, parse_record, write_record_list

PNG = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR" + b"\x00" * 24
DRAFT = "draft-0123456789ab"


def _record(title: str = "RF overview") -> bytes:
    """A valid screen record without widgets."""
    record = {
        "format": "canopy-screen-record",
        "version": 1,
        "origin": "window",
        "status": "drawn",
        "valueSource": "live",
        "target": {"label": "Production", "binding": "prod"},
        "screen": {
            "category": "library",
            "id": "sr/rf-overview",
            "rev": "3f2a9c1",
            "title": title,
            "macros": {},
            "source": {"type": "bob-converter"},
        },
        "openedAt": "2026-12-21T16:00:00.000Z",
        "capturedAt": "2026-12-21T16:05:12.345Z",
        "view": {"tabs": {}},
        "widgets": [],
        "writes": [],
        "truncated": None,
    }
    data = json.dumps(record, separators=(",", ":")).encode()
    assert parse_record(data) is not None
    return data


@pytest.fixture
def store(tmp_path, monkeypatch) -> Path:
    drafts_dir = tmp_path / "drafts"
    monkeypatch.setattr(drafts_mod, "_drafts_dir", lambda: drafts_dir)
    return drafts_dir


@pytest.fixture
def client(store) -> TestClient:
    """The draft routes; the header ``as`` stands in for the gate naming the caller."""
    assert not store.exists()
    app = FastAPI()

    @app.middleware("http")
    async def name_the_caller(request: Request, call_next):
        if "as" in request.headers:
            setattr(request.state, OWNER_STATE_KEY, request.headers["as"])
        return await call_next(request)

    app.include_router(draft_router)
    return TestClient(app)


def _parts(files=(), records=()):
    return [("files", (name, data)) for name, data in files] + [
        ("records", (name, data)) for name, data in records
    ]


def _create(client, *, files=(), records=(), caller="alice", **fields):
    return client.post(
        "/api/drafts/screen",
        data={"subject": "RF overview", "details": "Production", **fields},
        files=_parts(files, records),
        headers={"as": caller} if caller else {},
    )


def _add(client, draft_id, *, files=(), records=(), caller="alice"):
    return client.post(
        "/api/drafts/files",
        data={"draft_id": draft_id},
        files=_parts(files, records),
        headers={"as": caller} if caller else {},
    )


def _names(client, draft_id) -> list[str]:
    paths = client.get(f"/api/drafts/{draft_id}").json()["attachment_paths"]
    return [Path(path).name for path in paths]


def _served(client, draft_id, name) -> bytes:
    response = client.get(f"/api/drafts/{draft_id}/attachments/{name}")
    assert response.status_code == 200, response.text
    return response.content


def _newest(client, caller="alice"):
    return client.get("/api/drafts/screen", headers={"as": caller}).json()["draft"]


def _age(path: Path, seconds: float) -> None:
    then = time.time() - seconds
    os.utime(path, (then, then))


def test_a_draft_created_with_two_files_serves_both(client):
    record = _record()
    response = _create(
        client,
        files=[("shot.png", PNG)],
        records=[("record.json", record)],
        logbook="Operations",
        tags="rf, night ,",
    )
    assert response.status_code == 200, response.text
    draft_id = response.json()["draft_id"]

    assert _names(client, draft_id) == ["shot.png", "record.json"]
    assert _served(client, draft_id, "shot.png") == PNG
    assert _served(client, draft_id, "record.json") == record
    draft = client.get(f"/api/drafts/{draft_id}").json()
    assert (draft["subject"], draft["details"]) == ("RF overview", "Production")
    assert (draft["logbook"], draft["tags"]) == ("Operations", ["rf", "night"])
    # Metadata is posted back when the draft is submitted; the store's own marks stay out of it.
    assert draft["metadata"] is None


def test_equal_names_both_survive(client):
    draft_id = _create(client, files=[("shot.png", b"one"), ("shot.png", b"two")]).json()[
        "draft_id"
    ]
    _add(client, draft_id, files=[("SHOT.png", b"three")])

    names = _names(client, draft_id)
    assert len({name.casefold() for name in names}) == 3
    assert [_served(client, draft_id, name) for name in names] == [b"one", b"two", b"three"]


def test_files_added_later_are_served(client):
    draft_id = _create(client, files=[("a.png", PNG)]).json()["draft_id"]
    record = _record("Vacuum")
    response = _add(client, draft_id, files=[("b.png", b"b")], records=[("record.json", record)])

    assert response.status_code == 200, response.text
    assert _names(client, draft_id) == ["a.png", "b.png", "record.json"]
    assert _served(client, draft_id, "b.png") == b"b"
    assert _served(client, draft_id, "record.json") == record


def test_a_ninth_record_is_refused(client, store):
    records = [("record.json", _record(f"Screen {n}")) for n in range(MAX_RECORDS)]
    draft_id = _create(client, records=records).json()["draft_id"]

    response = _add(client, draft_id, files=[("x.png", PNG)], records=[("r.json", _record())])
    assert response.status_code == 409
    assert response.json()["code"] == "too_many"
    assert len(_names(client, draft_id)) == MAX_RECORDS
    assert len(list((store / draft_id).iterdir())) == MAX_RECORDS
    # A picture alone still fits.
    assert _add(client, draft_id, files=[("x.png", PNG)]).status_code == 200


def test_records_in_a_list_file_and_among_plain_files_count(client, store):
    record = parse_record(_record())
    assert record is not None
    full = write_record_list([record] * MAX_RECORDS)
    draft_id = _create(client, files=[("screen-records.json", full)]).json()["draft_id"]

    assert _add(client, draft_id, files=[("r.json", _record())]).json()["code"] == "too_many"
    refused = _create(client, files=[("l.json", full)], records=[("r.json", _record())])
    assert refused.json()["code"] == "too_many"
    assert [path.stem for path in store.glob("*.json")] == [draft_id]


@pytest.mark.parametrize("caller", ["bob", None])
def test_another_callers_draft_is_refused_like_a_missing_one(client, caller):
    draft_id = _create(client, files=[("a.png", PNG)]).json()["draft_id"]

    response = _add(client, draft_id, files=[("b.png", PNG)], caller=caller)
    assert response.status_code == 404
    assert response.json() == {"detail": f"Draft {draft_id} not found", "code": "draft_gone"}
    assert _names(client, draft_id) == ["a.png"]
    assert _add(client, DRAFT, files=[("b.png", PNG)]).json()["code"] == "draft_gone"


def test_a_draft_nobody_owns_is_not_a_named_callers(client):
    write_draft(DRAFT, {"draft_id": DRAFT, "subject": "s", "details": "d"})
    assert _add(client, DRAFT, files=[("b.png", PNG)]).json()["code"] == "draft_gone"
    assert _add(client, DRAFT, files=[("b.png", PNG)], caller=None).status_code == 200


def test_a_malformed_draft_id_is_refused(client):
    assert _add(client, "../escape", files=[("b.png", PNG)]).status_code == 422


def test_an_invalid_record_is_refused_and_nothing_is_kept(client, store):
    broken = _record().replace(b'"version":1', b'"version":99')
    response = _create(client, files=[("a.png", PNG)], records=[("record.json", broken)])
    assert response.status_code == 422
    assert response.json()["code"] == "invalid_record"
    assert not store.exists() or not list(store.iterdir())

    draft_id = _create(client, files=[("a.png", PNG)]).json()["draft_id"]
    assert _add(client, draft_id, records=[("r.json", broken)]).json()["code"] == "invalid_record"
    assert _names(client, draft_id) == ["a.png"]
    # Not offered as a record, the same bytes are an ordinary file.
    assert _add(client, draft_id, files=[("r.json", broken)]).status_code == 200


def test_a_file_above_the_attachment_limit_is_refused(client, store, monkeypatch):
    monkeypatch.setattr("osprey.services.ariel_search.attachments.max_attachment_bytes", lambda: 10)
    assert _create(client, files=[("a.png", PNG)]).status_code == 400
    assert not store.exists() or not list(store.iterdir())


def test_deleting_a_draft_removes_its_files_only(client, store, tmp_path):
    outside = tmp_path / "plot.png"
    outside.write_bytes(PNG)
    kept = _create(client, files=[("a.png", PNG)]).json()["draft_id"]
    staged = stage_draft_files(DRAFT, [("b.png", PNG)])
    write_draft(
        DRAFT,
        {
            "draft_id": DRAFT,
            "subject": "s",
            "details": "d",
            "attachment_paths": [str(outside), *staged],
        },
    )

    assert client.delete(f"/api/drafts/{DRAFT}").status_code == 204
    assert not (store / DRAFT).exists()
    assert outside.exists()
    assert _served(client, kept, "a.png") == PNG


def test_expiring_a_draft_removes_its_files(client, store):
    draft_id = _create(client, files=[("a.png", PNG)]).json()["draft_id"]
    _age(store / f"{draft_id}.json", DRAFT_TTL_SECONDS + 60)

    assert _newest(client) is None
    assert not (store / draft_id).exists()
    assert _add(client, draft_id, files=[("b.png", PNG)]).json()["code"] == "draft_gone"


def test_files_without_a_draft_expire_by_their_own_age(client, store):
    stage_draft_files(DRAFT, [("a.png", PNG)])
    client.get("/api/drafts")
    assert (store / DRAFT).exists()

    _age(store / DRAFT, DRAFT_TTL_SECONDS + 60)
    client.get("/api/drafts")
    assert not (store / DRAFT).exists()


def test_the_newest_screen_draft_is_the_callers_own(client, store):
    assert _newest(client) is None
    first = _create(client).json()["draft_id"]
    second = _create(client).json()["draft_id"]
    bobs = _create(client, caller="bob").json()["draft_id"]
    client.post("/api/drafts", json={"subject": "typed", "details": "by hand"})
    _age(store / f"{first}.json", 120)
    _age(store / f"{second}.json", 60)

    assert _newest(client) == second
    assert _newest(client, "bob") == bobs
    # The hour starts again with an added file, and the draft becomes the newest.
    _add(client, first, files=[("a.png", PNG)])
    assert _newest(client) == first
    client.delete(f"/api/drafts/{first}")
    assert _newest(client) == second


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("../../etc/passwd", "passwd"),
        ("C:\\shots\\a.png", "a.png"),
        ("..", "attachment"),
        ("a\0b.png", "ab.png"),
        (".hidden", ".hidden"),
    ],
)
def test_a_staged_name_stays_in_the_drafts_directory(store, name, expected):
    (path,) = stage_draft_files(DRAFT, [(name, b"x")])
    assert Path(path) == store.resolve() / DRAFT / expected
    assert Path(path).read_bytes() == b"x"


@pytest.mark.usefixtures("store")
def test_long_equal_names_fit_and_stay_apart():
    paths = stage_draft_files(DRAFT, [("ü" * 300 + ".png", b"1"), ("ü" * 300 + ".png", b"2")])
    assert [Path(path).read_bytes() for path in paths] == [b"1", b"2"]
    assert all(path.endswith(".png") for path in paths)


def test_staging_avoids_names_the_draft_has_elsewhere_and_takes_a_store(store, tmp_path):
    other = tmp_path / "other"
    (path,) = stage_draft_files(
        DRAFT, [("plot.png", PNG)], drafts_dir=other, existing=["/artifacts/plot.png"]
    )
    assert Path(path) == other.resolve() / DRAFT / "plot-2.png"
    assert not store.exists()
    with pytest.raises(ValueError, match="Invalid draft id"):
        stage_draft_files("../x", [("a", b"")])


def test_a_failed_write_leaves_no_files(client, store, monkeypatch):
    draft_id = _create(client, files=[("a.png", PNG)]).json()["draft_id"]

    def fail(*args):
        raise OSError("disk full")

    monkeypatch.setattr(drafts_mod, "write_draft", fail)
    for call in (
        lambda: _create(client, files=[("b.png", PNG)]),
        lambda: _add(client, draft_id, files=[("b.png", PNG)]),
    ):
        with pytest.raises(OSError):
            call()
    assert [path.name for path in store.iterdir() if path.is_dir()] == [draft_id]
    assert [path.name for path in (store / draft_id).iterdir()] == ["a.png"]
