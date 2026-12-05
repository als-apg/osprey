"""The host review closes the push's Publish request (D19, D24).

A push a person confirmed filed a Publish request in the login's spool with
the push id as subject key. When ``push accept`` or ``push reject`` finishes,
the one request whose sender is the push's login and whose subject key is the
push id is closed under the host identity, marked ``via: host``: accept writes
``closed{cause: library_added}``, reject ``closed{cause: library_rejected,
reason}``, both through ``filing.close_by_host``. A push with no request is
reviewed as before, and a failure to write the outcome never fails the review.
An accept of a push whose request is already closed is refused, with the
cause in the line.

The review runs on ``test_push_show``'s harness; the record is a fake client
answering a canned listing, and the outcome lands in the host identity's real
spool directory.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest
import test_push_accept as accept_harness
import test_push_show as harness
import yaml
from tests.agent_record.fakes import FakeRecordClient as _ReadsFake

from osprey.agent_record import contract as c
from osprey.agent_record.client import ClientAnswer
from osprey.integrations.canopy.push import refusals, verbs
from osprey.requests import filing, submit

RID = harness.RID
OTHER_RID = harness.OTHER_RID
HOST = "builder"
PUSHER = "bob"
REVIEWER = "carol"
FILED_AT = "2026-12-01T09:00:00+00:00"

# The harness fixtures, bound by name so pytest finds them in this module.
fake = harness.fake
_base_deployment = harness.deployment

#: Every review runs against the fake container runtime on PATH.
pytestmark = pytest.mark.usefixtures("fake")


class FakeRecordClient(_ReadsFake):
    """The shared fake, answering the request listing as well."""

    def requests_list(self, *, wait: Any = None) -> ClientAnswer:
        return self._answer("requests_list", {"wait": wait})

    def request_get(self, request_id: str, *, wait: Any = None) -> ClientAnswer:
        return self._answer("request_get", {"request_id": request_id, "wait": wait})


def _publish(sender: str = PUSHER, rid: str | None = RID, **fields: Any) -> dict[str, Any]:
    """An open Publish request as the record lists it."""
    data: dict[str, Any] = {
        "id": c.spool_key(sender, f"e-{sender}-{rid}"),
        "kind": "publish",
        "title": "Panel: rf/view",
        "text": "RF overview, used every shift",
        "sender": sender,
        "filed_at": FILED_AT,
        "origin": "canopy",
        "facts": {"panel": "rf/view"},
        "subject_key": rid,
        "client_token": None,
        "state": "open",
        "cause": None,
        "closed_by": None,
        "closed_at": None,
        "close_text": None,
        "checkable": "canopy",
        "stale": None,
        "session_attached": False,
        "thread": [],
        "issue": None,
        "posted": None,
        "seeded": False,
        "change": None,
        "unread": False,
    }
    data.update(fields)
    return data


def _closed(cause: str, by: str, text: str | None = None) -> dict[str, Any]:
    """The wire fields of a Publish request closed by *cause*."""
    return {
        "state": "closed",
        "cause": cause,
        "closed_by": by,
        "closed_at": FILED_AT,
        "close_text": text,
        "checkable": "canopy",
    }


def _client(*requests: dict[str, Any]) -> FakeRecordClient:
    listing = ClientAnswer(
        data={"requests": list(requests), "caller_is_person": False, "caller_is_receiver": True},
        complete=True,
    )
    return FakeRecordClient({"requests_list": listing})


# ---------------------------------------------------------------------------
# The deployment: Requests on, a login wall, a host identity
# ---------------------------------------------------------------------------


def _configure(root: Path, *, requests_on: bool = True, host: str | None = HOST) -> None:
    path = root / "build" / "config.yml"
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    config["modules"]["web_terminals"]["auth"] = {"method": "password"}
    config["requests"] = {"enabled": requests_on}
    if host is not None:
        config["deployment"] = {"host_identity": host}
    path.write_text(yaml.safe_dump(config), encoding="utf-8")


@pytest.fixture
def deployment(_base_deployment: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    _configure(_base_deployment)
    monkeypatch.setattr(submit, "READ_BACK_PAUSE_S", 0.0)
    monkeypatch.delenv(c.RECORD_OFF_ENV, raising=False)
    monkeypatch.setenv("SUDO_USER", "")
    return _base_deployment


@pytest.fixture
def record(monkeypatch: pytest.MonkeyPatch):
    """Install a fake operator record client; the value installs one."""
    opened: list[Any] = []

    def install(client: Any) -> Any:
        @contextmanager
        def _record(_deployment: Any) -> Iterator[Any]:
            opened.append(_deployment)
            yield client

        monkeypatch.setattr(verbs, "_outcome_record", _record)
        return client

    install.opened = opened  # type: ignore[attr-defined]
    return install


def _host_lines(root: Path) -> list[dict[str, Any]]:
    directory = root / "var" / "spool" / HOST
    out: list[dict[str, Any]] = []
    if not directory.is_dir():
        return out
    for path in sorted(directory.iterdir()):
        if path.suffix in (c.OPEN_SUFFIX, c.SEALED_SUFFIX):
            out.extend(json.loads(raw) for raw in path.read_text().splitlines() if raw)
    return out


def _accept(deployment: Path, capsys, monkeypatch) -> tuple[int, str, str]:
    """``push accept``, its library write stubbed to a success: only the outcome is under test."""
    monkeypatch.setattr(verbs, "_accept", lambda *_a, **_k: refusals.EXIT_OK)
    return harness.run(
        deployment,
        "accept",
        f"{PUSHER}/{RID}",
        "--reviewer",
        REVIEWER,
        "--digest",
        "d" * 64,
        capsys=capsys,
    )


def _reject(deployment: Path, capsys, reason: str = "wrong target") -> tuple[int, str, str]:
    """The real ``push reject`` of a checked stage."""
    accept_harness.stage_bundle(deployment, harness.simple_files())
    return harness.run(
        deployment,
        "reject",
        f"{PUSHER}/{RID}",
        "--reviewer",
        REVIEWER,
        "--reason",
        reason,
        capsys=capsys,
    )


# ---------------------------------------------------------------------------
# Both outcomes
# ---------------------------------------------------------------------------


def test_an_accepted_push_closes_its_request_as_added_under_the_host(
    deployment, record, capsys, monkeypatch
):
    request = _publish()
    record(_client(request))

    code, _out, err = _accept(deployment, capsys, monkeypatch)

    assert code == refusals.EXIT_OK, err
    [line] = _host_lines(deployment)
    assert line["kind"] == c.KIND_REQUEST
    body = line["body"]
    assert body[c.REQUEST_EVENT_FIELD] == c.REQUEST_CLOSED
    assert body[c.REQUEST_CAUSE_FIELD] == "library_added"
    assert body[c.REQUEST_VIA_FIELD] == "host"
    assert body[c.REQUEST_ID_FIELD] == request["id"]
    assert "reason" not in body
    assert f"Publish request {request['id']} is closed: library_added" in err


def test_a_rejected_push_closes_its_request_as_rejected_with_the_reason(
    fake, deployment, record, capsys
):
    fake.volume(PUSHER)
    request = _publish()
    record(_client(request))

    code, out, err = _reject(deployment, capsys, reason="wrong target")

    assert code == refusals.EXIT_OK, err
    assert f"rejected {PUSHER}/{RID}" in out
    [line] = _host_lines(deployment)
    body = line["body"]
    assert body[c.REQUEST_EVENT_FIELD] == c.REQUEST_CLOSED
    assert body[c.REQUEST_CAUSE_FIELD] == "library_rejected"
    assert body[c.REQUEST_VIA_FIELD] == "host"
    assert body[c.REQUEST_ID_FIELD] == request["id"]
    assert body["reason"] == "wrong target"
    assert f"Publish request {request['id']} is closed: library_rejected" in err
    # The review itself is logged exactly as before.
    [entry] = accept_harness.log_entries(deployment)
    assert entry["decision"] == "rejected"


def test_the_outcome_line_is_the_line_osprey_requests_writes(
    deployment, record, capsys, monkeypatch, tmp_path
):
    """The same event ``filing.close_by_host`` writes, byte for byte in its body."""
    request = _publish()
    record(_client(request))
    _accept(deployment, capsys, monkeypatch)
    [line] = _host_lines(deployment)

    expected_dir = tmp_path / "expected"
    listing = submit.read_listing(_client(request), wait=c.Drain())
    filing.close_by_host(
        listing.requests[0], "library_added", None, target=filing.Target(spool_dir=expected_dir)
    )
    [expected] = [
        json.loads(raw)
        for path in sorted(expected_dir.iterdir())
        for raw in path.read_text().splitlines()
        if raw
    ]
    assert line["body"] == expected["body"]


# ---------------------------------------------------------------------------
# The one request: sender and push id
# ---------------------------------------------------------------------------


def test_a_push_with_no_request_is_reviewed_as_before(deployment, record, capsys, monkeypatch):
    record(_client())

    code, _out, err = _accept(deployment, capsys, monkeypatch)

    assert code == refusals.EXIT_OK
    assert _host_lines(deployment) == []
    assert f"no Publish request names {PUSHER}/{RID}" in err


def test_another_logins_request_with_the_same_push_id_is_not_touched(
    deployment, record, capsys, monkeypatch
):
    ours = _publish()
    theirs = _publish(sender="alice")
    record(_client(theirs, ours))

    code, _out, _err = _accept(deployment, capsys, monkeypatch)

    assert code == refusals.EXIT_OK
    [line] = _host_lines(deployment)
    assert line["body"][c.REQUEST_ID_FIELD] == ours["id"]
    assert line["body"][c.REQUEST_ID_FIELD] != theirs["id"]


def test_only_another_logins_request_writes_nothing(deployment, record, capsys, monkeypatch):
    record(_client(_publish(sender="alice")))

    code, _out, err = _accept(deployment, capsys, monkeypatch)

    assert code == refusals.EXIT_OK
    assert _host_lines(deployment) == []
    assert "no Publish request names" in err


@pytest.mark.parametrize(
    "other",
    [
        _publish(rid=OTHER_RID),
        _publish(kind="access"),
        _publish(rid=None),
    ],
    ids=["other-push-id", "other-kind", "no-subject-key"],
)
def test_a_request_that_is_not_this_push_is_not_touched(
    deployment, record, capsys, monkeypatch, other
):
    record(_client(other))

    code, _out, _err = _accept(deployment, capsys, monkeypatch)

    assert code == refusals.EXIT_OK
    assert _host_lines(deployment) == []


def test_two_requests_for_one_push_write_nothing(deployment, record, capsys, monkeypatch):
    first = _publish()
    second = _publish(id=c.spool_key(PUSHER, "e-second"))
    record(_client(first, second))

    code, _out, err = _accept(deployment, capsys, monkeypatch)

    assert code == refusals.EXIT_OK
    assert _host_lines(deployment) == []
    assert f"2 Publish requests name {PUSHER}/{RID}" in err


# ---------------------------------------------------------------------------
# A failure never fails the review
# ---------------------------------------------------------------------------


def test_a_failed_outcome_write_leaves_the_review_done(deployment, record, capsys, monkeypatch):
    record(_client(_publish()))

    def broken(*_a: Any, **_k: Any) -> None:
        raise OSError("spool is read-only")

    monkeypatch.setattr(filing, "close_by_host", broken)

    code, _out, err = _accept(deployment, capsys, monkeypatch)

    assert code == refusals.EXIT_OK
    assert _host_lines(deployment) == []
    assert f"the Publish request of {PUSHER}/{RID} was not updated" in err
    assert "spool is read-only" in err


def test_a_rejected_review_survives_a_failed_outcome_write(fake, deployment, record, capsys):
    fake.volume(PUSHER)
    record(_client(_publish(**_closed("library_rejected", HOST, "earlier"))))

    # The request is already closed: close_by_host refuses, the review still stands.
    code, _out, err = _reject(deployment, capsys)

    assert code == refusals.EXIT_OK
    assert _host_lines(deployment) == []
    assert "was not updated" in err
    assert accept_harness.log_entries(deployment)[0]["decision"] == "rejected"


def test_a_record_that_does_not_answer_leaves_the_review_done(deployment, capsys, monkeypatch):
    @contextmanager
    def unavailable(_deployment: Any) -> Iterator[Any]:
        raise RuntimeError("the record did not answer")
        yield  # pragma: no cover

    monkeypatch.setattr(verbs, "_outcome_record", unavailable)

    code, _out, err = _accept(deployment, capsys, monkeypatch)

    assert code == refusals.EXIT_OK
    assert "the record did not answer" in err


def test_no_host_identity_writes_nothing_and_the_review_stands(
    _base_deployment, record, capsys, monkeypatch
):
    _configure(_base_deployment, host=None)
    monkeypatch.setattr(submit, "READ_BACK_PAUSE_S", 0.0)
    record(_client(_publish()))

    code, _out, err = _accept(_base_deployment, capsys, monkeypatch)

    assert code == refusals.EXIT_OK
    assert "was not updated" in err
    assert not (_base_deployment / "var" / "spool").exists() or not any(
        (_base_deployment / "var" / "spool").rglob(f"*{c.SEALED_SUFFIX}")
    )


# ---------------------------------------------------------------------------
# With Requests off, and on a failed review, nothing is asked of the record
# ---------------------------------------------------------------------------


def test_with_requests_off_the_record_is_not_read(_base_deployment, record, capsys, monkeypatch):
    _configure(_base_deployment, requests_on=False)
    record(_client(_publish()))

    code, _out, _err = _accept(_base_deployment, capsys, monkeypatch)

    assert code == refusals.EXIT_OK
    assert record.opened == []
    assert _host_lines(_base_deployment) == []


def test_without_a_login_wall_the_record_is_not_read(_base_deployment, record, capsys, monkeypatch):
    """The harness roster has no wall: no person confirmed a push, so none filed a request."""
    record(_client(_publish()))

    code, _out, _err = _accept(_base_deployment, capsys, monkeypatch)

    assert code == refusals.EXIT_OK
    assert record.opened == []


def test_a_refused_review_writes_no_outcome(deployment, record, monkeypatch):
    record(_client(_publish()))
    monkeypatch.setattr(verbs, "_accept", lambda *_a, **_k: refusals.EXIT_USAGE)

    code = harness.push.main(
        [
            "--repo",
            str(deployment),
            "accept",
            f"{PUSHER}/{RID}",
            "--reviewer",
            REVIEWER,
            "--digest",
            "d" * 64,
        ]
    )

    assert code == refusals.EXIT_USAGE
    assert record.opened == []
    assert _host_lines(deployment) == []


# ---------------------------------------------------------------------------
# A closed request refuses the accept, its cause in the line
# ---------------------------------------------------------------------------


def _stage_push(deployment: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    """A checked stage of the push with its report emit stubbed; the digest ``accept`` takes."""
    _stage, request = accept_harness.stage_bundle(deployment, harness.simple_files())
    judged = verbs.judge(verbs.scan(harness.library_of(deployment)))
    report = {
        "generator": {"schema": "canopy-library-report/1", "canopy_version": "0"},
        "files": {"digest": verbs._overlay_digest(judged, request), "list": []},
    }
    monkeypatch.setattr(verbs, "_emit_report", lambda *_a, **_k: (report, "# md\n"))
    return accept_harness.digest_for(deployment, request)


@pytest.fixture
def staged(fake, deployment, monkeypatch) -> str:
    """The real ``_accept`` runs against this stage."""
    fake.volume(PUSHER)
    return _stage_push(deployment, monkeypatch)


def _real_accept(deployment: Path, digest: str, capsys) -> tuple[int, str, str]:
    return harness.run(
        deployment,
        "accept",
        f"{PUSHER}/{RID}",
        "--reviewer",
        REVIEWER,
        "--digest",
        digest,
        capsys=capsys,
    )


_STAYS = f"The push stays pending; reject {PUSHER}/{RID} to close it."


@pytest.mark.parametrize(
    ("request_fields", "expected"),
    [
        (
            _closed("declined", "alice", "duplicates rf/main"),
            [
                "Not accepted: request {id} was declined by alice.",
                "Reason: duplicates rf/main",
                "Nothing was added to the library.",
                _STAYS,
            ],
        ),
        (
            _closed("declined", "alice"),
            [
                "Not accepted: request {id} was declined by alice.",
                "Nothing was added to the library.",
                _STAYS,
            ],
        ),
        (
            _closed("withdrawn", PUSHER),
            [
                "Not accepted: request {id} was withdrawn by its sender.",
                "Nothing was added to the library.",
                _STAYS,
            ],
        ),
        (
            _closed("library_added", HOST),
            [
                "Not accepted: request {id} is already closed: library_added.",
                "Nothing was added to the library.",
                _STAYS,
            ],
        ),
        (
            _closed("library_rejected", HOST, "wrong target"),
            [
                "Not accepted: request {id} is already closed: library_rejected.",
                "Reason: wrong target",
                "Nothing was added to the library.",
                _STAYS,
            ],
        ),
        (
            _closed("closed", "alice", "handled on the phone"),
            [
                "Not accepted: request {id} is already closed: closed.",
                "Note: handled on the phone",
                "Nothing was added to the library.",
                _STAYS,
            ],
        ),
    ],
    ids=[
        "declined",
        "declined-no-reason",
        "withdrawn",
        "library-added",
        "library-rejected",
        "closed",
    ],
)
def test_a_closed_request_refuses_the_accept_and_changes_nothing(
    deployment, staged, record, capsys, request_fields, expected
):
    request = _publish(**request_fields)
    record(_client(request))
    library = harness.library_of(deployment)
    before = accept_harness.library_files(library)

    code, out, err = _real_accept(deployment, staged, capsys)

    assert code == refusals.EXIT_REQUEST_CLOSED
    assert err.splitlines() == [f"push: {line.format(id=request['id'])}" for line in expected]
    assert out == ""
    # Nothing in the library, nothing logged, nothing written to the request.
    assert accept_harness.library_files(library) == before
    assert accept_harness.log_entries(deployment) == []
    assert accept_harness.replaced_dirs(deployment, PUSHER) == []
    assert _host_lines(deployment) == []


@pytest.mark.parametrize(
    ("request_fields", "outcome_line"),
    [
        ({}, "is closed: library_added"),
        (
            {"thread": [{"author": "alice", "at": FILED_AT, "text": "which ring?"}]},
            "is closed: library_added",
        ),
    ],
    ids=["open", "replied"],
)
def test_an_open_request_lets_the_accept_go_on(
    deployment, staged, record, capsys, request_fields, outcome_line
):
    record(_client(_publish(**request_fields)))

    code, _out, err = _real_accept(deployment, staged, capsys)

    assert code == refusals.EXIT_OK, err
    assert accept_harness.accepted_pairs(deployment) == [(PUSHER, RID)]
    assert outcome_line in err
    assert "Not accepted" not in err


def test_with_no_request_the_accept_goes_on(deployment, staged, record, capsys):
    record(_client())

    code, _out, err = _real_accept(deployment, staged, capsys)

    assert code == refusals.EXIT_OK, err
    assert accept_harness.accepted_pairs(deployment) == [(PUSHER, RID)]
    assert _host_lines(deployment) == []


def test_another_logins_closed_request_does_not_refuse(deployment, staged, record, capsys):
    record(_client(_publish(sender="alice", **_closed("declined", "carol", "no"))))

    code, _out, err = _real_accept(deployment, staged, capsys)

    assert code == refusals.EXIT_OK, err
    assert accept_harness.accepted_pairs(deployment) == [(PUSHER, RID)]


def test_with_requests_off_a_closed_request_is_not_read(
    _base_deployment, fake, record, capsys, monkeypatch
):
    _configure(_base_deployment, requests_on=False)
    fake.volume(PUSHER)
    digest = _stage_push(_base_deployment, monkeypatch)
    record(_client(_publish(**_closed("declined", "alice", "no"))))

    code, _out, err = _real_accept(_base_deployment, digest, capsys)

    assert code == refusals.EXIT_OK, err
    assert accept_harness.accepted_pairs(_base_deployment) == [(PUSHER, RID)]
    assert record.opened == []


def test_a_record_that_cannot_be_read_lets_the_accept_go_on(
    deployment, staged, capsys, monkeypatch
):
    @contextmanager
    def unavailable(_deployment: Any) -> Iterator[Any]:
        raise RuntimeError("the record did not answer")
        yield  # pragma: no cover

    monkeypatch.setattr(verbs, "_outcome_record", unavailable)

    code, _out, err = _real_accept(deployment, staged, capsys)

    assert code == refusals.EXIT_OK, err
    assert accept_harness.accepted_pairs(deployment) == [(PUSHER, RID)]
    assert f"the Publish request of {PUSHER}/{RID} was not read" in err
    assert f"the Publish request of {PUSHER}/{RID} was not updated" in err


def test_reject_of_a_withdrawn_request_is_unchanged(fake, deployment, record, capsys):
    fake.volume(PUSHER)
    record(_client(_publish(**_closed("withdrawn", PUSHER))))

    code, out, _err = _reject(deployment, capsys)

    assert code == refusals.EXIT_OK
    assert f"rejected {PUSHER}/{RID}" in out
    assert accept_harness.log_entries(deployment)[0]["decision"] == "rejected"
