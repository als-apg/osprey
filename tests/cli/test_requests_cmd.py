"""Tests for ``osprey requests`` (``osprey.cli.requests_cmd``).

Two layers:

* **A fake record client** for every verb: how a listing and one request are
  rendered (table and JSON), each filter and mark, how a closed thread says
  how it closed and an open one what closes it, what each answer writes to
  the host spool (``via: "host"``), and how each broken rule stops the verb
  non-zero with its reason before anything is written.
* **A real host-local record**: a person files a request, the host answers it
  with this command, and the person's own read shows the answer.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import click
import pytest
import yaml
from click.testing import CliRunner

from osprey.agent_record import contract as c
from osprey.agent_record import credentials as creds
from osprey.agent_record import host as hr
from osprey.agent_record.client import URL_ENV, ClientAnswer, RecordClient
from osprey.cli import requests_cmd
from osprey.cli.main import cli
from osprey.cli.requests_cmd import requests
from osprey.requests import filing, submit
from osprey_connectors_tests._harness._ports import reserved_port
from tests.agent_record.fakes import FakeRecordClient as _ReadsFake


class FakeRecordClient(_ReadsFake):
    """The shared fake, answering the two request reads as well."""

    def requests_list(self, *, wait: Any = None) -> ClientAnswer:
        return self._answer("requests_list", {"wait": wait})

    def request_get(self, request_id: str, *, wait: Any = None) -> ClientAnswer:
        return self._answer("request_get", {"request_id": request_id, "wait": wait})


HOST = "builder"
ALICE = "alice"
REQUEST_ID = c.spool_key(ALICE, "e1")
FILED_AT = "2026-11-30T09:00:00+00:00"


# ---------------------------------------------------------------------------
# A deployment repo
# ---------------------------------------------------------------------------


def _config(root: Path, port: int, *, enabled: bool = True) -> dict[str, Any]:
    return {
        "project_name": "reqcli",
        "project_root": str(root),
        "build_dir": "./build",
        "deployment": {
            "host_identity": HOST,
            "request_standing": {
                ALICE: {"person": True, "request_receiver": False},
                "carol": {"person": True, "request_receiver": True},
            },
        },
        "agent_record": {"port": port, "backend": "embedded"},
        "modules": {"web_terminals": {"enabled": True, "users": [ALICE, "carol"]}},
        "requests": {"enabled": enabled},
    }


def _make_repo(
    tmp_path: Path, *, port: int = 1, enabled: bool = True, logins: bool = False
) -> tuple[Path, dict[str, Any]]:
    root = (tmp_path / "deployment").resolve()
    (root / "build").mkdir(parents=True)
    (root / "profile.yml").write_text("preset: hello-world\n", encoding="utf-8")
    config = _config(root, port, enabled=enabled)
    (root / "build" / "config.yml").write_text(yaml.safe_dump(config), encoding="utf-8")
    if logins:
        creds.ensure_agent_record_credentials(root, config, reader_keys=False)
    return root, config


def _host_lines(root: Path) -> list[dict[str, Any]]:
    """Every spool line the host identity's spool holds."""
    directory = root / "var" / "spool" / HOST
    out: list[dict[str, Any]] = []
    if not directory.is_dir():
        return out
    for path in sorted(directory.iterdir()):
        if path.suffix in (c.OPEN_SUFFIX, c.SEALED_SUFFIX):
            out.extend(json.loads(raw) for raw in path.read_text().splitlines() if raw)
    return out


# ---------------------------------------------------------------------------
# A fake record
# ---------------------------------------------------------------------------


def _request(**fields: Any) -> dict[str, Any]:
    data: dict[str, Any] = {
        "id": REQUEST_ID,
        "kind": "access",
        "title": "Read the RF archive",
        "text": "for the lifetime study",
        "sender": ALICE,
        "filed_at": FILED_AT,
        "origin": "form",
        "facts": {"tool": "caput"},
        "subject_key": None,
        "client_token": None,
        "state": "open",
        "cause": None,
        "closed_by": None,
        "closed_at": None,
        "close_text": None,
        "checkable": None,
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


def _listing(*items: dict[str, Any]) -> ClientAnswer:
    return ClientAnswer(
        data={
            "requests": list(items),
            "caller_is_person": False,
            "caller_is_receiver": True,
        },
        complete=True,
    )


def _fake(*items: dict[str, Any], after: dict[str, Any] | None = None, **kw: Any):
    """A record answering *items* as the list, and *after* on every ``request_get``."""
    answers: dict[str, Any] = {"requests_list": _listing(*items)}
    got = after if after is not None else (items[0] if items else None)
    answers["request_get"] = ClientAnswer(data=got, complete=True)
    return FakeRecordClient(answers, **kw)


@pytest.fixture
def use_fake(monkeypatch: pytest.MonkeyPatch):
    """Point the command at a fake client; the fixture value installs one."""

    def install(client: FakeRecordClient) -> FakeRecordClient:
        @contextmanager
        def _client(_deployment: Any) -> Iterator[FakeRecordClient]:
            yield client

        monkeypatch.setattr(requests_cmd, "_record_client", _client)
        return client

    monkeypatch.setattr(submit, "READ_BACK_PAUSE_S", 0.0)
    monkeypatch.delenv(c.RECORD_OFF_ENV, raising=False)
    return install


def _run(*args: str) -> Any:
    # Wide enough that no table cell wraps a phrase a test looks for.
    return CliRunner().invoke(requests, list(args), env={"COLUMNS": "220"})


#: An Access request a start checks: write access on the sender's login, no facts.
WRITE_ACCESS = {"facts": {}, "subject_key": "write_access"}


def _checked(**fields: Any) -> dict[str, Any]:
    """An open Access request a start checks."""
    return _request(**{**WRITE_ACCESS, "checkable": "start", **fields})


def _closed(cause: str, by: str = HOST, text: str | None = None, **fields: Any) -> dict[str, Any]:
    """*fields* on a request closed with *cause* by *by*; a close by the host is marked so."""
    fields.setdefault("closed_via", "host" if by == HOST else None)
    return _request(
        state="closed", cause=cause, closed_by=by, closed_at=FILED_AT, close_text=text, **fields
    )


def _notice(**fields: Any) -> dict[str, Any]:
    data = {
        "id": c.spool_key(HOST, "n1"),
        "kind": "notice",
        "sender": HOST,
        "title": "Beam studies",
    }
    data.update(fields)
    return _request(**data)


# ---------------------------------------------------------------------------
# Registration and help
# ---------------------------------------------------------------------------

VERBS = ("list", "show", "reply", "decline", "close", "notice", "withdraw", "prepare", "answered")


def test_the_group_is_registered_on_osprey_with_exactly_its_verbs() -> None:
    result = CliRunner().invoke(cli, ["requests", "--help"])
    assert result.exit_code == 0, result.output
    for verb in VERBS:
        assert verb in result.output
    ctx = click.Context(requests, info_name="requests")
    assert set(requests.list_commands(ctx)) == set(VERBS)


@pytest.mark.parametrize("verb", [None, *VERBS])
def test_no_help_text_names_accept_live_or_waiting(verb: str | None) -> None:
    args = ["--help"] if verb is None else [verb, "--help"]
    result = _run(*args)
    assert result.exit_code == 0, result.output
    for word in ("accept", "accepted", "live", "waiting", "mirror"):
        assert not re.search(rf"\b{word}\b", result.output, re.IGNORECASE), (verb, word)


def test_the_group_help_says_which_answer_fits_which_thread() -> None:
    result = _run("--help")
    assert "decline  a thread a start or the CANOPY host review checks" in result.output
    assert "close    a thread nothing checks, or one marked stale" in result.output


# ---------------------------------------------------------------------------
# list
# ---------------------------------------------------------------------------


def test_list_shows_every_request_with_its_state_and_marks(tmp_path: Path, use_fake) -> None:
    root, _ = _make_repo(tmp_path)
    use_fake(
        _fake(
            _request(session_attached=True),
            _closed(
                "declined",
                "carol",
                "Use the test lane",
                id=c.spool_key("bob", "e2"),
                sender="bob",
                title="Seeded from a scenario",
                seeded=True,
            ),
            _checked(
                id=c.spool_key("bob", "e3"),
                sender="bob",
                title="Tier no longer on the roster",
                stale="bob is not on the roster",
                checkable=None,
            ),
            _request(
                id=c.spool_key("bob", "e4"),
                sender="bob",
                title="Archiver gap",
                kind="problem",
                issue={"key": "k1", "title": "t", "body": "b", "labels": [], "by": "carol"},
            ),
        )
    )

    result = _run("list", "--repo", str(root))

    assert result.exit_code == 0, result.output
    assert "Read the RF archive" in result.output
    assert "closed (declined)" in result.output
    for mark in ("seeded", "stale", "session", "issue"):
        assert mark in result.output
    assert "mirror" not in result.output
    assert "2026-11-30 09:00" in result.output


def test_list_reads_after_a_drain(tmp_path: Path, use_fake) -> None:
    root, _ = _make_repo(tmp_path)
    client = use_fake(_fake(_request()))
    assert _run("list", "--repo", str(root)).exit_code == 0
    (call,) = client.calls_to("requests_list")
    assert isinstance(call["wait"], c.Drain)


def test_list_filters_by_state_and_kind_and_prints_json(tmp_path: Path, use_fake) -> None:
    root, _ = _make_repo(tmp_path)
    use_fake(
        _fake(
            _request(),
            _request(id=c.spool_key("bob", "e2"), kind="publish"),
            _closed("closed", "carol", "done", id=c.spool_key("bob", "e3")),
        )
    )

    result = _run("list", "--state", "open", "--kind", "access", "--json", "--repo", str(root))

    assert result.exit_code == 0, result.output
    document = json.loads(result.stdout)
    assert [r["id"] for r in document["requests"]] == [REQUEST_ID]


@pytest.mark.parametrize("state", ["waiting", "accepted", "live", "declined"])
def test_list_refuses_a_state_threads_do_not_have(state: str) -> None:
    result = _run("list", "--state", state)
    assert result.exit_code != 0
    assert state in result.output


def test_list_says_so_when_nothing_matches(tmp_path: Path, use_fake) -> None:
    root, _ = _make_repo(tmp_path)
    use_fake(_fake(_request()))
    result = _run("list", "--state", "closed", "--repo", str(root))
    assert result.exit_code == 0, result.output
    assert "No requests match" in result.output


def test_list_stops_when_the_record_does_not_answer(tmp_path: Path, use_fake) -> None:
    root, _ = _make_repo(tmp_path)
    use_fake(FakeRecordClient(unavailable="connection refused"))
    result = _run("list", "--repo", str(root))
    assert result.exit_code != 0
    assert "did not answer" in result.output


PR_URL = "https://forge.example/group/limits/pull/7"


def _change(**fields: Any) -> dict[str, Any]:
    change: dict[str, Any] = dict.fromkeys(
        ("prepared", "field", "old", "new", "skipped", "held_by", "closed", "error")
    )
    change.update(fields)
    return change


_PREPARED = {"prepared": PR_URL, "field": "max_value", "old": 10, "new": 14}


@pytest.mark.parametrize(
    ("state", "change", "marked"),
    [
        ("open", _change(**_PREPARED), True),
        ("open", _change(**_PREPARED, closed="closed"), False),
        ("closed", _change(**_PREPARED), False),
        ("open", _change(skipped="the limits already admit 14"), False),
        ("open", None, False),
    ],
    ids=["open", "change-closed", "thread-closed", "skipped", "none"],
)
def test_list_marks_an_open_request_with_an_open_prepared_change(
    tmp_path: Path, use_fake, state: str, change: Any, marked: bool
) -> None:
    root, _ = _make_repo(tmp_path)
    use_fake(_fake(_request(kind="machine_data", state=state, change=change)))

    result = _run("list", "--repo", str(root))

    assert result.exit_code == 0, result.output
    assert ("change prepared" in result.output) is marked


def test_every_verb_refuses_when_requests_are_off(tmp_path: Path, use_fake) -> None:
    root, _ = _make_repo(tmp_path, enabled=False)
    client = use_fake(_fake(_request()))
    result = _run("list", "--repo", str(root))
    assert result.exit_code != 0
    assert "Requests are off" in result.output
    assert client.calls == []


# ---------------------------------------------------------------------------
# show
# ---------------------------------------------------------------------------


def _show(root: Path) -> Any:
    return _run("show", REQUEST_ID, "--repo", str(root))


def _thread_authors(output: str) -> str:
    """The text of ``show`` after its facts table: the request text and its thread."""
    return output.split("Closing", 1)[-1]


def _row(output: str, label: str) -> str:
    """The one table row of ``show`` whose field is *label*."""
    (row,) = [r for r in output.splitlines() if re.match(rf"\W*{re.escape(label)}\s{{2}}", r)]
    return row


def test_show_prints_the_request_with_its_thread(tmp_path: Path, use_fake) -> None:
    root, _ = _make_repo(tmp_path)
    item = _request(
        thread=[
            {"author": HOST, "at": FILED_AT, "text": "Which lane do you need?", "via": "host"},
            {"author": ALICE, "at": FILED_AT, "text": "The test lane.", "via": None},
        ]
    )
    use_fake(_fake(item))

    result = _show(root)

    assert result.exit_code == 0, result.output
    assert "Read the RF archive" in result.output
    assert "for the lifetime study" in result.output
    assert "Which lane do you need?" in result.output
    assert "the host" in result.output
    assert HOST not in _thread_authors(result.output)
    assert "The test lane." in result.output
    assert "caput" in result.output


@pytest.mark.parametrize(
    ("item", "line"),
    [
        (
            _checked(),
            "a start that lifts the refusal: osprey up -d --build, "
            "or osprey requests answered after a build",
        ),
        (
            _request(kind="publish", subject_key="push-1", checkable="canopy"),
            "the CANOPY host review: accept adds it to the library, reject closes it",
        ),
        (_request(), "nothing closes this on its own; a receiver closes it with a note"),
        (
            _notice(),
            "a receiver or the host withdraws it; it ends 30 days after it was posted",
        ),
    ],
    ids=["start", "canopy", "nothing", "notice"],
)
def test_show_says_what_closes_an_open_thread(
    tmp_path: Path, use_fake, item: dict[str, Any], line: str
) -> None:
    root, _ = _make_repo(tmp_path)
    use_fake(_fake(item))

    result = _run("show", item["id"], "--repo", str(root))

    assert result.exit_code == 0, result.output
    assert line in _row(result.output, "Closing")
    assert " Closed " not in result.output


def test_show_a_stale_thread_says_why_and_that_nothing_closes_it(tmp_path: Path, use_fake) -> None:
    root, _ = _make_repo(tmp_path)
    use_fake(_fake(_checked(stale="alice is not on the roster", checkable=None)))

    result = _show(root)

    assert result.exit_code == 0, result.output
    assert "alice is not on the roster" in _row(result.output, "Stale")
    assert "nothing closes this on its own" in _row(result.output, "Closing")


@pytest.mark.parametrize(
    ("item", "line"),
    [
        (_closed("lifted", text="the built limits admit 14"), "lifted by a start: the built"),
        (_closed("library_added", kind="publish"), "added to the library in the host review"),
        (
            _closed("library_rejected", text="duplicate panel", kind="publish"),
            "rejected in the host review: duplicate panel",
        ),
        (_closed("declined", "carol", "Use the test lane"), "declined by carol: Use the test lane"),
        (_closed("closed", "carol", "Granted in the roster"), "closed by carol: Granted in the"),
        (_closed("withdrawn", ALICE), "withdrawn by its sender"),
        (_closed("withdrawn", "carol", id=REQUEST_ID, kind="notice"), "withdrawn by carol"),
        (_closed("declined", HOST, "Use the test lane"), "declined by the host: Use the test"),
        (_closed("closed", HOST, "Granted"), "closed by the host: Granted"),
        (_closed("withdrawn", HOST, id=REQUEST_ID, kind="notice"), "withdrawn by the host"),
        (_closed("expired", None, kind="notice"), "expired after 30 days"),
    ],
    ids=[
        "lifted",
        "added",
        "rejected",
        "declined",
        "closed",
        "withdrawn",
        "notice",
        "host-declined",
        "host-closed",
        "host-withdrawn",
        "expired",
    ],
)
def test_show_says_how_a_closed_thread_closed(
    tmp_path: Path, use_fake, item: dict[str, Any], line: str
) -> None:
    root, _ = _make_repo(tmp_path)
    use_fake(_fake(item))

    result = _show(root)

    assert result.exit_code == 0, result.output
    assert line in _row(result.output, "Closed")
    assert "Closing" not in result.output


@pytest.mark.parametrize(
    ("posted", "line"),
    [
        ({"url": "https://forge.example/group/ops/issues/12"}, "https://forge.example/group/ops"),
        ({"error": "forge answered 403", "permanent": True}, "not posted: forge answered 403"),
        ({"error": "forge answered 502", "permanent": False}, "not posted yet: forge answered"),
        (None, "confirmed by carol, not posted yet"),
    ],
    ids=["posted", "failed", "retrying", "pending"],
)
def test_show_prints_the_issue_line(
    tmp_path: Path, use_fake, posted: dict[str, Any] | None, line: str
) -> None:
    root, _ = _make_repo(tmp_path)
    issue = {"key": "k1", "title": "t", "body": "b", "labels": [], "by": "carol", "at": FILED_AT}
    use_fake(_fake(_request(kind="problem", issue=issue, posted=posted)))

    result = _show(root)

    assert result.exit_code == 0, result.output
    assert line in _row(result.output, "Issue")


@pytest.mark.parametrize("attached", [True, False])
def test_show_marks_an_attached_session(tmp_path: Path, use_fake, attached: bool) -> None:
    root, _ = _make_repo(tmp_path)
    use_fake(_fake(_request(session_attached=attached)))

    result = _show(root)

    assert result.exit_code == 0, result.output
    assert ("attached; receivers can read it up to the filing" in result.output) is attached
    assert "Issue" not in result.output


@pytest.mark.parametrize(
    ("change", "line"),
    [
        (_change(**_PREPARED), f"{PR_URL} (max_value: 10 -> 14)"),
        (
            _change(skipped="the limits already admit 14"),
            "not prepared: the limits already admit 14",
        ),
        (_change(error="forge answered 403"), "failed: forge answered 403"),
        (
            _change(**_PREPARED, error="forge answered 502"),
            f"failed: forge answered 502 ({PR_URL})",
        ),
        (_change(**_PREPARED, closed="merged"), f"merged: {PR_URL}"),
    ],
    ids=["prepared", "skipped", "failed", "close-failed", "closed"],
)
def test_show_prints_the_change_line(
    tmp_path: Path, use_fake, change: dict[str, Any], line: str
) -> None:
    root, _ = _make_repo(tmp_path)
    use_fake(_fake(_request(kind="machine_data", change=change)))

    result = _show(root)

    assert result.exit_code == 0, result.output
    assert line in _row(result.output, "Change")


@pytest.mark.parametrize("change", [None, _change()], ids=["absent", "empty"])
def test_show_prints_no_change_line_without_a_change(tmp_path: Path, use_fake, change: Any) -> None:
    root, _ = _make_repo(tmp_path)
    use_fake(_fake(_request(change=change)))

    result = _show(root)

    assert result.exit_code == 0, result.output
    assert "Change" not in result.output


def test_show_json_is_the_record_answer(tmp_path: Path, use_fake) -> None:
    root, _ = _make_repo(tmp_path)
    use_fake(_fake(_request()))
    result = _run("show", REQUEST_ID, "--json", "--repo", str(root))
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)["id"] == REQUEST_ID


def test_show_an_unknown_id_is_non_zero(tmp_path: Path, use_fake) -> None:
    root, _ = _make_repo(tmp_path)
    use_fake(FakeRecordClient({"request_get": ClientAnswer(data=None, complete=True)}))
    result = _run("show", "sp:alice:nope", "--repo", str(root))
    assert result.exit_code != 0
    assert "No request sp:alice:nope" in result.output


# ---------------------------------------------------------------------------
# Answers: what lands in the host spool
# ---------------------------------------------------------------------------


def test_reply_writes_one_host_line_and_reads_it_back(tmp_path: Path, use_fake) -> None:
    root, _ = _make_repo(tmp_path)
    after = _request(thread=[{"author": HOST, "at": FILED_AT, "text": "On it", "via": "host"}])
    client = use_fake(_fake(_request(), after=after))

    result = _run("reply", REQUEST_ID, "On it", "--repo", str(root))

    assert result.exit_code == 0, result.output
    (line,) = _host_lines(root)
    assert line["kind"] == c.KIND_REQUEST
    assert line["body"][c.REQUEST_EVENT_FIELD] == c.REQUEST_REPLY
    assert line["body"][c.REQUEST_ID_FIELD] == REQUEST_ID
    assert line["body"][c.REQUEST_VIA_FIELD] == "host"
    assert line["body"]["text"] == "On it"
    assert client.calls_to("request_get"), "the reply was never read back"


def test_reply_refuses_empty_text(tmp_path: Path, use_fake) -> None:
    root, _ = _make_repo(tmp_path)
    use_fake(_fake(_request()))
    result = _run("reply", REQUEST_ID, "   ", "--repo", str(root))
    assert result.exit_code != 0
    assert _host_lines(root) == []


def test_decline_closes_a_checked_thread_with_its_reason(tmp_path: Path, use_fake) -> None:
    root, _ = _make_repo(tmp_path)
    after = _closed("declined", HOST, "Use the test lane", **WRITE_ACCESS)
    use_fake(_fake(_checked(), after=after))

    result = _run("decline", REQUEST_ID, "--reason", "Use the test lane", "--repo", str(root))

    assert result.exit_code == 0, result.output
    (line,) = _host_lines(root)
    body = line["body"]
    assert body[c.REQUEST_EVENT_FIELD] == c.REQUEST_CLOSED
    assert body[c.REQUEST_CAUSE_FIELD] == "declined"
    assert body["reason"] == "Use the test lane"
    assert body[c.REQUEST_VIA_FIELD] == "host"
    assert f"Request {REQUEST_ID} is closed: declined by the host: Use the test lane." in (
        result.output
    )


def test_close_closes_an_unchecked_thread_with_its_note(tmp_path: Path, use_fake) -> None:
    root, _ = _make_repo(tmp_path)
    after = _closed("closed", HOST, "Granted in the roster")
    use_fake(_fake(_request(), after=after))

    result = _run("close", REQUEST_ID, "--note", "Granted in the roster", "--repo", str(root))

    assert result.exit_code == 0, result.output
    (line,) = _host_lines(root)
    body = line["body"]
    assert body[c.REQUEST_EVENT_FIELD] == c.REQUEST_CLOSED
    assert body[c.REQUEST_CAUSE_FIELD] == "closed"
    assert body["note"] == "Granted in the roster"
    assert body[c.REQUEST_VIA_FIELD] == "host"
    assert "is closed: closed by the host: Granted in the roster." in result.output


def test_close_takes_a_stale_thread(tmp_path: Path, use_fake) -> None:
    root, _ = _make_repo(tmp_path)
    stale = _checked(stale="alice is not on the roster", checkable=None)
    use_fake(_fake(stale, after=_closed("closed", HOST, "Off the roster", **WRITE_ACCESS)))

    result = _run("close", REQUEST_ID, "--note", "Off the roster", "--repo", str(root))

    assert result.exit_code == 0, result.output
    (line,) = _host_lines(root)
    assert line["body"][c.REQUEST_CAUSE_FIELD] == "closed"


def test_notice_files_a_notice_from_the_host_spool(tmp_path: Path, use_fake) -> None:
    root, _ = _make_repo(tmp_path)
    use_fake(_fake(after=_notice()))

    result = _run("notice", "Beam studies", "--text", "No writes today.", "--repo", str(root))

    assert result.exit_code == 0, result.output
    (line,) = _host_lines(root)
    body = line["body"]
    assert body[c.REQUEST_EVENT_FIELD] == c.REQUEST_FILED
    assert body["kind"] == "notice"
    assert body["title"] == "Beam studies"
    assert body["text"] == "No writes today."
    assert body["origin"] == "host"


def test_withdraw_takes_an_open_notice_down_as_the_host(tmp_path: Path, use_fake) -> None:
    root, _ = _make_repo(tmp_path)
    notice = _notice()
    after = _closed("withdrawn", HOST, **{k: notice[k] for k in ("id", "kind", "sender")})
    use_fake(_fake(notice, after=after))

    result = _run("withdraw", notice["id"], "--repo", str(root))

    assert result.exit_code == 0, result.output
    (line,) = _host_lines(root)
    assert line["body"][c.REQUEST_EVENT_FIELD] == c.REQUEST_CLOSED
    assert line["body"][c.REQUEST_CAUSE_FIELD] == "withdrawn"
    assert line["body"][c.REQUEST_ID_FIELD] == notice["id"]
    assert line["body"][c.REQUEST_VIA_FIELD] == "host"
    assert f"Request {notice['id']} is closed: withdrawn by the host." in result.output


def test_withdraw_refuses_a_persons_request(tmp_path: Path, use_fake) -> None:
    root, _ = _make_repo(tmp_path)
    client = use_fake(_fake(_request()))

    result = _run("withdraw", REQUEST_ID, "--repo", str(root))

    assert result.exit_code != 0
    assert "is not a Notice" in result.output
    assert "withdrawn by its sender" in result.output
    assert _host_lines(root) == []
    assert client.calls_to("request_get") == []


@pytest.mark.parametrize("cause", ["withdrawn", "expired"])
def test_withdraw_refuses_a_notice_that_is_no_longer_open(
    tmp_path: Path, use_fake, cause: str
) -> None:
    root, _ = _make_repo(tmp_path)
    notice = _closed(cause, HOST, id=REQUEST_ID, kind="notice", sender=HOST)
    use_fake(_fake(notice))

    result = _run("withdraw", REQUEST_ID, "--repo", str(root))

    assert result.exit_code != 0
    assert "Refused: closed" in result.output
    assert _host_lines(root) == []


@pytest.mark.parametrize(
    "args",
    [
        ["reply", "Which day?"],
        ["decline", "--reason", "no"],
        ["close", "--note", "done"],
    ],
    ids=["reply", "decline", "close"],
)
def test_any_answer_to_a_notice_but_withdraw_is_refused_and_writes_nothing(
    tmp_path: Path, use_fake, args: list[str]
) -> None:
    root, _ = _make_repo(tmp_path)
    notice = _notice(id=REQUEST_ID)
    client = use_fake(_fake(notice))

    result = _run(args[0], REQUEST_ID, *args[1:], "--repo", str(root))

    assert result.exit_code != 0
    assert "A Notice is not answered. Withdraw it instead." in result.output
    assert _host_lines(root) == []
    assert client.calls_to("request_get") == []


# ---------------------------------------------------------------------------
# Answers: each broken rule stops non-zero, naming the reason, writing nothing
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("args", "item", "reason"),
    [
        (["decline", REQUEST_ID, "--reason", "no"], _request(), "not_checkable"),
        (["decline", REQUEST_ID, "--reason", "no"], _request(seeded=True), "not_checkable"),
        (
            ["decline", REQUEST_ID, "--reason", "no"],
            _checked(stale="off the roster", checkable=None),
            "not_checkable",
        ),
        (["close", REQUEST_ID, "--note", "done"], _checked(), "checkable"),
        (
            ["close", REQUEST_ID, "--note", "done"],
            _request(kind="publish", subject_key="push-1", checkable="canopy"),
            "checkable",
        ),
        (["decline", REQUEST_ID, "--reason", "  "], _checked(), "reason_required"),
        (["close", REQUEST_ID, "--note", "  "], _request(), "note_required"),
        (["decline", REQUEST_ID, "--reason", "no"], _closed("lifted", **WRITE_ACCESS), "closed"),
        (["close", REQUEST_ID, "--note", "done"], _closed("withdrawn", ALICE), "closed"),
        (["reply", REQUEST_ID, "late"], _closed("closed", "carol", "done"), "closed"),
    ],
    ids=[
        "decline-unchecked",
        "decline-seeded",
        "decline-stale",
        "close-start",
        "close-canopy",
        "decline-blank",
        "close-blank",
        "decline-closed",
        "close-closed",
        "reply-closed",
    ],
)
def test_a_broken_rule_exits_non_zero_with_its_reason_and_writes_nothing(
    tmp_path: Path, use_fake, args: list[str], item: dict[str, Any], reason: str
) -> None:
    root, _ = _make_repo(tmp_path)
    client = use_fake(_fake(item))

    result = _run(*args, "--repo", str(root))

    assert result.exit_code != 0
    assert f"Refused: {reason}" in result.output
    assert _host_lines(root) == []
    assert client.calls_to("request_get") == []


@pytest.mark.parametrize(
    ("verb", "option"), [("decline", "--reason"), ("close", "--note")], ids=["decline", "close"]
)
def test_an_answer_without_its_text_is_a_usage_error(verb: str, option: str) -> None:
    result = _run(verb, REQUEST_ID)
    assert result.exit_code == 2
    assert option in result.output


def test_an_unknown_request_id_writes_nothing(tmp_path: Path, use_fake) -> None:
    root, _ = _make_repo(tmp_path)
    use_fake(_fake(_request()))
    result = _run("close", "sp:alice:nope", "--note", "done", "--repo", str(root))
    assert result.exit_code != 0
    assert "No request sp:alice:nope" in result.output
    assert _host_lines(root) == []


def test_a_close_another_receiver_made_first_is_non_zero(tmp_path: Path, use_fake) -> None:
    root, _ = _make_repo(tmp_path)
    after = _closed("closed", "carol", "Granted")
    use_fake(_fake(_request(), after=after))
    result = _run("close", REQUEST_ID, "--note", "done", "--repo", str(root))
    assert result.exit_code != 0
    assert "was closed first" in result.output
    assert "closed by carol: Granted" in result.output


def test_an_answer_that_never_reads_back_is_non_zero(tmp_path: Path, use_fake) -> None:
    root, _ = _make_repo(tmp_path)
    use_fake(_fake(_request()))  # request_get keeps answering it open
    result = _run("close", REQUEST_ID, "--note", "done", "--repo", str(root))
    assert result.exit_code != 0
    assert "did not show" in result.output


def test_an_answer_the_spool_did_not_store_is_non_zero(
    tmp_path: Path, use_fake, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, _ = _make_repo(tmp_path)
    use_fake(_fake(_request()))
    monkeypatch.setenv(c.RECORD_OFF_ENV, c.RECORD_OFF_VALUE)
    result = _run("close", REQUEST_ID, "--note", "done", "--repo", str(root))
    assert result.exit_code != 0
    assert "not written" in result.output


def test_no_host_identity_in_the_build_is_non_zero(tmp_path: Path, use_fake) -> None:
    root, config = _make_repo(tmp_path)
    del config["deployment"]["host_identity"]
    (root / "build" / "config.yml").write_text(yaml.safe_dump(config), encoding="utf-8")
    use_fake(_fake(_request()))
    result = _run("close", REQUEST_ID, "--note", "done", "--repo", str(root))
    assert result.exit_code != 0
    assert "No host identity" in result.output


# ---------------------------------------------------------------------------
# A real host-local record: the host's answer shows on the sender's request
# ---------------------------------------------------------------------------


@pytest.fixture
def no_stack(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    claude = tmp_path / "claude"
    claude.mkdir()
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(claude))
    monkeypatch.delenv("OSPREY_CONFIG", raising=False)
    monkeypatch.delenv(URL_ENV, raising=False)
    monkeypatch.delenv(c.RECORD_OFF_ENV, raising=False)
    yield


@pytest.mark.usefixtures("no_stack")
def test_a_host_answer_shows_on_the_senders_request(tmp_path: Path) -> None:
    from osprey_connectors.workspace import rendered_config_path

    with reserved_port() as port:
        root, config = _make_repo(tmp_path, port=port, logins=True)
        alice_spool = root / "var" / "spool" / ALICE
        alice_spool.mkdir(parents=True)
        request_id = filing.file(
            "access",
            "Read the RF archive",
            "for the lifetime study",
            origin="form",
            facts={},
            target=filing.Target(spool_dir=alice_spool),
        )
        state_dir = hr.host_state_dir(root, config)
        try:
            with hr.ensure_host_record(
                root, config, config_path=rendered_config_path(root)
            ) as record:
                listed = _run("list", "--json", "--repo", str(root))
                assert listed.exit_code == 0, listed.output
                assert [r["id"] for r in json.loads(listed.stdout)["requests"]] == [request_id]

                shown = _run("show", request_id, "--repo", str(root))
                assert shown.exit_code == 0, shown.output
                assert "nothing closes this on its own" in shown.output

                declined = _run("decline", request_id, "--reason", "no", "--repo", str(root))
                assert declined.exit_code != 0
                assert "not_checkable" in declined.output

                replied = _run("reply", request_id, "Which lane?", "--repo", str(root))
                assert replied.exit_code == 0, replied.output
                closed = _run("close", request_id, "--note", "Granted", "--repo", str(root))
                assert closed.exit_code == 0, closed.output

                token = creds.read_login(root / creds.login_file(ALICE), ALICE)
                assert token
                alice = RecordClient(record.url, ALICE, token)
                answer = alice.request_get(request_id, wait=c.Drain())
                assert answer.available, answer.unavailable
                seen = answer.data
                assert (seen["state"], seen["cause"]) == ("closed", "closed")
                assert seen["closed_by"] == HOST
                assert seen["close_text"] == "Granted"
                assert [(m["author"], m["text"], m["via"]) for m in seen["thread"]] == [
                    (HOST, "Which lane?", "host")
                ]

                again = _run("close", request_id, "--note", "again", "--repo", str(root))
                assert again.exit_code != 0
                assert "Refused: closed" in again.output
        finally:
            if state_dir.exists():
                hr.stop_host_process(state_dir, wait_s=10)


# ---------------------------------------------------------------------------
# prepare and answered: the limits source and the built limits
#
# The start step behind 'answered' is pinned in test_up_answers_requests.py;
# here only what the verb itself says.
# ---------------------------------------------------------------------------

CHANNEL = "SR:C01:QF:SP"
LIMITS = f"""\
# write limits for the storage ring
records:
  - address: {CHANNEL}   # focusing quadrupole
    min_value: -5
    max_value: 10
    max_step: 1
  - address: SR:C02:QF:SP
    min_value: 0
    max_value: 2
"""


def _limits_repo(tmp_path: Path, *, machine: bool = False, **kw: Any) -> tuple[Path, Path]:
    """A deployment whose profile resolves its facility; the repo and its limits file."""
    root, _ = _make_repo(tmp_path, **kw)
    profile = "project_name: reqcli\nextends: hello-world\n"
    if machine:
        # A mounted machine repository: a submodule's .git is a file.
        profile += "machine: vendor/example-machine/facility\n"
        repository = root / "vendor" / "example-machine"
        facility = repository / "facility"
        facility.mkdir(parents=True)
        (repository / ".git").write_text("gitdir: ../../.git/modules/example-machine\n")
        (facility / "identity.yaml").write_text("name: example-machine\n", encoding="utf-8")
    else:
        facility = root / "facility"
        facility.mkdir()
    (root / "profile.yml").write_text(profile, encoding="utf-8")
    limits = facility / "limits.yaml"
    limits.write_text(LIMITS, encoding="utf-8")
    _write_built(root)
    return root, limits


def _write_built(root: Path, *, max_value: float = 10) -> Path:
    """The build's limits database, as ``osprey build`` writes it from ``LIMITS``."""
    built = root / "build" / "data" / "channel_limits.json"
    built.parent.mkdir(parents=True, exist_ok=True)
    database = {
        "_version": "4.0",
        CHANNEL: {"min_value": -5, "max_value": max_value, "writable": True, "confirm": True},
        "SR:C02:QF:SP": {"min_value": 0, "max_value": 2, "writable": True, "confirm": True},
    }
    built.write_text(json.dumps(database), encoding="utf-8")
    return built


def _machine_data(value: Any = 14, **fields: Any) -> dict[str, Any]:
    data = {
        "kind": "machine_data",
        "title": f"Set {CHANNEL} to {value}",
        "origin": "agent",
        "facts": {"attempted_value": value},
        "subject_key": CHANNEL,
    }
    data.update(fields)
    return _request(**data)


def test_prepare_moves_the_one_bound_and_prints_the_commit(tmp_path: Path, use_fake) -> None:
    root, limits = _limits_repo(tmp_path)
    use_fake(_fake(_machine_data(14)))

    result = _run("prepare", REQUEST_ID, "--repo", str(root))

    assert result.exit_code == 0, result.output
    assert limits.read_text(encoding="utf-8") == LIMITS.replace("max_value: 10", "max_value: 14")
    assert "max_value of SR:C01:QF:SP: 10 -> 14" in result.output
    assert str(limits) in result.output
    assert f"git -C {root} commit -m" in result.output
    assert "-- facility/limits.yaml" in result.output
    assert "osprey up -d --build, or osprey requests answered after a build" in result.output
    assert f"closes request {REQUEST_ID}, lifted, once the built limits admit 14" in result.output
    assert "live" not in result.output
    assert _host_lines(root) == []


def test_prepare_dry_run_prints_the_diff_and_writes_nothing(tmp_path: Path, use_fake) -> None:
    root, limits = _limits_repo(tmp_path)
    use_fake(_fake(_machine_data(-7.5)))

    result = _run("prepare", REQUEST_ID, "--dry-run", "--repo", str(root))

    assert result.exit_code == 0, result.output
    assert limits.read_text(encoding="utf-8") == LIMITS
    assert "--- a/facility/limits.yaml" in result.output
    assert "-    min_value: -5" in result.output
    assert "+    min_value: -7.5" in result.output
    assert "nothing was written" in result.output
    assert "git -C" not in result.output


@pytest.mark.parametrize(
    ("fields", "reason"),
    [
        ({"facts": {"attempted_value": 7}}, "already admit"),
        ({"facts": {"attempted_value": "high"}}, "no numeric asked value"),
        ({"subject_key": None}, "names no channel"),
        ({"subject_key": "SR:NOT:LISTED"}, "no record for SR:NOT:LISTED"),
        ({"state": "closed", "cause": "declined"}, "is closed"),
        ({"kind": "access"}, "not a Machine data request"),
    ],
)
def test_prepare_refuses_what_is_not_preparable(
    tmp_path: Path, use_fake, fields: dict[str, Any], reason: str
) -> None:
    root, limits = _limits_repo(tmp_path)
    use_fake(_fake(_machine_data(**fields)))

    result = _run("prepare", REQUEST_ID, "--repo", str(root))

    assert result.exit_code != 0
    assert reason in result.output
    assert limits.read_text(encoding="utf-8") == LIMITS


def test_prepare_refuses_a_request_the_record_service_prepared(tmp_path: Path, use_fake) -> None:
    url = "https://forge.example/limits/pull/7"
    root, limits = _limits_repo(tmp_path)
    config = yaml.safe_load((root / "build" / "config.yml").read_text(encoding="utf-8"))
    config["requests"]["changes"] = {
        "repository": "https://forge.example/group/limits",
        "token_env": "LIMITS_TOKEN",
    }
    (root / "build" / "config.yml").write_text(yaml.safe_dump(config), encoding="utf-8")
    change = {"prepared": url, "field": "max_value", "old": 10, "new": 14}
    use_fake(_fake(_machine_data(14, change=change)))

    result = _run("prepare", REQUEST_ID, "--repo", str(root))

    assert result.exit_code != 0
    assert "already prepared" in result.output
    assert url in result.output
    assert limits.read_text(encoding="utf-8") == LIMITS


def test_prepare_edits_a_mounted_machine_in_its_own_repository(tmp_path: Path, use_fake) -> None:
    root, limits = _limits_repo(tmp_path, machine=True)
    machine = root / "vendor" / "example-machine"
    use_fake(_fake(_machine_data(14)))

    result = _run("prepare", REQUEST_ID, "--repo", str(root))

    assert result.exit_code == 0, result.output
    assert limits == machine / "facility" / "limits.yaml"
    assert "max_value: 14" in limits.read_text(encoding="utf-8")
    assert f"machine repository {machine}" in result.output
    assert f"git -C {machine} commit -m" in result.output
    assert "-- facility/limits.yaml" in result.output
    assert f"git -C {root} add -- vendor/example-machine" in result.output
    assert f"git -C {root} commit -m" in result.output


def test_answered_says_when_the_build_closes_nothing(tmp_path: Path, use_fake) -> None:
    root, _ = _limits_repo(tmp_path)
    use_fake(_fake(_machine_data(14)))

    result = _run("answered", "--repo", str(root))

    assert result.exit_code == 0, result.output
    assert _host_lines(root) == []
    assert "No request is closed by this build." in result.output


def test_answered_with_the_record_down_is_non_zero(tmp_path: Path, use_fake) -> None:
    root, _ = _limits_repo(tmp_path)
    use_fake(FakeRecordClient(unavailable="connection refused"))

    result = _run("answered", "--repo", str(root))

    assert result.exit_code != 0
    assert "The agent record did not answer" in result.output
    assert _host_lines(root) == []
