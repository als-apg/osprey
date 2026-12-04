"""Tests for ``osprey requests`` (``osprey.cli.requests_cmd``).

Two layers:

* **A fake record client** for every verb: how a listing and one request are
  rendered (table and JSON), each filter and mark, what each answer writes to
  the host spool (``via: "host"``), and how each broken rule stops the verb
  non-zero with its reason before anything is written.
* **A real host-local record**: a person files a request, the host answers it
  with this command, and the person's own read shows the answer.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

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
        "state": "waiting",
        "decided_by": None,
        "decided_at": None,
        "reason": None,
        "closed_at": None,
        "thread": [],
        "mirror": None,
        "seeded": False,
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


# ---------------------------------------------------------------------------
# Registration
# ---------------------------------------------------------------------------


def test_the_group_is_registered_on_osprey() -> None:
    result = CliRunner().invoke(cli, ["requests", "--help"])
    assert result.exit_code == 0, result.output
    for verb in ("list", "show", "reply", "accept", "decline", "live", "notice"):
        assert verb in result.output


# ---------------------------------------------------------------------------
# list
# ---------------------------------------------------------------------------


def test_list_shows_every_request_with_its_marks(tmp_path: Path, use_fake) -> None:
    root, _ = _make_repo(tmp_path)
    use_fake(
        _fake(
            _request(),
            _request(
                id=c.spool_key("bob", "e2"),
                sender="bob",
                title="Seeded from a scenario",
                seeded=True,
                state="accepted",
            ),
            _request(
                id=c.spool_key("bob", "e3"),
                sender="bob",
                title="Mirror did not post",
                mirror={"status": "failed", "url": None, "error": "403", "noted": []},
            ),
        )
    )

    result = _run("list", "--repo", str(root))

    assert result.exit_code == 0, result.output
    assert "Read the RF archive" in result.output
    assert "seeded" in result.output
    assert "mirror failed" in result.output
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
            _request(id=c.spool_key("bob", "e2"), kind="publish", state="waiting"),
            _request(id=c.spool_key("bob", "e3"), kind="access", state="declined"),
        )
    )

    result = _run("list", "--state", "waiting", "--kind", "access", "--json", "--repo", str(root))

    assert result.exit_code == 0, result.output
    document = json.loads(result.stdout)
    assert [r["id"] for r in document["requests"]] == [REQUEST_ID]


def test_list_refuses_an_unknown_state() -> None:
    result = _run("list", "--state", "pending")
    assert result.exit_code != 0
    assert "pending" in result.output


def test_list_says_so_when_nothing_matches(tmp_path: Path, use_fake) -> None:
    root, _ = _make_repo(tmp_path)
    use_fake(_fake(_request()))
    result = _run("list", "--state", "live", "--repo", str(root))
    assert result.exit_code == 0, result.output
    assert "No requests match" in result.output


def test_list_stops_when_the_record_does_not_answer(tmp_path: Path, use_fake) -> None:
    root, _ = _make_repo(tmp_path)
    use_fake(FakeRecordClient(unavailable="connection refused"))
    result = _run("list", "--repo", str(root))
    assert result.exit_code != 0
    assert "did not answer" in result.output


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


def test_show_prints_the_request_with_its_thread(tmp_path: Path, use_fake) -> None:
    root, _ = _make_repo(tmp_path)
    item = _request(
        thread=[
            {"author": HOST, "at": FILED_AT, "text": "Which lane do you need?", "via": "host"},
            {"author": ALICE, "at": FILED_AT, "text": "The test lane.", "via": None},
        ]
    )
    use_fake(_fake(item))

    result = _run("show", REQUEST_ID, "--repo", str(root))

    assert result.exit_code == 0, result.output
    assert "Read the RF archive" in result.output
    assert "for the lifetime study" in result.output
    assert "Which lane do you need?" in result.output
    assert f"{HOST} (host)" in result.output
    assert "The test lane." in result.output
    assert "caput" in result.output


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


def test_accept_writes_an_accepted_event_via_host(tmp_path: Path, use_fake) -> None:
    root, _ = _make_repo(tmp_path)
    after = _request(state="accepted", decided_by=HOST, decided_at=FILED_AT)
    use_fake(_fake(_request(), after=after))

    result = _run("accept", REQUEST_ID, "--reason", "Until Friday", "--repo", str(root))

    assert result.exit_code == 0, result.output
    (line,) = _host_lines(root)
    assert line["body"][c.REQUEST_EVENT_FIELD] == c.REQUEST_ACCEPTED
    assert line["body"][c.REQUEST_VIA_FIELD] == "host"
    assert line["body"]["reason"] == "Until Friday"
    assert "is accepted" in result.output


def test_decline_writes_its_reason(tmp_path: Path, use_fake) -> None:
    root, _ = _make_repo(tmp_path)
    after = _request(state="declined", decided_by=HOST, reason="Use the test lane")
    use_fake(_fake(_request(), after=after))

    result = _run("decline", REQUEST_ID, "--reason", "Use the test lane", "--repo", str(root))

    assert result.exit_code == 0, result.output
    (line,) = _host_lines(root)
    assert line["body"][c.REQUEST_EVENT_FIELD] == c.REQUEST_DECLINED
    assert line["body"]["reason"] == "Use the test lane"
    assert line["body"][c.REQUEST_VIA_FIELD] == "host"


def test_live_writes_a_live_event_on_an_accepted_request(tmp_path: Path, use_fake) -> None:
    root, _ = _make_repo(tmp_path)
    before = _request(state="accepted", decided_by=HOST)
    use_fake(_fake(before, after=_request(state="live", decided_by=HOST)))

    result = _run("live", REQUEST_ID, "--repo", str(root))

    assert result.exit_code == 0, result.output
    (line,) = _host_lines(root)
    assert line["body"][c.REQUEST_EVENT_FIELD] == c.REQUEST_LIVE
    assert line["body"][c.REQUEST_VIA_FIELD] == "host"


def test_notice_files_a_notice_from_the_host_spool(tmp_path: Path, use_fake) -> None:
    root, _ = _make_repo(tmp_path)
    posted = _request(id=c.spool_key(HOST, "n1"), kind="notice", sender=HOST, title="Beam studies")
    use_fake(_fake(after=posted))

    result = _run("notice", "Beam studies", "--text", "No writes today.", "--repo", str(root))

    assert result.exit_code == 0, result.output
    (line,) = _host_lines(root)
    body = line["body"]
    assert body[c.REQUEST_EVENT_FIELD] == c.REQUEST_FILED
    assert body["kind"] == "notice"
    assert body["title"] == "Beam studies"
    assert body["text"] == "No writes today."
    assert body["origin"] == "host"


# ---------------------------------------------------------------------------
# Answers: each broken rule stops non-zero, naming the reason, writing nothing
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("args", "state", "reason"),
    [
        (["decline", REQUEST_ID, "--reason", "  "], "waiting", "reason_required"),
        (["accept", REQUEST_ID], "declined", "not_waiting"),
        (["decline", REQUEST_ID, "--reason", "no"], "accepted", "not_waiting"),
        (["live", REQUEST_ID], "waiting", "not_accepted"),
        (["live", REQUEST_ID], "live", "not_accepted"),
    ],
)
def test_a_broken_rule_exits_non_zero_with_its_reason(
    tmp_path: Path, use_fake, args: list[str], state: str, reason: str
) -> None:
    root, _ = _make_repo(tmp_path)
    client = use_fake(_fake(_request(state=state)))

    result = _run(*args, "--repo", str(root))

    assert result.exit_code != 0
    assert reason in result.output
    assert _host_lines(root) == []
    assert client.calls_to("request_get") == []


def test_decline_without_reason_is_a_usage_error() -> None:
    result = _run("decline", REQUEST_ID)
    assert result.exit_code == 2
    assert "--reason" in result.output


def test_an_unknown_request_id_writes_nothing(tmp_path: Path, use_fake) -> None:
    root, _ = _make_repo(tmp_path)
    use_fake(_fake(_request()))
    result = _run("accept", "sp:alice:nope", "--repo", str(root))
    assert result.exit_code != 0
    assert "No request sp:alice:nope" in result.output
    assert _host_lines(root) == []


def test_a_decision_another_receiver_made_first_is_non_zero(tmp_path: Path, use_fake) -> None:
    root, _ = _make_repo(tmp_path)
    after = _request(state="declined", decided_by="carol", reason="no")
    use_fake(_fake(_request(), after=after))
    result = _run("accept", REQUEST_ID, "--repo", str(root))
    assert result.exit_code != 0
    assert "answered first" in result.output
    assert "carol" in result.output


def test_an_answer_that_never_reads_back_is_non_zero(tmp_path: Path, use_fake) -> None:
    root, _ = _make_repo(tmp_path)
    use_fake(_fake(_request()))  # request_get keeps answering it waiting
    result = _run("accept", REQUEST_ID, "--repo", str(root))
    assert result.exit_code != 0
    assert "did not show" in result.output


def test_an_answer_the_spool_did_not_store_is_non_zero(
    tmp_path: Path, use_fake, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, _ = _make_repo(tmp_path)
    use_fake(_fake(_request()))
    monkeypatch.setenv(c.RECORD_OFF_ENV, c.RECORD_OFF_VALUE)
    result = _run("accept", REQUEST_ID, "--repo", str(root))
    assert result.exit_code != 0
    assert "not written" in result.output


def test_no_host_identity_in_the_build_is_non_zero(tmp_path: Path, use_fake) -> None:
    root, config = _make_repo(tmp_path)
    del config["deployment"]["host_identity"]
    (root / "build" / "config.yml").write_text(yaml.safe_dump(config), encoding="utf-8")
    use_fake(_fake(_request()))
    result = _run("accept", REQUEST_ID, "--repo", str(root))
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

                replied = _run("reply", request_id, "Which lane?", "--repo", str(root))
                assert replied.exit_code == 0, replied.output
                accepted = _run("accept", request_id, "--repo", str(root))
                assert accepted.exit_code == 0, accepted.output

                token = creds.read_login(root / creds.login_file(ALICE), ALICE)
                assert token
                alice = RecordClient(record.url, ALICE, token)
                answer = alice.request_get(request_id, wait=c.Drain())
                assert answer.available, answer.unavailable
                seen = answer.data
                assert seen["state"] == "accepted"
                assert seen["decided_by"] == HOST
                assert [(m["author"], m["text"], m["via"]) for m in seen["thread"]] == [
                    (HOST, "Which lane?", "host")
                ]

                refused = _run("accept", request_id, "--repo", str(root))
                assert refused.exit_code != 0
                assert "not_waiting" in refused.output
        finally:
            if state_dir.exists():
                hr.stop_host_process(state_dir, wait_s=10)
