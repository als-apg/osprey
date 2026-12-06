"""After ``osprey up`` or ``restart``, the threads the build lifts are closed (D12).

The step runs only after a start that succeeded, and only where Requests are
on. It reads what the build wrote, never a source file: the built limits
(``build/data/channel_limits.json``) for Machine data, the built roster tiers
for Access. Each open, start-checkable thread the build lifts is closed
``lifted`` under the host identity, ``via: host``; an Access thread whose
sender left the roster is marked ``stale``. A failure there is one line on
stderr and never fails the start; a second start finds the thread closed and
does nothing. ``osprey requests answered`` runs the same step.

The stack is the stubbed runtime of ``test_up_failed_step``; the record is a
fake client answering a canned listing, and the answers land in the host
identity's real spool directory.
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
from osprey.agent_record.client import ClientAnswer
from osprey.cli import requests_cmd
from osprey.cli.main import cli
from osprey.deployment import runtime_helper
from osprey.deployment.web_terminals import login_tiers
from osprey.requests import submit
from tests.agent_record.fakes import FakeRecordClient as _ReadsFake

pytestmark = pytest.mark.usefixtures("container_runtime_is_up", "tiers")

HOST = "builder"
CHANNEL = "SR:C01:QF:SP"
REQUEST_ID = c.spool_key("alice", "e1")
ACCESS_ID = c.spool_key("bob", "a1")
# The limits source admits 15; the build, made before that edit, admits 14.
LIMITS = f"""\
records:
  - address: {CHANNEL}
    min_value: -5
    max_value: 15
"""
BUILT = {
    "_version": "4.0",
    CHANNEL: {"min_value": -5, "max_value": 14, "writable": True, "confirm": True},
}


class FakeRecordClient(_ReadsFake):
    """The shared fake, answering the two request reads as well."""

    def requests_list(self, *, wait: Any = None) -> ClientAnswer:
        return self._answer("requests_list", {"wait": wait})

    def request_get(self, request_id: str, *, wait: Any = None) -> ClientAnswer:
        return self._answer("request_get", {"request_id": request_id, "wait": wait})


def _request(state: str = "open", value: Any = 14, **fields: Any) -> dict[str, Any]:
    """A Machine data thread filed from a refused write above the old maximum."""
    data: dict[str, Any] = {
        "id": REQUEST_ID,
        "kind": "machine_data",
        "title": f"Set {CHANNEL} to {value}",
        "text": "",
        "sender": "alice",
        "receivers": [],
        "filed_at": "2026-12-01T09:00:00+00:00",
        "origin": "limits",
        "facts": {"channel": CHANNEL, "attempted_value": value, "violation_type": "MAX_EXCEEDED"},
        "subject_key": CHANNEL,
        "client_token": None,
        "state": state,
        "cause": None,
        "closed_by": None,
        "closed_at": None,
        "thread": [],
        "seeded": False,
        "unread": False,
        "stale": None,
    }
    if state == "closed":
        data.update(cause="lifted", closed_by=HOST)
    data.update(fields)
    return data


def _access(state: str = "open", sender: str = "bob", **fields: Any) -> dict[str, Any]:
    """An Access thread asking for write access on the sender's login."""
    data = _request(state, id=c.spool_key(sender, "a1"))
    data.update(
        kind="access",
        title="Write access",
        sender=sender,
        origin="chip",
        facts={},
        subject_key="write_access",
    )
    data.update(fields)
    return data


def _answer(data: Any) -> ClientAnswer:
    return ClientAnswer(data=data, complete=True)


def _client(*listed: dict[str, Any], reads: list[dict[str, Any]] | None = None) -> Any:
    answers: dict[str, Any] = {
        "requests_list": _answer(
            {"requests": list(listed), "caller_is_person": False, "caller_is_receiver": True}
        )
    }
    if reads is not None:
        answers["request_get"] = [_answer(item) for item in reads]
    return FakeRecordClient(answers)


@pytest.fixture
def tiers(monkeypatch: pytest.MonkeyPatch) -> dict[str, str]:
    """The built login tiers the step reads; bob's render is still at ``never``."""
    built: dict[str, str] = {"bob": "never"}
    monkeypatch.setattr(login_tiers, "build_login_tiers", lambda *_a, **_k: built)
    return built


@pytest.fixture
def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A deployment with Requests on, a limits source and built limits; runtime stubbed out."""
    from osprey.cli import deploy_cmd, repo_resolver, summary_card
    from osprey.deployment import container_lifecycle

    root = tmp_path / "deployment"
    (root / "build").mkdir(parents=True)
    (root / "facility").mkdir()
    (root / "facility" / "limits.yaml").write_text(LIMITS, encoding="utf-8")
    (root / "build" / "data").mkdir()
    (root / "build" / "data" / "channel_limits.json").write_text(
        json.dumps(BUILT), encoding="utf-8"
    )
    (root / "profile.yml").write_text(
        "project_name: demo\nextends: hello-world\n", encoding="utf-8"
    )
    _write_config(root, requests_on=True)

    monkeypatch.setattr(repo_resolver, "find_repo_root", lambda start=None: root)
    monkeypatch.setattr(deploy_cmd, "gate_start_from_build", lambda *a, **k: None)
    monkeypatch.setattr(deploy_cmd, "ensure_repo_env", lambda *a, **k: None)
    monkeypatch.setattr(deploy_cmd, "load_project_config", lambda *a, **k: {})
    monkeypatch.setattr(
        container_lifecycle, "as_built_config_path", lambda _root: root / "build" / "config.yml"
    )
    monkeypatch.setattr(
        runtime_helper, "get_runtime_command", lambda config=None: ["docker", "compose"]
    )
    monkeypatch.setattr(summary_card, "print_summary_card", lambda *_a, **_k: None)
    monkeypatch.setattr(container_lifecycle, "up_as_built", lambda *a, **k: None)
    monkeypatch.setattr(container_lifecycle, "restart_deployment", lambda *a, **k: None)
    monkeypatch.setattr(submit, "READ_BACK_PAUSE_S", 0.0)
    monkeypatch.delenv(c.RECORD_OFF_ENV, raising=False)
    return root


def _write_config(root: Path, *, requests_on: bool) -> None:
    config = {
        "project_name": "demo",
        "project_root": str(root),
        "build_dir": "./build",
        "deployment": {"host_identity": HOST},
        "requests": {"enabled": requests_on},
        "modules": {"web_terminals": {"enabled": True, "users": ["alice", "bob"]}},
    }
    (root / "build" / "config.yml").write_text(yaml.safe_dump(config), encoding="utf-8")


@pytest.fixture
def record(monkeypatch: pytest.MonkeyPatch):
    """Install the record the start step opens; the value installs one, or a failure."""
    opened: list[Path] = []

    def install(client: Any = None, *, fails: Exception | None = None) -> None:
        @contextmanager
        def _open(root: Path, _config: Any) -> Iterator[Any]:
            opened.append(root)
            if fails is not None:
                raise fails
            yield client

        @contextmanager
        def _verb(_deployment: Any) -> Iterator[Any]:
            yield client

        monkeypatch.setattr(requests_cmd, "_start_record_client", _open)
        monkeypatch.setattr(requests_cmd, "_record_client", _verb)

    install.opened = opened  # type: ignore[attr-defined]
    return install


def _host_lines(root: Path) -> list[dict[str, Any]]:
    directory = root / "var" / "spool" / HOST
    if not directory.is_dir():
        return []
    out: list[dict[str, Any]] = []
    for path in sorted(directory.iterdir()):
        if path.suffix in (c.OPEN_SUFFIX, c.SEALED_SUFFIX):
            out.extend(json.loads(raw) for raw in path.read_text().splitlines() if raw)
    return out


def _events(root: Path) -> list[tuple[str, str | None]]:
    return [
        (line["body"][c.REQUEST_EVENT_FIELD], line["body"].get(c.REQUEST_CAUSE_FIELD))
        for line in _host_lines(root)
    ]


# ---------------------------------------------------------------------------
# Machine data
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("verb", ["up", "restart"])
def test_a_successful_start_closes_an_admitted_request_lifted(
    repo: Path, record, verb: str
) -> None:
    record(_client(_request(), reads=[_request("closed")]))

    result = CliRunner().invoke(cli, [verb, "-d"])

    assert result.exit_code == 0, result.output
    assert _events(repo) == [(c.REQUEST_CLOSED, "lifted")]
    (line,) = _host_lines(repo)
    assert line["body"][c.REQUEST_VIA_FIELD] == "host"
    assert line["body"]["note"] == f"the limits now admit 14 on {CHANNEL}"
    assert (
        f"request {REQUEST_ID}: the limits now admit 14 on {CHANNEL}; closed lifted"
        in result.output
    )


def test_a_start_as_built_closes_by_the_built_limits(repo: Path, record) -> None:
    record(_client(_request(), reads=[_request("closed")]))

    result = CliRunner().invoke(cli, ["up", "--as-built", "-d"])

    assert result.exit_code == 0, result.output
    assert _events(repo) == [(c.REQUEST_CLOSED, "lifted")]


def test_a_value_only_the_unbuilt_source_admits_is_left(repo: Path, record) -> None:
    client = _client(_request(value=15))
    record(client)

    result = CliRunner().invoke(cli, ["up", "-d"])

    assert result.exit_code == 0, result.output
    assert _host_lines(repo) == []
    assert client.calls_to("request_get") == []


@pytest.mark.parametrize("violation", ["MAX_STEP_EXCEEDED", "LIMITS_DATABASE_UNAVAILABLE"])
def test_a_refusal_the_bounds_did_not_cause_stays_open_after_a_start_admitting_the_value(
    repo: Path, record, violation: str
) -> None:
    facts = {"channel": CHANNEL, "attempted_value": 14, "violation_type": violation}
    record(_client(_request(facts=facts)))

    result = CliRunner().invoke(cli, ["up", "-d"])

    assert result.exit_code == 0, result.output
    assert _host_lines(repo) == []


def test_an_unlisted_channel_stays_open_while_absent_from_the_build(repo: Path, record) -> None:
    facts = {"channel": "SR:NEW:SP", "attempted_value": 1, "violation_type": "UNLISTED_CHANNEL"}
    record(_client(_request(facts=facts, subject_key="SR:NEW:SP")))

    result = CliRunner().invoke(cli, ["up", "-d"])

    assert result.exit_code == 0, result.output
    # Neither closed nor stale: the thread stays checkable until its change is built.
    assert _host_lines(repo) == []


def test_a_value_admitted_at_filing_never_closes_lifted(repo: Path, record) -> None:
    record(_client(_request(facts={"channel": CHANNEL, "attempted_value": 3})))

    result = CliRunner().invoke(cli, ["up", "-d"])

    assert result.exit_code == 0, result.output
    assert _host_lines(repo) == []


def test_unreadable_built_limits_never_fail_the_start(repo: Path, record) -> None:
    (repo / "build" / "data" / "channel_limits.json").write_text("{not json", encoding="utf-8")
    record(_client(_request()))

    result = CliRunner().invoke(cli, ["up", "-d"])

    assert result.exit_code == 0, result.output
    assert _host_lines(repo) == []
    (line,) = [line for line in result.stderr.splitlines() if "limit requests not checked" in line]
    assert "built limits could not be read" in line


def test_a_request_the_limits_do_not_admit_is_left_and_nothing_is_printed(
    repo: Path, record
) -> None:
    record(_client(_request(value=16)))

    result = CliRunner().invoke(cli, ["up", "-d"])

    assert result.exit_code == 0, result.output
    assert _host_lines(repo) == []
    assert "request " not in result.output


def test_a_second_start_finds_the_request_closed_and_does_nothing(repo: Path, record) -> None:
    client = _client(_request("closed"))
    record(client)

    result = CliRunner().invoke(cli, ["up", "-d"])

    assert result.exit_code == 0, result.output
    assert _host_lines(repo) == []
    assert client.calls_to("request_get") == []
    assert "closed lifted" not in result.output


# ---------------------------------------------------------------------------
# Access
# ---------------------------------------------------------------------------


def test_a_start_closes_an_access_request_once_the_built_tier_writes(
    repo: Path, record, tiers: dict[str, str]
) -> None:
    tiers["bob"] = "allowed"
    record(_client(_access(), reads=[_access("closed")]))

    result = CliRunner().invoke(cli, ["up", "-d"])

    assert result.exit_code == 0, result.output
    assert _events(repo) == [(c.REQUEST_CLOSED, "lifted")]
    assert f"request {ACCESS_ID}: login bob may now write; closed lifted" in result.output


def test_without_a_limits_file_a_start_still_closes_an_access_request(
    repo: Path, record, tiers: dict[str, str]
) -> None:
    (repo / "build" / "data" / "channel_limits.json").unlink()
    tiers["bob"] = "asked"
    record(_client(_request(), _access(), reads=[_access("closed")]))

    result = CliRunner().invoke(cli, ["up", "-d"])

    assert result.exit_code == 0, result.output
    # The limit thread is left: no limits file lifts nothing.
    assert _events(repo) == [(c.REQUEST_CLOSED, "lifted")]
    assert _host_lines(repo)[0]["body"][c.REQUEST_ID_FIELD] == ACCESS_ID


def test_an_access_request_at_a_tier_that_still_refuses_stays_open(repo: Path, record) -> None:
    record(_client(_access()))

    result = CliRunner().invoke(cli, ["up", "-d"])

    assert result.exit_code == 0, result.output
    assert _host_lines(repo) == []


def test_a_readonly_run_access_request_stays_open(
    repo: Path, record, tiers: dict[str, str]
) -> None:
    tiers["bob"] = "allowed"
    record(
        _client(
            _access(
                facts={"tool": "channel_write", "reason": "readonly_run"},
                subject_key="channel_write:readonly_run",
            )
        )
    )

    result = CliRunner().invoke(cli, ["up", "-d"])

    assert result.exit_code == 0, result.output
    assert _host_lines(repo) == []


def test_a_sender_off_the_roster_is_marked_stale(repo: Path, record) -> None:
    gone = _access(sender="gina")
    record(_client(gone, reads=[{**gone, "stale": "gina is not on the roster"}]))

    result = CliRunner().invoke(cli, ["up", "-d"])

    assert result.exit_code == 0, result.output
    assert _events(repo) == [(c.REQUEST_STALE, None)]
    assert _host_lines(repo)[0]["body"]["reason"] == "gina is not on the roster"
    assert "gina is not on the roster; marked stale" in result.output


def test_an_unreadable_roster_leaves_access_requests_and_still_checks_limits(
    repo: Path, record, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(*_a: Any, **_k: Any) -> dict[str, str]:
        raise OSError("render unreadable")

    monkeypatch.setattr(login_tiers, "build_login_tiers", broken)
    record(_client(_access(sender="gina"), _request(), reads=[_request("closed")]))

    result = CliRunner().invoke(cli, ["up", "-d"])

    assert result.exit_code == 0, result.output
    assert _events(repo) == [(c.REQUEST_CLOSED, "lifted")]
    assert "access requests not checked" in result.stderr


# ---------------------------------------------------------------------------
# The start never fails
# ---------------------------------------------------------------------------


def test_a_failed_start_answers_nothing(
    repo: Path, record, monkeypatch: pytest.MonkeyPatch
) -> None:
    from osprey.deployment import container_lifecycle

    def start(*_a: Any, **_k: Any) -> None:
        raise RuntimeError("compose exited 1")

    monkeypatch.setattr(container_lifecycle, "up_as_built", start)
    record(_client(_request()))

    result = CliRunner().invoke(cli, ["up", "-d"])

    assert result.exit_code != 0
    assert record.opened == []
    assert _host_lines(repo) == []


def test_a_record_that_does_not_answer_never_fails_the_start(repo: Path, record) -> None:
    record(fails=RuntimeError("the agent-record is not usable after 60 s"))

    result = CliRunner().invoke(cli, ["up", "-d"])

    assert result.exit_code == 0, result.output
    (line,) = [line for line in result.stderr.splitlines() if line.strip()]
    assert "requests not checked against the build" in line
    assert "not usable after 60 s" in line
    assert "osprey requests answered" in line
    assert _host_lines(repo) == []


def test_a_close_another_answer_beat_is_one_line_and_the_start_succeeds(repo: Path, record) -> None:
    # Declined by a receiver between the listing and the host's close.
    declined = _request("closed", cause="declined", closed_by="carol")
    record(_client(_request(), reads=[declined]))

    result = CliRunner().invoke(cli, ["up", "-d"])

    assert result.exit_code == 0, result.output
    assert _events(repo) == [(c.REQUEST_CLOSED, "lifted")]
    (line,) = [line for line in result.stderr.splitlines() if line.strip()]
    assert f"request {REQUEST_ID}: not closed lifted: it is now closed declined by carol" in line


def test_requests_off_opens_no_record(repo: Path, record) -> None:
    _write_config(repo, requests_on=False)
    record(_client(_request()))

    result = CliRunner().invoke(cli, ["up", "-d"])

    assert result.exit_code == 0, result.output
    assert record.opened == []


# ---------------------------------------------------------------------------
# `osprey requests answered`: the same step on demand
# ---------------------------------------------------------------------------


def test_the_answered_verb_closes_a_tier_never_thread_without_a_limits_file(
    repo: Path, record, tiers: dict[str, str]
) -> None:
    (repo / "build" / "data" / "channel_limits.json").unlink()
    tiers["bob"] = "allowed"
    record(_client(_access(), reads=[_access("closed")]))

    result = CliRunner().invoke(cli, ["requests", "answered", "--repo", str(repo)])

    assert result.exit_code == 0, result.output
    assert _events(repo) == [(c.REQUEST_CLOSED, "lifted")]
    assert f"request {ACCESS_ID}: login bob may now write; closed lifted" in result.output


def test_the_answered_verb_closes_what_the_built_limits_admit(repo: Path, record) -> None:
    record(_client(_request(), reads=[_request("closed")]))

    result = CliRunner().invoke(cli, ["requests", "answered", "--repo", str(repo)])

    assert result.exit_code == 0, result.output
    assert _events(repo) == [(c.REQUEST_CLOSED, "lifted")]


def test_the_answered_verb_says_when_nothing_is_closed(repo: Path, record) -> None:
    record(_client(_request(value=16), _access()))

    result = CliRunner().invoke(cli, ["requests", "answered", "--repo", str(repo)])

    assert result.exit_code == 0, result.output
    assert _host_lines(repo) == []
    assert "No request is closed by this build." in result.output


def test_the_answered_verb_with_unreadable_limits_still_checks_access_and_is_non_zero(
    repo: Path, record, tiers: dict[str, str]
) -> None:
    (repo / "build" / "data" / "channel_limits.json").write_text("{not json", encoding="utf-8")
    tiers["bob"] = "allowed"
    record(_client(_access(), reads=[_access("closed")]))

    result = CliRunner().invoke(cli, ["requests", "answered", "--repo", str(repo)])

    assert result.exit_code != 0
    assert _events(repo) == [(c.REQUEST_CLOSED, "lifted")]
    assert "The built limits could not be read" in result.output
