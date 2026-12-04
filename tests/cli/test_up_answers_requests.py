"""After ``osprey up`` or ``restart``, the requests the limits admit are answered (D35).

The step runs only after a start that succeeded, and only where Requests are
on. It reads the built limits (``build/data/channel_limits.json``), the limits
the started stack enforces, and each waiting or accepted Machine data request
whose asked value they now admit is marked accepted (when waiting) and live
under the host identity, ``via: host``. A failure there is one line on stderr
and never fails the start; a second start finds the requests live and does
nothing.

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
from osprey.requests import submit
from tests.agent_record.fakes import FakeRecordClient as _ReadsFake

pytestmark = pytest.mark.usefixtures("container_runtime_is_up")

HOST = "builder"
CHANNEL = "SR:C01:QF:SP"
REQUEST_ID = c.spool_key("alice", "e1")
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


def _request(state: str = "waiting", value: Any = 14, **fields: Any) -> dict[str, Any]:
    data: dict[str, Any] = {
        "id": REQUEST_ID,
        "kind": "machine_data",
        "title": f"Set {CHANNEL} to {value}",
        "text": "",
        "sender": "alice",
        "filed_at": "2026-12-01T09:00:00+00:00",
        "origin": "agent",
        "facts": {"attempted_value": value},
        "subject_key": CHANNEL,
        "client_token": None,
        "state": state,
        "decided_by": HOST if state != "waiting" else None,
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

        monkeypatch.setattr(requests_cmd, "_start_record_client", _open)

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


def _events(root: Path) -> list[str]:
    return [line["body"][c.REQUEST_EVENT_FIELD] for line in _host_lines(root)]


@pytest.mark.parametrize("verb", ["up", "restart"])
def test_a_successful_start_marks_an_admitted_request_accepted_and_live(
    repo: Path, record, verb: str
) -> None:
    record(_client(_request(), reads=[_request("accepted"), _request("live")]))

    result = CliRunner().invoke(cli, [verb, "-d"])

    assert result.exit_code == 0, result.output
    assert _events(repo) == [c.REQUEST_ACCEPTED, c.REQUEST_LIVE]
    assert all(line["body"][c.REQUEST_VIA_FIELD] == "host" for line in _host_lines(repo))
    assert f"request {REQUEST_ID}: limits now admit 14 on {CHANNEL}; marked live" in result.output


def test_a_start_as_built_answers_by_the_built_limits(repo: Path, record) -> None:
    record(_client(_request(), reads=[_request("accepted"), _request("live")]))

    result = CliRunner().invoke(cli, ["up", "--as-built", "-d"])

    assert result.exit_code == 0, result.output
    assert _events(repo) == [c.REQUEST_ACCEPTED, c.REQUEST_LIVE]


def test_a_value_only_the_unbuilt_source_admits_is_left(repo: Path, record) -> None:
    client = _client(_request(value=15))
    record(client)

    result = CliRunner().invoke(cli, ["up", "-d"])

    assert result.exit_code == 0, result.output
    assert _host_lines(repo) == []
    assert client.calls_to("request_get") == []


def test_a_build_without_limits_opens_no_record(repo: Path, record) -> None:
    (repo / "build" / "data" / "channel_limits.json").unlink()
    record(_client(_request()))

    result = CliRunner().invoke(cli, ["up", "-d"])

    assert result.exit_code == 0, result.output
    assert record.opened == []
    assert _host_lines(repo) == []
    assert not result.stderr.strip()


def test_unreadable_built_limits_never_fail_the_start(repo: Path, record) -> None:
    (repo / "build" / "data" / "channel_limits.json").write_text("{not json", encoding="utf-8")
    record(_client(_request()))

    result = CliRunner().invoke(cli, ["up", "-d"])

    assert result.exit_code == 0, result.output
    assert record.opened == []
    # The loader logs its own banner too; the step adds its one line.
    (line,) = [line for line in result.stderr.splitlines() if "requests not checked" in line]
    assert "osprey requests answered" in line


def test_a_request_the_limits_do_not_admit_is_left_and_nothing_is_printed(
    repo: Path, record
) -> None:
    record(_client(_request(value=16)))

    result = CliRunner().invoke(cli, ["up", "-d"])

    assert result.exit_code == 0, result.output
    assert _host_lines(repo) == []
    assert "request " not in result.output


def test_a_second_start_finds_the_request_live_and_does_nothing(repo: Path, record) -> None:
    client = _client(_request("live"))
    record(client)

    result = CliRunner().invoke(cli, ["up", "-d"])

    assert result.exit_code == 0, result.output
    assert _host_lines(repo) == []
    assert client.calls_to("request_get") == []
    assert "marked live" not in result.output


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
    assert "requests not checked against the limits" in line
    assert "not usable after 60 s" in line
    assert "osprey requests answered" in line
    assert _host_lines(repo) == []


def test_an_answer_the_record_refuses_is_one_line_and_the_start_succeeds(
    repo: Path, record
) -> None:
    # Declined by a receiver between the listing and the host's acceptance.
    record(_client(_request(), reads=[_request("declined")]))

    result = CliRunner().invoke(cli, ["up", "-d"])

    assert result.exit_code == 0, result.output
    assert _events(repo) == [c.REQUEST_ACCEPTED]
    (line,) = [line for line in result.stderr.splitlines() if line.strip()]
    assert f"request {REQUEST_ID}: not marked live: it is now declined" in line


def test_requests_off_opens_no_record(repo: Path, record) -> None:
    _write_config(repo, requests_on=False)
    record(_client(_request()))

    result = CliRunner().invoke(cli, ["up", "-d"])

    assert result.exit_code == 0, result.output
    assert record.opened == []
