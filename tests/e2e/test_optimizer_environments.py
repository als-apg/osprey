"""Optimizer environments made in the panel, on deployments that ship none.

Three deployments of the ``hello-world`` facility with its simulator in a
container, one after the other, each driven over HTTP the way a browser drives it: through a web
terminal's own origin, session cookie and panel proxy, to the OPTIMIZER panel's
sidecar and the optimizer service behind it. Nothing writes into the
environment store but the service.

* a roster (two admins and one login without admin rights) behind nginx, with
  neither a limits file nor an environment file: an admin makes an environment,
  another login runs it and approves the writes, and no container restarts. Two
  more environments hold a knob to a largest change per write: one run crosses
  its range in many writes, and one is cancelled on the way;
* one user and no roster: that user makes an environment and runs it;
* the same published on the network: nobody can make one, and the panel is told why.

No model is involved. Gating: needs a container runtime. Runs in its own
``optimizer-environments-e2e`` cell of the ``stack-e2e`` CI job.

CONTAINER SAFETY: teardown is ``osprey down``, then the removal of exactly the
images and volumes these projects made.
"""

from __future__ import annotations

import itertools
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
import pytest
import yaml

from osprey.cli.web_cmd import _STARTUP_LINE
from osprey.deployment.web_terminals.auth_credentials import terminal_secret_var
from osprey.deployment.web_terminals.render_naming import render_project
from osprey_connectors.identity import acting_identity
from osprey_optimizer.environments.spec import EnvironmentFile
from tests.e2e._deploy_support import (
    RUNTIME,
    STAND_IN_PROVIDER_KEY,
    env_from_example,
    env_value,
    find_osprey_console_script,
    format_failure,
    host_deploy_gate,
    host_stack_lock,
    run_osprey,
    runtime_cli,
    runtime_logs,
)
from tests.e2e._orm_stack import VA_CA_PORT, VA_PVA_PORT, force_image_rebuild
from tests.e2e._server_port import bound_port
from tests.e2e._volumes import remove_project_volumes
from tests.e2e.profile_edits import set_pairs

pytestmark = [
    pytest.mark.e2e,
    pytest.mark.slow,
    # The roster's terminals run the real project image.
    pytest.mark.dockerbuild,
    pytest.mark.skipif(shutil.which(RUNTIME) is None, reason=f"{RUNTIME} not available"),
]

ROSTER_PROJECT_NAME = "osprey-e2e-optimizer-roster"
SINGLE_PROJECT_NAME = "osprey-e2e-optimizer-single"
PUBLISHED_PROJECT_NAME = "osprey-e2e-optimizer-published"
#: Port blocks no other lane uses: every port of a deployment sits above its base,
#: nginx on the base itself.
ROSTER_PORT_BASE = 26000
SINGLE_PORT_BASE = 32000
PUBLISHED_PORT_BASE = 33000

#: One run of this module per host: the project names and ports are fixed.
STACK_LOCK = Path(tempfile.gettempdir()) / "osprey-e2e-optimizer-environments.lock"

RENDER_TIMEOUT_SEC = 600
DEPLOY_UP_TIMEOUT_SEC = 1800
READY_TIMEOUT_SEC = 240.0
RUN_TIMEOUT_SEC = 180.0

BEAM_CURRENT = "SR:BEAM:CURRENT"
FOCUSING = "SR:MAG:QF:01:CURRENT:SP"
FOCUSING_READBACK = "SR:MAG:QF:01:CURRENT:RB"
DEFOCUSING = "SR:MAG:QD:01:CURRENT:SP"
SETPOINTS = {FOCUSING, DEFOCUSING}
#: The width of each knob's range in an environment made here.
RANGE = 2.0

NOT_AN_ADMIN = "only an admin can create, change, copy or delete an environment"
ADMIN_ACCESS = {"web_panels": ["optimizer"], "config": {"web.config_panel.enabled": True}}
OPERATOR_ACCESS = {"web_panels": ["optimizer"], "config": {"web.config_panel.enabled": False}}


# -- a login at its terminal --------------------------------------------------------


@dataclass
class Login:
    """One person's browser: a terminal's address and the session cookie it gave."""

    name: str
    origin: str
    prefix: str = ""
    client: httpx.Client = field(
        default_factory=lambda: httpx.Client(timeout=60.0, trust_env=False), repr=False
    )

    def sign_in(self, secret: str) -> None:
        answer = self.client.get(f"{self.origin}{self.prefix}/", params={"token": secret})
        assert answer.status_code == 303, f"{self.name} cannot sign in: {answer.status_code}"

    def terminal(self, method: str, path: str, **kwargs: Any) -> httpx.Response:
        return self.client.request(
            method,
            f"{self.origin}{self.prefix}{path}",
            headers={"Origin": self.origin, "Accept": "application/json"},
            **kwargs,
        )

    def panel(self, method: str, path: str, **kwargs: Any) -> httpx.Response:
        """A request the OPTIMIZER panel makes, through this terminal's proxy."""
        return self.terminal(method, f"/panel/optimizer{path}", **kwargs)


def _ok(answer: httpx.Response, status: int = 200) -> Any:
    """The JSON of an answer that must carry ``status``."""
    assert answer.status_code == status, (
        f"{answer.request.method} {answer.request.url.path}: "
        f"{answer.status_code} {answer.text[:2000]}"
    )
    return answer.json() if answer.content else None


def _until(what: str, probe: Callable[[], Any], timeout: float) -> Any:
    """The first truthy answer of ``probe``; its last refusal when none comes in time."""
    deadline = time.monotonic() + timeout
    last: object = None
    while time.monotonic() < deadline:
        try:
            if found := probe():
                return found
        except (httpx.HTTPError, AssertionError) as exc:
            last = exc
        time.sleep(1.0)
    raise AssertionError(f"{what} did not happen within {timeout:.0f}s (last: {last})")


# -- what a person does in the panel ------------------------------------------------


def _setpoints(login: Login) -> dict[str, float]:
    """Where the two knobs stand on the simulator."""
    answer = _ok(
        login.panel(
            "GET",
            "/environments/channels/readings",
            params={"target": "va", "names": [FOCUSING, DEFOCUSING]},
        )
    )
    assert not answer["unanswered"], answer
    return {
        "focusing": answer["readings"][FOCUSING]["value"],
        "defocusing": answer["readings"][DEFOCUSING]["value"],
    }


def _new_environment(login: Login, name: str, **focusing: Any) -> dict[str, Any]:
    """An environment as the form fills it: two knobs, a window up from their present values.

    ``focusing`` adds fields to the first knob.
    """
    present = _setpoints(login)

    def knob(entry: str, setpoint: str) -> dict[str, Any]:
        low = present[entry]
        return {"setpoint": setpoint, "min": low, "max": low + RANGE, "step_size": 0.1}

    return {
        "name": name,
        "description": "Beam current against two quadrupole currents",
        "variables": {
            "focusing": {
                **knob("focusing", FOCUSING),
                "readback": FOCUSING_READBACK,
                **focusing,
            },
            "defocusing": knob("defocusing", DEFOCUSING),
        },
        "observables": {"beam_current": {"channel": BEAM_CURRENT, "units": "mA"}},
        "default_objective": "beam_current",
    }


def _create(login: Login, content: dict[str, Any]) -> dict[str, Any]:
    saved = _ok(
        login.panel("POST", "/relay/environments", params={"target": "va"}, json=content), 201
    )
    assert saved["unanswered"] == {}, saved
    return saved["environment"]


def _listed(login: Login) -> dict[str, dict[str, Any]]:
    return {entry["name"]: entry for entry in _ok(login.panel("GET", "/environments"))}


def _start(login: Login, environment: dict[str, Any], **draft: Any) -> tuple[str, dict[str, Any]]:
    """Draft, review, start and approve a short run as ``login``; its job and the approval card.

    ``draft`` changes the drafted fields.
    """
    job = _ok(
        login.panel(
            "POST",
            "/relay/optimizations",
            json={
                "environment_name": environment["name"],
                "control_target": "va",
                "objective_name": "beam_current",
                "n_initial_samples": 2,
                "n_iterations": 2,
                **draft,
            },
        )
    )["job_id"]
    shown = login.panel("GET", f"/jobs/{job}/config")
    assert _ok(shown)["environment_revision"] == environment["revision"]
    revision = shown.headers["x-config-revision"]
    _ok(login.panel("POST", f"/relay/jobs/{job}/start", params={"config_revision": revision}))

    def waiting() -> list[dict[str, Any]]:
        _still_going(login, job)
        return _ok(login.terminal("GET", "/api/terminal/write-authorizations"))["requests"]

    (request,) = _until(f"the write request of run {job}", waiting, RUN_TIMEOUT_SEC)
    route = "/api/terminal/write-authorizations"
    card = _ok(login.terminal("GET", f"{route}/requests/{request['id']}"))
    _ok(login.terminal("POST", route, json={"request_id": request["id"]}))
    return job, card


def _result(login: Login, environment: dict[str, Any], job: str) -> dict[str, Any]:
    """The record of an ended run of ``environment``."""
    (result,) = [entry for entry in _ok(login.panel("GET", "/results")) if entry["job_id"] == job]
    assert result["environment_id"] == environment["id"]
    details = _ok(login.panel("GET", f"/results/{result['run_id']}"))
    assert set(details["channels"].values()) == SETPOINTS
    return details


def _run_to_completion(
    login: Login, environment: dict[str, Any], **draft: Any
) -> tuple[dict[str, Any], dict[str, Any]]:
    """A run of ``environment`` from draft to end; its approval card and its record."""
    job, card = _start(login, environment, **draft)
    _until(f"the end of run {job}", lambda: not _still_going(login, job), RUN_TIMEOUT_SEC)
    details = _result(login, environment, job)
    assert len(details["data_records"]) >= 4, details["data_records"]
    return card, details


def _still_going(login: Login, job: str) -> bool:
    """Whether the run has yet to complete. A run that ended any other way fails the test."""
    state = _ok(login.panel("GET", f"/jobs/{job}"))
    if state["status"] in ("error", "cancelled"):
        pytest.fail(
            f"run {job} ended as {state['status']}: {state['error_message']}\n{state['logs']}"
        )
    return state["status"] != "completed"


# -- a deployment -------------------------------------------------------------------


def _osprey(args: list[str], repo: Path, timeout: int) -> None:
    done = run_osprey(find_osprey_console_script(), args, repo, timeout=timeout)
    if done.returncode != 0:
        pytest.fail(format_failure(f"osprey {args[0]}", done))


def _build(repo: Path) -> None:
    _osprey(["build", "--skip-deps", "--skip-lifecycle", "--dev"], repo, RENDER_TIMEOUT_SEC)


def _up(repo: Path) -> None:
    with host_deploy_gate():
        _osprey(["up", "-d", "--dev"], repo, DEPLOY_UP_TIMEOUT_SEC)


def _init(repo: Path, port_base: int, config: dict[str, Any]) -> None:
    """``osprey init`` of the smallest facility, its simulator in a container and writes asked."""
    edits = {
        "port_base": port_base,
        "optimizer": {},
        "optimizer_web": {},
        "web_panels": ["optimizer"],
        "virtual_accelerator": {"port": VA_CA_PORT, "pva_port": VA_PVA_PORT},
        "config": {
            "container_runtime": RUNTIME,
            "control_system.writes": "asked",
            "control_system.connector.virtual_accelerator.serving": "container",
            "archiver.type": "no_archiver",
            **config,
        },
    }
    _osprey(
        ["init", str(repo), "--preset", "hello-world", "--no-git", *set_pairs(edits)],
        repo.parent,
        RENDER_TIMEOUT_SEC,
    )


def _write_env(repo: Path) -> None:
    """The secrets file, with the stand-in key; what the build wrote into it is kept."""
    env_path = repo / ".env"
    kept = env_path.read_text(encoding="utf-8") if env_path.exists() else None
    text = env_from_example(repo) if kept is None else f"{kept.rstrip()}\n{STAND_IN_PROVIDER_KEY}"
    env_path.write_text(text, encoding="utf-8")
    env_path.chmod(0o600)


@contextmanager
def _deployed(repo: Path, *images: str) -> Iterator[None]:
    """``osprey up`` of a built repo on images of the current source; everything removed after."""
    project = repo.name
    images = (
        f"{project}:local",
        *(f"{project}-{service}:local" for service in ("optimizer", "optimizer-web", "va")),
        *images,
    )
    force_image_rebuild(*images)
    try:
        _up(repo)
        yield
    except BaseException:
        for container in _containers(project):
            print(runtime_logs(container))
        raise
    finally:
        with host_deploy_gate():
            down = run_osprey(find_osprey_console_script(), ["down"], repo, timeout=300)
        if down.returncode != 0:
            print(format_failure("osprey down", down))
        remove_project_volumes(project, runtime=RUNTIME)
        force_image_rebuild(*images)


def _containers(project: str) -> dict[str, str]:
    """Each container of ``project``: which one it is, and since when and how often it started."""
    names = runtime_cli(
        "ps", "-a", "--filter", f"label=com.docker.compose.project={project}",
        "--format", "{{.Names}}",
    ).stdout.split()  # fmt: skip
    started = "{{.Id}} {{.State.StartedAt}} {{.RestartCount}}"
    return {
        name: runtime_cli("inspect", "--type", "container", "-f", started, name).stdout.strip()
        for name in names
    }


def _record(repo: Path) -> list[dict[str, Any]]:
    """Every change of an environment the service recorded, oldest first."""
    path = repo / "var" / "state" / "optimizer" / "environments" / "record.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _writes(repo: Path, card: dict[str, Any]) -> list[dict[str, Any]]:
    """Every write the run approved on ``card`` has made, from its ledger on the host."""
    path = repo / "var" / "write_ledger" / f"{card['id']}.ledger.json"
    if not path.exists():
        return []
    return json.loads(path.read_text(encoding="utf-8"))["steps"]


@pytest.fixture(scope="module", autouse=True)
def _one_run_per_host() -> Iterator[None]:
    with host_stack_lock(STACK_LOCK):
        yield


# -- a roster -----------------------------------------------------------------------


@dataclass
class Roster:
    repo: Path
    alice: Login
    bob: Login
    carol: Login


@pytest.fixture(scope="class")
def roster(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Roster]:
    """alice and carol are admins, bob is not; no channel has limits, no environment exists."""
    repo = tmp_path_factory.mktemp("roster") / ROSTER_PROJECT_NAME
    _init(
        repo,
        ROSTER_PORT_BASE,
        {
            "deploy.fqdn": "127.0.0.1",
            "modules.web_terminals": {
                "enabled": True,
                "image_source": "local",
                "default_tier": "readwrite",
                "users": [
                    {"name": "alice", "index": 0, "tier": "admin"},
                    {"name": "bob", "index": 1, "tier": "readwrite"},
                    {"name": "carol", "index": 2, "tier": "admin"},
                ],
                "auth": {"method": "token"},
            },
        },
    )
    # The bundled access levels show panels this facility does not have.
    (repo / "tiers" / "admin.yml").write_text(json.dumps(ADMIN_ACCESS), encoding="utf-8")
    (repo / "tiers" / "readwrite.yml").write_text(json.dumps(OPERATOR_ACCESS), encoding="utf-8")
    (repo / "facility" / "limits.yaml").unlink()
    _build(repo)
    _write_env(repo)

    tiers = (f"{render_project(repo.name, tier)[0]}:local" for tier in ("admin", "readwrite"))
    with _deployed(repo, f"{repo.name}-live-switches:local", *tiers):
        logins = {}
        for name in ("alice", "bob", "carol"):
            login = Login(name, f"http://127.0.0.1:{ROSTER_PORT_BASE}", f"/u/{name}")
            secret = env_value(repo, terminal_secret_var(name))
            _until(f"{name}'s terminal", lambda: login.sign_in(secret) is None, READY_TIMEOUT_SEC)  # noqa: B023
            _until("the panel", lambda: _listed(login) == {}, READY_TIMEOUT_SEC)  # noqa: B023
            logins[name] = login
        yield Roster(repo, **logins)


class TestRoster:
    """In a class, so the deployment is gone before the next one takes its simulator's ports."""

    def test_an_admin_makes_an_environment_and_another_login_runs_it(self, roster: Roster) -> None:
        before = _containers(ROSTER_PROJECT_NAME)

        session = _ok(roster.bob.panel("GET", "/relay/session"))
        assert (session["owner"], session["admin"]) == ("bob", False)
        assert session["admins"] == ["alice", "carol"]
        assert _ok(roster.alice.panel("GET", "/relay/session"))["admin"] is True
        # The form suggests the facility's channels.
        assert SETPOINTS | {BEAM_CURRENT} <= set(_ok(roster.alice.panel("GET", "/channels")))

        content = _new_environment(roster.alice, "quadrupoles")
        refused = roster.bob.panel(
            "POST", "/relay/environments", params={"target": "va"}, json=content
        )
        assert refused.status_code == 403
        assert NOT_AN_ADMIN in refused.json()["detail"]
        assert _record(roster.repo) == []

        environment = _create(roster.alice, content)
        assert _listed(roster.bob)["quadrupoles"]["revision"] == environment["revision"]

        card, _ = _run_to_completion(roster.bob, environment)
        # The person who approves is told that nothing limits these channels.
        assert {row["address"] for row in card["channels"]} == SETPOINTS
        assert {row["limits_state"] for row in card["channels"]} == {"none"}

        assert _containers(ROSTER_PROJECT_NAME) == before

    def test_the_record_names_who_changed_what(self, roster: Roster) -> None:
        content = _new_environment(roster.alice, "recorded")
        made = _create(roster.alice, content)
        changed_content = {**content, "description": "Changed by carol"}
        changed = _ok(
            roster.carol.panel(
                "PUT",
                f"/relay/environments/{made['id']}",
                params={"target": "va", "revision": made["revision"]},
                json=changed_content,
            )
        )["environment"]
        _ok(
            roster.alice.panel(
                "DELETE",
                f"/relay/environments/{made['id']}",
                params={"revision": changed["revision"]},
            ),
            204,
        )
        assert "recorded" not in _listed(roster.bob)

        lines = [line for line in _record(roster.repo) if line["id"] == made["id"]]
        assert [(line["login"], line["action"]) for line in lines] == [
            ("alice", "create"),
            ("carol", "change"),
            ("alice", "delete"),
        ]
        assert [line["revision"] for line in lines[:2]] == [made["revision"], changed["revision"]]
        assert EnvironmentFile(**yaml.safe_load(lines[0]["content"])) == EnvironmentFile(**content)
        assert yaml.safe_load(lines[1]["content"])["description"] == "Changed by carol"
        assert [line["time"] for line in lines] == sorted(line["time"] for line in lines)

    def test_a_run_travels_across_a_range_wider_than_one_write(self, roster: Roster) -> None:
        max_step = RANGE / 10
        environment = _create(
            roster.alice, _new_environment(roster.alice, "stepped", max_step=max_step)
        )
        # Held at the last point: a run that did not travel would write once per evaluation.
        # Enough points that they cannot all lie within one write of each other.
        card, details = _run_to_completion(
            roster.bob, environment, n_iterations=4, on_complete="hold"
        )

        config = details["config"]
        assert config["max_steps"] == {"focusing": max_step, "defocusing": None}
        assert config["writes"] == card["steps"]
        assert details["interrupted_move"] is None

        writes = _writes(roster.repo, card)
        assert len(details["data_records"]) == 6
        assert 6 < len(writes) <= card["steps"]
        points = [row["focusing"] for row in details["data_records"]]
        travelled = sum(abs(there - here) for here, there in itertools.pairwise(points))
        assert len(writes) >= travelled / max_step
        assert all(set(write["channels"]) == SETPOINTS for write in writes)

    def test_a_run_cancelled_during_a_move_answers_with_the_interrupted_move(
        self, roster: Roster
    ) -> None:
        # Points lie on the knob's grid of 0.1, so even the shortest move that travels takes
        # over 250 writes: longer than the poll below and the cancel after it need.
        content = _new_environment(roster.alice, "slow", max_step=RANGE / 5000)
        environment = _create(roster.alice, content)
        job, card = _start(roster.bob, environment)

        def moving() -> bool:
            # The first point is where the knobs stand, one write; the next one is a move.
            return _still_going(roster.bob, job) and len(_writes(roster.repo, card)) >= 3

        _until(f"a move of run {job}", moving, RUN_TIMEOUT_SEC)
        _ok(roster.bob.panel("POST", f"/relay/jobs/{job}/cancel"))

        def ended() -> dict[str, Any] | None:
            state = _ok(roster.bob.panel("GET", f"/jobs/{job}"))
            return state if state["status"] in ("completed", "error", "cancelled") else None

        state = _until(f"the end of run {job}", ended, RUN_TIMEOUT_SEC)
        assert state["status"] == "cancelled", state

        report = state["interrupted_move"]
        assert report is not None, state["logs"]
        assert (report["cause"], report["known"]) == ("cancelled", True)
        assert report["between_points"] is True
        assert [knob["uncertain"] for knob in report["knobs"]] == [False, False]
        assert _result(roster.bob, environment, job)["interrupted_move"] == report

        # The knobs stand where the report says, on the way across the range.
        left = {knob["name"]: knob["last_written"] for knob in report["knobs"]}
        assert _setpoints(roster.bob) == pytest.approx(left)
        focusing = content["variables"]["focusing"]
        assert focusing["min"] < left["focusing"] < focusing["max"]
        assert len(_writes(roster.repo, card)) < card["steps"]


# -- one user, no roster ------------------------------------------------------------


@contextmanager
def _osprey_web(repo: Path) -> Iterator[Login]:
    """``osprey web`` of a repo without a roster, with its user signed in."""
    log_path = repo.parent / "web.log"
    env = {
        key: value
        for key, value in os.environ.items()
        if key
        not in (
            "OSPREY_TERMINAL_SECRET",
            "OSPREY_TERMINAL_BIND_HOST",
            "OSPREY_CONFIG",
            "CONFIG_FILE",
        )
    }
    with log_path.open("w") as log:
        server = subprocess.Popen(
            [
                sys.executable, "-m", "osprey.cli.main", "web", "--host", "127.0.0.1",
                "--port", "0", "--shell", "true", "--skip-preflight",
            ],
            cwd=repo,
            env={**env, "CLAUDECODE": "", "BROWSER": "/usr/bin/true"},
            stdout=log,
            stderr=subprocess.STDOUT,
        )  # fmt: skip
    try:
        port = bound_port(log_path, _STARTUP_LINE, child=server)
        login = Login(acting_identity(), f"http://127.0.0.1:{port}")
        # `osprey up` minted the secret the terminal and the sidecar share.
        secret = env_value(repo, "OSPREY_TERMINAL_SECRET")
        _until("the terminal", lambda: login.sign_in(secret) is None, READY_TIMEOUT_SEC)
        _until("the panel", lambda: _listed(login) is not None, READY_TIMEOUT_SEC)
        yield login
    except BaseException:
        print(log_path.read_text(encoding="utf-8", errors="replace"))
        raise
    finally:
        server.terminate()
        try:
            server.wait(timeout=20)
        except subprocess.TimeoutExpired:
            server.kill()
            server.wait()


@contextmanager
def _without_a_roster(repo: Path, port_base: int, config: dict[str, Any]) -> Iterator[Login]:
    """The one user of a deployment, signed in at ``osprey web``."""
    _init(repo, port_base, config)
    _build(repo)
    _write_env(repo)
    with _deployed(repo), _osprey_web(repo) as user:
        yield user


def test_the_only_user_makes_an_environment_and_runs_it(tmp_path: Path) -> None:
    repo = tmp_path / SINGLE_PROJECT_NAME
    with _without_a_roster(repo, SINGLE_PORT_BASE, {}) as user:
        assert _ok(user.panel("GET", "/relay/session")) == {
            "owner": user.name,
            "admin": True,
            "admins": [user.name],
            "no_admin_reason": None,
        }
        environment = _create(user, _new_environment(user, "quadrupoles"))
        _run_to_completion(user, environment)
        assert [(line["login"], line["action"]) for line in _record(repo)] == [
            (user.name, "create")
        ]


def test_nobody_makes_an_environment_on_a_published_deployment_without_a_roster(
    tmp_path: Path,
) -> None:
    repo = tmp_path / PUBLISHED_PROJECT_NAME
    published = {"deployment.bind_address": "0.0.0.0"}
    with _without_a_roster(repo, PUBLISHED_PORT_BASE, published) as user:
        session = _ok(user.panel("GET", "/relay/session"))
        # Published, the shared secret no longer shows who is asking, so it names no account.
        assert (session["owner"], session["admin"], session["admins"]) == (None, False, [])
        # What the panel shows in place of the way to create one.
        assert session["no_admin_reason"] == (
            "the deployment is reachable from the network (deployment.bind_address is 0.0.0.0) "
            "and has no roster to name an admin"
        )
        refused = user.panel(
            "POST",
            "/relay/environments",
            params={"target": "va"},
            json=_new_environment(user, "quadrupoles"),
        )
        assert refused.status_code == 403
        assert refused.json()["detail"] == "the terminal named no admin; nothing was changed"
        assert _listed(user) == {}
        assert _record(repo) == []
