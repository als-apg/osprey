"""A fresh demo deployment starts with the scenario's requests, written once.

``_start_stack`` activates the profile's default set before ``compose up``; with
``demo-history`` in it, that activation seeds the scenario's requests into the
roster's spools, and each scenario outcome into the host's spool as the close
of its thread. Read back through the one visibility rule, carol -- the demo's
only receiver -- sees every request, the open and the closed ones; alice
sees her own and the Notice; bob sees his own and the Notice, nothing of
alice's. A second start activates nothing and so writes nothing.

The receiver standing is derived from the shipped preset and tiers, as a build
stamps it, so a tier change that moved the receiver shows up here.
"""

from __future__ import annotations

import json
import shutil
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
import yaml

from osprey.agent_record import contract as c
from osprey.deployment import container_lifecycle
from osprey.deployment.compose_generator import spool_identity_dir
from osprey.deployment.web_terminals.request_standing import request_standing_from_privileges
from osprey.requests import state as st
from osprey.requests.access import visible
from tests.deployment.test_collect_all_preflight import stubbed_start  # noqa: F401 - fixture
from tests.deployment.test_request_receivers import _demo
from tests.simulation.test_apply_scenario_sessions import (  # noqa: F401 - fixture
    HOST,
    VIEW_CONFIG,
    _preset_web_terminals,
    built_view,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEMO_HISTORY = (
    REPO_ROOT / "src/osprey/templates/facilities/example/simulation/scenarios/demo-history.yaml"
)
ALICE, BOB, CAROL = "alice", "bob", "carol"


class _Reached(Exception):
    """Raised by the first store stage, which runs before any ``compose up``."""


@pytest.fixture(autouse=True)
def _record_on(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(c.RECORD_OFF_ENV, raising=False)


def _standing() -> dict[str, dict[str, bool]]:
    """The demo roster's request standing, as a build derives it from the tiers."""
    root, privileges = _demo()
    return request_standing_from_privileges(root, privileges)


def _config() -> dict[str, Any]:
    return {
        **VIEW_CONFIG,
        "project_name": "hello",
        "deployed_services": [],
        "deployment": {"host_identity": HOST, "request_standing": _standing()},
        "modules": {"web_terminals": _preset_web_terminals()},
        "simulation": {"default_scenarios": ["rf-thermal", "demo-history"]},
    }


@pytest.fixture
def deploy_project(built_view: Path, tmp_path: Path):  # noqa: F811 - the imported fixture
    """A deployment repo holding the example facility's real view and the demo config."""
    config = _config()
    shutil.copytree(built_view, tmp_path / "data" / "simulator")
    (tmp_path / "config.yml").write_text(yaml.safe_dump(config))
    return config, tmp_path


def _authored() -> list[dict[str, Any]]:
    """The demo's requests, each with the title it is seeded under.

    A write-access request states no title; it is titled by its login.
    """
    authored = yaml.safe_load(DEMO_HISTORY.read_text())["requests"]
    for request in authored:
        if request.get("subject") == st.SUBJECT_WRITE_ACCESS:
            request["title"] = f"Write access for login {request['sender']}"
    return authored


def _lines(project: Path) -> dict[str, list[dict[str, Any]]]:
    """Every spool line under *project*, by the login whose spool holds it."""
    out: dict[str, list[dict[str, Any]]] = {}
    root = spool_identity_dir(project, ALICE).parent
    if not root.is_dir():
        return out
    for directory in sorted(p for p in root.iterdir() if p.is_dir()):
        found = [
            json.loads(raw)
            for path in sorted(directory.iterdir())
            if path.suffix in (c.OPEN_SUFFIX, c.SEALED_SUFFIX)
            for raw in path.read_text().splitlines()
            if raw
        ]
        if found:
            out[directory.name] = found
    return out


def _fold(project: Path) -> dict[str, st.Request]:
    """The requests the spools fold to, stamped with each author's standing."""
    stamp = {
        login: st.STANDING_RECEIVER if grant["request_receiver"] else st.STANDING_PERSON
        for login, grant in _standing().items()
    }
    stamp[HOST] = st.STANDING_HOST
    ordered = sorted(
        ((identity, line) for identity, lines in _lines(project).items() for line in lines),
        key=lambda item: item[1]["ts"],
    )
    entries = []
    for order, (identity, line) in enumerate(ordered):
        ts = datetime.fromisoformat(line["ts"])
        entries.append(
            c.Entry(
                key=c.spool_key(identity, line["entry_id"]),
                kind=line["kind"],
                ts=ts,
                identity=identity,
                body={**line["body"], c.STANDING_FIELD: stamp[identity]},
                inserted_at=ts + timedelta(microseconds=order),
            )
        )
    return st.fold(entries, now=datetime.now(UTC))


def _seen_by(project: Path, login: str) -> dict[str, st.Request]:
    """What *login* reads, by title, under the one visibility rule."""
    receiver = _standing()[login]["request_receiver"]
    return {r.title: r for r in _fold(project).values() if visible(r, login, receiver=receiver)}


def _start_until_the_archiver_stage(
    monkeypatch: pytest.MonkeyPatch, config: dict[str, Any], project: Path
) -> dict[str, Any]:
    """Run ``_start_stack`` up to its first store stage; return what that stage saw."""
    seen: dict[str, Any] = {}

    def _stage(*_args: Any, scenarios_activated: bool = False, **_kwargs: Any) -> None:
        seen["scenarios_activated"] = scenarios_activated
        seen["lines"] = _lines(project)
        raise _Reached

    def _compose_up(*_args: Any, **_kwargs: Any) -> None:
        raise AssertionError("compose up ran before the scenario stages")

    # The roster's render catalog is a build output this repo stage does not hold;
    # whether its terminals can run is not what this stage pins.
    monkeypatch.setattr(container_lifecycle, "_collect_unmet_preconditions", lambda *a, **k: None)
    monkeypatch.setattr(container_lifecycle, "_ensure_service_tokens", lambda *a, **k: None)
    monkeypatch.setattr(container_lifecycle, "_archiver_store_deployed", lambda config: True)
    monkeypatch.setattr(container_lifecycle, "_stage_archiver_store", _stage)
    monkeypatch.setattr(container_lifecycle, "watched_compose_up", _compose_up)
    with pytest.raises(_Reached):
        container_lifecycle._start_stack(config, [], project, detached=True)
    return seen


def test_the_demo_roster_has_carol_as_its_only_receiver() -> None:
    standing = _standing()
    assert standing[CAROL]["request_receiver"] is True
    assert standing[ALICE] == {"person": True, "request_receiver": False}
    assert standing[BOB] == {"person": True, "request_receiver": False}


@pytest.mark.usefixtures("stubbed_start")
def test_a_fresh_start_seeds_the_requests_before_compose_up(
    monkeypatch: pytest.MonkeyPatch, deploy_project
) -> None:
    config, project = deploy_project

    seen = _start_until_the_archiver_stage(monkeypatch, config, project)

    assert seen["scenarios_activated"] is True
    assert seen["lines"], "no request reached a spool before compose up"
    assert set(seen["lines"]) <= {ALICE, BOB, CAROL, HOST}


def test_carol_sees_every_seeded_request_open_and_closed(deploy_project) -> None:
    config, project = deploy_project
    assert container_lifecycle._activate_default_scenarios(config, project)

    seen = _seen_by(project, CAROL)

    authored = _authored()
    assert sorted(seen) == sorted(r["title"] for r in authored)
    for request in authored:
        outcome = request.get("outcome")
        got = seen[request["title"]]
        assert got.cause == (outcome["state"] if outcome else None), request["title"]
        assert got.state == (st.STATE_CLOSED if outcome else st.STATE_OPEN), request["title"]
    filed = [r for r in seen.values() if r.kind != st.KIND_NOTICE]
    assert st.STATE_OPEN in {r.state for r in filed}
    assert {st.CAUSE_CLOSED, st.CAUSE_LIBRARY_ADDED} <= {r.cause for r in filed}
    assert {r.sender for r in filed} == {ALICE, BOB}


def test_alice_sees_her_own_requests_open_and_closed_and_the_notice(
    deploy_project,
) -> None:
    config, project = deploy_project
    assert container_lifecycle._activate_default_scenarios(config, project)

    seen = _seen_by(project, ALICE)

    authored = _authored()
    assert sorted(seen) == sorted(
        r["title"] for r in authored if r["sender"] == ALICE or r["kind"] == st.KIND_NOTICE
    )
    own = [r for r in seen.values() if r.kind != st.KIND_NOTICE]
    assert own and all(r.sender == ALICE for r in own)
    assert st.STATE_OPEN in {r.state for r in own}
    assert {st.CAUSE_CLOSED, st.CAUSE_LIBRARY_ADDED} <= {r.cause for r in own}
    (notice,) = [r for r in seen.values() if r.kind == st.KIND_NOTICE]
    assert notice.sender == CAROL


def test_bob_sees_his_own_requests_and_the_notice_only(deploy_project) -> None:
    config, project = deploy_project
    assert container_lifecycle._activate_default_scenarios(config, project)

    seen = _seen_by(project, BOB)

    authored = _authored()
    assert sorted(seen) == sorted(
        r["title"] for r in authored if r["sender"] == BOB or r["kind"] == st.KIND_NOTICE
    )
    own = [r for r in seen.values() if r.kind != st.KIND_NOTICE]
    assert own and all(r.sender == BOB for r in own)
    assert not [r for r in seen.values() if r.sender == ALICE]
    assert [r.sender for r in seen.values() if r.kind == st.KIND_NOTICE] == [CAROL]


def test_a_second_start_adds_no_request(deploy_project) -> None:
    config, project = deploy_project
    assert container_lifecycle._activate_default_scenarios(config, project)
    before = _lines(project)
    assert before

    assert container_lifecycle._activate_default_scenarios(config, project) == ()
    assert _lines(project) == before
    assert len(_fold(project)) == len(_authored())
