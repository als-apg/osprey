"""The gate: a request passes only when its login's record names the real machine."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Any

import pytest
from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient
from machine_state_app.gate import login_on_real_machine

from osprey.apps.sdk import configure_app, owner_target
from osprey.interfaces.common_middleware import OPERATOR_SECRET_HEADER
from osprey.utils.owner_header import OWNER_HEADER
from osprey_connectors.control_context import RECORD_FILENAME
from osprey_connectors.posture_store import CONTROL_CONTEXT_TREE_ENV_VAR, CONTROL_TREE_MARKER_NAME
from osprey_connectors.types import default_target, target_kind
from tests.apps.machine_state._backend import (
    DEFAULT_REAL,
    LOGIN,
    REAL,
    SECRET,
    STANDIN,
    UNNAMED_SECRET,
    Configure,
    credentials,
    record,
)

# The suite's auth seam signs every client in as the process's own login; these
# tests are about who the web gate names, so they present their own credential.
pytestmark = [pytest.mark.no_auth_seam, pytest.mark.usefixtures("tree")]

#: The simulator is the default target; the real machine is configured beside it.
DEFAULT_SIMULATOR = {
    "type": "virtual_accelerator",
    "connector": {"virtual_accelerator": {"serving": "container"}, "epics": REAL},
}
#: No real machine at all.
NO_REAL = {
    "type": "virtual_accelerator",
    "connector": {"virtual_accelerator": {"serving": "container"}, "standin": STANDIN},
}


def client() -> TestClient:
    """A backend behind the web gate, with one route that asks for the login."""
    app = FastAPI()

    @app.get("/api/login")
    def login(name: Annotated[str, Depends(login_on_real_machine)]) -> dict[str, str]:
        return {"login": name}

    configure_app(app, static_dir=Path(__file__).parent / "static")
    app.state.web_credentials = credentials()
    return TestClient(app)


def refusal(secret: str = SECRET, **headers: str) -> str:
    """The one sentence a refused request is answered with."""
    answer = client().get("/api/login", headers={OPERATOR_SECRET_HEADER: secret, **headers})
    assert answer.status_code == 403, answer.text
    detail = answer.json()["detail"]
    assert isinstance(detail, str)
    assert detail.endswith(".")
    assert ". " not in detail
    return detail


@pytest.mark.parametrize("section", [DEFAULT_REAL, DEFAULT_SIMULATOR])
def test_a_login_recorded_on_the_real_machine_passes_and_is_named(
    tree: Path, configure: Configure, section: dict[str, Any]
) -> None:
    configure(section)
    record(tree, "live")
    answer = client().get("/api/login", headers={OPERATOR_SECRET_HEADER: SECRET})
    assert answer.status_code == 200, answer.text
    assert answer.json() == {"login": LOGIN}


@pytest.mark.parametrize(
    ("target", "named"), [("standin", "the stand-in"), ("va", "the simulator")]
)
def test_a_login_on_another_machine_is_told_how_to_switch(
    tree: Path, target: str, named: str
) -> None:
    record(tree, target)
    assert refusal() == (
        f"Machine states exist for the real machine only, and this login is on {named}: "
        "the control-target chip in the sidebar switches it to the real machine."
    )


def test_a_stand_in_not_recognised_as_the_deployments_own_is_refused(
    tree: Path, configure: Configure
) -> None:
    section = {
        "type": "epics",
        "connector": {
            "epics": REAL,
            "standin": {"gateways": {"read_only": {"address": "elsewhere.example", "port": 5064}}},
        },
    }
    configure(section)
    # What makes the case: the reader of the kind calls this stand-in real.
    assert target_kind({"control_system": section}, "standin") == "real"
    record(tree, "standin")
    assert "this login is on the stand-in" in refusal()


def test_every_request_is_judged_by_the_record_of_that_moment(tree: Path) -> None:
    backend = client()
    headers = {OPERATOR_SECRET_HEADER: SECRET}
    answers = []
    for target in ("live", "standin", "live"):
        record(tree, target)
        answers.append(backend.get("/api/login", headers=headers).status_code)
    assert answers == [200, 403, 200]


def test_a_request_that_names_no_login_is_refused(tree: Path) -> None:
    record(tree, "live")
    sentence = "The request names no login, so its machine cannot be established."
    assert refusal(UNNAMED_SECRET) == sentence
    # Nor does a name the caller writes itself.
    assert refusal(UNNAMED_SECRET, **{OWNER_HEADER: LOGIN}) == sentence


def test_another_logins_record_does_not_count(tree: Path) -> None:
    record(tree, "live", login="bob")
    record(tree, "va")
    assert "this login is on the simulator" in refusal()


def test_a_login_with_no_record_is_refused_though_the_default_is_the_real_machine() -> None:
    assert default_target(DEFAULT_REAL) == "live"
    assert owner_target(DEFAULT_REAL, LOGIN) == "live"
    assert refusal() == (
        "No control target is recorded for this login, so its machine cannot be established."
    )


def test_a_login_with_no_control_target_is_refused(tree: Path) -> None:
    record(tree, None)
    assert refusal() == "This login has no control target, so it is on no machine."


UNREADABLE = (
    "The control target of this login cannot be read, so its machine cannot be established."
)


@pytest.mark.parametrize(
    "text", ["", "{not json", "[]", '{"schema": 1, "target": "elsewhere", "generation": 1}']
)
def test_a_record_that_cannot_be_read_is_refused(tree: Path, text: str) -> None:
    record(tree, "live").write_text(text, encoding="utf-8")
    assert refusal() == UNREADABLE


def test_a_directory_in_the_records_place_is_refused(tree: Path) -> None:
    (tree / LOGIN / RECORD_FILENAME).mkdir(parents=True)
    assert refusal() == UNREADABLE


def test_a_link_to_another_logins_record_is_refused(tree: Path) -> None:
    real = record(tree, "live", login="bob")
    (tree / LOGIN).symlink_to(real.parent)
    assert refusal() == UNREADABLE
    (tree / LOGIN).unlink()
    (tree / LOGIN).mkdir()
    (tree / LOGIN / RECORD_FILENAME).symlink_to(real)
    assert refusal() == UNREADABLE


NO_TREE = (
    "The machine-state container does not hold the logins' control targets, "
    "so the machine of this login cannot be established."
)


@pytest.mark.parametrize("bound", [None, "", "  "])
def test_a_container_without_the_control_tree_is_refused(
    monkeypatch: pytest.MonkeyPatch, bound: str | None
) -> None:
    if bound is None:
        monkeypatch.delenv(CONTROL_CONTEXT_TREE_ENV_VAR)
    else:
        monkeypatch.setenv(CONTROL_CONTEXT_TREE_ENV_VAR, bound)
    assert owner_target(DEFAULT_REAL, LOGIN) == "live"
    assert refusal() == NO_TREE


def test_a_directory_the_build_did_not_provision_is_not_the_control_tree(tree: Path) -> None:
    record(tree, "live")
    (tree / CONTROL_TREE_MARKER_NAME).unlink()
    assert refusal() == NO_TREE


@pytest.mark.parametrize(
    "section",
    [
        NO_REAL,
        {},
        None,
        # Two real machines: which one is meant is not stated.
        {"type": "standin", "connector": {"standin": STANDIN, "epics": REAL, "doocs": {"a": 1}}},
        # A type nothing is configured for.
        {"type": "epics"},
    ],
)
def test_a_deployment_that_configures_no_real_machine_is_refused(
    tree: Path, configure: Configure, section: Any
) -> None:
    configure(section)
    # Left by a deployment that had one.
    record(tree, "live")
    assert refusal() == (
        "Machine states exist for the real machine only, and this deployment configures none."
    )
