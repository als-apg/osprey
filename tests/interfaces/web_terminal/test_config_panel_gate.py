"""Tests for the ``web.config_panel.enabled`` tier gate.

``web.config_panel.enabled`` marks the admin login: only there do the
admin-only routes (the safety-switch POST, the audit read) answer, and every
other login meets the admin gate's 403. A client-side gate alone is undone by
typing the route's URL, so the refusal is pinned here on the server, and the
``GET /api/panels`` flag is the client's half of the same fact.

Three properties are asserted directly, because each can regress on its own:

* **The refusal names its cause.** It names the key that produced it, or the
  config file that could not be read and the fix.
* **Absent state fails closed.** The lifespan always resolves the key onto
  ``app.state``, so an app whose state lacks ``config_panel_enabled`` never
  ran it; the gate refuses there rather than guess the permissive posture.
* **The lifespan resolves it once.** ``create_app`` reads the key out of the
  config file it resolved into ``app.state.config_panel_enabled``; a quoted
  ``"false"`` is honoured as the boolean a human meant, and a value nobody can
  interpret falls back to the closed default with a warning. A config file
  that exists but cannot be read closes the gate and is named in the refusal;
  no config file at all keeps the shipped default.
"""

from __future__ import annotations

import logging
import os
from collections import deque
from pathlib import Path

import pytest
import yaml
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from osprey.interfaces.web_terminal.config_view import (
    PrivilegeGates,
    TerminalConfigView,
    coerce_config_flag,
    unreadable_config_refusal,
)
from osprey.interfaces.web_terminal.routes import router
from osprey.interfaces.web_terminal.routes.admin_gate import _require_config_panel
from osprey.interfaces.web_terminal.routes.agent_activity import ACTIVITY_BUFFER_MAX
from tests.interfaces.web_terminal._started_app import terminal_client

#: The dotted key under test. Spelled once so a rename shows up as one edit.
CONFIG_PANEL_KEY = "web.config_panel.enabled"

#: Minimal config document: enough for the routes to parse.
BASE_CONFIG = {"project_name": "config-panel-gate"}

#: The admin-only route the end-to-end pins drive. Its gate runs before any
#: parameter check and before the record read, so a refusal needs no record.
ADMIN_ROUTE = "/api/audit/recent"


@pytest.fixture
def project_dir(tmp_path):
    """A project directory carrying a parseable ``config.yml``."""
    project = tmp_path / "project"
    project.mkdir()
    (project / "config.yml").write_text(yaml.safe_dump(BASE_CONFIG, sort_keys=False))
    return project


def _client(project_dir, *, config_panel_enabled):
    """A routes-only app pointed at *project_dir*.

    ``config_panel_enabled`` of ``None`` leaves the attribute OFF ``app.state``
    entirely — the state of an app built without the web terminal's lifespan,
    which the gate treats as disabled.
    """
    app = FastAPI()
    app.include_router(router)
    app.state.config_path = project_dir / "config.yml"
    app.state.project_cwd = str(project_dir)
    app.state.agent_activity_buffer = deque(maxlen=ACTIVITY_BUFFER_MAX)
    if config_panel_enabled is not None:
        app.state.config_panel_enabled = config_panel_enabled
    return TestClient(app)


@pytest.fixture
def disabled_client(project_dir):
    with _client(project_dir, config_panel_enabled=False) as client:
        yield client


@pytest.fixture
def enabled_client(project_dir):
    with _client(project_dir, config_panel_enabled=True) as client:
        yield client


@pytest.fixture
def default_client(project_dir):
    """No ``config_panel_enabled`` on state at all — an app that skipped the lifespan."""
    with _client(project_dir, config_panel_enabled=None) as client:
        yield client


class _FakeApp:
    def __init__(self, **state):
        self.state = type("State", (), state)()


class _FakeRequest:
    def __init__(self, **state):
        self.app = _FakeApp(**state)


def _refusal(**state) -> HTTPException:
    with pytest.raises(HTTPException) as caught:
        _require_config_panel(_FakeRequest(**state))
    return caught.value


class TestTheAdminGate:
    """``_require_config_panel`` opens on the admin login and refuses every other."""

    def test_the_admin_login_passes(self):
        assert _require_config_panel(_FakeRequest(config_panel_enabled=True)) is None

    def test_refusal_names_the_key_that_produced_it(self):
        """An operator who meets the refusal can tell it from a broken deploy."""
        refusal = _refusal(config_panel_enabled=False)

        assert refusal.status_code == 403
        assert CONFIG_PANEL_KEY in refusal.detail
        assert "admin login" in refusal.detail

    def test_an_unreadable_config_names_the_file(self, project_dir):
        unreadable = project_dir / "config.yml"

        refusal = _refusal(config_panel_enabled=False, config_unreadable_path=unreadable)

        assert refusal.status_code == 403
        assert refusal.detail == unreadable_config_refusal(unreadable)

    def test_absent_state_attribute_refuses(self):
        """No ``config_panel_enabled`` on ``app.state`` is refused, not assumed enabled."""
        refusal = _refusal()

        assert refusal.status_code == 403
        assert CONFIG_PANEL_KEY in refusal.detail

    def test_an_admin_route_answers_the_gate_over_http(self, default_client):
        response = default_client.get(ADMIN_ROUTE)

        assert response.status_code == 403
        assert response.json()["detail"] == _refusal().detail


class TestPanelsPayload:
    """``GET /api/panels`` never advertises a panel whose routes refuse."""

    def _payload(self, client):
        response = client.get("/api/panels")
        assert response.status_code == 200
        return response.json()

    def test_absent_state_attribute_reads_as_disabled(self, default_client):
        assert self._payload(default_client)["config_panel_enabled"] is False

    def test_unreadable_payload_names_the_file(self, project_dir):
        unreadable = project_dir / "config.yml"
        with _client(project_dir, config_panel_enabled=False) as client:
            client.app.state.config_unreadable_path = unreadable

            payload = self._payload(client)

        assert payload["config_unreadable_path"] == str(unreadable)

    def test_readable_payload_carries_no_path(self, enabled_client):
        assert self._payload(enabled_client)["config_unreadable_path"] is None

    def test_disabled_payload_never_lists_config(self, project_dir):
        """Not as a built-in, not as a custom panel, not as a focus target.

        The ids are planted deliberately: ``config`` is a drawer tab rather than
        a dock panel today, so nothing puts it in these lists — but a
        config-defined custom panel may claim any id, and the payload of a
        disabled deployment must not be the thing that hands it back.
        """
        with _client(project_dir, config_panel_enabled=False) as client:
            client.app.state.enabled_panels = ["artifacts", "config"]
            client.app.state.visible_panels = ["artifacts", "config"]
            client.app.state.custom_panels = [
                {"id": "config", "label": "CONFIG", "url": "http://localhost:9/"}
            ]
            client.app.state.default_panel = "config"
            client.app.state.active_panel = "config"

            payload = self._payload(client)

        assert "config" not in payload["enabled"]
        assert "config" not in payload["visible"]
        assert [panel["id"] for panel in payload["custom"]] == []
        assert "config" not in payload["labels"]
        assert payload["default"] is None
        assert payload["active"] is None

    def test_enabled_payload_leaves_the_panel_lists_alone(self, project_dir):
        """The filter is the disabled path's only; enabled changes nothing."""
        with _client(project_dir, config_panel_enabled=True) as client:
            client.app.state.enabled_panels = ["artifacts", "config"]
            client.app.state.visible_panels = ["artifacts", "config"]
            client.app.state.default_panel = "config"

            payload = self._payload(client)

        assert "config" in payload["enabled"]
        assert "config" in payload["visible"]
        assert payload["default"] == "config"


def _spelling_id(spelling: str) -> str:
    """A node-id-safe name for a quoted spelling: ``" off "`` is ``off_padded``."""
    stripped = spelling.strip()
    return stripped if stripped == spelling else f"{stripped}_padded"


class TestCoerceConfigFlag:
    """The pure coercion: what a config file is allowed to say."""

    @pytest.mark.parametrize(
        ("raw", "default", "expected"),
        [
            pytest.param(False, True, False, id="real_booleans_pass_through-False"),
            pytest.param(True, False, True, id="real_booleans_pass_through-True"),
            pytest.param(None, True, True, id="absent_key_takes_the_default-True"),
            pytest.param(None, False, False, id="absent_key_takes_the_default-False"),
            # The quoted-false cases are the ones a plain ``bool()`` gets wrong on a
            # default-ON switch: ``bool("false")`` is ``True``, so a deployment that
            # wrote the switch OFF in quotes would read as having asked for it ON.
            *(
                pytest.param(
                    spelling, True, False, id=f"quoted_false_is_honoured-{_spelling_id(spelling)}"
                )
                for spelling in ("false", "False", " off ", "no", "0")
            ),
            *(
                pytest.param(
                    spelling, False, True, id=f"quoted_true_is_honoured-{_spelling_id(spelling)}"
                )
                for spelling in ("true", "TRUE", "on", "yes", "1")
            ),
        ],
    )
    def test_a_flag_is_coerced(self, raw, default, expected):
        assert coerce_config_flag(CONFIG_PANEL_KEY, raw, default) is expected

    def test_uninterpretable_value_warns_and_takes_the_default(self, caplog):
        with caplog.at_level(logging.WARNING):
            result = coerce_config_flag(CONFIG_PANEL_KEY, {"enabled": True}, True)

        assert result is True
        assert any(
            CONFIG_PANEL_KEY in record.message and record.levelno == logging.WARNING
            for record in caplog.records
        ), "expected a WARNING naming the key"


class TestTerminalConfigViewGates:
    """The view answers the admin gate out of the file the terminal resolved."""

    @staticmethod
    def _write(tmp_path, enabled):
        config_file = tmp_path / "config.yml"
        config_file.write_text(yaml.dump({"web": {"config_panel": {"enabled": enabled}}}))
        return config_file

    def test_a_named_file_answers_the_gate(self, tmp_path):
        config_file = self._write(tmp_path, False)

        gates = TerminalConfigView(config_file).gates()

        assert gates == PrivilegeGates(False)

    @pytest.mark.parametrize(
        ("value", "variable", "expected"),
        [
            ("${OSPREY_TEST_CONFIG_PANEL:-false}", None, False),
            ("${OSPREY_TEST_CONFIG_PANEL}", "false", False),
            ("${OSPREY_TEST_CONFIG_PANEL}", None, False),
        ],
    )
    def test_a_variable_reference_is_expanded(
        self, tmp_path, monkeypatch, value, variable, expected
    ):
        if variable is None:
            monkeypatch.delenv("OSPREY_TEST_CONFIG_PANEL", raising=False)
        else:
            monkeypatch.setenv("OSPREY_TEST_CONFIG_PANEL", variable)
        config_file = self._write(tmp_path, value)

        assert TerminalConfigView(config_file).gates().config_panel_enabled is expected

    @pytest.mark.parametrize(
        "breakage",
        [
            "broken-yaml",
            "not-a-mapping",
            pytest.param(
                "permission-denied",
                marks=pytest.mark.skipif(
                    os.geteuid() == 0, reason="root reads a file whatever its mode"
                ),
            ),
        ],
    )
    def test_an_unreadable_file_closes_the_gate_and_names_it(self, tmp_path, breakage):
        config_file = tmp_path / "config.yml"
        if breakage == "broken-yaml":
            config_file.write_text("web: [unclosed\n  config_panel: {\n")
        elif breakage == "not-a-mapping":
            config_file.write_text("- web\n- config_panel\n")
        else:
            config_file.write_text(yaml.dump({"web": {"config_panel": {"enabled": True}}}))
            config_file.chmod(0)
        try:
            gates = TerminalConfigView(config_file).gates()
        finally:
            config_file.chmod(0o644)

        assert gates.config_panel_enabled is False
        assert gates.config_unreadable_path == config_file

    def test_the_failure_is_one_error_naming_the_file_and_the_closed_routes(self, tmp_path, caplog):
        config_file = tmp_path / "config.yml"
        config_file.write_text("web: [unclosed\n")

        with caplog.at_level(logging.WARNING):
            TerminalConfigView(config_file).gates()

        # The config loader reports its own parse error; the gates add exactly one.
        errors = [
            record
            for record in caplog.records
            if record.levelno == logging.ERROR
            and record.name == "osprey.interfaces.web_terminal.config_view"
        ]
        assert len(errors) == 1
        message = errors[0].getMessage()
        assert str(config_file) in message
        assert "admin-only routes are closed" in message

    def test_the_unreadable_refusal_names_the_file_and_the_fix(self):
        assert (
            unreadable_config_refusal(Path("/srv/p/config.yml"))
            == "/srv/p/config.yml could not be read; fix it and restart the server"
        )

    def test_an_uninterpretable_value_takes_the_closed_default(self, tmp_path, caplog):
        config_file = self._write(tmp_path, {"nested": 1})

        with caplog.at_level(logging.WARNING):
            gates = TerminalConfigView(config_file).gates()

        assert gates.config_panel_enabled is False
        assert gates.config_unreadable_path is None
        assert any(
            CONFIG_PANEL_KEY in record.message and record.levelno == logging.WARNING
            for record in caplog.records
        ), "expected a WARNING naming the key"


# ---- Startup: the lifespan resolves the key once, onto app.state ----


#: A render every raw reader in the lifespan parses but the deploy's loader
#: refuses (a connector call bound still spelled ``timeout``): the gates' reader
#: answers it as unreadable while the rest of start-up carries on.
UNREADABLE_RENDER = "control_system:\n  connector:\n    epics:\n      timeout: 5\n"


def _started_app(
    workspace_dir, configured, *, raises=False, no_config_file=False, monkeypatch=None
):
    """Run ``create_app``'s lifespan with *configured* as the key's value.

    ``configured`` of ``None`` omits the key, exercising the absent-key path;
    ``raises=True`` writes :data:`UNREADABLE_RENDER`, which is the
    unreadable-config path. The app is handed a real ``config.yml`` under the
    test's tmp dir carrying the key, because the gates answer out of the file
    the lifespan resolved. ``no_config_file=True`` hands it none and leaves
    neither ``CONFIG_FILE`` nor a ``config.yml`` in the working directory to
    find (it needs *monkeypatch*).
    """
    root = workspace_dir.parent
    if no_config_file:
        empty = root / "empty"
        empty.mkdir()
        monkeypatch.delenv("CONFIG_FILE", raising=False)
        monkeypatch.chdir(empty)
        config_path = None
    else:
        config_path = root / "config.yml"
        if raises:
            config_path.write_text(UNREADABLE_RENDER)
        else:
            document: dict = {"project_name": "config-panel-gate"}
            if configured is not None:
                document["web"] = {"config_panel": {"enabled": configured}}
            config_path.write_text(yaml.safe_dump(document))

    with terminal_client(workspace_dir, config_path=config_path) as client:
        yield client


@pytest.mark.parametrize(
    ("configured", "expected"),
    [
        (None, False),
        (True, True),
        (False, False),
        ("false", False),
        ("true", True),
        (["not", "a", "flag"], False),
    ],
)
def test_lifespan_resolves_the_flag(workspace_dir, configured, expected):
    generator = _started_app(workspace_dir, configured)
    client = next(generator)
    try:
        assert client.app.state.config_panel_enabled is expected
        assert client.get("/api/panels").json()["config_panel_enabled"] is expected
    finally:
        next(generator, None)


def test_lifespan_disabled_refuses_the_routes(workspace_dir):
    """End to end: the configured key really does close the surface."""
    generator = _started_app(workspace_dir, False)
    client = next(generator)
    try:
        assert client.get(ADMIN_ROUTE).status_code == 403
    finally:
        next(generator, None)


def test_lifespan_closes_the_gate_on_an_unreadable_config(workspace_dir):
    generator = _started_app(workspace_dir, None, raises=True)
    client = next(generator)
    try:
        resolved = (workspace_dir.parent / "config.yml").resolve()
        assert client.app.state.config_panel_enabled is False
        assert client.get("/api/panels").json()["config_unreadable_path"] == str(resolved)
        response = client.get(ADMIN_ROUTE)
        assert response.status_code == 403
        assert str(resolved) in response.json()["detail"]
    finally:
        next(generator, None)


def test_lifespan_keeps_the_gate_closed_when_no_config_file_exists(workspace_dir, monkeypatch):
    """No config is not an admin's say-so: the gate stays closed, and nothing is unreadable."""
    generator = _started_app(workspace_dir, None, no_config_file=True, monkeypatch=monkeypatch)
    client = next(generator)
    try:
        assert client.app.state.config_panel_enabled is False
        assert client.app.state.config_unreadable_path is None
        assert client.get("/api/panels").json()["config_unreadable_path"] is None
    finally:
        next(generator, None)


def test_lifespan_cosmetic_flags_stay_open_on_an_unreadable_config(workspace_dir):
    """Display settings keep their defaults; the terminal is a gate and closes."""
    from osprey.interfaces.web_terminal.app import DEFAULT_TOUR_POLICY

    generator = _started_app(workspace_dir, None, raises=True)
    client = next(generator)
    try:
        assert client.app.state.config_panel_enabled is False
        assert client.app.state.web_tour_policy == DEFAULT_TOUR_POLICY
        assert client.app.state.web_terminal_offered is False
    finally:
        next(generator, None)
