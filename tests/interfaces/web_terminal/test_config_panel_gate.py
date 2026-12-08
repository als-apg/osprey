"""Tests for the ``web.config_panel.enabled`` tier gate.

``config.yml`` and ``.claude/`` are what the agent's permission surface is
rendered from, so "may this tier edit them" is a privilege boundary rather than
a UI preference. ``web.config_panel.enabled: false`` therefore withdraws the
Config panel's whole SERVER surface:

* every verb on ``/api/config`` and ``/api/claude-setup`` refuses with 403, and
* ``GET /api/panels`` stops advertising the panel.

The first half is what makes the second half safe to rely on. A client-side
gate alone is undone by typing the route's URL, which is the exact gap this key
exists to close — so the route pins here are the load-bearing ones and the
payload pin is the client's half of the same fact.

Three properties are asserted directly, because each can regress on its own:

* **The gate is FIRST.** It runs ahead of the protected-set logic and ahead of
  anything that touches disk. A disabled panel must refuse a protected-key
  write with the *panel* refusal, never with a protected-key refusal — and
  must leave no backup behind, since a backup is itself a write derived from a
  file this request was never allowed to open.
* **Absent state fails closed.** The lifespan always resolves the key onto
  ``app.state``, so an app whose state lacks ``config_panel_enabled`` never
  ran it; the routes refuse there rather than guess the permissive posture.
  An absent KEY in config is a different thing: the lifespan resolves it to
  the enabled default (``test_lifespan_resolves_the_flag``).
* **The lifespan resolves it once.** ``create_app`` reads the key out of the
  config file it resolved into ``app.state.config_panel_enabled``; a quoted
  ``"false"`` is honoured as the boolean a human meant, and a value nobody can
  interpret falls back to the enabled default with a warning. A config file
  that exists but cannot be read closes the panel and is named in the refusal;
  no config file at all keeps the shipped default.
"""

from __future__ import annotations

import logging
import os
from collections import deque
from pathlib import Path
from unittest.mock import patch

import pytest
import yaml
from fastapi import FastAPI
from fastapi.testclient import TestClient

from osprey.interfaces.web_terminal.config_view import (
    PrivilegeGates,
    coerce_config_flag,
    resolve_privilege_gates,
    unreadable_config_refusal,
)
from osprey.interfaces.web_terminal.routes import router
from osprey.interfaces.web_terminal.routes.agent_activity import ACTIVITY_BUFFER_MAX
from tests.interfaces.web_terminal._started_app import terminal_client

#: The dotted key under test. Spelled once so a rename shows up as one edit.
CONFIG_PANEL_KEY = "web.config_panel.enabled"

#: A protected key: the write gate itself. Used to prove the panel gate runs
#: BEFORE the protected-set gate — both refuse with 403, so only the detail
#: tells the two apart.
PROTECTED_KEY = "control_system.writes_enabled"

#: An unprotected, agent-relevant key the panel may write when it is enabled.
COSMETIC_KEY = "claude_code.default_model"

#: Minimal config document: enough for the routes to parse, patch and diff.
BASE_CONFIG = {
    "project_name": "config-panel-gate",
    "control_system": {"writes_enabled": False},
    "claude_code": {"default_model": "claude-sonnet-5"},
}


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
    which the routes treat as disabled.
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


def _requests(client):
    """Every verb the Config panel reaches, as ``(label, callable)`` pairs.

    Both surfaces in one table: the panel is one privilege, and a verb that
    quietly stayed open would be the whole gap. ``POST /api/claude-setup`` is
    here alongside the PUT because dropping a NEW file into ``.claude/`` is the
    same move as rewriting one already there.
    """
    return [
        ("GET /api/config", lambda: client.get("/api/config")),
        (
            "PUT /api/config",
            lambda: client.put("/api/config", json={"raw": yaml.safe_dump(BASE_CONFIG)}),
        ),
        (
            "PATCH /api/config",
            lambda: client.patch("/api/config", json={"updates": {COSMETIC_KEY: "opus"}}),
        ),
        ("GET /api/claude-setup", lambda: client.get("/api/claude-setup")),
        (
            "PUT /api/claude-setup",
            lambda: client.put("/api/claude-setup", json={"path": "CLAUDE.md", "content": "hi"}),
        ),
        (
            "POST /api/claude-setup",
            lambda: client.post(
                "/api/claude-setup", json={"path": ".claude/skills/x/SKILL.md", "content": "hi"}
            ),
        ),
    ]


class TestDisabledRefusesEveryVerb:
    """``enabled: false`` closes both surfaces completely."""

    def test_refusal_names_the_key_that_produced_it(self, disabled_client):
        """An operator who meets the refusal can tell it from a broken deploy."""
        for label, send in _requests(disabled_client):
            response = send()
            assert response.status_code == 403, f"{label} returned {response.status_code}"
            detail = response.json()["detail"]
            assert "Config panel is disabled" in detail, f"{label}: {detail!r}"
            assert CONFIG_PANEL_KEY in detail, f"{label}: {detail!r}"

    def test_an_unreadable_config_names_the_file_in_every_refusal(self, project_dir):
        unreadable = project_dir / "config.yml"
        with _client(project_dir, config_panel_enabled=False) as client:
            client.app.state.config_unreadable_path = unreadable
            for label, send in _requests(client):
                response = send()
                assert response.status_code == 403, f"{label} returned {response.status_code}"
                detail = response.json()["detail"]
                assert detail == unreadable_config_refusal(unreadable), f"{label}: {detail!r}"


class TestGateRunsFirst:
    """Ahead of the protected set, and ahead of anything that touches disk."""

    def test_protected_patch_reports_the_panel_not_the_protected_key(self, disabled_client):
        response = disabled_client.patch("/api/config", json={"updates": {PROTECTED_KEY: True}})

        assert response.status_code == 403
        detail = response.json()["detail"]
        assert "Config panel is disabled" in detail
        assert PROTECTED_KEY not in detail

    def test_protected_put_reports_the_panel_not_the_protected_key(self, disabled_client):
        document = {**BASE_CONFIG, "control_system": {"writes_enabled": True}}

        response = disabled_client.put("/api/config", json={"raw": yaml.safe_dump(document)})

        assert response.status_code == 403
        assert "Config panel is disabled" in response.json()["detail"]

    def test_nothing_moves_on_disk(self, disabled_client, project_dir):
        """The file is byte-identical and no backup was taken.

        The backup counts: it is a copy of a file this request turned out not
        to be allowed to open, so a gate that let one be written would already
        have leaked the document it refused.
        """
        config_path = project_dir / "config.yml"
        before = config_path.read_bytes()

        for _label, send in _requests(disabled_client):
            send()

        assert config_path.read_bytes() == before
        backups = list(project_dir.rglob("config.yml.bak"))
        assert backups == []

    def test_no_refusal_frame_is_published(self, disabled_client):
        """A disabled panel is not a refused write — nothing reached the file.

        The protected-set refusals publish an activity frame because an attempt
        to rewrite the agent's constraints is something a watching operator
        should see. A request that never got past the front door is a different
        event and must not be reported as that one.
        """
        for _label, send in _requests(disabled_client):
            send()

        ring = disabled_client.app.state.agent_activity_buffer
        assert [frame for frame in ring if "refused" in frame["tool"]] == []


class TestEnabledIsUnchanged:
    """An explicitly enabled panel behaves exactly as it did before the key existed."""

    def test_explicit_true_serves_config(self, enabled_client):
        response = enabled_client.get("/api/config")

        assert response.status_code == 200
        assert "sections" in response.json()

    def test_unprotected_patch_still_lands(self, enabled_client, project_dir):
        response = enabled_client.patch("/api/config", json={"updates": {COSMETIC_KEY: "opus"}})

        assert response.status_code == 200
        document = yaml.safe_load((project_dir / "config.yml").read_text())
        assert document["claude_code"]["default_model"] == "opus"

    def test_protected_patch_still_reports_the_protected_key(self, enabled_client):
        """The protected-set gate is untouched by the new one in front of it."""
        response = enabled_client.patch("/api/config", json={"updates": {PROTECTED_KEY: True}})

        assert response.status_code == 403
        assert PROTECTED_KEY in response.json()["detail"]


class TestAbsentStateFailsClosed:
    """No ``config_panel_enabled`` on ``app.state`` is refused, not assumed enabled."""

    @pytest.mark.parametrize("path", ["/api/config", "/api/claude-setup"])
    def test_absent_state_attribute_refuses(self, default_client, path):
        response = default_client.get(path)

        assert response.status_code == 403
        assert "Config panel is disabled" in response.json()["detail"]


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


class TestResolvePrivilegeGates:
    """One reader answers both gates out of the file the surface resolved."""

    @staticmethod
    def _write(tmp_path, enabled, write_enabled=True):
        config_file = tmp_path / "config.yml"
        config_file.write_text(
            yaml.dump(
                {
                    "web": {
                        "config_panel": {"enabled": enabled},
                        "scaffold_gallery": {"write_enabled": write_enabled},
                    }
                }
            )
        )
        return config_file

    def test_a_named_file_answers_both_gates(self, tmp_path):
        config_file = self._write(tmp_path, False, write_enabled=False)

        gates = resolve_privilege_gates(config_file)

        assert gates == PrivilegeGates(False, False)

    def test_no_config_file_keeps_the_shipped_defaults_without_reading(self):
        def refuse_to_read(*args, **kwargs):
            pytest.fail("no config file was resolved, so nothing may be read")

        with patch("osprey_connectors.config.get_config_value", refuse_to_read):
            gates = resolve_privilege_gates(None)

        assert gates == PrivilegeGates(True, True)
        assert gates.config_unreadable_path is None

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

        assert resolve_privilege_gates(config_file).config_panel_enabled is expected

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
    def test_an_unreadable_file_closes_both_gates_and_names_it(self, tmp_path, breakage):
        config_file = tmp_path / "config.yml"
        if breakage == "broken-yaml":
            config_file.write_text("web: [unclosed\n  config_panel: {\n")
        elif breakage == "not-a-mapping":
            config_file.write_text("- web\n- config_panel\n")
        else:
            config_file.write_text(yaml.dump({"web": {"config_panel": {"enabled": True}}}))
            config_file.chmod(0)
        try:
            gates = resolve_privilege_gates(config_file)
        finally:
            config_file.chmod(0o644)

        assert gates.config_panel_enabled is False
        assert gates.scaffold_write_enabled is False
        assert gates.config_unreadable_path == config_file

    def test_the_failure_is_one_error_naming_the_file_and_both_surfaces(self, tmp_path, caplog):
        config_file = tmp_path / "config.yml"
        config_file.write_text("web: [unclosed\n")

        with caplog.at_level(logging.WARNING):
            resolve_privilege_gates(config_file)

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
        assert "Config panel" in message
        assert "scaffold gallery" in message

    def test_the_unreadable_refusal_names_the_file_and_the_fix(self):
        assert (
            unreadable_config_refusal(Path("/srv/p/config.yml"))
            == "/srv/p/config.yml could not be read; fix it and restart the server"
        )

    def test_an_uninterpretable_value_takes_the_closed_default(self, tmp_path, caplog):
        config_file = self._write(tmp_path, {"nested": 1})

        with caplog.at_level(logging.WARNING):
            gates = resolve_privilege_gates(config_file)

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
        assert client.get("/api/config").status_code == 403
        assert client.get("/api/claude-setup").status_code == 403
    finally:
        next(generator, None)


def test_lifespan_closes_both_gates_on_an_unreadable_config(workspace_dir):
    generator = _started_app(workspace_dir, None, raises=True)
    client = next(generator)
    try:
        resolved = (workspace_dir.parent / "config.yml").resolve()
        assert client.app.state.config_panel_enabled is False
        assert client.app.state.scaffold_write_enabled is False
        assert client.get("/api/panels").json()["config_unreadable_path"] == str(resolved)
        response = client.get("/api/config")
        assert response.status_code == 403
        assert str(resolved) in response.json()["detail"]
    finally:
        next(generator, None)


def test_lifespan_keeps_both_gates_closed_when_no_config_file_exists(workspace_dir, monkeypatch):
    """No config is not an admin's say-so: both surfaces stay closed, and nothing is unreadable."""
    generator = _started_app(workspace_dir, None, no_config_file=True, monkeypatch=monkeypatch)
    client = next(generator)
    try:
        assert client.app.state.config_panel_enabled is False
        assert client.app.state.scaffold_write_enabled is False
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
