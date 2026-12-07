"""Tests for effort level reading from config."""

import pytest
import yaml
from fastapi import FastAPI
from fastapi.testclient import TestClient

from osprey.cli.chat_cmd import chat as chat_command
from osprey.interfaces.web_terminal.routes import router
from osprey.interfaces.web_terminal.routes.websocket import _read_effort_level


class TestReadEffortLevel:
    """Test _read_effort_level helper."""

    def test_returns_effort_when_present(self, tmp_path):
        config = tmp_path / "config.yml"
        config.write_text(yaml.dump({"claude_code": {"effort": "high"}}))
        assert _read_effort_level(config) == "high"

    @pytest.mark.parametrize(
        "config_doc",
        [{"claude_code": {"provider": "cborg"}}, {"control_system": {"connector": "epics"}}],
        ids=["no-effort-key", "no-claude-code-section"],
    )
    def test_returns_none_when_absent(self, tmp_path, config_doc):
        config = tmp_path / "config.yml"
        config.write_text(yaml.dump(config_doc))
        assert _read_effort_level(config) is None

    @pytest.mark.parametrize("path", [None, "nonexistent.yml"], ids=["no-path", "missing-file"])
    def test_returns_none_without_a_config_file(self, tmp_path, path):
        assert _read_effort_level(tmp_path / path if path else None) is None

    @pytest.mark.parametrize(
        "content",
        [": invalid: yaml: {{{{", ""],
        ids=["invalid-yaml", "empty-file"],
    )
    def test_returns_none_for_an_unreadable_config(self, tmp_path, content):
        config = tmp_path / "config.yml"
        config.write_text(content)
        assert _read_effort_level(config) is None


def _cli_effort_choices() -> list[str]:
    """The effort vocabulary ``osprey chat --effort`` accepts."""
    for param in chat_command.params:
        if param.name == "effort":
            return list(param.type.choices)
    raise AssertionError("osprey chat has no --effort option")


def test_the_settings_drawer_offers_the_cli_effort_vocabulary(tmp_path) -> None:
    """The drawer's effort select and the CLI flag speak one vocabulary.

    The drawer writes ``claude_code.effort`` straight into the deployment's
    config; a value the CLI would reject is a setting that looks applied and
    then falls back at the next launch, with nothing said. The drawer offers
    exactly the ``values`` that ``GET /api/config`` serves for the key, so the
    served choices are pinned here against the click option.
    """
    config = tmp_path / "config.yml"
    config.write_text(yaml.dump({"claude_code": {"effort": "high"}}), encoding="utf-8")
    app = FastAPI()
    app.include_router(router)
    app.state.config_path = config
    app.state.project_cwd = str(tmp_path)
    app.state.config_panel_enabled = True
    with TestClient(app) as client:
        response = client.get("/api/config")
    assert response.status_code == 200, response.text
    served = response.json()["fields"].get("claude_code.effort")
    assert served, "GET /api/config serves no field type for claude_code.effort"
    assert served["type"] == "enum"
    assert served["values"] == _cli_effort_choices()
