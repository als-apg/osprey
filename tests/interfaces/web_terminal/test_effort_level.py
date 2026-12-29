"""Tests for effort level reading from config."""

import pytest
import yaml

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
