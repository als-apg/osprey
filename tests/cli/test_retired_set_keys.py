"""A ``--set`` pair on a retired key is refused, naming the pair to pass instead.

The ``config:`` block is open, so without the refusal ``osprey set`` and
``osprey init --set`` would write a key nothing reads.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from click.testing import CliRunner

from osprey.cli.build_profile_resolve import cli_edit_layer
from osprey.cli.set_cmd import set as set_command
from osprey_connectors.errors import BuildProfileError


@pytest.mark.parametrize(
    ("pair", "current"),
    [
        (
            "config.modules.web_terminals.default_persona=operator",
            "config.modules.web_terminals.default_tier=operator",
        ),
        (
            "config.modules.web_terminals={default_persona: operator}",
            "config.modules.web_terminals.default_tier=operator",
        ),
        (
            "config.modules.web_terminals.reader_port=5020",
            "config.modules.web_terminals.history_port=5020",
        ),
        (
            "config.modules.web_terminals.reader_origin=https://h.example.org",
            "config.modules.web_terminals.history_origin=https://h.example.org",
        ),
        (
            "config.claude_code.servers.pv-directory.enabled=false",
            "config.claude_code.servers.channel-directory.enabled=false",
        ),
        ("config.pv_directory.backend=x", "config.channel_directory.backend=x"),
        (
            "config.pv_directory.display.ioc_health_suffixes=x",
            "config.channel_directory.display.server_health_suffixes=x",
        ),
        (
            "config.channel_directory.display.ioc_health_suffixes=x",
            "config.channel_directory.display.server_health_suffixes=x",
        ),
        ("config.services.live_standin.port=5099", "config.services.standin.port=5099"),
        ("config.web.expert_view=false", "config.web.terminal=false"),
        ("virtual_accelerator.live_standin=true", "virtual_accelerator.standin=true"),
    ],
    ids=[
        "default-tier",
        "nested",
        "history-port",
        "history-origin",
        "directory-server",
        "directory-section",
        "directory-section-suffixes",
        "directory-suffixes",
        "service",
        "terminal",
        "stand-in",
    ],
)
def test_a_renamed_key_names_the_pair_to_pass(pair: str, current: str) -> None:
    with pytest.raises(BuildProfileError) as refused:
        cli_edit_layer((pair,))

    message = str(refused.value)
    assert message.startswith("--set: ")
    assert message.endswith(f"is retired; pass `--set {current}` instead.")

    cli_edit_layer((current,))


@pytest.mark.parametrize(
    "pair",
    [
        "config.web.scaffold_gallery.write_enabled=true",
        "config.modules.web_terminals.personas.ops.image=x",
        "config.audit.tool_call.enabled=true",
        "config.claude_code.telemetry.enabled=true",
        "config.claude_code.transcripts.retention_days=5",
        "config.services.telemetry_gateway.port=4318",
        "config.services.telemetry_store.retention_days=5",
        "config.web.feedback.max_store_bytes=1000",
        "config.phoebus.host=127.0.0.1",
    ],
)
def test_a_key_nothing_replaced_is_told_to_drop_the_pair(pair: str) -> None:
    with pytest.raises(BuildProfileError, match=r"is retired; drop the pair\.$"):
        cli_edit_layer((pair,))


def test_the_neighbour_of_a_retired_key_passes() -> None:
    cli_edit_layer(("config.web.expert_viewer=x", "config.web.terminal=true"))


def test_osprey_set_refuses_the_pair_before_writing(tmp_path: Path) -> None:
    profile = tmp_path / "profile.yml"
    profile.write_text("name: x\n", encoding="utf-8")

    result = CliRunner().invoke(
        set_command, ["--repo", str(tmp_path), "config.web.expert_view=false"]
    )

    assert result.exit_code != 0
    assert "pass `--set config.web.terminal=false` instead" in " ".join(result.output.split())
    assert profile.read_text(encoding="utf-8") == "name: x\n"
