"""Nothing shipped spells a per-tool policy for a tool the write switch governs.

The slider on the control-target chip decides for a governed tool, so an
``approval.tools.<tool>`` line for one would state a second answer nobody reads.
The files are loaded as YAML rather than grepped: a comment may name the tool,
and only a key is a policy. The preset's dotted spelling and a render's nested
one are the same key here.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import yaml

from osprey import cli as osprey_cli
from osprey.cli.build_profile_resolve import resolve_build_profile
from osprey.registry.mcp import governed_write_tools, resolve_servers

REPO_ROOT = Path(__file__).resolve().parents[2]
PRESETS_DIR = Path(osprey_cli.__file__).resolve().parents[1] / "profiles" / "presets"
FIXTURES_DIR = REPO_ROOT / "tests" / "fixtures" / "explicit_config"
EXEMPLAR_DIR = REPO_ROOT / "tests" / "deployment" / "goldens" / "exemplar-profile"

#: The two lines the bundled presets carried until the slider took them over.
RETIRED_POLICIES = frozenset({"channel_write", "execute"})

_POLICY_KEY = re.compile(r"(?:^|\.)approval\.tools\.([^.]+)$")


def _dotted_keys(node: Any, prefix: str = "") -> Iterator[str]:
    """Every key of *node*, dotted from the root, whichever spelling the file uses."""
    if isinstance(node, dict):
        for key, value in node.items():
            path = f"{prefix}.{key}" if prefix else str(key)
            yield path
            yield from _dotted_keys(value, path)
    elif isinstance(node, list):
        for item in node:
            yield from _dotted_keys(item, prefix)


def _policies(path: Path) -> set[str]:
    """The tools *path* states an ``approval.tools`` policy for."""
    document = yaml.safe_load(path.read_text(encoding="utf-8"))
    matches = (_POLICY_KEY.search(key) for key in _dotted_keys(document))
    return {match.group(1) for match in matches if match}


def _spelled(root: Path, tools: frozenset[str]) -> dict[str, list[str]]:
    """Each YAML file under *root* stating a policy for one of *tools*, with the tools."""
    found: dict[str, list[str]] = {}
    for path in sorted(root.rglob("*.yml")):
        hits = sorted(_policies(path) & tools)
        if hits:
            found[str(path.relative_to(root))] = hits
    return found


def _preset_servers(preset: str) -> dict[str, Any]:
    """The preset's ``claude_code.servers`` overrides, with every opt-in server on."""
    profile, _ = resolve_build_profile(None, preset=preset)
    servers: dict[str, Any] = {}
    prefix = "claude_code.servers."
    for key, value in profile.config.items():
        if key.startswith(prefix):
            name, _, leaf = key[len(prefix) :].partition(".")
            servers.setdefault(name, {})[leaf] = value
    for name in ("bluesky", "phoebus", "ariel"):
        servers[name] = {"enabled": True}
    return servers


@pytest.fixture(scope="module")
def governed() -> frozenset[str]:
    """The bare names of the tools the switch decides for, from the one producer."""
    tools: set[str] = set()
    for preset in ("hello-world", "demo"):
        servers = resolve_servers(
            {"servers": _preset_servers(preset)},
            {"event_dispatcher_wired": True, "phoebus_agent_access": "read_write"},
        )
        tools.update(tool.rsplit("__", 1)[-1] for tool in governed_write_tools(servers))
    return frozenset(tools)


def test_the_scan_sees_both_spellings_and_the_set_is_not_vacuous(
    tmp_path: Path, governed: frozenset[str]
) -> None:
    assert RETIRED_POLICIES <= governed

    dotted = tmp_path / "dotted.yml"
    dotted.write_text("config:\n  approval.tools.channel_write: always\n", encoding="utf-8")
    nested = tmp_path / "nested.yml"
    nested.write_text("approval:\n  tools:\n    execute: selective\n", encoding="utf-8")

    assert _spelled(tmp_path, governed) == {
        "dotted.yml": ["channel_write"],
        "nested.yml": ["execute"],
    }


def test_the_scan_ignores_a_policy_in_a_comment(tmp_path: Path, governed: frozenset[str]) -> None:
    quiet = tmp_path / "quiet.yml"
    quiet.write_text(
        "config:\n  # approval.tools.channel_write: always\n  approval.enabled: true\n",
        encoding="utf-8",
    )
    assert _spelled(tmp_path, governed) == {}


def test_a_non_governed_policy_survives_the_retirement() -> None:
    """The scan's other half: the presets still state policies, just not these."""
    policies = _policies(PRESETS_DIR / "demo.yml")
    assert {"channel_read", "archiver_read", "setup_patch"} <= policies


def test_no_shipped_preset_tier_or_app_states_a_governed_policy(
    governed: frozenset[str],
) -> None:
    assert sorted(PRESETS_DIR.rglob("*.yml"))
    assert _spelled(PRESETS_DIR, governed) == {}


def test_the_exemplar_deployment_states_no_governed_policy(governed: frozenset[str]) -> None:
    assert _spelled(EXEMPLAR_DIR, governed) == {}


def test_no_explicit_config_fixture_states_a_governed_policy(governed: frozenset[str]) -> None:
    assert _spelled(FIXTURES_DIR, governed) == {}
