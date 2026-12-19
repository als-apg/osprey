"""The ``approval.tools.<tool>`` rows the root presets ship, against the registry.

Every row is a hand-written policy for one tool. The set is deliberately SMALLER
than the set of tools the approval hook governs — a curated starter subset under
a fail-closed ``approval.default_policy: always``, so a governed tool with no row
prompts every time rather than slipping through. The manifest states that
asymmetry outright and says not to "fix" one side to match the other, and
``scripts/check_config_keys.py``'s own governed-set checks already go red when a
newly gated tool appears.

What is NOT protected by any of that is the other direction: a row naming a tool
the preset's resolved servers do not gate. Such a row governs nothing, reads as
posture the deployment does not have, and nothing errors. That is what these
tests pin, along with the one other surface the same set has to appear on: the
manifest documents every shipped row, and a row it documents that no preset
ships names an approval-gated framework or bundled-application tool and is
marked unrendered, so the settings page can name that tool without the manifest
claiming a preset sets it.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import yaml

from osprey.registry.mcp import FRAMEWORK_SERVERS, rule_carries_approval
from tests._by_path import load_module

REPO_ROOT = Path(__file__).resolve().parents[2]
PRESET_DIR = REPO_ROOT / "src" / "osprey" / "profiles" / "presets"
MANIFEST_PATH = REPO_ROOT / "src" / "osprey" / "profiles" / "config_key_manifest.yml"
GUARD_PATH = REPO_ROOT / "scripts" / "check_config_keys.py"

#: The four documents an operator starts from. Tier presets extend
#: demo and carry deltas, not blocks of their own.
ROOT_PRESETS = ("demo", "hello-world")

_ROW_RE = re.compile(r"^\s*approval\.tools\.([a-z_]+):", re.MULTILINE)


def _load_guard():
    """Import ``scripts/check_config_keys.py`` by path, as its own suite does."""
    return load_module("check_config_keys", GUARD_PATH, register=True)


@pytest.fixture(scope="module")
def guard():
    module = _load_guard()
    return module.ConfigKeyGuard(REPO_ROOT, module.load_manifest(module.DEFAULT_MANIFEST))


@pytest.fixture(scope="module")
def manifest() -> dict:
    return yaml.safe_load(MANIFEST_PATH.read_text())


def _preset_rows(preset: str) -> set[str]:
    """The tool short names ``approval.tools.<name>`` names in *preset*."""
    return set(_ROW_RE.findall((PRESET_DIR / f"{preset}.yml").read_text()))


@pytest.mark.parametrize("preset", ROOT_PRESETS)
def test_no_row_names_a_tool_the_preset_does_not_gate(preset: str, guard) -> None:
    """A policy for an ungated tool is posture the deployment does not have."""
    governed = guard.governed_tools(preset)
    unexplained = _preset_rows(preset) - governed

    assert not unexplained, (
        f"{preset}: approval.tools names {sorted(unexplained)}, which its resolved "
        f"servers do not attach the approval hook to"
    )


def _framework_gated_tools() -> set[str]:
    """The short name of every tool a framework server attaches the approval hook to."""
    return {
        rule.matcher.rsplit("__", 1)[-1]
        for server in FRAMEWORK_SERVERS.values()
        for rule in server.hooks_pre
        if rule_carries_approval([{"command": entry.command} for entry in rule.hooks])
    }


def _bundled_app_gated_tools() -> set[str]:
    """The tools a bundled application's server attaches the approval hook to.

    Its ``tools.approval`` entries and its ``tools.confirm`` entries, the two
    lists ``registry.mcp`` turns into approval rules for an app's server.
    """
    tools: set[str] = set()
    for app_file in sorted((PRESET_DIR / "apps").glob("*/app.yml")):
        declared = (yaml.safe_load(app_file.read_text()) or {}).get("tools") or {}
        for kind in ("approval", "confirm"):
            tools.update(entry["tool"] for entry in declared.get(kind) or [])
    return tools


def test_the_manifest_documents_every_shipped_row_and_only_gated_extras(manifest) -> None:
    """Every shipped row is documented; an unshipped one is a gated tool no render writes."""
    rows = {
        key.removeprefix("approval.tools."): entry
        for key, entry in manifest["keys"].items()
        if key.startswith("approval.tools.")
    }
    shipped: set[str] = set()
    for preset in ROOT_PRESETS:
        shipped |= _preset_rows(preset)

    assert shipped <= set(rows), sorted(shipped - set(rows))
    unshipped = set(rows) - shipped
    gated = _framework_gated_tools() | _bundled_app_gated_tools()
    assert unshipped <= gated, sorted(unshipped - gated)
    rendered = sorted(tool for tool in unshipped if rows[tool].get("rendered", True))
    assert not rendered, f"rows no preset ships, not marked rendered: false: {rendered}"
