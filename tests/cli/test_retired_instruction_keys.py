"""OSPREY places its bundled instruction texts by what a login enables.

No profile key selects, swaps or subtracts them: ``rules:`` and
``claude_md_template:`` are unknown keys, and ``exclude: {rules:}`` is refused,
because a deployment's own rule file is taken out by deleting it.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from osprey.agent_runner.build_artifacts.catalog import instruction_pieces
from osprey.cli.build_persistence import read_pieces_record
from osprey.cli.build_profile_load import _KNOWN_PROFILE_KEYS, TIER_KIND_KEYS, load_profile
from osprey.cli.templates.claude_code import _FRONTMATTER, always_on_pieces
from osprey_connectors.errors import BuildProfileError
from tests._builds import BuiltProject
from tests.cli._lifecycle_build import rendered_config

PRESETS = Path(__file__).resolve().parents[2] / "src" / "osprey" / "profiles" / "presets"
RETIRED = ("rules", "claude_md_template")


def _write_yaml(path: Path, data: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path


# ── Refused with the fix ────────────────────────────────────────────────────


@pytest.mark.parametrize("key", RETIRED)
def test_retired_keys_are_no_known_keys(key: str) -> None:
    assert key not in _KNOWN_PROFILE_KEYS
    assert key not in TIER_KIND_KEYS


@pytest.mark.parametrize(
    ("key", "value"), [("rules", ["safety"]), ("claude_md_template", "CLAUDE.md.j2")]
)
def test_a_profile_spelling_the_key_is_refused_as_unknown(
    tmp_path: Path, key: str, value: object
) -> None:
    (tmp_path / "facility").mkdir()
    profile = _write_yaml(tmp_path / "profile.yml", {"name": "p", key: value})

    with pytest.raises(BuildProfileError, match=rf"Unknown profile key.*'{key}'"):
        load_profile(profile)


@pytest.mark.parametrize(
    ("key", "value"), [("rules", ["safety"]), ("claude_md_template", "CLAUDE.logbook.md.j2")]
)
def test_a_tier_spelling_the_key_is_refused_as_unknown(
    tmp_path: Path, key: str, value: object
) -> None:
    (tmp_path / "facility").mkdir()
    _write_yaml(tmp_path / "profile.yml", {"name": "root"})
    tier = _write_yaml(tmp_path / "tiers" / "alice.yml", {"name": "alice", key: value})

    with pytest.raises(BuildProfileError, match=rf"Unknown tier key.*'{key}'"):
        load_profile(tier)


def test_an_empty_rules_list_is_refused_too(tmp_path: Path) -> None:
    (tmp_path / "facility").mkdir()
    profile = _write_yaml(tmp_path / "profile.yml", {"name": "p", "rules": []})

    with pytest.raises(BuildProfileError, match=r"Unknown profile key.*'rules'"):
        load_profile(profile)


@pytest.mark.parametrize("extends", [{"extends": "base.yml"}, {}], ids=["extends", "alone"])
def test_exclude_rules_is_refused_with_the_fix(tmp_path: Path, extends: dict) -> None:
    (tmp_path / "facility").mkdir()
    _write_yaml(tmp_path / "base.yml", {"name": "base", "skills": []})
    profile = _write_yaml(
        tmp_path / "profile.yml", {"name": "p", **extends, "exclude": {"rules": ["workflows"]}}
    )

    with pytest.raises(BuildProfileError) as excinfo:
        load_profile(profile)

    assert "a file in `agent/rules/` is taken out by deleting it" in str(excinfo.value)
    assert "Delete the `rules:` entry under `exclude:`" in str(excinfo.value)


# ── The presets spell none of them ──────────────────────────────────────────


@pytest.mark.parametrize(
    "preset",
    sorted(p.relative_to(PRESETS).as_posix() for p in PRESETS.glob("*.yml"))
    + sorted(p.relative_to(PRESETS).as_posix() for p in (PRESETS / "tiers").glob("*.yml")),
)
def test_no_bundled_preset_spells_a_retired_key(preset: str) -> None:
    document = yaml.safe_load((PRESETS / preset).read_text(encoding="utf-8")) or {}
    spelled = [key for key in RETIRED if key in document]
    assert not spelled, f"{preset} spells {spelled}"
    assert "rules" not in (document.get("exclude") or {}), preset


# ── Placement by condition ──────────────────────────────────────────────────

_CONTROL = {
    "enabled_servers": {"controls", "python", "ariel", "osprey_facility_knowledge"},
    "enabled_agents": {"channel-finder", "data-visualizer"},
    "control_system_transport": "ca",
    "system_timezone": "UTC",
}


@pytest.mark.parametrize(
    ("ctx", "role"),
    [
        (_CONTROL, "control-assistant"),
        ({"enabled_servers": {"ariel", "graph"}, "enabled_agents": set()}, "logbook-assistant"),
        (
            {"enabled_servers": {"osprey_facility_knowledge"}, "enabled_agents": set()},
            "knowledge-assistant",
        ),
        (
            {"enabled_servers": {"channel-finder"}, "enabled_agents": {"channel-finder"}},
            "channel-finder-assistant",
        ),
    ],
)
def test_the_claude_md_role_follows_what_the_login_enables(ctx: dict, role: str) -> None:
    roles = [p.name for p in always_on_pieces(ctx) if p.name.endswith("-assistant")]
    assert roles == [role]


# ── The rule pieces a control login places ───────────────────────────────

_BASE = {
    "identity",
    "safety",
    "error-handling",
    "error-diagnosis",
    "timezone",
    "artifacts",
    "facility",
    "facility-tools",
    "facility-tools-as-built",
}
#: The part of the facility-knowledge pointer a login with the graph helper also reads.
_STRUCTURE = {"facility-tools-structure"}
_ROSTER = {"helper-roster", "helper-roster-list"}
_MAIN_HABITS = {"workflows", "context-management"} | _ROSTER
#: The channel-directory rule: its head and the parts the demo's servers select.
_DIRECTORY = {
    "control-system-directory",
    "control-system-directory-curated-finder",
    "control-system-directory-names",
    "control-system-directory-fleet",
    "control-system-directory-open",
}
_CONTROL_RULES = (
    _BASE
    | _MAIN_HABITS
    | _STRUCTURE
    | {
        "control-system-safety",
        "control-system-safety-connections",
        "control-system-safety-write-switch",
        "target-roster",
        "target-roster-machines",
        "measurements",
        "single-pass-models-pyat",
    }
    | _DIRECTORY
)


# ── The deployment's facility description is the one placed ─────────────

#: The bundled rule pieces: the texts the retired keys used to select.
_RULE_PIECES = {p.name for p in instruction_pieces().all() if p.source.startswith("claude/rules/")}


def _placed_rules(render: Path) -> dict[str, dict]:
    """The rule pieces the render's ``CLAUDE.md`` composes, by name, from its pieces record.

    A generated piece that renders blank for the login drops out of ``CLAUDE.md``.
    """
    record = read_pieces_record(render)
    assert record is not None, render
    return {
        row["name"]: row
        for row in record["pieces"]
        if row["name"] in _RULE_PIECES
        and row["present"]
        and any(r["read"] == "always" and r["home"] == "claude-md" for r in row["readers"])
        and row["body"].strip()
    }


def _render_paths(repo: Path) -> dict[str, Path]:
    renders = rendered_config(repo).get("modules", {}).get("web_terminals", {}).get("renders")
    paths = {"root": repo / "build"}
    for login, spec in (renders or {}).items():
        paths[login] = repo / spec["project_path"]
    return paths


def test_the_facility_description_is_the_deployments_copy(built_demo: BuiltProject) -> None:
    own = (built_demo.repo / "agent" / "rules" / "facility.md").read_text(encoding="utf-8")
    for login, render in _render_paths(built_demo.repo).items():
        row = _placed_rules(render)["facility"]
        assert row["target"] == "agent/rules/facility.md", login
        assert row["source"].strip() == _FRONTMATTER.sub("", own, count=1).strip(), login
        assert row["body"].strip() in (render / "CLAUDE.md").read_text(encoding="utf-8"), login


def _rules(render: Path) -> set[str]:
    """The rule pieces placed in *render*; each one's text is in its ``CLAUDE.md``."""
    placed = _placed_rules(render)
    claude_md = (render / "CLAUDE.md").read_text(encoding="utf-8")
    for name, row in placed.items():
        assert row["body"].strip() and row["body"].strip() in claude_md, (render, name)
    assert not (render / ".claude" / "rules").exists(), render
    return set(placed)


def test_a_login_with_no_retired_key_still_gets_every_control_rule(
    built_demo: BuiltProject,
) -> None:
    assert _rules(built_demo.build_dir) == _CONTROL_RULES | {"control-assistant"}
