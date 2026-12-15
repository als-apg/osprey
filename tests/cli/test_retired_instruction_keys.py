"""``rules:``, ``claude_md_template:`` and ``exclude: {rules:}`` are retired keys.

OSPREY places its bundled instruction texts by what a login enables. A profile
that still spells one of the keys is refused with the fix, ``osprey init
--revalidate`` deletes them, and every bundled and tier preset places the texts
it placed while it still selected them.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from click.testing import CliRunner

from osprey.agent_runner.build_artifacts.catalog import instruction_pieces
from osprey.cli.build_persistence import read_pieces_record
from osprey.cli.build_profile_document import (
    RETIRED_EXCLUDE_RULES_REFUSAL,
    RETIRED_INSTRUCTION_KEYS,
)
from osprey.cli.build_profile_load import _KNOWN_PROFILE_KEYS, TIER_KIND_KEYS, load_profile
from osprey.cli.templates.claude_code import (
    _FRONTMATTER,
    always_on_pieces,
    held_back_rule_outputs,
)
from osprey_connectors.errors import BuildProfileError
from tests._builds import init_project, run_build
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
def test_a_profile_spelling_a_retired_key_is_refused_with_the_fix(
    tmp_path: Path, key: str, value: object
) -> None:
    (tmp_path / "facility").mkdir()
    profile = _write_yaml(tmp_path / "profile.yml", {"name": "p", key: value})

    with pytest.raises(BuildProfileError) as excinfo:
        load_profile(profile)

    message = str(excinfo.value)
    assert message == RETIRED_INSTRUCTION_KEYS[key]
    assert f"`{key}:` is a retired profile key" in message
    assert "Delete the" in message
    assert "osprey init --revalidate" in message


@pytest.mark.parametrize(
    ("key", "value"), [("rules", ["safety"]), ("claude_md_template", "CLAUDE.logbook.md.j2")]
)
def test_a_tier_spelling_a_retired_key_is_refused_with_the_fix(
    tmp_path: Path, key: str, value: object
) -> None:
    (tmp_path / "facility").mkdir()
    _write_yaml(tmp_path / "profile.yml", {"name": "root"})
    tier = _write_yaml(tmp_path / "tiers" / "alice.yml", {"name": "alice", key: value})

    with pytest.raises(BuildProfileError, match=rf"`{key}:` is a retired profile key"):
        load_profile(tier)


def test_an_empty_rules_list_is_refused_too(tmp_path: Path) -> None:
    (tmp_path / "facility").mkdir()
    profile = _write_yaml(tmp_path / "profile.yml", {"name": "p", "rules": []})

    with pytest.raises(BuildProfileError, match=r"`rules:` is a retired profile key"):
        load_profile(profile)


def test_exclude_rules_is_refused_with_the_fix(tmp_path: Path) -> None:
    (tmp_path / "facility").mkdir()
    _write_yaml(tmp_path / "base.yml", {"name": "base", "skills": []})
    profile = _write_yaml(
        tmp_path / "profile.yml",
        {"name": "p", "extends": "base.yml", "exclude": {"rules": ["workflows"]}},
    )

    with pytest.raises(BuildProfileError) as excinfo:
        load_profile(profile)

    assert str(excinfo.value) == RETIRED_EXCLUDE_RULES_REFUSAL
    assert "osprey init --revalidate" in RETIRED_EXCLUDE_RULES_REFUSAL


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


def test_rules_whose_condition_fails_are_held_back() -> None:
    held = held_back_rule_outputs({"enabled_servers": {"ariel"}, "enabled_agents": set()})
    assert ".claude/rules/control-system-safety.md" in held
    assert ".claude/rules/context-management.md" not in held
    assert ".claude/rules/artifacts.md" not in held
    assert ".claude/rules/safety.md" not in held
    assert ".claude/rules/workflows.md" not in held
    assert ".claude/rules/control-system-safety.md" not in held_back_rule_outputs(_CONTROL)


# ── Every preset places the texts it placed before ──────────────────────────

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
        "target-roster",
        "target-roster-machines",
        "measurements",
        "single-pass-models-pyat",
    }
    | _DIRECTORY
)

#: Per demo login: the rule pieces placed and the login's role piece among them.
#: The parts of the logbook login's role the demo's logbook login places: its
#: logbook serves the SQL tool and shows pictures, so the one part left out is
#: the picture search without the picture view.
_LOGBOOK_ROLE_PARTS = frozenset(
    f"logbook-assistant-{part}"
    for part in (
        "tools-sql",
        "tools-browse",
        "tools-attachment-view",
        "tools-showing",
        "tools-keep-picture",
        "tools-authoring",
        "tools-workspace",
        "pictures",
        "pictures-view",
        "pictures-content",
        "pictures-caption",
        "pictures-show",
        "pictures-keep",
        "search",
        "search-pictures-view",
        "search-sql",
        "search-browse",
        "deep-research",
        "output",
        "confinement",
        "confinement-sql",
        "confinement-tools",
    )
)

_DEMO_EXPECTED = {
    "root": (_CONTROL_RULES, "control-assistant"),
    "admin": (_CONTROL_RULES, "control-assistant"),
    "readonly": (_CONTROL_RULES, "control-assistant"),
    "readwrite": (_CONTROL_RULES, "control-assistant"),
    "logbook": (_BASE | _MAIN_HABITS | _STRUCTURE | _LOGBOOK_ROLE_PARTS, "logbook-assistant"),
    "channel-finder": (
        _BASE | _MAIN_HABITS | _DIRECTORY,
        "channel-finder-assistant",
    ),
    "knowledge": (_BASE | _ROSTER | _STRUCTURE, "knowledge-assistant"),
}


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


def _rules(render: Path) -> set[str]:
    """The rule pieces placed in *render*; each one's text is in its ``CLAUDE.md``."""
    placed = _placed_rules(render)
    claude_md = (render / "CLAUDE.md").read_text(encoding="utf-8")
    for name, row in placed.items():
        assert row["body"].strip() and row["body"].strip() in claude_md, (render, name)
    assert not (render / ".claude" / "rules").exists(), render
    return set(placed)


def _render_paths(repo: Path) -> dict[str, Path]:
    renders = rendered_config(repo).get("modules", {}).get("web_terminals", {}).get("renders")
    paths = {"root": repo / "build"}
    for login, spec in (renders or {}).items():
        paths[login] = repo / spec["project_path"]
    return paths


@pytest.fixture(scope="module")
def demo_repo(tmp_path_factory: pytest.TempPathFactory) -> Path:
    repo = init_project(tmp_path_factory.mktemp("retired-demo"), "demo", "demo-agent")
    built = run_build(repo)
    assert built.exit_code == 0, built.output
    return repo


def test_demo_and_its_logins_place_the_same_texts(demo_repo: Path) -> None:
    renders = _render_paths(demo_repo)
    assert set(renders) == set(_DEMO_EXPECTED)
    role_text: dict[str, str] = {}
    for login, render in renders.items():
        rules, role = _DEMO_EXPECTED[login]
        placed = _placed_rules(render)
        assert _rules(render) == rules | {role}, (login, _rules(render))
        # The login's role piece: the same text for every login of that
        # kind. The rule pieces after it follow each login's own settings
        # (its write tier), so CLAUDE.md as a whole may differ.
        text = placed[role]["body"]
        assert role_text.setdefault(role, text) == text, login
    # Four roles, four distinct texts: no login fell back to another's.
    assert len(set(role_text.values())) == 4


def test_the_facility_description_is_the_deployments_copy(demo_repo: Path) -> None:
    own = (demo_repo / "agent" / "rules" / "facility.md").read_text(encoding="utf-8")
    for login, render in _render_paths(demo_repo).items():
        row = _placed_rules(render)["facility"]
        assert row["target"] == "agent/rules/facility.md", login
        assert row["source"].strip() == _FRONTMATTER.sub("", own, count=1).strip(), login
        assert row["body"].strip() in (render / "CLAUDE.md").read_text(encoding="utf-8"), login


def test_hello_world_places_every_rule_its_servers_imply(tmp_path: Path) -> None:
    # No list selects a rule: placement is by condition alone, so hello-world
    # carries what its controls server implies, as every deployment with that
    # server does.
    repo = init_project(tmp_path, "hello-world", "hello")
    built = run_build(repo)
    assert built.exit_code == 0, built.output
    render = repo / "build"
    assert _rules(render) == _BASE | {
        "control-assistant",
        "workflows",
        "context-management",
        "control-system-safety",
        "target-roster",
    }
    assert (repo / "agent" / "rules" / "facility.md").is_file()


# ── `osprey build` refuses, `osprey init --revalidate` deletes ──────────────


def _old_layout(repo: Path) -> None:
    """Give an initialised demo repo the retired keys, as an earlier release wrote them."""
    profile = repo / "profile.yml"
    profile.write_text(
        profile.read_text(encoding="utf-8")
        + "\n# The facility rules.\nrules:\n  - safety  # Core safety rules\n"
        + "  - rules/facility\n\nclaude_md_template: CLAUDE.md.j2\n",
        encoding="utf-8",
    )
    tier = repo / "tiers" / "logbook.yml"
    tier.write_text(
        tier.read_text(encoding="utf-8")
        + "\n# The logbook brief.\nclaude_md_template: CLAUDE.logbook.md.j2\n\n"
        + "rules:\n  - safety\n  - workflows\n",
        encoding="utf-8",
    )


def test_build_refuses_a_profile_with_rules_naming_the_fix(tmp_path: Path) -> None:
    repo = init_project(tmp_path, "demo", "old-agent")
    _old_layout(repo)

    built = run_build(repo)

    assert built.exit_code != 0
    assert "`rules:` is a retired profile key" in built.output
    assert "osprey init --revalidate" in built.output


def test_revalidate_deletes_the_retired_keys_and_the_build_passes(tmp_path: Path) -> None:
    from osprey.cli.init_cmd import init

    repo = init_project(tmp_path, "demo", "old-agent")
    _old_layout(repo)

    result = CliRunner().invoke(init, [str(repo), "--revalidate"], catch_exceptions=False)
    assert result.exit_code == 0, result.output

    for rel in ("profile.yml", "tiers/logbook.yml"):
        document = yaml.safe_load((repo / rel).read_text(encoding="utf-8"))
        assert not [key for key in RETIRED if key in document], rel
    profile_text = (repo / "profile.yml").read_text(encoding="utf-8")
    assert "# The facility rules." not in profile_text
    built = run_build(repo)
    assert built.exit_code == 0, built.output
    assert _rules(repo / "build") == _CONTROL_RULES | {"control-assistant"}


def test_revalidate_deletes_exclude_rules() -> None:
    from osprey.cli.init_revalidate import _drop_retired_instruction_keys, _load_text

    document = _load_text(
        "name: p\nexclude:\n  rules:\n    - workflows\nskills: []\n", "profile.yml"
    )
    assert _drop_retired_instruction_keys(document) == ["exclude.rules"]
    assert "exclude" not in document

    kept = _load_text("exclude:\n  rules: [a]\n  skills: [b]\n", "profile.yml")
    _drop_retired_instruction_keys(kept)
    assert dict(kept["exclude"]) == {"skills": ["b"]}


def test_a_rules_path_entry_keeps_revalidate_from_naming_own_skills(tmp_path: Path) -> None:
    # A `rules/facility` path entry puts the profile under the by-name rule, so
    # an own skill it leaves unnamed stays unnamed: deleting the retired key
    # must not widen which logins carry it.
    from osprey.cli.init_cmd import init

    repo = init_project(tmp_path, "demo", "old-agent")
    skill = repo / "agent" / "skills" / "beam-check" / "SKILL.md"
    skill.parent.mkdir(parents=True, exist_ok=True)
    skill.write_text("---\nname: beam-check\ndescription: Check the beam.\n---\n", "utf-8")
    profile = repo / "profile.yml"
    profile.write_text(
        profile.read_text(encoding="utf-8") + "\nrules:\n  - safety\n  - rules/facility\n",
        encoding="utf-8",
    )
    files = [
        "profile.yml",
        *(p.relative_to(repo).as_posix() for p in (repo / "tiers").glob("*.yml")),
    ]
    skills_before = {
        rel: (yaml.safe_load((repo / rel).read_text(encoding="utf-8")) or {}).get("skills")
        for rel in files
    }

    result = CliRunner().invoke(init, [str(repo), "--revalidate"], catch_exceptions=False)
    assert result.exit_code == 0, result.output

    for rel, before in skills_before.items():
        document = yaml.safe_load((repo / rel).read_text(encoding="utf-8")) or {}
        assert "rules" not in document, rel
        assert document.get("skills") == before, rel


def test_only_a_rules_list_counts_as_a_selection() -> None:
    from osprey.cli.init_revalidate import _retired_rule_entries

    documents = [{"rules": "facility"}, {"rules": ["safety", "rules/facility"]}, None]
    assert _retired_rule_entries(documents) == ["safety", "rules/facility"]
