"""A deployment's own list-selected artifacts render only where a list names them.

A ``skills/<name>/``, ``agents/<name>.md`` or ``output-styles/<name>.md``
beside ``profile.yml`` is selected the way a library artifact is: by name, in
the render's resolved list (``skills:``, ``agents:``, ``output_styles:``), spelled with its directory (``skills/house-diag``,
``output-styles/house-terse``) so it can never be mistaken for a library name.
``profile.yml``'s lists select for the deployment's own render and are the base
every tier adds to; an app's lists are its whole selection. A file no list names
reaches no render, and the build says so.

A ``hooks/<file>`` is listed only when it replaces an OSPREY hook. Any other
facility hook is wired by its ``claude_code.hooks`` declaration alone, and its
file is copied wherever that declaration is in force. Guards are a floor: every
``PreToolUse`` hook in force on the deployment's render, OSPREY's or the
facility's, reaches every tier and app render.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml
from click.testing import CliRunner, Result

from osprey.cli.build_cmd import build
from osprey.cli.build_persistence import read_pieces_record
from osprey.cli.build_profile_load import load_profile_document
from osprey.cli.init_revalidate import _carry_host_hooks_text
from osprey.cli.profile_conventions import (
    convention_selection_errors,
    convention_selections,
    split_convention_selection,
)
from osprey_connectors.errors import BuildProfileError
from tests._builds import BuiltProject, Restorable, init_project
from tests.fixtures.lifecycle_repo import build_exemplar_repo, preserved_environ

PROJECT = "als-exemplar"
RENDERS = (None, "readonly", "readwrite", "admin", "logbook", "knowledge", "channel-finder")

_SKILL = "---\nname: {name}\ndescription: A facility skill for the test.\n---\n\n# {name}\n"
_AGENT = (
    "---\nname: {name}\ndescription: A facility agent for the test.\n"
    "tools: Read\n---\n\nYou are {name}.\n"
)
_HOOK = "#!/usr/bin/env python3\nimport sys\n\nsys.exit(0)\n"
HOUSE_SAFETY = "# Safety\n\nHOUSE SAFETY: the deployment's own words.\n"


def _own_logins(repo: Path) -> list[Path]:
    """The repo's ``lists: own`` login files, which select their artifacts by name."""
    return [
        path
        for path in sorted((repo / "tiers").glob("*.yml"))
        if (yaml.safe_load(path.read_text(encoding="utf-8")) or {}).get("lists") == "own"
    ]


def _insert_after(path: Path, anchor: str, line: str) -> None:
    text = path.read_text(encoding="utf-8")
    assert anchor in text, f"{anchor!r} not in {path.name}"
    path.write_text(text.replace(anchor, f"{anchor}\n{line}", 1), encoding="utf-8")


def _insert_before_config(path: Path, block: str, config_lines: str = "") -> None:
    text = path.read_text(encoding="utf-8")
    assert "\nconfig:\n" in text, f"no config: block in {path.name}"
    path.write_text(
        text.replace("\nconfig:\n", f"\n{block}config:\n{config_lines}", 1), encoding="utf-8"
    )


def _write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def write_house_artifacts(repo: Path) -> None:
    """One facility artifact of every list-selected kind, plus a second skill."""
    for name in ("house-report", "house-diag"):
        _write(repo / "agent" / "skills" / name / "SKILL.md", _SKILL.format(name=name))
    _write(repo / "agent" / "agents" / "house-search.md", _AGENT.format(name="house-search"))
    _write(repo / "agent" / "rules" / "house-rule.md", "# House rule\n\nBe careful.\n")
    _write(
        repo / "agent" / "output-styles" / "house-terse.md",
        "---\nname: house-terse\n---\n\nTerse.\n",
    )
    _write(repo / "agent" / "hooks" / "house_guard.py", _HOOK).chmod(0o755)


def _named_repo(dest: Path) -> Path:
    """The exemplar plus facility artifacts of every kind, each named by some lists only.

    - ``skills/house-report``: named by profile.yml, so the deployment and every
      tier carry it; no app names it.
    - ``output-styles/house-terse``: named by profile.yml.
    - ``skills/house-diag``: named by the admin tier and the logbook login.
    - ``agents/house-search``: named by the logbook login alone.
    - ``rules/house-rule``: a rule, which no list selects, so every render.
    - ``hooks/house_guard.py``: wired by the admin tier alone, by declaration.
    - ``skills/house-unlisted``: named by nothing.
    - ``hooks/osprey_writes_check.py``: OSPREY's kill switch, marked, which
      profile.yml names by path in place of the library's.
    """
    repo = build_exemplar_repo(dest)
    write_house_artifacts(repo)
    _write(
        repo / "agent" / "skills" / "house-unlisted" / "SKILL.md",
        _SKILL.format(name="house-unlisted"),
    )

    _insert_after(repo / "profile.yml", "skills:", "  - skills/house-report")
    _insert_after(repo / "profile.yml", "output_styles:", "  - output-styles/house-terse")
    admin = repo / "tiers" / "admin.yml"
    _insert_after(admin, "skills:", "  - skills/house-diag")
    _insert_before_config(
        admin, "", "  claude_code.hooks.PreToolUse:\n    - hooks/house_guard.py\n"
    )
    logbook = repo / "tiers" / "logbook.yml"
    _insert_after(logbook, "skills:", "  - skills/house-diag")
    _insert_after(logbook, "agents:", "  - agents/house-search")
    # The deployment's own safety rule replaces OSPREY's in every render.
    _write(repo / "agent" / "rules" / "safety.md", HOUSE_SAFETY)
    _ship_writes_check(repo)
    _swap_entry(repo / "profile.yml", "writes-check", f"hooks/{_WRITES_CHECK_FILE}")
    return repo


def _swap_entry(path: Path, old: str, new: str) -> None:
    """Rename one list entry, keeping its line comment."""
    text = path.read_text(encoding="utf-8")
    assert text.count(f"\n  - {old} ") == 1, f"{old!r} not listed once in {path.name}"
    path.write_text(text.replace(f"\n  - {old} ", f"\n  - {new} ", 1), encoding="utf-8")


def run_build(repo: Path, cwd: Path) -> Result:
    """``osprey build --skip-deps --skip-lifecycle`` on *repo*, from *cwd*."""
    with pytest.MonkeyPatch.context() as patch, preserved_environ():
        patch.chdir(cwd)
        return CliRunner().invoke(build, ["--repo", str(repo), "--skip-deps", "--skip-lifecycle"])


@pytest.fixture(scope="module")
def built(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Result]:
    outside = tmp_path_factory.mktemp("by-name")
    repo = _named_repo(outside / PROJECT)
    result = run_build(repo, outside)
    assert result.exit_code == 0, result.output
    return repo, result


def render_dir(repo: Path, name: str | None) -> Path:
    """The deployment's render (``None``) or the named tier or app render."""
    return repo / "build" if name is None else repo / "build" / f"{PROJECT}-{name}"


def composed_piece(render: Path, name: str) -> str | None:
    """The text instruction piece *name* has in *render*'s ``CLAUDE.md``; ``None`` when absent.

    Read from the render's pieces record; a placed piece's text is asserted to
    be in ``CLAUDE.md``, and no rule lands as a file of its own.
    """
    assert not (render / ".claude" / "rules").exists(), render
    record = read_pieces_record(render)
    assert record is not None, render
    rows = [r for r in record["pieces"] if r["name"] == name and r["present"]]
    if not rows:
        return None
    body = rows[0]["body"]
    assert body.strip() in (render / "CLAUDE.md").read_text(encoding="utf-8"), (render, name)
    return body


def house_artifacts(render: Path) -> set[str]:
    """Every facility (``house``) artifact in a render, spelled the way a list names it.

    A rule is an instruction piece: it counts where the render's ``CLAUDE.md``
    composes it.
    """
    claude = render / ".claude"
    # A render that selects nothing of a kind has no directory for it.
    found = {f"skills/{p.name}" for p in (claude / "skills").glob("house-*")}
    for directory in ("agents", "output-styles"):
        found |= {f"{directory}/{p.stem}" for p in (claude / directory).glob("house-*.md")}
    record = read_pieces_record(render) or {}
    found |= {
        f"rules/{row['name']}"
        for row in record.get("pieces", ())
        if row["name"].startswith("house-") and composed_piece(render, row["name"]) is not None
    }
    found |= {f"hooks/{p.name}" for p in (claude / "hooks").glob("house_*")}
    return found


def wired_house_hooks(render: Path) -> bool:
    """Whether the render's ``settings.json`` wires the facility hook."""
    settings = json.loads((render / ".claude" / "settings.json").read_text(encoding="utf-8"))
    return "house_guard.py" in json.dumps(settings.get("hooks", {}))


_REPORT, _TERSE, _RULE = "skills/house-report", "output-styles/house-terse", "rules/house-rule"


@pytest.mark.parametrize(
    ("render", "expected"),
    [
        (None, {_REPORT, _TERSE, _RULE}),
        ("readonly", {_REPORT, _TERSE, _RULE}),
        ("readwrite", {_REPORT, _TERSE, _RULE}),
        ("admin", {_REPORT, _TERSE, _RULE, "skills/house-diag", "hooks/house_guard.py"}),
        ("logbook", {_RULE, "skills/house-diag", "agents/house-search"}),
        ("knowledge", {_RULE}),
        ("channel-finder", {_RULE}),
    ],
)
def test_each_render_carries_exactly_the_facility_artifacts_its_lists_name(
    built: tuple[Path, Result], render: str | None, expected: set[str]
) -> None:
    root = render_dir(built[0], render)
    assert house_artifacts(root) == expected
    # The deployment's safety rule replaces the library's in every render.
    rule = composed_piece(root, "safety")
    assert rule is not None and "HOUSE SAFETY" in rule


@pytest.mark.parametrize("render", RENDERS)
def test_a_facility_hook_is_copied_and_wired_only_where_a_tier_declares_it(
    built: tuple[Path, Result], render: str | None
) -> None:
    root = render_dir(built[0], render)
    assert wired_house_hooks(root) is (render == "admin")
    assert (root / ".claude" / "hooks" / "house_guard.py").is_file() is (render == "admin")


def test_only_the_named_artifacts_register_as_user_owned(built: tuple[Path, Result]) -> None:
    config = yaml.safe_load((render_dir(built[0], "logbook") / "config.yml").read_text("utf-8"))
    owned = set(config["scaffold"]["user_owned"])
    assert {"skills/house-diag", "agents/house-search"} <= owned
    assert not {o for o in owned if "house-report" in o or "house-unlisted" in o}


def test_an_artifact_no_list_names_is_reported_once(built: tuple[Path, Result]) -> None:
    output = built[1].output
    assert output.count("skills/house-unlisted") == 1
    assert "house-report" not in output


# ── the spelling ─────────────────────────────────────────────────────────────


def test_one_list_splits_into_library_names_and_own_selections() -> None:
    assert split_convention_selection("skills", ["diagnose", "skills/beam-check"]) == (
        ["diagnose"],
        ["skills/beam-check"],
    )
    # The directory spelling, not the field's: output-styles/, hyphenated.
    assert split_convention_selection("output_styles", ["output-styles/terse", "terse"]) == (
        ["terse"],
        ["output-styles/terse"],
    )
    assert split_convention_selection("web_panels", ["a/b"]) == (["a/b"], [])


def test_a_bare_name_selects_the_library_artifact_only() -> None:
    assert convention_selections({"rules": ["facility"], "hooks": ["writes-check"]}) == frozenset()


def test_a_replacing_path_selects_its_library_artifact_for_library_readers() -> None:
    from osprey.cli.profile_conventions import library_selection

    assert library_selection("hooks", ["approval", "hooks/osprey_writes_check.py"]) == [
        "approval",
        "writes-check",
    ]
    assert library_selection("skills", ["skills/house-diag"]) == []


def test_a_list_naming_a_library_artifact_and_its_shadow_is_refused(tmp_path: Path) -> None:
    _write(tmp_path / "agent" / "hooks" / "osprey_writes_check.py", "x")
    errors = convention_selection_errors(
        tmp_path, {"hooks": ["writes-check", "hooks/osprey_writes_check.py"]}
    )
    assert errors == [
        "hooks: 'writes-check' and 'hooks/osprey_writes_check.py' both render "
        ".claude/hooks/osprey_writes_check.py. Keep one: 'writes-check' for OSPREY's, "
        "'hooks/osprey_writes_check.py' for the deployment's own.",
    ]


def test_a_prefixed_entry_must_name_an_artifact_beside_the_profile(tmp_path: Path) -> None:
    _write(tmp_path / "agent" / "skills" / "here" / "SKILL.md", "x")
    _write(tmp_path / "agent" / "hooks" / "osprey_limits.py", "x")
    errors = convention_selection_errors(
        tmp_path,
        {
            "skills": ["skills/here", "skills/gone", "agents/elsewhere"],
            "hooks": ["hooks/osprey_limits.py", "hooks/guard"],
            "output_styles": ["output-styles/missing"],
        },
    )
    assert sorted(errors) == sorted(
        [
            "hooks: 'hooks/guard' — there is no agent/hooks/guard beside the profile.",
            "skills: 'skills/gone' — there is no agent/skills/gone/ beside the profile.",
            "skills: 'agents/elsewhere' names a agents/ artifact. List it under agents: instead.",
            "output_styles: 'output-styles/missing' — there is no "
            "agent/output-styles/missing.md beside the profile.",
        ]
    )


def test_a_listed_facility_hook_that_replaces_no_osprey_hook_is_refused(tmp_path: Path) -> None:
    _write(tmp_path / "agent" / "hooks" / "house.py", _HOOK)
    errors = convention_selection_errors(tmp_path, {"hooks": ["hooks/house.py"]})
    assert errors == [
        "hooks: hooks/house.py replaces no OSPREY hook; wire it with a claude_code.hooks "
        "declaration instead (it is copied wherever that declaration applies)"
    ]


def _rule_required_skills() -> dict[str, str]:
    """Each library skill an always-read rule requires, to the first rule requiring it."""
    from osprey.agent_runner.build_artifacts import BuildArtifactCatalog

    required: dict[str, str] = {}
    for row in BuildArtifactCatalog.default().all_artifacts():
        if row.canonical_name.startswith("rules/"):
            for name in row.requires:
                if name.startswith("skills/"):
                    required.setdefault(
                        name.removeprefix("skills/"), row.canonical_name.removeprefix("rules/")
                    )
    return required


def test_the_rule_required_skills_are_found() -> None:
    required = _rule_required_skills()
    assert required["diagnose"] == "error-diagnosis"
    assert required["control-system-connections"] == "control-system-safety"


@pytest.mark.parametrize("skill", sorted(_rule_required_skills()))
def test_a_deployment_skill_replacing_one_a_rule_requires_is_refused(
    tmp_path: Path, skill: str
) -> None:
    _write(tmp_path / "agent" / "skills" / skill / "SKILL.md", _SKILL.format(name=skill))
    errors = convention_selection_errors(tmp_path, {"skills": [f"skills/{skill}"]})
    rule = _rule_required_skills()[skill]
    assert errors == [
        f"skills: 'skills/{skill}' (agent/skills/{skill}/) replaces OSPREY's {skill!r} "
        f"skill, which ships with its {rule!r} instructions. Rename the directory and its entry, "
        f"e.g. agent/skills/<facility>-{skill}/ listed as 'skills/<facility>-{skill}'."
    ]


def test_a_deployment_skill_replacing_one_no_rule_requires_is_allowed(tmp_path: Path) -> None:
    assert "session-report" not in _rule_required_skills()
    _write(tmp_path / "agent" / "skills" / "session-report" / "SKILL.md", "x")
    assert convention_selection_errors(tmp_path, {"skills": ["skills/session-report"]}) == []


def test_build_and_validate_refuse_replacing_the_diagnose_skill(tmp_path: Path) -> None:
    from osprey.cli.validate_cmd import validate

    repo = build_exemplar_repo(tmp_path / PROJECT)
    _write(repo / "agent" / "skills" / "diagnose" / "SKILL.md", _SKILL.format(name="diagnose"))
    _swap_entry(repo / "profile.yml", "diagnose", "skills/diagnose")

    validated = CliRunner().invoke(validate, ["--repo", str(repo)])
    built = run_build(repo, tmp_path)

    for result in (validated, built):
        assert result.exit_code != 0, result.output
    assert "replaces OSPREY's 'diagnose' skill" in validated.output
    assert "ships with its 'error-diagnosis' instructions" in validated.output


def test_loading_a_profile_refuses_a_prefixed_entry_naming_nothing(tmp_path: Path) -> None:
    repo = build_exemplar_repo(tmp_path / PROJECT)
    _insert_after(repo / "profile.yml", "skills:", "  - skills/nowhere")
    with pytest.raises(
        BuildProfileError, match="there is no agent/skills/nowhere/ beside the profile"
    ):
        load_profile_document(repo / "profile.yml")


def test_a_qualified_exclusion_drops_the_selection_too(tmp_path: Path) -> None:
    repo = build_exemplar_repo(tmp_path / PROJECT)
    _write(
        repo / "agent" / "skills" / "house-report" / "SKILL.md", _SKILL.format(name="house-report")
    )
    _insert_after(repo / "profile.yml", "skills:", "  - skills/house-report")
    child = _write(
        tmp_path / "child" / "profile.yml",
        f"extends: {repo / 'profile.yml'}\nexclude:\n  skills: [skills/house-report]\n",
    )
    from osprey.cli.build_profile_merge import resolve_profile_document

    raw = yaml.safe_load(child.read_text(encoding="utf-8"))
    skills = resolve_profile_document(raw, child, warn=False).raw["skills"]
    assert "skills/house-report" not in skills
    assert "diagnose" in skills


# ── the migration ────────────────────────────────────────────────────────────

#: What an existing deployment's renders all carried before the by-name rule:
#: every facility artifact, in every render.
_EVERYTHING = {
    "skills/house-report",
    "skills/house-diag",
    "agents/house-search",
    "rules/house-rule",
    "output-styles/house-terse",
    "hooks/house_guard.py",
}


def spell_before_by_name(repo: Path) -> Path:
    """*repo*'s lists as ``osprey init`` wrote them before the by-name rule.

    The retired ``rules:`` list selects the facility description by its bare
    name, so no list names an artifact by its path.
    """
    _insert_before_config(repo / "profile.yml", "rules:\n  - safety\n  - facility\n")
    return repo


def _revalidate(repo: Path) -> Result:
    from osprey.cli.init_cmd import init

    with preserved_environ():
        return CliRunner().invoke(init, [str(repo), "--revalidate"], catch_exceptions=False)


@pytest.fixture(scope="module")
def migrated(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, dict[str, str]]:
    """A deployment that ships one artifact of every kind and names none, revalidated once.

    Two hooks are wired in profile.yml's ``config:``, the way a deployment wired
    one before, a guard and a session hook: every render inherits the
    declarations, and before the by-name rule every render carried the files, so
    every render ran them.
    """
    outside = tmp_path_factory.mktemp("migrated")
    repo = spell_before_by_name(build_exemplar_repo(outside / PROJECT))
    write_house_artifacts(repo)
    _write(repo / "agent" / "hooks" / _NOTE_HOOK, _HOOK).chmod(0o755)
    # Shadows of the library `safety` rule and kill switch, which profile.yml and
    # every app select by their bare names: before, they replaced the library's
    # everywhere.
    _write(repo / "agent" / "rules" / "safety.md", HOUSE_SAFETY)
    _ship_writes_check(repo)
    _insert_before_config(
        repo / "profile.yml",
        "",
        "  claude_code.hooks.PreToolUse:\n    - hooks/house_guard.py\n"
        f"  claude_code.hooks.SessionStart:\n    - hooks/{_NOTE_HOOK}\n",
    )
    first = _revalidate(repo)
    assert first.exit_code == 0, first.output
    after_first = {
        rel: (repo / rel).read_text(encoding="utf-8")
        for rel in ("profile.yml", *(f"tiers/{p.name}" for p in _own_logins(repo)))
    }
    result = run_build(repo, outside)
    assert result.exit_code == 0, result.output
    return repo, after_first


@pytest.mark.parametrize("render", RENDERS)
def test_revalidate_keeps_every_render_carrying_what_it_carried(
    migrated: tuple[Path, dict[str, str]], render: str | None
) -> None:
    root = render_dir(migrated[0], render)
    assert house_artifacts(root) == _EVERYTHING | {f"hooks/{_NOTE_HOOK}"}
    assert wired_house_hooks(root)
    assert "HOUSE SAFETY" in (composed_piece(root, "safety") or "")


def test_revalidate_names_them_in_profile_and_own_list_logins_but_not_tiers(
    migrated: tuple[Path, dict[str, str]],
) -> None:
    repo, _ = migrated
    profile = yaml.safe_load((repo / "profile.yml").read_text(encoding="utf-8"))
    assert {"skills/house-report", "skills/house-diag"} <= set(profile["skills"])
    assert "output-styles/house-terse" in profile["output_styles"]
    for tier in (repo / "tiers").glob("*.yml"):
        if tier in _own_logins(repo):
            continue
        assert "house" not in tier.read_text(encoding="utf-8"), tier.name


def test_revalidate_lists_no_facility_hook_its_declaration_wires(
    migrated: tuple[Path, dict[str, str]],
) -> None:
    repo, _ = migrated
    for rel in ("profile.yml", *(f"tiers/{p.name}" for p in _own_logins(repo))):
        hooks = yaml.safe_load((repo / rel).read_text(encoding="utf-8")).get("hooks") or []
        assert not [h for h in hooks if "house" in h], rel


def test_revalidate_deletes_the_retired_rules_list(
    migrated: tuple[Path, dict[str, str]],
) -> None:
    repo, _ = migrated
    for rel in ("profile.yml", *(f"tiers/{p.name}" for p in _own_logins(repo))):
        assert "rules" not in yaml.safe_load((repo / rel).read_text(encoding="utf-8")), rel


def test_a_second_revalidate_changes_nothing(migrated: tuple[Path, dict[str, str]]) -> None:
    repo, after_first = migrated
    assert _revalidate(repo).exit_code == 0
    for rel, text in after_first.items():
        assert (repo / rel).read_text(encoding="utf-8") == text, rel


def _selections(repo: Path) -> dict[str, dict]:
    """Every list and hook declaration of profile.yml and each ``lists: own`` login."""
    kept = {}
    for rel in ("profile.yml", *(f"tiers/{p.name}" for p in _own_logins(repo))):
        data = yaml.safe_load((repo / rel).read_text(encoding="utf-8"))
        config = data.get("config") or {}
        kept[rel] = {
            **{key: data.get(key) for key in ("skills", "agents", "output_styles")},
            "hooks": data.get("hooks"),
            "declared": {k: v for k, v in config.items() if k.startswith("claude_code.hooks")},
        }
    return kept


def test_revalidate_leaves_a_repo_already_under_the_by_name_rule_selecting_what_it_did(
    tmp_path: Path,
) -> None:
    # This repo names one skill of its own for the deployment and another for
    # one app, and leaves the rest unnamed, so they reach no render. Naming them now would
    # widen every render, and every app would gain the host's session hook.
    repo = build_exemplar_repo(tmp_path / PROJECT)
    write_house_artifacts(repo)
    _write(repo / "agent" / "hooks" / _NOTE_HOOK, _HOOK).chmod(0o755)
    _insert_after(repo / "profile.yml", "skills:", "  - skills/house-report")
    _insert_after(repo / "tiers" / "logbook.yml", "skills:", "  - skills/house-diag")
    _insert_before_config(
        repo / "profile.yml", "", f"  claude_code.hooks.SessionStart:\n    - hooks/{_NOTE_HOOK}\n"
    )
    before = _selections(repo)

    assert _revalidate(repo).exit_code == 0
    assert _selections(repo) == before


# ── a fresh repo ─────────────────────────────────────────────────────────────


def test_init_seeds_the_facility_description_no_list_names(
    tmp_path: Path, built_demo: BuiltProject
) -> None:
    from osprey.cli.init_cmd import init
    from osprey.cli.validate_cmd import validate

    repo = tmp_path / "fresh"
    with preserved_environ():
        made = CliRunner().invoke(init, [str(repo), "--preset", "demo", "--no-git"])
    assert made.exit_code == 0, made.output
    assert (repo / "agent" / "rules" / "facility.md").is_file()
    for rel in ("profile.yml", *(f"tiers/{p.name}" for p in _own_logins(repo))):
        assert "rules" not in yaml.safe_load((repo / rel).read_text(encoding="utf-8")), rel

    # A fresh repo has no drift.
    with preserved_environ():
        validated = CliRunner().invoke(validate, ["--repo", str(repo)])
    assert validated.exit_code == 0, validated.output

    # A build composes it into the render: the session's build of a repo the
    # same init made.
    from osprey.agent_runner.build_artifacts.catalog import fill_placeholders
    from osprey.cli.templates.claude_code import _FRONTMATTER
    from osprey.facility.views.facts import read_facts

    own = (repo / "agent" / "rules" / "facility.md").read_text("utf-8")
    assert "{facility_name}" in own
    placed = composed_piece(built_demo.build_dir, "facility")
    assert placed is not None
    # The seeded copy keeps the named placeholder; the build fills it with the
    # render's facility name.
    name = read_facts(built_demo.build_dir, built_demo.repo.name)["identity"]["name"]
    expected = fill_placeholders(_FRONTMATTER.sub("", own, count=1), {"facility_name": name})
    assert placed.strip() == expected.strip()


def test_validate_does_not_count_the_deployments_own_entries_as_drift(
    built: tuple[Path, Result],
) -> None:
    from osprey.cli.validate_cmd import validate

    with preserved_environ():
        validated = CliRunner().invoke(validate, ["--repo", str(built[0])])
    assert "house" not in validated.output, validated.output


# ── an app and the host's hook wiring ────────────────────────────────────────


_NOTE_HOOK = "house_note.py"
_MAPPED_HOOK = "house_mapped.py"


def _wired(render: Path, filename: str) -> bool:
    return filename in _hook_wiring(render)


@pytest.fixture(scope="module")
def host_hook(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Result]:
    """A host that wires two facility guards and a facility session hook; no list names any.

    The second guard is in the mapping spelling, with a matcher.
    """
    outside = tmp_path_factory.mktemp("host-hook")
    repo = build_exemplar_repo(outside / PROJECT)
    _write(repo / "agent" / "hooks" / "house_guard.py", _HOOK).chmod(0o755)
    _write(repo / "agent" / "hooks" / _MAPPED_HOOK, _HOOK).chmod(0o755)
    _write(repo / "agent" / "hooks" / _NOTE_HOOK, _HOOK).chmod(0o755)
    _insert_before_config(
        repo / "profile.yml",
        "",
        "  claude_code.hooks.PreToolUse:\n    - hooks/house_guard.py\n"
        f"    - hook: {_MAPPED_HOOK}\n"
        '      matcher: "Bash|Edit"\n'
        "      timeout: 5\n"
        f"  claude_code.hooks.SessionStart:\n    - hooks/{_NOTE_HOOK}\n",
    )
    result = run_build(repo, outside)
    return repo, result


def test_a_host_wiring_hooks_no_list_names_builds(host_hook: tuple[Path, Result]) -> None:
    assert host_hook[1].exit_code == 0, host_hook[1].output
    for hook in ("house_guard.py", _MAPPED_HOOK, _NOTE_HOOK):
        assert f"{hook} reaches no render" not in host_hook[1].output


@pytest.mark.parametrize("render", RENDERS)
def test_a_host_guard_reaches_every_tier_and_app(
    host_hook: tuple[Path, Result], render: str | None
) -> None:
    root = render_dir(host_hook[0], render)
    assert wired_house_hooks(root)
    assert (root / ".claude" / "hooks" / "house_guard.py").is_file()


@pytest.mark.parametrize("render", RENDERS)
def test_a_host_session_hook_reaches_tiers_but_no_app_that_does_not_declare_it(
    host_hook: tuple[Path, Result], render: str | None
) -> None:
    root = render_dir(host_hook[0], render)
    in_tier = render in (None, "readonly", "readwrite", "admin")
    assert _wired(root, _NOTE_HOOK) is in_tier
    assert (root / ".claude" / "hooks" / _NOTE_HOOK).is_file() is in_tier


@pytest.mark.parametrize("render", ("logbook", "knowledge", "channel-finder"))
def test_a_host_library_guard_reaches_an_app_whose_list_omits_it(
    host_hook: tuple[Path, Result], render: str
) -> None:
    # It gates a controls tool, so it is wired on the host and ships inert in an
    # app that has no controls server: present, ready the moment one is added.
    root = render_dir(host_hook[0], render)
    listed = yaml.safe_load((host_hook[0] / "tiers" / f"{render}.yml").read_text("utf-8"))
    assert "limits" not in listed["hooks"]
    assert _wired(render_dir(host_hook[0], None), "osprey_limits.py")
    assert (root / ".claude" / "hooks" / "osprey_limits.py").is_file()


@pytest.mark.parametrize("render", RENDERS)
def test_a_mapped_host_guard_is_one_hook_group_in_every_render(
    host_hook: tuple[Path, Result], render: str | None
) -> None:
    # The composer hands the host's guards to an app and the seal floors them
    # again: a mapping is a group, so a second copy bound the guard twice.
    settings_file = render_dir(host_hook[0], render) / ".claude" / "settings.json"
    groups = json.loads(settings_file.read_text("utf-8"))["hooks"]["PreToolUse"]
    spelled = [json.dumps(group, sort_keys=True) for group in groups]
    assert len(spelled) == len(set(spelled)), groups
    guards = [group for group in groups if _MAPPED_HOOK in json.dumps(group)]
    assert len(guards) == 1, guards
    assert guards[0]["matcher"] == "Bash|Edit"


def test_revalidate_keeps_a_host_session_hook_in_each_app_by_its_own_declaration(
    migrated: tuple[Path, dict[str, str]],
) -> None:
    """Before by-name selection an app inherited every host declaration; revalidate keeps it."""
    repo, _ = migrated
    for app in _own_logins(repo):
        config = yaml.safe_load(app.read_text(encoding="utf-8"))["config"]
        assert config["claude_code.hooks.SessionStart"] == [f"hooks/{_NOTE_HOOK}"], app.name
    for render in RENDERS:
        root = render_dir(repo, render)
        assert _wired(root, _NOTE_HOOK), render
        assert (root / ".claude" / "hooks" / _NOTE_HOOK).is_file(), render


@pytest.mark.parametrize(
    "declared",
    [
        "  claude_code.hooks.SessionStart:\n    - hooks/note.py\n",
        "  claude_code.hooks.SessionStart: [hooks/note.py]\n",
        "  claude_code:\n    hooks:\n      SessionStart:\n        - hooks/note.py\n",
    ],
    ids=["block-list", "flow-list", "nested"],
)
def test_an_app_declaring_the_host_hook_already_is_left_as_it_is(declared: str) -> None:
    """In any spelling, those a line edit could not extend included: there is nothing to add."""
    text = f"lists: own\nconfig:\n{declared}"
    host = {"SessionStart": ["hooks/note.py"]}
    assert _carry_host_hooks_text(text, "tiers/logbook.yml", host) == text


def test_revalidate_appends_to_an_app_file_and_changes_no_other_byte(tmp_path: Path) -> None:
    import difflib

    repo = build_exemplar_repo(tmp_path / PROJECT)
    write_house_artifacts(repo)
    # A profile from before the by-name rule.
    spell_before_by_name(repo)
    app = repo / "tiers" / "logbook.yml"
    text = app.read_text(encoding="utf-8")
    # Spellings a re-dump does not keep: quoting, an explicit null, an empty
    # value, a flow list with a comment, and comments around the lists.
    text = text.replace(
        "default_panel: ariel", "default_panel: 'ariel'   # quoted, single\n# a lone comment"
    )
    text = text.replace(
        "output_styles:\n  - control-operator  # Terse, actionable output style",
        "output_styles: [control-operator]  # a flow list, with a comment",
    )
    text += "image:\nseed_base: null\n"
    app.write_text(text, encoding="utf-8")

    assert _revalidate(repo).exit_code == 0
    after = app.read_text(encoding="utf-8")

    changes = [
        line
        for line in difflib.ndiff(text.splitlines(), after.splitlines())
        if line[:2] in ("- ", "+ ")
    ]
    removed = [line[2:] for line in changes if line.startswith("- ")]
    added = [line[2:].strip() for line in changes if line.startswith("+ ")]
    # The one-line flow list grows in place; every other change is an added entry.
    assert removed == ["output_styles: [control-operator]  # a flow list, with a comment"]
    assert (
        "output_styles: [control-operator, output-styles/house-terse]  # a flow list, with a comment"
        in added
    )
    # A facility hook is wired by declaration and a rule placed by existence,
    # never listed.
    assert sorted(a for a in added if a.startswith("- ")) == sorted(
        f"- {name}"
        for name in _EVERYTHING
        - {"output-styles/house-terse", "hooks/house_guard.py", "rules/house-rule"}
    )


# ── a shadow of a library artifact stands in for it everywhere ──────────────

_HOUSE_MARK = "# HOUSE COPY of the kill switch\n"
_WRITES_CHECK_FILE = "osprey_writes_check.py"


def _ship_writes_check(repo: Path) -> None:
    """The library kill switch, copied into the deployment's hooks/ and marked."""
    import osprey

    library = next(Path(osprey.__file__).parent.rglob(_WRITES_CHECK_FILE))
    _write(
        repo / "agent" / "hooks" / _WRITES_CHECK_FILE,
        library.read_text(encoding="utf-8") + _HOUSE_MARK,
    )


def _hook_wiring(render: Path) -> str:
    settings = json.loads((render / ".claude" / "settings.json").read_text(encoding="utf-8"))
    return json.dumps(settings.get("hooks", {}), sort_keys=True)


def _osprey_wiring(render: Path) -> dict[str, list]:
    """The render's hook groups that run none of the facility's own hooks, by event."""
    events = json.loads(_hook_wiring(render))
    kept = {
        event: [group for group in groups if "house_" not in json.dumps(group)]
        for event, groups in events.items()
    }
    return {event: groups for event, groups in kept.items() if groups}


@pytest.fixture(scope="module")
def library_wiring(_stock_built_exemplar: Restorable) -> dict[str | None, dict[str, list]]:
    """Each render's hook wiring with OSPREY's own kill switch, no shadow.

    Read off the worker's shared build of the stock exemplar. Only the hook
    groups are kept: that tree is restored per test for its other users, so no path
    into it outlives this fixture.
    """
    repo = _stock_built_exemplar.restore()
    return {render: _osprey_wiring(render_dir(repo, render)) for render in RENDERS}


def _assert_shadow_wired(repo: Path, wiring: dict[str | None, dict[str, list]]) -> None:
    for render in RENDERS:
        root = render_dir(repo, render)
        shipped = root / ".claude" / "hooks" / _WRITES_CHECK_FILE
        assert shipped.read_text(encoding="utf-8").endswith(_HOUSE_MARK), render
        assert _osprey_wiring(root) == wiring[render], render


def test_a_migrated_shadow_of_the_kill_switch_is_wired_where_the_library_one_was(
    migrated: tuple[Path, dict[str, str]], library_wiring: dict[str | None, dict[str, list]]
) -> None:
    repo, _ = migrated
    hooks = yaml.safe_load((repo / "profile.yml").read_text(encoding="utf-8"))["hooks"]
    assert f"hooks/{_WRITES_CHECK_FILE}" in hooks and "writes-check" not in hooks

    _assert_shadow_wired(repo, library_wiring)


def test_a_fresh_profile_naming_the_kill_switch_by_path_wires_it(
    built: tuple[Path, Result], library_wiring: dict[str | None, dict[str, list]]
) -> None:
    _assert_shadow_wired(built[0], library_wiring)


def test_a_deployment_that_never_writes_wires_the_kill_switch_it_names_by_path(
    tmp_path: Path,
) -> None:
    repo = init_project(tmp_path, "hello-world", "small")
    profile = yaml.safe_load((repo / "profile.yml").read_text(encoding="utf-8"))
    assert profile["config"]["control_system.writes"] == "never"
    _ship_writes_check(repo)
    _swap_entry(repo / "profile.yml", "writes-check", f"hooks/{_WRITES_CHECK_FILE}")

    built = run_build(repo, tmp_path)
    assert built.exit_code == 0, built.output

    root = render_dir(repo, None)
    shipped = root / ".claude" / "hooks" / _WRITES_CHECK_FILE
    assert shipped.read_text("utf-8").endswith(_HOUSE_MARK)
    assert _WRITES_CHECK_FILE in _hook_wiring(root)


def test_the_guard_floor_carries_the_hosts_spelling_and_never_adds_the_kill_switch() -> None:
    from osprey.cli.build_profile_merge import GuardFloor, _guard_floor

    host = GuardFloor.of(
        {"hooks": ["approval", "hooks/osprey_limits.py", "memory-guard", "error-guidance"]}
    )
    # The floor is the host's guards alone: only a shared login's seal pins the switch.
    assert _guard_floor(host, ["approval", "turn-state"]) == [
        "approval",
        "turn-state",
        "hooks/osprey_limits.py",
        "memory-guard",
    ]
    assert _guard_floor(GuardFloor.of({"hooks": ["writes-check"]}), []) == ["writes-check"]
    # Selected already, in either spelling: nothing is added twice.
    assert _guard_floor(host, ["limits", f"hooks/{_WRITES_CHECK_FILE}", "memory-guard"]) == [
        "limits",
        f"hooks/{_WRITES_CHECK_FILE}",
        "memory-guard",
        "approval",
    ]
