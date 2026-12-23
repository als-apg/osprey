"""``osprey build`` renders one project per render group, and every lint sees those groups.

The root ``apps:`` lines decide which applications each card is shown. A card
whose applications differ from its tier's base renders its tier file again, as a
group of its own, with its own panels, MCP servers and skills. The build writes
every group into the catalog in ``build/config.yml``; ``osprey validate`` and the
build's own profile lint judge the same catalog before anything is rendered.

Every test runs the real build (or the real ``osprey validate``) over the exemplar
repo: alice is ``readwrite``, bob ``readonly``, carol ``admin``.
"""

from __future__ import annotations

import copy
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import yaml
from click.testing import CliRunner

from osprey.deployment.web_terminals.render_naming import render_project
from osprey.profiles.web_panels import panel_spec_enabled
from tests.apps._contract import with_contract
from tests.cli._lifecycle_build import invoke_build, rendered_config
from tests.fixtures.lifecycle_repo import EXEMPLAR_DIRNAME, build_exemplar_repo

APP = "knob"
SKILL = "knob-tune"
SKILL_TEXT = "---\nname: knob-tune\ndescription: Tune the knob.\n---\n\nGently.\n"

#: An application with a panel, a tool server and a skill: everything a render's
#: selection decides.
KNOB: dict[str, Any] = with_contract(
    {
        "name": APP,
        "containers": {
            APP: {
                "runtime": "osprey",
                "command": ["python", "-m", "knob_app.server"],
                "health": "/health",
            },
        },
        "panel": {
            "label": "Knob",
            "container": APP,
            "agent_routes": [["GET", "/api/state"]],
            "roster_grant": {},
        },
        "tools": {"module": "knob_app.tools", "shown_when": "panel", "read": ["knob_read"]},
        "skills": [SKILL],
    }
)

#: The root app line: shown to the admin tier and to alice alone.
LINE: dict[str, Any] = {"shown": ["tier:admin", "alice"]}

#: Alice's group: her tier and the one application her card adds to it.
ALICE_GROUP = "readwrite-knob"

RENDERS_KEY = "renders"


def _write_app(repo: Path) -> None:
    app_dir = repo / "apps" / APP
    app_dir.mkdir(parents=True, exist_ok=True)
    (app_dir / "app.yml").write_text(yaml.safe_dump(copy.deepcopy(KNOB), sort_keys=False), "utf-8")
    skill = app_dir / "skills" / SKILL
    skill.mkdir(parents=True, exist_ok=True)
    (skill / "SKILL.md").write_text(SKILL_TEXT, encoding="utf-8")


def _append(path: Path, block: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write("\n" + yaml.safe_dump(block, sort_keys=False))


def _repo(parent: Path) -> Path:
    """The exemplar with the knob application, its root line not yet written."""
    repo = build_exemplar_repo(parent / EXEMPLAR_DIRNAME)
    _write_app(repo)
    return repo


def _render_dir(repo: Path, render: str) -> Path:
    project, _ = render_project(EXEMPLAR_DIRNAME, render)
    return repo / "build" / project


def _render(repo: Path, render: str) -> dict[str, Any]:
    return yaml.safe_load((_render_dir(repo, render) / "config.yml").read_text("utf-8"))


def _mcp_servers(repo: Path, render: str) -> dict[str, Any]:
    document = json.loads((_render_dir(repo, render) / ".mcp.json").read_text("utf-8"))
    return document.get("mcpServers") or {}


def _skill(repo: Path, render: str) -> Path:
    return _render_dir(repo, render) / ".claude" / "skills" / SKILL / "SKILL.md"


def _panel(render: dict[str, Any]) -> dict[str, Any]:
    return (render.get("web", {}).get("panels") or {}).get(APP) or {"enabled": False}


def _catalog(repo: Path) -> dict[str, Any]:
    return rendered_config(repo)["modules"]["web_terminals"][RENDERS_KEY]


def _spy_lint(monkeypatch: pytest.MonkeyPatch) -> list[tuple[Path | None, tuple[str, ...]]]:
    """Record ``(profile_root, group names)`` for every ``build_lint_view`` call."""
    from osprey.cli import build_profile_deploy

    real = build_profile_deploy.build_lint_view
    calls: list[tuple[Path | None, tuple[str, ...]]] = []

    def spy(*args: Any, **kwargs: Any) -> dict[str, Any]:
        calls.append((kwargs.get("profile_root"), tuple(g.name for g in kwargs["groups"])))
        return real(*args, **kwargs)

    monkeypatch.setattr(build_profile_deploy, "build_lint_view", spy)
    return calls


@pytest.fixture(scope="module")
def grouped(tmp_path_factory: pytest.TempPathFactory) -> Iterator[tuple[Path, list[Any]]]:
    """The exemplar built with the knob shown to the admin tier and alice.

    Yields the repo and the lint calls the build made.
    """
    repo = _repo(tmp_path_factory.mktemp("grouped"))
    _append(repo / "profile.yml", {"apps": {APP: LINE}})
    with pytest.MonkeyPatch.context() as monkeypatch:
        calls = _spy_lint(monkeypatch)
        result = invoke_build(repo)
    assert result.exit_code == 0, result.output
    yield repo, calls


def test_alices_group_render_carries_the_panel_server_and_skill(grouped) -> None:
    repo, _calls = grouped

    render = _render(repo, ALICE_GROUP)

    assert panel_spec_enabled(_panel(render))
    assert APP in _mcp_servers(repo, ALICE_GROUP)
    assert _skill(repo, ALICE_GROUP).read_text(encoding="utf-8") == SKILL_TEXT


@pytest.mark.parametrize("render", ["readonly", "readwrite"])
def test_a_base_render_the_line_does_not_name_lacks_them(grouped, render: str) -> None:
    repo, _calls = grouped

    assert not panel_spec_enabled(_panel(_render(repo, render)))
    assert APP not in _mcp_servers(repo, render)
    assert not _skill(repo, render).exists()


def test_the_admin_tier_base_render_carries_them(grouped) -> None:
    repo, _calls = grouped

    assert panel_spec_enabled(_panel(_render(repo, "admin")))
    assert APP in _mcp_servers(repo, "admin")
    assert _skill(repo, "admin").is_file()


def test_the_catalog_lists_base_renders_as_tiers_and_the_group_as_a_group(grouped) -> None:
    repo, _calls = grouped

    catalog = _catalog(repo)

    project, project_path = render_project(EXEMPLAR_DIRNAME, ALICE_GROUP)
    assert catalog[ALICE_GROUP] == {
        "kind": "group",
        "tier": "readwrite",
        "cards": ["alice"],
        "build_profile": "tiers/readwrite.yml",
        "project": project,
        "project_path": project_path,
    }
    readonly = catalog["readonly"]
    assert readonly["kind"] == "tier"
    assert readonly["tier"] == "readonly"
    assert readonly["cards"] == ["bob"]
    assert readonly["build_profile"] == "tiers/readonly.yml"
    # Alice left the readwrite base for her group; the base is still rendered.
    assert catalog["readwrite"]["kind"] == "tier"
    assert catalog["readwrite"]["cards"] == []
    assert _render_dir(repo, "readwrite").is_dir()
    # Every catalog entry is a rendered project.
    for name, entry in catalog.items():
        assert (repo / entry["project_path"] / "config.yml").is_file(), name


def test_the_builds_own_lint_judges_the_group_catalog(grouped) -> None:
    repo, calls = grouped

    linted = [groups for root, groups in calls if root == repo]

    # The profile-side errors and warnings, before any render.
    assert len(linted) >= 2
    for groups in linted:
        assert ALICE_GROUP in groups
        assert set(groups) == set(_catalog(repo))


@pytest.fixture(scope="module")
def grouped_with_a_person_file(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The exemplar with the knob shown to alice, who also has a file in ``users/``."""
    repo = _repo(tmp_path_factory.mktemp("grouped-person"))
    _append(repo / "profile.yml", {"apps": {APP: LINE}})
    (repo / "users").mkdir(exist_ok=True)
    (repo / "users" / "alice.yml").write_text("skills: []\n", encoding="utf-8")
    result = invoke_build(repo)
    assert result.exit_code == 0, result.output
    return repo


def test_a_persons_own_render_carries_the_applications_of_their_group(
    grouped_with_a_person_file: Path,
) -> None:
    repo = grouped_with_a_person_file

    assert panel_spec_enabled(_panel(_render(repo, "alice")))
    assert APP in _mcp_servers(repo, "alice")
    assert _skill(repo, "alice").read_text(encoding="utf-8") == SKILL_TEXT
    # Her tier's base render still lacks the application she alone is shown.
    assert not panel_spec_enabled(_panel(_render(repo, "readwrite")))


def test_the_catalog_lists_the_person_render_beside_her_group(
    grouped_with_a_person_file: Path,
) -> None:
    catalog = _catalog(grouped_with_a_person_file)

    project, project_path = render_project(EXEMPLAR_DIRNAME, "alice")
    assert catalog["alice"] == {
        "kind": "person",
        "tier": "readwrite",
        "project": project,
        "project_path": project_path,
    }
    assert catalog[ALICE_GROUP]["kind"] == "group"
    assert catalog[ALICE_GROUP]["cards"] == ["alice"]


def test_validate_sees_the_builds_groups_with_a_variant_app_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from osprey.apps.loader import check_deployment
    from osprey.cli.validate_cmd import validate

    repo = _repo(tmp_path)
    # The app line comes from this host's variant alone.
    (repo / "profiles").mkdir(exist_ok=True)
    (repo / "profiles" / "lab.yml").write_text(
        yaml.safe_dump({"apps": {APP: LINE}}, sort_keys=False), encoding="utf-8"
    )
    (repo / ".env.variant").write_text("OSPREY_PROFILE_VARIANT=lab\n", encoding="utf-8")
    built = tuple(g.name for g in check_deployment(repo).groups)
    assert ALICE_GROUP in built

    calls = _spy_lint(monkeypatch)
    result = CliRunner().invoke(validate, [str(repo / "profile.yml")])

    assert result.exit_code == 0, result.output
    linted = [groups for root, groups in calls if root == repo]
    # The lint's errors and warnings, and the model-call view.
    assert len(linted) == 3
    assert all(groups == built for groups in linted)


def test_a_person_pinned_to_a_group_is_refused(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    profile = yaml.safe_load((repo / "profile.yml").read_text(encoding="utf-8"))
    for user in profile["config"]["modules.web_terminals"]["users"]:
        if user["name"] == "bob":
            user["tier"] = ALICE_GROUP
    profile["apps"] = {APP: LINE}
    (repo / "profile.yml").write_text(yaml.safe_dump(profile, sort_keys=False), encoding="utf-8")

    result = invoke_build(repo)

    assert result.exit_code != 0
    assert f"user 'bob' references tier {ALICE_GROUP!r}, which names no tier" in result.output
    assert not _render_dir(repo, ALICE_GROUP).exists()
