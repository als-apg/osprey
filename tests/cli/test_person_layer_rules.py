"""The person-layer rules: what ``users/<name>.yml`` may lay over its access level.

Every case writes a real deployment and a real person file under ``tmp_path``
and reads both through the same entry points the build and ``osprey validate``
use (:func:`load_person_document`, :func:`access_level_profile`), so the parse
point is covered too. Each refusal class asserts its exact message; each
accepted no-op asserts an empty list.
"""

from __future__ import annotations

import shutil
from dataclasses import replace
from pathlib import Path

import pytest
import yaml

from osprey.apps.loader import check_deployment
from osprey.cli.build_profile_document import RetiredSpellingError
from osprey.cli.build_profile_load import load_person_document
from osprey.cli.build_profile_person import (
    SETTINGS_EDITING_SKILL,
    AccessLevelApps,
    access_level_apps,
    access_level_profile,
    person_layer_errors,
    served_tools,
    skill_is_shipped,
)
from osprey.cli.build_sources import config_leaves
from osprey.cli.profile_conventions import SETUP_PATCH_TOOL
from osprey.deployment.web_terminals.roster import tier_privileges
from osprey.settings_registry import registry

FIXTURE = Path(__file__).parent / "fixtures" / "person_layer"
CARD = {"name": "alice", "index": 0, "tier": "readonly"}
ONLY = (
    "a person file sets only per-action approval choices "
    "(approval.tools.<tool>: refuse | always | skip) and skills."
)


def _deployment(tmp_path: Path, tiers: dict[str, str] | None = None) -> Path:
    root = tmp_path / "deployment"
    shutil.copytree(FIXTURE, root)
    for stem, text in (tiers or {}).items():
        (root / "tiers" / f"{stem}.yml").write_text(text, encoding="utf-8")
    return root


def _errors(
    tmp_path: Path,
    person_text: str,
    *,
    tier: str = "readonly",
    tiers: dict[str, str] | None = None,
    skills: dict[str, str] | None = None,
    apps: AccessLevelApps | None = None,
) -> list[str]:
    root = _deployment(tmp_path, tiers)
    for name, text in (skills or {}).items():
        directory = root / "agent" / "skills" / name
        directory.mkdir(parents=True)
        (directory / "SKILL.md").write_text(text, encoding="utf-8")
    users = root / "users"
    users.mkdir()
    path = users / "alice.yml"
    path.write_text(person_text, encoding="utf-8")
    person = load_person_document(path)
    render = access_level_profile(root, root / "tiers" / f"{tier}.yml", ())
    return person_layer_errors(
        person,
        tier_render=render,
        card={**CARD, "tier": tier},
        registry=registry(),
        apps=apps,
    )


def _panel_apps(shown: str) -> AccessLevelApps:
    """An application whose tools are served beside its panel, with panel ``shown`` shown."""
    gauge = {
        "command": "python",
        "permissions": {"allow": ["gauge_read"]},
        "condition": "panel:gauge",
    }
    return AccessLevelApps(servers={"gauge": gauge}, panels=frozenset({shown}))


# --- refusals: settings a person may not set ----------------------------------


@pytest.mark.parametrize(
    ("text", "message"),
    [
        pytest.param(
            "config:\n  system.timezone: UTC\n",
            "users/alice.yml:2: `system.timezone` is set once for the whole deployment, in "
            "profile.yml, not for one person. Remove it from person file `users/alice.yml`; ",
            id="deployment-scoped",
        ),
        # A person's image is built FROM the deployment's, which installs the one CLI.
        pytest.param(
            "config:\n  claude_code:\n    cli_version: 9.9.9\n",
            "users/alice.yml:3: `claude_code.cli_version` is set once for the whole deployment, "
            "in profile.yml, not for one person. Remove it from person file `users/alice.yml`; ",
            id="its-own-claude-code-version",
        ),
        pytest.param(
            "config:\n  control_system:\n    writes: allowed\n",
            "users/alice.yml:3: `control_system.writes` is set per access level, in the access "
            "level's file under tiers/, not for one person. Remove it from person file "
            "`users/alice.yml`; ",
            id="access-level-scoped",
        ),
        pytest.param(
            "config:\n  nothing.here: 1\n",
            "users/alice.yml:2: `nothing.here` is not a setting OSPREY knows, not for one "
            "person. Remove it from person file `users/alice.yml`; ",
            id="unknown",
        ),
        pytest.param(
            "config:\n  approval.tools.setup_patch: skip\n",
            "users/alice.yml:2: `approval.tools.setup_patch` is the approval of the "
            "settings-editing action, which only the access level decides. Remove "
            "`approval.tools.setup_patch` from person file `users/alice.yml`; ",
            id="settings-editing-approval",
        ),
    ],
)
def test_setting_a_person_may_not_set_is_refused(tmp_path: Path, text: str, message: str) -> None:
    assert _errors(tmp_path, text) == [message + ONLY]


@pytest.mark.parametrize(
    ("text", "dotted", "reason"),
    [
        (
            "config:\n  approval:\n    enabled: false\n",
            "approval.enabled",
            "is the access level's approval switch, which no person file changes",
        ),
        (
            "config:\n  approval.default_policy: skip\n",
            "approval.default_policy",
            "is the access level's default approval, which no person file changes",
        ),
    ],
)
def test_approval_switch_and_default_are_refused(
    tmp_path: Path, text: str, dotted: str, reason: str
) -> None:
    line = text.count("\n")
    assert _errors(tmp_path, text) == [
        f"users/alice.yml:{line}: `{dotted}` {reason}. Remove `{dotted}` from person file "
        "`users/alice.yml`; " + ONLY
    ]


# --- refusals: approval choices ----------------------------------------------


@pytest.mark.parametrize("value", ["selective", "ask", True])
def test_choice_outside_the_three_is_refused(tmp_path: Path, value: object) -> None:
    spelled = "true" if value is True else value
    assert _errors(tmp_path, f"config:\n  approval.tools.channel_read: {spelled}\n") == [
        f"users/alice.yml:2: `approval.tools.channel_read` is {value!r}; a person's approval "
        "choice is exactly `refuse` (never run), `always` (ask first) or `skip` (run without "
        "asking), set as "
        "approval.tools.<tool>. Set one of those in person file `users/alice.yml`, or remove it."
    ]


def test_framework_tool_the_write_switch_decides_is_refused_at_the_parse_point(
    tmp_path: Path,
) -> None:
    with pytest.raises(RetiredSpellingError) as exc:
        _errors(tmp_path, "config:\n  approval.tools.execute: skip\n")
    assert str(exc.value) == (
        "users/alice.yml: `approval.tools.execute` is retired; the write switch's slider "
        "on the control-target chip (off / asked / allowed) decides whether a governed "
        "write asks, so a per-tool policy for it is not read. Run "
        "`osprey init --revalidate` to drop it."
    )


@pytest.mark.parametrize(
    ("text", "setup", "message"),
    [
        pytest.param(
            "config:\n  approval.tools.channel_read: always\n",
            {
                "tier": "open",
                "tiers": {"open": "name: Open\nconfig:\n  approval.enabled: false\n"},
            },
            "users/alice.yml:2: access level `open` runs with approval off (approval.enabled: "
            "false), so there is no approval for `channel_read` to choose. Remove "
            "`approval.tools.channel_read` from person file `users/alice.yml`.",
            id="any-choice-under-approval-off",
        ),
        pytest.param(
            "config:\n  approval.tools.channel_reed: skip\n",
            {},
            "users/alice.yml:2: `channel_reed` is not an action of access level `readonly`: no "
            "tool server serves it. Remove `approval.tools.channel_reed` from person file "
            "`users/alice.yml`, or correct the tool name. Did you mean `channel_read`?",
            id="tool-no-server-serves",
        ),
        pytest.param(
            "config:\n  approval.tools.draft_concept: skip\n",
            {
                "tier": "lean",
                "tiers": {
                    "lean": "name: Lean\nconfig:\n"
                    "  claude_code.servers.osprey_facility_knowledge.enabled: false\n"
                },
            },
            "users/alice.yml:2: `draft_concept` is not an action of access level `lean`: no "
            "tool server serves it. Remove `approval.tools.draft_concept` from person file "
            "`users/alice.yml`, or correct the tool name.",
            id="tool-of-a-disabled-server",
        ),
        # The application's own tool and skill draw no error; only its write tool does.
        pytest.param(
            "config:\n  approval.tools.status: always\n  approval.tools.move: skip\n"
            "skills:\n  - beam-help\n",
            {
                "apps": AccessLevelApps(
                    servers={
                        "beamline": {
                            "command": "python",
                            "permissions": {"allow": ["status"]},
                            "writes": ["move"],
                        }
                    },
                    skills=frozenset({"beam-help"}),
                )
            },
            "users/alice.yml:3: `move` is decided by the write switch (control_system.writes) "
            "of access level `readonly`, not by an approval choice. Remove "
            "`approval.tools.move` from person file `users/alice.yml`.",
            id="app-server-tools-served-and-app-skills-already-on",
        ),
        pytest.param(
            "config:\n  approval.tools.gauge_read: always\n",
            {"apps": _panel_apps(shown="other")},
            "users/alice.yml:2: `gauge_read` is not an action of access level `readonly`: no "
            "tool server serves it. Remove `approval.tools.gauge_read` from person file "
            "`users/alice.yml`, or correct the tool name. Did you mean `channel_read`?",
            id="panel-app-tool-without-its-panel",
        ),
    ],
)
def test_choice_the_access_level_does_not_offer_is_refused(
    tmp_path: Path, text: str, setup: dict, message: str
) -> None:
    assert _errors(tmp_path, text, **setup) == [message]


# --- refusals: skills --------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "setup", "message"),
    [
        pytest.param(
            "skills:\n  - -diagnose\n",
            {},
            "users/alice.yml:1: `-diagnose` takes a skill away; a person file only turns skills "
            "on. Remove it from person file `users/alice.yml`; turning a skill off is done for "
            "every login of access level `readonly`, in the access level's file under tiers/.",
            id="removal",
        ),
        pytest.param(
            f"skills:\n  - {SETTINGS_EDITING_SKILL}\n",
            {
                "tier": "locked",
                "tiers": {
                    "locked": "name: Locked\nconfig:\n  claude_code.permissions.deny:\n"
                    f"    - {SETUP_PATCH_TOOL}\n"
                },
            },
            "users/alice.yml:1: skill `setup-mode` edits the deployment's settings, and access "
            "level `locked` has no setup door (it denies the settings-editing tool). Remove it "
            "from person file `users/alice.yml`.",
            id="settings-editing-without-the-setup-door",
        ),
        pytest.param(
            "skills:\n  - skills/granting\n",
            {
                "skills": {
                    "granting": "---\nname: granting\ndescription: x\n"
                    "allowed-tools: Bash\n---\nBody\n"
                }
            },
            "users/alice.yml:1: skill `skills/granting` grants tools of its own (`allowed-tools` "
            "in its SKILL.md), which a person file may not add. Remove it from person file "
            "`users/alice.yml`.",
            id="grants-tools-of-its-own",
        ),
    ],
)
def test_skill_a_person_may_not_name_is_refused(
    tmp_path: Path, text: str, setup: dict, message: str
) -> None:
    assert _errors(tmp_path, text, **setup) == [message]


def test_skill_not_shipped_is_refused(tmp_path: Path) -> None:
    assert _errors(tmp_path, "skills:\n  - no-such-skill\n  - skills/missing\n") == [
        f"users/alice.yml:1: skill `{name}` is not shipped: it is neither an OSPREY library "
        "skill nor one of this deployment's own skills/<name>. Correct the name in person "
        "file `users/alice.yml`, or remove it."
        for name in ("no-such-skill", "skills/missing")
    ]


def test_every_refusal_is_reported_together(tmp_path: Path) -> None:
    errors = _errors(
        tmp_path,
        "config:\n  system.timezone: UTC\n  approval.tools.channel_reed: skip\n"
        "skills:\n  - no-such-skill\n",
    )
    assert [e.split(":", 2)[1] for e in errors] == ["2", "3", "4"]


# --- accepted ----------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "setup"),
    [
        pytest.param("", {}, id="empty"),
        pytest.param("config:\n", {}, id="empty-config"),
        pytest.param("skills: []\n", {}, id="empty-skills"),
        pytest.param(
            "config:\n  approval.tools.channel_read: always\n", {}, id="served-choice-dotted"
        ),
        pytest.param(
            "config:\n  approval:\n    tools:\n      control_target_set: skip\n",
            {},
            id="served-choice-nested",
        ),
        pytest.param(
            "config:\n  approval.tools:\n    draft_concept: skip\n",
            {},
            id="served-choice-partly-nested",
        ),
        # The readonly level already lets channel_read run without asking.
        pytest.param(
            "config:\n  approval.tools.channel_read: skip\n",
            {},
            id="choice-equal-to-the-access-level",
        ),
        pytest.param(
            "skills:\n  - diagnose\n",
            {"tier": "helped", "tiers": {"helped": "name: Helped\nskills:\n  - diagnose\n"}},
            id="skill-already-on",
        ),
        pytest.param(
            f"skills:\n  - diagnose\n  - {SETTINGS_EDITING_SKILL}\n  - skills/plain\n",
            {"skills": {"plain": "---\nname: plain\ndescription: x\n---\nBody\n"}},
            id="shipped-skills",
        ),
        pytest.param(
            "config:\n  approval.tools.gauge_read: always\n",
            {"apps": _panel_apps(shown="gauge")},
            id="panel-app-tool-beside-its-shown-panel",
        ),
    ],
)
def test_person_file_is_accepted(tmp_path: Path, text: str, setup: dict) -> None:
    assert _errors(tmp_path, text, **setup) == []


# --- predicates --------------------------------------------------------------


def test_served_tools_reads_the_resolved_document(tmp_path: Path) -> None:
    root = _deployment(tmp_path)
    served = served_tools(access_level_profile(root, root / "tiers" / "readonly.yml"))
    assert {"channel_read", "control_target_set", "draft_concept", "setup_patch"} <= served
    assert "channel_reed" not in served


def test_skill_is_shipped(tmp_path: Path) -> None:
    root = _deployment(tmp_path)
    assert skill_is_shipped("diagnose", root)
    assert not skill_is_shipped("no-such-skill", root)
    assert not skill_is_shipped("skills/plain", root)
    (root / "agent" / "skills" / "plain").mkdir(parents=True)
    (root / "agent" / "skills" / "plain" / "SKILL.md").write_text("---\nname: plain\n---\n")
    assert skill_is_shipped("skills/plain", root)


def test_deployment_without_apps_adds_nothing(tmp_path: Path) -> None:
    root = _deployment(tmp_path)
    assert access_level_apps(check_deployment(root), "readonly") == AccessLevelApps()


APP_DEPLOYMENT = Path(__file__).parents[1] / "config" / "application_deployment"


def test_shown_panel_app_serves_its_tools_to_the_access_level(tmp_path: Path) -> None:
    root = tmp_path / "deployment"
    shutil.copytree(APP_DEPLOYMENT, root)
    (root / "tiers").mkdir()
    (root / "tiers" / "readonly.yml").write_text("name: Readonly\n", encoding="utf-8")
    apps = access_level_apps(check_deployment(root), "readonly")
    assert apps.panels == frozenset({"gauge"})
    assert apps.servers["gauge"]["condition"] == "panel:gauge"
    render = access_level_profile(root, root / "tiers" / "readonly.yml")
    assert "gauge_read" in served_tools(render, apps)
    assert "gauge_read" not in served_tools(render, replace(apps, panels=frozenset()))


def test_an_app_shown_to_one_card_serves_its_tools_to_that_cards_group_only(
    tmp_path: Path,
) -> None:
    """A person is judged with the applications of their card's render group."""
    root = tmp_path / "deployment"
    shutil.copytree(APP_DEPLOYMENT, root)
    (root / "tiers").mkdir()
    (root / "tiers" / "readonly.yml").write_text("name: Readonly\n", encoding="utf-8")
    profile = yaml.safe_load((root / "profile.yml").read_text(encoding="utf-8"))
    profile["apps"]["gauge"]["shown"] = ["alice"]
    profile["config"]["modules.web_terminals"] = {
        "enabled": True,
        "default_tier": "readonly",
        "users": [{"name": "alice", "index": 0}, {"name": "bob", "index": 1}],
    }
    (root / "profile.yml").write_text(yaml.safe_dump(profile, sort_keys=False), encoding="utf-8")
    deployment = check_deployment(root)

    group = deployment.card_render["alice"]
    assert group != "readonly"
    assert deployment.card_render["bob"] == "readonly"
    assert access_level_apps(deployment, group).panels == frozenset({"gauge"})
    assert access_level_apps(deployment, "readonly").panels == frozenset()


# --- write ceiling and deployment-editing doors -----------------------------

_DOOR_AND_CEILING_ATTEMPTS = [
    f"config:\n  claude_code.permissions.remove_deny:\n    - {SETUP_PATCH_TOOL}\n",
    "config:\n  web.config_panel.enabled: true\n",
    "config:\n  web.scaffold.writes.enabled: true\n",
    "config:\n  web.terminal.enabled: true\n",
]


@pytest.mark.parametrize("text", _DOOR_AND_CEILING_ATTEMPTS)
def test_no_person_file_reaches_the_write_ceiling_or_a_door(tmp_path: Path, text: str) -> None:
    errors = _errors(tmp_path, text)
    assert len(errors) == 1
    assert "Remove" in errors[0]


@pytest.mark.parametrize(
    "text",
    [
        "config:\n  approval.tools.channel_read: always\n",
        "config:\n  approval.tools.draft_concept: skip\nskills:\n  - diagnose\n",
    ],
)
def test_accepted_file_keeps_the_write_ceiling_and_doors(tmp_path: Path, text: str) -> None:
    assert _errors(tmp_path, text) == []
    root = tmp_path / "deployment"
    person = load_person_document(root / "users" / "alice.yml")
    render = access_level_profile(root, root / "tiers" / "readonly.yml")
    tier_config = render.profile.config
    assert tier_privileges(tier_config, person.config) == tier_privileges(tier_config)
    leaves = config_leaves(person.config)
    assert not any(key.startswith("control_system") for key in leaves)
    assert all(key.startswith("approval.tools.") for key in leaves)
