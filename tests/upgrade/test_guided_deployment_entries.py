"""The wholly guided deployment entries: what is left, against what the build refuses.

Each check carries its own frozen copy of the names it looks for. These tests
hold a check to the refusal it prepares for, on the spellings a deployment can
write; the entries' examples hold the sentences themselves.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from osprey.apps.contract import APP_CONTRACT, contract_violation
from osprey.cli.build_profile_document import RetiredSpellingError, refuse_retired_write_tools
from osprey.cli.build_profile_merge import _refuse_login_deployment_keys
from osprey.cli.profile_conventions import convention_selection_errors
from osprey.deployment.web_terminals.auth_credentials import retired_password_default_errors
from osprey.upgrade.stamp import DEPLOYMENT_ENTRIES
from osprey_connectors.errors import BuildProfileError
from osprey_facility.ledger import load_entry_function
from tests.upgrade.entry_steps import write_file

WRITE_TOOLS = "031-write-tools-to-server-writes"
LOGIN_KEYS = "032-target-switch-keys-to-profile"
SKILLS = "033-rule-required-skill-rename"
PASSWORDS = "034-published-password-defaults"
ORBIT_BUMP = "035-orbit-bump-app-removed"
CONTRACT = "036-app-contract-number"
ENTRIES = (WRITE_TOOLS, LOGIN_KEYS, SKILLS, PASSWORDS, ORBIT_BUMP, CONTRACT)

SECRET = "pw-of-alice-9f3c"


def _remaining(entry: str, root: Path) -> list[str]:
    left = load_entry_function(DEPLOYMENT_ENTRIES / entry / "check.py", "remaining")(root)
    assert isinstance(left, list)
    return left


@pytest.mark.parametrize("entry", ENTRIES)
def test_an_empty_directory_has_nothing_left(tmp_path: Path, entry: str) -> None:
    assert _remaining(entry, tmp_path) == []


# --------------------------------------------------------------------------- #
# 031: control_system.write_tools
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("config", "left"),
    [
        ("  control_system.write_tools: [mcp__site__push]\n", 1),
        ("  control_system: {write_tools: [mcp__site__push]}\n", 1),
        ("  control_system.write_tools: mcp__site__push\n", 1),
        ("  control_system.write_tools: []\n", 0),
        ("  control_system.write_tools:\n", 0),
        ("  control_system.write_tools: ''\n", 0),
        ("  control_system.writes: asked\n", 0),
    ],
)
def test_write_tools_are_left_where_the_build_refuses_them(
    tmp_path: Path, config: str, left: int
) -> None:
    text = f"config:\n{config}"
    write_file(tmp_path, "profile.yml", text)

    assert len(_remaining(WRITE_TOOLS, tmp_path)) == left
    if left:
        with pytest.raises(RetiredSpellingError):
            refuse_retired_write_tools(yaml.safe_load(text), "profile.yml")
    else:
        refuse_retired_write_tools(yaml.safe_load(text), "profile.yml")


def test_write_tools_merged_from_an_anchor_are_left(tmp_path: Path) -> None:
    text = (
        "shared: &gate\n  write_tools: [mcp__site__push]\n"
        "config:\n  control_system:\n    <<: *gate\n    writes: asked\n"
    )
    write_file(tmp_path, "profile.yml", text)

    [sentence] = _remaining(WRITE_TOOLS, tmp_path)

    assert "line 2" in sentence


def test_an_overlay_names_its_base_from_the_root(tmp_path: Path) -> None:
    write_file(tmp_path, "profiles/night.yml", "extends: base/night.yml\n")
    write_file(
        tmp_path, "base/night.yml", "config:\n  control_system.write_tools: [mcp__site__push]\n"
    )
    write_file(tmp_path, "unread.yml", "config:\n  control_system.write_tools: [mcp__site__push]\n")

    [sentence] = _remaining(WRITE_TOOLS, tmp_path)

    assert sentence.startswith("`base/night.yml` line 2 ")


# --------------------------------------------------------------------------- #
# 032: a login file's deployment keys
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("dotted", "value"),
    [
        ("control_system.target_switch.live_gateway_acknowledged", True),
        ("control_system.target_switch.drain_timeout_s", 30),
        ("control_system.target_switch.probe_timeout_s", 5),
        ("control_system.target_switch.probe_interval_s", 5),
        ("control_system.connector.epics.timeout", 3),
        ("modules.web_terminals.users", [{"name": "alice", "index": 0}]),
        ("modules.web_terminals.default_tier", "readonly"),
        ("modules.web_terminals.landing.notices", ["hello"]),
        ("bluesky.plan_dirs", ["plans"]),
        ("health.plugins", ["site"]),
        ("ariel.vocabulary.path", "words.yml"),
        ("claude_code.cli_version", "2.1.0"),
        ("images.tag", "v1"),
        ("system.timezone", "UTC"),
    ],
)
@pytest.mark.parametrize("nested", [False, True], ids=["dotted", "nested"])
def test_a_deployment_key_in_a_login_file_is_left(
    tmp_path: Path, dotted: str, value: object, nested: bool
) -> None:
    config: object = {dotted: value}
    if nested:
        config = value
        for part in reversed(dotted.split(".")):
            config = {part: config}
    layer = {"name": "operator", "config": config}
    write_file(tmp_path, "tiers/operator.yml", yaml.safe_dump(layer))

    [sentence] = _remaining(LOGIN_KEYS, tmp_path)

    assert f"sets `{dotted}`" in sentence
    with pytest.raises(BuildProfileError, match="which the deployment decides"):
        _refuse_login_deployment_keys(layer, "tiers/operator.yml", None)


@pytest.mark.parametrize(
    ("dotted", "value"),
    [
        ("control_system.writes", "asked"),
        ("control_system.target_switch.start", "live"),
        ("control_system.limits_checking.enabled", True),
        ("simulation.models", ["ring"]),
        ("claude_code.hooks", {}),
        ("web.panels.artifacts", True),
        ("bluesky", {}),
        ("a.key.of.nobody", 1),
    ],
)
def test_a_key_a_login_may_set_is_not_left(tmp_path: Path, dotted: str, value: object) -> None:
    layer = {"name": "operator", "config": {dotted: value}}
    write_file(tmp_path, "tiers/operator.yml", yaml.safe_dump(layer))

    assert _remaining(LOGIN_KEYS, tmp_path) == []
    _refuse_login_deployment_keys(layer, "tiers/operator.yml", None)


def test_only_login_files_are_read_for_deployment_keys(tmp_path: Path) -> None:
    for rel in ("profile.yml", "profiles/night.yml", "tiers/.draft.yml", "tiers/notes.md"):
        write_file(tmp_path, rel, "config:\n  system.timezone: UTC\n")

    assert _remaining(LOGIN_KEYS, tmp_path) == []


def test_a_broken_login_file_is_left_only_when_it_seems_to_set_a_deployment_key(
    tmp_path: Path,
) -> None:
    write_file(
        tmp_path,
        "tiers/a.yml",
        "config:\n  # system.timezone: UTC\n  control_system.writes: [asked\n",
    )
    write_file(tmp_path, "tiers/b.yml", "config:\n  system:\n    timezone: [UTC\n")

    [sentence] = _remaining(LOGIN_KEYS, tmp_path)

    assert sentence.startswith("`tiers/b.yml` is not valid YAML")


# --------------------------------------------------------------------------- #
# 033: skills that take the name of one a rule requires
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "skill",
    [
        "artifacts",
        "control-system-connections",
        "diagnose",
        "pyaml-tools",
        "reported-events",
        "test-ioc-safety",
    ],
)
def test_a_skill_that_replaces_a_required_one_is_left_until_renamed(
    tmp_path: Path, skill: str
) -> None:
    entry = f"skills/{skill}"
    write_file(tmp_path, "profile.yml", f"skills: [{entry}]\n")
    write_file(tmp_path, f"agent/skills/{skill}/SKILL.md", "text\n")

    [sentence] = _remaining(SKILLS, tmp_path)

    assert f"`{entry}`" in sentence
    [refusal] = convention_selection_errors(tmp_path, {"skills": [entry]})
    assert f"replaces OSPREY's {skill!r} skill" in refusal
    assert "Rename the directory and its entry" in refusal

    renamed = f"skills/site-{skill}"
    write_file(tmp_path, "profile.yml", f"skills: [{renamed}, {skill}]\n")
    (tmp_path / "agent/skills" / skill).rename(tmp_path / "agent" / renamed)
    assert _remaining(SKILLS, tmp_path) == []
    assert convention_selection_errors(tmp_path, {"skills": [renamed, skill]}) == []


# --------------------------------------------------------------------------- #
# 034: published passwords
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "text",
    [
        f"env:\n  defaults:\n    OSPREY_AUTH_PW_ALICE: {SECRET}\n",
        f'env: {{defaults: {{"OSPREY_AUTH_PW_ALICE": {SECRET}}}}}\n',
        f"env:\n  defaults: {{OSPREY_AUTH_PW_ALICE: {SECRET}, broken: [\n",
    ],
    ids=["block", "flow", "not-yaml"],
)
def test_a_published_password_is_left_and_its_value_never_printed(
    tmp_path: Path, text: str
) -> None:
    write_file(tmp_path, "profile.yml", text)

    [sentence] = _remaining(PASSWORDS, tmp_path)

    assert "`OSPREY_AUTH_PW_ALICE`" in sentence
    assert SECRET not in sentence


def test_the_password_check_agrees_with_the_build(tmp_path: Path) -> None:
    defaults = {"OSPREY_AUTH_PW_HASH_BOB": "x", "TZ": "UTC"}
    write_file(tmp_path, "profile.yml", yaml.safe_dump({"env": {"defaults": defaults}}))
    assert _remaining(PASSWORDS, tmp_path) == []
    assert retired_password_default_errors(defaults) == []

    defaults["OSPREY_AUTH_PW_CAROL"] = SECRET
    write_file(tmp_path, "profile.yml", yaml.safe_dump({"env": {"defaults": defaults}}))
    assert len(_remaining(PASSWORDS, tmp_path)) == 1
    assert len(retired_password_default_errors(defaults)) == 1


# --------------------------------------------------------------------------- #
# 035: the orbit bump application
# --------------------------------------------------------------------------- #


def test_the_orbit_bump_copy_and_its_entry_are_left_until_both_are_gone(tmp_path: Path) -> None:
    write_file(tmp_path, "profile.yml", "apps:\n  orbit-bump: {}\n")
    write_file(tmp_path, "apps/orbit-bump/app.yml", "name: orbit-bump\n")

    folder, entry = _remaining(ORBIT_BUMP, tmp_path)
    assert folder.startswith("`apps/orbit-bump/` ")
    assert entry.startswith("`profile.yml` line 2 ")

    write_file(tmp_path, "profile.yml", "apps: {}\n")
    (tmp_path / "apps/orbit-bump").rename(tmp_path / "apps/site-bump")
    assert _remaining(ORBIT_BUMP, tmp_path) == []


# --------------------------------------------------------------------------- #
# 036: the application contract number
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("value", [None, '"1"', "1.0", "true"])
def test_an_app_without_a_contract_number_is_left(tmp_path: Path, value: str | None) -> None:
    text = "name: notes\n" + ("" if value is None else f"contract: {value}\n")
    write_file(tmp_path, "apps/notes/app.yml", text)

    [sentence] = _remaining(CONTRACT, tmp_path)

    assert sentence.startswith("`apps/notes/app.yml` ")
    assert contract_violation(yaml.safe_load(text), app="notes", source=None) is not None


def test_a_declared_contract_is_done_whatever_its_number(tmp_path: Path) -> None:
    """A later contract is a later entry's work, so a newer app never comes back here."""
    for number in (APP_CONTRACT, 99):
        write_file(tmp_path, "apps/notes/app.yml", f"contract: {number}\nname: notes\n")
        assert _remaining(CONTRACT, tmp_path) == []


def test_only_application_directories_are_read(tmp_path: Path) -> None:
    write_file(tmp_path, "apps/__pycache__/app.yml", "name: x\n")
    write_file(tmp_path, "apps/.draft/app.yml", "name: x\n")
    write_file(tmp_path, "apps/README.md", "The applications.\n")

    assert _remaining(CONTRACT, tmp_path) == []
