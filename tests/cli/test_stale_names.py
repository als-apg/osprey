"""``osprey validate`` and ``osprey build`` name what the installed OSPREY does not have.

What counts as a missing import is held by ``tests/apps/test_missing_imports.py``, and
the framework's tool names by ``tests/registry/test_tool_classification_drift.py``.
Here: which files and lists are read, what stays silent, and that no exit code changes.
"""

from __future__ import annotations

import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import yaml
from click.testing import CliRunner

from osprey.cli.build_profile_presets import list_presets
from osprey.cli.init_cmd import init
from osprey.cli.stale_names import import_warnings, tool_name_warnings
from osprey.cli.validate_cmd import validate
from tests.apps._contract import CONTRACT
from tests.cli._lifecycle_build import invoke_build

STALE_IMPORT = "from osprey_connectors.errors import NoSuchError\n"
NO_TOOL = "a tool the installed OSPREY does not have"
NO_SERVER = "a tool of a server neither the installed OSPREY nor this deployment has"


@pytest.fixture(scope="module")
def materialized(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    """Each bundled preset as ``osprey init`` writes it, by name."""
    base = tmp_path_factory.mktemp("stale-names")
    for preset in list_presets():
        result = CliRunner().invoke(init, [str(base / preset), "--preset", preset, "--no-git"])
        assert result.exit_code == 0, result.output
    return {preset: base / preset for preset in list_presets()}


@pytest.fixture
def demo(materialized: dict[str, Path], tmp_path: Path) -> Path:
    target = tmp_path / "deployment"
    shutil.copytree(materialized["demo"], target)
    return target


def _edit(path: Path, change: Callable[[dict[str, Any]], None]) -> None:
    document = yaml.safe_load(path.read_text(encoding="utf-8"))
    change(document)
    path.write_text(yaml.safe_dump(document, sort_keys=False), encoding="utf-8")


def _configure(path: Path, **config: Any) -> None:
    """Set ``config:`` keys, ``__`` in a keyword standing for a dot."""
    keys = {key.replace("__", "."): value for key, value in config.items()}
    _edit(path, lambda document: document.setdefault("config", {}).update(keys))


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _agent(path: Path, tools: str) -> None:
    _write(path, f"---\nname: {path.stem}\ndescription: Looks.\ntools: {tools}\n---\nLook.\n")


def _app(repo: Path) -> None:
    """An application ``knob`` whose package imports a name OSPREY does not have."""
    directory = repo / "apps" / "knob"
    _write(
        directory / "app.yml",
        f"contract: {CONTRACT}\nname: knob\ncontainers:\n  knob-service:\n    runtime: osprey\n"
        "    command: [python, -m, server]\n    health: /health\n",
    )
    _write(directory / "knob_app" / "__init__.py", "")
    _write(directory / "knob_app" / "server.py", STALE_IMPORT)
    _edit(repo / "profile.yml", lambda doc: doc.setdefault("apps", {}).update(knob={}))


# --- the two commands -----------------------------------------------------------------


def test_validate_reports_one_stale_name_of_each_kind_and_still_passes(demo: Path) -> None:
    _app(demo)
    _write(demo / "agent" / "hooks" / "look.py", "import os\n\n" + STALE_IMPORT)
    _agent(demo / "agent" / "agents" / "looker.md", "Read, mcp__controls__no_such_agent_tool")
    _configure(
        demo / "profile.yml",
        **{
            "claude_code__permissions__allow": ["WebSearch", "mcp__controls__no_such_allowed"],
            "claude_code__permissions__ask": ["mcp__no_such_server__read"],
            "approval__tools__no_such_policy": "always",
            "claude_code__hooks__PreToolUse": [
                {"hook": "look.py", "matcher": "mcp__controls__no_such_matched"}
            ],
        },
    )
    _edit(
        demo / "triggers.yml",
        lambda doc: doc["triggers"][0]["action"].update(
            allowed_tools=["Read", "mcp__ariel__no_such_job_tool"]
        ),
    )
    trigger = yaml.safe_load((demo / "triggers.yml").read_text(encoding="utf-8"))["triggers"][0]

    result = CliRunner().invoke(validate, ["--repo", str(demo)])

    assert result.exit_code == 0, result.output
    assert "Profile is valid" in result.output
    for location, sentence in (
        (
            "agent/hooks/look.py:3: ",
            "imports `NoSuchError` from `osprey_connectors.errors`, which the installed OSPREY "
            "does not have.",
        ),
        (
            "apps/knob/knob_app/server.py:1: ",
            "imports `NoSuchError` from `osprey_connectors.errors`, which the installed OSPREY "
            "does not have.",
        ),
        (
            "profile.yml:",
            f"`claude_code.permissions.allow` names `mcp__controls__no_such_allowed`, {NO_TOOL}.",
        ),
        (
            "profile.yml:",
            f"`claude_code.permissions.ask` names `mcp__no_such_server__read`, {NO_SERVER}.",
        ),
        (
            "profile.yml:",
            f"`claude_code.hooks.PreToolUse` names `mcp__controls__no_such_matched`, {NO_TOOL}.",
        ),
        (
            "profile.yml:",
            f"`approval.tools` names `no_such_policy`, {NO_TOOL} and no server of this "
            "deployment lists.",
        ),
        (
            "triggers.yml: ",
            f"`allowed_tools` of trigger `{trigger['name']}` names "
            f"`mcp__ariel__no_such_job_tool`, {NO_TOOL}.",
        ),
        (
            "agent/agents/looker.md: ",
            f"`tools` names `mcp__controls__no_such_agent_tool`, {NO_TOOL}.",
        ),
    ):
        lines = [line for line in result.output.splitlines() if sentence in line]
        assert any(line.strip().startswith(f"⚠ {location}") for line in lines), (
            f"{location}{sentence}\n{result.output}"
        )
    assert result.output.count("does not have") + result.output.count(NO_SERVER) == 8


def test_build_warns_and_leaves_an_applications_import_to_its_refusal(
    lifecycle_repo: Path,
) -> None:
    _app(lifecycle_repo)
    _write(lifecycle_repo / "agent" / "hooks" / "look.py", STALE_IMPORT)
    _configure(
        lifecycle_repo / "profile.yml",
        claude_code__permissions__allow=["mcp__controls__no_such_tool"],
    )

    result = invoke_build(lifecycle_repo)

    assert "⚠ agent/hooks/look.py:1: imports `NoSuchError`" in result.output
    assert f"names `mcp__controls__no_such_tool`, {NO_TOOL}." in result.output
    assert "⚠ apps/knob" not in result.output
    assert result.exit_code != 0  # the application's own refusal


def test_build_with_a_stale_permission_still_builds(lifecycle_repo: Path) -> None:
    _configure(
        lifecycle_repo / "profile.yml",
        claude_code__permissions__deny=["mcp__controls__no_such_tool"],
    )

    result = invoke_build(lifecycle_repo)

    assert result.exit_code == 0, result.output
    assert f"names `mcp__controls__no_such_tool`, {NO_TOOL}." in result.output


@pytest.mark.parametrize("preset", list_presets())
def test_a_bundled_preset_is_silent(preset: str, materialized: dict[str, Path]) -> None:
    root = materialized[preset]

    assert import_warnings(root, apps=True) == []
    assert tool_name_warnings(root) == []


# --- which Python files are read ------------------------------------------------------


def test_the_import_check_reads_only_the_repositorys_own_files(tmp_path: Path) -> None:
    for name in (
        "a.py",
        "apps/knob/tests/test_knob.py",
        "facility/build/plans.py",
        # not read
        "build/a.py",
        "var/a.py",
        "ops/services/thing/a.py",
        ".hidden/a.py",
        "web/node_modules/pkg/a.py",
        "env/lib/a.py",
        "conda/lib/a.py",
    ):
        _write(tmp_path / name, STALE_IMPORT)
    _write(tmp_path / "env" / "pyvenv.cfg", "")
    (tmp_path / "conda" / "conda-meta").mkdir()

    def files(*, apps: bool) -> list[str]:
        return [warning.split(":")[0] for warning in import_warnings(tmp_path, apps=apps)]

    assert files(apps=True) == ["a.py", "apps/knob/tests/test_knob.py", "facility/build/plans.py"]
    assert files(apps=False) == ["a.py", "facility/build/plans.py"]


def test_a_missing_module_is_named_alone(tmp_path: Path) -> None:
    _write(tmp_path / "a.py", "import osprey.no_such_module\n")

    assert import_warnings(tmp_path, apps=True) == [
        "a.py:1: imports `osprey.no_such_module`, which the installed OSPREY does not have."
    ]


# --- which tool names are left alone --------------------------------------------------


def test_names_the_check_cannot_judge_are_silent(demo: Path) -> None:
    _edit(
        demo / "profile.yml",
        lambda doc: doc.update(
            mcp_servers={"beamline": {"command": "beamline", "permissions": {"allow": ["look"]}}}
        ),
    )
    _write(demo / "agent" / "hooks" / "look.py", "")
    _configure(
        demo / "profile.yml",
        **{
            "claude_code__servers__ariel__enabled": False,
            "claude_code__permissions__allow": [
                "WebSearch",
                "mcp__ariel__entry_get",
                "mcp__ariel__*",
                "mcp__beamline__anything",
                "mcp__panel-builder__anything",
                "mcp__plugin_browser_browser__click",
            ],
            "claude_code__permissions__deny": [
                "mcp__no_such_server__read",
                "mcp__osprey_workspace__setup_patch",
            ],
            "claude_code__hooks__PreToolUse": [
                {"hook": "look.py", "matcher": "mcp__no_such_server__.*"},
                {"hook": "look.py", "matcher": "mcp__controls__no_such_a|mcp__controls__no_such_b"},
            ],
            "approval__tools__look": "always",
            "approval__tools__propose_panel": "always",
        },
    )

    assert tool_name_warnings(demo) == []


def test_an_approval_key_is_silent_when_a_server_lists_no_tools(demo: Path) -> None:
    _configure(demo / "profile.yml", approval__tools__maybe_theirs="always")
    assert len(tool_name_warnings(demo)) == 1

    _edit(
        demo / "profile.yml",
        lambda doc: doc.update(mcp_servers={"beamline": {"command": "beamline"}}),
    )
    assert tool_name_warnings(demo) == []


def test_a_login_files_own_name_is_given_with_its_file_and_an_inherited_one_once(
    demo: Path,
) -> None:
    _configure(
        demo / "profile.yml", claude_code__permissions__allow=["mcp__controls__no_such_shared"]
    )
    _configure(
        demo / "tiers" / "readonly.yml",
        claude_code__permissions__allow=["mcp__controls__no_such_own"],
    )

    shared, own = tool_name_warnings(demo)

    assert shared.startswith("profile.yml:") and "no_such_shared" in shared
    assert own.startswith("tiers/readonly.yml:") and "no_such_own" in own


def test_a_nested_spelling_is_read(demo: Path) -> None:
    def nest(document: dict[str, Any]) -> None:
        denied = document["config"].pop("claude_code.permissions.deny")
        document["config"]["claude_code.permissions"] = {
            "deny": denied,
            "allow": ["mcp__controls__no_such_tool"],
        }

    _edit(demo / "profile.yml", nest)

    (warning,) = tool_name_warnings(demo)

    assert warning.startswith("profile.yml:") and "no_such_tool" in warning


def test_a_host_variants_name_is_given_with_the_variants_file(demo: Path) -> None:
    variant = demo / "profiles" / "teststand.yml"
    _write(
        variant,
        "config:\n  claude_code.permissions.allow: [mcp__controls__no_such_tool]\n",
    )

    assert tool_name_warnings(demo) == []
    (warning,) = tool_name_warnings(demo, (variant,))

    assert warning.startswith("profiles/teststand.yml:2: ")
