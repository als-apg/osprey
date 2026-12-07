"""A profile that still uses a retired spelling is refused, naming the fix.

Each retired spelling is refused where the build reads it: the roster keys,
the write-posture keys and a governed tool's ``approval.tools`` policy at the
single profile parse point, the ``personas/`` directory where a profile root
resolves, a ``type: apps`` landing section in the web-terminal lint, and the
facility write spellings in the deploy-aware lint and the server loader. The
error names the key and what is spelled in its place, and ends with the fix:
``osprey init --revalidate`` where that command rewrites the spelling, the edit
to make by hand where it does not.

The previous release's repo, which spells most of them, is refused by
``osprey validate`` and ``osprey build``, revalidated, and then validates.
"""

from __future__ import annotations

import textwrap
from pathlib import Path

import pytest
from click.testing import CliRunner

from osprey.cli.build_profile_deploy import deploy_aware_config_errors
from osprey.cli.build_profile_document import _parse_profile_document, governed_policy_tools
from osprey.cli.build_profile_load import _parse_profile
from osprey.cli.build_profile_resolve import resolve_build_profile
from osprey.cli.build_profile_schema import McpServerDef
from osprey.cli.profile_root import resolve_profile_root
from osprey.deployment.web_terminals.lint import _check_landing_group_types
from osprey.registry.mcp import _custom_server_from_spec
from osprey_connectors.errors import BuildProfileError

_REVALIDATE = "Run `osprey init --revalidate`"


def _parse(text: str) -> None:
    _parse_profile_document(textwrap.dedent(text), "profile.yml")


# ── Rewritten by `osprey init --revalidate` ─────────────────────────────────


@pytest.mark.parametrize(
    ("text", "old", "new"),
    [
        (
            "config:\n  modules.web_terminals.default_persona: operator\n",
            "modules.web_terminals.default_persona",
            "modules.web_terminals.default_tier",
        ),
        (
            "config:\n  modules:\n    web_terminals:\n      users:\n"
            "        - {name: ada, persona: operator}\n",
            "modules.web_terminals.users[].persona",
            "modules.web_terminals.users[].tier",
        ),
        (
            "config:\n  modules.web_terminals.authorization.roles.ops.persona: operator\n",
            "modules.web_terminals.authorization.roles.<role>.persona",
            "modules.web_terminals.authorization.roles.<role>.tier",
        ),
        (
            "config:\n  modules.web_terminals.personas:\n    operator: {image: x}\n",
            "modules.web_terminals.personas",
            "tiers/<name>.yml",
        ),
        (
            "config:\n  control_system.writes_enabled: true\n",
            "control_system.writes_enabled",
            "control_system.writes",
        ),
        (
            "config:\n  control_system:\n    connector:\n      epics:\n"
            "        writes_enabled: false\n",
            "control_system.connector.epics.writes_enabled",
            "control_system.writes",
        ),
    ],
    ids=["default-tier", "user-tier", "role-tier", "catalog", "flat-writes", "per-type-writes"],
)
def test_a_retired_profile_key_is_refused_naming_its_successor_and_revalidate(
    text: str, old: str, new: str
) -> None:
    with pytest.raises(BuildProfileError) as refused:
        _parse(text)

    message = str(refused.value)
    assert "profile.yml" in message
    assert f"`{old}`" in message
    assert new in message
    assert message.rstrip(".").endswith(_REVALIDATE + " to rewrite it")


def test_a_governed_tools_approval_policy_is_refused_naming_the_slider() -> None:
    tool = sorted(governed_policy_tools({}))[0]

    with pytest.raises(BuildProfileError) as refused:
        _parse(f"config:\n  approval.tools.{tool}: always\n")

    message = str(refused.value)
    assert f"`approval.tools.{tool}`" in message
    assert "slider" in message
    assert message.rstrip(".").endswith(_REVALIDATE + " to drop it")


def test_an_ungoverned_tools_approval_policy_still_parses() -> None:
    _parse("config:\n  approval.tools.entry_create: always\n")


def test_the_tier_spelling_parses() -> None:
    _parse(
        """
        config:
          control_system.writes: asked
          modules.web_terminals.default_tier: operator
        """
    )


def test_a_file_in_the_retired_layer_directory_is_refused(tmp_path: Path) -> None:
    (tmp_path / "profile.yml").write_text("name: t\n", encoding="utf-8")
    layer = tmp_path / "personas" / "operator.yml"
    layer.parent.mkdir()
    layer.write_text("config: {}\n", encoding="utf-8")

    with pytest.raises(BuildProfileError) as refused:
        resolve_profile_root(layer)

    message = str(refused.value)
    assert "personas/" in message
    assert "tiers/" in message
    assert _REVALIDATE in message


def test_a_root_beside_the_retired_layer_directory_is_refused(tmp_path: Path) -> None:
    (tmp_path / "profile.yml").write_text("name: t\n", encoding="utf-8")
    (tmp_path / "personas").mkdir()
    (tmp_path / "personas" / "operator.yml").write_text("config: {}\n", encoding="utf-8")

    with pytest.raises(BuildProfileError, match="personas/"):
        resolve_profile_root(tmp_path / "profile.yml")


def test_a_landing_section_of_type_apps_is_an_error() -> None:
    (finding,) = _check_landing_group_types({"landing": {"groups": [{"type": "apps"}]}})

    assert finding.severity == "error"
    assert "`type: apps`" in finding.message
    assert "`type: shared`" in finding.message
    assert finding.message.rstrip(".").endswith(_REVALIDATE + " to rewrite it")


# ── Changed by hand ─────────────────────────────────────────────────────────


def _declaring(ask: tuple[str, ...] = (), writes: tuple[str, ...] = ()) -> McpServerDef:
    perms = {"ask": list(ask)} if ask else {}
    return McpServerDef(command="run-it", permissions=perms, writes=list(writes))


def test_an_undeclared_write_looking_tool_is_an_error_naming_the_list() -> None:
    servers = {"magnets": _declaring(ask=("mcp__magnets__ramp",), writes=("set_value",))}

    (error,) = [
        e
        for e in deploy_aware_config_errors(None, {}, mcp_servers=servers)
        if "mcp_servers.magnets" in e
    ]

    assert "`ramp`" in error
    assert "add it to mcp_servers.magnets.writes" in error.lower()
    assert "revalidate" not in error


def test_control_system_write_tools_is_an_error_naming_the_per_server_list() -> None:
    config = {"control_system": {"write_tools": ["mcp__magnets__ramp"]}}

    (error,) = [
        e for e in deploy_aware_config_errors(None, config) if "control_system.write_tools" in e
    ]

    assert "`mcp__magnets__ramp`" in error
    assert "mcp_servers.<server>.writes" in error
    assert "revalidate" not in error


def test_an_unknown_per_server_key_is_refused_naming_the_known_keys() -> None:
    raw = {"name": "t", "mcp_servers": {"facility": {"url": "http://f:9000/mcp", "write": []}}}

    with pytest.raises(BuildProfileError) as refused:
        _parse_profile(raw)

    message = str(refused.value)
    assert "'facility'" in message
    assert "'write'" in message
    assert "did you mean 'writes'" in message
    assert "revalidate" not in message


def test_an_unknown_hook_preset_is_refused_by_the_loader_and_the_registry() -> None:
    spec = {"url": "http://f:9000/mcp", "hooks": {"pre_tool_use": ["approval", "bogus"]}}

    with pytest.raises(BuildProfileError) as refused:
        _parse_profile({"name": "t", "mcp_servers": {"facility": spec}})
    assert "Known presets" in str(refused.value)
    assert "revalidate" not in str(refused.value)

    with pytest.raises(ValueError, match="facility"):
        _custom_server_from_spec("facility", spec)


@pytest.mark.parametrize(
    "presets",
    [["writes_check"], ["writes_check", "approval"], ["approval", "writes_check"]],
)
@pytest.mark.parametrize("writes", [None, ["set_mode"]])
def test_the_whole_server_writes_check_preset_is_refused_by_the_loader_and_the_registry(
    presets: list[str], writes: list[str] | None
) -> None:
    """Fixed by hand: only the author knows which of the server's tools write."""
    spec: dict = {"url": "http://f:9000/mcp", "hooks": {"pre_tool_use": presets}}
    if writes is not None:
        spec["writes"] = writes

    with pytest.raises(BuildProfileError) as refused:
        _parse_profile({"name": "t", "mcp_servers": {"facility": spec}})
    message = str(refused.value)
    assert "MCP server 'facility'" in message
    assert "'writes_check'" in message
    assert "declare `writes:` with the tools that write" in message
    assert "drop" in message
    assert "revalidate" not in message

    with pytest.raises(ValueError) as registry:
        _custom_server_from_spec("facility", spec)
    assert str(registry.value) == message


# ── The previous release's repo: refused, revalidated, then clean ───────────


def test_the_previous_release_repo_is_refused_then_revalidated_then_loads(
    tmp_path: Path,
) -> None:
    from osprey.cli.build_cmd import build
    from osprey.cli.validate_cmd import validate
    from tests.cli.test_init_revalidate import _previous_release_repo, _revalidate

    root = _previous_release_repo(tmp_path / "als-exemplar")
    runner = CliRunner()

    refused = runner.invoke(validate, ["--repo", str(root)])
    assert refused.exit_code != 0
    assert "osprey init --revalidate" in refused.output

    built = runner.invoke(build, ["--repo", str(root), "--skip-deps", "--skip-lifecycle"])
    assert built.exit_code != 0
    assert "osprey init --revalidate" in built.output

    assert _revalidate(root).exit_code == 0

    for path in (root / "profile.yml", *sorted((root / "tiers").glob("*.yml"))):
        resolve_build_profile(path, None)


def test_each_spelling_revalidate_rewrites_is_refused_and_then_loads(tmp_path: Path) -> None:
    """The rewrite reaches a profile the parse point refuses, one spelling at a time."""
    from osprey.cli.build_profile_document import _read_profile_document
    from osprey.cli.init_revalidate import revalidate_repo
    from tests.cli.test_init_revalidate import _previous_release_repo

    root = _previous_release_repo(tmp_path / "als-exemplar")
    revalidate_repo(root)
    profile = root / "profile.yml"
    clean = profile.read_text(encoding="utf-8")
    tool = sorted(governed_policy_tools({}))[0]

    for current, retired in (
        ("    default_tier: readonly", "    default_persona: readonly"),
        ("  control_system.writes: allowed\n", "  control_system.writes_enabled: true\n"),
        (
            "  approval.tools.entry_create: always\n",
            f"  approval.tools.entry_create: always\n  approval.tools.{tool}: always\n",
        ),
    ):
        assert clean.count(current) == 1, current
        profile.write_text(clean.replace(current, retired), encoding="utf-8")
        with pytest.raises(BuildProfileError, match="osprey init --revalidate"):
            _read_profile_document(profile)

        revalidate_repo(root)
        _read_profile_document(profile)
        assert profile.read_text(encoding="utf-8") == clean
