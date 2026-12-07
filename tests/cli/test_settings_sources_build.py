"""Every render's ``settings-sources.json``: where each rendered key came from.

One fixture repo carries every kind of source a key can have: a bundled preset
reached through ``extends``, the root ``profile.yml``, a host variant, a login
that takes its own lists and one the deployment shares, an ``osprey set``
edit, a list several layers union into, a tool server and an artifact-server
setting. It is built for real, and each render's sources file is read back.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import yaml
from click.testing import CliRunner

from osprey.cli.build_cmd import SETTINGS_SOURCES_FILENAME
from osprey.cli.build_sources import config_leaves
from osprey.cli.derived_keys import is_derived_key
from osprey.cli.profile_conventions import RESERVED_PATH_CHANNELS
from osprey.settings_registry import registry
from tests._builds import init_project, run_build

pytestmark = pytest.mark.slow

_DENY = "claude_code.permissions.deny"
_SET_KEY = "archiver.auto_bin_points"

#: The three renders of the fixture build, relative to ``build/``.
_RENDERS = (".", "fx-narrow", "fx-shared")


def _dump(path: Path, document: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(document, sort_keys=False), encoding="utf-8")


def _inputs(repo: Path, *, second: bool) -> None:
    """Write the fixture's profile inputs; *second* changes every one of them.

    The second set states the same keys with other valid values, so a leaf
    whose rendered value moves between the two builds moved because an input
    did.
    """
    _dump(
        repo / "profile.yml",
        {
            "extends": "hello-world",
            "name": "Fixture Two" if second else "Fixture",
            "project_name": "fx",
            "provider": "cborg" if second else "anthropic",
            "model": "claude-haiku-4-5" if second else "claude-sonnet-5",
            "port_base": 21000 if second else 20000,
            "mcp_servers": {
                "lattice": {
                    "url": f"http://lattice.example.org:{8401 if second else 8400}/mcp",
                    "permissions": {"allow": ["get_orbit" if second else "get_twiss"]},
                }
            },
            "artifact_server": {"auto_launch": second},
            "config": {
                _DENY: ["Bash(mv:*)"] if second else ["Bash(rm:*)"],
                "modules.web_terminals.shared": ["shared"],
                "system.timezone": "Europe/Berlin" if second else "America/New_York",
            },
        },
    )
    _dump(
        repo / "profiles" / "lab.yml",
        {
            "config": {
                _DENY: ["Bash(cp:*)"] if second else ["Bash(dd:*)"],
                "hooks.debug": not second,
            }
        },
    )
    (repo / ".env.variant").write_text("OSPREY_PROFILE_VARIANT=lab\n", encoding="utf-8")
    _dump(
        repo / "tiers" / "narrow.yml",
        {
            "name": "Narrow Two" if second else "Narrow",
            "lists": "own",
            "config": {_DENY: ["Bash(scp:*)"] if second else ["Bash(curl:*)"]},
        },
    )
    _dump(repo / "tiers" / "shared.yml", {"name": "Shared Two" if second else "Shared"})
    edited = CliRunner().invoke(
        _cli(), ["set", "--repo", str(repo), f"config.{_SET_KEY}={700 if second else 500}"]
    )
    assert edited.exit_code == 0, edited.output


def _cli() -> Any:
    from osprey.cli.main import cli

    return cli


def _build(repo: Path) -> None:
    result = run_build(repo, "--skip-lifecycle")
    assert result.exit_code == 0, result.output


def _snapshot(repo: Path) -> dict[str, tuple[bytes, dict[str, Any]]]:
    """Each render's sources file bytes and its config leaves."""
    taken = {}
    for render in _RENDERS:
        root = repo / "build" / render
        taken[render] = (
            (root / SETTINGS_SOURCES_FILENAME).read_bytes(),
            config_leaves(yaml.safe_load((root / "config.yml").read_text(encoding="utf-8"))),
        )
    return taken


def _keys(blob: bytes) -> dict[str, list[str]]:
    document = json.loads(blob)
    assert document["schema"] == 1
    assert set(document) == {"schema", "keys"}
    return document["keys"]


@pytest.fixture(scope="module")
def built(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """The fixture built twice with one set of inputs, then once with every input changed."""
    repo = init_project(tmp_path_factory.mktemp("sources"), "hello-world", "fx")
    _inputs(repo, second=False)
    _build(repo)
    first = _snapshot(repo)
    _build(repo)
    again = _snapshot(repo)
    lines = {
        "profile": repo / "profile.yml",
        "lab": repo / "profiles" / "lab.yml",
        "narrow": repo / "tiers" / "narrow.yml",
    }
    texts = {name: path.read_text(encoding="utf-8") for name, path in lines.items()}
    _inputs(repo, second=True)
    _build(repo)
    changed = _snapshot(repo)
    return {
        "repo": repo,
        "first": first,
        "again": again,
        "changed": changed,
        "texts": texts,
    }


def _first_line(built: dict[str, Any], name: str, needle: str) -> int:
    """The 1-based line of the first line of input *name* containing *needle*."""
    for number, text in enumerate(built["texts"][name].splitlines(), start=1):
        if needle in text:
            return number
    raise AssertionError(f"{needle!r} not in {name}")


def test_every_render_holds_a_sources_file_covering_its_config(built: dict[str, Any]) -> None:
    repo = built["repo"]
    for render in _RENDERS:
        blob, leaves = built["first"][render]
        assert set(_keys(blob)) == set(leaves), render
        assert all(sources for sources in _keys(blob).values())
    # A render's container copy is a whole render, and carries its file.
    assert (repo / "build" / ".image" / "fx" / "build" / SETTINGS_SOURCES_FILENAME).is_file()


def test_the_sources_file_holds_no_values(built: dict[str, Any]) -> None:
    blob, leaves = built["first"]["."]
    text = blob.decode("utf-8")
    assert "America/New_York" not in text
    assert "lattice.example.org" not in text
    assert "Bash(rm:*)" not in text
    assert str(built["repo"]) not in text
    assert leaves["system.timezone"] == "America/New_York"


def test_the_same_inputs_give_the_same_bytes(built: dict[str, Any]) -> None:
    for render in _RENDERS:
        assert built["first"][render][0] == built["again"][render][0], render


def test_the_manifest_checksums_the_sources_file(built: dict[str, Any]) -> None:
    manifest = json.loads(
        (built["repo"] / "build" / ".osprey-manifest.json").read_text(encoding="utf-8")
    )
    assert SETTINGS_SOURCES_FILENAME in manifest["file_checksums"]


def test_each_key_names_where_it_came_from(built: dict[str, Any]) -> None:
    keys = _keys(built["first"]["."][0])
    profile = lambda needle: f"profile.yml:{_first_line(built, 'profile', needle)}"  # noqa: E731

    # A key the preset alone states.
    assert keys["archiver.type"] == ["preset:hello-world"]
    # A key the root profile states, and one `osprey set` wrote there.
    assert keys["modules.web_terminals.shared"] == [profile("modules.web_terminals.shared")]
    assert keys[_SET_KEY] == [profile(_SET_KEY)]
    # A key the host variant states over the profile's.
    assert keys["hooks.debug"] == [f"profiles/lab.yml:{_first_line(built, 'lab', 'hooks.debug')}"]
    # A list the profile and the variant union into, in merge order.
    assert keys[_DENY] == [
        profile(_DENY),
        f"profiles/lab.yml:{_first_line(built, 'lab', _DENY)}",
    ]
    # The tool server and the artifact-server setting, each from its field.
    servers = f"derived:mcp_servers@{profile('mcp_servers:')}"
    assert keys["claude_code.servers.lattice.url"] == [servers]
    assert keys["artifact_server.auto_launch"] == [
        f"derived:artifact_server@{profile('artifact_server:')}"
    ]


def test_a_derived_key_names_its_profile_fields_line(built: dict[str, Any]) -> None:
    keys = _keys(built["first"]["."][0])
    profile = lambda needle: f"profile.yml:{_first_line(built, 'profile', needle)}"  # noqa: E731

    assert keys["claude_code.provider"] == [f"derived:provider@{profile('provider:')}"]
    assert keys["claude_code.default_model"] == [f"derived:model@{profile('model:')}"]
    assert keys["project_name"] == [f"derived:project_name@{profile('project_name:')}"]
    assert keys["artifact_server.port"] == [f"derived:port_base@{profile('port_base:')}"]
    # Every leaf at or under a derived key the render carries is derived.
    carried = {key: keys[key] for key in keys if is_derived_key(key)}
    assert {key for key in registry().derived_key_phrases() if key in keys} <= set(carried)
    assert all(sources[0].startswith("derived:") for sources in carried.values()), carried


def test_a_lists_own_login_names_its_file_and_the_unioned_host_list(
    built: dict[str, Any],
) -> None:
    keys = _keys(built["first"]["fx-narrow"][0])

    assert keys[_DENY] == [
        f"profile.yml:{_first_line(built, 'profile', _DENY)}",
        f"profiles/lab.yml:{_first_line(built, 'lab', _DENY)}",
        f"tiers/narrow.yml:{_first_line(built, 'narrow', _DENY)}",
    ]
    assert keys[_SET_KEY] == [f"profile.yml:{_first_line(built, 'profile', _SET_KEY)}"]


def test_a_shared_login_names_the_seal_for_what_it_pins(built: dict[str, Any]) -> None:
    keys = _keys(built["first"]["fx-shared"][0])

    assert keys["control_system.writes"] == ["derived:login-seal"]
    assert keys["web.config_panel.enabled"] == ["derived:login-seal"]


def test_no_changed_or_derived_leaf_is_labelled_default(built: dict[str, Any]) -> None:
    """With every profile input changed, a leaf whose value moved is never ``default``.

    So a writer that sets a key and records nothing — in the template or
    after it — fails here, and so does a derived key left unattributed.
    """
    offenders: dict[str, list[str]] = {}
    for render in _RENDERS:
        first_blob, first_leaves = built["first"][render]
        changed_blob, changed_leaves = built["changed"][render]
        for blob, leaves, other in (
            (first_blob, first_leaves, changed_leaves),
            (changed_blob, changed_leaves, first_leaves),
        ):
            for key, sources in _keys(blob).items():
                if "default" not in sources:
                    continue
                moved = key not in other or other[key] != leaves[key]
                if moved or is_derived_key(key):
                    offenders.setdefault(render, []).append(key)
    assert not offenders, offenders


def test_the_sources_file_is_a_build_owned_path() -> None:
    assert "build" in RESERVED_PATH_CHANNELS[SETTINGS_SOURCES_FILENAME]
