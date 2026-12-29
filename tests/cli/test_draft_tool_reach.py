"""Where the settings-draft tool reaches: every container render, and no host render.

Two small deployments, ``hello-world`` and the two-person fixture over it, are made
and built twice, host pinned as the person-layer golden pins it: once as shipped,
and once with the tool's allow row withheld from every render. The two trees then
differ only in each image render's ``.claude/settings.json`` (and the manifest
digest of that file), each by the one allow row, so a host render is
byte-identical and nothing else of the build moves. Where the row lands is also
read off the demo preset. The tool gets no ask row and no deny entry anywhere,
and joins neither the deployment-edit doors nor the protected set;
``setup_patch`` keeps both.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from osprey.registry import mcp as registry_mcp
from osprey.registry.mcp import OptionalTool
from tests._builds import BuiltProject
from tests.cli.test_person_layer_baseline import FIXTURE, make_deployment, tree_digests

pytestmark = pytest.mark.slow

TOOL = "draft_setting_change"
ROW = f"mcp__osprey_workspace__{TOOL}"
DEPLOYMENTS = ("hello-world", FIXTURE)


def _settings(repo: Path) -> dict[str, dict]:
    """Every rendered ``.claude/settings.json`` of the build, by path, the repo path as ``<repo>``."""
    build = repo / "build"
    return {
        str(path.relative_to(build)): json.loads(
            path.read_text().replace(str(repo.resolve()), "<repo>").replace(str(repo), "<repo>")
        )
        for path in sorted(build.rglob(".claude/settings.json"))
    }


def _is_image(path: str) -> bool:
    return path.startswith(".image/")


@pytest.fixture(scope="module", params=DEPLOYMENTS)
def built(request, tmp_path_factory) -> tuple[Path, Path]:
    """The deployment built as shipped, and built with the tool's row withheld."""
    deployment = request.param
    shipped = make_deployment(tmp_path_factory.mktemp(f"reach-{deployment}"), deployment)
    workspace = registry_mcp.FRAMEWORK_SERVERS["osprey_workspace"]
    with pytest.MonkeyPatch.context() as patch:
        patch.setitem(workspace.optional_tools, TOOL, OptionalTool("no-such-ctx-key"))
        withheld = make_deployment(tmp_path_factory.mktemp(f"reach-{deployment}-off"), deployment)
    return shipped, withheld


def _assert_every_container_render_allows_the_tool(shipped: Path) -> None:
    renders = _settings(shipped)
    images = [path for path in renders if _is_image(path)]
    assert images, "the deployment renders no image"
    for path in images:
        permissions = renders[path]["permissions"]
        assert permissions["allow"].count(ROW) == 1, path
        assert ROW not in permissions.get("deny", []), path
        assert ROW not in permissions.get("ask", []), path


def _assert_no_host_render_has_the_row(shipped: Path) -> None:
    for path, settings in _settings(shipped).items():
        if _is_image(path):
            continue
        permissions = settings["permissions"]
        for kind in ("allow", "ask", "deny"):
            assert ROW not in permissions.get(kind, []), (path, kind)


def test_every_container_render_allows_the_tool_and_never_denies_or_asks(built):
    _assert_every_container_render_allows_the_tool(built[0])


def test_a_host_render_has_neither_row(built):
    _assert_no_host_render_has_the_row(built[0])


def test_every_demo_container_render_allows_the_tool_and_never_denies_or_asks(
    built_demo: BuiltProject,
):
    _assert_every_container_render_allows_the_tool(built_demo.repo)


def test_a_demo_host_render_has_neither_row(built_demo: BuiltProject):
    _assert_no_host_render_has_the_row(built_demo.repo)


def test_the_build_moves_only_by_the_one_allow_row(built):
    shipped, withheld = built
    on, off = tree_digests(shipped), tree_digests(withheld)
    assert set(on) == set(off)
    moved = {path for path in on if on[path] != off[path]}
    assert moved, "the tool's row moved nothing"
    for path in moved:
        assert _is_image(path), path
        assert path.endswith((".claude/settings.json", ".osprey-manifest.json")), path
    on_settings, off_settings = _settings(shipped), _settings(withheld)
    for path in on_settings:
        if not _is_image(path):
            assert on_settings[path] == off_settings[path], path
            continue
        with_row = on_settings[path]
        allow = with_row["permissions"]["allow"]
        assert [row for row in allow if row != ROW] == off_settings[path]["permissions"]["allow"]
        assert allow.count(ROW) == 1
        rest_on = {k: v for k, v in with_row["permissions"].items() if k != "allow"}
        rest_off = {k: v for k, v in off_settings[path]["permissions"].items() if k != "allow"}
        assert rest_on == rest_off
        assert {k: v for k, v in with_row.items() if k != "permissions"} == {
            k: v for k, v in off_settings[path].items() if k != "permissions"
        }


def test_the_tool_has_no_ask_row_and_no_hook_rule():
    workspace = registry_mcp.FRAMEWORK_SERVERS["osprey_workspace"]
    assert TOOL in workspace.permissions_allow
    assert TOOL not in workspace.permissions_ask
    assert workspace.optional_tools[TOOL] == OptionalTool("settings_draft_offered")
    assert not any(ROW == rule.matcher for rule in workspace.hooks_pre)
    # setup_patch keeps its ask row and its approval rule.
    assert "setup_patch" in workspace.permissions_ask
    assert any(rule.matcher == "mcp__osprey_workspace__setup_patch" for rule in workspace.hooks_pre)


def test_the_tool_is_no_deployment_edit_door_and_not_protected():
    from osprey.audit.protected import PROTECTED_SURFACES
    from osprey.deployment.web_terminals.roster import DEPLOYMENT_EDIT_DOORS, SETUP_PATCH_TOOL

    closers = {door.closed for door in DEPLOYMENT_EDIT_DOORS}
    assert SETUP_PATCH_TOOL in closers
    assert not any(TOOL in str(closer) for closer in closers)
    assert not any(TOOL in surface for surface in PROTECTED_SURFACES)
