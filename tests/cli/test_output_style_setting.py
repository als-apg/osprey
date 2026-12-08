"""``settings.json``'s ``outputStyle`` names a style the render holds, by its name.

Claude Code selects an output style by the ``name`` in the style file's
frontmatter. A path, or any other value, is no error: the session silently
runs in the default style. So the setting is read from the styles the render
wrote, and a render that holds none states no key.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from osprey.cli.templates.claude_code import active_output_style, output_style_name
from osprey.cli.templates.manager import TemplateManager
from osprey.cli.templates.manifest import load_template_manifest
from tests._preset_data import create_project_as_built

_STYLES = Path(".claude") / "output-styles"


def _frontmatter_name(style_file: Path) -> str:
    """The ``name`` a style file declares, read independently of the code under test."""
    _, block, _ = style_file.read_text(encoding="utf-8").split("---\n", 2)
    return yaml.safe_load(block)["name"]


def _settings(project_dir: Path) -> dict:
    return json.loads((project_dir / ".claude" / "settings.json").read_text(encoding="utf-8"))


@pytest.fixture
def project(tmp_path):
    manager = TemplateManager()
    project_dir = create_project_as_built(
        manager,
        project_name="style-test",
        output_dir=tmp_path,
        data_bundle="demo",
        context={"channel_finder_mode": "hierarchical"},
    )
    return manager, project_dir


def test_setting_is_the_name_of_a_rendered_style(project):
    _, project_dir = project
    rendered = sorted((project_dir / _STYLES).glob("*.md"))
    assert rendered, "the demo preset renders an output style"

    value = _settings(project_dir)["outputStyle"]

    assert value in {_frontmatter_name(path) for path in rendered}
    assert "/" not in value and not value.endswith(".md")


def test_a_deployments_own_style_is_the_active_one(project):
    manager, project_dir = project
    (project_dir / _STYLES / "terse.md").write_text(
        "---\nname: Terse Operator\ndescription: short answers\n---\n\nBe brief.\n",
        encoding="utf-8",
    )

    manager.regenerate_claude_code(project_dir)

    assert _settings(project_dir)["outputStyle"] == "Terse Operator"


def test_a_render_with_no_style_states_no_setting(project):
    manager, project_dir = project
    manifest_path = project_dir / ".osprey-manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    artifacts = load_template_manifest("demo")["artifacts"]
    manifest["artifacts"] = {**artifacts, "output_styles": []}
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    manager.regenerate_claude_code(project_dir)

    assert not list((project_dir / _STYLES).glob("*.md"))
    assert "outputStyle" not in _settings(project_dir)


def test_a_dry_run_sees_the_deployments_own_style(project):
    """The dry run's comparison render keeps the profile's style, so it reports
    no change for a project a real regen would leave as it is."""
    manager, project_dir = project
    (project_dir / _STYLES / "terse.md").write_text(
        "---\nname: Terse Operator\n---\n\nBe brief.\n", encoding="utf-8"
    )
    manager.regenerate_claude_code(project_dir)

    preview = manager.regenerate_claude_code(project_dir, dry_run=True)

    assert ".claude/settings.json" not in preview["changed"]
    assert ".claude/output-styles/terse.md" not in preview["changed"]


def test_a_style_without_a_name_is_known_by_its_file_stem(tmp_path):
    style = tmp_path / _STYLES / "plain.md"
    style.parent.mkdir(parents=True)
    style.write_text("---\ndescription: no name here\n---\n\nText.\n", encoding="utf-8")

    assert output_style_name(style) == "plain"
    assert active_output_style(tmp_path) == "plain"


def test_no_styles_directory_means_no_active_style(tmp_path):
    assert active_output_style(tmp_path) is None
