"""A ring keeps exactly the agent text, roster and facts page it renders today.

``tests/fixtures/ring_baseline/`` holds what the phase base rendered:

- ``rings_only/``: the demo bundle rendered serving only its rings, ``BR`` and
  ``SR``: the pyat-specialist agent file, the ``## Agents`` roster of CLAUDE.md
  and the facts page. The current tree must reproduce each byte for byte; the
  one allowed difference is the facts page's ``schema:`` header line, whose
  version the facts schema bump moves.
- ``mixed/``: every ring recipe block of the pyat-specialist text of the demo
  render, which serves the single-pass lines ``BTS`` and ``LTB`` beside the
  rings. Each block must appear byte for byte in the current mixed render;
  anything the single-pass work adds lies outside these blocks.

A ring's rendering changing is a regression of the single-pass work, never a
reason to re-record the baseline.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from tests._builds import BuiltProject
from tests._facility_file import write_facility_views
from tests._preset_data import bundle_source_root

from osprey.cli.templates.claude_code import assemble_helper_text, recorded_everyone_text
from osprey.facility.views.facts import FACTS_PAGE

BASELINE = Path(__file__).resolve().parents[1] / "fixtures" / "ring_baseline"
AGENT = Path(".claude") / "agents" / "pyat-specialist.md"

#: The example facility's periodic models.
RINGS = ["BR", "SR"]

#: The headings of the ring recipe sections of the pyat-specialist text.
RECIPE_SECTIONS = {
    "recipe_4d.md": "## The 4D Recipe",
    "stability_guards.md": "## Inline Stability Guards",
    "optics_orbit.md": "## Optics and Orbit Recipes",
}
#: The DA/LMA bullet of the ``## Scope and Compute Bounding`` section.
DA_LMA_BULLET = ("da_lma_bullet.md", "- **Flag heavy runs before launching them.**")


def section(text: str, heading: str) -> str:
    """The section of *text* opened by the line *heading*, up to the next ``## `` heading."""
    start = text.index(f"\n{heading}") + 1
    end = text.find("\n## ", start + len(heading))
    return text[start : len(text) if end < 0 else end + 1]


def bullet(text: str, opening: str) -> str:
    """The list item of *text* opening with *opening*, its continuation lines included."""
    start = text.index(f"\n{opening}") + 1
    lines = text[start:].splitlines(keepends=True)
    block = [lines[0]]
    for line in lines[1:]:
        if not line.startswith("  ") or not line.strip():
            break
        block.append(line)
    return "".join(block)


def ring_blocks(agent_text: str) -> dict[str, str]:
    """Every ring recipe block of a pyat-specialist text, by its fixture file name."""
    blocks = {name: section(agent_text, heading) for name, heading in RECIPE_SECTIONS.items()}
    blocks[DA_LMA_BULLET[0]] = bullet(agent_text, DA_LMA_BULLET[1])
    return blocks


def roster(claude_md: str) -> str:
    """The ``## Agents`` roster of a CLAUDE.md."""
    return section(claude_md, "## Agents")


def without_schema_line(page: str) -> str:
    """A facts page with its ``schema:`` header line taken out."""
    first, _, rest = page.partition("\n")
    assert first.startswith("schema: "), first
    return rest


def render_rings_only(output_dir: Path) -> Path:
    """The demo bundle rendered with ``simulation.models`` its rings alone."""
    from osprey.cli.build_profile import resolve_build_profile
    from osprey.cli.templates.manager import TemplateManager
    from osprey.utils.config_writer import config_update_fields

    manager = TemplateManager()
    bundle = "demo"
    project = manager.create_project(
        project_name="rings-only",
        output_dir=output_dir,
        data_bundle=bundle,
        context={"channel_finder_mode": "hierarchical"},
        repo_root=bundle_source_root(bundle),
    )
    profile, _profile_dir = resolve_build_profile(None, preset="demo")
    config_update_fields(project / "config.yml", profile.config)
    config_update_fields(project / "config.yml", {"simulation.models": RINGS})
    manager.generate_manifest(
        project,
        "rings-only",
        "demo",
        {},
        artifacts=manager._effective_artifacts(bundle, None),
    )
    write_facility_views(project, bundle)
    manager.regenerate_claude_code(project)
    return project


@pytest.fixture(scope="module")
def rings_only(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return render_rings_only(tmp_path_factory.mktemp("rings-only"))


def _baseline(*parts: str) -> str:
    return (BASELINE.joinpath(*parts)).read_text(encoding="utf-8")


def test_a_rings_only_render_keeps_its_pyat_specialist_text(rings_only: Path) -> None:
    # The baseline is the helper's own text; the render assembles it as every helper is.
    expected = assemble_helper_text(
        _baseline("rings_only", "pyat-specialist.md"), recorded_everyone_text(rings_only)
    )
    assert (rings_only / AGENT).read_text(encoding="utf-8") == expected


def test_a_rings_only_render_keeps_its_agent_roster(rings_only: Path) -> None:
    claude_md = (rings_only / "CLAUDE.md").read_text(encoding="utf-8")
    assert roster(claude_md) == _baseline("rings_only", "claude_md_roster.md")


def test_a_rings_only_render_keeps_its_facts_page_but_the_schema_line(rings_only: Path) -> None:
    page = (rings_only / "data" / FACTS_PAGE).read_text(encoding="utf-8")
    assert without_schema_line(page) == without_schema_line(_baseline("rings_only", FACTS_PAGE))


@pytest.mark.parametrize("block", [*RECIPE_SECTIONS, DA_LMA_BULLET[0]])
def test_the_mixed_render_keeps_every_ring_recipe_block(
    block: str, built_demo: BuiltProject
) -> None:
    text = (built_demo.build_dir / AGENT).read_text(encoding="utf-8")
    expected = _baseline("mixed", block)
    assert expected.strip()
    assert expected in text
