"""The *Lists and mappings in the prompt* section of ``build-your-own-app.rst``.

Its card is what the approval prompt renderer makes of the section's own
manifest lines, and the caps it states, like those in the build-app skill, are
the renderer's.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from osprey.apps.manifest import Approval
from tests.docs._rst_blocks import code_blocks
from tests.hooks.conftest import import_hook

_REPO_ROOT = Path(__file__).resolve().parents[2]
_PAGE = _REPO_ROOT / "docs" / "source" / "how-to" / "apps" / "build-your-own-app.rst"
_SKILL = _REPO_ROOT / "plugins" / "osprey" / "skills" / "build-app" / "SKILL.md"

#: The call the section's card shows.
_CALL = {
    "values": [{"name": "QF1", "before": 1.25}, {"name": "QF 2", "before": None}],
    "skip": None,
}


def _section() -> str:
    text = _PAGE.read_text(encoding="utf-8")
    return text.split(".. _how-to-apps-prompt-lists:", 1)[1].split(".. _how-to-apps-confirm:", 1)[0]


def test_the_card_is_the_rendered_example() -> None:
    (manifest,) = code_blocks(_section(), "yaml")
    (card,) = code_blocks(_section(), "text")
    entry = Approval.model_validate({"tool": "write_back", **yaml.safe_load(manifest)})

    rendered = import_hook("osprey_prompt_render").render_prompt(
        entry.prompt, input=_CALL, state={"target": "va"}
    )

    assert rendered.strip() == card.strip()
    assert [digest.over for digest in entry.bind.input_digests] == [list(_CALL)]


@pytest.mark.parametrize("path", [_PAGE, _SKILL], ids=["page", "skill"])
def test_the_stated_caps_are_the_renderers(path: Path) -> None:
    render = import_hook("osprey_prompt_render")
    text = " ".join(path.read_text(encoding="utf-8").split())
    assert f"{render.MAX_LISTED_ENTRIES} entries" in text
    assert f"{render.MAX_LISTED_CHARS:,} characters" in text


def test_the_stated_limits_of_display_lines_are_the_renderers() -> None:
    render = import_hook("osprey_prompt_render")
    text = " ".join(_PAGE.read_text(encoding="utf-8").split())
    lines, chars = render.MAX_DISPLAY_LINES, render.MAX_DISPLAY_LINE_CHARS
    assert f"up to {lines} lines of up to {chars} characters each" in text
