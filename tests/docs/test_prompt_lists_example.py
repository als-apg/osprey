"""The *Lists and mappings in the prompt* section of ``build-your-own-app.rst``.

Its card is what the approval prompt renderer makes of the section's own
manifest lines. The caps the page and the build-app skill state, for those lists
and for display lines, are the renderer's, and what both say of a yes to a prompt
that was not shown whole is what the approval hook does.
"""

from __future__ import annotations

import dataclasses
import re
from pathlib import Path

import pytest
import yaml

from osprey.apps.manifest import Approval
from osprey.apps.sdk import BoundState
from tests.docs._rst_blocks import code_blocks
from tests.hooks.conftest import import_hook
from tests.hooks.dialog_width_sweep import TEXT_COLUMNS, WINDOW_COLUMNS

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


@pytest.mark.parametrize("path", [_PAGE, _SKILL], ids=["page", "skill"])
def test_the_stated_limits_of_display_lines_are_the_renderers(path: Path) -> None:
    render = import_hook("osprey_prompt_render")
    text = " ".join(path.read_text(encoding="utf-8").split())
    lines, chars = render.MAX_DISPLAY_LINES, render.MAX_DISPLAY_LINE_CHARS
    assert f"up to {lines} lines of up to {chars} characters each" in text


@pytest.mark.parametrize("path", [_PAGE, _SKILL], ids=["page", "skill"])
def test_the_stated_ask_state_is_the_hooks(path: Path) -> None:
    approval = import_hook("osprey_approval")
    render = import_hook("osprey_prompt_render")
    mark = "``" if path == _PAGE else "`"
    text = " ".join(path.read_text(encoding="utf-8").split())

    assert "ask_state" in {field.name for field in dataclasses.fields(BoundState)}
    for word in ("LIST NOT SHOWN", approval._ASK_COMPLETE, approval._ASK_WARNED):
        assert f"{mark}{word}{mark}" in text
    assert f'bound.ask_state == "{approval._ASK_WARNED}"' in text
    assert f"a value over {render.MAX_VALUE_CHARS} characters" in text


@pytest.mark.parametrize("path", [_PAGE, _SKILL], ids=["page", "skill"])
def test_the_stated_terminal_width_is_the_one_the_hook_assumes(path: Path) -> None:
    """A row of the text is what a window of that width has room for, so in a narrower
    one a prompt called whole can lose its end."""
    hook_log = import_hook("osprey_hook_log")
    text = " ".join(path.read_text(encoding="utf-8").split())
    assert hook_log._DIALOG_COLUMNS == TEXT_COLUMNS
    assert f"a terminal {WINDOW_COLUMNS} columns wide" in text


@pytest.mark.parametrize("path", [_PAGE, _SKILL], ids=["page", "skill"])
def test_names_of_the_stated_length_fit_the_header(path: Path) -> None:
    """The narrowest header is a confirm tool's; a write's names the machine at most."""
    approval = import_hook("osprey_approval")
    text = " ".join(path.read_text(encoding="utf-8").split())
    stated = re.search(r"together (?:take|within) (?:at most )?(\d+) characters", text)
    assert stated is not None
    room = int(stated.group(1))

    def cut(length: int, facts: list[str]) -> list[str]:
        names = approval._app_names({"app": "a" * (length - 8)}, "t" * 8)
        found: list[str] = []
        approval.approval_text((names, facts), "", "", cut=found)
        return found

    writes = [approval._APP_WRITES_LINE, "Write switch: asked"]
    machine = max(approval._KIND_WORDS.values(), key=len)
    for facts in ([approval._APP_OUTSIDE_LINE], [machine, *writes]):
        assert cut(room, facts) == []
        assert cut(room + 1, facts) != []
