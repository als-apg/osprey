"""The text pane's stylesheet holds the sketch's rules a DOM test cannot see.

The edge of a part shows only under the pointer or the keyboard focus, the
chat's rendered Markdown keeps its own headings, and a greyed run is one
line. jsdom applies no stylesheet, so these are read from the file.
"""

from __future__ import annotations

import re
from pathlib import Path

import osprey

CSS = Path(osprey.__file__).parent / "interfaces/web_terminal/static/css"


def _rules(name: str) -> list[tuple[str, dict[str, str]]]:
    """Each rule of a stylesheet as its selector and its declarations, comments dropped."""
    text = re.sub(r"/\*.*?\*/", "", (CSS / name).read_text(), flags=re.S)
    rules = []
    for selector, body in re.findall(r"([^{}]+)\{([^{}]*)\}", text):
        decls = {}
        for decl in body.split(";"):
            if ":" in decl:
                key, value = decl.split(":", 1)
                decls[key.strip()] = " ".join(value.split())
        rules.append((" ".join(selector.split()), decls))
    return rules


def test_a_parts_edge_shows_only_under_the_pointer_or_the_focus() -> None:
    hidden = [d for s, d in _rules("settings-text.css") if s.endswith(".text-part .text-edge")]
    assert hidden and hidden[0]["display"] == "none"
    shown = [
        (s, d)
        for s, d in _rules("settings-text.css")
        if "> .text-edge" in s and d.get("display") == "block"
    ]
    assert shown
    (selector, _decls) = shown[0]
    for state in (".text-part:hover", ".text-part:focus-within", ".text-part.editing"):
        assert state + " > .text-edge" in selector


def test_the_shared_markdown_sheet_keeps_its_own_headings_for_the_chat() -> None:
    """The settings headings are scoped: the chat's rendered Markdown is not touched."""
    for selector, _decls in _rules("md-rendered.css"):
        assert "settings" not in selector


def test_a_greyed_run_is_one_line() -> None:
    gaps = [
        d
        for s, d in _rules("settings-text.css")
        if s == "#settings-drawer .settings-text .text-gap"
    ]
    assert any(d.get("white-space") == "nowrap" for d in gaps)
