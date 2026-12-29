"""The frame's stylesheet holds the rules a DOM test cannot see.

A check's value is never squeezed beside its control, the narrow tree opened
by Browse stands above the selection's sticky rows so its find field shows,
and every screen of the right pane has the one title row. jsdom applies no
stylesheet, so these are read from the files; the frame walk sees them in a
browser.
"""

from __future__ import annotations

import re
from pathlib import Path

import osprey

STATIC = Path(osprey.__file__).parent / "interfaces/web_terminal/static"
CSS = STATIC / "css"
_DRAWER = "#settings-drawer .settings-page"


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


def _rule(name: str, selector: str) -> dict[str, str]:
    """Every declaration a stylesheet gives *selector*, later rules winning."""
    found = [d for s, d in _rules(name) if selector in [x.strip() for x in s.split(",")]]
    assert found, f"no rule {selector} in {name}"
    merged: dict[str, str] = {}
    for decls in found:
        merged |= decls
    return merged


def test_a_checks_value_reads_on_one_line_or_wraps_under_its_label() -> None:
    row = _rule("settings-frame.css", f"{_DRAWER} .settings-check > .row:not(.watchdog-does)")
    assert row["flex-wrap"] == "wrap"
    value = _rule(
        "settings-frame.css",
        f"{_DRAWER} .settings-check > .row:not(.watchdog-does) > .val:not(.ctl)",
    )
    # It never shrinks below its own one-line width, so it is never squeezed to a sliver.
    assert value["flex"] == "1 0 auto"
    assert value["max-width"] == "100%"
    assert value["overflow-wrap"] == "normal"


def test_the_narrow_tree_stands_above_the_sticky_rows_so_its_find_field_shows() -> None:
    tree = _rule("settings-frame.css", f"{_DRAWER}[data-browse] .settings-tree-pane")
    title = _rule("settings-text.css", "#settings-drawer .settings-pane .vhead.text-title-row")
    edge = _rule("settings-text.css", "#settings-drawer .settings-text .text-part .text-edge")
    head = _rule("settings-frame.css", "#settings-drawer .settings-overview-head")
    assert tree["position"] == "absolute" and tree["inset"] == "0"
    for over in (title, edge, head):
        assert int(tree["z-index"]) > int(over["z-index"])
    # The find field is the tree pane's first child, so it shows at the pane's top.
    find = _rule("settings-search.css", "#settings-drawer .settings-find")
    assert find["position"] == "sticky" and find["top"] == "0"


def test_every_screen_of_the_right_pane_has_the_one_title_row() -> None:
    head = _rule("settings-frame.css", "#settings-drawer .settings-pane .vhead")
    overview = _rule("settings-frame.css", "#settings-drawer .settings-overview-head")
    for key in ("position", "top", "min-height", "padding"):
        assert head[key] == overview[key], key
    path = _rule("settings-frame.css", "#settings-drawer .settings-pane .vhead .settings-path")
    assert path["font-size"] == "var(--text-xs)"
    title = _rule("settings-frame.css", "#settings-drawer .settings-pane .vhead .t-title")
    assert title["font-size"] == "var(--text-lg)"
    assert title["font-weight"] == "var(--weight-semibold)"
    home = _rule("settings-frame.css", "#settings-drawer .settings-path .back")
    assert home["color"] == "inherit" and home["border"] == "0"
    hover = _rule("settings-frame.css", "#settings-drawer .settings-path .back:hover")
    assert hover["text-decoration"] == "underline"
