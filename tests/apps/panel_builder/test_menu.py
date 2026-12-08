"""The library's menu: where a proposed screen is added, and when the file is left alone."""

from __future__ import annotations

import json
from typing import Any

import pytest
from panel_builder_app import menu

ENTRY = {"group": "Panels", "area": "rf", "screen_id": "panels/rf/overview", "label": "RF overview"}


def add(document: Any, **changes: Any) -> tuple[Any, str]:
    raw = document if isinstance(document, bytes) else json.dumps(document, indent=1).encode()
    changed, note = menu.add_entry(raw, **(ENTRY | changes))
    return (None if changed is None else json.loads(changed)), note


def test_the_first_proposal_makes_the_group_and_the_area() -> None:
    home = {"screen": "library/home", "label": "Home"}
    document, note = add([home])
    assert document == [
        home,
        {
            "label": "Panels",
            "children": [
                {
                    "label": "rf",
                    "children": [{"screen": "library/panels/rf/overview", "label": "RF overview"}],
                }
            ],
        },
    ]
    assert "Panels" in note and "rf" in note


def test_a_second_screen_joins_the_groups_that_are_there() -> None:
    first, _ = add([])
    document, _ = add(first, screen_id="panels/rf/klystrons", label="Klystrons")
    [group] = document
    [area] = group["children"]
    assert [leaf["screen"] for leaf in area["children"]] == [
        "library/panels/rf/overview",
        "library/panels/rf/klystrons",
    ]


def test_a_screen_the_menu_names_already_changes_nothing() -> None:
    first, _ = add([])
    document, note = add(first, label="Another title")
    assert document is None and "already" in note


def test_the_files_own_indent_is_kept() -> None:
    raw = json.dumps([{"screen": "library/home", "label": "Home"}], indent=4).encode() + b"\n"
    changed, _ = menu.add_entry(raw, **ENTRY)
    assert changed is not None and b'\n    {\n        "screen"' in changed
    assert changed.endswith(b"\n")


@pytest.mark.parametrize("raw", [b"not json", b"{}", b'"x"', b"\xff\xfe"])
def test_a_file_that_is_no_menu_is_left_as_it_is(raw: bytes) -> None:
    changed, note = menu.add_entry(raw, **ENTRY)
    assert changed is None and "left as it is" in note


def test_a_label_is_cut_to_what_an_entry_holds() -> None:
    document, _ = add([], label="t" * 500)
    assert len(document[0]["children"][0]["children"][0]["label"]) == menu.MAX_LABEL


def test_a_full_menu_is_not_grown() -> None:
    full = [{"screen": f"library/s{i}", "label": "s"} for i in range(menu.MAX_ENTRIES)]
    document, note = add(full)
    assert document is None and "limit" in note
