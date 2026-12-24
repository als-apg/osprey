"""The facility-packages docs draw their pictures as OSPREY diagrams.

Two diagrams carry the end state of the facility packages: the package map
(``_diagrams/facility-packages.html``: the framework, osprey-facility,
osprey-panels and osprey-connectors with the allowed dependency directions)
and today versus target (``_diagrams/facility-packages-today.html``: the
import cycle and the ratchet by edge class and removing phase). Each must be
an accessible OSPREY diagram: the ``osprey-diagram`` wrapper, one ``svg`` with
``role="img"`` labelled by a non-empty ``title`` and ``desc``, and colour only
through the diagram classes and ``var(--od-*)`` tokens, so both themes render.

The contract page's readers table lists each reader on the reader roster
(``tests/facility/_reader_roster.py``) with its channel; it is held equal to
the roster, so a reader added to the roster and not to the page fails here.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

DOCS = Path(__file__).resolve().parents[2] / "docs" / "source"
DIAGRAMS = DOCS / "_diagrams"

NEW_DIAGRAMS = ("facility-packages.html", "facility-packages-today.html")

_SVG = re.compile(r"<svg\b([^>]*)>", re.S)
_ATTR = re.compile(r'\b([\w-]+)="([^"]*)"')
_COLOUR_ATTR = re.compile(r'\b(?:fill|stroke|color|stop-color)="(?!none")[^"]*"')
_COLOUR_LITERAL = re.compile(r"#[0-9a-fA-F]{3,8}\b|\b(?:rgba?|hsla?)\(")
_STYLE = re.compile(r'\bstyle="([^"]*)"')


def _diagram_offences(text: str) -> list[str]:
    """Every way ``text`` falls short of an accessible, themed OSPREY diagram."""
    offences: list[str] = []
    body = text.strip()
    if not body.startswith('<div class="osprey-diagram">') or not body.endswith("</div>"):
        offences.append('not wrapped in <div class="osprey-diagram">')
    svgs = _SVG.findall(body)
    if len(svgs) != 1:
        offences.append(f"expected one <svg>, found {len(svgs)}")
        return offences
    attrs = dict(_ATTR.findall(svgs[0]))
    if attrs.get("role") != "img":
        offences.append('<svg> lacks role="img"')
    ids = attrs.get("aria-labelledby", "").split()
    if len(ids) != 2:
        offences.append("<svg> aria-labelledby does not name a title and a desc")
    else:
        for tag, ident in zip(("title", "desc"), ids, strict=True):
            match = re.search(rf'<{tag} id="{re.escape(ident)}">(.*?)</{tag}>', body, re.S)
            if match is None:
                offences.append(f'no <{tag} id="{ident}">')
            elif not match.group(1).strip():
                offences.append(f"<{tag}> is empty")
    for attr in _COLOUR_ATTR.findall(body):
        offences.append(f"colour attribute {attr}")
    for literal in _COLOUR_LITERAL.findall(body):
        offences.append(f"colour literal {literal}")
    for style in _STYLE.findall(body):
        for decl in filter(None, (d.strip() for d in style.split(";"))):
            if "var(--od-" not in decl:
                offences.append(f"style {decl!r} not through a var(--od-*) token")
    return offences


@pytest.mark.parametrize("name", NEW_DIAGRAMS)
def test_each_new_diagram_is_an_accessible_osprey_diagram(name: str) -> None:
    path = DIAGRAMS / name
    assert path.is_file(), f"missing diagram {path.relative_to(DOCS)}"
    offences = _diagram_offences(path.read_text(encoding="utf-8"))
    assert offences == [], f"{name}:\n" + "\n".join(offences)


#: The contract page whose readers table is held equal to the reader roster.
CONTRACT_PAGE = DOCS / "reference" / "contracts" / "facility-json.rst"

_ROW = re.compile(r"^   \* - ``([\w.]+)``\n     - ([\w-]+)$", re.M)


def _readers_table(text: str) -> list[tuple[str, str]]:
    """The (reader, channel) rows of the page's "The readers" section, in order."""
    start = text.index("\nThe readers\n===========\n")
    return _ROW.findall(text[start:])


def test_the_readers_table_is_the_reader_roster() -> None:
    from tests.facility._reader_roster import CHANNELS, ROSTER

    rows = _readers_table(CONTRACT_PAGE.read_text(encoding="utf-8"))
    functions = [function for function, _ in rows]
    assert len(functions) == len(set(functions)), "a reader is listed twice"
    assert {channel for _, channel in rows} <= CHANNELS
    assert dict(rows) == {reader.function: reader.channel for reader in ROSTER}
