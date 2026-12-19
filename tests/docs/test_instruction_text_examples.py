"""The build-profiles page's instruction-text examples are what the build reads and prints.

* the ``agent/rules/`` file shown under "The agent's instruction text" loads as
  a text of the deployment's own, with the frontmatter the page describes;
* the drift line quoted there is the line the build prints for one stale copy.
"""

from __future__ import annotations

import textwrap
from pathlib import Path

from osprey.cli.profile_conventions import (
    convention_source,
    deployment_piece_drift_line,
    load_deployment_pieces,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
PAGE = REPO_ROOT / "docs/source/how-to/build-profiles.rst"
SECTION = "The agent's instruction text"


def _section() -> list[str]:
    lines = PAGE.read_text(encoding="utf-8").splitlines()
    start = lines.index(SECTION) + 2
    for index in range(start, len(lines) - 1):
        underline = lines[index + 1]
        if lines[index].strip() and underline and set(underline) <= set("=-~^"):
            return lines[start:index]
    return lines[start:]


def _block(language: str) -> str:
    lines = _section()
    for index, line in enumerate(lines):
        if line.strip() != f".. code-block:: {language}":
            continue
        indent = len(line) - len(line.lstrip())
        body: list[str] = []
        for following in lines[index + 1 :]:
            if following.strip() and len(following) - len(following.lstrip()) <= indent:
                break
            body.append(following)
        return textwrap.dedent("\n".join(body)).strip("\n") + "\n"
    raise AssertionError(f"no {language} block under {SECTION!r}")


def test_the_own_text_example_loads_as_the_page_describes(tmp_path: Path) -> None:
    rules = tmp_path / convention_source("rules")
    rules.mkdir(parents=True)
    (rules / "beam-alignment.md").write_text(_block("markdown"), encoding="utf-8")

    pieces = load_deployment_pieces(tmp_path, login="admin")
    (piece,) = [p for p in pieces.extra_pieces if p.name == "beam-alignment"]
    (reader,) = piece.readers
    assert (reader.reader, reader.read, reader.home) == (
        "main",
        "on-demand",
        "skill:beam-alignment",
    )
    assert piece.description == "How to run a beam-based alignment shift."

    others = load_deployment_pieces(tmp_path, login="readonly")
    assert not [p for p in others.extra_pieces if p.name == "beam-alignment"]


def test_the_quoted_drift_line_is_the_one_the_build_prints() -> None:
    record = {"pieces": [{"target": "agent/rules/safety.md", "drifted": True}]}
    assert _block("text").strip() == deployment_piece_drift_line(record)
