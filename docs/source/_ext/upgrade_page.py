"""Sphinx extension that writes the "Upgrading to <release>" page.

The page is made of the upgrade entries of both rows and of the breaking changes
that have no entry, so a new entry or changelog fragment is on it at the next
build. It covers the whole step from the newest final framework release of an
earlier month. ``how-to/upgrading-to-this-release.rst`` holds a comment only;
:func:`page_source` is its text.

A page with a gap would be believed, so everything that keeps the page from being
complete raises and stops the docs build: missing tags, an entry that does not
load, and a breaking change that names neither an entry nor a known reason.
"""

from __future__ import annotations

import re
import sys
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from textwrap import indent
from typing import TYPE_CHECKING, Any, NamedTuple

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from check_breaking_changes import (  # noqa: E402
    BULLET_ROWS,
    MARKER,
    Change,
    EntryLine,
    entry_line,
    read_changes,
    release_before,
    row_for,
)
from check_upgrade_release import next_framework  # noqa: E402
from release_history import ENTRIES, TAG_PREFIXES, HistoryUnavailable, entry_trees  # noqa: E402

from osprey.version import is_release  # noqa: E402
from osprey_facility.ledger import LedgerEntry, check_ledger  # noqa: E402

if TYPE_CHECKING:
    from sphinx.application import Sphinx
    from sphinx.environment import BuildEnvironment

#: The document whose source is the page.
DOCNAME = "how-to/upgrading-to-this-release"

#: The one section of a guide the page shows.
PATHS_HEADING = "Where each path goes"

_BY_HAND = "-by-hand"
_MARK = " (may need you)"
#: What the entries of a row change, as a heading.
_ROWS = {"deployment": "The deployment repository", "facility": "The facility files"}

_PYTHON_API = "Python API only"
#: The reasons for having no entry that a facility needs to read about, in page order.
_SHOWN = (_PYTHON_API, "command removed", "runtime behaviour")
#: The reasons that leave a facility nothing to do or to know, or nothing more.
_KEPT_OFF = (
    "written by the build",
    "example data",
    "no final framework release read the file names it replaces",
    "the framework's changelog says the same",
)

_PATHS = re.compile(rf"^## {PATHS_HEADING}\n(.*?)(?=^## |\Z)", re.MULTILINE | re.DOTALL)
_CODE_SPAN = re.compile(r"`([^`]+)`")
#: What Markdown and reStructuredText write differently within a line: a code
#: span, bold text, and a character that is markup in reStructuredText only.
_INLINE = re.compile(r"`(?P<code>[^`]+)`|(?P<bold>\*\*[^*`]+\*\*)|(?P<markup>[\\*|`]|_(?!\w))")


class PageError(Exception):
    """The repository does not say something the page has to say."""


class _Topic(NamedTuple):
    """An entry, and the guided entry that takes what it leaves by hand."""

    entry: LedgerEntry
    by_hand: LedgerEntry | None

    @property
    def entries(self) -> list[LedgerEntry]:
        return [entry for entry in self if entry is not None]

    @property
    def label(self) -> str:
        return f"upgrade-{self.entry.row}-{self.entry.slug}"

    @property
    def title(self) -> str:
        """The title as Markdown: it can hold code spans."""
        return self.entry.title


#: The topic of each entry, by its row and slug.
_Topics = Mapping[tuple[str, str], _Topic]


def page_source(repo: Path, release: str | None) -> str:
    """The page for the framework *release*, as reStructuredText.

    Args:
        repo: The root of the repository, a git checkout with its tags.
        release: The framework version the page is for. ``None`` stands for the
            planned release, ``next-framework`` of the facility package.

    Raises:
        HistoryUnavailable: The checkout lacks the tags the page compares with.
        PageError: An entry does not load, or a breaking change is not answered.
    """
    if release is None:
        release = next_framework(repo)
    baseline = release_before(repo, release)
    if baseline is None:
        raise HistoryUnavailable(
            f"no final release tag of a month before {release} is reachable from HEAD: "
            "fetch the tags (git fetch --tags)"
        )
    topics = _topics(_new_entries(repo, baseline))
    breaks = _breaks_without_entry(repo, baseline)

    previous = _month(baseline.removeprefix(TAG_PREFIXES["deployment"]))
    page = [
        ".. _upgrading-to-this-release:",
        _heading(f"Upgrading to {_month(release)}", "="),
        f"What changes for a deployment that moves from OSPREY {previous} to {_month(release)}. "
        f"Only the upgrade from OSPREY {previous} is guaranteed. The :ref:`upgrade how-to "
        "<upgrading-osprey>` has the steps, and ``osprey upgrade`` prints the guide of each step "
        "you make by hand.",
    ]
    for heading, kind, about in (
        (
            "Done for you",
            "automatic",
            "``osprey upgrade`` makes these changes. One marked *may need you* can leave something "
            "for you to finish. Any of them can also name something to change in your own scripts "
            "and settings.",
        ),
        (
            "You do this",
            "guided",
            "A step applies to you only when ``osprey upgrade`` lists something for it.",
        ),
        ("Know this", "notice", "``osprey upgrade`` cannot check these for you."),
    ):
        # A by-hand twin has the topic of its automatic entry, so each topic is met once.
        shown = [
            topic
            for key, topic in topics.items()
            if topic.entry.kind == kind and key == (topic.entry.row, topic.entry.slug)
        ]
        if shown:
            page += [_heading(heading, "-"), about]
            rows = [row for row in ENTRIES if any(topic.entry.row == row for topic in shown)]
            for row in rows:
                if len(rows) > 1:
                    page += [_heading(_ROWS[row], "~")]
                underline = "^" if len(rows) > 1 else "~"
                page += [
                    _render(topic, topics, underline) for topic in shown if topic.entry.row == row
                ]
    if any(breaks.values()):
        page += [
            _heading("Other breaking changes", "-"),
            "No upgrade step covers these. Look for them in your own code and scripts.",
        ]
        for reason, changes in breaks.items():
            if changes:
                page += [_heading(_sentence(reason), "~")]
                page += [_bullet(_rst(_message(change), topics)) for change in changes]
    return "\n\n".join(page) + "\n"


# --- what the page is made of ---------------------------------------------------------


def _new_entries(repo: Path, baseline: str) -> list[LedgerEntry]:
    """The entries of both rows that *baseline* does not hold, each row in format order."""
    found: list[LedgerEntry] = []
    for row, directory in ENTRIES.items():
        entries, errors = check_ledger(repo / directory, row)
        if errors:
            raise PageError("\n".join(errors))
        held = entry_trees(repo, baseline, row)
        found += [entry for entry in entries if entry.path.name not in held]
    return found


def _topics(entries: list[LedgerEntry]) -> _Topics:
    by_slug = {(entry.row, entry.slug): entry for entry in entries}
    topics = {}
    for (row, slug), entry in by_slug.items():
        automatic = by_slug.get((row, slug.removesuffix(_BY_HAND)))
        if automatic is None or automatic.kind != "automatic":
            topics[row, slug] = _Topic(entry, None)
        else:
            by_hand = by_slug.get((row, automatic.slug + _BY_HAND))
            topics[row, slug] = _Topic(automatic, by_hand)
    return topics


def _breaks_without_entry(repo: Path, baseline: str) -> dict[str, list[Change]]:
    """The breaking changes since *baseline* that no entry carries, by the reason shown."""
    changes, unreadable = read_changes(repo, baseline)
    if unreadable:
        raise PageError("\n".join(unreadable))
    found: dict[str, list[Change]] = {reason: [] for reason in _SHOWN}
    for change in changes:
        if not change.marked:
            continue
        for reason in _answer(change).reasons:
            if reason in found:
                found[reason].append(change)
            elif reason not in _KEPT_OFF:
                raise PageError(
                    f"{change.where}: the page of the upgrade does not know the reason "
                    f"`{reason}` for having no upgrade entry; it knows "
                    f"{', '.join(_SHOWN + _KEPT_OFF)}"
                )
    return found


def _answer(change: Change) -> EntryLine:
    """The entries of a breaking change, and the reasons it gives for having none."""
    line = entry_line(change.text)
    if line is None and (row := row_for(change, BULLET_ROWS)):
        # A row may add what else the change of a Python name touches.
        reason = _PYTHON_API if row.reason.startswith("Python API") else row.reason
        line = EntryLine(row.entries, (reason,) if reason else ())
    if line is None or not (line.entries or line.reasons):
        raise PageError(
            f"{change.where}: this breaking change names no upgrade entry and gives no reason "
            "for having none; scripts/check_breaking_changes.py check says what to write"
        )
    return line


# --- the text ---------------------------------------------------------------------------


def _render(topic: _Topic, topics: _Topics, underline: str) -> str:
    """One topic; *underline* is the heading level of a topic that is no dropdown."""
    parts = []
    for entry in topic.entries:
        note = entry.note
        if entry is topic.by_hand:
            note = note.replace(f"`{topic.entry.slug}`", "the step")
        parts.append(_rst(note, topics, topic))
        if entry.kind == "guided" and (paths := _paths(entry)):
            parts += [f".. rubric:: {PATHS_HEADING}", _rst(paths, topics, topic)]
    names = ", ".join(f"``{entry.path.name} ({entry.row})``" for entry in topic.entries)
    parts.append(f"In the output of the command: {names}")
    body = "\n\n".join(parts)
    label = f".. _{topic.label}:"
    title = _rst(topic.title, topics, topic)
    if topic.entry.kind != "automatic":
        return "\n\n".join([label, _heading(title, underline), body])
    mark = _MARK if _leaves_a_step(topic, topics) else ""
    return f"{label}\n\n.. dropdown:: {title}{mark}\n\n{indent(body, '   ')}"


def _leaves_a_step(topic: _Topic, topics: _Topics) -> bool:
    """Whether the topic has a by-hand twin, or its note names another guided entry."""
    named = (_named(span, topic.entry.row, topics) for span in _CODE_SPAN.findall(topic.entry.note))
    return topic.by_hand is not None or any(
        other is not None and other.entry.kind == "guided" for other in named
    )


def _named(slug: str, row: str | None, topics: _Topics) -> _Topic | None:
    """The topic of the entry *slug*, first of *row* and then of any row."""
    for one in (row, *ENTRIES):
        if one is not None and (one, slug) in topics:
            return topics[one, slug]
    return None


def _paths(entry: LedgerEntry) -> str | None:
    """The section of the entry's guide that lists the old and new paths."""
    found = _PATHS.search((entry.path / "guide.md").read_text(encoding="utf-8"))
    return found[1].strip() if found else None


def _message(change: Change) -> str:
    """The change without its marker and its ``Upgrade entry:`` line, as Markdown."""
    text = change.text.strip()
    if entry_line(text) is not None:
        text = "\n\n".join(_blocks(text)[:-1])
    return _sentence(text.removeprefix(MARKER).strip())


def _rst(markdown: str, topics: _Topics, own: _Topic | None = None) -> str:
    """The Markdown of notes, guides and fragments: paragraphs, lists, tables, code and bold.

    The slug of an entry in backticks becomes a link that reads as the title of its
    topic, except within the topic *own*.
    """
    row = own.entry.row if own else None

    def inline(text: str) -> str:
        def replace(match: re.Match[str]) -> str:
            if match["bold"]:
                return match["bold"]
            if match["markup"]:
                return f"\\{match['markup']}"
            code = " ".join(match["code"].split())
            topic = _named(code, row, topics)
            linked = topic is not None and topic != own
            role = (
                f":ref:`{topic.title.replace('`', '')} <{topic.label}>`"
                if topic and linked
                else f"``{code}``"
            )
            # reStructuredText ends inline markup only before a space or punctuation.
            return role + ("\\ " if match.string[match.end() :][:1].isalnum() else "")

        return _INLINE.sub(replace, text)

    return "\n\n".join(
        _table(block, inline) if block.startswith("|") else inline(block)
        for block in _blocks(markdown)
    )


def _blocks(markdown: str) -> list[str]:
    return re.split(r"\n\s*?\n", markdown)


def _table(block: str, inline: Callable[[str], str]) -> str:
    """A Markdown table, whose second line only draws the rule under the head."""
    head, _rule, *body = (line.strip().strip("|").split("|") for line in block.splitlines())
    lines = [".. list-table::", "   :header-rows: 1", ""]
    for cells in (head, *body):
        for number, cell in enumerate(cells):
            lines.append(f"   {' ' if number else '*'} - {inline(cell.strip())}")
    return "\n".join(lines)


def _heading(text: str, underline: str) -> str:
    return f"{text}\n{underline * len(text)}"


def _bullet(text: str) -> str:
    return f"- {indent(text, '  ').lstrip()}"


def _sentence(text: str) -> str:
    return text[:1].upper() + text[1:]


def _month(version: str) -> str:
    return ".".join(version.split(".")[:2])


# --- the extension ----------------------------------------------------------------------


def _write_page(app: Sphinx, docname: str, source: list[str]) -> None:
    if docname == DOCNAME:
        # Any other build publishes as "dev", which is the planned release.
        source[0] = page_source(REPO_ROOT, app.config.release if is_release() else None)


def _always_outdated(
    _app: Sphinx,
    env: BuildEnvironment,
    _added: Iterable[str],
    _changed: Iterable[str],
    _removed: Iterable[str],
) -> list[str]:
    """Sphinx watches the page's file, which never changes, and not what the page is made of."""
    return [DOCNAME] if DOCNAME in env.found_docs else []


def setup(app: Sphinx) -> dict[str, Any]:
    """Make :func:`page_source` the source of the page, at every build."""
    app.connect("source-read", _write_page)
    app.connect("env-get-outdated", _always_outdated)
    return {"version": "0.1", "parallel_read_safe": True, "parallel_write_safe": True}
