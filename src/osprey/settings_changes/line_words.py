"""The words a text change line is served under, from its piece's record row.

A line on ``text:<piece>`` or ``person-text:<login>`` is never shown by its
handle or its piece name. It is shown by :class:`LineWords`:

* ``label``: the part's plain title, else its opening heading in quotes; a
  person's own text is labelled with the ``person_title`` words;
* ``readers``: every reader of the part in plain words, each a helper or a
  skill by its name, else its audience words, with when it is read;
* ``typed_name``: for a safety part, the label without its quote marks or
  Markdown emphasis, which the admin types to accept the line;
* ``section`` and ``reach``: the Assistant section, and the words for whom an
  accepted change reaches.

The title rule (:func:`piece_title`) is the one the pieces record writes its
``title`` with, so the record and the line words never disagree. A row is
anything carrying the record's fields (``name``, ``owner``, ``safety``,
``readers``, ``title``, ``source``, ``description``): the terminal's render
facts, or a :class:`PieceRow` the proposals service builds from the base tree
(:func:`base_row`). Every word comes from the manifest's copy.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from osprey.settings_changes.handles import PERSON_TEXT, TEXT, text_handle_of

__all__ = [
    "ASSISTANT_SECTION",
    "LineWords",
    "PieceRow",
    "assistant_words",
    "base_row",
    "has_own_heading",
    "line_words",
    "opening_heading",
    "piece_title",
    "quoted",
    "text_target",
    "typed_matches",
]

#: The settings-page section a text line belongs to, whose copy holds its words.
ASSISTANT_SECTION = "assistant"

#: The owner of a person's own text: ``person:<login>``.
_PERSON_OWNER = "person"

#: The quote marks around an opening heading used as a label.
_OPEN_QUOTE, _CLOSE_QUOTE = "“", "”"

#: Quote marks a typed name may carry around its words.
_QUOTE_MARKS = "\"'“”‘’"

#: Leading template statements and comments, which are not text a reader sees.
_LEADING_TEMPLATE_TAGS = re.compile(r"\A(?:\s*\{[%#].*?[%#]\})+", re.DOTALL)

#: A Markdown emphasis or code span, by its marker.
_EMPHASIS = re.compile(r"(?<!\w)(\*{1,3}|_{1,3}|`+)(\S(?:.*?\S)?)\1(?!\w)")

#: A closing run of ``#`` after a heading's words.
_CLOSING_HASHES = re.compile(r"[ \t]+#+[ \t]*$")


def _assistant_section() -> Any:
    """The settings registry's Assistant page section."""
    from osprey.settings_registry import registry

    (section,) = (s for s in registry().sections if s.id == ASSISTANT_SECTION)
    return section


def assistant_words() -> Mapping[str, Any]:
    """The Assistant page section's copy: the words of the record and the lines."""
    words: Mapping[str, Any] = _assistant_section().copy
    return words


def has_own_heading(text: str) -> bool:
    """Whether *text* opens with a Markdown heading of its own.

    Blank lines and template statements before the first line are skipped.
    """
    return _LEADING_TEMPLATE_TAGS.sub("", text, count=1).lstrip().startswith("#")


def opening_heading(text: str | None) -> str | None:
    """The words of the heading *text* opens with; ``None`` when it opens with none."""
    if not text or not has_own_heading(text):
        return None
    first = _LEADING_TEMPLATE_TAGS.sub("", text, count=1).lstrip().splitlines()[0]
    words = _CLOSING_HASHES.sub("", first.lstrip("#")).strip()
    return words or None


def piece_title(piece: Any, *, headed: bool, bundled: bool, words: Mapping[str, Any]) -> str | None:
    """The plain title of a piece whose text has no heading of its own.

    A bundled piece takes its title from the copy's ``titles``, else its
    description; a person's own text takes ``person_title``; any other piece
    its description. A piece with a heading of its own has no title: its
    heading names it.
    """
    if headed:
        return None
    if bundled:
        title: str | None = words["titles"].get(piece.name) or piece.description
        return title
    if (piece.owner or "").startswith(f"{_PERSON_OWNER}:"):
        person_title: str = words["person_title"]
        return person_title
    return piece.description or None


def quoted(words: str) -> str:
    """*words* in the quote marks a heading label is shown in."""
    return f"{_OPEN_QUOTE}{words}{_CLOSE_QUOTE}"


def _plain(words: str) -> str:
    """*words* without surrounding quote marks or Markdown emphasis, spaces joined."""
    text = " ".join(words.split()).strip(_QUOTE_MARKS).strip()
    previous = None
    while previous != text:
        previous, text = text, _EMPHASIS.sub(r"\2", text)
    return " ".join(text.split())


def typed_matches(typed: str, name: str) -> bool:
    """Whether *typed* is the typed name *name*, quote marks, emphasis and case aside."""
    return _plain(typed).casefold() == _plain(name).casefold()


def text_target(row: Any) -> str:
    """The handle of a row's text: a person's own file, else the piece."""
    owner, _, login = (row.owner or "").partition(":")
    if owner == _PERSON_OWNER:
        return PERSON_TEXT.target(login or row.name.removeprefix(f"{_PERSON_OWNER}-"))
    return TEXT.target(row.name)


@dataclass(frozen=True, slots=True)
class PieceRow:
    """The record fields the line words read, for a piece outside a render."""

    name: str
    owner: str
    safety: bool
    readers: tuple[Any, ...]
    title: str | None
    source: str | None
    description: str = ""


@dataclass(frozen=True, slots=True)
class LineWords:
    """The served words of one text line.

    Attributes:
        label: The part's plain title, else its opening heading in quotes.
        readers: Each reader as ``{name, audience, read}``: a helper or skill
            by its ``name`` (``audience`` ``None``), any other reader by its
            ``audience`` words (``name`` ``None``), and when it reads the part.
        typed_name: The words the admin types to accept a line on a safety
            part; ``None`` for any other part.
        section: The settings-page section the line belongs to.
        reach: Whom an accepted change reaches, in words.
    """

    label: str
    readers: tuple[Mapping[str, str | None], ...]
    typed_name: str | None
    section: str
    reach: str

    def view(self) -> dict[str, Any]:
        """The words as JSON fields of a served line."""
        return {
            "label": self.label,
            "readers": [dict(reader) for reader in self.readers],
            "section": self.section,
            "reach": self.reach,
        }

    def reader_words(self) -> list[str]:
        """Each reader as one phrase: who reads the part, then when."""
        return [
            " ".join(w for w in (reader["name"] or reader["audience"], reader["read"]) if w)
            for reader in self.readers
        ]


def _reader(reader: Any, words: Mapping[str, Any]) -> dict[str, str | None]:
    """One reader in plain words: a helper or skill by its name, else its audience."""
    home_kind, _, home_name = reader.home.partition(":")
    named = home_kind in {"helper", "skill"} and home_name
    return {
        "name": home_name if named else None,
        "audience": None if named else words["audience"].get(reader.reader.partition(":")[0]),
        "read": words["read"].get(reader.read),
    }


def _person_readers() -> tuple[Any, ...]:
    """The readers of a person's own text: the login's main session, always."""
    from osprey.agent_runner.build_artifacts.catalog import piece_readers

    return piece_readers("main", "always", ("claude-md",))


def line_words(handle: str, row: Any | None) -> LineWords | None:
    """The words of a line on *handle*, from its piece's record row.

    Args:
        handle: The line's handle.
        row: The piece's record row; ``None`` when the caller holds none, in
            which case a bundled piece is read from the catalog.

    Returns:
        ``None`` for a handle that names no text.
    """
    found = text_handle_of(handle)
    if found is None:
        return None
    kind, name = found
    words = assistant_words()
    tray = _tray_words()
    if kind is PERSON_TEXT:
        people = row.readers if row is not None and row.readers else _person_readers()
        return LineWords(
            label=words["person_title"],
            readers=tuple(_reader(r, words) for r in people),
            typed_name=None,
            section=ASSISTANT_SECTION,
            reach=f"{tray['applies_to']} {name} {tray['only']}",
        )
    if row is None:
        row = base_row(name)
    if row is None:
        label = _assistant_section().label
        readers: Iterable[Any] = ()
        safety = False
    else:
        heading = opening_heading(row.source)
        label = row.title or (
            quoted(heading) if heading else row.description or _assistant_section().label
        )
        readers = row.readers
        safety = bool(row.safety)
    return LineWords(
        label=label,
        readers=tuple(_reader(r, words) for r in readers),
        typed_name=_plain(label) if safety else None,
        section=ASSISTANT_SECTION,
        reach=tray["every_login"],
    )


def _tray_words() -> Mapping[str, Any]:
    from osprey.settings_registry import registry

    tray: Mapping[str, Any] = registry().change_copy["tray"]
    return tray


def _strip_frontmatter(text: str) -> tuple[Mapping[str, Any], str]:
    from osprey.cli.profile_conventions import _read_frontmatter

    frontmatter, body = _read_frontmatter(text)
    return frontmatter or {}, body


def _shipped_source(piece: Any) -> str:
    """A bundled piece's installed source, without its frontmatter."""
    import osprey.templates

    path = Path(osprey.templates.__file__).parent / "claude_code" / piece.source
    return _strip_frontmatter(path.read_text(encoding="utf-8"))[1]


def base_row(
    name: str, text: str | None = None, profile_dir: Path | None = None
) -> PieceRow | None:
    """The record row of piece *name* as a deployment base holds it.

    Args:
        name: The piece.
        text: The deployment's file of the piece, frontmatter and all, when the
            base has one; ``None`` reads a bundled piece's installed source.
        profile_dir: The base's profile directory, which a deployment's own
            piece is loaded from (its readers and description).

    Returns:
        ``None`` for a piece neither bundled nor loadable from *profile_dir*.
    """
    from osprey.agent_runner.build_artifacts.catalog import instruction_pieces

    words = assistant_words()
    bundled = instruction_pieces().get(name)
    piece = bundled
    if piece is None and profile_dir is not None:
        piece = _deployment_piece(name, profile_dir)
    if piece is None or piece.kind != "authored":
        return None
    if text is not None:
        source = _strip_frontmatter(text)[1]
    elif bundled is not None:
        source = _shipped_source(bundled)
    else:
        return None
    title = piece_title(
        piece, headed=has_own_heading(source), bundled=bundled is not None, words=words
    )
    return PieceRow(
        name=name,
        owner=piece.owner,
        safety=piece.safety,
        readers=tuple(piece.readers),
        title=title,
        source=source,
        description=piece.description or "",
    )


def _deployment_piece(name: str, profile_dir: Path) -> Any:
    """The deployment's own piece *name* as the build loads it; ``None`` when unloadable."""
    from osprey.cli.profile_conventions import load_deployment_pieces

    try:
        pieces = load_deployment_pieces(profile_dir)
    except Exception:  # an invalid file is the build's refusal, not the label's
        return None
    return next((piece for piece in pieces.extra_pieces if piece.name == name), None)
