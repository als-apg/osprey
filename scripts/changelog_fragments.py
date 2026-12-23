#!/usr/bin/env python3
r"""Changelog fragments — one small file per change instead of one shared section.

Two pull requests that both append a bullet to ``CHANGELOG.md``'s
``## [Unreleased]`` section collide on the same lines, whichever merges first.
So no pull request writes that section any more. Each writes one small file
under ``changelog.d/`` instead, and the release fold collects them.

This module is both halves of that arrangement: ``check`` is the gate CI and
``scripts/check.py`` run, ``apply`` is the fold the release skill runs. It
imports nothing outside the standard library and shells out to git only from
``main``, through an injectable runner.

Fragment files
--------------
``changelog.d/<name>.<type>.md``, matching::

    ^(?P<name>[A-Za-z0-9][A-Za-z0-9_-]*)\.(?P<type>[a-z]+)\.md$

``<name>`` is the issue number when the change has one (``745.fixed.md``,
``745-gate.fixed.md``) and a short slug otherwise (``gate.fixed.md``). A name
whose leading digits are followed by ``-`` or by the end of the name IS an
issue reference: ``apply`` appends `` (#745)`` to the rendered bullet. That
rule has one sharp edge, and it is deliberate — ``2026-cleanup.changed.md``
renders ``(#2026)``, so a name must never begin with a date or any other
number that is not an issue. A slug name gets no reference appended and may
end its own text with a hand-written ``(#735, #737)``.

``<type>`` is one of:

===============  ==========================================================
``added``        new capability
``changed``      behaviour of something that already existed
``deprecated``   still works, on its way out
``removed``      gone
``fixed``        a bug
``security``     a vulnerability or a hardening change
``internal``     work users never see — satisfies the gate, renders nothing
===============  ==========================================================

The first six become ``### Added`` … ``### Security`` headings in
Keep-a-Changelog order. ``internal`` renders nothing at all: it exists so a
refactor that touches shipped code can pass the gate honestly instead of
inventing a user-facing sentence.

Body
----
The body is the bullet's text *without* the leading ``- ``: one or two
user-facing sentences, present tense, hand-wrapped. It is copied verbatim, so
blank lines, sub-bullets and fenced blocks written at column 0 all survive the
fold, and a bold opener (``**Breaking change:** …``) is fine. Rejected: an
empty body, a first line that already carries a list marker, a heading or a
fence, and — for a name that already supplies the issue reference — a trailing
``(#745)`` at the end of the opening paragraph, which would render twice.

Text is read as UTF-8 — a byte-order mark, which some Windows editors write
by default, is stripped rather than shipped as an invisible first character —
with ``\r\n`` and ``\r`` normalized to ``\n``, and leading and trailing blank
lines are stripped before anything else looks at it.
``README.md`` is skipped by name and is the only permanent resident of the
directory, which is flat.

Apply
-----
``apply`` validates every fragment, then folds them into ``## [Unreleased]``
in filename order: each bullet goes directly under its own ``### <Type>``
heading and that heading's single blank line, and headings that do not exist
yet are created at the top of the block in Keep-a-Changelog order. Existing
headings are never merged or reordered — the file is 6000 lines old and
rewriting it is not this tool's business. The whole text is built in memory
and written once; then the fragment files are deleted, ``internal`` ones
included, and the report says what to stage.

Check
-----
``check`` reads one pull request's diff and asks three things of it: a change
under a gated directory brings a fragment with it (but for the dependency
manifests in ``RELEASE_LISTED``, whose updates ``scripts/dependency_changes.py``
writes up at the release), ``## [Unreleased]`` is not
written by hand, and fragments come out only in a shape that keeps their text.
Two shapes keep it — the release rotation, which empties ``[Unreleased]`` into
a new dated section, and the pre-tag top-up, which folds fragments that landed
afterwards into a release section whose tag is not cut yet. A fragment that
a change in the same range supersedes — it describes a fix to something that
change removes — may also go, when a commit message in the range names it in a
``Retires-fragment: <file name>`` trailer, one trailer per fragment.
``gate_failures`` states all three rules in full.

Trees
-----
The repository keeps one changelog per tag stream it releases on. The
framework's is ``CHANGELOG.md`` with ``changelog.d/`` at the root, released on
``v*`` tags. ``osprey-connectors`` and ``osprey-facility``
each keep their own beside their code (``packages/<package>/CHANGELOG.md`` with
``packages/<package>/changelog.d/``), released on their own
``<package>-v*`` tags. Each pair is a *tree* (``TREES``), and every rule
above holds per tree, over the paths inside it:

* a change to a package's ``src/``, ``pyproject.toml`` or ``README.md`` (what
  ships in its wheel and on its PyPI page) needs a fragment in **its**
  ``changelog.d/``; a root fragment does not count for it, nor does one of its
  fragments count for a framework change. A pull request touching both brings
  one of each;
* a package tree is carved out of the framework's: the root gate's
  ``packages/`` prefix no longer reaches ``packages/<package>/``;
* the pre-tag top-up asks the remote for the tree's own tag
  (``<package>-v<version>``).

``check`` runs every tree; a tree the diff does not touch is only validated.
``apply`` folds one tree, the framework's unless ``--root`` names another.

Usage
-----
    python scripts/changelog_fragments.py check [--base origin/main] [--root <tree>] [--worktree]
    python scripts/changelog_fragments.py apply [--root packages/osprey-connectors]

Exit codes
----------
0   nothing to report
1   something a contributor fixes: a malformed fragment, a missing one, a
    hand-written bullet in ``## [Unreleased]``, a deleted fragment
2   something the environment has to fix: an unresolvable base ref, no common
    ancestor, a git call that failed
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from collections.abc import Callable, Collection, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TextIO

TYPES = ("added", "changed", "deprecated", "removed", "fixed", "security", "internal")
RENDERED_TYPES = TYPES[:6]
# Both derived from RENDERED_TYPES so none of the three can drift: a type added
# to TYPES ahead of `internal` gets its heading, and its place in the fold's
# order, for free; one that renders nothing never gets either.
HEADING_FOR = {type_: type_.capitalize() for type_ in RENDERED_TYPES}
HEADING_ORDER = tuple(HEADING_FOR.values())
# plugins/ holds the shipped skills.
GATED_PREFIXES = ("src/", "packages/", "plugins/")
#: Gated files that need no fragment: scripts/dependency_changes.py lists what
#: they change, for every release, from the release tag before it. A test holds
#: this to that script's own list.
RELEASE_LISTED = (
    "src/osprey/apps/js_check/package.json",
    "src/osprey/apps/js_check/package-lock.json",
)
FRAGMENT_DIR = "changelog.d"
CHANGELOG = "CHANGELOG.md"
KEEP = "README.md"
REPO_ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Tree:
    """One changelog and its fragment directory, released on one tag stream.

    *root* is the tree's repository-relative directory, ``""`` for the
    repository itself. *gated* and every path the gate reads for the tree are
    relative to it, so the rules apply unchanged inside a package directory.
    *tag_prefix* spells the tree's release tag as ``<tag_prefix><version>``.
    """

    root: str
    gated: tuple[str, ...]
    tag_prefix: str

    @property
    def prefix(self) -> str:
        """*root* as a path prefix: ``""`` or ``"<root>/"``."""
        return f"{self.root}/" if self.root else ""


FRAMEWORK_TREE = Tree(root="", gated=GATED_PREFIXES, tag_prefix="v")
#: What ships in the connectors wheel and on its PyPI page. Its tests are not
#: gated, as the framework's tests/ is not.
CONNECTORS_TREE = Tree(
    root="packages/osprey-connectors",
    gated=("src/", "pyproject.toml", "README.md"),
    tag_prefix="osprey-connectors-v",
)
#: What ships in the facility wheel and on its PyPI page, gated as the
#: connectors' is.
FACILITY_TREE = Tree(
    root="packages/osprey-facility",
    gated=("src/", "pyproject.toml", "README.md"),
    tag_prefix="osprey-facility-v",
)
#: ``packages/osprey-panels`` is not published, so it has no tree of its own:
#: its paths fall under the framework's ``packages/`` prefix like any other
#: workspace member's.
TREES = (FRAMEWORK_TREE, CONNECTORS_TREE, FACILITY_TREE)


def tree_paths(tree: Tree, paths: Iterable[str], trees: Sequence[Tree] = TREES) -> list[str]:
    """The *paths* inside *tree*, relative to its root.

    A path under a tree nested inside *tree* belongs to that tree alone, so the
    repository's tree sees nothing of ``packages/osprey-connectors/``.
    """
    nested = [
        other.prefix
        for other in trees
        if other.prefix != tree.prefix and other.prefix.startswith(tree.prefix)
    ]
    return [
        path[len(tree.prefix) :]
        for path in paths
        if path.startswith(tree.prefix) and not path.startswith(tuple(nested))
    ]


NAME_RE = re.compile(r"^(?P<name>[A-Za-z0-9][A-Za-z0-9_-]*)\.(?P<type>[a-z]+)\.md$")
REF_RE = re.compile(r"^(\d+)(?:-|$)")
FIRST_LINE_REJECT_RE = re.compile(r"^(?:[-*+]\s|#{1,6}\s|```|~~~)")
PARAGRAPH_END_RE = re.compile(r"^(?:[-*+]\s|```)")
TRAILING_REF_RE = re.compile(r"\(#\d+\)\s*$")
UNRELEASED_RE = re.compile(r"^## \[Unreleased\]\s*$")
SECTION_END_RE = re.compile(r"^## \[")
RELEASE_HEADING_RE = re.compile(r"^## \[(?P<version>[^\]]+)\]")
TYPE_HEADING_RE = re.compile(r"^### (Added|Changed|Deprecated|Removed|Fixed|Security)\s*$")
BULLET_RE = re.compile(r"^- ")
SECTION_BULLET_RE = re.compile(r"^\s*[-*+] ")
PLAIN_REF_RE = re.compile(r"^[A-Za-z0-9._-]+$")
RETIRES_TRAILER = "Retires-fragment"
RETIRES_RE = re.compile(rf"^{RETIRES_TRAILER}:[ \t]*(?P<name>\S+)[ \t]*$", re.MULTILINE)

#: One git invocation: argv in, a finished process out. ``main`` takes one so
#: the tests can answer git from a table instead of building a repository.
Runner = Callable[[list[str]], subprocess.CompletedProcess[str]]

# Every rejection that has anything to do with the type names spells all seven
# out. A contributor who has just been told "no" should not have to open this
# file, or the README, to find out what "yes" looks like.
_VOCABULARY = f"use one of {', '.join(TYPES)} ({TYPES[-1]} satisfies the gate and renders nothing)"


class FragmentError(ValueError):
    """Something a contributor can fix in the fragment itself.

    Raised for every malformed name, encoding and body. ``validate_dir``
    collects these rather than stopping at the first, so one run of the gate
    reports every offender.
    """


class ProbeError(RuntimeError):
    """A question the pre-tag top-up asks that git could not answer.

    Raised by the tag probe ``_check`` binds to git, for an unreachable or
    refusing remote. The top-up is refused when one is raised, so an
    environment that cannot confirm the shape never widens what the gate lets
    through.
    """


#: Does this version already carry a tag on the remote? The one question the
#: pre-tag top-up asks that the diff cannot answer, injected so that
#: ``gate_failures`` stays a function of its arguments and the tests answer it
#: from a table instead of a repository. May raise ``ProbeError``.
TagProbe = Callable[[str], bool]


@dataclass(frozen=True)
class Fragment:
    """One validated fragment file.

    ``lines`` is the body already normalized to LF and trimmed of leading and
    trailing blank lines, so everything downstream — the ref placement, the
    rendered bullet — can index it without re-deriving that.
    """

    path: Path
    name: str
    type: str
    ref: str | None
    lines: tuple[str, ...]


def parse_fragment_name(filename: str) -> tuple[str, str, str | None]:
    """Split ``<name>.<type>.md`` into ``(name, type, ref)``.

    ``ref`` is the leading digit run of ``<name>`` when that run is followed by
    ``-`` or ends the name, and ``None`` otherwise. It is a string because it
    goes straight back into text as ``(#745)``.

    Raises ``FragmentError`` on a name that does not match the grammar or that
    carries a type outside the vocabulary.
    """
    match = NAME_RE.match(filename)
    if match is None:
        raise FragmentError(
            f"{filename}: not a fragment name — use <name>.<type>.md, such as "
            f"745.fixed.md (the issue number) or gate.fixed.md (a slug); for <type>, "
            f"{_VOCABULARY}"
        )
    name, type_ = match.group("name"), match.group("type")
    if type_ not in TYPES:
        raise FragmentError(f'{filename}: unknown type "{type_}" — {_VOCABULARY}')
    ref_match = REF_RE.match(name)
    return name, type_, ref_match.group(1) if ref_match else None


def _split_lines(text: str) -> list[str]:
    """Split *text* into LF lines, keeping leading and trailing blanks.

    The one place line endings are normalized. The gate compares two versions
    of ``CHANGELOG.md`` line for line, and a blank line that one side has and
    the other does not is exactly the kind of edit it is looking at, so this
    trims nothing; ``normalize_lines`` is the trimming variant for fragments.
    """
    return text.replace("\r\n", "\n").replace("\r", "\n").split("\n")


def normalize_lines(text: str) -> list[str]:
    """Split *text* into LF lines with leading and trailing blank lines dropped.

    Editors and platforms disagree about line endings and about whether a file
    ends with a newline; none of that is allowed to reach the rendered bullet,
    where it would show up as a stray blank line inside ``CHANGELOG.md``.
    """
    lines = _split_lines(text)
    while lines and not lines[0].strip():
        lines.pop(0)
    while lines and not lines[-1].strip():
        lines.pop()
    return lines


def opening_paragraph_end(lines: Sequence[str]) -> int:
    """Index of the last line of the opening paragraph.

    The opening paragraph is the run of lines that make up the bullet's own
    sentence, which is where the issue reference belongs — appending it to the
    body's last line would park ``(#745)`` after a sub-bullet or inside a
    fenced block. The paragraph ends at the first blank line or at the first
    column-0 list marker or fence; a hand-wrapped continuation line, including
    one that opens with ``**``, does not end it.

    An empty body has no opening paragraph and yields 0, so no caller ever
    receives ``-1`` and indexes from the wrong end.
    """
    for index in range(1, len(lines)):
        line = lines[index]
        if not line.strip() or PARAGRAPH_END_RE.match(line):
            return index - 1
    return max(len(lines) - 1, 0)


def load_fragment(path: Path) -> Fragment:
    """Read and validate one fragment file.

    Read as ``utf-8-sig``, so a byte-order mark is dropped instead of becoming
    the bullet's invisible first character; plain UTF-8 decodes unchanged.

    Raises ``FragmentError`` naming the file for: a name outside the grammar or
    vocabulary, a file that cannot be read, bytes that are not UTF-8, an empty
    body, a body that opens with a list marker/heading/fence, and a duplicated
    issue reference (only for a name that already supplies one — a slug
    fragment is free to end its own text with ``(#735, #737)``).
    """
    name, type_, ref = parse_fragment_name(path.name)
    try:
        text = path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError as exc:
        raise FragmentError(f"{path.name}: not valid UTF-8 — save the file as UTF-8 text") from exc
    except OSError as exc:
        # An unreadable fragment is the contributor's to fix like any other
        # malformed one, and ``validate_dir`` should list it with the rest
        # rather than the gate dying on it with a traceback.
        raise FragmentError(f"{path.name}: cannot read — {exc.strerror or exc}") from exc
    lines = normalize_lines(text)
    if not lines:
        raise FragmentError(f"{path.name}: empty — write one user-facing sentence")
    if FIRST_LINE_REJECT_RE.match(lines[0]):
        raise FragmentError(
            f"{path.name}: a fragment must open with prose — drop the leading marker "
            f"(the fold writes the '- ' itself)"
        )
    if ref is not None and TRAILING_REF_RE.search(lines[opening_paragraph_end(lines)]):
        raise FragmentError(
            f"{path.name}: the issue ref comes from the filename — drop it from the text "
            f"(the fold appends ' (#{ref})')"
        )
    return Fragment(path=path, name=name, type=type_, ref=ref, lines=tuple(lines))


def validate_dir(directory: Path) -> tuple[list[Fragment], list[str]]:
    """Load every fragment in *directory*, returning the good and the bad.

    Errors are collected, never raised, so one run reports every offender.
    ``README.md`` is skipped by name — it is the directory's own documentation
    and the only file that stays. Files that are not ``*.md`` are ignored
    (editor droppings, ``.DS_Store``); subdirectories are an error, because the
    directory is flat and a fragment hiding in one would silently never ship.
    A directory that does not exist is empty, not an error: a checkout from
    before this landed still has to pass the gate.
    """
    fragments: list[Fragment] = []
    errors: list[str] = []
    if not directory.is_dir():
        return fragments, errors
    for entry in sorted(directory.iterdir()):
        if entry.name == KEEP:
            continue
        if entry.is_dir():
            errors.append(f"{entry.name}/: {FRAGMENT_DIR}/ is flat — no subdirectories")
            continue
        if entry.suffix != ".md":
            continue
        try:
            fragments.append(load_fragment(entry))
        except FragmentError as exc:
            errors.append(str(exc))
    return fragments, errors


def unreleased_span(lines: Sequence[str]) -> tuple[int, int] | None:
    r"""Locate the ``## [Unreleased]`` section as ``(heading, end)`` indices.

    ``lines[heading]`` is the heading itself and ``end`` is exclusive, so the
    block both the gate and the fold work on is ``lines[heading + 1:end]``. The
    section ends at the next release heading — ``^## \[`` and nothing else, the
    same terminator ``release.yml`` uses — so a bracket-less ``## Notes``
    written inside the block is part of it, while ``## [2026.8.0]`` closes it
    even before the release date has been filled in. An ``[Unreleased]`` that is
    the last section runs to the end of the file.

    Returns ``None`` when the heading is absent; every caller has something
    different to say about that, so this one says nothing.
    """
    for heading in range(len(lines)):
        if UNRELEASED_RE.match(lines[heading]):
            for end in range(heading + 1, len(lines)):
                if SECTION_END_RE.match(lines[end]):
                    return heading, end
            return heading, len(lines)
    return None


def _unreleased_block(lines: Sequence[str]) -> list[str] | None:
    """The lines inside ``## [Unreleased]``, or ``None`` when the heading is absent."""
    span = unreleased_span(lines)
    if span is None:
        return None
    return list(lines[span[0] + 1 : span[1]])


def is_empty_block(block: Sequence[str]) -> bool:
    """True when *block* holds no non-blank line.

    That is the state a release rotation leaves behind — the section is emptied
    down to a single blank line — and it is what tells the gate that a pull
    request which touched ``## [Unreleased]`` or deleted fragments is the
    release, not a contributor writing a bullet by hand.
    """
    return not any(line.strip() for line in block)


def render_bullet(frag: Fragment) -> list[str]:
    """Render *frag* as the lines of one ``CHANGELOG.md`` bullet.

    The first line gets ``- `` and every line after it two spaces. That indent
    is what keeps a sub-bullet a sub-bullet and a fenced block fenced once the
    body sits inside a list item; apart from it the body is copied unchanged,
    so a fence survives byte for byte. A blank line stays blank rather than
    becoming two spaces, because trailing whitespace in ``CHANGELOG.md`` is
    somebody else's diff noise later.

    The issue reference, when the filename supplies one, is appended to the end
    of the opening paragraph *before* any prefixing — ``opening_paragraph_end``
    explains why that is not simply the body's last line.

    Raises ``FragmentError`` for an ``internal`` fragment. It renders nothing
    at all, so a caller asking for its bullet has skipped the check that keeps
    it out of the changelog, and rendering one anyway would ship exactly the
    sentence the type exists to avoid writing.
    """
    if frag.type == "internal":
        raise FragmentError(
            f"{frag.path.name}: an internal fragment renders nothing — "
            f"the fold skips it and deletes the file"
        )
    lines = list(frag.lines)
    if frag.ref is not None:
        end = opening_paragraph_end(lines)
        lines[end] = f"{lines[end]} (#{frag.ref})"
    return ["- " + lines[0]] + ["  " + line if line else "" for line in lines[1:]]


def _type_heading_index(lines: Sequence[str], heading: str) -> int | None:
    """Index of the first ``### <heading>`` line inside ``## [Unreleased]``.

    The search is confined to that block, so the identically named heading of
    an already-released section — the file has one ``### Fixed`` per release —
    is never touched. It stops at the first match, so a block that has somehow
    grown two ``### Fixed`` headings gets its bullets in the one a reader
    reaches first rather than in whichever came last.
    """
    span = unreleased_span(lines)
    if span is None:
        return None
    start, end = span
    for index in range(start + 1, end):
        match = TYPE_HEADING_RE.match(lines[index])
        if match is not None and match.group(1) == heading:
            return index
    return None


def _insert_after_heading(lines: list[str], index: int, block: Sequence[str]) -> None:
    """Insert *block* after ``lines[index]`` and that heading's single blank line.

    Headings in this file are followed by one blank line; where one is missing
    it is supplied rather than the bullets being welded onto the heading text.
    New bullets sit directly on top of whatever bullet was already there — the
    same shape a hand-written entry would have had. A blank line is added below
    them only when the block would otherwise run straight into a heading, which
    happens when the type heading being written to had no bullets at all; a
    bullet already under that heading needs no separator and must not get one,
    and a block that already ends blank — the created-headings block does —
    must not get a second.
    """
    at = index + 1
    if at < len(lines) and not lines[at].strip():
        at += 1
    else:
        lines.insert(at, "")
        at += 1
    lines[at:at] = block
    below = at + len(block)
    if below < len(lines) and lines[below].startswith("#") and block and block[-1].strip():
        lines.insert(below, "")


def apply_fragments(text: str, fragments: Sequence[Fragment]) -> tuple[str, list[str]]:
    """Fold *fragments* into the ``## [Unreleased]`` section of *text*.

    Bullets are grouped by their type's heading and ordered within a group by
    filename — a plain string sort, so ``115`` precedes ``745`` and a slug
    sorts after both. A heading that already exists receives its bullets in
    place, wherever in the block it sits; one that does not is created at the
    top of the block in Keep-a-Changelog order. Existing headings are never
    merged, moved or reordered: this runs once per release against a file whose
    history is 6000 lines long, and rewriting that is not its business.

    ``internal`` fragments render nothing. They still appear in the report,
    because the release still has to delete their files.

    Returns the new text — LF throughout, exactly one trailing newline — and
    one report line per fragment, in the order the fold used, with the
    ``internal`` ones last. An empty *fragments* hands *text* back untouched.

    Raises ``FragmentError`` when *text* has no ``## [Unreleased]`` heading,
    which means the rotation has already happened and the fold has nowhere to
    write; that check runs before the empty-*fragments* shortcut, because a
    changelog in that state is worth hearing about either way.
    """
    lines = _split_lines(text)
    if lines and lines[-1] == "":
        lines.pop()
    span = unreleased_span(lines)
    if span is None:
        raise FragmentError("no ## [Unreleased] heading — run apply before the release rotation")
    # Every insertion below lands after this line, so its index never moves and
    # the creation pass can use it without re-locating the section.
    unreleased_index = span[0]
    if not fragments:
        return text, []

    grouped: dict[str, list[Fragment]] = {}
    internal: list[Fragment] = []
    for frag in fragments:
        if frag.type == "internal":
            internal.append(frag)
        else:
            grouped.setdefault(HEADING_FOR[frag.type], []).append(frag)
    for bucket in grouped.values():
        bucket.sort(key=lambda frag: frag.path.name)
    internal.sort(key=lambda frag: frag.path.name)

    report = [
        f"{FRAGMENT_DIR}/{frag.path.name} -> ### {heading}"
        + (f" (#{frag.ref})" if frag.ref is not None else "")
        for heading in HEADING_ORDER
        for frag in grouped.get(heading, ())
    ]
    report += [f"{FRAGMENT_DIR}/{frag.path.name} -> internal, not rendered" for frag in internal]
    if not grouped:
        return text, report

    # Existing headings first: creating the new ones afterwards puts them at the
    # top of the block without having to track how far the earlier inserts moved
    # everything below them.
    pending: list[tuple[str, list[str]]] = []
    for heading in HEADING_ORDER:
        group = grouped.get(heading)
        if not group:
            continue
        bullets = [line for frag in group for line in render_bullet(frag)]
        index = _type_heading_index(lines, heading)
        if index is None:
            pending.append((heading, bullets))
        else:
            _insert_after_heading(lines, index, bullets)

    if pending:
        created: list[str] = []
        for heading, bullets in pending:
            created += [f"### {heading}", "", *bullets, ""]
        _insert_after_heading(lines, unreleased_index, created)

    while lines and not lines[-1].strip():
        lines.pop()
    return "\n".join(lines) + "\n", report


def needs_fragment(changed: Iterable[str], gated: Sequence[str] = GATED_PREFIXES) -> bool:
    """True when any changed path lives under a gated directory.

    The prefixes carry their trailing slash, so the test is directory-scoped:
    ``src/osprey/cli.py`` is gated, ``srcs/x.py`` and ``docs/source/x.rst`` are
    not, and neither is a ``src/`` nested somewhere below the repo root.

    A ``RELEASE_LISTED`` file is not: the release writes its entry itself.
    """
    return any(path.startswith(tuple(gated)) for path in changed if path not in RELEASE_LISTED)


def _fragment_dir_paths(paths: Iterable[str]) -> list[str]:
    """Every path under ``changelog.d/`` that is not its README."""
    prefix = f"{FRAGMENT_DIR}/"
    keep = f"{prefix}{KEEP}"
    return [path for path in paths if path.startswith(prefix) and path != keep]


def _named_fragment_paths(paths: Iterable[str]) -> list[str]:
    """Fragment-directory paths whose filename is a valid fragment name.

    ``NAME_RE`` admits no ``/``, so a file smuggled into a subdirectory fails
    here too — which is what the flat-directory rule wants, since such a file
    would never be folded in.
    """
    prefix = f"{FRAGMENT_DIR}/"
    return [path for path in _fragment_dir_paths(paths) if NAME_RE.match(path[len(prefix) :])]


def _retyped_fragments(added: Iterable[str], deleted: Iterable[str]) -> dict[str, str]:
    """Deleted fragment paths paired with the added path that carries the same name.

    A fragment's type lives in its filename, so changing the type renames the
    file. The diff is read without rename detection, and the change arrives as
    one added and one deleted path with a common ``<name>``. Pairing them is
    what tells a retype from a deletion: the entry is still there, under a new
    heading.
    """
    prefix = f"{FRAGMENT_DIR}/"

    def name_of(path: str) -> str | None:
        match = NAME_RE.match(path[len(prefix) :])
        return match.group("name") if match else None

    added_by_name = {name_of(path): path for path in _named_fragment_paths(added)}
    return {
        path: added_by_name[name]
        for path in _named_fragment_paths(deleted)
        if (name := name_of(path)) in added_by_name
    }


def retired_fragments(messages: str) -> set[str]:
    """Fragment file names named by a ``Retires-fragment:`` trailer in *messages*.

    *messages* is the concatenated commit messages of the checked range. Each
    trailer names exactly one file by its name inside ``changelog.d/``
    (``745.fixed.md``), and the line must hold nothing else, so a sentence that
    merely mentions the trailer retires nothing.
    """
    return {match.group("name") for match in RETIRES_RE.finditer(messages)}


def _listed(paths: Sequence[str], limit: int = 5) -> list[str]:
    """*paths* as detail lines, truncated to *limit* with a count of the rest.

    A refactor can touch a hundred files; the point of the list is to show the
    contributor which change tripped the gate, and five is enough for that.
    """
    shown = list(paths[:limit])
    if len(paths) > limit:
        shown.append(f"+{len(paths) - limit} more")
    return shown


def _bullet_count(block: Sequence[str]) -> int:
    """Number of top-level bullets in *block*."""
    return sum(1 for line in block if BULLET_RE.match(line))


def _release_count(lines: Sequence[str]) -> int:
    """Number of ``## [`` headings in *lines*, ``[Unreleased]`` included.

    This is how the gate recognizes the release pull request, and it has to be
    a *transition*: once fragments are carrying the changelog, ``[Unreleased]``
    is empty on every ordinary pull request too, so an empty block on its own
    says nothing. Cutting a release is the one thing that adds a heading —
    compare the count on both sides and only the release moves.
    """
    return sum(1 for line in lines if SECTION_END_RE.match(line))


def newest_release_span(lines: Sequence[str]) -> tuple[int, int, str] | None:
    """The newest release section as ``(heading, end, version)``.

    The newest release is the first ``## [`` heading that is not
    ``[Unreleased]`` — the file is newest-first — and *end* is exclusive, so
    the section's own lines are ``lines[heading:end]``. *version* is the text
    inside the brackets, which is what the tag spells as ``v<version>``.

    Returns ``None`` when the file has no released section at all, which is
    every changelog before its first release.
    """
    for heading in range(len(lines)):
        if UNRELEASED_RE.match(lines[heading]):
            continue
        match = RELEASE_HEADING_RE.match(lines[heading])
        if match is None:
            continue
        for end in range(heading + 1, len(lines)):
            if SECTION_END_RE.match(lines[end]):
                return heading, end, match.group("version")
        return heading, len(lines), match.group("version")
    return None


def _section_bullets(lines: Sequence[str], span: tuple[int, int, str]) -> int:
    """Number of list items in the section *span* names, at any depth.

    Nesting is counted because a release section is written by hand: an entry
    that arrives as a fragment's own bullet often lands as a sub-bullet under a
    heading that was already there.
    """
    return sum(1 for line in lines[span[0] : span[1]] if SECTION_BULLET_RE.match(line))


def _pre_tag_topup(
    changed: Sequence[str],
    gone: Sequence[str],
    retyped: dict[str, str],
    head_lines: Sequence[str],
    base_lines: Sequence[str],
    tagged: TagProbe | None,
) -> tuple[str | None, str | None]:
    """Decide whether *gone* is a fold into a release section with no tag yet.

    A release rotates ``[Unreleased]`` into a dated section and merges; the tag
    is cut afterwards. Fragments that land in between belong in that section —
    it is the list of what the tag will contain — so folding them in is the
    correction, not a deletion to be restored. Five things have to hold, and
    every one of them is what keeps this from reading an ordinary pull request
    as the fold:

    * ``[Unreleased]`` is empty on both sides — the fold writes into the
      release section, so a bullet in ``[Unreleased]`` is somebody else's edit;
    * nothing changed but ``CHANGELOG.md`` and the fragments themselves;
    * no release was cut: the heading count is the same and the newest release
      heading is byte-identical, so the section being written to is the one
      that was already there;
    * that version has no tag on the remote — once the tag exists the section
      is what it shipped, and a fragment folded in afterwards would describe a
      release it was never part of;
    * that section gained entries, which is what ties the deletion to a fold
      rather than to a lost file. It is a count and not a text match: release
      notes are written, not generated, so one bullet routinely carries what
      two fragments said, in words neither of them used. Fragments that are all
      ``internal`` are exempt — they render nothing, so a fold of them alone
      has nothing to add.

    Returns ``(ok_line, note)``. *ok_line* is the report line when the shape
    holds; *note* is the one detail line explaining a git call that could not
    answer, so a refusal caused by the environment says so instead of reading
    as a contributor's mistake. Both are ``None`` when the diff is simply not
    this shape.
    """
    if tagged is None:
        return None, None
    head_block = _unreleased_block(head_lines)
    base_block = _unreleased_block(base_lines)
    if head_block is None or base_block is None:
        return None, None
    if not is_empty_block(head_block) or not is_empty_block(base_block):
        return None, None
    allowed = {CHANGELOG, *gone, *retyped, *retyped.values()}
    if CHANGELOG not in changed or not set(changed) <= allowed:
        return None, None
    if _release_count(head_lines) != _release_count(base_lines):
        return None, None
    head_span = newest_release_span(head_lines)
    base_span = newest_release_span(base_lines)
    if head_span is None or base_span is None:
        return None, None
    if head_lines[head_span[0]] != base_lines[base_span[0]]:
        return None, None

    prefix = f"{FRAGMENT_DIR}/"
    parsed = [NAME_RE.match(path[len(prefix) :]) for path in gone]
    if any(match is None for match in parsed):
        return None, None
    renders = any(match.group("type") != "internal" for match in parsed if match is not None)
    if renders and _section_bullets(head_lines, head_span) <= _section_bullets(
        base_lines, base_span
    ):
        return None, None

    version = head_span[2]
    try:
        if tagged(version):
            return None, None
    except ProbeError as exc:
        return None, str(exc)

    return f"✓ pre-tag top-up: {len(gone)} fragment(s) folded into ## [{version}] (untagged)", None


def gate_failures(
    changed: Sequence[str],
    added: Sequence[str],
    deleted: Sequence[str],
    head_text: str,
    base_text: str,
    tagged: TagProbe | None = None,
    retired: Collection[str] = (),
    gated: Sequence[str] = GATED_PREFIXES,
    fragment_dir: str = FRAGMENT_DIR,
) -> tuple[list[str], list[str]]:
    """Apply the three pull-request rules to one diff.

    *changed*, *added* and *deleted* are repository-relative paths from
    ``git diff --name-status`` between the merge base and HEAD; *head_text* and
    *base_text* are the two versions of ``CHANGELOG.md``. *tagged* answers the
    one question rule 3's top-up shape asks outside the diff; without it that
    shape is never recognized. *retired* holds the fragment file names the
    range's commit messages retire (``retired_fragments``). *gated* is the
    tree's gated prefixes; every path is relative to the tree's root, and
    *fragment_dir* is the tree's fragment directory as the remedies name it
    (``packages/osprey-connectors/changelog.d``). Nothing
    here touches the filesystem or git, so the caller decides where the diff
    came from.

    The rules:

    1. A change under a ``GATED_PREFIXES`` directory needs a fragment *added* by
       this pull request. One already in the tree does not count. Under
       ``--worktree`` a staged, unstaged or untracked fragment is added;
       otherwise only a committed one is.
    2. ``## [Unreleased]`` must come out of the merge base unchanged. Three
       shapes are allowed through: the release rotation, which empties it; a
       pull request that changes ``CHANGELOG.md`` and nothing else without
       growing the bullet count, which is a correction; and a head whose block
       is byte-identical to the base's.
    3. Fragments come out in two shapes. One is that rotation. The other is
       the pre-tag top-up: a release section is written but its tag is not cut
       yet, and fragments that landed in between are folded into it, which
       ``_pre_tag_topup`` recognizes. A fragment whose type changed is renamed,
       not deleted: the same ``<name>`` reappears under the new type, and that
       pair is reported as a retype. A retype adds no entry, so it does not
       satisfy rule 1 either. A deleted fragment named in *retired* is
       accepted: a commit in the range has declared that it supersedes it. A
       name in *retired* whose fragment was not deleted changes nothing.

    The rotation is a *transition*, not a state: an empty ``[Unreleased]`` is
    what every pull request sees once fragments are carrying the changelog, so
    it is recognized by the release heading the release pull request adds
    (``_release_count``). Reading the head alone would exempt every pull
    request from rule 3 for the whole cycle between releases.

    Returns ``(failures, ok_lines)``. Each failure is a headline followed by
    detail lines — the caller prints the headline after ``✗ `` and indents the
    rest — and every ok line already carries its own ``✓``. Both lists are in
    rule order, so a run that trips everything reads top to bottom.

    A *base_text* of ``""`` (no ``CHANGELOG.md`` at the merge base) is read as
    a base with no heading, so its block is empty and the comparison proceeds
    normally rather than the gate having a special opinion about it. That path
    is for direct callers only: ``check`` treats a failing
    ``git show <base>:CHANGELOG.md`` as an environment error and never reaches
    here with an empty *base_text*.
    """
    failures: list[str] = []
    ok_lines: list[str] = []
    prefixes = ", ".join(gated)
    gated_prefixes = gated

    retyped = _retyped_fragments(added, deleted)
    gated = [path for path in changed if needs_fragment((path,), gated_prefixes)]
    if not gated:
        ok_lines.append(
            f"✓ changelog gate: no {' or '.join(gated_prefixes)} changes — no fragment required"
        )
    else:
        new_names = set(retyped.values())
        fragments = sorted(path for path in _named_fragment_paths(added) if path not in new_names)
        if fragments:
            ok_lines.append(
                f"✓ changelog gate: {fragments[0]} added for "
                f"{len(gated)} changed file(s) under {prefixes}"
            )
        else:
            failures.append(
                "\n".join(
                    [
                        f"no changelog fragment for {len(gated)} changed file(s) under {prefixes}",
                        *_listed(gated),
                        f"add {fragment_dir}/<name>.<type>.md — <name> is the issue number when "
                        f"there is one, a short slug otherwise; for <type>, {_VOCABULARY}",
                        "the gate reads committed history unless run with --worktree",
                    ]
                )
            )

    base_lines = _split_lines(base_text)
    base_block = _unreleased_block(base_lines) or []
    head_lines = _split_lines(head_text)
    head_block = _unreleased_block(head_lines)
    rotation = False
    if head_block is None:
        failures.append(
            "CHANGELOG.md has no ## [Unreleased] heading — the heading must exist, "
            "because apply folds the fragments into it"
        )
    else:
        # A base with no [Unreleased] heading has no changelog to rotate: the
        # pull request that creates one is not a release, so it is never read
        # as a rotation and its deleted fragments are still checked.
        base_has_heading = unreleased_span(base_lines) is not None
        rotation = (
            base_has_heading
            and is_empty_block(head_block)
            and _release_count(head_lines) > _release_count(base_lines)
        )
        if head_block == base_block:
            ok_lines.append("✓ [Unreleased]: untouched")
        elif rotation:
            ok_lines.append("✓ [Unreleased]: empty (rotation)")
        elif not base_has_heading and is_empty_block(head_block):
            ok_lines.append("✓ [Unreleased]: empty (new changelog)")
        elif set(changed) == {CHANGELOG} and _bullet_count(head_block) <= _bullet_count(base_block):
            # Editing or dropping a bullet that is already there is a correction,
            # and a correction has nowhere else to go. Counting bullets cannot
            # tell a reworded one from a swapped one, which is accepted: a pull
            # request that touches no other file cannot collide with a feature.
            ok_lines.append("✓ [Unreleased]: changelog-only correction")
        else:
            failures.append(
                "this PR adds to ## [Unreleased] by hand — move the entry into "
                f"{fragment_dir}/<name>.<type>.md; corrections to existing bullets go in a "
                "CHANGELOG-only PR"
            )

    # A head with no heading is not a rotation, whatever the empty block would
    # otherwise suggest: the fold writes into that heading, so a diff that has
    # removed it has not folded anything.
    if retyped:
        ok_lines.append(
            f"✓ {len(retyped)} fragment(s) retyped: "
            + ", ".join(f"{old} → {new.rsplit('/', 1)[-1]}" for old, new in sorted(retyped.items()))
        )
    gone = [path for path in _fragment_dir_paths(deleted) if path not in retyped]
    prefix = f"{FRAGMENT_DIR}/"
    released = [path for path in gone if path[len(prefix) :] in retired]
    if released and not rotation:
        ok_lines.append(
            f"✓ {len(released)} fragment(s) retired by a {RETIRES_TRAILER} trailer: "
            + ", ".join(released)
        )
        gone = [path for path in gone if path not in released]
    if gone and not rotation:
        topup, note = _pre_tag_topup(changed, gone, retyped, head_lines, base_lines, tagged)
        if topup is not None:
            ok_lines.append(topup)
        else:
            failures.append(
                "\n".join(
                    [
                        f"{len(gone)} fragment(s) deleted — only the release PR's apply removes "
                        f"fragments",
                        *_listed(gone),
                        "restore them; they are folded in and deleted when a release is cut",
                        "the one other way out is a CHANGELOG-only PR that folds them into a "
                        "release section whose tag is not cut yet",
                        f"a commit that supersedes a fragment retires it with one trailer per "
                        f"file in its message: {RETIRES_TRAILER}: <file name>",
                        *([note] if note else []),
                    ]
                )
            )
    return failures, ok_lines


def _run(argv: list[str]) -> subprocess.CompletedProcess[str]:
    """Run *argv* at the repository root and capture its text output.

    The default runner, and the only place in this module that starts a
    process. ``check`` is often invoked from a subdirectory — a pre-merge
    script, an editor task — so the working directory is pinned to the
    repository rather than inherited.
    """
    return subprocess.run(argv, capture_output=True, text=True, encoding="utf-8", cwd=REPO_ROOT)


def _flattened(text: str) -> str:
    """*text* as one line, for a git error quoted inside a detail line."""
    return " ".join(text.split())


def tag_probe(run: Runner, tag_prefix: str = "v") -> TagProbe:
    """Bind the pre-tag top-up's tag question to git.

    The tag is asked of the remote rather than of the local refs: a CI checkout
    fetches no tags by default, so a local answer would say "untagged" about
    every release ever cut. A call that fails raises ``ProbeError`` instead of
    reporting "no tag", which is the difference between a shape that was
    confirmed and one that merely could not be refuted. *tag_prefix* is the
    tree's, so the connectors changelog asks for ``osprey-connectors-v<version>``.
    """

    def tagged(version: str) -> bool:
        argv = ["git", "ls-remote", "--tags", "origin", f"refs/tags/{tag_prefix}{version}"]
        result = run(argv)
        if result.returncode != 0:
            raise ProbeError(f"{' '.join(argv)} failed — {_flattened(result.stderr)}")
        return bool(result.stdout.strip())

    return tagged


def _emit(message: str, *, mark: str = "✗", stream: TextIO | None = None) -> None:
    """Print *message* as one marked headline plus indented detail lines.

    Every failure this tool reports is a headline a reader can scan and detail
    they only need once they have stopped scanning, so the two are formatted
    differently rather than run together.
    """
    headline, *detail = message.split("\n")
    target = stream if stream is not None else sys.stdout
    print(f"{mark} {headline}", file=target)
    for line in detail:
        print(f"  {line}", file=target)


def _environment_error(message: str) -> int:
    """Report *message* on stderr and hand back the environment exit code.

    Exit 2 is the code that says "not your fault": an unfetched base ref, a
    shallow clone, a git call that failed. It goes to stderr because it is not
    part of the gate's report — there is no report, the gate never ran.
    """
    _emit(message, stream=sys.stderr)
    return 2


def resolve_base(ref: str, run: Runner) -> str | None:
    """Resolve *ref* to a commit, preferring the remote for a plain branch name.

    A plain name — letters, digits, ``.``, ``_``, ``-`` and nothing else, and
    not ``HEAD`` — is almost always a branch, and in a fresh CI checkout the
    only copy of that branch is the remote one, so ``origin/<ref>`` is tried
    first and the local name second. Anything else (``HEAD~1``, a sha, a
    ``refs/`` path, a name that already says ``origin/``) is taken at its word
    first and only then looked for under ``origin/``.

    Returns the commit sha, or ``None`` when neither spelling resolves.
    """
    plain = PLAIN_REF_RE.match(ref) is not None and ref != "HEAD"
    candidates = [f"origin/{ref}", ref] if plain else [ref, f"origin/{ref}"]
    for candidate in candidates:
        result = run(["git", "rev-parse", "--verify", "--quiet", f"{candidate}^{{commit}}"])
        if result.returncode == 0 and result.stdout.strip():
            return result.stdout.strip()
    return None


def parse_name_status(stdout: str) -> list[tuple[str, str]]:
    """Parse ``git diff --name-status -z`` output into ``(status, path)`` pairs.

    ``-z`` is not a convenience here: a path with a space in it is ambiguous in
    the default output and this repository has such paths. The NUL-separated
    form alternates status and path, so the split list is read two at a time
    and a trailing empty element (every record is NUL-*terminated*) is ignored.
    """
    fields = [field for field in stdout.split("\0") if field != ""]
    return [(fields[index], fields[index + 1]) for index in range(0, len(fields) - 1, 2)]


#: One tree as ``check`` and ``apply`` see it: the tree, its fragment
#: directory and its changelog on disk.
Target = tuple[Tree, Path, Path]


def _fragment_label(tree: Tree) -> str:
    """The tree's fragment directory as a contributor would type it."""
    return f"{tree.prefix}{FRAGMENT_DIR}"


def _check(targets: Sequence[Target], base: str, run: Runner, worktree: bool = False) -> int:
    """Run the gate against the diff between *base*'s merge base and HEAD.

    With *worktree* the diff runs to the working tree instead, and untracked
    files count as added, so staged, unstaged and untracked changes are judged.

    Git answers the diff, the range's commit messages (for the
    ``Retires-fragment`` trailers), each tree's base changelog, and — through
    ``tag_probe`` — whether a tree's newest release section already carries its
    tag, which is what the pre-tag top-up shape turns on.

    The first target is gated whatever the diff holds; each one after it only
    when the diff reaches into it, under a heading naming it, since its report
    lines are relative to its own root.
    """
    errors: list[str] = []
    for tree, directory, _ in targets:
        fragments, tree_errors = validate_dir(directory)
        for error in tree_errors:
            _emit(error)
        if not tree_errors:
            print(f"✓ {_fragment_label(tree)}: {len(fragments)} fragment(s) valid")
        errors += tree_errors

    def environment_error(message: str) -> int:
        """Exit 2, saying so without hiding the fragment errors already printed.

        The two codes answer different questions and only one can be returned,
        so the one that is not returned is spelled out instead of being left
        for the contributor to infer from output that scrolled past.
        """
        if errors:
            message += (
                f"\n{len(errors)} fragment error(s) reported above are separate "
                f"and still have to be fixed"
            )
        return _environment_error(message)

    base_sha = resolve_base(base, run)
    if base_sha is None:
        return environment_error(
            f"base ref {base} not found — git fetch origin <branch>\n"
            f"in CI, actions/checkout needs fetch-depth: 0"
        )

    merge_base = run(["git", "merge-base", base_sha, "HEAD"])
    if merge_base.returncode != 0 or not merge_base.stdout.strip():
        return environment_error(
            f"git merge-base {base_sha} HEAD found no common ancestor — shallow clone? "
            f"git fetch --unshallow\n{merge_base.stderr.strip()}"
        )
    point = merge_base.stdout.strip()

    diff_argv = ["git", "diff", "--name-status", "-z", "--no-renames", point]
    if not worktree:
        diff_argv.append("HEAD")
    diff = run(diff_argv)
    if diff.returncode != 0:
        return environment_error(f"{' '.join(diff_argv)} failed\n{diff.stderr.strip()}")
    pairs = parse_name_status(diff.stdout)
    if worktree:
        # Untracked files join the diff as added, so every tree's path filter
        # below reads them exactly as it reads a committed addition.
        others_argv = ["git", "ls-files", "-z", "--others", "--exclude-standard"]
        others = run(others_argv)
        if others.returncode != 0:
            return environment_error(f"{' '.join(others_argv)} failed\n{others.stderr.strip()}")
        pairs += [("A", path) for path in others.stdout.split("\0") if path]

    log_argv = ["git", "log", "--format=%B", f"{point}..HEAD"]
    log = run(log_argv)
    if log.returncode != 0:
        return environment_error(f"{' '.join(log_argv)} failed\n{log.stderr.strip()}")
    retired = retired_fragments(log.stdout)

    failed = False
    for index, (tree, _, changelog) in enumerate(targets):
        # "changed" is every path the pull request touched, whatever git did to
        # it: deleting a module is as much a user-visible change as editing one.
        changed = tree_paths(tree, (path for _, path in pairs))
        if index and not changed:
            continue
        added = tree_paths(tree, (path for status, path in pairs if status.startswith("A")))
        deleted = tree_paths(tree, (path for status, path in pairs if status.startswith("D")))
        if index:
            print(f"{tree.root}/ (its own CHANGELOG.md, {tree.tag_prefix}* tags):")

        if CHANGELOG in added:
            # The pull request that creates the tree's changelog: the base has
            # none, which is the empty base gate_failures already reads.
            base_text = ""
        else:
            show_argv = ["git", "show", f"{point}:{tree.prefix}{CHANGELOG}"]
            show = run(show_argv)
            if show.returncode != 0:
                return environment_error(f"{' '.join(show_argv)} failed\n{show.stderr.strip()}")
            base_text = show.stdout

        try:
            head_text = changelog.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            return environment_error(f"cannot read {changelog}\n{exc}")

        failures, ok_lines = gate_failures(
            changed,
            added,
            deleted,
            head_text,
            base_text,
            tag_probe(run, tree.tag_prefix),
            retired,
            tree.gated,
            _fragment_label(tree),
        )
        for line in ok_lines:
            print(line)
        for failure in failures:
            _emit(failure)
        failed = failed or bool(failures)
    return 1 if errors or failed else 0


def _apply(directory: Path, changelog: Path, tree: Tree = FRAMEWORK_TREE) -> int:
    """Fold every fragment in *directory* into *changelog* and delete them."""
    fragments, errors = validate_dir(directory)
    if errors:
        for error in errors:
            _emit(error)
        return 1

    try:
        text = changelog.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        return _environment_error(f"cannot read {changelog}\n{exc}")

    # Run the fold even with nothing to fold: it is what notices that the
    # ## [Unreleased] heading is gone, and a release that has already rotated
    # is worth hearing about before anyone writes the next fragment.
    try:
        new_text, report = apply_fragments(text, fragments)
    except FragmentError as exc:
        _emit(str(exc))
        return 1

    if not fragments:
        print(f"{FRAGMENT_DIR}: no fragments; nothing to do")
        return 0

    try:
        changelog.write_text(new_text, encoding="utf-8")
    except OSError as exc:
        return _environment_error(f"cannot write {changelog}\n{exc}")

    # The changelog is already written, so a fragment left on disk would be
    # folded in twice by the next run. Name the survivors rather than leaving
    # that to be discovered in the release diff.
    survivors: list[str] = []
    for fragment in fragments:
        try:
            fragment.path.unlink()
        except OSError as exc:
            survivors.append(f"{fragment.path}: {exc}")
    if survivors:
        return _environment_error(
            "\n".join(
                [
                    f"{changelog} is written, but {len(survivors)} fragment(s) could not "
                    f"be deleted — remove them by hand or the next apply folds them again",
                    *survivors,
                ]
            )
        )

    for line in report:
        print(line)
    print(f"stage with: git add -A {_fragment_label(tree)}/ {tree.prefix}{CHANGELOG}")
    return 0


def main(argv: list[str] | None = None, run: Runner | None = None) -> int:
    """Entry point for ``check`` and ``apply``.

    *run* is the git runner, injected by the tests so that none of them has to
    build a repository. Exit codes: 0 clean, 1 something a contributor fixes,
    2 something the environment has to fix.
    """
    parser = argparse.ArgumentParser(
        prog="changelog_fragments.py",
        description="Check for a changelog fragment, or fold the fragments into CHANGELOG.md.",
    )
    subcommands = parser.add_subparsers(dest="command", required=True)

    check_parser = subcommands.add_parser("check", help="gate one pull request (CI, pre-merge)")
    check_parser.add_argument(
        "--base",
        default="origin/main",
        help="branch this pull request merges into (default: origin/main)",
    )
    check_parser.add_argument("--dir", help=f"fragment directory (default: {FRAGMENT_DIR}/)")
    check_parser.add_argument("--changelog", help="changelog to read (default: CHANGELOG.md)")
    check_parser.add_argument(
        "--worktree", action="store_true", help="judge the working tree, not HEAD"
    )

    apply_parser = subcommands.add_parser("apply", help="fold the fragments in (release)")
    apply_parser.add_argument("--changelog", help="changelog to write (default: CHANGELOG.md)")
    apply_parser.add_argument("--dir", help=f"fragment directory (default: {FRAGMENT_DIR}/)")
    roots = ", ".join(repr(tree.root) for tree in TREES[1:])
    for sub in (check_parser, apply_parser):
        sub.add_argument(
            "--root",
            choices=[tree.root for tree in TREES],
            help=f"the tree whose changelog to use, relative to the repository ({roots}); "
            f"--dir and --changelog then default inside it",
        )

    args = parser.parse_args(argv)
    if args.root is not None:
        tree = next(tree for tree in TREES if tree.root == args.root)
    else:
        tree = FRAMEWORK_TREE
    base_dir = REPO_ROOT / tree.root
    directory = Path(args.dir) if args.dir else base_dir / FRAGMENT_DIR
    changelog = Path(args.changelog) if args.changelog else base_dir / CHANGELOG
    if args.command == "apply":
        return _apply(directory, changelog, tree)
    if args.root is None and not (args.dir or args.changelog):
        # The pull-request gate: every tree, each at its default location.
        targets = [
            (each, REPO_ROOT / each.root / FRAGMENT_DIR, REPO_ROOT / each.root / CHANGELOG)
            for each in TREES
        ]
    else:
        targets = [(tree, directory, changelog)]
    return _check(targets, args.base, run or _run, args.worktree)


if __name__ == "__main__":
    sys.exit(main())
