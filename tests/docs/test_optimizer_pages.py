"""The optimizer how-to pages quote the code that runs the optimizer.

``docs/source/how-to/optimizer/`` walks a reader through the OPTIMIZER tab, a
first run and the set-up of a deployment. The pages quote what the code owns:
the messages and the control labels of the tab, the keys of an environment
file, the search methods, the timers of a run, the profile blocks of the demo
preset, the arithmetic of the tutorial's run, the tools of the ``optimizer``
MCP server and the labels the pages link to. Each guard binds one of those
quotes to the code that defines it, so a change to the code fails here until
the page follows.

The tab's words are read from the string literals of the source that draws the
tab or answers it, never from its comments or docstrings. JavaScript template
literals and Python f-strings keep a marker where they interpolate, so a quote
that shows a value (``<n>``, a number, a word the tab fills in) still lines up
with the literal that builds it. Nothing here imports the panel, the MCP server
or the service's search stack: they are read as text or as a syntax tree.
"""

from __future__ import annotations

import ast
import html
import json
import operator
import re
from collections.abc import Iterator
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any

import pytest
import yaml

from osprey.port_layout import DEFAULT_PORT_BASE, SLOTS_BY_NAME
from osprey.registry.mcp import FRAMEWORK_SERVERS
from osprey_optimizer.environments.spec import (
    EnvironmentFile,
    ObservableSpec,
    VariableSpec,
    expand_channels,
    load_environment_file,
)
from osprey_optimizer.models.config import OptimizationConfig
from osprey_optimizer.models.enums import CONSTRAINT_UNSUPPORTED_ALGORITHMS, AlgorithmType
from osprey_optimizer.services.write_authorization import WritePlan, completion_for
from tests.docs._rst_blocks import code_blocks

_REPO = Path(__file__).resolve().parents[2]

_PAGES = _REPO / "docs/source/how-to/optimizer"
_INDEX = _PAGES / "index.rst"
_TUTORIAL = _PAGES / "run-first-optimization.rst"
_TAB = _PAGES / "optimizer-tab.rst"
_SET_UP = _PAGES / "set-up.rst"
#: The pages that quote the tab; the index only links them.
_CONTENT_PAGES = (_TUTORIAL, _TAB, _SET_UP)

_PANEL = _REPO / "src/osprey/interfaces/optimizer_web/panels/optimizer"
_SERVICE = _REPO / "packages/osprey-optimizer/src/osprey_optimizer"
_CONNECTORS = _REPO / "packages/osprey-connectors/src/osprey_connectors"
_MCP_TOOLS = _REPO / "src/osprey/mcp_server/optimizer/tools"
_DEMO_ENVIRONMENTS = _REPO / "src/osprey/templates/apps/demo/optimizer/environments"
_HORIZONTAL = _DEMO_ENVIRONMENTS / "va_horizontal_orbit.yml"
_PRESETS = _REPO / "src/osprey/profiles/presets"
_COMPOSE = _REPO / "src/osprey/templates/services"

#: The source that draws the OPTIMIZER tab or answers it: the panel and its
#: sidecar, the web terminal's scripts (the write-request dialog and the
#: sidebar line), the optimizer service and the connectors it writes through.
_TAB_SOURCES = (
    _REPO / "src/osprey/interfaces/optimizer_web",
    _REPO / "src/osprey/interfaces/web_terminal/static/js",
    _SERVICE.parent,
    _CONNECTORS.parent,
)


# ---------------------------------------------------------------------------
# Reading the pages
# ---------------------------------------------------------------------------

_DIRECTIVE = re.compile(r"\.\. [\w:-]+::")
#: Inline emphasis (``*``) or strong emphasis (``**``), across lines.
_INLINE = re.compile(r"(?<![\w*\\])(\*\*?)(?![\s*])(.+?)(?<![\s\\*])\1(?![\w*])", re.S)
_INLINE_LITERAL = re.compile(r"``.+?``", re.S)


def _prose(page: Path) -> str:
    """*page* with its code blocks, included files and comments blanked; lines kept."""
    out: list[str] = []
    blanked_at: int | None = None
    for line in page.read_text(encoding="utf-8").splitlines():
        indent = len(line) - len(line.lstrip())
        if blanked_at is not None:
            if line.strip() and indent <= blanked_at:
                blanked_at = None
            else:
                out.append("")
                continue
        stripped = line.strip()
        if stripped.startswith(".. ") and (
            stripped.startswith((".. code-block::", ".. literalinclude::"))
            or not (_DIRECTIVE.match(stripped) or stripped.startswith(".. _"))
        ):
            blanked_at = indent
            out.append("")
            continue
        out.append(line)
    return "\n".join(out)


@dataclass(frozen=True)
class _Quote:
    page: str
    line: int
    text: str

    def __str__(self) -> str:
        return f"{self.page}:{self.line} {self.text!r}"


@cache
def _inline(page: Path) -> tuple[tuple[str, _Quote], ...]:
    """Every emphasised span of *page*: (``*`` or ``**``, the quote), in page order."""
    text = _INLINE_LITERAL.sub(lambda m: re.sub(r"[^\n]", " ", m.group()), _prose(page))
    return tuple(
        (
            m.group(1),
            _Quote(page.name, text.count("\n", 0, m.start()) + 1, " ".join(m.group(2).split())),
        )
        for m in _INLINE.finditer(text)
    )


def _italics(page: Path) -> list[_Quote]:
    return [quote for marker, quote in _inline(page) if marker == "*"]


def _bolds(page: Path) -> list[_Quote]:
    return [quote for marker, quote in _inline(page) if marker == "**"]


def _paragraph(page: Path, anchor: str) -> str:
    """The one paragraph of *page* that holds *anchor*, whitespace normalised."""
    paragraphs = [" ".join(p.split()) for p in re.split(r"\n\s*\n", _prose(page))]
    found = [p for p in paragraphs if anchor in p]
    assert len(found) == 1, f"{page.name}: {len(found)} paragraphs hold {anchor!r}"
    return found[0]


def _list_table(page: Path, after: str) -> list[list[str]]:
    """The body rows of the first ``list-table`` after *after* on *page*, cells normalised."""
    text = page.read_text(encoding="utf-8")
    assert after in text, f"{page.name} no longer says {after!r}"
    lines = text[text.index(after) :].splitlines()
    start = next(n for n, line in enumerate(lines) if line.strip().startswith(".. list-table::"))
    indent = len(lines[start]) - len(lines[start].lstrip())
    rows: list[list[str]] = []
    for line in lines[start + 1 :]:
        if line.strip() and len(line) - len(line.lstrip()) <= indent:
            break
        cell = line.strip()
        if cell.startswith("* - "):
            rows.append([cell[4:]])
        elif cell.startswith("- ") and rows:
            rows[-1].append(cell[2:])
        elif cell and rows:
            rows[-1][-1] += " " + cell
    return [[" ".join(c.split()) for c in row] for row in rows[1:]]


def _literals(text: str) -> list[str]:
    return re.findall(r"``([^`]+)``", text)


# ---------------------------------------------------------------------------
# Reading the source: its string literals
# ---------------------------------------------------------------------------

#: Where a literal interpolates: a JavaScript ``${...}``, an f-string field, a
#: ``%s`` of a log call.
_MARK = "\x00"
_MARKS = re.compile(f"{_MARK}(?:\\s*{_MARK})*")
_WORD = re.compile(r"[A-Za-z]{2,}")
_LETTER = re.compile(r"[A-Za-z]")

_JS_NEXT = re.compile(r"//|/\*|['\"`/{}]")
_JS_ESCAPE = re.compile(r"\\(u\{[0-9a-fA-F]+\}|u[0-9a-fA-F]{4}|x[0-9a-fA-F]{2}|.)", re.S)
_JS_CONTROL = {"n": "\n", "t": "\t", "r": "\r"}
#: A ``/`` after one of these opens a regular-expression literal, not a division.
_JS_REGEX_AFTER = frozenset("(,=:[!&|?{};+-*%<>~^")
_JS_REGEX_KEYWORDS = frozenset({"return", "typeof", "case", "in", "of"})
_PRINTF = re.compile(r"%[-+ #0]*\d*(?:\.\d+)?[sdirf]")


def _js_unescape(raw: str) -> str:
    def one(m: re.Match[str]) -> str:
        escape = m.group(1)
        if escape.startswith("u{"):
            return chr(int(escape[2:-1], 16))
        if escape[0] in "ux" and len(escape) > 1:
            return chr(int(escape[1:], 16))
        return _JS_CONTROL.get(escape, escape)

    return _JS_ESCAPE.sub(one, raw)


def _js_literals(src: str) -> list[str]:
    """The string and template literals of a script; ``'a ' + 'b'`` is one literal."""
    found: list[tuple[int, int, str]] = []

    def quoted(start: int, quote: str) -> int:
        k = start + 1
        while k < len(src) and src[k] not in (quote, "\n"):
            k += 2 if src[k] == "\\" else 1
        found.append((start, k + 1, _js_unescape(src[start + 1 : k])))
        return k + 1

    def template(start: int) -> int:
        k = chunk = start + 1
        chunks: list[str] = []
        while k < len(src):
            if src[k] == "\\":
                k += 2
            elif src[k] == "`":
                chunks.append(_js_unescape(src[chunk:k]))
                found.append((start, k + 1, _MARK.join(chunks)))
                return k + 1
            elif src.startswith("${", k):
                chunks.append(_js_unescape(src[chunk:k]))
                k = chunk = code(k + 2, nested=True)
            else:
                k += 1
        return k

    def opens_regex(slash: int) -> bool:
        p = slash - 1
        while p >= 0 and src[p].isspace():
            p -= 1
        if p < 0 or src[p] in _JS_REGEX_AFTER:
            return True
        word = re.search(r"\w+$", src[max(0, p - 8) : p + 1])
        return bool(word) and word.group() in _JS_REGEX_KEYWORDS

    def regex(slash: int) -> int:
        k, in_class = slash + 1, False
        while k < len(src) and src[k] != "\n":
            if src[k] == "\\":
                k += 2
                continue
            if src[k] == "[":
                in_class = True
            elif src[k] == "]":
                in_class = False
            elif src[k] == "/" and not in_class:
                return k + 1
            k += 1
        return k

    def code(i: int, nested: bool) -> int:
        depth = 0
        while (m := _JS_NEXT.search(src, i)) is not None:
            j, token = m.start(), m.group()
            if token == "//":
                end = src.find("\n", j)
                i = len(src) if end < 0 else end
            elif token == "/*":
                end = src.find("*/", j + 2)
                i = len(src) if end < 0 else end + 2
            elif token in ("'", '"'):
                i = quoted(j, token)
            elif token == "`":
                i = template(j)
            elif token == "/":
                i = regex(j) if opens_regex(j) else j + 1
            elif token == "{":
                depth += 1
                i = j + 1
            elif nested and depth == 0:
                return j + 1
            else:
                depth -= 1
                i = j + 1
        return len(src)

    code(0, nested=False)
    merged: list[tuple[int, int, str]] = []
    for start, end, text in sorted(found):
        if merged and re.fullmatch(r"\s*\+\s*", src[merged[-1][1] : start]):
            merged[-1] = (merged[-1][0], end, merged[-1][2] + text)
        else:
            merged.append((start, end, text))
    return [text for _, _, text in merged]


def _py_literals(src: str) -> list[str]:
    """The string literals of a module, docstrings left out; f-string fields are marks."""
    tree = ast.parse(src)
    skipped = {
        id(node.value)
        for node in ast.walk(tree)
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant)
    }
    found: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.JoinedStr):
            skipped.update(id(value) for value in node.values)
            found.append(
                "".join(v.value if isinstance(v, ast.Constant) else _MARK for v in node.values)
            )
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            if id(node) not in skipped:
                found.append(_PRINTF.sub(_MARK, node.value))
    return found


def _html_texts(src: str) -> list[str]:
    body = re.sub(r"<(script|style)\b.*?</\1>|<!--.*?-->", " ", src, flags=re.S)
    attributes = re.findall(r'\b(?:title|aria-label|placeholder|alt)="([^"]*)"', body)
    return [html.unescape(text) for text in [*re.split(r"<[^>]*>", body), *attributes]]


def _yaml_strings(node: Any) -> Iterator[str]:
    if isinstance(node, dict):
        for value in node.values():
            yield from _yaml_strings(value)
    elif isinstance(node, list):
        for value in node:
            yield from _yaml_strings(value)
    elif isinstance(node, str):
        yield node


def _plain(text: str) -> str:
    """*text* with its whitespace normalised. Typography is compared as written:
    an apostrophe, a dash or an ellipsis on a page is the character the source
    shows, whether the source writes it as itself or as an escape."""
    return " ".join(text.split())


@dataclass(frozen=True)
class _Source:
    #: Every literal between separators, so a phrase found here is inside one literal.
    text: str
    #: Every whole literal, its interpolations collapsed to one mark each.
    whole: frozenset[str]
    #: The literals that interpolate, split at the marks, with their words.
    templates: tuple[tuple[tuple[str, ...], frozenset[str]], ...]


@cache
def _source() -> _Source:
    literals: list[str] = []
    for root in _TAB_SOURCES:
        for path in sorted(root.rglob("*")):
            if {"__pycache__", "node_modules"} & set(path.parts):
                continue
            if path.suffix == ".js":
                literals += _js_literals(path.read_text(encoding="utf-8"))
            elif path.suffix == ".py":
                literals += _py_literals(path.read_text(encoding="utf-8"))
            elif path.suffix == ".html":
                literals += _html_texts(path.read_text(encoding="utf-8"))
    # The demo's environment files: the tab shows their names and descriptions.
    for path in sorted(_DEMO_ENVIRONMENTS.glob("*.yml")):
        literals += _yaml_strings(yaml.safe_load(path.read_text(encoding="utf-8")))
    plain = {_MARKS.sub(_MARK, _plain(text)) for text in literals} - {""}
    templates = []
    for text in sorted(plain):
        parts = tuple(text.split(_MARK))
        if len(parts) > 1:
            # A window of a template is anchored by a word of four letters or
            # more: "of" or "the" alone would line up with any quote.
            anchors = frozenset(w for p in parts for w in _WORD.findall(p) if len(w) >= 4)
            if anchors:
                templates.append((parts, anchors))
    return _Source("\x01" + "\x01".join(sorted(plain)) + "\x01", frozenset(plain), tuple(templates))


# ---------------------------------------------------------------------------
# Matching a quote against the source
# ---------------------------------------------------------------------------

#: What a quote leaves open: a placeholder in angle brackets, a plural ``(s)``,
#: a number the page gives as an example, an ellipsis that elides.
_OPEN = re.compile(r"<[^<>\s][^<>]*>|\(s\)|(?<![\w.])-?\d+(?:\.\d+)?(?!\w)|(?:(?<=\s)|^)\u2026")
#: Punctuation a fragment of a quote may lose at an edge.
_EDGE = "'\"()[]{},.;:\u00b7\u2192 "
#: A value an interpolation stands for is at most this many words; a longer
#: stretch under a mark must be the source's own words in its own right.
_VALUE_WORDS = 2


def _shape(quote: str) -> str:
    """*quote* with each open part, and each run of them, as one mark."""
    return _MARKS.sub(_MARK, _OPEN.sub(_MARK, quote)).strip()


def _phrase_in(text: str, phrase: str) -> bool:
    """Whether *phrase* occurs in *text* with no letter or digit glued to either end."""
    start = text.find(phrase)
    while start >= 0:
        end = start + len(phrase)
        if not (phrase[0].isalnum() and text[start - 1].isalnum()) and not (
            phrase[-1].isalnum() and end < len(text) and text[end].isalnum()
        ):
            return True
        start = text.find(phrase, start + 1)
    return False


def _heads(part: str) -> list[str]:
    """The suffixes of a template part that start a word, longest first."""
    starts = [0, *(m.end() for m in re.finditer(r"\s+", part))]
    return [part[s:] for s in starts if part[s:]]


def _tails(part: str) -> list[str]:
    """The prefixes of a template part that end a word, longest first."""
    ends = {len(part), *(m.start() for m in re.finditer(r"\s+", part) if m.start())}
    return [part[:e] for e in sorted(ends, reverse=True)]


def _alternatives(options: list[str], *, head: bool) -> str:
    bounded = [
        (r"(?<!\w)" + re.escape(o) if o[0].isalnum() else re.escape(o))
        if head
        else (re.escape(o) + r"(?!\w)" if o[-1].isalnum() else re.escape(o))
        for o in dict.fromkeys(options)
    ]
    return "(" + "|".join(bounded) + ")"


@cache
def _windows(parts: tuple[str, ...], first: int, last: int) -> tuple[re.Pattern[str], ...]:
    """The patterns of parts *first* to *last* of a template, marks as gaps.

    Groups alternate: odd groups are the template's words, even groups the
    gaps its marks leave. The window may start inside its first part, or at the
    mark before it, and end inside its last part, or at the end of the quote.
    """
    heads = ["()"]
    if _heads(parts[first]):
        heads.insert(0, _alternatives(_heads(parts[first]), head=True))
    # A part's trailing space is gone where the quote ends on it ("registry:").
    middles = "".join(
        "(.*?)("
        + re.escape(parts[k].rstrip())
        + (r"(?:\s+|$))" if parts[k][-1:].isspace() else ")")
        for k in range(first + 1, last)
    )
    patterns = []
    for head in heads:
        body = head + middles
        if parts[last]:
            patterns.append(
                re.compile(body + "(.*?)" + _alternatives(_tails(parts[last]), head=False))
            )
        patterns.append(re.compile(body + "(.*)()$"))
    return tuple(patterns)


class _Reading:
    """How much of one quote the source accounts for, letter by letter."""

    def __init__(self, quote: str, source: _Source) -> None:
        self.q = quote
        self.source = source
        self.open = [False] * len(quote)
        for m in _OPEN.finditer(quote):
            self.open[m.start() : m.end()] = [True] * (m.end() - m.start())
        self.letters = [k for k, c in enumerate(quote) if _LETTER.match(c) and not self.open[k]]
        self.verified = [False] * len(quote)
        self.valued = [False] * len(quote)
        self._direct(0, len(quote))
        if not self._done(0, len(quote)):
            self._templates()

    def _found(self, phrase: str, *, edge: bool) -> bool:
        """Whether *phrase* is in a literal: two words or more anywhere in one, or
        a whole literal at an edge of the stretch, where the tab joins a label
        to what it composes. A word between two open parts is the glue of one
        literal, so only a template can account for it."""
        phrase = phrase.strip()
        if not phrase:
            return False
        if len(_WORD.findall(phrase)) >= 2 and _phrase_in(self.source.text, phrase):
            return True
        return edge and (phrase in self.source.whole or phrase.strip(_EDGE) in self.source.whole)

    def _done(self, a: int, b: int) -> bool:
        return all(self.verified[k] for k in self.letters if a <= k < b)

    def _mark(self, a: int, b: int) -> None:
        self.verified[a:b] = [True] * (b - a)

    def _direct(self, a: int, b: int) -> None:
        """Verify the pieces of quote[a:b] between open parts: whole, else by sentence."""
        q, last, after_open = self.q, a, False
        for m in [*_OPEN.finditer(q, a, b), None]:
            end = m.start() if m else b
            piece = q[last:end]
            core = piece.strip(_EDGE)
            if core:
                at = last + piece.find(core)
                edge = not q[a:at].strip(_EDGE) or not q[at + len(core) : b].strip(_EDGE)
                # Words between two open parts are a literal's glue between two
                # interpolations, as "<done> of <total>" is "${done} of ${total}".
                glue = after_open and m is not None and f"{_MARK}{piece}{_MARK}" in self.source.text
                if glue or self._found(core, edge=edge) or self._found(piece, edge=edge):
                    self._mark(at, at + len(core))
                else:
                    for s in re.finditer(r"[^\s].*?(?:[.!?:;](?=\s)|$)", core):
                        lo, hi = at + s.start(), at + s.end()
                        edge = not q[a:lo].strip(_EDGE) or not q[hi:b].strip(_EDGE)
                        if self._found(s.group().strip(_EDGE), edge=edge) or self._found(
                            s.group(), edge=edge
                        ):
                            self._mark(lo, hi)
            if m:
                last, after_open = m.end(), True

    def _templates(self) -> None:
        q = self.q
        words = set(_WORD.findall(q))
        starts = [
            k
            for k, c in enumerate(q)
            if not c.isspace()
            and (k == 0 or q[k - 1].isspace() or not (c.isalnum() and q[k - 1].isalnum()))
        ]
        for parts, anchors in self.source.templates:
            if not anchors & words:
                continue
            for first in range(len(parts) - 1):
                for last in range(first + 1, len(parts)):
                    if any(parts[k] not in q for k in range(first + 1, last)):
                        break
                    for pattern in _windows(parts, first, last):
                        for start in starts:
                            if (m := pattern.match(q, start)) is not None:
                                self._take(m, parts, first, last)

    def _take(self, m: re.Match[str], parts: tuple[str, ...], first: int, last: int) -> None:
        """Account for one template window: its words are verified, its gaps valued.

        A window counts when one of its parts shows two words or more, one of
        them of four letters. Any other window counts only when it reaches each
        end of its template, or the quote's end where the quote stops inside
        the template's interpolation ("FATAL: Redis unreachable at").
        """
        groups = range(1, (m.lastindex or 0) + 1)
        literal = [m.span(g) for g in groups if g % 2]
        gaps = [m.span(g) for g in groups if not g % 2]
        anchored = any(
            len(shown := _WORD.findall(self.q[a:b])) >= 2 and max(map(len, shown)) >= 4
            for a, b in literal
        )
        head, tail = m.group(1), m.group(len(groups))
        complete = (
            any(_WORD.search(self.q[a:b]) for a, b in literal)
            and ((first == 0 and head == parts[0]) or (not head and m.start() == 0))
            and (
                (last == len(parts) - 1 and tail == parts[-1])
                or (not tail and m.end() == len(self.q))
            )
        )
        if not (anchored or complete):
            return
        for a, b in gaps:
            stretch = [
                t for t in self.q[a:b].split() if _LETTER.search(t) and not _OPEN.fullmatch(t)
            ]
            if len(stretch) > _VALUE_WORDS:
                self._direct(a, b)
                if not self._done(a, b):
                    return
        for a, b in literal:
            self._mark(a, b)
        for a, b in gaps:
            for k in range(a, b):
                self.valued[k] = not self.verified[k]

    def unexplained(self) -> list[str]:
        """The words of the quote that the source does not account for."""
        letters = set(self.letters)
        return [
            m.group()
            for m in re.finditer(r"\S+", self.q)
            if any(
                not (self.verified[k] or self.valued[k])
                for k in range(m.start(), m.end())
                if k in letters
            )
        ]

    def verified_words(self) -> list[str]:
        return [
            m.group()
            for m in _WORD.finditer(self.q)
            if not any(self.open[m.start() : m.end()])
            and all(self.verified[k] for k in range(m.start(), m.end()))
        ]

    def verified_share(self) -> float:
        if not self.letters:
            return 0.0
        return sum(self.verified[k] for k in self.letters) / len(self.letters)


@cache
def _quote_problem(quote: str) -> str | None:
    """Why *quote* is not the tab's own words, or None when it is.

    A quote is the tab's own when the whole of it is one literal of the source
    (its open parts as the literal's interpolations), or when every word of it
    is accounted for: at least two of its words, and at least half of its
    letters, are the source's own, and the rest stand where a literal
    interpolates a value.
    """
    source = _source()
    q = _plain(quote)
    shape = _shape(q)
    # A literal may interpolate before or after what the page quotes of it.
    if {shape, _MARK + shape, shape + _MARK, _MARK + shape + _MARK} & source.whole:
        return None
    reading = _Reading(q, source)
    if loose := reading.unexplained():
        return f"not in the source: {' '.join(loose)}"
    verified = reading.verified_words()
    if len(verified) < 2 or max(map(len, verified)) < 4 or reading.verified_share() < 0.5:
        return "too few of its words are the source's own to tell"
    return None


@cache
def _label_problem(label: str) -> str | None:
    """Why *label* is not a label of the tab, or None when it is.

    A label is a whole literal of the source, or the start of one that goes
    on after a word (``In this run`` before `` · <n>``) when it has two words
    or more.
    """
    whole = _source().whole
    shape = _shape(_plain(label))
    if shape in whole or shape.strip(_EDGE) in whole:
        return None
    if len(_WORD.findall(shape)) >= 2 and any(
        text.startswith(shape) and not text[len(shape)].isalnum()
        for text in whole
        if len(text) > len(shape)
    ):
        return None
    return "not a label in the source"


# ---------------------------------------------------------------------------
# 1. The quoted words are the code's own
# ---------------------------------------------------------------------------

#: Italic quotes that are not words of the tab or its service, with the reason.
#: Closed: an entry that no page quotes, or that the matcher can verify, fails.
_NOT_TAB_WORDS: dict[str, str] = {
    "Field required": "pydantic's own message for a missing key, in the service log",
    "Extra inputs are not permitted": (
        "pydantic's own message for an unknown key (the models forbid extra keys)"
    ),
    "When it does not work": "the title of the page's own dropdown",
    "Minimise Horizontal orbit RMS": (
        "the review joins the direction word to the observable's display name; "
        "test_the_review_rows_of_the_tutorial_are_the_draft_s pins both"
    ),
}

#: The tab's name: the web terminal shows the panel's manifest label in capitals.
_TAB_NAME = "OPTIMIZER"

#: Bold that is not a control or a heading of the tab: the heads of the
#: dropdown entries and of the list of write bounds, and a step name of prose.
#: Closed: an entry that no page shows in bold, or that is a label, fails.
_BOLD_PROSE: dict[str, str] = {
    "Prerequisites:": "the head of the tutorial's prerequisites",
    "You cannot find the OPTIMIZER tab.": "a head of the tutorial's first-run hiccups",
    "The single-user web terminal does not start.": "a head of the first-run hiccups",
    "The tab cannot get to the optimizer service.": "a head of the first-run hiccups",
    "The draft is no longer kept.": "a head of the first-run hiccups",
    "The write request waits, and nobody approves it.": "a head of the first-run hiccups",
    "Start is refused because a run is in progress.": "a head of the first-run hiccups",
    "The session names no account.": "a head of the first-run hiccups",
    "The control target and the execution mode.": "a layer of the write bounds",
    "The tier and the write switch of the login.": "a layer of the write bounds",
    "The write authorization.": "a layer of the write bounds",
    "The safe range of the environment.": "a layer of the write bounds",
    "The limits database and max_step.": "a layer of the write bounds",
    "The search window and the step grid.": "a layer of the write bounds",
    "The readback check and the settle time.": "a layer of the write bounds",
    "There is no OPTIMIZER tab.": "a head of the set-up page's troubleshooting",
    "The tab shows": "a head of the troubleshooting, before an italic message",
    "No environment is listed.": "a head of the troubleshooting",
    "The service refuses a draft for": "a head of the troubleshooting, before a literal",
    "A run ends with": "a head of the troubleshooting, before a literal",
    "Start answers that launch is disabled.": "a head of the troubleshooting",
}


def _content_quotes(kind: str) -> list[_Quote]:
    read = _italics if kind == "*" else _bolds
    return [quote for page in _CONTENT_PAGES for quote in read(page)]


@pytest.mark.parametrize("page", _CONTENT_PAGES, ids=lambda p: p.name)
def test_each_quoted_message_is_the_tab_s_own_words(page: Path) -> None:
    """Every italic quote is a literal of the tab, its service or the demo's files."""
    quotes = [q for q in _italics(page) if q.text not in _NOT_TAB_WORDS]
    assert quotes, f"no italic quotes read from {page.name}"
    wrong = [f"{q}: {problem}" for q in quotes if (problem := _quote_problem(q.text))]
    assert wrong == [], "\n".join(wrong)


@pytest.mark.parametrize("page", _CONTENT_PAGES, ids=lambda p: p.name)
def test_each_bold_label_is_a_label_of_the_tab(page: Path) -> None:
    """Every bold control, heading and value is a string the tab or its source shows."""
    labels = [q for q in _bolds(page) if q.text not in _BOLD_PROSE and q.text != _TAB_NAME]
    assert labels, f"no bold labels read from {page.name}"
    wrong = [f"{q}: {problem}" for q in labels if (problem := _label_problem(q.text))]
    assert wrong == [], "\n".join(wrong)


def test_the_allow_lists_are_closed() -> None:
    """Each listed quote is still on a page, and is one the matcher cannot verify."""
    italics = {q.text for q in _content_quotes("*")}
    bolds = {q.text for q in _content_quotes("**")}
    stale = sorted(set(_NOT_TAB_WORDS) - italics) + sorted(set(_BOLD_PROSE) - bolds)
    assert stale == [], f"listed but on no page: {stale}"
    verifiable = [q for q in _NOT_TAB_WORDS if _quote_problem(q) is None]
    verifiable += [q for q in _BOLD_PROSE if _label_problem(q) is None]
    assert verifiable == [], f"listed although the source has them: {verifiable}"


def test_the_tab_s_name_is_the_panel_s_label() -> None:
    manifest = json.loads((_PANEL / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["label"].upper() == _TAB_NAME
    named = [q for q in _content_quotes("**") if q.text.upper() == _TAB_NAME]
    assert named, "no page names the tab in bold"
    assert {q.text for q in named} == {_TAB_NAME}


@pytest.mark.parametrize(
    "quote",
    [
        # A reworded message.
        "The stored draft changed on the service. Saving is paused.",
        # A message the tab does not have, made of the tab's common words.
        "The run writes the best point of the draft.",
        # A message whose second sentence the tab does not have.
        "Waiting for <owner> to approve the writes. Nothing has been sent.",
        # Only small words between two placeholders.
        "<n> of the <total>",
    ],
)
def test_the_matcher_refuses_words_that_are_not_the_tab_s(quote: str) -> None:
    """The matcher cannot pass a quote on a reworded phrase or a stray small word."""
    assert _quote_problem(quote) is not None


# ---------------------------------------------------------------------------
# 2. The key tables are the schema
# ---------------------------------------------------------------------------

_KEY_TABLES = {
    "The keys of a file:": EnvironmentFile,
    "The keys of a knob, under ``variables``:": VariableSpec,
    "The keys of an observable, under ``observables``:": ObservableSpec,
}

#: Defaults the tables give as another key or as a name: the model holds None
#: and the code falls back to what the table says.
_FALLBACKS = {
    "setpoint": "The key",
    "readback": "``setpoint``",
    "readback_tolerance": "``step_size``",
}


def _key_rows(after: str) -> dict[str, str]:
    """``{key: default cell}`` of one key table."""
    return {
        key: default
        for keys, default, _use in _list_table(_SET_UP, after)
        for key in _literals(keys)
    }


def _also_given() -> tuple[set[str], set[str]]:
    """The keys the sentence after the tables adds: to knob and observable, to observable."""
    text = " ".join(_SET_UP.read_text(encoding="utf-8").split())
    both = re.search(
        r"A knob and an observable can also give ((?:``\w+``(?:,| and| or)? ?)+)\.", text
    )
    observable = re.search(
        r"An observable can also give an? ((?:``\w+``(?:,| and| or)? ?)+)\.", text
    )
    assert both and observable, "set-up.rst no longer names the keys outside the tables"
    return set(_literals(both.group(1))), set(_literals(observable.group(1)))


def test_the_key_tables_name_exactly_the_model_fields() -> None:
    both, observable_only = _also_given()
    extra = {EnvironmentFile: set(), VariableSpec: both, ObservableSpec: both | observable_only}
    for after, model in _KEY_TABLES.items():
        named = set(_key_rows(after)) | extra[model]
        assert named == set(model.model_fields), (
            f"{model.__name__}: undocumented {sorted(set(model.model_fields) - named)}, "
            f"not a field {sorted(named - set(model.model_fields))}"
        )


def _default_problem(model: type, key: str, cell: str) -> str | None:
    field = model.model_fields[key]
    default = None if field.default_factory else field.default
    if cell == "Required":
        return None if field.is_required() else f"has the default {default!r}"
    if field.is_required():
        return "is required"
    if key in _FALLBACKS:
        return None if cell == _FALLBACKS[key] and default is None else f"defaults to {default!r}"
    if cell == "Empty":
        return None if default == "" else f"defaults to {default!r}"
    if cell == "None":
        empty = field.default_factory() if field.default_factory else default
        return None if empty is None or empty == {} else f"defaults to {default!r}"
    (literal,) = _literals(cell)
    return None if default == yaml.safe_load(literal) else f"defaults to {default!r}"


def test_each_default_in_the_key_tables_is_the_model_s() -> None:
    wrong = [
        f"{model.__name__}.{key} ({cell}): {problem}"
        for after, model in _KEY_TABLES.items()
        for key, cell in _key_rows(after).items()
        if (problem := _default_problem(model, key, cell))
    ]
    assert wrong == [], "\n".join(wrong)


def test_the_defaults_that_name_another_key_fall_back_to_it() -> None:
    """A knob with no setpoint, readback or tolerance uses its key, its setpoint, its step."""
    cells = {key: cell for after in _KEY_TABLES for key, cell in _key_rows(after).items()}
    assert {key: cells[key] for key in _FALLBACKS} == _FALLBACKS
    env = EnvironmentFile.model_validate(
        {
            "name": "probe",
            "variables": {"A:SP": {"min": 0, "max": 1, "step_size": 0.5}},
            "observables": {"y": {"channel": "A:RB"}},
        }
    )
    knob = env.variable_metadata()["A:SP"]
    assert (knob.setpoint_pv, knob.readback_pv) == ("A:SP", "A:SP")
    assert env.readback_tolerance("A:SP") == 0.5


# ---------------------------------------------------------------------------
# 3. The method list is the enum
# ---------------------------------------------------------------------------


def _js_frozen(path: Path, name: str) -> str:
    """The body of ``const <name> = Object.freeze(...)`` in *path*."""
    text = path.read_text(encoding="utf-8")
    m = re.search(rf"const {name} = Object\.freeze\(", text)
    assert m, f"{path.name} no longer freezes {name}"
    depth, k = 1, m.end()
    while depth:
        depth += {"(": 1, ")": -1}.get(text[k], 0)
        k += 1
    return text[m.end() : k - 1]


def _method_labels() -> dict[str, str]:
    """``{algorithm: label}`` the panel shows (``words.js`` ``METHODS``)."""
    return dict(re.findall(r"(\w+): '([^']*)'", _js_frozen(_PANEL / "words.js", "METHODS")))


#: Words only a method's name holds on these pages, so a bold or italic span
#: with one of them names a method.
_METHOD_WORDS = re.compile(r"Bayesian|Nelder|Mead|Extremum|RCDS|NSGA|hypercube|Random search")


def test_the_preset_methods_are_the_service_s_algorithms() -> None:
    bullet = re.search(
        r"- ``algorithm``: (.+?)(?=\n- |\n\n)", _SET_UP.read_text(encoding="utf-8"), re.S
    )
    assert bullet, "set-up.rst no longer lists the methods of a preset"
    listed = _literals(bullet.group(1))
    assert len(listed) == len(set(listed))
    assert set(listed) == {a.value for a in AlgorithmType}


def test_the_panel_names_every_algorithm() -> None:
    assert set(_method_labels()) == {a.value for a in AlgorithmType}


def test_each_method_name_on_the_pages_is_the_panel_s_label() -> None:
    labels = set(_method_labels().values())
    named = [
        quote
        for page in _CONTENT_PAGES
        for _, quote in _inline(page)
        if _METHOD_WORDS.search(quote.text)
    ]
    assert named, "no method names read from the pages"
    assert [str(q) for q in named if q.text not in labels] == []


def _bold_names(page: Path, anchor: str) -> set[str]:
    return set(re.findall(r"\*\*(.+?)\*\*", _paragraph(page, anchor)))


def test_the_methods_without_constraints_are_the_service_s() -> None:
    labels = _method_labels()
    named = _bold_names(_TAB, "do not accept constraints")
    assert named == {labels[a.value] for a in CONSTRAINT_UNSUPPORTED_ALGORITHMS}


def test_the_methods_that_may_not_move_are_the_service_s() -> None:
    """The start notice is judged for the sequential methods the service labels."""
    tree = ast.parse((_SERVICE / "optimization/xopt_backend.py").read_text(encoding="utf-8"))
    (table,) = [
        node.value
        for node in tree.body
        if isinstance(node, ast.AnnAssign)
        and isinstance(node.target, ast.Name)
        and node.target.id == "_SEQUENTIAL_LABELS"
    ]
    assert isinstance(table, ast.Dict)
    members = {key.attr for key in table.keys if isinstance(key, ast.Attribute)}
    labels = _method_labels()
    named = _bold_names(_TAB, "The service can give this notice for")
    assert named == {labels[AlgorithmType[m].value] for m in members}


# ---------------------------------------------------------------------------
# 4. The timers table is the code
# ---------------------------------------------------------------------------


def _module_assignments(path: Path) -> dict[str, ast.expr]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    found: dict[str, ast.expr] = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target, value = node.targets[0], node.value
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            target, value = node.target, node.value
        else:
            continue
        if isinstance(target, ast.Name):
            found[target.id] = value
    return found


@dataclass(frozen=True)
class _Constant:
    value: float
    #: The environment variable that overrides it, when one does.
    variable: str | None = None


_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}


def _evaluate(node: ast.expr, names: dict[str, ast.expr]) -> _Constant:
    """A constant expression of a module: numbers, arithmetic, names, ``float()``,
    and ``os.environ.get(NAME, default)``, which is the default and the name."""
    if isinstance(node, ast.Constant) and isinstance(node.value, int | float):
        return _Constant(float(node.value))
    if isinstance(node, ast.Name):
        return _evaluate(names[node.id], names)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return _Constant(-_evaluate(node.operand, names).value)
    if isinstance(node, ast.BinOp):
        apply = _OPERATORS[type(node.op)]
        return _Constant(
            apply(_evaluate(node.left, names).value, _evaluate(node.right, names).value)
        )
    if isinstance(node, ast.Call):
        func = ast.unparse(node.func)
        if func in ("float", "int"):
            return _evaluate(node.args[0], names)
        if func == "os.environ.get":
            name, default = node.args
            assert isinstance(name, ast.Constant)
            return _Constant(_evaluate(default, names).value, name.value)
    raise AssertionError(f"not a constant expression: {ast.unparse(node)}")


def _constant(path: Path, name: str) -> _Constant:
    names = _module_assignments(path)
    return _evaluate(names[name], names)


def _heartbeat() -> _Constant:
    """How often a held authorization renews its lease: the heartbeat's interval."""
    path = _SERVICE / "services/write_authorization.py"
    names = _module_assignments(path)
    (interval,) = [
        keyword.value
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
        if isinstance(node, ast.Call) and ast.unparse(node.func) == "IntervalThread"
        for keyword in node.keywords
        if keyword.arg == "interval"
    ]
    return _evaluate(interval, names)


def _panel_draft_kept() -> _Constant:
    """How long the panel counts a draft as kept, in seconds (``draft-keep.js``)."""
    m = re.search(
        r"export const DRAFT_KEPT_MS = ([\d *]+);",
        (_PANEL / "draft-keep.js").read_text(encoding="utf-8"),
    )
    assert m, "draft-keep.js no longer states DRAFT_KEPT_MS"
    return _Constant(_evaluate(ast.parse(m.group(1), mode="eval").body, {}).value / 1000)


_STORE = _SERVICE / "utils/redis_state_store.py"
_AUTHORIZATION = _SERVICE / "services/write_authorization.py"
_LEDGER = _CONNECTORS / "write_authorization.py"

#: Each row of the table: the constants that give its values, in the order the
#: Value cell states them. The first constant's variable is the row's way to
#: change it: a constant the service reads with ``os.environ.get(NAME, default)``
#: names its variable, any other is fixed. ``Runs at one time`` has no number
#: in the code: one Redis key holds the active job.
_TIMERS = {
    "The service keeps a draft that nobody started": lambda: [
        _constant(_STORE, "CREATED_STATE_TTL_SECONDS")
    ],
    "A write request waits for approval": lambda: [_constant(_AUTHORIZATION, "WAIT_S")],
    "A write authorization expires": lambda: [
        _constant(_AUTHORIZATION, "EXPIRES_S"),
        _constant(_LEDGER, "MAX_EXPIRES_S"),
    ],
    "The lease of a write authorization": lambda: [
        _constant(_AUTHORIZATION, "LEASE_S"),
        _heartbeat(),
    ],
    "The service keeps the status of an ended run": lambda: [
        _constant(_STORE, "TERMINAL_STATE_TTL_SECONDS")
    ],
    "Runs at one time": lambda: None,
    "Writes in one write authorization": lambda: [_constant(_LEDGER, "MAX_STEPS")],
}

_UNITS = {"second": 1, "minute": 60, "hour": 3600}
_QUANTITY = re.compile(r"(\d+)(?:\s+(second|minute|hour)s?)?")


def _timer_rows() -> list[list[str]]:
    return _list_table(_SET_UP, "Timers and limits\n=")


def test_the_timers_table_has_one_row_per_pinned_timer() -> None:
    assert [row[0] for row in _timer_rows()] == list(_TIMERS)


@pytest.mark.parametrize("row", range(len(_TIMERS)))
def test_each_timer_value_is_the_constant_that_sets_it(row: int) -> None:
    what, value, change = _timer_rows()[row]
    constants = _TIMERS[what]()
    if constants is None:
        assert change == "Fixed"
        return
    stated = [int(n) * _UNITS.get(unit, 1) for n, unit in _QUANTITY.findall(value)]
    assert stated == [c.value for c in constants], f"{what}: the page says {value!r}"
    variable = constants[0].variable
    assert change == (f"``{variable}``" if variable else "Fixed"), what


def test_the_panel_counts_a_draft_as_the_service_keeps_it() -> None:
    assert _panel_draft_kept() == _constant(_STORE, "CREATED_STATE_TTL_SECONDS")


def test_each_minute_count_on_the_pages_is_a_timer() -> None:
    """Prose that counts minutes counts the draft's keep or the request's wait.

    An italic quote is left out: the tab's own example of a count is no timer.
    """
    timers = {
        _constant(_STORE, "CREATED_STATE_TTL_SECONDS").value / 60,
        _constant(_AUTHORIZATION, "WAIT_S").value / 60,
    }
    counted = [
        (page.name, int(n))
        for page in _CONTENT_PAGES
        for n in re.findall(
            r"(\d+) minutes",
            _INLINE.sub(lambda m: "" if m.group(1) == "*" else m.group(), _prose(page)),
        )
    ]
    assert counted, "no minute counts read from the pages"
    assert [c for c in counted if c[1] not in timers] == []


# ---------------------------------------------------------------------------
# 5. The profile example is what the demo preset does
# ---------------------------------------------------------------------------


def _preset(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def test_the_turn_it_on_blocks_are_the_demo_preset_s() -> None:
    """Each block is the preset's: a section as it is, list entries and config
    lines it has, and the panel on exactly the logins the page names."""
    text = _SET_UP.read_text(encoding="utf-8")
    (block, *_) = code_blocks(text[text.index("Turn it on\n=") :], "yaml")
    example = yaml.safe_load(block)
    demo = _preset(_PRESETS / "demo.yml")
    tiers = {
        f"tiers/{path.name}": _preset(path) for path in sorted((_PRESETS / "tiers").glob("*.yml"))
    }
    for key, value in example.items():
        if key == "web_panels":
            with_panels = {
                name
                for name, tier in tiers.items()
                if set(value) <= set(tier.get("web_panels") or [])
            }
            paragraph = _paragraph(_SET_UP, "In a demo project, these logins are")
            assert with_panels == set(re.findall(r"``(tiers/[\w.-]+)``", paragraph))
            assert not set(value) & set(demo.get("web_panels") or [])
        elif isinstance(value, list):
            assert set(value) <= set(demo[key]), key
        elif key == "config":
            assert value.items() <= demo[key].items()
        else:
            assert value == demo[key], key


def _compose_services(template: Path) -> dict[str, tuple[bool, str]]:
    """``{container suffix: (publishes a port, port slot of the template)}``."""
    text = template.read_text(encoding="utf-8")
    slot = re.search(r"set port = [^\n]*osprey_ports\.(\w+)", text)
    assert slot, f"{template} no longer takes its port from the layout"
    services = text.split("\nservices:\n", 1)[1]
    services = re.split(r"\n(?:networks|volumes):", services, maxsplit=1)[0]
    found = {}
    for block in re.split(r"\n(?=  [\w-]+:\s*\n)", services):
        name = re.search(r"container_name: \{\{ osprey_labels\.project_name \}\}-(\S+)", block)
        if name:
            found[name.group(1)] = (bool(re.search(r"\n    ports:", block)), slot.group(1))
    return found


def test_the_containers_and_ports_are_the_compose_templates() -> None:
    rows = _list_table(_SET_UP, "``osprey up`` starts three containers:")
    services = {
        **_compose_services(_COMPOSE / "optimizer/docker-compose.yml.j2"),
        **_compose_services(_COMPOSE / "optimizer_web/docker-compose.yml.j2"),
    }
    stated = {}
    for container, _what, port in rows:
        (name,) = _literals(container)
        assert name.startswith("<project>-"), name
        stated[name.removeprefix("<project>-")] = port
    assert set(stated) == set(services)
    for suffix, port in stated.items():
        publishes, slot = services[suffix]
        if not publishes:
            assert port == "None", suffix
            continue
        offset = SLOTS_BY_NAME[slot].offset
        assert port == f"Slot {offset}, ``{DEFAULT_PORT_BASE + offset}`` at the default base", (
            suffix
        )


# ---------------------------------------------------------------------------
# 6. The tutorial's numbers follow from the shipped file
# ---------------------------------------------------------------------------


def _first_tries_rule() -> tuple[set[str], int, int]:
    """The panel's rule for a Bayesian draft that stores no count of first tries.

    ``approval-model.js`` ``initialSamples``: the methods in
    ``BAYESIAN_ALGORITHMS`` try ``Math.max(a, nVars + b)`` points first. The
    service's ``_resolve_n_initial`` states the same rule; both are read here.
    """
    bayesian = set(
        re.findall(r"'(\w+)'", _js_frozen(_PANEL / "approval-model.js", "BAYESIAN_ALGORITHMS"))
    )
    text = (_PANEL / "approval-model.js").read_text(encoding="utf-8")
    panel = re.search(r"count: Math\.max\((\d+), nVars \+ (\d+)\)", text)
    assert panel, "approval-model.js no longer states the first tries of a Bayesian draft"
    tree = ast.parse((_SERVICE / "optimization/xopt_backend.py").read_text(encoding="utf-8"))
    (function,) = [
        n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_resolve_n_initial"
    ]
    service = {
        ast.unparse(node)
        for node in ast.walk(function)
        if isinstance(node, ast.Call) and ast.unparse(node.func) == "max" and len(node.args) == 2
    }
    floor, extra = int(panel.group(1)), int(panel.group(2))
    assert f"max({floor}, n_variables + {extra})" in service, service
    return bayesian, floor, extra


def _gentle() -> tuple[EnvironmentFile, Any]:
    env = load_environment_file(_HORIZONTAL)
    return env, env.presets["gentle"]


def test_the_tab_page_states_the_rule_for_first_tries() -> None:
    """With ``auto``, one first try more than the knobs, and at least the floor."""
    _, floor, extra = _first_tries_rule()
    words = ["zero", "one", "two", "three"]
    stated = (
        f"With **auto**, a Bayesian method uses {words[extra]} first try more than the "
        f"number of knobs, and at least {floor}."
    )
    assert stated in " ".join(_TAB.read_text(encoding="utf-8").split())


def test_the_tutorial_counts_the_evaluations_and_writes_of_gentle() -> None:
    """17 evaluations (2 first tries, then 15) and 18 writes with Apply best."""
    _, preset = _gentle()
    bayesian, floor, extra = _first_tries_rule()
    assert preset.algorithm is not None and preset.algorithm.value in bayesian, (
        f"the tutorial counts the first tries of a Bayesian method; gentle runs {preset.algorithm}"
    )
    knobs = len(preset.variables or [])
    first = max(floor, knobs + extra)
    evaluations = first + (preset.n_iterations or 0)
    on_complete = OptimizationConfig.model_fields["on_complete"].default
    steps = WritePlan(
        target="va", channels={}, evaluations=evaluations, completion=completion_for(on_complete)
    ).steps

    text = " ".join(_TUTORIAL.read_text(encoding="utf-8").split())
    counted = re.search(
        r"(\d+) with the preset ``gentle``: (\d+) first tries, then (\d+) guided ones", text
    )
    written = re.search(
        r"For (\d+) evaluations and \*\*Apply best\*\*, it reads \*(\d+) write calls", text
    )
    assert counted and written, "the tutorial no longer counts the run of gentle"
    assert tuple(map(int, counted.groups())) == (evaluations, first, preset.n_iterations), (
        "the tutorial's evaluations, first tries and guided ones are not the file's"
    )
    assert tuple(map(int, written.groups())) == (evaluations, steps), (
        "the tutorial's evaluations and write calls are not the plan's"
    )
    assert on_complete == "apply_best", "the tutorial's end action is the default one"


def _js_string(path: Path, pattern: str) -> str:
    m = re.search(pattern, path.read_text(encoding="utf-8"), re.S)
    assert m, f"{path.name} no longer matches {pattern!r}"
    return m.group(1)


def test_the_review_rows_of_the_tutorial_are_the_draft_s() -> None:
    """Each value the tutorial's review table shows follows from the file and the panel."""
    env, preset = _gentle()
    (knob,) = preset.variables or []
    spec = env.variables[knob]
    objective = env.observables[preset.objective_name or env.default_objective or ""]
    direction = _js_string(
        _PANEL / "words.js", rf"{objective.direction.value}: \{{ word: '([^']+)'"
    )
    end = _js_string(_PANEL / "words.js", r"apply_best: \{\s*short: '([^']+)'")
    rows = {label.strip("*"): value for label, value in _list_table(_TUTORIAL, "Check each row:")}
    expected = {
        "Environment": f"*{env.display_name}*",
        "Objective": f"*{direction} {objective.display_name}*",
        "Knob": f"*{spec.description}*, then its search window and *step {spec.step_size:g}*",
        "Method": f"*{_method_labels()[preset.algorithm.value]}*",
        "At the end": f"*{end}*",
    }
    for label, start in expected.items():
        assert rows[label].startswith(start), f"{label}: {rows[label]!r}"


def test_the_tutorial_and_the_set_up_page_describe_the_horizontal_file() -> None:
    """The knob's channel, safe range, step and window, and the observable's channels."""
    env, preset = _gentle()
    (knob,) = preset.variables or []
    spec = env.variables[knob]
    window = preset.variable_overrides[knob].window_abs
    (observable,) = env.observables
    channels = env.observables[observable].channels or []
    tutorial = " ".join(_TUTORIAL.read_text(encoding="utf-8").split())
    set_up = " ".join(_SET_UP.read_text(encoding="utf-8").split())
    rng = f"{spec.min:g} to {spec.max:g} {spec.units}"
    bpms = len([c for pattern in channels for c in expand_channels(pattern)])
    assert f"The only channel is ``{spec.setpoint or knob}``" in tutorial
    assert f"The safe range of the knob is {rng}." in tutorial
    # A new demo project has the corrector at 0 A, so the window is -w to w.
    assert f"reads *-{window:g} to {window:g} {spec.units} · step {spec.step_size:g}*" in tutorial
    assert f"wait {env.settle_seconds:g} second after each write" in tutorial
    assert f"within {window:g} {spec.units} of its value now" in tutorial
    assert (
        f"from {window:g} {spec.units} below the value now to {window:g} {spec.units} above it"
        in tutorial
    )
    assert f"with a safe range of {rng} and a step of {spec.step_size:g} {spec.units}" in set_up
    assert f"``{observable}`` is the RMS of the horizontal position at {bpms} BPMs" in set_up
    assert (
        f"The preset ``gentle`` moves the corrector at most {window:g} {spec.units} from its setpoint"
        in set_up
    )
    assert env.observables[observable].direction.value == "MINIMIZE"
    assert env.observables[observable].reduce == "rms"


# ---------------------------------------------------------------------------
# 7. The agent tool table is the server
# ---------------------------------------------------------------------------


def _registered_tools() -> set[str]:
    """The tools the ``optimizer`` MCP server registers with ``@mcp.tool()``, by syntax tree."""
    found = set()
    for path in sorted(_MCP_TOOLS.glob("*.py")):
        for node in ast.parse(path.read_text(encoding="utf-8")).body:
            if not isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
                continue
            for decorator in node.decorator_list:
                if isinstance(decorator, ast.Call) and ast.unparse(decorator.func) == "mcp.tool":
                    named = [k.value for k in decorator.keywords if k.arg == "name"]
                    found.add(
                        named[0].value
                        if named and isinstance(named[0], ast.Constant)
                        else node.name
                    )
    return found


def _tool_rows() -> dict[str, set[str]]:
    """``{"Yes" or "No": tools}`` of the table under ``Agent access``."""
    rows: dict[str, set[str]] = {}
    for tools, _what, asks in _list_table(_SET_UP, "Agent access\n="):
        rows.setdefault(asks, set()).update(_literals(tools))
    return rows


def test_the_tool_table_names_exactly_the_registered_tools() -> None:
    rows = _tool_rows()
    assert set(rows) == {"Yes", "No"}
    assert rows["Yes"] | rows["No"] == _registered_tools()
    assert not rows["Yes"] & rows["No"]


def test_the_tools_that_ask_first_are_the_ones_the_registry_holds_for_approval() -> None:
    server = FRAMEWORK_SERVERS["optimizer"]
    held = {
        rule.matcher.removeprefix("mcp__optimizer__")
        for rule in server.hooks_pre
        if any("osprey_approval.py" in hook.command for hook in rule.hooks)
    }
    rows = _tool_rows()
    assert rows["Yes"] == set(server.permissions_ask) == held
    assert rows["No"] == set(server.permissions_allow)


# ---------------------------------------------------------------------------
# 8. Labels resolve
# ---------------------------------------------------------------------------

_ALL_PAGES = (_INDEX, *_CONTENT_PAGES)


def test_every_optimizer_label_the_pages_link_is_defined_on_them() -> None:
    defined = {
        label
        for page in _ALL_PAGES
        for label in re.findall(r"^\.\. _([\w-]+):\s*$", page.read_text(encoding="utf-8"), re.M)
    }
    used = {
        target
        for page in _ALL_PAGES
        for target in re.findall(
            r":ref:`(?:[^`<]*<)?(optimizer-[\w-]+)>?`", page.read_text(encoding="utf-8")
        )
    }
    assert used, "no optimizer labels read from the pages"
    assert sorted(used - defined) == []


# ---------------------------------------------------------------------------
# 9. The included environment files load
# ---------------------------------------------------------------------------


def test_each_environment_file_the_set_up_page_includes_loads() -> None:
    """A file the page shows as the example of the format is one the service accepts.

    The page includes the shipped files rather than a copy, so the reader sees
    what ``osprey init`` writes. Each include must name a file the optimizer's
    own loader reads, and a ``:start-at:`` line must still be in that file.
    """
    text = _SET_UP.read_text(encoding="utf-8")
    includes = re.findall(r"^\.\. literalinclude:: (\S+)\n((?:   :[\w-]+:.*\n)*)", text, flags=re.M)
    assert len(includes) == 2, includes
    for target, options in includes:
        path = (_SET_UP.parent / target).resolve()
        assert path.parent == _DEMO_ENVIRONMENTS, target
        env = load_environment_file(path)
        assert env.name == path.stem
        start_at = re.search(r":start-at: (.+)", options)
        if start_at:
            assert start_at.group(1) in path.read_text(encoding="utf-8").splitlines(), target
            assert env.presets, f"{target}: the page shows its presets and it has none"
