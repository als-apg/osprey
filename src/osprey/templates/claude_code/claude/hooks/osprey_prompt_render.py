"""Render an application's approval prompt from a restricted template.

An application may describe the action a human approves with a short template
over the tool call's ``input.*`` and the application's fetched ``state.*``. The
grammar is deliberately tiny: plain substitution, ``{{ input.a.b }}``, and one
filter, ``{{ state.x | default("..") }}``. Anything else — a block tag, a
comment, another filter, a call, an index, arithmetic, a root other than
``input`` or ``state``, or a dotted walk into something that is not a mapping —
refuses the whole template with :class:`PromptTemplateError`. No loops and no
conditionals: per-item detail of the state arrives as display lines the
application computed, which :func:`render_display_lines` escapes and returns
whole.

A list or a mapping of the call's own ``input`` is listed under the prompt's
text, one entry per line: a list of single values, a flat mapping, or a list of
flat mappings. It is listed in full or the prompt is refused, never cut: the
person approves what the call carries, so nothing of it may go unshown. Text
that is not a plain name is quoted there, so a value cannot pass for another
field.

Every substituted value and every display line is escaped twice: a character
that is invisible or reshapes the text around it (a control, a format character
such as a bidi override or a zero-width space, a line or paragraph separator, a
private-use code point or one that is never drawn) becomes a visible ``\\x``
token carrying its codepoint (:func:`escape_control`), so a value can never forge
a line or reorder what the approver reads, and HTML specials but ``>`` become
entities (:func:`escape_html`). Each value is capped on its own, never
mid-escape, so the template's own text always shows; a prompt still over
:data:`MAX_OUTPUT_CHARS` is refused rather than cut. Display lines are never cut:
a list of more than :data:`MAX_DISPLAY_LINES`, or with a line of more than
:data:`MAX_DISPLAY_LINE_CHARS` characters, raises :class:`DisplayLinesNotShown`.

:func:`input_digest` is the one fixed recipe that binds an approval to the
input it was shown: ``sha256(canonical_json({k: input[k] for k in over}))``.

This module uses the standard library only and imports no sibling: the Claude
Code hooks run under the system ``python3`` and import nothing from OSPREY, so
it ships beside them in ``.claude/hooks/``.
"""

from __future__ import annotations

import hashlib
import html
import json
import re
from collections.abc import Iterable, Mapping

__all__ = [
    "DisplayLinesNotShown",
    "MAX_DISPLAY_LINES",
    "MAX_DISPLAY_LINE_CHARS",
    "MAX_LISTED_CHARS",
    "MAX_LISTED_ENTRIES",
    "MAX_OUTPUT_CHARS",
    "MAX_VALUE_CHARS",
    "PromptTemplateError",
    "TRUNCATION_MARK",
    "canonical_json",
    "escape_control",
    "escape_html",
    "input_digest",
    "render_display_lines",
    "render_prompt",
]

#: Longest rendered prompt, listed input apart; a longer one is refused.
MAX_OUTPUT_CHARS = 4000
#: Longest single substituted value once escaped, marker included.
MAX_VALUE_CHARS = 500
#: Longest single display line once escaped; a list with a longer one is not shown.
MAX_DISPLAY_LINE_CHARS = 200
#: Most display lines; a longer list is not shown.
MAX_DISPLAY_LINES = 500
#: Most entries of the input's lists and mappings one prompt lists; more are refused.
MAX_LISTED_ENTRIES = 200
#: Most characters those entries take once escaped; more are refused.
MAX_LISTED_CHARS = 12000
#: Appended where a cap cut text short.
TRUNCATION_MARK = " …[truncated]"

#: The characters escaped to a visible token: controls (C0 and C1), format
#: characters (bidi overrides, zero-width marks), line and paragraph separators,
#: private-use code points, and the unassigned ones that Unicode never assigns or
#: reserves to be drawn as nothing. Listed and not looked up, since each Python
#: knows another version of Unicode and a prompt must read the same under all.
_ESCAPED = re.compile(
    "[\x00-\x1f\x7f-\x9f"
    "\xad\u0600-\u0605\u061c\u06dd\u070f\u0890\u0891\u08e2\u180e\u200b-\u200f\u202a-\u202e"
    "\u2060-\u2064\u2066-\u206f\ufeff\ufff9-\ufffb\U000110bd\U000110cd\U00013430-\U0001343f"
    "\U0001bca0-\U0001bca3\U0001d173-\U0001d17a\U000e0001\U000e0020-\U000e007f"
    "\u2028\u2029"
    "\ue000-\uf8ff\U000f0000-\U000ffffd\U00100000-\U0010fffd"
    "\u2065\ufff0-\ufff8\U000e0000\U000e0002-\U000e001f\U000e0080-\U000e00ff\U000e01f0-\U000e0fff"
    "\ufdd0-\ufdef"
    + "".join(f"{chr(p + 0xFFFE)}{chr(p + 0xFFFF)}" for p in range(0, 0x110000, 0x10000))
    + "]"
)
_ROOTS = ("input", "state")

#: Text shown bare in a listed entry; any other text is quoted, and so are the
#: words a null, a truth value or a number prints as.
_PLAIN_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_.:/-]*")
_VALUE_WORDS = frozenset({"null", "none", "true", "false", "nan", "inf", "infinity"})

_PLACEHOLDER = re.compile(r"\{\{(.*?)\}\}", re.DOTALL)
_EXPRESSION = re.compile(
    r"""\s*
    (?P<path>[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)+)
    \s*
    (?:\|\s*default\(\s*(?:"(?P<dq>[^"\\]*)"|'(?P<sq>[^'\\]*)')\s*\)\s*)?
    """,
    re.VERBOSE,
)


class PromptTemplateError(ValueError):
    """The template uses a construct the renderer refuses, or a value it cannot show."""


class DisplayLinesNotShown(PromptTemplateError):
    """The display lines are over a limit, so none of them is shown.

    The message names the limit and quotes nothing of the lines.
    """


#: A backslash that would read as the start of a spelled-out character, on its own
#: or with the text put after the value.
_SPELLING_BACKSLASH = re.compile(r"\\(?=x|\Z)")


def _control_tokens(text: str) -> list[str]:
    """The characters of *text*, each as it is shown."""
    literal = {match.start() for match in _SPELLING_BACKSLASH.finditer(text)}
    return [
        (f"\\x{ord(ch):02x}" if ord(ch) < 0x100 else f"\\x{{{ord(ch):x}}}")
        if i in literal or _ESCAPED.match(ch)
        else ch
        for i, ch in enumerate(text)
    ]


def escape_control(text: object) -> str:
    """Escape every invisible or text-reshaping character to a visible ``\\x`` token.

    The token carries the full codepoint: ``\\x0a``, ``\\x85``, and ``\\x{202e}`` past
    two digits. A backslash of the text that would read as a token is escaped as
    well, so different texts never read alike. Keeps every value on one line, in
    the order it was written, and makes tampering legible to the approver rather
    than silently dropped.
    """
    return "".join(_control_tokens(str(text)))


def escape_html(text: object) -> str:
    """Escape HTML specials, quotes included, but for ``>``.

    Every surface shows the text as text, so an entity is read as it is spelled
    and the escaping only holds a value inert should one ever parse it. A ``>``
    opens nothing while every ``<`` is escaped, and an arrow is what most display
    lines carry.
    """
    return html.escape(str(text), quote=True).replace("&gt;", ">")


def _escaped_capped(text: str) -> tuple[str, bool]:
    """Escape *text* and cap it at :data:`MAX_VALUE_CHARS`, never splitting an escape.

    Returns the text and whether it was cut.
    """
    tokens = [escape_html(token) for token in _control_tokens(text)]
    if sum(len(token) for token in tokens) <= MAX_VALUE_CHARS:
        return "".join(tokens), False
    budget = MAX_VALUE_CHARS - len(TRUNCATION_MARK)
    kept: list[str] = []
    for token in tokens:
        budget -= len(token)
        if budget < 0:
            break
        kept.append(token)
    return "".join(kept) + TRUNCATION_MARK, True


def _scalar_text(value: object, where: str) -> str:
    if isinstance(value, Mapping) or (
        isinstance(value, Iterable) and not isinstance(value, (str, bytes))
    ):
        raise PromptTemplateError(f"{where} is a {type(value).__name__}, not a scalar")
    return str(value)


def _entry_text(value: object, where: str) -> str:
    """One key or value of a listed entry, escaped and never cut."""
    if value is None:
        return "null"
    text = _scalar_text(value, where)
    shown = escape_html(escape_control(text))
    if isinstance(value, str) and (
        _PLAIN_NAME.fullmatch(text) is None or text.lower() in _VALUE_WORDS
    ):
        return f'"{shown}"'
    return shown


def _pair_texts(mapping: Mapping[object, object], where: str) -> list[str]:
    return [
        f"{_entry_text(key, where)}: {_entry_text(value, f'{where}[{key!r}]')}"
        for key, value in mapping.items()
    ]


def _listed_entries(value: Mapping[object, object] | list[object], where: str) -> list[str]:
    """The lines of an input list or mapping, one per entry, refusing a deeper one."""
    if isinstance(value, Mapping):
        entries = _pair_texts(value, where)
    else:
        entries = [
            (", ".join(_pair_texts(item, f"{where}[{i}]")) or "(empty mapping)")
            if isinstance(item, Mapping)
            else _entry_text(item, f"{where}[{i}]")
            for i, item in enumerate(value)
        ]
    return [f"  - {entry}" for entry in entries]


def _list_input(
    value: Mapping[object, object] | list[object], path: str, listed: dict[str, list[str]]
) -> str:
    """Add *value* to *listed* under *path*; return what stands for it in the text.

    Raises :class:`PromptTemplateError` when *listed* then holds more than
    :data:`MAX_LISTED_ENTRIES` entries or :data:`MAX_LISTED_CHARS` characters.
    """
    if not value:
        return "(empty mapping)" if isinstance(value, Mapping) else "(empty list)"
    if path not in listed:
        count = len(value) + sum(len(entries) for entries in listed.values())
        if count > MAX_LISTED_ENTRIES:
            raise PromptTemplateError(
                f"{path!r} takes the prompt to {count} entries listed, over {MAX_LISTED_ENTRIES}"
            )
        listed[path] = _listed_entries(value, path)
        size = sum(len(entry) for entries in listed.values() for entry in entries)
        if size > MAX_LISTED_CHARS:
            raise PromptTemplateError(
                f"{path!r} takes the prompt's lists to {size} characters, over {MAX_LISTED_CHARS}"
            )
    return f"({path}, listed below)"


def _lookup(path: str, roots: Mapping[str, object]) -> tuple[bool, object]:
    """Walk *path* through *roots*; return ``(found, value)``."""
    head, *rest = path.split(".")
    if head not in _ROOTS:
        raise PromptTemplateError(f"{path!r}: only input.* and state.* may be substituted")
    current: object = roots[head]
    for depth, key in enumerate(rest):
        if key.startswith("__"):
            raise PromptTemplateError(f"{path!r}: dunder names are refused")
        if current is None:
            return False, None
        if not isinstance(current, Mapping):
            walked = ".".join([head, *rest[:depth]])
            raise PromptTemplateError(f"{path!r}: {walked} is not a mapping")
        if key not in current:
            return False, None
        current = current[key]
    return True, current


def _literal(text: str) -> str:
    """Return a literal template segment, refusing a stray ``{{`` or ``}}`` in it."""
    if "{{" in text or "}}" in text:
        raise PromptTemplateError("unbalanced placeholder braces")
    return text


def render_prompt(
    template: str,
    *,
    input: Mapping[str, object],
    state: Mapping[str, object],
    cut: list[str] | None = None,
) -> str:
    """Render *template* over *input* and *state*.

    A value that is missing or null, or sits under a null, takes the
    placeholder's ``default``; without one, it refuses. Each value is escaped
    and capped at :data:`MAX_VALUE_CHARS`; the path of each one that was cut is
    appended to *cut*, when given.
    A list or a mapping of *input* is listed in full under the text, and the
    text says so where the placeholder stands.
    Raises :class:`PromptTemplateError` for any refused construct, for a
    text longer than :data:`MAX_OUTPUT_CHARS`, and for an input structure that
    is deeper than a list of flat mappings or over the listing caps.
    """
    if "{%" in template or "{#" in template:
        raise PromptTemplateError("block tags and comments are refused")
    roots = {"input": input or {}, "state": state or {}}
    parts: list[str] = []
    listed: dict[str, list[str]] = {}
    pos = 0

    def shown(text: str, path: str) -> str:
        capped, was_cut = _escaped_capped(text)
        if was_cut and cut is not None:
            cut.append(path)
        return capped

    for match in _PLACEHOLDER.finditer(template):
        parts.append(_literal(template[pos : match.start()]))
        pos = match.end()
        expr = _EXPRESSION.fullmatch(match.group(1))
        if expr is None:
            raise PromptTemplateError(f"refused placeholder {match.group(0)!r}")
        path = expr.group("path")
        default = expr.group("dq") if expr.group("dq") is not None else expr.group("sq")
        found, value = _lookup(path, roots)
        if not found or value is None:
            if default is None:
                raise PromptTemplateError(f"{path!r} has no value and no default")
            parts.append(shown(default, path))
            continue
        if path.startswith("input.") and isinstance(value, (Mapping, list)):
            parts.append(_list_input(value, path, listed))
            continue
        parts.append(shown(_scalar_text(value, path), path))
    parts.append(_literal(template[pos:]))
    rendered = "".join(parts)
    if len(rendered) > MAX_OUTPUT_CHARS:
        raise PromptTemplateError(
            f"the rendered prompt is {len(rendered)} characters, over {MAX_OUTPUT_CHARS}"
        )
    lines = [rendered]
    for path, entries in listed.items():
        lines += [f"{path} ({len(entries)}):", *entries]
    return "\n".join(lines)


def render_display_lines(lines: object) -> list[str]:
    """Return every application-supplied display line, escaped, in order.

    Raises :class:`PromptTemplateError` when *lines* is not a list or an item of
    it is not a single value, and then :class:`DisplayLinesNotShown` for more
    than :data:`MAX_DISPLAY_LINES` lines or an escaped line longer than
    :data:`MAX_DISPLAY_LINE_CHARS`. The messages count lines from 1.
    """
    if not isinstance(lines, list):
        raise PromptTemplateError(f"display lines must be a list, not {type(lines).__name__}")
    texts = [_scalar_text(line, f"display line {i}") for i, line in enumerate(lines, 1)]
    if len(texts) > MAX_DISPLAY_LINES:
        raise DisplayLinesNotShown(
            f"there are {len(texts)} display lines, over {MAX_DISPLAY_LINES}"
        )
    shown = [escape_html(escape_control(text)) for text in texts]
    for i, line in enumerate(shown, 1):
        if len(line) > MAX_DISPLAY_LINE_CHARS:
            raise DisplayLinesNotShown(
                f"display line {i} is {len(line)} characters once escaped, "
                f"over {MAX_DISPLAY_LINE_CHARS}"
            )
    return shown


def canonical_json(value: object) -> str:
    """Serialize *value* the one way both digest sides agree on.

    Sorted keys, no whitespace, ASCII-only, NaN and infinity refused.
    """
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
    )


def input_digest(tool_input: Mapping[str, object], over: Iterable[str]) -> str:
    """Return ``sha256(canonical_json({k: tool_input[k] for k in over}))`` as hex.

    A key in *over* that *tool_input* lacks raises :class:`KeyError`.
    """
    selected = {key: tool_input[key] for key in over}
    return hashlib.sha256(canonical_json(selected).encode("utf-8")).hexdigest()
