"""What a tool result shows in the chat: a bounded, readable preview.

A tool's result is text, and the chat shows a preview of it in the tool's row.
The preview reaches the page twice: on the live stream (``operator_session``)
and again in a transcript's replay after a reload (``routes/session``). Both
build it here, so a reloaded page shows what the live page showed.

A result that is JSON keeps its shape. Long strings, long lists and long objects
are cut inside their values with a visible marker, and nesting deeper than
:data:`MAX_DEPTH` is replaced by one. The preview therefore stays valid JSON, and
the chat reads it as key and value rows. Any other text is cut at its head, and
so is text nested deeper than :data:`MAX_PARSE_DEPTH`, which is not read as JSON
at all. Either way the preview stays within a fixed budget, so one frame stays
small however large the result was.

The background-agent launch text opens with its mark (``Async agent launched``),
and every cut keeps the head of a string and of plain text, so the mark survives.

A refused write ends its text with the trailer ``[osprey-refusal: <reason>]``
(``osprey_connectors.refusals.refusal_text``). The trailer sits at the END, which a
head cut loses, so :func:`tool_result_refusal` reads it from the full text before
any preview is cut, and both surfaces call it.

A write outside a channel's limits is refused with reason ``limits_violation``, a
terminal-side reason outside the connectors' closed list. Three texts carry it:
the control-system server's error envelope (``error_type`` ``limits_violation``,
the violations under ``details``), and the limits hook's deny and the python
executor's failed run, which both end their text with the mark
``[osprey-limits: <JSON list>]`` (:data:`LIMITS_MARK`), one entry per refused
write with ``channel``, ``attempted_value`` and ``violation_type``. The same
helper reads all three; a refusal it builds carries those entries as
``violations`` beside the reason and the phrase.

The notes the CLI appends to a result for the model (``<system-reminder>…``)
are not part of the tool's output and are left out of the preview; the model
still receives them.
"""

from __future__ import annotations

import itertools
import json
import math
import re
from dataclasses import dataclass
from typing import Any

#: Longest preview of plain text, in characters. The old limit of 600 cut an
#: ordinary command's output after about ten lines. The result pane scrolls, so
#: the preview keeps about two dozen lines, and a long replay still ships a
#: bounded frame for each tool call.
PLAIN_TEXT_CHARS = 1500

#: The whole preview of a JSON result, in characters. The cuts inside its values
#: are tightened until it fits.
STRUCTURED_CHARS = 4000

#: Longest string a JSON result keeps whole; a longer one is cut to this length.
STRING_CHARS = 300

#: Most items a JSON result keeps from one list or object; the rest are counted.
MAX_ITEMS = 20

#: Deepest nesting a JSON result keeps; a container nested deeper is replaced by a marker.
MAX_DEPTH = 6

#: Deepest nesting a result is read as JSON at all; text nested deeper is plain
#: text. Decided here, before ``json.loads``, because how deep the parser can go
#: before it raises ``RecursionError`` differs between Python versions, and the
#: preview must not. Far below every version's limit, and far above any result.
MAX_PARSE_DEPTH = 100

#: A JSON string, matched whole so a bracket inside it is not a bracket, or one
#: bracket outside a string.
_STRING_OR_BRACKET = re.compile(r'"[^"\\]*(?:\\.[^"\\]*)*"|[][{}]')

#: Most MCP envelopes peeled off one result. Each envelope wraps the one inside it.
MAX_ENVELOPES = 4

#: The cuts tried in turn while a JSON result is over budget, each tighter than the last.
_CUTS = ((STRING_CHARS, MAX_ITEMS), (150, 10), (60, 5), (20, 2))

#: The refusal trailer on a line of its own: ``\n[osprey-refusal: <reason>]``. It
#: ends the refusal text; the CLI may wrap that text, so it need not end the result.
_REFUSAL_TRAILER = re.compile(r"\r?\n\[osprey-refusal: ([a-z_]+)\][ \t]*(?=\r?\n|\Z)")

#: The lead the CLI puts before a PreToolUse hook's deny reason in a tool result.
_HOOK_ERROR_LEAD = re.compile(r"\APreToolUse:\S+ hook error: (?:\[[^\]\n]*\]: )?")

#: The terminal-side reason of a write the limits database refused.
LIMITS_REASON = "limits_violation"

#: The mark that ends a limits refusal's text: ``[osprey-limits: <JSON list>]``.
#: The limits hook and the python executor write it; both spell it themselves
#: (the hook is a template copied into deployments and imports nothing of this).
LIMITS_MARK = "osprey-limits"

#: The limits mark on a line of its own. The JSON list sits on that one line.
_LIMITS_MARK_LINE = re.compile(r"\r?\n\[osprey-limits: (\[.*\])\][ \t]*(?=\r?\n|\Z)")

#: The fields of one refused write a limits refusal carries.
_VIOLATION_FIELDS = ("channel", "attempted_value", "violation_type")

#: A note the CLI adds to a tool result for the model's eyes only.
_SYSTEM_REMINDER = re.compile(r"<system-reminder>.*?</system-reminder>", re.DOTALL)


def tool_result_text(content: str | list[Any] | None) -> str:
    """The text a tool result's content carries, as the chat reads it.

    A string is the text. A list of blocks is its text blocks joined by newlines,
    with ``[image]`` standing in for an image block and ``[<type>]`` for any other
    block that is not text, so image bytes never reach the page. No content is an
    empty string. The live stream and a transcript's replay both read results
    through here.
    """
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    parts: list[str] = []
    for block in content:
        if isinstance(block, str):
            parts.append(block)
        elif isinstance(block, dict):
            if block.get("type") == "text":
                parts.append(str(block.get("text", "")))
            else:
                parts.append(f"[{block.get('type') or 'block'}]")
    return "\n".join(parts)


def tool_result_refusal(text: str, is_error: bool) -> tuple[dict[str, Any] | None, str]:
    """The refusal a tool result carries, and the text with its trailer stripped.

    Returns ``({reason, phrase}, stripped)`` for an error result whose text ends
    with the refusal trailer, and ``(None, text)`` for every other result. The
    trailer is read from the full text, before any preview cut. It is found on
    the text's own last line, or on the last line of a string inside a JSON
    result (an MCP tool error carries its message in a JSON envelope, where the
    line break is the two characters ``\\n``), the JSON possibly behind a
    short lead. The *phrase* is the line the
    trailer closes, less the CLI's ``PreToolUse:<tool> hook error:`` lead; it says
    what stopped the write and who can lift it. Only
    a reason in ``osprey_connectors.refusals.REASONS`` counts; a result that is
    not an error is never a refusal, whatever it quotes.

    A limits refusal (see the module docstring) is read by :func:`_limits_refusal`
    and returns ``{reason, phrase, violations}``.
    """
    if not is_error:
        return None, text
    if "[osprey-refusal: " not in text:
        return _limits_refusal(text)
    found = _trailer(text)
    if found is not None:
        return found
    # A JSON result, possibly behind a short lead such as ``Error: ``.
    start = text.find("{")
    payload = _container(text[start:]) if start >= 0 else None
    if payload is None:
        return None, text
    hit: list[dict[str, str]] = []
    stripped_payload = _strip_trailers(payload, hit, depth=0)
    if not hit:
        return None, text
    return hit[0], text[:start] + json.dumps(stripped_payload, ensure_ascii=False)


def _limits_refusal(text: str) -> tuple[dict[str, Any] | None, str]:
    """The limits refusal an error result carries, and its text without the mark.

    The mark is read on the text's own last lines or inside a string of a JSON
    result (the executor's envelope carries it in ``error_message``); the
    server's envelope is recognised by its ``error_type``. Every other text is
    ``(None, text)``.
    """
    if "[osprey-limits: " in text:
        found = _limits_mark(text)
        if found is not None:
            violations, stripped = found
            return _limits_frame(violations), stripped
        start = text.find("{")
        payload = _container(text[start:]) if start >= 0 else None
        if payload is not None:
            hit: list[list[dict[str, Any]]] = []
            stripped_payload = _strip_limits_marks(payload, hit, depth=0)
            if hit:
                stripped = text[:start] + json.dumps(stripped_payload, ensure_ascii=False)
                return _limits_frame(hit[0]), stripped
    if LIMITS_REASON not in text:
        return None, text
    envelope = _limits_envelope(text)
    if envelope is None:
        return None, text
    return _limits_frame(envelope), text


def _limits_mark(text: str) -> tuple[list[dict[str, Any]], str] | None:
    """``(violations, text without the mark)`` when *text* ends a line with one.

    The last mark counts; a mark whose JSON is not a list of objects is none.
    """
    matches = list(_LIMITS_MARK_LINE.finditer(text))
    if not matches:
        return None
    match = matches[-1]
    violations = _violations(_container(match.group(1)))
    if not violations:
        return None
    return violations, text[: match.start()] + text[match.end() :]


def _strip_limits_marks(value: Any, hit: list[list[dict[str, Any]]], depth: int) -> Any:
    """*value* with the first limits mark found in its strings stripped."""
    if depth > MAX_DEPTH or hit:
        return value
    if isinstance(value, str):
        found = _limits_mark(value) if "[osprey-limits: " in value else None
        if found is not None:
            hit.append(found[0])
            return found[1]
        inner = _container(value)
        if inner is not None:
            stripped = _strip_limits_marks(inner, hit, depth + 1)
            if hit:
                return json.dumps(stripped, ensure_ascii=False)
        return value
    if isinstance(value, list):
        return [_strip_limits_marks(item, hit, depth + 1) for item in value]
    if isinstance(value, dict):
        return {key: _strip_limits_marks(item, hit, depth + 1) for key, item in value.items()}
    return value


def _limits_envelope(text: str) -> list[dict[str, Any]] | None:
    """The violations of the server's ``limits_violation`` envelope in *text*, or ``None``.

    The envelope may sit behind a short lead and inside MCP envelopes. Its
    ``details`` is one violation (a write the connector refused) or a list of
    them (the server's own check before the write).
    """
    start = text.find("{")
    value: Any = _container(text[start:]) if start >= 0 else None
    for _ in range(MAX_ENVELOPES + 1):
        if isinstance(value, dict) and list(value) == ["result"]:
            inner = value["result"]
            value = _container(inner) if isinstance(inner, str) else inner
            continue
        break
    if not isinstance(value, dict) or value.get("error_type") != LIMITS_REASON:
        return None
    details = value.get("details")
    return _violations(details if isinstance(details, list) else [details]) or [{}]


def _violations(value: Any) -> list[dict[str, Any]]:
    """The refused writes in *value*, each cut to :data:`_VIOLATION_FIELDS`."""
    if not isinstance(value, list):
        return []
    return [
        {field: item.get(field) for field in _VIOLATION_FIELDS}
        for item in value
        if isinstance(item, dict) and item.get("channel") is not None
    ]


def _limits_frame(violations: list[dict[str, Any]]) -> dict[str, Any]:
    """The refusal of a limits violation: reason, phrase and the refused writes."""
    named = [v for v in violations if v.get("channel") is not None]
    if not named:
        phrase = "The channel limits refused the write."
    elif len(named) == 1:
        phrase = f"The channel limits refused {_write_words(named[0])}."
    else:
        phrase = (
            f"The channel limits refused {len(named)} writes: "
            + "; ".join(_write_words(v) for v in named)
            + "."
        )
    return {"reason": LIMITS_REASON, "phrase": phrase, "violations": named}


def _write_words(violation: dict[str, Any]) -> str:
    """``<channel> = <value> (<type>)``; the type is left out when unknown."""
    value = violation.get("attempted_value")
    shown = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
    kind = violation.get("violation_type")
    words = f"{violation['channel']} = {shown}"
    return f"{words} ({kind})" if kind and kind != "unknown" else words


def _trailer(text: str) -> tuple[dict[str, str], str] | None:
    """``({reason, phrase}, text without the trailer)`` when *text* carries one.

    The last trailer counts; a reason outside the closed set is no refusal.
    """
    from osprey_connectors.refusals import REASONS

    matches = list(_REFUSAL_TRAILER.finditer(text))
    if not matches or matches[-1].group(1) not in REASONS:
        return None
    match = matches[-1]
    line = text[: match.start()].rsplit("\n", 1)[-1]
    phrase = _HOOK_ERROR_LEAD.sub("", line).strip()
    return {"reason": match.group(1), "phrase": phrase}, text[: match.start()] + text[match.end() :]


def _strip_trailers(value: Any, hit: list[dict[str, str]], depth: int) -> Any:
    """*value* with the first trailing refusal found in its strings stripped."""
    if depth > MAX_DEPTH:
        return value
    if isinstance(value, str):
        if hit:
            return value
        found = _trailer(value)
        if found is not None:
            hit.append(found[0])
            return found[1]
        inner = _container(value)
        if inner is not None:
            stripped = _strip_trailers(inner, hit, depth + 1)
            if hit:
                return json.dumps(stripped, ensure_ascii=False)
        return value
    if isinstance(value, list):
        return [_strip_trailers(item, hit, depth + 1) for item in value]
    if isinstance(value, dict):
        return {key: _strip_trailers(item, hit, depth + 1) for key, item in value.items()}
    return value


def tool_result_preview(text: str) -> tuple[str, bool]:
    """Return the chat's preview of a tool result, and whether it was shortened.

    An MCP envelope is peeled off first. A JSON object or array left over is cut
    value by value and sent as compact JSON, with the cuts tightened until it fits
    :data:`STRUCTURED_CHARS`. If even the tightest cut is too large, the text is clipped to
    that budget. Anything else is cut at :data:`PLAIN_TEXT_CHARS`.
    """
    payload = _payload(_without_reminders(text))
    if isinstance(payload, str):
        return _head(payload, PLAIN_TEXT_CHARS)
    for string_chars, items in _CUTS:
        limits = _Limits(string_chars, items)
        preview = _dump(_shrink(payload, limits, depth=0))
        if len(preview) <= STRUCTURED_CHARS:
            return preview, limits.cut
    # Keys are never cut, so only a structure whose keys alone exceed the budget gets here.
    # Its depth is capped, unlike the payload's, so it is safe to serialize.
    tightest = _dump(_shrink(payload, _Limits(*_CUTS[-1]), depth=0))
    return _head(tightest, STRUCTURED_CHARS)


def _without_reminders(text: str) -> str:
    """*text* with the CLI's ``<system-reminder>`` notes taken out; unchanged when it has none."""
    cleaned = _SYSTEM_REMINDER.sub("", text)
    return text if cleaned == text else cleaned.strip()


def _payload(text: str) -> str | list[Any] | dict[str, Any]:
    """The value a result carries, with its MCP envelopes peeled off.

    Text that holds no JSON object or array is the value as it stands. An
    envelope is an object whose only key is ``result``, and its value is the
    tool's own result: text, or JSON held in a string.
    """
    value: Any = text
    for _ in range(MAX_ENVELOPES + 1):
        if isinstance(value, str):
            container = _container(value)
            if container is None:
                return value
            value = container
        if not (isinstance(value, dict) and list(value) == ["result"]):
            break
        value = value["result"]
    if isinstance(value, (dict, list, str)):
        return value
    return json.dumps(value)


def _container(text: str) -> dict[str, Any] | list[Any] | None:
    """The JSON object or array that ``text`` holds, or ``None`` when it holds none.

    Only text that opens with a bracket is read as JSON, so a bare number or a
    quoted word stays text, and only text nested no deeper than
    :data:`MAX_PARSE_DEPTH` is handed to the parser. ``NaN``, ``Infinity`` and
    numbers too large for a float become strings, because JSON has no way to
    send them.
    """
    stripped = text.strip()
    if not stripped.startswith(("{", "[")) or _nested_too_deep(stripped):
        return None
    try:
        value = json.loads(stripped, parse_constant=str, parse_float=_finite_float)
    except ValueError:
        return None
    return value if isinstance(value, (dict, list)) else None


def _nested_too_deep(text: str, bound: int = MAX_PARSE_DEPTH) -> bool:
    """Whether ``text`` opens more than ``bound`` containers inside one another.

    Brackets inside strings are not counted. Text with no more openers than
    ``bound`` in total cannot nest deeper and is not scanned.
    """
    if text.count("[") + text.count("{") <= bound:
        return False
    depth = 0
    for match in _STRING_OR_BRACKET.finditer(text):
        char = match.group()[0]
        if char in "[{":
            depth += 1
            if depth > bound:
                return True
        elif char in "]}":
            depth -= 1
    return False


def _finite_float(token: str) -> float | str:
    """A float literal, or its text when it overflows to infinity."""
    value = float(token)
    return value if math.isfinite(value) else token


@dataclass(slots=True)
class _Limits:
    """The cuts one attempt makes, and whether it has cut anything yet."""

    string_chars: int
    items: int
    cut: bool = False


def _shrink(value: Any, limits: _Limits, depth: int) -> Any:
    """``value`` with its long strings, long containers and deep nesting cut."""
    if isinstance(value, str):
        if len(value) <= limits.string_chars:
            return value
        limits.cut = True
        return f"{value[: limits.string_chars]}… +{len(value) - limits.string_chars} chars"
    if not isinstance(value, (dict, list)):
        return value
    if depth > MAX_DEPTH:
        limits.cut = True
        return "{…}" if isinstance(value, dict) else "[…]"
    if isinstance(value, list):
        kept: list[Any] = [_shrink(item, limits, depth + 1) for item in value[: limits.items]]
        if len(value) > limits.items:
            limits.cut = True
            kept.append(f"… +{len(value) - limits.items} more")
        return kept
    record = {
        key: _shrink(item, limits, depth + 1)
        for key, item in itertools.islice(value.items(), limits.items)
    }
    if len(value) > limits.items:
        limits.cut = True
        record.setdefault("…", f"+{len(value) - limits.items} more")
    return record


def _head(text: str, limit: int) -> tuple[str, bool]:
    """``text`` cut to ``limit`` characters, and whether it was cut."""
    return text[:limit], len(text) > limit


def _dump(value: Any) -> str:
    """Compact JSON for ``value``. Non-ASCII text stays as it is, so the budget counts what is read."""
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))
