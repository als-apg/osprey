"""The words the vocabulary guards hold, in one place.

``PROTOCOL_WORDS`` are the words the text an agent reads never names.
``ENGINE_WORDS`` are the simulation engine's own words, which only the engine
plug-ins, the importers and the facility definitions speak; the first scan in
:mod:`tests.facility.test_word_ratchet` matches them.
``RETIRED_ROSTER_WORD`` is the roster's retired word, which no tracked file
names, by content or by path, outside the code that reads the old spelling;
the second scan in :mod:`tests.facility.test_word_ratchet` matches it.
``SITE_EXAMPLE_WORD`` is the example deployment name that named a site, which no
core text carries; the third scan in :mod:`tests.facility.test_word_ratchet`
matches it.
``RETIRED_TWO_KIND_PHRASE`` is the phrase that named two login kinds, which no
core text carries; the fourth scan in :mod:`tests.facility.test_word_ratchet`
matches it.
``RETIRED_BUILT_IN_APP_PHRASE`` is the phrase that called a built-in feature an
app, which no core text carries; the fifth scan in
:mod:`tests.facility.test_word_ratchet` matches it.

A row is a word or a phrase. A word row is a plain pattern string matched line
by line. A phrase row is a :class:`Phrase`, matched over each file's text as
:func:`fold_lines` folds it: prose wraps a phrase across lines, so a line break,
the indent after it and one comment prefix after that read as one space.

``HARDCODED_VOCABULARY_TOKENS`` hold the facility-vocabulary rule: facility
terminology has exactly one source of truth. For the graph paradigm that source
is the store's own ``(c:Class).altLabel``, captured into the *Graph at Hand*
block when the corpus is seeded — so no framework template may ship a
facility's device kinds, class labels or operator synonyms of its own.

Two rendered agents carry the graph terminology partial — the
facility-knowledge-graph subagent and the channel finder in its graph paradigm
— and each is asserted by the test module that owns its render. The token list
and the matching rule live here so the two guards cannot drift into disagreeing
about what the rule forbids.

Rendered text is judged after the strings it received from the facility
definition are masked by origin: ``FACILITY_CONTEXT_KEYS`` name the render
context the build fills from the facility, and every string leaf and key under
them is replaced by ``FACILITY_MASK`` before the words are matched. Masks match
whole words. Every facility-sourced string is masked whatever it is, a bare
guarded word included, so a guarded word that survives masking is OSPREY's. OSPREY's vocabulary table
(:func:`osprey_facility.validate.vocabulary`) is never masked and stays judged,
except its ``relations`` table: its end kinds and key fields are words a
facility string may also be, so they do not shrink what is masked.

Lives in a ``_``-prefixed module rather than ``conftest.py`` because it holds
constants and plain functions, not fixtures. Same convention as
:mod:`tests.cli._lifecycle_build`.
"""

from __future__ import annotations

import re
from bisect import bisect_right
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

# Framework-free, so it lives in the connectors suite's harness; re-exported here.
from osprey_connectors_tests._harness._vocabulary import REFUSAL_BAN_LIST  # noqa: F401

#: One agent-facing text: ``(source, name, field)``. The source is an MCP
#: server, ``ariel_search`` for the ARIEL search descriptors, or ``rendered``
#: for a file a build renders for the agent, named by its path under the
#: render root.
TextKey = tuple[str, str, str]


class Phrase(str):
    """A row that names several words: matched over :func:`fold_lines` text, not by line."""

    __slots__ = ()


#: The comment prefixes a fold drops after a line break and its indent, longest first.
_FOLD_PREFIXES: tuple[str, ...] = ("//", "--", "..", "#", "*", ";", ">", "|")


@dataclass(frozen=True)
class FoldedText:
    """A text with its wrapped lines folded, and where each original line starts in it."""

    text: str
    line_starts: tuple[int, ...]

    def line_at(self, offset: int) -> int:
        """The 1-based line of the original text that *offset* in :attr:`text` lies on."""
        return bisect_right(self.line_starts, offset)

    def lines(self) -> Iterator[tuple[int, str]]:
        """Each line of :attr:`text` with its offset: a phrase is matched within one.

        A break the fold kept is a paragraph break, and ``\\s`` in a pattern
        must not cross it.
        """
        offset = 0
        for line in self.text.split("\n"):
            yield offset, line
            offset += len(line) + 1


def _line_content(line: str) -> str:
    """*line* without its indent, one comment prefix after it, and the spaces after that."""
    body = line.lstrip(" \t")
    for prefix in _FOLD_PREFIXES:
        if body.startswith(prefix):
            return body[len(prefix) :].lstrip(" \t")
    return body


def fold_lines(text: str) -> FoldedText:
    """*text* with each line break between two non-blank lines folded to one space.

    A fold replaces the line break, the spaces or tabs after it and one comment
    prefix after those (``#``, ``//``, ``*``, ``;``, ``--``, ``..``, ``>``,
    ``|``) with a single space. A line that is blank, or holds only a prefix,
    is not folded on either side, so a paragraph break stays a break. A list
    bullet (``-``, ``+``) is not a prefix, so list items stay apart.
    """
    parts: list[str] = []
    starts: list[int] = []
    offset = 0
    previous_blank = True
    for index, raw in enumerate(text.split("\n")):
        line = raw.removesuffix("\r")
        content = _line_content(line).rstrip()
        if index and not previous_blank and content:
            piece = " " + _line_content(line)
            starts.append(offset + 1)
        else:
            piece = ("\n" if index else "") + line
            starts.append(offset + (1 if index else 0))
        parts.append(piece)
        offset += len(piece)
        previous_blank = not content
    return FoldedText("".join(parts), tuple(starts))


#: The pyAT attributes a corrector or a strength writes and the ``axis`` key a
#: monitor reads. Code outside the engine's zones reads a binding's ``role``
#: and ``plane`` instead. A string, not a compiled pattern: ``git grep -P``
#: takes it as written.
ENGINE_WORDS = r"\bKickAngle\b|\bPolynom[AB]\b|[\"']axis[\"']"

#: The roster's retired word, singular or plural: on its own, as a snake_case
#: or kebab-case part, as the capitalised part of a camelCase name, or all
#: capitals. Letter lookarounds rather than ``\b``, because ``_`` is a word
#: character and ``\b`` would miss the word in the middle of a snake_case name.
#: Other words that merely contain it (the adjective for one's own, an
#: impersonation) are not matches. A string for ``git grep -P``, as
#: ``ENGINE_WORDS``; its own source line carries the scan's line marker.
RETIRED_ROSTER_WORD = r"(?<![A-Za-z])[Pp]ersonas?(?![a-z])|(?<=[a-z0-9])Personas?(?![a-z])|(?<![A-Za-z])PERSONAS?(?![A-Za-z])"  # retired-spelling

#: The phrase that named two login kinds: a tier and an app, in any case, joined
#: by ``or``, ``and`` or a slash, or opening a comma list. There is one kind, the
#: login. The words ``tier`` and ``app`` on their own stay product words; only
#: the pair is retired. A :class:`Phrase`, matched over folded text.
RETIRED_TWO_KIND_PHRASE = Phrase(
    r"(?i)\btiers?,?\s+(?:or|and|/)\s+(?:an?\s+)?apps?\b"
    r"|\btiers?/apps?\b"
    r"|(?<!,\s)\btiers?,\s+(?:an?\s+)?apps?\s+and\b"
)

#: The phrase that called a built-in feature an app: the channel finder, ARIEL,
#: the logbook, facility knowledge or Bluesky followed by ``app`` or ``apps``, in
#: any case. OSPREY ships no app of its own; prose says "the channel finder" for
#: the feature and "the channel-finder login" for its render. Only white space
#: joins the two words, so an identifier such as ``ariel-app`` is not a match,
#: nor is the web framework's "application". A :class:`Phrase`, matched over
#: folded text.
RETIRED_BUILT_IN_APP_PHRASE = Phrase(
    r"(?i)\b(?:channel[-\s]finder|ariel|logbook|knowledge|bluesky)\s+apps?\b"
)

#: The example deployment name that named a site; examples use ``my-assistant``.
SITE_EXAMPLE_WORD = r"\bals-assistant\b"

# Case-sensitive on purpose: lowercase ``epics`` names a connector type in config
# text, and the bare demo prefix ``SR`` without a colon is not a match.
PROTOCOL_WORDS = re.compile(r"\bPVs?\b|\bEPICS\b|SR:")

# Texts that still name a protocol word; an entry leaves when its wording changes.
PENDING_REWORDING: frozenset[TextKey] = frozenset(
    {
        (
            "channel_finder_in_context",
            "ask_channels",
            "inputSchema/properties/question/description",
        ),
        ("channel_finder_graph", "read_cypher", "description"),
        ("channel_finder_graph", "search_channels", "description"),
        ("ariel", "keyword_search", "description"),
        ("ariel_search", "keyword_search", "description"),
        ("control_system", "archiver_read", "inputSchema/properties/channels/description"),
        ("control_system", "channel_read", "inputSchema/properties/channels/description"),
        ("graph", "example_queries", "description"),
        ("graph", "read_cypher", "description"),
        ("phoebus", "phoebus_open_databrowser", "description"),
        ("phoebus", "phoebus_open_databrowser", "inputSchema/properties/channels/description"),
        ("phoebus", "phoebus_perceive", "description"),
        ("rendered", ".claude/agents/channel-finder.md", "text"),
        ("rendered", ".claude/agents/data-visualizer.md", "text"),
        ("rendered", ".claude/agents/facility-knowledge-graph.md", "text"),
        ("rendered", ".claude/agents/pyat-specialist.md", "text"),
        # Byte copies of CANOPY's own skills (tests/integrations/canopy/fixtures/
        # canopy-copies.json): their wording changes in CANOPY, not here.
        ("rendered", ".claude/skills/canopy-panel-builder/SKILL.md", "text"),
        ("rendered", ".claude/skills/canopy-operator/SKILL.md", "text"),
        # Lists each screen's devices under the facility's own system prefix,
        # which the example facility spells ``SR``, so its device lines read
        # ``SR: <labels>``.
        ("rendered", ".claude/skills/canopy-screens/SKILL.md", "text"),
        ("rendered", ".claude/output-styles/control-operator.md", "text"),
        # The per-connection detail and the test-IOC rule: on-demand skills that
        # speak each connection's own protocol words.
        ("rendered", ".claude/skills/control-system-connections/SKILL.md", "text"),
        ("rendered", ".claude/skills/test-ioc-safety/SKILL.md", "text"),
        ("rendered", ".claude/skills/session-report/reference.md", "text"),
        ("rendered", ".claude/skills/writing-bluesky-plans/SKILL.md", "text"),
        ("rendered", "CLAUDE.md", "text"),
    }
)

#: The render-context keys the build fills from the facility definition.
FACILITY_CONTEXT_KEYS: tuple[str, ...] = (
    "facility_facts",
    "middle_layer_families",
    "served_decks",
    "measurement",
)

#: What a facility-sourced string reads as once masked; it does not match
#: ``PROTOCOL_WORDS``, so a failing guard stays readable.
FACILITY_MASK = "[facility]"

#: Keys of the vocabulary table whose strings do not count as OSPREY's vocabulary
#: when facility strings are collected.
NON_VOCABULARY_KEYS = frozenset({"relations"})


def _string_leaves(value: Any) -> Iterator[str]:
    """Every stripped, non-empty string leaf and mapping key under *value*."""
    if isinstance(value, str):
        if stripped := value.strip():
            yield stripped
    elif isinstance(value, Mapping):
        for key, item in value.items():
            yield from _string_leaves(key)
            yield from _string_leaves(item)
    elif isinstance(value, Iterable) and not isinstance(value, bytes | bytearray):
        for item in value:
            yield from _string_leaves(item)


def facility_strings(*values: Any) -> frozenset[str]:
    """The strings *values* carry, minus the leaves of OSPREY's vocabulary table.

    The table's ``relations`` rows are left out of what is subtracted.
    """
    from osprey_facility.validate import vocabulary

    table = {key: value for key, value in vocabulary().items() if key not in NON_VOCABULARY_KEYS}
    return frozenset(_string_leaves(values)) - frozenset(_string_leaves(table))


def render_root_facility_strings(root: Path) -> frozenset[str]:
    """The facility-sourced strings the build handed the templates of one render root.

    Besides the :data:`FACILITY_CONTEXT_KEYS`, the CANOPY screens guide: its
    titles, summaries, device labels and collections are read out of the
    deployment's screen library and facility file, by the same producer the
    build calls. The skill's own frame stays unmasked.
    """
    from osprey.cli.templates.claude_code import config_derived_context
    from osprey.integrations.canopy.screen_guide import screen_guide_context

    config_file = root / "config.yml"
    config = (
        yaml.safe_load(config_file.read_text(encoding="utf-8")) or {}
        if config_file.is_file()
        else {}
    )
    context = config_derived_context(config, root)
    return facility_strings(
        *(context[key] for key in FACILITY_CONTEXT_KEYS),
        screen_guide_context(config, root),
    )


def mask_facility_text(text: str, strings: Iterable[str]) -> str:
    """*text* with every whole-word occurrence of a guarded facility string masked.

    Only the strings that carry a ``PROTOCOL_WORDS`` match are candidates, a
    string that is nothing but a guarded word included; the longest is tried
    first so a short string never splits a longer one.
    """
    candidates = sorted(
        {s for s in strings if PROTOCOL_WORDS.search(s)},
        key=lambda s: (-len(s), s),
    )
    if not candidates:
        return text
    pattern = r"(?<!\w)(?:" + "|".join(re.escape(s) for s in candidates) + r")(?!\w)"
    return re.sub(pattern, FACILITY_MASK, text)


#: Facility vocabulary that a framework prompt may not spell for itself: the
#: concrete class labels and the operator synonyms the partial used to ship.
HARDCODED_VOCABULARY_TOKENS: tuple[str, ...] = (
    "dcct",
    "bcm",
    "bpm",
    "quad",
    "Quadrupole",
    "BeamPositionMonitor",
    "HCorrector",
    "VCorrector",
    "Corrector",
)


def hardcoded_vocabulary_hits(text: str) -> list[str]:
    """Tokens from the facility-vocabulary rule that survive in *text*.

    The CamelCase class names are matched case-sensitively, so English prose
    about "a quadrupole" is not read as the class label ``Quadrupole``. The
    lowercase operator tokens are matched case-insensitively but word-bounded,
    so "quadrupole" does not false-positive on the abbreviation "quad".
    """
    hits: list[str] = []
    for token in HARDCODED_VOCABULARY_TOKENS:
        if token[0].isupper():
            if token in text:
                hits.append(token)
        elif re.search(rf"\b{re.escape(token)}\b", text, re.IGNORECASE):
            hits.append(token)
    return hits
