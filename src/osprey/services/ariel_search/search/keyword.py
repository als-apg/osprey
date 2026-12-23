"""ARIEL keyword search module.

This module provides full-text search using PostgreSQL's built-in
text search capabilities with optional fuzzy matching fallback.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from dataclasses import dataclass, replace
from datetime import datetime
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, cast

from pydantic import BaseModel, Field

from osprey.services.ariel_search.database.repository import (
    SEARCH_COUNT_CAP,
    warn_schema_behind_once,
)
from osprey.services.ariel_search.database.search_fts import (
    ATTACHMENT_TEXT_DOCUMENT,
    EMPTY_TSQUERY,
    FTS_CONFIG,
    MIN_TERM_COVERAGE,
    PHRASE_TSQUERY_LEG,
    PLAIN_TSQUERY_LEG,
    build_expanded_tsquery,
    coverage_terms,
    keyword_fts_expression,
)
from osprey.services.ariel_search.exceptions import PatternError
from osprey.services.ariel_search.models import (
    END_BOUND_DESCRIPTION,
    START_BOUND_DESCRIPTION,
    DiagnosticLevel,
    SearchDiagnostic,
    TimeBoundText,
)
from osprey.services.ariel_search.search.base import (
    ExpansionGroup,
    ModuleOutput,
    ParameterDescriptor,
    ParsedKeywordQuery,
    PatternSpan,
    SearchToolDescriptor,
)
from osprey.services.ariel_search.search.patterns import (
    Accepted,
    accept_pattern,
    extract_pattern_spans,
    glob_to_are,
    is_glob,
    strip_trailing_question,
)
from osprey_connectors.logger import get_logger

if TYPE_CHECKING:
    from osprey.services.ariel_search.config import ARIELConfig
    from osprey.services.ariel_search.database.repository import ARIELRepository
    from osprey.services.ariel_search.filters import EntryFilter
    from osprey.services.ariel_search.models import EnhancedLogbookEntry
    from osprey.services.ariel_search.search.base import QueryExpansion
    from osprey.services.ariel_search.search.patterns import RawSpan

logger = get_logger("ariel")

#: The boolean operator words a keyword query recognizes, each with the
#: ``tsquery`` symbol it stands for. Matched case-insensitively as whole words.
_OPERATOR_SYMBOLS: Mapping[str, str] = MappingProxyType({"AND": "&", "OR": "|", "NOT": "!"})

#: The boolean operator words a keyword query recognizes.
ALLOWED_OPERATORS = frozenset(_OPERATOR_SYMBOLS)

#: Field prefixes :func:`parse_query` lifts out of a query. Each is lower-case
#: and colon-terminated; the filter key is the prefix without its colon, and
#: :func:`keyword_search` applies each key as a parameterized predicate.
ALLOWED_FIELD_PREFIXES = frozenset({"author:", "date:"})

#: Longest first, so no prefix can shadow a longer one that starts with it.
_FIELD_PREFIXES_LONGEST_FIRST = tuple(sorted(ALLOWED_FIELD_PREFIXES, key=lambda p: (-len(p), p)))

#: Minimum ``pg_trgm`` similarity a row must reach to be a fuzzy-fallback hit.
DEFAULT_FUZZY_THRESHOLD = 0.3

MAX_QUERY_LENGTH = 1000

#: Whether the pattern machinery (``/regex/`` spans and ``*`` globs) is armed.
#: On by default: the forms are what an operator reaches for first, and a
#: deployment that wants ``*`` treated as ordinary text says so explicitly.
DEFAULT_PATTERNS_ENABLED = True

#: Statement-timeout envelope, in seconds, wrapped around a keyword search that
#: emitted at least one ``~*`` predicate. Ten seconds is generous for an
#: indexed pattern and short enough that a pathological one gives the operator
#: a timeout diagnostic instead of a hung control-room panel.
DEFAULT_PATTERN_TIMEOUT_SECONDS = 10.0

#: Config block the keyword knobs are read from.
_SETTINGS_PREFIX = "search_modules.keyword.settings"


@dataclass(frozen=True)
class KeywordSearchSettings:
    """Query knobs read from ``search_modules.keyword.settings``.

    Attributes:
        patterns_enabled: Whether ``/regex/`` spans and ``*`` globs are
            recognized. Defaults to :data:`DEFAULT_PATTERNS_ENABLED`; False
            makes both forms ordinary full-text tokens.
        pattern_timeout_seconds: Statement-timeout envelope applied to a
            pattern-bearing search. Defaults to
            :data:`DEFAULT_PATTERN_TIMEOUT_SECONDS`.
        fuzzy_threshold: Minimum ``pg_trgm`` similarity, in ``[0, 1]``, a row
            must reach to be returned by the fuzzy fallback. Defaults to
            :data:`DEFAULT_FUZZY_THRESHOLD`.
    """

    patterns_enabled: bool = DEFAULT_PATTERNS_ENABLED
    pattern_timeout_seconds: float = DEFAULT_PATTERN_TIMEOUT_SECONDS
    fuzzy_threshold: float = DEFAULT_FUZZY_THRESHOLD

    @classmethod
    def from_ariel_config(cls, config: ARIELConfig | None) -> KeywordSearchSettings:
        """Read the module's ``settings`` block, defaults filled in.

        An absent block is the normal case and yields the defaults. A *present*
        key of the wrong type is refused rather than defaulted, for the same
        reason the hybrid module refuses one: silently ignoring
        ``patterns_enabled: "yes"`` would leave the deployment on the behaviour
        it explicitly asked to leave, which is far harder to diagnose than a
        refusal. The timeout is likewise never clamped up into range — a
        configured ``0`` means the deployment believes it disabled the
        envelope, and answering that with a silent ten seconds is worse than
        naming the key.

        Args:
            config: The loaded ARIEL configuration, or ``None``.

        Returns:
            The resolved settings.

        Raises:
            ValueError: If ``patterns_enabled`` is present but not a boolean,
                ``pattern_timeout_seconds`` is present but not a number
                ``>= 0.001``, or ``fuzzy_threshold`` is present but not a number
                in ``[0, 1]``.
        """
        module = config.search_modules.get("keyword") if config is not None else None
        settings = module.settings if module is not None else None
        if not isinstance(settings, dict):
            return cls()

        patterns_enabled = settings.get("patterns_enabled", cls.patterns_enabled)
        if not isinstance(patterns_enabled, bool):
            raise ValueError(
                f"{_SETTINGS_PREFIX}.patterns_enabled must be a boolean, got {patterns_enabled!r}"
            )

        timeout = settings.get("pattern_timeout_seconds", cls.pattern_timeout_seconds)
        # ``bool`` is a subclass of ``int``, so ``True`` would otherwise pass as
        # the number 1 — a spelling that means nothing here and is refused.
        if not isinstance(timeout, (int, float)) or isinstance(timeout, bool) or timeout < 0.001:
            raise ValueError(
                f"{_SETTINGS_PREFIX}.pattern_timeout_seconds must be a number >= 0.001, "
                f"got {timeout!r}"
            )

        threshold = settings.get("fuzzy_threshold", cls.fuzzy_threshold)
        if (
            not isinstance(threshold, (int, float))
            or isinstance(threshold, bool)
            or not 0 <= threshold <= 1
        ):
            raise ValueError(
                f"{_SETTINGS_PREFIX}.fuzzy_threshold must be a number in [0, 1], got {threshold!r}"
            )

        return cls(
            patterns_enabled=patterns_enabled,
            pattern_timeout_seconds=float(timeout),
            fuzzy_threshold=float(threshold),
        )


def _balance_quotes(query: str) -> str:
    """Balance unbalanced quotes in a query string.

    Handles queries with odd numbers of double quotes by escaping
    the unbalanced quote as literal text.

    Args:
        query: User search query that may have unbalanced quotes

    Returns:
        Query with balanced quotes
    """
    quote_count = query.count('"')
    if quote_count % 2 == 0:
        return query

    # Find the position of the last unbalanced quote and escape it
    # by removing it (treating it as literal text)
    logger.warning(
        f"Unbalanced quotes detected in query, auto-balancing: {query[:50]}..."
        if len(query) > 50
        else f"Unbalanced quotes detected in query, auto-balancing: {query}"
    )

    # Strategy: Find the last quote and remove it to balance
    # This preserves the most complete quoted phrases
    last_quote_idx = query.rfind('"')
    if last_quote_idx >= 0:
        query = query[:last_quote_idx] + query[last_quote_idx + 1 :]

    return query


def parse_query(query: str) -> tuple[str, dict[str, str], list[str]]:
    """Parse user query to extract field filters, phrases, and terms.

    Args:
        query: User search query

    Returns:
        Tuple of (search_text, field_filters, phrases)
        - search_text: Query text for FTS
        - field_filters: Dict of filter values keyed by field name (an
          :data:`ALLOWED_FIELD_PREFIXES` entry without its colon)
        - phrases: List of quoted phrases
    """
    field_filters: dict[str, str] = {}
    phrases: list[str] = []

    query = _balance_quotes(query)

    phrase_pattern = r'"([^"]+)"'
    phrase_matches = re.findall(phrase_pattern, query)
    phrases.extend(phrase_matches)

    remaining = re.sub(phrase_pattern, "", query)

    tokens = remaining.split()
    search_tokens: list[str] = []

    for token in tokens:
        lower_token = token.lower()
        prefix = next((p for p in _FIELD_PREFIXES_LONGEST_FIRST if lower_token.startswith(p)), None)
        if prefix is None:
            search_tokens.append(token)
        else:
            field_filters[prefix[:-1]] = token[len(prefix) :]

    search_text = " ".join(search_tokens)
    return search_text, field_filters, phrases


def _pattern_diagnostic(message: str) -> SearchDiagnostic:
    """Build the INFO diagnostic used for every pattern-parsing notice."""
    return SearchDiagnostic(
        level=DiagnosticLevel.INFO,
        source="keyword",
        message=message,
        category="pattern",
    )


def parse_keyword_query(query: str, *, patterns_enabled: bool = True) -> ParsedKeywordQuery:
    r"""Parse a keyword-mode query into text, filters, phrases and patterns.

    This is the whole-query parser for keyword search. It wraps -- and never
    replaces -- :func:`parse_query`, which remains the only field/phrase parser:

    1. truncate to :data:`MAX_QUERY_LENGTH` (WARNING log + WARNING diagnostic)
    2. :func:`~osprey.services.ariel_search.search.patterns.strip_trailing_question`
       so ``/SR0[1-4]C___BPM\d+/?`` still parses as a pattern
    3. :func:`~osprey.services.ariel_search.search.patterns.extract_pattern_spans`
       to lift ``/.../`` spans out of the text
    4. :func:`parse_query` on the residual text for ``search_text`` /
       ``field_filters`` / ``phrases``
    5. glob detection over the returned ``search_text``

    A glob token or ``/.../`` body that cannot be index-accelerated is *not*
    dropped: the glob token stays where it was in ``search_text`` and a rejected
    span's BODY text is appended to ``search_text``, so ``/ab/`` still reaches
    full-text search as the word ``ab``. Both cases add an INFO diagnostic naming
    the original token. Only ``//`` loses its text.

    ``pattern_spans`` lists accepted glob tokens (in token order) followed by
    accepted ``/.../`` spans (in query order).

    Args:
        query: Raw user query.
        patterns_enabled: When False, skip the trailing-``?`` strip, span
            extraction and glob detection entirely -- ``*`` is ordinary text and
            a trailing ``?`` is left for :func:`parse_query` to handle as today.
            The trailing-``?`` strip exists only so ``/regex/?`` works, so it is
            switched off with the rest of the pattern machinery.

    Returns:
        A :class:`~osprey.services.ariel_search.search.base.ParsedKeywordQuery`.
    """
    diagnostics: list[SearchDiagnostic] = []

    if len(query) > MAX_QUERY_LENGTH:
        original_length = len(query)
        query = query[:MAX_QUERY_LENGTH]
        message = f"Query truncated from {original_length} to {MAX_QUERY_LENGTH} characters"
        logger.warning(message)
        diagnostics.append(
            SearchDiagnostic(
                level=DiagnosticLevel.WARNING,
                source="keyword",
                message=message,
                category="truncation",
            )
        )

    residual = query
    raw_spans: tuple[RawSpan, ...] = ()
    if patterns_enabled:
        extraction = extract_pattern_spans(strip_trailing_question(query))
        residual = extraction.residual_text
        raw_spans = extraction.spans
        diagnostics.extend(_pattern_diagnostic(notice) for notice in extraction.notices)

    search_text, field_filters, phrases = parse_query(residual)

    pattern_spans: list[PatternSpan] = []
    if patterns_enabled:
        kept_tokens: list[str] = []

        for token in search_text.split():
            if not is_glob(token):
                kept_tokens.append(token)
                continue
            decision = accept_pattern(glob_to_are(token))
            if isinstance(decision, Accepted):
                pattern_spans.append(PatternSpan(body=decision.are, source="glob", original=token))
            else:
                kept_tokens.append(token)
                diagnostics.append(_pattern_diagnostic(f'"{token}": {decision.reason}'))

        for span in raw_spans:
            decision = accept_pattern(span.body)
            if isinstance(decision, Accepted):
                pattern_spans.append(
                    PatternSpan(body=span.body, source="regex", original=span.original)
                )
            else:
                kept_tokens.extend(span.body.split())
                diagnostics.append(_pattern_diagnostic(f'"{span.original}": {decision.reason}'))

        search_text = " ".join(kept_tokens)

    return ParsedKeywordQuery(
        search_text=search_text,
        field_filters=field_filters,
        phrases=tuple(phrases),
        pattern_spans=tuple(pattern_spans),
        diagnostics=tuple(diagnostics),
    )


_BOOLEAN_OPERATOR_RE = re.compile(
    r"\b(?:" + "|".join(re.escape(word) for word in _OPERATOR_SYMBOLS) + r")\b",
    re.IGNORECASE,
)

#: Message of the INFO diagnostic reporting a boolean query searched without
#: expansion. Shared with the service, which reports the same skip under its own
#: source when it declines the expansion before dispatch.
EXPANSION_SKIPPED_MESSAGE = "expansion skipped: boolean operators present"


def has_boolean_operators(search_text: str) -> bool:
    """Whether `search_text` would take the ``websearch_to_tsquery`` path.

    A word in :data:`ALLOWED_OPERATORS` or its ``tsquery`` symbol routes the
    query to ``websearch_to_tsquery``. :func:`build_tsquery` asks this function
    for its path, and so does the search service one layer up when it decides
    whether to resolve an expansion at all, so no two callers disagree about
    which queries take that path.

    Args:
        search_text: The parsed keyword search text.

    Returns:
        True when the text carries an explicit boolean operator.
    """
    if _BOOLEAN_OPERATOR_RE.search(search_text):
        return True
    return any(symbol in search_text for symbol in _OPERATOR_SYMBOLS.values())


def build_tsquery(search_text: str, phrases: list[str]) -> str:
    """Build PostgreSQL tsquery from parsed query components.

    Args:
        search_text: Main search text with operators
        phrases: List of exact phrases to match

    Returns:
        tsquery expression string
    """
    tsquery_parts: list[str] = []

    # Process main search text
    if search_text.strip():
        if has_boolean_operators(search_text):
            tsquery_parts.append(f"websearch_to_tsquery({FTS_CONFIG}, %s)")
        else:
            tsquery_parts.append(PLAIN_TSQUERY_LEG)

    # Add phrase matches
    tsquery_parts.extend([PHRASE_TSQUERY_LEG] * len(phrases))

    if not tsquery_parts:
        return EMPTY_TSQUERY

    return " && ".join(tsquery_parts)


def _expansion_skipped_diagnostic() -> SearchDiagnostic:
    """INFO diagnostic reporting a boolean query searched without expansion."""
    return SearchDiagnostic(
        level=DiagnosticLevel.INFO,
        source="keyword",
        message=EXPANSION_SKIPPED_MESSAGE,
        category="expansion",
    )


def _name_pattern(error: PatternError, spans: tuple[PatternSpan, ...]) -> PatternError:
    """Return `error` with `pattern` filled in from the spans this search sent.

    The repository knows only PostgreSQL's message, not which of the query's
    patterns produced it. This module sent the spans, so it can name the
    original query text: the sole span when there was only one, otherwise the
    first span whose bound body appears in the message.

    Args:
        error: The error the repository raised.
        spans: The pattern spans this search bound, in the order they were bound.

    Returns:
        A `PatternError` naming the offending pattern, or `error` unchanged when
        it already names one or the culprit cannot be identified.
    """
    if error.pattern is not None or not spans:
        return error
    if len(spans) == 1:
        culprit: PatternSpan | None = spans[0]
    else:
        culprit = next((span for span in spans if span.body in error.message), None)
    if culprit is None:
        return error
    return PatternError(
        error.message,
        pattern=culprit.original,
        technical_details=dict(error.technical_details),
    )


async def _attach_caption_matches(
    results: list[tuple[EnhancedLogbookEntry, float, list[str]]],
    repository: ARIELRepository,
    config: ARIELConfig,
    **match: Any,
) -> None:
    """Mark each hit with the ids of its attachments whose caption matched.

    One ``caption_matches`` call over the hit ids with `match` as its match
    keywords: the tsquery and pattern bodies the main statement used, or the
    coverage form for partial hits. A hit whose captions matched gets
    ``_matched_attachment_ids``; any other hit is left untouched. The ids are
    supplementary evidence: a timeout or database failure logs one WARNING and
    marks nothing, so it never fails a search the main statement answered.
    """
    from osprey.services.ariel_search.attachments.compose import caption_model_id
    from osprey.services.ariel_search.exceptions import (
        DatabaseQueryError,
        SearchTimeoutError,
    )

    try:
        matched = await repository.caption_matches(
            [entry["entry_id"] for entry, _score, _highlights in results],
            caption_model_id(config),
            **match,
        )
    except (SearchTimeoutError, DatabaseQueryError) as e:
        logger.warning(f"keyword_search: caption matching skipped: {e}")
        return
    for entry, _score, _highlights in results:
        ids = matched.get(entry["entry_id"])
        if ids:
            cast("dict[str, Any]", entry)["_matched_attachment_ids"] = list(ids)


def _phrase_tsquery(
    parsed: ParsedKeywordQuery, expansion: QueryExpansion | None
) -> tuple[str, list[Any]] | None:
    """The tsquery requiring only the query's quoted phrases, or None without any.

    Built the way the strict statement builds its phrase legs, alternatives
    included, so relaxing the plain words never changes what a phrase means.
    """
    if not parsed.phrases:
        return None
    if expansion is not None:
        return build_expanded_tsquery(replace(parsed, search_text=""), expansion)
    return build_tsquery("", list(parsed.phrases)), list(parsed.phrases)


def _partial_diagnostic(
    results: list[tuple[EnhancedLogbookEntry, float, list[str]]],
) -> SearchDiagnostic:
    """INFO diagnostic saying the hits are partial and which words none holds."""
    first = cast("Mapping[str, Any]", results[0][0])
    total = len(first.get("_matched_terms", ())) + len(first.get("_missing_terms", ()))
    needed = math.ceil(MIN_TERM_COVERAGE * total)
    found = {
        word
        for entry, _score, _highlights in results
        for word in cast("Mapping[str, Any]", entry).get("_matched_terms", ())
    }
    absent = [word for word in first.get("_missing_terms", ()) if word not in found]
    message = f"no entry contains every term; showing entries with at least {needed} of {total}"
    if absent:
        message += f"; terms found in no hit: {', '.join(absent)}"
    return SearchDiagnostic(
        level=DiagnosticLevel.INFO, source="keyword", message=message, category="partial"
    )


async def keyword_search(
    query: str,
    repository: ARIELRepository,
    config: ARIELConfig,
    *,
    max_results: int = 10,
    start_date: datetime | None = None,
    end_date: datetime | None = None,
    author: str | None = None,
    source_system: str | None = None,
    include_highlights: bool = True,
    fuzzy_fallback: bool = True,
    parsed: ParsedKeywordQuery | None = None,
    query_expansion: QueryExpansion | None = None,
    entry_filter: EntryFilter | None = None,
    offset: int | None = None,
    **kwargs: Any,
) -> list[tuple[EnhancedLogbookEntry, float, list[str]]] | ModuleOutput:
    """Execute keyword search against the logbook database.

    Uses PostgreSQL full-text search with optional fuzzy matching fallback,
    literal ``raw_text ~* %s`` pattern predicates, and vocabulary expansion.

    **Matching steps.** Plain words are all required first. When no entry has
    them all and the query has at least two plain words, no boolean operator
    and no pattern, the entries holding at least :data:`MIN_TERM_COVERAGE` of
    the words are returned instead, under the same filters and with every
    quoted phrase still required; each such hit carries ``_matched_terms`` and
    ``_missing_terms``, and the output an INFO diagnostic of category
    ``partial``. Only when that finds nothing too does the trigram fuzzy
    fallback run.

    **Return shape.** A call that came through the ARIEL search service -- one
    that supplied `parsed`, `query_expansion`, `entry_filter` or `offset` --
    gets a `ModuleOutput` (reporting the matching ``tier``)
    carrying diagnostics and the expansion the executed SQL actually contained.
    A direct call that supplied neither gets the bare list of result tuples it
    has always returned. Nothing about the search itself differs between the two.

    **Parsing.** The service parses once, above dispatch, and hands the result
    in as `parsed`; only a direct caller reaches :func:`parse_keyword_query`
    here. The service parses with the pattern machinery armed, so a deployment
    that set ``patterns_enabled: false`` gets its parse redone here without it
    -- ``*`` and ``/.../`` are then ordinary full-text tokens, as configured.

    Args:
        query: Search query with optional operators (AND, OR, NOT)
            and field prefixes (:data:`ALLOWED_FIELD_PREFIXES`)
        repository: ARIEL database repository
        config: ARIEL configuration
        max_results: Maximum entries to return (default: 10)
        start_date: Filter entries after this time
        end_date: Filter entries before this time
        author: Filter by author name (ILIKE match)
        source_system: Filter by source system (exact match)
        include_highlights: Include highlighted snippets (default: True)
        fuzzy_fallback: Fall back to fuzzy search if no exact matches
        parsed: The service's parse of `query`. ``None`` means a direct caller,
            and this module parses `query` itself.
        query_expansion: The vocabulary expansion resolved for this request, or
            ``None`` when none applies. A query carrying explicit boolean
            operators is searched unexpanded with an INFO diagnostic, because
            ``websearch_to_tsquery`` syntax cannot group alternatives.
        entry_filter: Dimension filter (C-FILTER). Its ``to_sql`` clauses are
            ANDed into every tier -- strict, partial and fuzzy -- beside the
            legacy `author`/`source_system` filters, which fuzzy still ignores.
        offset: The page offset (C-MODOUT). When given, every tier is asked
            for one page at `offset` plus its capped unpaged count; the tier is
            the first whose count is non-zero, so a later page never falls back
            to a looser tier. The output carries ``total`` (exact for strict,
            inexact for partial and fuzzy) and ``has_more``.

    Returns:
        `ModuleOutput` when `parsed`, `query_expansion`, `entry_filter` or
        `offset` was supplied, else a
        list of (entry, score, highlights) tuples sorted by relevance.

    Raises:
        SearchTimeoutError: If a pattern-bearing statement exceeded its
            timeout envelope; the caller reports it with the expansion the
            statement carried.
        PatternError: If PostgreSQL refused to compile one of the patterns,
            re-raised naming the query text it came from.
    """
    via_service = (
        parsed is not None
        or query_expansion is not None
        or entry_filter is not None
        or offset is not None
    )
    filtering = entry_filter is not None

    if not query.strip():
        return (
            ModuleOutput(
                entries=[],
                total=0,
                total_exact=True,
                has_more=False,
                tier="strict",
                filter_applied=filtering,
            )
            if via_service
            else []
        )

    logger.info(
        f"keyword_search: query={query!r}, max_results={max_results}, "
        f"start_date={start_date}, end_date={end_date}"
    )

    settings = KeywordSearchSettings.from_ariel_config(config)
    if parsed is None:
        parsed = parse_keyword_query(query, patterns_enabled=settings.patterns_enabled)
    elif not settings.patterns_enabled and parsed.pattern_spans:
        # The service parses with patterns armed; this deployment turned them
        # off. Re-parse rather than drop the spans, so their original text goes
        # back into the full-text query instead of vanishing.
        parsed = parse_keyword_query(query, patterns_enabled=False)

    diagnostics: list[SearchDiagnostic] = list(parsed.diagnostics)
    search_text = parsed.search_text
    phrases = list(parsed.phrases)
    field_filters = parsed.field_filters

    expansion_applied: tuple[ExpansionGroup, ...] = ()
    tsquery_sql: str | None = None
    tsquery_params: list[Any] | None = None

    # Text, pattern and filter clauses are kept apart so the partial step can
    # reuse the filters without the all-words requirement.
    params: list[Any] = []
    where_clauses: list[str] = []
    filter_params: list[Any] = []
    filter_clauses: list[str] = []

    # One read of the schema fact per query: the WHERE built here, the rank and
    # headline the repository builds, and the fuzzy fallback all select from it.
    schema_facts = await repository.schema_facts()
    v2 = schema_facts.has_v2_fts
    if not v2:
        warn_schema_behind_once()

    if search_text.strip() or phrases:
        fts_expression = keyword_fts_expression(config, v2=v2)
        expand = query_expansion is not None and bool(query_expansion.groups)

        if expand and has_boolean_operators(search_text):
            diagnostics.append(_expansion_skipped_diagnostic())
            expand = False

        if expand and query_expansion is not None:
            tsquery_sql, tsquery_params = build_expanded_tsquery(parsed, query_expansion)
            where_clauses.append(f"{fts_expression} @@ ({tsquery_sql})")
            params.extend(tsquery_params)
            expansion_applied = query_expansion.groups
        else:
            if search_text.strip():
                params.append(search_text)

            params.extend(phrases)

            where_clauses.append(f"{fts_expression} @@ ({build_tsquery(search_text, phrases)})")

    for span in parsed.pattern_spans:
        if v2:
            where_clauses.append(f"(raw_text ~* %s OR {ATTACHMENT_TEXT_DOCUMENT} ~* %s)")
            params.extend([span.body, span.body])
        else:
            where_clauses.append("raw_text ~* %s")
            params.append(span.body)

    if "author" in field_filters:
        filter_clauses.append("author ILIKE %s")
        filter_params.append(f"%{field_filters['author']}%")

    if "date" in field_filters:
        date_val = field_filters["date"]
        if len(date_val) == 7:
            filter_clauses.append("timestamp >= %s AND timestamp < %s")
            filter_params.append(f"{date_val}-01")
            year, month = int(date_val[:4]), int(date_val[5:7])
            next_month = f"{year + 1}-01-01" if month == 12 else f"{year}-{month + 1:02d}-01"
            filter_params.append(next_month)
        else:
            filter_clauses.append("DATE(timestamp) = %s")
            filter_params.append(date_val)

    if start_date:
        filter_clauses.append("timestamp >= %s")
        filter_params.append(start_date)
    if end_date:
        filter_clauses.append("timestamp <= %s")
        filter_params.append(end_date)

    if author and "author" not in field_filters:
        filter_clauses.append("author ILIKE %s")
        filter_params.append(f"%{author}%")
    if source_system:
        filter_clauses.append("source_system = %s")
        filter_params.append(source_system)

    excluded_clauses: list[str] = []
    excluded_params: list[Any] = []

    # The dimension filter (C-FILTER) over alias ``e``, which every tier's
    # statement uses; fuzzy receives the same filter on its own.
    if entry_filter is not None and not entry_filter.is_empty():
        from osprey.services.ariel_search.enhancement.status import (
            filter_needs_build_keys,
            store_enhancement_context,
        )
        from osprey.services.ariel_search.filters import EntryFilter as _EntryFilter

        ctx = await store_enhancement_context(
            config, repository, text_embedding=filter_needs_build_keys(entry_filter)
        )
        # The entries the service lists ahead of this search are excluded last
        # and apart: which tier answers is decided as if they were still in.
        dim_clauses, dim_params = entry_filter.not_listing(None).to_sql("e", ctx)
        filter_clauses.extend(dim_clauses)
        filter_params.extend(dim_params)
        if entry_filter.unlisted is not None:
            excluded = _EntryFilter().not_listing(entry_filter.unlisted)
            excluded_clauses, excluded_params = excluded.to_sql("e", ctx)

    where_clauses.extend(filter_clauses)
    params.extend(filter_params)

    # Only a search that actually emitted a ``~*`` predicate asks for the
    # timeout envelope; without the keyword the repository runs exactly the
    # statement it runs today, outside any transaction.
    extra: dict[str, Any] = {}
    if tsquery_sql is not None:
        extra["tsquery_sql"] = tsquery_sql
        extra["tsquery_params"] = tsquery_params
    if parsed.pattern_spans:
        extra["pattern_timeout_seconds"] = settings.pattern_timeout_seconds

    probe_text = search_text or " ".join(phrases)
    paging = offset is not None
    if paging:
        extra["offset"] = offset
        extra["count"] = True
    page_kwargs: dict[str, Any] = {"offset": offset, "count": True} if paging else {}

    try:
        results = await repository.keyword_search(
            where_clauses=[*where_clauses, *excluded_clauses],
            params=[*params, *excluded_params],
            search_text=probe_text,
            max_results=max_results,
            include_highlights=include_highlights,
            v2=v2,
            **extra,
        )
        # A tier whose every match is excluded has still answered.
        answered = _matched(results) or (
            bool(excluded_clauses)
            and bool(
                await repository.keyword_search(
                    where_clauses=where_clauses,
                    params=params,
                    search_text=probe_text,
                    max_results=1,
                    include_highlights=False,
                    v2=v2,
                    **{k: v for k, v in extra.items() if k not in page_kwargs},
                )
            )
        )
    except PatternError as e:
        raise _name_pattern(e, parsed.pattern_spans) from e
    tier = "strict"

    if results:
        if tsquery_sql is None and (search_text.strip() or phrases):
            caption_tsquery: tuple[str | None, list[Any]] = (
                build_tsquery(search_text, phrases),
                [search_text, *phrases] if search_text.strip() else list(phrases),
            )
        else:
            caption_tsquery = (tsquery_sql, list(tsquery_params or []))
        await _attach_caption_matches(
            results,
            repository,
            config,
            tsquery_sql=caption_tsquery[0],
            tsquery_params=caption_tsquery[1],
            pattern_bodies=[span.body for span in parsed.pattern_spans],
        )

    # Partial step: no entry holds every plain word. Operator queries already
    # say how their words combine, and a literal pattern is never relaxed.
    if (
        not answered
        and search_text.strip()
        and not parsed.pattern_spans
        and not has_boolean_operators(search_text)
    ):
        applied = query_expansion if expansion_applied else None
        terms = coverage_terms(search_text, applied)
        if len(terms) >= 2:
            partial_clauses = list(filter_clauses)
            partial_params = list(filter_params)
            phrase_tsquery = _phrase_tsquery(parsed, applied)
            if phrase_tsquery is not None:
                partial_clauses.insert(
                    0, f"{keyword_fts_expression(config, v2=v2)} @@ ({phrase_tsquery[0]})"
                )
                partial_params[:0] = phrase_tsquery[1]
            results = await repository.keyword_partial_search(
                where_clauses=[*partial_clauses, *excluded_clauses],
                params=[*partial_params, *excluded_params],
                terms=terms,
                min_fraction=MIN_TERM_COVERAGE,
                max_results=max_results,
                include_highlights=include_highlights,
                v2=v2,
                **page_kwargs,
            )
            answered = _matched(results) or (
                bool(excluded_clauses)
                and bool(
                    await repository.keyword_partial_search(
                        where_clauses=partial_clauses,
                        params=partial_params,
                        terms=terms,
                        min_fraction=MIN_TERM_COVERAGE,
                        max_results=1,
                        include_highlights=False,
                        v2=v2,
                    )
                )
            )
            if answered:
                tier = "partial"
            if _matched(results):
                diagnostics.append(_partial_diagnostic(results))
                await _attach_caption_matches(
                    results,
                    repository,
                    config,
                    terms=terms,
                    min_fraction=MIN_TERM_COVERAGE,
                )

    # Fuzzy fallback probes the text the operator typed first, so expansion can
    # only ever add hits, never remove one. A pattern search never falls back: a
    # literal pattern that matched nothing means nothing matched, not that the
    # spelling was close.
    if not answered and fuzzy_fallback and probe_text.strip() and not parsed.pattern_spans:
        # The legacy author/source_system kwargs stay unapplied here, as they
        # always were; only the dimension filter narrows the fuzzy tier.
        fuzzy_extra: dict[str, Any] = dict(page_kwargs)
        if entry_filter is not None:
            fuzzy_extra["entry_filter"] = entry_filter
        results = await repository.fuzzy_search(
            search_text=probe_text,
            threshold=settings.fuzzy_threshold,
            max_results=max_results,
            start_date=start_date,
            end_date=end_date,
            v2=v2,
            **fuzzy_extra,
        )
        if not _matched(results) and expansion_applied and query_expansion is not None:
            results = await repository.fuzzy_search(
                search_text=query_expansion.flattened_text,
                threshold=settings.fuzzy_threshold,
                max_results=max_results,
                start_date=start_date,
                end_date=end_date,
                v2=v2,
                **fuzzy_extra,
            )
        if _matched(results):
            tier = "fuzzy"

    logger.info(f"keyword_search: returning {len(results)} results")
    if via_service:
        total, total_exact, has_more = _page_totals(
            results, offset or 0, max_results, exact_tier=tier == "strict"
        )
        return ModuleOutput(
            entries=list(results),
            diagnostics=tuple(diagnostics),
            expansion=expansion_applied,
            total=total,
            total_exact=total_exact,
            has_more=has_more,
            tier=tier,
            filter_applied=filtering,
        )
    return results


def _counted_total(rows: Any) -> int | None:
    """The capped unpaged count a repository search attached to `rows`, if any."""
    total = getattr(rows, "total", None)
    return total if isinstance(total, int) and not isinstance(total, bool) else None


def _matched(rows: Any) -> bool:
    """Whether a tier matched anything: its unpaged count when counted, else its rows."""
    total = _counted_total(rows)
    return bool(rows) if total is None else total > 0


def _page_totals(
    rows: Any, offset: int, page_size: int, *, exact_tier: bool
) -> tuple[int | None, bool, bool | None]:
    """``(total, total_exact, has_more)`` for one page of a tier (C-MODOUT).

    Without a count the page says nothing about the total, and the service
    derives the fallback itself.
    """
    total = _counted_total(rows)
    if total is None:
        return None, False, None
    exact = exact_tier and bool(getattr(rows, "total_exact", False))
    end = offset + len(rows)
    has_more = end < total or (total >= SEARCH_COUNT_CAP and len(rows) >= page_size)
    return total, exact, has_more


class KeywordSearchInput(BaseModel):
    """Input schema for keyword search tool."""

    query: str = Field(
        description=(
            "Search terms. Plain words must all appear; only when no entry has them "
            "all are entries holding most of them returned, ranked, with "
            "matched_terms/missing_terms. Quoted phrases are always required; OR "
            "widens, AND/NOT narrow. Put dates and authors in start_date/end_date/"
            "author, never in the query text."
        )
    )
    max_results: int = Field(
        default=10,
        ge=1,
        le=50,
        description="Maximum results to return",
    )
    start_date: TimeBoundText = Field(default=None, description=START_BOUND_DESCRIPTION)
    end_date: TimeBoundText = Field(default=None, description=END_BOUND_DESCRIPTION)
    expand_query: bool | None = Field(
        default=None,
        description=(
            "Apply the facility vocabulary expansion (shorthand/acronyms). "
            "None = the configured default (capabilities().vocabulary.expand_by_default)"
        ),
    )


def format_keyword_result(
    entry: EnhancedLogbookEntry,
    score: float,
    highlights: list[str],
) -> dict[str, Any]:
    """Format a keyword search result for agent consumption.

    Args:
        entry: EnhancedLogbookEntry
        score: Relevance score
        highlights: Highlighted snippets

    Returns:
        Formatted dict for agent
    """
    from osprey.services.ariel_search.models import _format_entry_base

    return {**_format_entry_base(entry), "score": score, "highlights": highlights}


def get_parameter_descriptors() -> list[ParameterDescriptor]:
    """Return tunable parameter descriptors for the capabilities API."""
    return [
        ParameterDescriptor(
            name="include_highlights",
            label="Include Highlights",
            description="Include highlighted snippets in search results",
            param_type="bool",
            default=True,
            section="Options",
        ),
        ParameterDescriptor(
            name="fuzzy_fallback",
            label="Fuzzy Fallback",
            description="Fall back to fuzzy matching when no exact matches are found",
            param_type="bool",
            default=True,
            section="Options",
        ),
    ]


def get_tool_descriptor() -> SearchToolDescriptor:
    """Return the descriptor for auto-discovery by the agent executor."""
    return SearchToolDescriptor(
        name="keyword_search",
        description=(
            "Fast text-based lookup using full-text search. "
            "Use for specific terms, equipment names, PV names, or phrases. "
            "Plain words must all appear, with a ranked partial fallback only when "
            "no entry has them all; quoted phrases are always required; OR widens, "
            "AND/NOT narrow. "
            "Dates and authors go in the date and author filters, not the query."
        ),
        search_mode="keyword",
        args_schema=KeywordSearchInput,
        execute=keyword_search,
        format_result=format_keyword_result,
        accepts_expansion=True,
        query_parser=parse_keyword_query,
        accepts_entry_filter=True,
        accepts_offset=True,
    )
