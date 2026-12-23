"""ARIEL Search Service.

This module provides the main ARIELSearchService class that orchestrates
search execution. A request names a search module (``"keyword"``,
``"semantic"``, ...); the service resolves that name against the registered
ARIEL search modules and invokes the module's own ``execute``. Adding a
search module therefore needs no change here.

Higher-level reasoning is handled by the Osprey agent layer.

"""

from __future__ import annotations

import asyncio
import contextlib
import copy
import dataclasses
import tempfile
from collections.abc import Awaitable, Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from osprey.services.ariel_search.exceptions import (
    ARIELException,
    AttachmentPublishError,
    ConfigurationError,
    IngestionError,
    PatternError,
    SearchConfigurationError,
    SearchExecutionError,
    SearchTimeoutError,
    VocabularyError,
)
from osprey.services.ariel_search.models import (
    ARIELSearchRequest,
    ARIELSearchResult,
    ARIELStatusResult,
    AttachmentInfo,
    DiagnosticLevel,
    EmbeddingTableInfo,
    EnhancedLogbookEntry,
    EntryAttachment,
    FacilityEntryCreateRequest,
    FacilityEntryCreateResult,
    SearchDiagnostic,
    SyncStatus,
    with_sync_status,
)
from osprey.services.ariel_search.search._offload import SearchCallPool
from osprey_connectors.logger import get_logger

if TYPE_CHECKING:
    from collections.abc import Mapping

    from psycopg_pool import AsyncConnectionPool

    from osprey.models.providers.base import BaseProvider
    from osprey.services.ariel_search.config import ARIELConfig
    from osprey.services.ariel_search.database.repository import ARIELRepository
    from osprey.services.ariel_search.filters import EntryFilter
    from osprey.services.ariel_search.ingestion.base import FacilityAdapter
    from osprey.services.ariel_search.search.base import (
        ExpansionGroup,
        ParsedKeywordQuery,
        QueryExpansion,
        SearchToolDescriptor,
    )

logger = get_logger("ariel")

#: Advanced parameter a caller sets to force or suppress vocabulary expansion.
#: The service resolves it and strips it from the kwargs a module receives --
#: modules never see it (FR4).
EXPAND_QUERY_PARAM = "expand_query"

#: Advanced parameter a caller sets to ask for, or decline, picture search. The
#: service resolves it against ``image_embedding.enabled`` and strips it from
#: the kwargs a module receives; a module that opted in through
#: ``SearchToolDescriptor.accepts_include_images`` gets the resolved bool as
#: ``include_images=`` instead.
INCLUDE_IMAGES_PARAM = "include_images"

#: The config key that switches picture search on, named in the diagnostic a
#: caller sees when it asks for pictures the deployment cannot search.
_PICTURE_SEARCH_KEY = "ariel.enhancement_modules.image_embedding.enabled"

#: Advanced parameters that are the service's own controls, never a module's.
_SERVICE_PARAMS = frozenset({EXPAND_QUERY_PARAM, INCLUDE_IMAGES_PARAM})

#: Cap on ``max_results`` for a module that does not page itself (C-MODOUT):
#: it is asked for ``offset + page_size * 2`` results, at most this many.
_MAX_UNPAGED_FETCH = 200

#: Most matched entries a query facet counts over (C-FACETS).
FACET_COUNT_CAP = 1000

#: The hybrid mode's matched set is its fused candidates, at most this many
#: (``qmd.MAX_FETCH_LIMIT``); its facets are never exact.
HYBRID_FACET_CAP = 200

_HYBRID_MODE = "hybrid"


@dataclasses.dataclass(frozen=True)
class MatchedIds:
    """The entry set a query matches, as query facets count it (C-FACETS).

    Attributes:
        ids: The matched entry ids, in the mode's order, at most the cap.
        exact: Whether counting over ``ids`` reproduces the list's lengths:
            false for hybrid, at the cap, for a keyword partial or fuzzy tier,
            and when the tier differs from the list's.
        tier: The keyword tier the matched set came from, else None.
        list_tier: The keyword tier the list uses under the full filter, else
            None.
    """

    ids: tuple[str, ...]
    exact: bool
    tier: str | None = None
    list_tier: str | None = None


@dataclasses.dataclass(frozen=True)
class _ListedChannel:
    """A query that names a channel some screen record lists (Contract 4).

    Attributes:
        entry_filter: The request's filters, narrowed to the entries that list
            the channel.
        total: How many entries that is; at least one.
    """

    entry_filter: EntryFilter
    total: int


def _page_totals(
    total: int | None,
    total_exact: bool,
    has_more: bool | None,
    *,
    offset: int,
    page_len: int,
    page_size: int,
) -> tuple[int, bool, bool]:
    """Complete a page's ``(total, total_exact, has_more)`` (C-MODOUT).

    A module that counted keeps its total; ``has_more`` then follows from it
    when the module left it unset. A module without counting support gets
    ``total = offset + len(page)``, plus one when another page may follow
    (the surplus row, or a full page when nothing else says), never exact.
    """
    if total is not None:
        if has_more is None:
            has_more = offset + page_len < total
        return total, total_exact, has_more
    if has_more is None:
        has_more = page_len >= page_size
    return offset + page_len + (1 if has_more else 0), False, has_more


def _expansion_dicts(groups: tuple[ExpansionGroup, ...]) -> tuple[dict[str, Any], ...]:
    """Serialize expansion groups into the ``expanded_terms`` wire shape."""
    return tuple(group.to_dict() for group in groups)


def _merge_diagnostics(
    *sources: tuple[SearchDiagnostic, ...],
) -> tuple[SearchDiagnostic, ...]:
    """Concatenate diagnostic tuples in order, dropping exact duplicates.

    A module that re-emits a diagnostic the service already collected (a
    keyword module echoing its parse-time truncation warning, say) must not
    make the caller see it twice.

    Args:
        *sources: Diagnostic tuples, most-upstream first.

    Returns:
        The concatenation with later exact duplicates removed.
    """
    merged: list[SearchDiagnostic] = []
    seen: set[tuple[Any, str, str, str | None]] = set()
    for source in sources:
        for diagnostic in source:
            key = (
                diagnostic.level,
                diagnostic.source,
                diagnostic.message,
                diagnostic.category,
            )
            if key in seen:
                continue
            seen.add(key)
            merged.append(diagnostic)
    return tuple(merged)


class ARIELSearchService:
    """Main service class for ARIEL search functionality.

    Routes a request's mode name to the matching registered search module and
    calls that module's ``execute``. The registry is the only source of
    routable modes, so the service, the capabilities API, and the agent tools
    always agree on which modes exist.

    Higher-level reasoning is handled by the Osprey agent layer.

    Usage:
        config = ARIELConfig.from_dict(config_dict)
        async with create_ariel_service(config) as service:
            result = await service.search("What happened yesterday?")
    """

    def __init__(
        self,
        config: ARIELConfig,
        pool: AsyncConnectionPool,
        repository: ARIELRepository,
        readonly_pool: AsyncConnectionPool | None = None,
        readonly_pool_error: str | None = None,
    ) -> None:
        """Initialize the service.

        Args:
            config: ARIEL configuration
            pool: Database connection pool
            repository: Database repository
            readonly_pool: The same store reached as its SELECT-only login, for
                the agent's raw-SQL path, which never shares ``pool``. ``None``
                for a build that does not host the raw-SQL tool, a deployment
                with no read-only login, or a login the store refused; the
                raw-SQL path then answers no query.
            readonly_pool_error: Why the read-only login could not be opened,
                as ``"<exception type>: <message>"``, when it resolved and the
                store refused it; ``None`` otherwise.
        """
        self.config = config
        self.pool = pool
        self.readonly_pool = readonly_pool
        self.readonly_pool_error = readonly_pool_error
        self.repository = repository
        # Search-time provider calls (query embedding, reachability) run here,
        # never on the event loop or its default executor. Threads start on
        # the first call; aclose() closes the pool.
        self.search_calls = SearchCallPool()
        self._closed = False
        self._embedder: BaseProvider | None = None
        self._search_model_table_verified = False

    def _get_embedder(self) -> BaseProvider:
        """Return the provider adapter that embeds semantic-search queries.

        The class is resolved once, from the provider
        :func:`~osprey.services.ariel_search.search.semantic.semantic_provider`
        names, so a query is embedded by the provider that built the table it
        searches. Class resolution only: no network I/O, so a down server never
        stalls the caller (the query path finds a reachable one off the event
        loop). A preset ``_embedder`` is used as it is.

        Returns:
            The embedding provider adapter instance.

        Raises:
            ModuleConfigError: If the named provider is unknown or serves no
                embeddings; the message names the config key it came from. A
                ``ValueError``.
        """
        if self._embedder is None:
            from osprey.services.ariel_search.search.semantic import semantic_provider_class

            self._embedder = semantic_provider_class(self.config)()
        return self._embedder

    def resolve_search_providers(self) -> None:
        """Import the provider classes this service's searches will ask for.

        A long-running server calls this at startup, before it serves a
        request, once its registry is initialized. The first lookup of a
        provider in a process imports its adapter module (and LiteLLM behind
        it), which takes seconds of CPU. A search makes that lookup on the
        event loop, so on a running server it would hold up the timers of every
        other request on that loop. After this call the lookups are cache hits.

        Which lanes ask is read from the descriptors of the registered search
        modules the configuration enables, the facts :meth:`_run_module`
        dispatches on, so a deployment's own mode counts as a built-in does:

        * the semantic embedder, through :func:`semantic_provider_class`, when
          an enabled mode's descriptor sets ``needs_embedder`` (the mode is
          handed :meth:`_get_embedder`), or when ``config.get_search_model()``
          names a model (the condition on which the hybrid ``rrf`` strategy
          resolves the same class);
        * the picture lane's provider, through
          :meth:`ImageLaneSettings.from_ariel_config`, when an enabled mode
          gets the picture lane by default (:meth:`_resolve_include_images`).

        Nothing raises. A provider that does not resolve here is resolved
        again by the first search that needs it, which reports the failure
        exactly as it would without this call: the provider registry caches no
        failed lookup.
        """
        try:
            descriptors = self._registered_descriptors()
        except Exception:
            return
        enabled = [
            descriptor
            for name, descriptor in descriptors.items()
            if self.config.is_search_module_enabled(name)
        ]
        if any(d.needs_embedder for d in enabled) or self.config.get_search_model():
            from osprey.services.ariel_search.search.semantic import semantic_provider_class

            with contextlib.suppress(Exception):
                semantic_provider_class(self.config)
        if any(self._resolve_include_images({}, d)[0] for d in enabled):
            from osprey.services.ariel_search.search.image_lane import ImageLaneSettings

            with contextlib.suppress(Exception):
                ImageLaneSettings.from_ariel_config(self.config)

    @staticmethod
    def _diagnostic_result(
        *,
        reasoning: str,
        level: DiagnosticLevel,
        source: str,
        category: str,
        message: str | None = None,
        modes: tuple[str, ...] = (),
        expanded_terms: tuple[dict[str, Any], ...] = (),
    ) -> ARIELSearchResult:
        """Build an empty result carrying a single diagnostic.

        Shared shape for the non-result outcomes -- error, timeout, and
        graceful degradation -- which all return no entries, one diagnostic,
        and a human-readable ``reasoning``. ``message`` defaults to
        ``reasoning`` when the diagnostic text matches the caller-facing text.

        ``expanded_terms`` carries the expansion the *failed* statement
        contained, so a timeout or a pattern error still tells the caller what
        was searched for.
        """
        return ARIELSearchResult(
            entries=(),
            answer=None,
            sources=(),
            search_modes_used=modes,
            reasoning=reasoning,
            diagnostics=(
                SearchDiagnostic(
                    level=level,
                    source=source,
                    message=reasoning if message is None else message,
                    category=category,
                ),
            ),
            expanded_terms=expanded_terms,
        )

    @staticmethod
    def _error_result(
        mode: str,
        source: str,
        error: Exception,
        *,
        category: str = "search",
        expanded_terms: tuple[dict[str, Any], ...] = (),
    ) -> ARIELSearchResult:
        """Build the ERROR diagnostic for a module that failed.

        ``category`` defaults to the ordinary case -- the search itself broke.
        A caller that knows better says so: a module refusing its own malformed
        ``settings`` block passes ``"configuration"``, which is what lets an
        agent-side surface answer with the offending config key instead of
        advice about a sidecar that is not the problem.
        """
        return ARIELSearchService._diagnostic_result(
            reasoning=f"{mode.capitalize()} search failed: {error}",
            level=DiagnosticLevel.ERROR,
            source=source,
            category=category,
            modes=(mode,),
            expanded_terms=expanded_terms,
        )

    async def verify_search_model_table(self) -> None:
        """Refuse a configuration the host contradicts.

        Semantic search enabled for a model whose embedding table this database
        does not have is refused. Called by the search path on every search and
        by every build that serves searches where it opens the service, so the
        refusal is reported early where a surface can; a pass is remembered, a
        failure is probed again, so a server heals as soon as the operator has
        run the fix. The builds that create the table never call it. With
        semantic search disabled it asks the database nothing.

        Raises:
            ConfigurationError: The embedding table is missing; its remedy
                names the fix.
            DatabaseQueryError: The database could not be asked.
        """
        if self._search_model_table_verified:
            return
        model = self.config.get_search_model()
        if not model:
            return
        await self.repository.validate_search_model_table(model)
        self._search_model_table_verified = True

    async def search(
        self,
        query: str,
        *,
        max_results: int | None = None,
        time_range: tuple[Any, Any] | None = None,
        mode: str | None = None,
        advanced_params: dict[str, Any] | None = None,
        entry_filter: EntryFilter | None = None,
        offset: int = 0,
    ) -> ARIELSearchResult:
        """Execute a search.

        This is the main entry point for searching the logbook.
        Routes to the appropriate execution mode.

        Args:
            query: Natural language query
            max_results: Maximum results (default: ``ARIELSearchRequest``'s)
            time_range: Optional (start, end) datetime tuple
            mode: Optional search module name. Omitted, the deployment's
                ``ariel.default_search_mode`` decides.
            advanced_params: Mode-specific advanced parameters from the frontend
            entry_filter: Dimension filter (C-FILTER) every result must match,
                or None for none
            offset: How many results to skip before this page (C-MODOUT)

        Returns:
            ARIELSearchResult with entries, answer, and sources
        """
        # Build the search request
        request = ARIELSearchRequest(
            query=query,
            max_results=(
                max_results if max_results is not None else ARIELSearchRequest.max_results
            ),
            time_range=time_range,
            modes=[mode] if mode else [self.config.resolve_default_search_mode()],
            advanced_params=advanced_params or {},
            entry_filter=entry_filter,
            offset=offset,
        )

        return await self.ainvoke(request)

    async def matched_ids(
        self,
        query: str,
        mode: str | None,
        time: tuple[Any, Any] | None,
        advanced_params: Mapping[str, Any] | None,
        cap: int = FACET_COUNT_CAP,
        *,
        list_filter: EntryFilter | None = None,
    ) -> MatchedIds:
        """The entries ``query`` matches in ``mode``, for query facets (C-FACETS).

        Runs the same path as :meth:`search` -- query parsing, vocabulary
        expansion and :meth:`_run_module` with the same ``advanced_params`` --
        once with no dimension filter (``time`` only), rerank off and
        ``include_highlights=False`` for a module whose ``execute`` takes those
        keywords. ``cap`` bypasses ``ARIELSearchRequest``'s 100-result clamp;
        hybrid is capped at :data:`HYBRID_FACET_CAP` and always inexact.

        For a keyword mode, a second one-result run under ``list_filter``
        reports the tier the list itself uses (the C-MODOUT count probe).

        Args:
            query: The search text; must not be blank.
            mode: Search module name, or None for the deployment default.
            time: ``(start, end)`` of the window, either bound None, or None.
            advanced_params: The knobs the list search sends.
            cap: Most ids to collect.
            list_filter: The list's full filter, for the list-tier probe.

        Returns:
            The matched set and whether counting over it is exact.

        Raises:
            ConfigurationError: For an unknown or disabled mode.
            SearchTimeoutError: When the module's statement timed out.
            PatternError: When PostgreSQL refused a pattern of the query.
        """
        from osprey.services.ariel_search.filters import TIME_KEY

        mode = mode or self.config.resolve_default_search_mode()
        hybrid = mode.strip().lower() == _HYBRID_MODE
        if hybrid:
            cap = min(cap, HYBRID_FACET_CAP)
        params = self._counting_params(mode.strip().lower(), advanced_params or {})
        window = time if time is not None and any(b is not None for b in time) else None

        async def run(
            entry_filter: EntryFilter | None, size: int
        ) -> tuple[ARIELSearchResult, str | None]:
            request = ARIELSearchRequest(
                query=query,
                time_range=None if entry_filter is not None else window,
                modes=[mode],
                advanced_params=params,
                entry_filter=entry_filter,
            )
            # The request clamps max_results to 100; the counting cap is ours.
            request.max_results = size
            prepared_mode, parsed, expansion, diagnostics, listed = await self._prepare_search(
                request
            )
            observed: dict[str, Any] = {}
            result = await self._run_search(
                prepared_mode,
                request,
                listed,
                parsed=parsed,
                expansion=expansion,
                extra_diagnostics=diagnostics,
                observe=observed,
            )
            return result, observed.get("tier")

        result, tier = await run(None, cap)
        ids = tuple(str(entry["entry_id"]) for entry in result.entries)
        failed = any(d.level == DiagnosticLevel.ERROR for d in result.diagnostics)
        exact = (
            not hybrid
            and not failed
            and result.total_exact
            and result.total is not None
            and result.total <= len(ids)
            and tier in (None, "strict")
        )
        list_tier: str | None = None
        if tier is not None:
            # The time window alone is the matched run's own; only a dimension
            # selection can move the list to another tier.
            if list_filter is not None and not list_filter.without(TIME_KEY).is_empty():
                _probe, list_tier = await run(list_filter, 1)
            else:
                list_tier = tier
            if list_tier != tier:
                exact = False
        return MatchedIds(ids=ids, exact=exact, tier=tier, list_tier=list_tier)

    async def facets(
        self,
        query: str | None,
        mode: str | None,
        entry_filter: EntryFilter | None,
        advanced_params: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Facet counts and the day histogram for one list (C-FACETS).

        With a blank query the counts are SQL over the filter. With a query
        they are over the mode's matched set (:meth:`matched_ids`, capped at
        :data:`FACET_COUNT_CAP`), still under the filter, so a value's count is
        the length of the list that value selects whenever ``exact`` is true.
        Each dimension is counted under the filter minus its own selection and
        the histogram under the filter minus ``time``, bucketed by facility day.

        Args:
            query: The search text, or blank/None to browse.
            mode: Search module name, or None for the deployment default.
            entry_filter: The list's filter, or None.
            advanced_params: The knobs the list search sends.

        Returns:
            ``{"dimensions": [{name, label, kind, values: [{value, count}]}],
            "histogram": [{day, count}], "exact": bool, "tier": str|None}``.

        Raises:
            ConfigurationError: For an unknown or disabled mode.
            DatabaseQueryError: If a count fails.
        """
        from osprey.services.ariel_search.enhancement.status import store_enhancement_context
        from osprey.services.ariel_search.filters import EntryFilter, filter_dimensions
        from osprey_connectors import config as connectors_config

        dims = filter_dimensions(self.config)
        flt = entry_filter if entry_filter is not None else EntryFilter.parse(None, dims)
        ctx = await store_enhancement_context(self.config, self.repository)

        id_scope: tuple[str, ...] | None = None
        exact = True
        tier: str | None = None
        if query is not None and query.strip():
            matched = await self.matched_ids(
                query,
                mode,
                (flt.start, flt.end),
                advanced_params,
                FACET_COUNT_CAP,
                list_filter=flt,
            )
            id_scope, exact, tier = matched.ids, matched.exact, matched.tier

        counts = await self.repository.facet_counts(flt, dims, id_scope=id_scope, ctx=ctx)
        histogram = await self.repository.day_histogram(
            flt, connectors_config.get_facility_timezone(), id_scope=id_scope, ctx=ctx
        )
        return {
            "dimensions": [
                {
                    "name": dim.name,
                    "label": dim.label,
                    "kind": dim.kind,
                    "values": counts.get(dim.name, []),
                }
                for dim in dims
            ],
            "histogram": histogram,
            "exact": exact,
            "tier": tier,
        }

    async def ainvoke(
        self,
        request: ARIELSearchRequest,
    ) -> ARIELSearchResult:
        """Invoke ARIEL with a search request.

        Resolves the requested mode against the registered search modules and
        runs that module.

        Args:
            request: Search request with query and parameters

        Returns:
            ARIELSearchResult with entries, answer, and sources

        Raises:
            ConfigurationError: If the requested mode is not registered or is
                registered but disabled.
            VocabularyError: If the deployment configured a vocabulary that
                failed to load. Searching without the expansion the deployment
                asked for would silently change what a query means, so the
                search path is dead until the vocabulary is fixed or disabled.
        """
        expansion: QueryExpansion | None = None
        try:
            (
                mode,
                parsed,
                expansion,
                expansion_diagnostics,
                listed,
            ) = await self._prepare_search(request)

            return await self._run_search(
                mode,
                request,
                listed,
                parsed=parsed,
                expansion=expansion,
                extra_diagnostics=expansion_diagnostics,
            )

        except SearchTimeoutError as e:
            # Return graceful timeout result instead of propagating exception
            return self._diagnostic_result(
                reasoning=(
                    f"Search timed out before completion. "
                    f"{e.operation} timeout ({e.timeout_seconds}s) exceeded"
                ),
                level=DiagnosticLevel.ERROR,
                source="service.timeout",
                category="timeout",
                message=f"Search timed out: {e.operation} exceeded {e.timeout_seconds}s limit",
                expanded_terms=_expansion_dicts(expansion.groups) if expansion else (),
            )
        except PatternError as e:
            # A pattern the database refused to compile is a caller mistake in
            # one token, not a dead search path: report it the way the timeout
            # is reported, naming the pattern and carrying the expansion the
            # rejected statement contained, so the caller can fix the token
            # without losing what the rest of the query meant.
            mode = request.modes[0] if request.modes else self.config.resolve_default_search_mode()
            detail = f"invalid pattern {e.pattern!r}: {e}" if e.pattern else str(e)
            return self._diagnostic_result(
                reasoning=f"{mode.capitalize()} search failed: {detail}",
                level=DiagnosticLevel.ERROR,
                source=f"service.{mode}",
                category="pattern",
                message=detail,
                modes=(mode,),
                expanded_terms=_expansion_dicts(expansion.groups) if expansion else (),
            )
        except ARIELException:
            raise
        except Exception as e:
            logger.exception(f"Search failed: {e}")
            mode = request.modes[0] if request.modes else self.config.resolve_default_search_mode()
            raise SearchExecutionError(
                f"Search execution failed: {e}",
                search_mode=mode,
                query=request.query,
            ) from e

    async def _prepare_search(
        self, request: ARIELSearchRequest
    ) -> tuple[
        str,
        ParsedKeywordQuery | None,
        QueryExpansion | None,
        tuple[SearchDiagnostic, ...],
        _ListedChannel | None,
    ]:
        """The steps every search takes before its module runs.

        Refuses a broken vocabulary, verifies the search model table, then
        parses the query with the mode's parser and resolves its vocabulary
        expansion. Parsing and expansion are resolved once, here, and handed
        down: exactly one parse per search, and the caller's timeout handler can
        still report what the failed statement contained. A request names a
        single mode, so no cross-mode merge of ``expanded_terms`` arises; were
        several ever merged, the rule is concatenation in mode order
        deduplicated by ``original``.

        Whether the query is a channel name that screen records list is decided
        here too, before the mode matters, so every mode treats it alike.

        Returns:
            ``(mode, parsed, expansion, expansion_diagnostics, listed)``;
            ``listed`` is None unless an entry within the request's filters
            lists the query as a channel.

        Raises:
            VocabularyError: If the configured vocabulary failed to load.
        """
        if self.config.vocabulary.enabled and self.config.vocabulary_errors:
            raise VocabularyError(self.config.vocabulary_errors)

        await self.verify_search_model_table()

        mode = request.modes[0] if request.modes else self.config.resolve_default_search_mode()
        descriptor = self._registered_descriptors().get(mode)
        parsed: ParsedKeywordQuery | None = None
        if descriptor is not None and descriptor.query_parser is not None:
            parsed = descriptor.query_parser(request.query)

        expansion, expansion_diagnostics = self._resolve_expansion(request, mode, parsed)
        return mode, parsed, expansion, expansion_diagnostics, await self._listed_channel(request)

    async def _listed_channel(self, request: ARIELSearchRequest) -> _ListedChannel | None:
        """The entries whose screen records list the query as a channel, or None.

        The whole query, stripped, is the name; it is compared exactly and
        case-sensitively, so a partial name is an ordinary query.
        """
        from osprey.services.ariel_search.filters import EntryFilter

        # The modules match the legacy author as a substring, and so must this:
        # an entry that lists the channel is left out of the module's results.
        entry_filter = (request.entry_filter or EntryFilter()).listing(
            request.query.strip(), author_part=request.advanced_params.get("author")
        )
        start, end = request.time_range or (None, None)
        total = await self.repository.count_entries(
            start=start,
            end=end,
            source_system=request.advanced_params.get("source_system"),
            entry_filter=entry_filter,
        )
        return _ListedChannel(entry_filter, total) if total else None

    def _counting_params(self, mode: str, advanced_params: Mapping[str, Any]) -> dict[str, Any]:
        """``advanced_params`` for a run whose rows are not shown.

        Highlights and rerank are switched off for a module whose ``execute``
        takes those keywords.
        """
        import inspect

        params = dict(advanced_params)
        descriptor = self._registered_descriptors().get(mode)
        if descriptor is not None:
            accepted = inspect.signature(descriptor.execute).parameters
            params.update(
                {name: False for name in ("include_highlights", "rerank") if name in accepted}
            )
        return params

    async def _run_search(
        self,
        mode: str,
        request: ARIELSearchRequest,
        listed: _ListedChannel | None,
        **run: Any,
    ) -> ARIELSearchResult:
        """One page of a search: the entries listing the queried channel, then the mode's.

        Without ``listed`` this is :meth:`_run_module`. With it, the listing
        entries come first, newest first, and the mode's own results follow
        without them; the page is cut across both parts and the totals count
        both. The mode runs even when the first part fills the page, because
        its total is part of the answer.

        Args:
            mode: Search module name.
            request: Search request.
            listed: What :meth:`_prepare_search` found, or None.
            **run: Passed to :meth:`_run_module`.
        """
        if listed is None:
            return await self._run_module(mode, request, **run)
        from osprey.services.ariel_search.filters import EntryFilter

        size, offset = request.max_results, request.offset
        first: list[EnhancedLogbookEntry] = []
        if offset < listed.total:
            start, end = request.time_range or (None, None)
            first = await self.repository.search_by_time_range(
                start=start,
                end=end,
                limit=size,
                offset=offset,
                source_system=request.advanced_params.get("source_system"),
                entry_filter=listed.entry_filter,
            )
        room = size - len(first)

        # A shallow copy: building a new request would clamp the page size again.
        own_request = copy.copy(request)
        own_request.entry_filter = (request.entry_filter or EntryFilter()).not_listing(
            request.query.strip()
        )
        own_request.offset = max(0, offset - listed.total)
        if room > 0:
            own_request.max_results = room
        else:
            own_request.advanced_params = self._counting_params(mode, request.advanced_params)
        own = await self._run_module(mode, own_request, **run)

        rest = own.entries if room > 0 else ()
        entries = (*({**dict(entry), "_score": None} for entry in first), *rest)
        more_own = own.has_more if room > 0 else bool(own.entries)
        return dataclasses.replace(
            own,
            entries=entries,
            sources=tuple(entry["entry_id"] for entry in entries),
            reasoning=f"{mode.capitalize()} search: {len(entries)} results",
            total=listed.total + (own.total or 0),
            total_exact=own.total_exact,
            has_more=offset + len(first) < listed.total or bool(more_own),
        )

    @staticmethod
    def _registered_descriptors() -> dict[str, SearchToolDescriptor]:
        """Collect the tool descriptor of every registered search module.

        Uses the same registry listing as the capabilities API so the routable
        modes and the advertised modes can never drift apart. The listing is
        taken from an initialized registry, so which modes are routable does not
        depend on what else the process has already loaded.

        Returns:
            Mapping of module name to descriptor, in registry order. A module
            name is what a request's ``modes`` carries and what
            ``search_modules.<name>`` configures.
        """
        from osprey.registry import get_registry

        registry = get_registry()
        registry.initialize(silent=True)
        descriptors: dict[str, SearchToolDescriptor] = {}
        for name in registry.list_ariel_search_modules():
            module = registry.get_ariel_search_module(name)
            if module is None:
                continue
            descriptors[name] = module.get_tool_descriptor()
        return descriptors

    def _enabled_mode_names(self, descriptors: dict[str, SearchToolDescriptor]) -> str:
        """Render the modes a caller may actually ask for, for error messages."""
        enabled = [name for name in descriptors if self.config.is_search_module_enabled(name)]
        return ", ".join(enabled) if enabled else "(none enabled)"

    def _resolve_expansion(
        self,
        request: ARIELSearchRequest,
        mode: str,
        parsed: ParsedKeywordQuery | None = None,
    ) -> tuple[QueryExpansion | None, tuple[SearchDiagnostic, ...]]:
        """Resolve the vocabulary expansion for one mode of one request.

        The single source of truth for whether expansion applies (FR4). The
        caller's ``advanced_params`` is read, never mutated: a retried request
        keeps its explicit ``expand_query: false``.

        Resolution order -- a vocabulary must be usable, the caller (or
        ``expand_by_default``) must want expansion, and ``expand_modes`` must
        name this mode. Only then does the matching text decide:

        * with a parser declared, expansion matches over the parsed
          ``search_text`` plus quoted phrases, so ``author:``/``date:`` values
          and pattern bodies never trigger a concept;
        * without one, the whole query is matched -- that is what a semantic
          module embeds.

        A parsed query carrying an explicit boolean operator is searched
        unexpanded, with an INFO diagnostic the caller can see, because the
        ``websearch_to_tsquery`` syntax that handles it cannot group
        alternatives.

        Args:
            request: The search request. Its ``advanced_params`` is read-only.
            mode: The search module name being dispatched.
            parsed: The mode's parse of the query when its descriptor declared
                a parser, else None.

        Returns:
            ``(expansion, diagnostics)``. ``expansion`` is None whenever
            nothing was applied -- disabled, switched off, out of scope,
            boolean-operator query, or no concept matched. ``diagnostics``
            explains a skip the caller could not otherwise infer.
        """
        # Local import: the keyword module owns the boolean-operator rule, which
        # must agree with its own ``build_tsquery``, and importing it at module
        # scope would tie the service's import to one search module's.
        from osprey.services.ariel_search.search.keyword import (
            EXPANSION_SKIPPED_MESSAGE,
            has_boolean_operators,
        )
        from osprey.services.ariel_search.vocabulary import expand_query

        vocabulary = self.config.loaded_vocabulary
        if not self.config.vocabulary_active or vocabulary is None:
            return None, ()

        flag = request.advanced_params.get(EXPAND_QUERY_PARAM)
        wanted = self.config.vocabulary.expand_by_default if flag is None else bool(flag)
        if not wanted:
            return None, ()

        if mode not in self.config.resolve_expand_modes():
            return None, ()

        if parsed is not None:
            if has_boolean_operators(parsed.search_text):
                return None, (
                    SearchDiagnostic(
                        level=DiagnosticLevel.INFO,
                        source=f"service.{mode}",
                        message=EXPANSION_SKIPPED_MESSAGE,
                        category="expansion",
                    ),
                )
            text = " ".join([parsed.search_text, *parsed.phrases]).strip()
        else:
            text = request.query

        if not text.strip():
            return None, ()

        expansion = expand_query(
            text,
            vocabulary,
            canonical_to_acronym=self.config.vocabulary.canonical_to_acronym,
            canonical_to_shorthand=self.config.vocabulary.canonical_to_shorthand,
        )
        if not expansion.groups:
            return None, ()
        return expansion, ()

    def _resolve_include_images(
        self,
        advanced_params: Mapping[str, Any],
        descriptor: SearchToolDescriptor,
    ) -> tuple[bool | None, tuple[SearchDiagnostic, ...]]:
        """Resolve the caller's picture-search preference for one module.

        The single source of truth for whether the picture lane runs. Read
        only when the module opted in through ``accepts_include_images``; the
        caller's mapping is never mutated.

        * unset (or ``None``) -- on exactly when ``image_embedding`` is enabled;
        * explicit ``False`` -- off;
        * explicit ``True`` -- on when enabled; while disabled it is a no-op
          reported by an INFO diagnostic naming the key that enables it, so the
          caller learns why no picture matched rather than reading silence as
          "no picture matched".

        Args:
            advanced_params: The request's advanced parameters, read-only.
            descriptor: The descriptor of the module being dispatched.

        Returns:
            ``(effective, diagnostics)``. ``effective`` is None when the module
            did not opt in -- it then receives no ``include_images=`` at all --
            and otherwise the bool to pass.
        """
        if not descriptor.accepts_include_images:
            return None, ()

        enabled = self.config.is_enhancement_module_enabled("image_embedding")
        flag = advanced_params.get(INCLUDE_IMAGES_PARAM)
        if flag is None:
            return enabled, ()
        if not flag:
            return False, ()
        if enabled:
            return True, ()
        return False, (
            SearchDiagnostic(
                level=DiagnosticLevel.INFO,
                source=f"service.{descriptor.search_mode}",
                message=f"picture search is not enabled ({_PICTURE_SEARCH_KEY})",
                category="picture_search",
            ),
        )

    async def _run_module(
        self,
        mode: str,
        request: ARIELSearchRequest,
        *,
        parsed: ParsedKeywordQuery | None = None,
        expansion: QueryExpansion | None = None,
        extra_diagnostics: tuple[SearchDiagnostic, ...] = (),
        observe: dict[str, Any] | None = None,
    ) -> ARIELSearchResult:
        """Run the registered search module named by ``mode``.

        The module's descriptor decides its call shape: ``parsed=`` is passed
        only when the descriptor declared a ``query_parser``, and
        ``query_expansion=`` only when it set ``accepts_expansion`` *and* an
        expansion was actually resolved. A module that declares neither is
        called exactly as it is today. ``expand_query`` and
        ``include_images`` are stripped from the advanced parameters -- they
        are the service's to resolve, never a module's to read (FR4). A module
        that set ``accepts_include_images`` receives the resolved
        ``include_images=`` bool, and any diagnostic the resolution produced
        joins ``extra_diagnostics`` on the result.

        The request's ``entry_filter`` and ``offset`` follow C-MODOUT: a module
        that set ``accepts_entry_filter`` receives ``entry_filter=``, and one
        that set ``accepts_offset`` receives ``offset=`` with the page size as
        ``max_results``. A module that did not set ``accepts_offset`` is called
        with ``max_results = min(offset + page_size * 2, 200)`` and the page is
        sliced out here. Every module's results are post-filtered with
        ``EntryFilter.matches``, whatever its flags.

        Args:
            mode: Search module name, normalized to lowercase by the request.
            request: Search request
            parsed: The descriptor's parse of the query, when it declared a
                parser. Resolved by the caller so the query is parsed once.
            expansion: The resolved vocabulary expansion, or None when none
                applies.
            extra_diagnostics: Diagnostics the caller already collected (for
                example, why expansion was skipped), surfaced on the result.
            observe: When given, receives the module's ``tier`` (C-MODOUT),
                which ``ARIELSearchResult`` does not carry; facets read it.

        Returns:
            ARIELSearchResult with matching entries, or a diagnostic-only
            result when the module failed or is gracefully unavailable.

        Raises:
            ConfigurationError: If ``mode`` names no registered module, or
                names one that is disabled in configuration.
            SearchTimeoutError: Propagated from the module so the caller can
                report the timeout with the expansion the statement carried.
            PatternError: Propagated from the module so the caller can name the
                pattern PostgreSQL refused, rather than report an empty search.
        """
        from osprey.services.ariel_search.search.base import ModuleOutput

        descriptors = self._registered_descriptors()
        descriptor = descriptors.get(mode)

        if descriptor is None:
            raise ConfigurationError(
                f"Unknown search mode '{mode}'. "
                f"Available modes: {self._enabled_mode_names(descriptors)}",
                config_key="modes",
            )

        if not self.config.is_search_module_enabled(mode):
            if descriptor.needs_embedder:
                # A mode that needs embeddings and is switched off in
                # configuration answers with a non-error result steering the
                # caller to keyword search, so an agent that asks for it is
                # told what to use instead of receiving a tool error.
                return self._diagnostic_result(
                    reasoning=(
                        f"{mode.capitalize()} search is unavailable "
                        f"(embeddings not configured). Use keyword search instead."
                    ),
                    level=DiagnosticLevel.INFO,
                    source=f"service.{mode}",
                    category="search",
                )
            raise ConfigurationError(
                f"Search mode '{mode}' is not enabled. "
                f"Available modes: {self._enabled_mode_names(descriptors)}",
                config_key=f"search_modules.{mode}.enabled",
            )

        include_images, image_diagnostics = self._resolve_include_images(
            request.advanced_params, descriptor
        )
        extra_diagnostics = _merge_diagnostics(extra_diagnostics, image_diagnostics)

        start_date, end_date = request.time_range or (None, None)

        args: list[Any] = [request.query, self.repository, self.config]
        if descriptor.needs_embedder:
            args.append(self._get_embedder())

        # Advanced params come first so the request's own fields win on
        # collision. ``expand_query`` and ``include_images`` are the service's
        # own controls and are dropped from the copy -- the caller's dict
        # itself is untouched.
        page_size = request.max_results
        kwargs: dict[str, Any] = {
            **{k: v for k, v in request.advanced_params.items() if k not in _SERVICE_PARAMS},
            "max_results": (
                page_size
                if descriptor.accepts_offset
                else min(request.offset + page_size * 2, _MAX_UNPAGED_FETCH)
            ),
            "start_date": start_date,
            "end_date": end_date,
        }
        if descriptor.accepts_entry_filter:
            kwargs["entry_filter"] = request.entry_filter
        if descriptor.accepts_offset:
            kwargs["offset"] = request.offset
        if descriptor.query_parser is not None:
            kwargs["parsed"] = parsed
        if descriptor.accepts_expansion and expansion is not None:
            kwargs["query_expansion"] = expansion
        if include_images is not None:
            kwargs["include_images"] = include_images
        if descriptor.needs_search_calls:
            kwargs["search_calls"] = self.search_calls

        parse_diagnostics = parsed.diagnostics if parsed is not None else ()

        try:
            results = await descriptor.execute(*args, **kwargs)
        except (SearchTimeoutError, PatternError):
            # A cancelled or rejected statement is not "the module failed":
            # both must reach the caller as themselves, so a timeout can be
            # reported with the expansion it carried and a bad pattern can be
            # named. Swallowing them into a generic error result would show the
            # agent an empty search instead.
            raise
        except SearchConfigurationError as e:
            # The module refused its own settings block. Same empty-result
            # shape as any other module failure, but categorised so the caller
            # can tell "this deployment is misconfigured" from "search broke".
            logger.warning(f"{mode.capitalize()} search is misconfigured: {e}")
            return self._error_result(
                mode,
                f"service.{mode}",
                e,
                category="configuration",
                expanded_terms=_expansion_dicts(expansion.groups) if expansion else (),
            )
        except Exception as e:
            logger.warning(f"{mode.capitalize()} search failed: {e}")
            return self._error_result(
                mode,
                f"service.{mode}",
                e,
                expanded_terms=_expansion_dicts(expansion.groups) if expansion else (),
            )

        # A module returns either the bare list it always has, or a
        # ModuleOutput carrying diagnostics and the expansion it actually used.
        filter_applied = False
        total: int | None = None
        total_exact = False
        has_more: bool | None = None
        if isinstance(results, ModuleOutput):
            rows: Any = results.entries
            module_diagnostics = results.diagnostics
            applied = results.expansion
            filter_applied = results.filter_applied
            total, total_exact, has_more = results.total, results.total_exact, results.has_more
            if observe is not None:
                observe["tier"] = results.tier
        else:
            rows = results
            module_diagnostics = ()
            applied = ()

        # The post-filter always runs: a module that ignores the filter is
        # still confined to it, and one that applied it should drop nothing.
        entry_filter = request.entry_filter
        if entry_filter is not None and not entry_filter.is_empty():
            from osprey.services.ariel_search.enhancement.status import (
                filter_needs_build_keys,
                store_enhancement_context,
            )

            ctx = await store_enhancement_context(
                self.config,
                self.repository,
                entry_ids=[row[0]["entry_id"] for row in rows],
                text_embedding=filter_needs_build_keys(entry_filter),
            )
            kept = [row for row in rows if entry_filter.matches(row[0], ctx)]
            if filter_applied and len(kept) != len(rows):
                logger.warning(
                    f"{mode.capitalize()} search applied the entry filter but "
                    f"{len(rows) - len(kept)} result(s) failed it"
                )
            rows = kept
        if not descriptor.accepts_offset:
            # The widened fetch holds the surplus row that says a next page exists.
            has_more = len(rows) > request.offset + page_size
            rows = list(rows)[request.offset : request.offset + page_size]
            total = None
        total, total_exact, has_more = _page_totals(
            total,
            total_exact,
            has_more,
            offset=request.offset,
            page_len=len(rows),
            page_size=page_size,
        )

        entries: list[dict[str, Any]] = []
        sources: list[Any] = []
        for entry, score, *extra in rows:
            # Modules return (entry, score) or (entry, score, highlights).
            shaped = {**dict(entry), "_score": score}
            if extra:
                shaped["_highlights"] = extra[0]
            entries.append(shaped)
            sources.append(entry["entry_id"])

        return ARIELSearchResult(
            entries=tuple(entries),
            answer=None,
            sources=tuple(sources),
            search_modes_used=(mode,),
            reasoning=f"{mode.capitalize()} search: {len(entries)} results",
            diagnostics=_merge_diagnostics(
                parse_diagnostics, extra_diagnostics, module_diagnostics
            ),
            expanded_terms=_expansion_dicts(applied),
            total=total,
            total_exact=total_exact,
            has_more=has_more,
        )

    async def create_entry(
        self,
        request: FacilityEntryCreateRequest,
        *,
        local_metadata: dict[str, Any] | None = None,
        attachments: Sequence[EntryAttachment] = (),
    ) -> FacilityEntryCreateResult:
        """Create a logbook entry through the facility adapter.

        Flow:
        1. Get the configured adapter
        2. Write to facility logbook via adapter.create_entry(), with the
           entry's files when the adapter declares ``supports_attachments``
        3. Optimistic local upsert into ARIEL database
        4. For non-local adapters, attempt re-ingestion to sync
        5. Store the files in ARIEL, unless the read-back already carried the
           facility's own copies of them. The list file of the entry's screen
           records is always stored

        The optimistic local copy keeps ``local_metadata`` (declared values,
        ``session_metadata``, ``created_via``) so that provenance stays with the
        entry until re-ingestion; once the facility record is read back it
        replaces the local copy as the authority, with nothing merged back.

        Files published to the facility are stored in ARIEL marked
        ``published``, so the entry shows them at once; the first read-back that
        lists the facility's attachments replaces them and deletes ARIEL's
        copies. Files the adapter does not take are stored unmarked and stay.

        Screen records among the files are put into one list file first, which
        is also what the facility gets; ARIEL's copy of it is never marked. Their
        digests go into the metadata once that copy has its id.

        Args:
            request: Entry creation request
            local_metadata: Metadata of ARIEL's own copy of the entry, as
                resolved by :func:`~osprey.services.ariel_search.entry_fields.resolve_entry_write`.
                Copied, never mutated; ``sync_status`` is always set by this
                method. When omitted, the copy holds the request's ``logbook``,
                ``shift`` and ``tags``.
            attachments: The entry's files, already validated.

        Returns:
            FacilityEntryCreateResult with entry ID and sync status

        Raises:
            NotImplementedError: If the adapter doesn't support writes
            AttachmentValidationError: If the entry's screen records are too
                many or too large together; nothing is written
            AttachmentPublishError: If a publish carrying files failed; the
                entry may already exist in the facility logbook without them,
                and nothing is stored in ARIEL
        """
        from datetime import UTC, datetime, timedelta

        from osprey.services.ariel_search.attachments import (
            ScreenRecordsFile,
            collect_screen_records,
            with_screen_records,
        )
        from osprey.services.ariel_search.ingestion import get_adapter

        adapter = get_adapter(self.config)

        if not adapter.supports_write:
            raise NotImplementedError(
                f"{adapter.source_system_name} adapter does not support creating entries"
            )

        if attachments:
            attachments = await collect_screen_records(attachments)
        publish_files = bool(attachments) and adapter.supports_attachments
        if publish_files:
            facility_entry_id = await _create_with_files(adapter, request, attachments)
        else:
            facility_entry_id = await adapter.create_entry(request)

        now = datetime.now(UTC)
        source_system = adapter.source_system_name

        is_local = adapter.writes_local_only
        sync_status = SyncStatus.LOCAL_ONLY if is_local else SyncStatus.PENDING_SYNC

        # Optimistic local upsert; the service's sync_status is set last so no
        # caller-supplied value overrides it.
        if local_metadata is None:
            metadata: dict[str, Any] = {
                "logbook": request.logbook,
                "shift": request.shift,
                "tags": request.tags,
            }
        else:
            metadata = with_screen_records(copy.deepcopy(local_metadata))
        metadata["sync_status"] = sync_status.value
        raw_text = f"{request.subject}\n\n{request.details}" if request.details else request.subject
        entry: EnhancedLogbookEntry = {
            "entry_id": facility_entry_id,
            "source_system": source_system,
            "timestamp": now,
            "author": request.author or "",
            "raw_text": raw_text,
            "attachments": [],
            "metadata": metadata,
            "created_at": now,
            "updated_at": now,
        }

        await self.repository.upsert_entry(entry)

        # For non-local adapters, try to re-ingest the new entry to sync
        if not is_local:
            try:
                since = now - timedelta(minutes=5)
                async for fetched_entry in adapter.fetch_entries(since=since):
                    if fetched_entry["entry_id"] == facility_entry_id:
                        fetched_entry["metadata"] = with_sync_status(
                            fetched_entry.get("metadata"), SyncStatus.SYNCED
                        )
                        await self.repository.upsert_entry(fetched_entry)
                        sync_status = SyncStatus.SYNCED
                        entry = fetched_entry
                        break
            except Exception as e:
                logger.warning(
                    f"Re-ingestion after write failed for {facility_entry_id}: {e}. "
                    f"Entry will sync on next poll."
                )

        # The facility's own list, once read back, is the authority for the
        # files it took; ARIEL then keeps no copy of them but the screen records.
        facility_items = list(entry.get("attachments") or [])
        kept = (
            [file for file in attachments if isinstance(file, ScreenRecordsFile)]
            if publish_files and facility_items
            else attachments
        )
        if kept:
            items = await self._store_attachments(facility_entry_id, kept, published=publish_files)
            entry["attachments"] = [*facility_items, *items]
            entry["metadata"] = with_screen_records(entry.get("metadata"), kept, items)
            await self.repository.upsert_entry(entry)

        # Best-effort inline mirror write, so the entry is hybrid-searchable
        # within one sidecar poll instead of after the next batch enhancement
        # run. Never fails the create: the entry is already durable above.
        from osprey.services.ariel_search.enhancement.qmd_export import (
            mirror_entry_best_effort,
        )

        await asyncio.to_thread(mirror_entry_best_effort, self.config, entry)

        return FacilityEntryCreateResult(
            entry_id=facility_entry_id,
            source_system=source_system,
            sync_status=sync_status,
            message=f"Entry {facility_entry_id} created in {source_system}",
            attachment_count=len(attachments),
            attachments_published=publish_files,
        )

    async def _store_attachments(
        self,
        entry_id: str,
        attachments: Sequence[EntryAttachment],
        *,
        published: bool,
    ) -> list[AttachmentInfo]:
        """Store the entry's files in ARIEL and return their attachment items.

        Args:
            entry_id: The entry the files belong to.
            attachments: The files.
            published: Whether the facility logbook holds them too; the items
                are then marked so its read-back replaces them. The list file
                of the screen records is never marked: ARIEL keeps its copy.
        """
        from osprey.services.ariel_search.attachments import (
            ScreenRecordsFile,
            store_native_attachment,
        )

        items: list[AttachmentInfo] = []
        for attachment in attachments:
            item = await store_native_attachment(
                self.repository,
                entry_id,
                filename=attachment.filename,
                declared_mime=attachment.mime_type,
                data=attachment.data,
            )
            if published and not isinstance(attachment, ScreenRecordsFile):
                item["published"] = True
            items.append(item)
        return items

    async def _native_attachments(
        self, entry: EnhancedLogbookEntry, *, only: set[str] | None = None
    ) -> list[EntryAttachment]:
        """Read back the files ARIEL stores natively for an entry, in list order.

        Args:
            entry: The entry.
            only: Read the files with these attachment ids; None reads all.

        Raises:
            IngestionError: If a listed file has no stored copy, so the entry
                cannot be published with all of its files.
        """
        from osprey.services.ariel_search.attachments import attachment_id_for, is_native_item
        from osprey.services.ariel_search.exceptions import IngestionError

        files: list[EntryAttachment] = []
        for item in entry.get("attachments") or []:
            if not is_native_item(item):
                continue
            attachment_id = attachment_id_for(entry["entry_id"], item)
            if only is not None and attachment_id not in only:
                continue
            original = (
                await self.repository.get_attachment_original(attachment_id)
                if attachment_id
                else None
            )
            filename = item.get("filename") or (original or {}).get("filename") or "attachment"
            if not original:
                raise IngestionError(
                    f"Attachment {filename} of entry {entry['entry_id']} has no stored copy "
                    "to publish",
                    source_system="ARIEL",
                )
            files.append(
                EntryAttachment(
                    filename=filename,
                    mime_type=item.get("type") or original.get("mime_type"),
                    data=bytes(original["data"]),
                )
            )
        return files

    async def publish_entry(
        self,
        entry_id: str,
        *,
        logbook: str | None = None,
        fields: dict[str, Any] | None = None,
    ) -> FacilityEntryCreateResult:
        """Publish an existing ARIEL entry to the configured facility logbook.

        Writes through to the upstream source via create_entry(), which handles
        the adapter call, optimistic upsert, and re-ingestion. The ARIEL DB is
        a derived view — the upstream source is always the authority.

        The entry's stored declared values are merged with ``fields`` and the
        ``logbook`` argument as overrides (the argument wins), and the merged
        set is checked in full, live choices included. The adapter receives the
        declared values only; ARIEL's own keys are rebuilt, never copied. The
        local copy keeps the stored ``created_via`` and ``session_metadata``.
        A stored ``follows_up`` is checked before any facility write and carried
        into both the local and the adapter metadata.
        With no declared fields the request is the one built without them. An
        adapter that declares ``supports_attachments`` also receives the files
        ARIEL stores natively for the entry; with any other, only the list file
        of the entry's screen records is copied to the new entry, in ARIEL.

        Args:
            entry_id: ID of the existing ARIEL entry to publish
            logbook: Target logbook name (required by some facility APIs);
                overrides the stored value
            fields: Entry-field values overriding the stored ones; every key
                must be a declared field

        Returns:
            FacilityEntryCreateResult with the facility-assigned entry ID

        Raises:
            KeyError: If entry_id not found in ARIEL database
            NotImplementedError: If the adapter doesn't support writes
            EntryFieldError: If a merged value is missing, invalid or
                undeclared, naming the field; or naming ``follows_up`` when the
                stored parent is not an entry ARIEL holds
            EntryFieldOptionsUnavailable: If a live choice check cannot list
                the choices
            IngestionError: If a native file of the entry has no stored copy
                to publish; nothing is written
            AttachmentValidationError: If the entry's screen records are too
                many or too large together; nothing is written
        """
        from osprey.services.ariel_search.attachments import screen_record_file_ids
        from osprey.services.ariel_search.entry_fields import (
            check_follows_up,
            entry_field_descriptors,
            resolve_entry_write,
            validate_entry_fields,
        )
        from osprey.services.ariel_search.ingestion import get_adapter

        entry = await self.repository.get_entry(entry_id)
        if entry is None:
            raise KeyError(f"Entry {entry_id} not found")

        adapter = get_adapter(self.config)
        if not adapter.supports_write:
            raise NotImplementedError(
                f"{adapter.source_system_name} adapter does not support creating entries"
            )

        stored: dict[str, Any] = entry.get("metadata") or {}
        follows_up = await check_follows_up(stored, self.repository.get_entry, entry_id=entry_id)
        descriptors = entry_field_descriptors(self.config)
        names = {descriptor.name for descriptor in descriptors}

        merged = {
            name: copy.deepcopy(stored[name]) for name in names if stored.get(name) is not None
        }
        merged.update(fields or {})
        builtin_logbook = logbook
        if "logbook" in names and logbook is not None and logbook.strip():
            merged["logbook"] = logbook
            builtin_logbook = None

        declared = await validate_entry_fields(
            adapter, descriptors, merged, partial=False, check_live=True, strict=True
        )

        resolved = resolve_entry_write(
            descriptors,
            declared,
            logbook=builtin_logbook,
            shift=None,
            tags=stored.get("tags", []),
            created_via=stored.get("created_via") or None,
            session_metadata=stored.get("session_metadata"),
            follows_up=follows_up,
        )

        from osprey.services.ariel_search.subject import entry_subject

        subject = entry_subject(entry)
        details = entry["raw_text"]

        request = FacilityEntryCreateRequest(
            subject=subject,
            details=details,
            author=entry["author"],
            logbook=resolved.logbook,
            shift=resolved.shift,
            tags=stored.get("tags", []),
            metadata=resolved.adapter_metadata,
        )

        attachments = await self._native_attachments(
            entry, only=None if adapter.supports_attachments else screen_record_file_ids(stored)
        )

        return await self.create_entry(
            request, local_metadata=resolved.local_metadata, attachments=attachments
        )

    async def health_check(self) -> tuple[bool, str]:
        """Check service health.

        Returns:
            Tuple of (healthy, message)
        """
        db_healthy, db_msg = await self.repository.health_check()
        if not db_healthy:
            return (False, f"Database: {db_msg}")

        return (True, "ARIEL service healthy")

    async def get_status(self) -> ARIELStatusResult:
        """Get detailed ARIEL service status.

        Returns comprehensive service state including database connectivity,
        entry counts, embedding tables, and enabled modules.

        Returns:
            ARIELStatusResult with comprehensive service state.
        """
        errors: list[str] = []
        database_connected = False
        entry_count = None
        embedding_tables: list[EmbeddingTableInfo] = []
        last_ingestion = None
        enhancement_coverage: dict[str, dict[str, Any]] = {}

        masked_uri = self._mask_database_uri(self.config.database.uri)

        try:
            async with self.pool.connection() as conn, conn.cursor() as cur:
                await cur.execute("SELECT 1")
                database_connected = True

                await cur.execute("SELECT COUNT(*) FROM enhanced_entries")
                row = await cur.fetchone()
                entry_count = row[0] if row else 0

                embedding_tables = await self.repository.get_embedding_tables()

                last_ingestion = await self.repository.get_last_ingestion()

                # The same count ``status --json`` reports, so the two surfaces
                # agree with each other and with the reader's badge strip.
                from osprey.services.ariel_search.enhancement.status import (
                    store_enhancement_context,
                )

                context = await store_enhancement_context(self.config, self.repository)
                enhancement_coverage = await self.repository.get_enhancement_coverage(context)

        except Exception as e:
            errors.append(f"Database error: {e}")

        active_model = self.config.get_search_model()

        return ARIELStatusResult(
            healthy=database_connected and len(errors) == 0,
            database_connected=database_connected,
            database_uri=masked_uri,
            entry_count=entry_count,
            embedding_tables=embedding_tables,
            active_embedding_model=active_model,
            enabled_search_modules=self.config.get_enabled_search_modules(),
            enabled_enhancement_modules=self.config.get_enabled_enhancement_modules(),
            last_ingestion=last_ingestion,
            errors=errors,
            enhancement_coverage=enhancement_coverage,
        )

    def _mask_database_uri(self, uri: str) -> str:
        """Mask credentials in database URI for display.

        postgresql://user:password@host:5432/db -> postgresql://***@host:5432/db
        """
        import re

        return re.sub(r"://[^@]+@", "://***@", uri)

    async def __aenter__(self) -> ARIELSearchService:
        """Enter async context."""
        return self

    async def aclose(self) -> None:
        """Close everything the service opened; the service's one close.

        Closes the search-call pool (queued calls are cancelled, running ones
        are waited for within the pool's close budget and any still running
        past it is named), then the read-only pool when there is one, then the
        ingestion pool. Each runs whatever the one before it raised; the first
        error propagates once all have run. A second call does nothing.
        """
        if self._closed:
            return
        self._closed = True
        closes: list[Callable[[], Awaitable[object]]] = [self.search_calls.aclose]
        if self.readonly_pool is not None:
            closes.append(self.readonly_pool.close)
        closes.append(self.pool.close)
        first_error: BaseException | None = None
        for close in closes:
            try:
                await close()
            except BaseException as exc:
                if first_error is None:
                    first_error = exc
        if first_error is not None:
            raise first_error

    async def __aexit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        """Exit async context through :meth:`aclose`."""
        await self.aclose()


_MAX_FILENAME_BYTES = 255


def _fit_filename(name: str) -> str:
    """*name* cut to fit a filesystem's name limit, keeping its extension."""
    if len(name.encode()) <= _MAX_FILENAME_BYTES:
        return name
    stem, dot, suffix = name.rpartition(".")
    if not dot or len(suffix.encode()) > 16:
        stem, dot, suffix = name, "", ""
    room = _MAX_FILENAME_BYTES - len((dot + suffix).encode())
    return stem.encode()[:room].decode(errors="ignore") + dot + suffix


def _stage_files(directory: Path, attachments: Sequence[EntryAttachment]) -> list[str]:
    """Write each file to its own subdirectory under its base name; return the paths.

    The subdirectory per file keeps two files of the same name apart, and the
    base name keeps a submitted name from placing a file outside ``directory``.
    A name no filesystem accepts (a NUL byte, more than 255 bytes) is cut to one
    that it does, keeping the extension, so an odd name never fails the submit.
    """
    paths: list[str] = []
    for index, attachment in enumerate(attachments):
        name = attachment.filename.replace("\\", "/").rsplit("/", 1)[-1].replace("\0", "")
        if name in ("", ".", ".."):
            name = "attachment"
        name = _fit_filename(name)
        slot = directory / str(index)
        slot.mkdir()
        path = slot / name
        path.write_bytes(attachment.data)
        paths.append(str(path))
    return paths


async def _create_with_files(
    adapter: FacilityAdapter,
    request: FacilityEntryCreateRequest,
    attachments: Sequence[EntryAttachment],
) -> str:
    """Create the entry with its files staged as paths for the adapter to publish.

    The staged copies are removed when the call returns, whatever its outcome.

    Raises:
        AttachmentPublishError: If the adapter raised :class:`IngestionError`;
            the entry may already exist without all of its files.
    """
    with tempfile.TemporaryDirectory(prefix="ariel-entry-files-") as staging:
        paths = await asyncio.to_thread(_stage_files, Path(staging), attachments)
        try:
            return await adapter.create_entry(dataclasses.replace(request, attachment_paths=paths))
        except AttachmentPublishError:
            raise
        except IngestionError as exc:
            raise AttachmentPublishError(
                exc.message, source_system=adapter.source_system_name
            ) from exc


async def create_ariel_service(
    config: ARIELConfig,
    *,
    serves_sql_tool: bool = False,
    store_deadline_s: float | None = None,
) -> ARIELSearchService:
    """Create and initialize an ARIEL search service.

    Factory function that sets up the database pool and repository.

    Args:
        config: ARIEL configuration
        serves_sql_tool: True for the build that hosts the agent's raw-SQL
            tool: it alone opens the SELECT-only pool that tool queries
            through, and it alone reports when there is none. Every other
            build -- ingestion, enhancement, the web app -- opens the
            ingestion pool only.
        store_deadline_s: Seconds the caller gives the store to answer, held
            by each pool's open. ``None`` means the caller states none.

    Returns:
        Initialized ARIELSearchService

    Raises:
        StoreSilentError: If the store does not answer within
            *store_deadline_s*; no pool is left open.

    Usage:
        async with create_ariel_service(config) as service:
            result = await service.search("What happened?")
    """
    from osprey.services.ariel_search.database.connection import create_connection_pool
    from osprey.services.ariel_search.database.repository import ARIELRepository
    from osprey.services.ariel_search.ingestion.facility_references import load_facility_records

    pool = await create_connection_pool(config.database, deadline_s=store_deadline_s)
    try:
        repository = ARIELRepository(pool, config, facility_records=load_facility_records())
        readonly_pool, readonly_pool_error = (
            await _open_readonly_pool(config, store_deadline_s=store_deadline_s)
            if serves_sql_tool
            else (None, None)
        )
    except BaseException:
        await pool.close()
        raise

    return ARIELSearchService(
        config=config,
        pool=pool,
        repository=repository,
        readonly_pool=readonly_pool,
        readonly_pool_error=readonly_pool_error,
    )


async def _open_readonly_pool(
    config: ARIELConfig,
    *,
    store_deadline_s: float | None = None,
) -> tuple[AsyncConnectionPool | None, str | None]:
    """Open the SELECT-only pool the agent's raw-SQL path queries through.

    Small: it serves one tool, not the search and ingestion traffic the
    ingestion pool carries.

    There is no pool -- with one warning, at start-up rather than per query --
    in two shapes. A deployment that authors its store without
    :data:`~osprey.services.ariel_search.config.READONLY_URI_KEY` has no
    read-only login, so the SQL tool is not served. A login that resolves and
    is refused (a data volume initialized before the role existed) leaves the
    tool unavailable, with the reason recorded for it to report. Neither stops
    the service: every other tool is safe on the ingestion pool.

    A store that does not answer is not a refused login: it is the store the
    ingestion pool just reached, and its silence ends the service's open.

    Args:
        config: The ARIEL configuration.
        store_deadline_s: The service's deadline; this pool reaches the same
            store, so it shares it.

    Returns:
        The pool and ``None``, or ``None`` and why the resolved login could not
        be opened (``None`` too when there is no login to open).
    """
    from osprey.services.ariel_search.config import READONLY_URI_KEY
    from osprey.services.ariel_search.database.connection import (
        READ_ONLY_POOL_MAX_SIZE,
        create_connection_pool,
    )
    from osprey.services.ariel_search.exceptions import StoreSilentError

    readonly_uri = config.database.readonly_uri
    if readonly_uri is None:
        logger.warning(
            "the SQL tool is not served: ariel.database.uri is set and %s is not.",
            READONLY_URI_KEY,
        )
        return None, None
    try:
        pool = await create_connection_pool(
            config.database,
            uri=readonly_uri,
            max_size=READ_ONLY_POOL_MAX_SIZE,
            deadline_s=store_deadline_s,
        )
        return pool, None
    except StoreSilentError:
        raise
    except Exception as exc:  # any failure to open leaves the tool without a pool
        reason = f"{type(exc).__name__}: {exc}"
    logger.warning(
        "the SQL tool is unavailable: the read-only login was refused (%s). See the "
        "how-to 'Search Modes', section 'Read-only role for the SQL tool'.",
        reason,
    )
    return None, reason


__all__ = [
    "ARIELSearchService",
    "create_ariel_service",
]
