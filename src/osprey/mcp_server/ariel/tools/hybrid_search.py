"""MCP tool: hybrid_search — hybrid ranked search of the ARIEL logbook.

PROMPT-PROVIDER: This tool's docstring is a static prompt visible to Claude Code.
  Facility-customizable: guidance on when to prefer this over keyword_search
"""

import json
import logging
from collections.abc import Iterable

from fastmcp.exceptions import ToolError

from osprey.mcp_server.ariel.server import (
    make_error,
    mcp,
    parse_date_filters,
)
from osprey.mcp_server.ariel.server_context import get_ariel_context
from osprey.mcp_server.ariel.tools.search_envelope import (
    ResultWindow,
    advanced_params,
    envelope_diagnostics,
    raise_for_fault_exception,
    raise_for_vocabulary_error,
    raise_on_statement_fault,
    serialize_page,
    success_envelope,
)
from osprey.services.ariel_search.exceptions import (
    ConfigurationError,
    PatternError,
    SearchTimeoutError,
    VocabularyError,
)

logger = logging.getLogger("osprey.mcp_server.ariel.tools.hybrid_search")

# Diagnostic source the search service stamps on a failure of this mode.
_QMD_DIAGNOSTIC_SOURCE = "service.hybrid"

# Diagnostic category the service stamps when the module refused its own
# settings block. The sidecar is healthy in that case, so the advice differs.
_CONFIGURATION_CATEGORY = "configuration"

# Prefix of the config keys the hybrid module resolves and can refuse.
_SETTINGS_PREFIX = "search_modules.hybrid.settings"


@mcp.tool()
async def hybrid_search(
    query: str,
    max_results: int = 10,
    start_date: str | None = None,
    end_date: str | None = None,
    author: str | None = None,
    source_system: str | None = None,
    exclude_entry_ids: list[str] | None = None,
    expand_query: bool | None = None,
    rerank: bool | None = None,
    include_images: bool | None = None,
) -> str:
    """Search the ARIEL logbook using hybrid keyword + semantic ranking.

    Uses the deployment's configured hybrid strategy. The lightweight ``rrf``
    strategy combines qmd BM25 over the mirrored logbook with the configured
    semantic search over ARIEL's PostgreSQL embeddings. The compatible ``qmd``
    strategy leaves both retrieval lanes inside qmd. Best when a question mixes
    specific terms with a described situation, or when keyword_search returned
    too little.

    Filtering here is best-effort, and that matters for how you read a short
    result set. qmd's lexical corpus is ranked first and the date, author and
    source_system filters are applied afterwards to that lane's top results;
    the Nomic lane applies them in PostgreSQL. A selective filter can therefore
    return fewer than max_results entries even when more matching entries exist
    in the corpus. Read a short result set as "the ranked window ran out", never
    as "no more matching entries exist". When a filter has to be exhaustive —
    every entry by one author, every entry in a date range — use keyword_search
    or sql_query, which filter in the database rather than after ranking.

    Args:
        query: Natural language description or keywords describing what to find.
        max_results: Maximum number of results (1-100, default 10).
        start_date: Filter entries after this ISO-8601 date (e.g. "2024-01-15").
        end_date: Filter entries up to this ISO-8601 date or time; a bare date
            includes that whole day.
        author: Filter by author name (partial match).
        source_system: Filter by source system (exact match).
        exclude_entry_ids: Entry IDs to exclude from results (for iterative search).
        expand_query: Apply the facility vocabulary (shorthand/acronym expansion).
            None = the configured default; see capabilities().vocabulary.expand_by_default.
        rerank: Reorder a ``qmd``-strategy ranking with the sidecar's LLM
            reranker. None = the configured default. A deployment configured
            with rerank=false — or with the lightweight ``rrf`` strategy — has
            disabled the model and cannot be overridden by a request. Where
            enabled, reranking can improve ordering but is much slower.
        include_images: Also match entries by what their attached pictures show.
            None = on when capabilities().attachments.picture_search.

    Returns:
        JSON with matching entries and relevance scores, the vocabulary
        expansion applied, and any diagnostics the search reported. Scores
        order the results and are not comparable across queries.
    """
    if not query or not query.strip():
        return make_error(
            "validation_error",
            "Empty search query.",
            ["Provide a description or keywords for what you are looking for."],
        )

    try:
        registry = get_ariel_context()
        service = await registry.service()

        parsed_start, parsed_end = parse_date_filters(start_date, end_date)
        time_range = (parsed_start, parsed_end) if parsed_start or parsed_end else None

        window = ResultWindow.build(max_results, exclude_entry_ids)

        result = await service.search(
            query,
            max_results=window.fetch_count,
            time_range=time_range,
            mode="hybrid",
            advanced_params=advanced_params(
                author=author,
                source_system=source_system,
                expand_query=expand_query,
                rerank=rerank,
                include_images=include_images,
            ),
        )

        # Category-specific faults first: a rejected pattern or a cancelled
        # statement is not a sidecar outage, and _sidecar_fault matches on this
        # mode's source with only the configuration category carved out.
        raise_on_statement_fault(result, "hybrid")

        settings_fault = _settings_fault(result)
        if settings_fault is not None:
            return make_error(
                "service_unavailable",
                f"ARIEL hybrid search is misconfigured: {settings_fault}",
                _settings_hints(settings_fault),
            )

        fault = _sidecar_fault(result)
        if fault is not None:
            return make_error(
                "service_unavailable", f"ARIEL hybrid search is unavailable: {fault}", _hints()
            )

        config = registry.config
        selected = window.select(result.entries)
        entries = await serialize_page(
            selected, config, service.repository, text_limit=config.entry_text.listing_chars
        )
        response = success_envelope(query, "hybrid", result, entries)
        if any("_matched_via" in entry for entry in selected):
            # A fused result may hold more entries than the page shows; the
            # sources name exactly the entries returned.
            response["sources"] = [entry["entry_id"] for entry in selected]
        response["diagnostics"] = await envelope_diagnostics(result, service.repository)

        return json.dumps(response, default=str)

    except ToolError:
        raise
    except (PatternError, SearchTimeoutError) as exc:
        raise_for_fault_exception(exc, "hybrid")
    except VocabularyError as exc:
        raise_for_vocabulary_error(exc, "hybrid")
    except ConfigurationError as exc:
        # Two different operator states reach this handler and they need
        # different advice. The service raises with config_key
        # "search_modules.hybrid.enabled" when the mode is registered but switched
        # off, and with "modes" when the mode is not registered at all -- the
        # module never imported. Telling the second case to set the enable key
        # sends the operator to a key that is very likely already set.
        return make_error(
            "service_unavailable",
            f"ARIEL hybrid search is unavailable: {exc}",
            [
                *_configuration_hints(getattr(exc, "config_key", "")),
                "Use keyword_search or semantic_search meanwhile.",
            ],
        )
    except Exception as exc:
        logger.exception("hybrid_search failed")
        return make_error(
            "internal_error",
            f"ARIEL hybrid search failed: {exc}",
            [
                "Check the ariel settings under `config:` in profile.yml and run `osprey build`.",
                "Verify the ARIEL database is reachable.",
            ],
        )


def _configuration_hints(config_key: str) -> list[str]:
    """Advise on a configuration refusal according to which one it was.

    Args:
        config_key: The ``config_key`` the service attached to the error.

    Returns:
        The suggestion that fits. ``search_modules.hybrid.enabled`` means the mode
        exists and is switched off, so naming the key is actionable. ``modes``
        means the mode resolved against nothing — the search module is not in
        the registry, usually because it failed to import — and there the
        enable key is very likely already set, so the useful place to look is
        the server's startup log.
    """
    if config_key == "search_modules.hybrid.enabled":
        return [
            "Enable it with ariel.search_modules.hybrid.enabled: true under `config:` in "
            "profile.yml, run `osprey build` and restart the ARIEL service."
        ]
    if config_key == "modes":
        return [
            "The hybrid search module is not registered — check the ARIEL server's "
            "startup log for an import error in osprey.services.ariel_search.search.qmd."
        ]
    return [
        "Check the ARIEL search module settings under `config:` in profile.yml and run "
        "`osprey build`."
    ]


def _mode_error(result: object) -> object | None:
    """Return this mode's own ERROR diagnostic, or ``None``.

    The search service catches a module's exception and returns an empty result
    carrying one ERROR diagnostic instead of propagating it, so a failed hybrid
    query reaches this tool looking exactly like a query that matched nothing.
    Finding that diagnostic is what keeps the agent from concluding the corpus
    holds no answer when in fact nothing was searched.

    Args:
        result: The service's search result.

    Returns:
        The diagnostic, or ``None`` when the mode answered normally. Another
        mode's ERROR is not this mode's failure, so the source has to match.
    """
    from osprey.services.ariel_search.models import DiagnosticLevel

    reported: Iterable[object] = getattr(result, "diagnostics", None) or ()
    for diagnostic in reported:
        if (
            getattr(diagnostic, "level", None) is DiagnosticLevel.ERROR
            and getattr(diagnostic, "source", "") == _QMD_DIAGNOSTIC_SOURCE
        ):
            return diagnostic
    return None


def _settings_fault(result: object) -> str | None:
    """Return the message of a refused-settings diagnostic, or ``None``.

    Args:
        result: The service's search result.

    Returns:
        The diagnostic message when the module refused its own configuration,
        else ``None``. The service stamps the ``configuration`` category for
        exactly this reason: the sidecar is answering fine and the operator
        needs to be sent to a config key rather than to a health endpoint.
    """
    diagnostic = _mode_error(result)
    if diagnostic is None or getattr(diagnostic, "category", None) != _CONFIGURATION_CATEGORY:
        return None
    return str(getattr(diagnostic, "message", "") or "no detail reported")


def _sidecar_fault(result: object) -> str | None:
    """Return the message of a qmd-mode outage diagnostic, or ``None``.

    Args:
        result: The service's search result.

    Returns:
        The diagnostic message, or ``None`` when the mode answered normally.
        A ``configuration``-category error is deliberately not one of these --
        ``_settings_fault`` claims that one first, because sidecar advice about
        a healthy sidecar is worse than no advice at all.
    """
    diagnostic = _mode_error(result)
    if diagnostic is None or getattr(diagnostic, "category", None) == _CONFIGURATION_CATEGORY:
        return None
    return str(getattr(diagnostic, "message", "") or "no detail reported")


def _settings_hints(message: str) -> list[str]:
    """Advise on a settings value the hybrid module refused.

    Args:
        message: The module's own error text, which normally names the key.

    Returns:
        Suggestions for the error envelope. The module raises with the full
        dotted key in its message, so the first suggestion names it when it is
        there and falls back to the settings block when it is not -- a module
        message is the module's to write and is not guaranteed to carry one.
    """
    key = _offending_key(message)
    return [
        f"Fix ariel.{key} under `config:` in profile.yml, run `osprey build` "
        "and restart the ARIEL service."
        if key
        else (
            f"Fix the hybrid search module's settings under `config:` in profile.yml "
            f"(ariel.{_SETTINGS_PREFIX}), run `osprey build` and restart the ARIEL service."
        ),
        "The qmd sidecar is not the problem here — the module rejected its own "
        "configuration before querying it.",
        "Use keyword_search or semantic_search meanwhile.",
    ]


def _offending_key(message: str) -> str | None:
    """Pull the settings key out of the module's own error text.

    Args:
        message: The module's error text.

    Returns:
        The dotted key it names, or ``None``. Matching on the settings prefix
        keeps this from quoting an arbitrary word back at the operator when the
        message happens not to name a key.
    """
    for token in message.replace(",", " ").split():
        if token.startswith(_SETTINGS_PREFIX):
            return token.rstrip(".:")
    return None


def _hints() -> list[str]:
    """Build operator suggestions naming this deployment's health endpoint.

    Args:
        None.

    Returns:
        Suggestions for the error envelope, most specific first. The exact URL
        to probe is included when a sidecar is configured, so an operator
        reading the agent's error has the command rather than a description of
        it.
    """
    base_url = None
    try:
        from osprey.deployment.qmd_service import ARIEL_CORPUS, resolve_qmd_corpus_config
        from osprey_connectors.workspace import load_osprey_config

        qmd_config = resolve_qmd_corpus_config(load_osprey_config(), ARIEL_CORPUS)
        base_url = qmd_config.base_url if qmd_config is not None else None
    except Exception:  # a config fault must not replace the real error.
        logger.debug("could not resolve services.qmd while building hybrid_search hints")

    if base_url is None:
        first = (
            "No services.qmd block is configured — add one in the build profile "
            "(profile.yml on the host), then rebuild and redeploy to get the sidecar."
        )
    else:
        first = f"Check the sidecar is answering: curl {base_url}/health"

    return [
        first,
        "Verify the qmd sidecar container is running and finished its startup index pass.",
        "Use keyword_search or semantic_search, which do not depend on the sidecar.",
    ]
