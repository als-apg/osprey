"""Core ``ariel`` health category.

Probes the ARIEL logbook-search web interface, but **only when it is
configured**. The ARIEL panel is served by an ``osprey web`` sidecar — there is
no compose service, so it never appears in ``deployed_services``. Its presence is
therefore keyed on a top-level ``ariel`` config block. The category stays a valid
``--category`` name at all times; when no ``ariel`` block is configured it simply
contributes no rows (a silent skip), so a minimal build shows no ARIEL tile at
all.

When configured the category issues a single ``GET /health`` request against
the address the panel actually binds —
:func:`osprey.registry.web.resolve_web_server_address` for ``"ariel"``, the one
derivation the panel launcher itself is bound to — and derives every row from
that one response. ``/health`` is the panel's one page the sign-in gate leaves
open, and it carries the status facts this category reports, so the probe needs
no credential; the gated ``/api/status`` is never asked.

* ``ariel_status`` — the interface is reachable (``ok`` with ``latency_ms``);
  ``warning`` when the page reports ``degraded``, its sentence in ``details``.
  The status row is the sole row when the interface is unreachable (the
  request is not repeated) and when the page carries no ``service`` facts
  (the panel runs without its search service, or the store did not answer);
* ``ariel_entries`` — the logbook entry count as ``value`` (e.g. ``"48,291
  entries"``); ``warning`` when it is zero or absent;
* ``ariel_last_ingestion`` — the age of the last successful ingestion as a
  human-readable ``value`` (e.g. ``"2 h ago"``); ``warning`` when the field is
  absent (never ran), and — only when an ``ariel.ingestion`` block is
  configured — when the age exceeds ``poll_interval_seconds`` plus
  ``watch.max_interval_seconds``, the span within which a live watcher ingests
  even at its slowest backoff. Absent keys take their defaults from
  :class:`~osprey.services.ariel_search.config.IngestionConfig` and
  :class:`~osprey.services.ariel_search.config.WatchConfig`; with no
  ``ingestion`` block the cadence is unknown, so any present timestamp is
  ``ok``. A block ARIEL itself refuses makes the row a ``warning`` whose
  ``details`` names the key;
* ``ariel_search_modules`` — the enabled search modules (count in the message,
  names in ``value``); ``warning`` when none are enabled, since search is core;
* ``ariel_enhancement_modules`` — the enabled enhancement/enrichment modules
  (count in the message, names in ``value``); always ``ok`` — enrichment is
  optional, so an empty set is not a fault.

Every row is advisory (``ok``/``warning``); the interface's absence is never an
error, and a single unreachable probe never crashes the suite.

The address is never re-derived here from ``ariel.web.port`` alone. Multi-user
compose renders export ``OSPREY_ARIEL_PORT`` per user because the per-user
containers share the host network namespace, and the registry resolver is
what honours that override; a config-only reading probed the default port
inside every multi-user terminal while the panel listened elsewhere, and
reported ARIEL unreachable in exactly the deployments that run it.
"""

from __future__ import annotations

import time
from datetime import datetime
from typing import TYPE_CHECKING, Any

import httpx

from osprey.health.models import CheckResult, Status
from osprey.registry.web import WebServerConfigDepthError, resolve_web_server_address
from osprey.utils.direct_httpx import DirectAsyncClient
from osprey_connectors.errors import ConfigurationError

if TYPE_CHECKING:
    from collections.abc import Mapping

    from osprey.health.core import CategoryCallable
    from osprey.health.runtime import HealthRuntime

CATEGORY = "ariel"

#: Registry key of the ARIEL panel — the address this category probes is the
#: one the launcher binds for it.
_REGISTRY_KEY = "ariel"

_HEALTH_TIMEOUT_S = 5.0


def ariel(
    config: Mapping[str, Any] | None = None,
    context: HealthRuntime | None = None,  # noqa: ARG001 - health category factory signature; categories that probe a runtime read the context
    *,
    transport: httpx.AsyncBaseTransport | None = None,
) -> CategoryCallable:
    """Build the ``ariel`` category callable.

    Args:
        config: Parsed config mapping (``None`` when config is unavailable). Read
            for the top-level ``ariel`` block (the presence gate) and, through
            the registry resolver, the panel's ``ariel.web`` address.
        context: Health runtime. Unused — ARIEL is probed over HTTP, no
            control-system connector is needed.
        transport: Optional httpx transport for dependency injection in tests
            (e.g. :class:`httpx.ASGITransport` around the real panel app);
            ``None`` uses httpx's default.

    Returns:
        A no-argument async callable returning the category's check results.
    """
    cfg: Mapping[str, Any] = config or {}

    async def _run() -> list[CheckResult]:
        ariel_block = cfg.get("ariel")
        if not isinstance(ariel_block, dict) or not ariel_block:
            return []

        try:
            host, port = resolve_web_server_address(_REGISTRY_KEY, cfg)
        except WebServerConfigDepthError as exc:
            # The panel's own launch pre-flight refuses this config; what the
            # advisory row owes the operator is the key to fix, not a probe of
            # an address nothing can derive.
            return [
                CheckResult(
                    "ariel_status",
                    CATEGORY,
                    Status.WARNING,
                    "ARIEL panel address is misconfigured",
                    details=str(exc),
                )
            ]
        url = f"http://{host}:{port}/health"

        status_row, payload = await _fetch_health(url, transport)
        facts = payload.get("service") if payload is not None else None
        if not isinstance(facts, dict):
            # Unreachable, unusable, or no status facts to report: the status
            # row carries the diagnostic and no further rows can be derived.
            return [status_row]

        return [
            status_row,
            _entries_row(facts),
            _last_ingestion_row(facts, ariel_block),
            _modules_row(
                "ariel_search_modules",
                facts.get("enabled_search_modules"),
                noun="search",
                warn_when_empty=True,
            ),
            _modules_row(
                "ariel_enhancement_modules",
                facts.get("enabled_enhancement_modules"),
                noun="enhancement",
                warn_when_empty=False,
            ),
        ]

    return _run


async def _fetch_health(
    url: str, transport: httpx.AsyncBaseTransport | None
) -> tuple[CheckResult, dict[str, Any] | None]:
    """Issue the single ``GET /health`` call and build the ``ariel_status`` row.

    Returns ``(row, payload)``. ``payload`` is the parsed page body on a usable
    HTTP 200, or ``None`` when the interface is unreachable, answered non-200, or
    returned a body that is not a JSON object — in which case the row is a
    ``warning`` and the caller emits it alone.
    """
    start = time.perf_counter()
    try:
        async with DirectAsyncClient(timeout=_HEALTH_TIMEOUT_S, transport=transport) as client:
            resp = await client.get(url)
    except (httpx.HTTPError, OSError) as exc:
        return (
            CheckResult(
                "ariel_status",
                CATEGORY,
                Status.WARNING,
                f"ARIEL unreachable at {url}: {exc}",
                details=(
                    "The ARIEL panel sidecar runs with `osprey web` — check that it is "
                    "up, or verify the bind address / port."
                ),
            ),
            None,
        )

    latency_ms = (time.perf_counter() - start) * 1000.0

    if resp.status_code != 200:
        # FastAPI error bodies carry a human-readable `detail` — surface it.
        try:
            detail = resp.json().get("detail", "")
        except (ValueError, AttributeError):
            detail = ""
        return (
            CheckResult(
                "ariel_status",
                CATEGORY,
                Status.WARNING,
                f"/health returned HTTP {resp.status_code}",
                latency_ms=latency_ms,
                details=str(detail) if detail else "",
            ),
            None,
        )

    try:
        payload = resp.json()
    except ValueError:
        payload = None
    if not isinstance(payload, dict):
        return (
            CheckResult(
                "ariel_status",
                CATEGORY,
                Status.WARNING,
                f"/health returned a non-JSON body ({url})",
                latency_ms=latency_ms,
            ),
            None,
        )

    if payload.get("status") == "healthy":
        row = CheckResult(
            "ariel_status", CATEGORY, Status.OK, f"ARIEL reachable ({url})", latency_ms=latency_ms
        )
    else:
        row = CheckResult(
            "ariel_status",
            CATEGORY,
            Status.WARNING,
            "ARIEL is reachable but reports degraded",
            latency_ms=latency_ms,
            details=str(payload.get("message") or ""),
        )
    return row, payload


def _entries_row(facts: dict[str, Any]) -> CheckResult:
    """Report the logbook entry count; ``warning`` when zero or absent."""
    count = facts.get("entry_count")
    if not isinstance(count, int) or count <= 0:
        return CheckResult(
            "ariel_entries",
            CATEGORY,
            Status.WARNING,
            "Logbook is empty or entry count is unavailable",
        )
    return CheckResult(
        "ariel_entries",
        CATEGORY,
        Status.OK,
        "Logbook entries indexed",
        value=f"{count:,} entries",
    )


def _last_ingestion_row(facts: dict[str, Any], ariel_block: Mapping[str, Any]) -> CheckResult:
    """Report the age of the last ingestion; ``warning`` when never run or stale.

    Args:
        facts: The ``service`` object of the parsed ``/health`` body.
        ariel_block: The top-level ``ariel`` config block, read for the
            ``ingestion`` cadence that defines the staleness threshold.

    Returns:
        The ``ariel_last_ingestion`` row. Staleness is only judged when
        ``ariel.ingestion`` is configured — without it the facility's cadence is
        unknown, so a stale-but-present timestamp stays ``ok``.
    """
    raw = facts.get("last_ingestion")
    if not raw:
        return CheckResult(
            "ariel_last_ingestion",
            CATEGORY,
            Status.WARNING,
            "No successful ingestion has been recorded yet",
        )

    parsed = _parse_timestamp(raw)
    if parsed is None:
        return CheckResult(
            "ariel_last_ingestion",
            CATEGORY,
            Status.OK,
            "Last ingestion recorded",
            value=str(raw),
        )

    age = _age_seconds(parsed)
    try:
        threshold = _staleness_threshold_seconds(ariel_block)
    except ConfigurationError as exc:
        return CheckResult(
            "ariel_last_ingestion",
            CATEGORY,
            Status.WARNING,
            "ARIEL refuses its ingestion config",
            value=_humanize_age(parsed),
            details=str(exc),
        )
    if threshold is not None and age > threshold:
        return CheckResult(
            "ariel_last_ingestion",
            CATEGORY,
            Status.WARNING,
            f"Last ingestion is {_format_duration(age)} old, "
            f"ingestion interval is {_format_duration(threshold)}",
            value=_humanize_age(parsed),
        )
    return CheckResult(
        "ariel_last_ingestion",
        CATEGORY,
        Status.OK,
        "Last successful ingestion",
        value=_humanize_age(parsed),
    )


def _staleness_threshold_seconds(ariel_block: Mapping[str, Any]) -> float | None:
    """Derive the last-ingestion staleness threshold from the ``ariel`` block.

    The threshold is ``ingestion.poll_interval_seconds`` plus
    ``ingestion.watch.max_interval_seconds`` — the longest a live watcher goes
    between successful ingests once backoff has stretched its interval to the
    cap. The block is parsed the way ARIEL parses it, so absent keys take
    ARIEL's defaults and the threshold is the value the scheduler runs with.

    Returns:
        The threshold in seconds, or ``None`` when there is no
        ``ariel.ingestion`` block and therefore no known cadence to judge.

    Raises:
        ConfigurationError: If ARIEL refuses the ``ingestion`` block.
    """
    ingestion = ariel_block.get("ingestion")
    if not isinstance(ingestion, dict):
        return None

    # Imported lazily: the ariel_search package pulls the whole search service
    # in, and this category must stay importable without it.
    from osprey.services.ariel_search.config import IngestionConfig

    parsed = IngestionConfig.from_dict(ingestion)
    return parsed.poll_interval_seconds + parsed.watch.max_interval_seconds


def _modules_row(name: str, modules: Any, *, noun: str, warn_when_empty: bool) -> CheckResult:
    """Report the enabled ``noun`` modules; count in message, names in ``value``.

    ``warn_when_empty`` gates whether an empty set is a ``warning`` (search, which
    is core) or benign ``ok`` (enhancement, which is optional).
    """
    names = [str(m) for m in modules] if isinstance(modules, list) else []
    if not names:
        status = Status.WARNING if warn_when_empty else Status.OK
        return CheckResult(name, CATEGORY, status, f"No {noun} modules enabled")
    return CheckResult(
        name,
        CATEGORY,
        Status.OK,
        f"{len(names)} {noun} module(s) enabled",
        value=", ".join(names),
    )


def _parse_timestamp(raw: Any) -> datetime | None:
    """Parse an ISO-8601 timestamp string into a ``datetime`` (``None`` on fail)."""
    if not isinstance(raw, str):
        return None
    try:
        return datetime.fromisoformat(raw)
    except ValueError:
        return None


def _age_seconds(then: datetime) -> float:
    """Return the elapsed seconds since ``then``, never negative.

    Matches ``then``'s awareness (aware vs naive) when sampling "now" so a
    timezone-qualified timestamp and a naive one both subtract cleanly.
    """
    now = datetime.now(then.tzinfo) if then.tzinfo else datetime.now()
    return max((now - then).total_seconds(), 0.0)


def _format_duration(seconds: float) -> str:
    """Render a span of seconds in its largest whole unit (e.g. ``"2 h"``)."""
    if seconds < 60:
        return f"{int(seconds)} s"
    minutes = seconds / 60
    if minutes < 60:
        return f"{int(minutes)} m"
    hours = minutes / 60
    if hours < 24:
        return f"{int(hours)} h"
    return f"{int(hours / 24)} d"


def _humanize_age(then: datetime) -> str:
    """Render the elapsed time since ``then`` as a compact human-readable age."""
    seconds = _age_seconds(then)
    if seconds < 60:
        return "just now"
    return f"{_format_duration(seconds)} ago"
