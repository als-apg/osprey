"""Provider-canary health probe — a minimal LLM connectivity check.

Resolves a provider by name through the lightweight
:class:`~osprey.models.provider_registry.ProviderRegistry` (which loads provider
classes lazily and works *without* a full ``RegistryManager`` init), instantiates
it, and calls its synchronous
:meth:`~osprey.models.providers.base.BaseProvider.check_health`
``(api_key, base_url, timeout=5.0, model_id=None) -> tuple[bool, str]`` off the
event loop via the daemon-thread bridge (:func:`osprey.health.offload.run_sync`).

Grading is deliberately narrow — the canary is a *poll*-class check and never
produces an ``error`` row:

* ``check_health`` returns ``(True, msg)`` → ``ok``;
* ``check_health`` returns ``(False, msg)`` → ``warning``;
* a name with an ``api.providers`` block but no adapter class → ``skip``
  (a config-only provider: there is nothing to probe it *with*);
* a name with neither a class nor a config block → ``warning``
  ``"Unknown provider"`` (never a crash);
* a raised exception, or a timeout while the daemon thread is abandoned →
  ``warning`` (an unreachable provider must not fail the suite).

The API key and base URL come from the ``api.providers.<name>`` config block:
``api_key`` and ``base_url`` may be supplied directly in ``spec`` (as the
core ``providers`` category does when it composes this probe per provider), and
fall back to the ``api.providers.<name>`` block resolved with this precedence:
``ctx.config`` when the runner was handed an explicit config (the web surface),
else the global config singleton (CLI/standalone). Both are passed through
``${VAR}`` resolution against :data:`os.environ` so a placeholder such as
``${CBORG_API_KEY}`` is expanded at check time (after the project ``.env`` load);
an unresolved lone placeholder collapses to an empty key, matching the connector
contract that authentication is checked by ``check_health`` itself.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from time import perf_counter
from typing import TYPE_CHECKING, Any

from osprey.health.models import CheckResult, Status
from osprey.health.offload import run_sync
from osprey.models.provider_registry import get_provider_registry, retired_provider_notice
from osprey_connectors.config import (
    get_config_value,
    is_unresolved_placeholder,
    resolve_env_vars,
)

if TYPE_CHECKING:
    from osprey.health.probes import ProbeContext
    from osprey.models.provider_registry import ProviderRegistry

#: Extra seconds granted to the daemon-thread bridge over the provider's own
#: ``timeout`` so ``check_health`` returns its own ``(False, "…timed out")`` row
#: before the bridge abandons the thread on a hard hang.
_OFFLOAD_MARGIN_S = 2.0


def _resolve_secret(value: str | None) -> str | None:
    """Expand ``${VAR}`` in *value* against ``os.environ``.

    A non-string (typically ``None`` for an absent key/URL) is returned
    unchanged. A string is passed through :func:`resolve_env_vars`; if it is
    left as a single unresolved placeholder (the env var is unset) it collapses
    to ``""`` so the provider sees an empty key rather than a literal
    ``"${VAR}"``.
    """
    if not isinstance(value, str):
        return value
    resolved = resolve_env_vars(value, environ=os.environ)
    if not isinstance(resolved, str):
        return value
    if is_unresolved_placeholder(resolved):
        return ""
    return resolved


def _provider_block(provider_name: str, config: Mapping[str, Any] | None) -> Mapping[str, Any]:
    """Return the ``api.providers.<name>`` config block, or ``{}`` if unavailable.

    Resolution precedence for the block: an explicit per-run *config* (from
    ``ctx.config``, e.g. the web surface) is authoritative when present — the
    global config singleton is never consulted in that case, keeping a
    config-driven run free of process-default side effects; otherwise the block
    falls back to the global singleton via :func:`get_config_value` (the
    CLI/standalone path).

    Any failure to load config (no ``config.yml``, unparseable YAML) is
    swallowed to an empty block: a canary must never crash on a missing config,
    and a spec that already carries ``api_key``/``base_url`` never needs it.
    """
    if config is not None:
        block = config.get("api")
        for key in ("providers", provider_name):
            block = block.get(key) if isinstance(block, Mapping) else None
        return block if isinstance(block, Mapping) else {}
    try:
        block = get_config_value(f"api.providers.{provider_name}", {})
    except Exception:  # config unavailability degrades to no block
        return {}
    return block if isinstance(block, Mapping) else {}


async def run(
    spec: Mapping[str, Any],
    ctx: ProbeContext,
    *,
    registry: ProviderRegistry | None = None,
) -> CheckResult:
    """Probe a model provider with a minimal ``check_health`` API call.

    Args:
        spec: Parsed check parameters. Recognized keys:

            * ``provider`` (str): provider name to resolve, e.g. ``"cborg"``.
              Falls back to ``name`` when omitted (the core ``providers``
              category names each check after its provider).
            * ``name`` (str): the result name (the runner injects it as the
              check's identity); defaults to ``provider``.
            * ``category`` (str): result category (default ``"providers"``).
            * ``api_key`` (str | None): API key; may contain ``${VAR}``. Falls
              back to ``api.providers.<provider>.api_key`` (resolved from
              ``ctx.config`` when present, else the global singleton) when absent
              from ``spec``.
            * ``base_url`` (str | None): custom endpoint; may contain ``${VAR}``.
              Falls back to ``api.providers.<provider>.base_url`` (same
              precedence) when absent.
            * ``model_id`` (str | None): optional model to probe. Absent, the
              provider entry's ``health_model`` answers, then the adapter's own
              health model, then the entry's ``default_model``.
            * ``timeout_s`` (float): provider request timeout in seconds
              (default ``5.0``); also bounds the off-loaded call.
        ctx: Shared per-run context. The canary needs no control-system
            connector but reads ``ctx.config`` (when set) for the provider block.
        registry: Optional provider registry for dependency injection in tests;
            ``None`` uses the global :func:`get_provider_registry` singleton.

    Returns:
        A :class:`~osprey.health.models.CheckResult`. Never ``error``: success
        is ``ok``, and every failure mode (bad key, unknown provider, timeout,
        raised exception) is a ``warning`` with ``latency_ms`` set when an API
        call was attempted.
    """
    # The provider to resolve is a probe param (``provider``). The runner injects
    # ``name`` as the check's result identity, so fall back to it only when no
    # explicit ``provider`` is given (the core ``providers`` category names each
    # check after its provider).
    provider_name = str(spec.get("provider") or spec.get("name") or "")
    result_name = str(spec.get("name") or provider_name or "provider")
    category = str(spec.get("category", "providers"))
    timeout_s = float(spec.get("timeout_s", 5.0))
    model_id = spec.get("model_id")

    # A retired name gets its migration steps, ahead of the config-block check:
    # a config.yml built before the retirement still carries an api.providers
    # entry for it, which would otherwise read as a config-only provider.
    notice = retired_provider_notice(provider_name)
    if notice:
        return CheckResult(result_name, category, Status.WARNING, notice)

    reg = registry if registry is not None else get_provider_registry()
    provider_class = reg.get_provider(provider_name)
    if provider_class is None:
        # No adapter class is not the same fact as no provider. The documented
        # no-code route to a new endpoint is an ``api.providers`` block and
        # nothing else, and there is no class to instantiate for one — so a
        # configured name is skipped (nothing to probe with), and only a name
        # that is configured nowhere either is unknown.
        if _provider_block(provider_name, ctx.config):
            return CheckResult(
                result_name,
                category,
                Status.SKIP,
                "config-only provider — no code adapter to probe",
            )
        return CheckResult(result_name, category, Status.WARNING, "Unknown provider")

    # Consult the config block only for fields the spec does not already supply,
    # so a fully spec-driven call never touches the global config singleton.
    block: Mapping[str, Any] = {}
    if "api_key" not in spec or "base_url" not in spec:
        block = _provider_block(provider_name, ctx.config)
    api_key = _resolve_secret(spec["api_key"] if "api_key" in spec else block.get("api_key"))
    base_url = _resolve_secret(spec["base_url"] if "base_url" in spec else block.get("base_url"))
    # The model probed: the spec's, else the entry's health_model, else the
    # adapter's own health model, else the entry's default_model — so an entry
    # and adapter that name no cheap model still probe an id the gateway serves.
    if model_id is None:
        model_id = block.get("health_model")
    if model_id is None and getattr(provider_class, "health_check_model_id", None) is None:
        model_id = block.get("default_model")

    t0 = perf_counter()
    probed = False
    try:
        provider = provider_class()
        # Past this point the endpoint was contacted (or the attempt to contact
        # it is what failed), so every row below states a reachability fact.
        probed = True
        success, message = await run_sync(
            provider.check_health,
            api_key,
            base_url,
            timeout_s,
            model_id,
            timeout_s=timeout_s + _OFFLOAD_MARGIN_S,
        )
    except TimeoutError:
        latency_ms = (perf_counter() - t0) * 1000.0
        return CheckResult(
            result_name,
            category,
            Status.WARNING,
            f"health check timed out after {timeout_s:g}s",
            latency_ms=latency_ms,
            probed=probed,
        )
    except Exception as exc:  # an unreachable provider is a warning, never error
        latency_ms = (perf_counter() - t0) * 1000.0
        return CheckResult(
            result_name,
            category,
            Status.WARNING,
            "health check failed",
            latency_ms=latency_ms,
            details=str(exc),
            probed=probed,
        )

    latency_ms = (perf_counter() - t0) * 1000.0
    return CheckResult(
        result_name,
        category,
        Status.OK if success else Status.WARNING,
        message,
        latency_ms=latency_ms,
        probed=probed,
    )
