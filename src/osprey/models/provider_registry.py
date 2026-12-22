"""Lightweight Provider Registry — lazy-loaded provider class resolution.

Standalone singleton that resolves provider names to BaseProvider subclasses
without depending on the full RegistryManager.

Any component needing LLM access (MCP tools, FastAPI routes, CLI commands) can
call ``get_provider_registry().get_provider("cborg")`` to obtain the provider
class, then use it via ``get_chat_completion()`` or ``aget_chat_completion()``.

Adding a new built-in provider = one entry in ``_BUILTIN_PROVIDERS`` below.
The entry names the provider's key variable, launch protocol, whether it
serves chat and the endpoint variable a deployment must set (if any), which
the adapter class declares too; a parity test keeps the two equal.
"""

from __future__ import annotations

import importlib
import logging
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from osprey.models.providers.base import BaseProvider

logger = logging.getLogger("osprey.models.provider_registry")


@dataclass(frozen=True, slots=True)
class _ProviderEntry:
    """Lazy-load descriptor for a provider class.

    A built-in entry restates four facts of its adapter, ``api_key_env_var``,
    ``api_protocol``, ``supports_chat()`` (as ``chat``) and the variable a
    deployment must set to name its endpoint (as ``endpoint_env_var``), so the
    facts every build and launch reads come from this table without importing
    the adapter; a parity test holds each to its class. ``key_env_var = None``
    on a built-in means the provider is keyless; ``endpoint_env_var = None``
    means it needs no endpoint from the deployment. An entry made by
    ``ProviderRegistry.register_provider`` carries none of these facts
    (``api_protocol is None``), and its class is the only declaration.
    """

    module_path: str
    class_name: str
    key_env_var: str | None = None
    api_protocol: Literal["anthropic", "openai"] | None = None
    chat: bool = True
    endpoint_env_var: str | None = None


# ── Built-in provider table (single source of truth) ──────────────────
_BUILTIN_PROVIDERS: dict[str, _ProviderEntry] = {
    "anthropic": _ProviderEntry(
        "osprey.models.providers.anthropic",
        "AnthropicProviderAdapter",
        key_env_var="ANTHROPIC_API_KEY",
        api_protocol="anthropic",
    ),
    "openai": _ProviderEntry(
        "osprey.models.providers.openai",
        "OpenAIProviderAdapter",
        key_env_var="OPENAI_API_KEY",
        api_protocol="openai",
    ),
    "google": _ProviderEntry(
        "osprey.models.providers.google",
        "GoogleProviderAdapter",
        key_env_var="GOOGLE_API_KEY",
        api_protocol="openai",
    ),
    "cborg": _ProviderEntry(
        "osprey.models.providers.cborg",
        "CBorgProviderAdapter",
        key_env_var="CBORG_API_KEY",
        api_protocol="anthropic",
    ),
    "amsc-mag": _ProviderEntry(
        "osprey.models.providers.amsc_mag",
        "AMSCMAGProviderAdapter",
        key_env_var="AMSC_MAG_API_KEY",
        api_protocol="openai",
    ),
    "argo": _ProviderEntry(
        "osprey.models.providers.argo",
        "ArgoProviderAdapter",
        key_env_var="ARGO_API_KEY",
        api_protocol="openai",
    ),
    "stanford": _ProviderEntry(
        "osprey.models.providers.stanford",
        "StanfordProviderAdapter",
        key_env_var="STANFORD_API_KEY",
        api_protocol="openai",
    ),
    "als-apg": _ProviderEntry(
        "osprey.models.providers.als_apg",
        "ALSAPGProviderAdapter",
        key_env_var="ALS_APG_API_KEY",
        api_protocol="anthropic",
    ),
    "openrouter": _ProviderEntry(
        "osprey.models.providers.openrouter",
        "OpenRouterProviderAdapter",
        key_env_var="OPENROUTER_API_KEY",
        api_protocol="openai",
    ),
    "ollama": _ProviderEntry(
        "osprey.models.providers.ollama",
        "OllamaProviderAdapter",
        key_env_var=None,
        api_protocol="openai",
    ),
    "asksage": _ProviderEntry(
        "osprey.models.providers.asksage",
        "AskSageProviderAdapter",
        key_env_var="ASKSAGE_API_KEY",
        api_protocol="openai",
    ),
    "vllm": _ProviderEntry(
        "osprey.models.providers.vllm",
        "VLLMProviderAdapter",
        key_env_var=None,  # local, no key
        api_protocol="openai",
    ),
    "ds4": _ProviderEntry(
        "osprey.models.providers.ds4",
        "DS4ProviderAdapter",
        key_env_var=None,  # local DwarfStar server, no key
        api_protocol="openai",
    ),
    "llama-cpp": _ProviderEntry(
        "osprey.models.providers.llama_cpp",
        "LlamaCppProviderAdapter",
        key_env_var=None,  # site-run llama-server, no key
        api_protocol="openai",
        chat=False,  # text and image embeddings only
    ),
}


# ── Retired built-in providers ────────────────────────────────────────
# Provider names OSPREY used to ship, each mapped to the steps for moving off
# it. The registry does not resolve these names. They exist so a deployment
# that still uses one gets told what replaced it, not just "unknown provider".
RETIRED_PROVIDERS: Mapping[str, str] = MappingProxyType(
    {
        "amsc-i2": (
            "The American Science Cloud i2 service (`amsc-i2`) is discontinued; its "
            "replacement is the Model Access Gateway, provider `amsc-mag`. Name "
            "`provider: amsc-mag` in profile.yml (or run `osprey set provider=amsc-mag`), "
            "set AMSC_MAG_API_KEY in .env in place of AMSC_I2_API_KEY, and replace any "
            "`amsc-i2` entry in your providers.yml with the packaged `amsc-mag` one "
            "(`osprey init --revalidate` adds it). Also replace the old model ids "
            "`claude-haiku`, `claude-sonnet` and `claude-opus` wherever you set a "
            "model: MAG does not list them, and Osprey sends an unlisted id as is. "
            "Use `claude-haiku-5-5`, `claude-sonnet-5-5` or `claude-opus-5-5`, or "
            "another id from the `amsc-mag` models list in providers.yml."
        ),
    }
)


def retired_provider_notice(name: str | None) -> str | None:
    """Return the migration steps for retired provider *name*, or ``None`` if not retired."""
    return RETIRED_PROVIDERS.get(name) if name else None


# ── Provider → API key env var (read from the table above) ────────────
# Maps each built-in chat provider to the environment variable its API key
# arrives in; ``None`` means the provider is keyless. A provider with no chat
# route is left out. To add a provider, add an entry
# to ``_BUILTIN_PROVIDERS``. A name registered at run time is answered by
# ``ProviderRegistry.api_key_env_var``, not by this view. Read-only, so no
# caller can add a provider here instead of to the table.
PROVIDER_API_KEYS: Mapping[str, str | None] = MappingProxyType(
    {name: entry.key_env_var for name, entry in _BUILTIN_PROVIDERS.items() if entry.chat}
)


class ProviderRegistry:
    """Lightweight registry — lazily loads provider classes by name.

    The one table of provider names in a process: built-ins, less the
    application's exclusions, plus its registrations. A provider class is
    imported only when ``get_provider()`` is asked for it, keeping imports
    minimal and avoiding network-triggering side effects on air-gapped
    machines; every question a built-in's entry answers is answered without
    that import.
    """

    def __init__(self) -> None:
        self._entries: dict[str, _ProviderEntry] = dict(_BUILTIN_PROVIDERS)
        self._providers: dict[str, type[BaseProvider]] = {}

    # ── Public API ─────────────────────────────────────────────────────

    def get_provider(self, name: str) -> type[BaseProvider] | None:
        """Return the provider class for *name*, importing lazily on first access.

        Returns ``None`` if the name is unknown, or if its module or class
        cannot be found (logged). A module that raises anything else while it
        is imported raises ``RuntimeError`` naming the provider and the module,
        here, on the first lookup of that provider -- registry init imports no
        provider, so a broken one fails only the code that asks for it.
        """
        if name in self._providers:
            return self._providers[name]

        entry = self._entries.get(name)
        if entry is None:
            return None

        return self._load(name, entry)

    def register_provider(
        self,
        name: str,
        module_path: str,
        class_name: str,
    ) -> None:
        """Register a custom provider (visible globally via the singleton).

        If *name* already exists the entry is overwritten, allowing runtime
        overrides for testing or site-local customizations.
        """
        self._entries[name] = _ProviderEntry(module_path, class_name)
        self._providers.pop(name, None)  # evict cache so next get_provider re-imports

    def exclude(self, name: str) -> None:
        """Remove *name* from the registry.

        ``get_provider(name)`` returns ``None`` afterwards and ``list_providers()``
        no longer lists it. A later ``register_provider`` under the same name adds
        it back.
        """
        self._entries.pop(name, None)
        self._providers.pop(name, None)
        logger.debug("Excluded provider: %s", name)

    def list_providers(self, chat_only: bool = False) -> list[str]:
        """Return a sorted list of every provider name the registry resolves.

        Built-in and registered, less excluded. With *chat_only*, only the names
        :meth:`is_chat` answers True for; a built-in answers from its entry, so
        the filter imports no built-in adapter.
        """
        names = sorted(self._entries)
        if chat_only:
            return [name for name in names if self.is_chat(name)]
        return names

    def is_chat(self, name: str) -> bool:
        """Whether *name* serves chat completions.

        A built-in provider that has not been replaced answers from its entry,
        without importing its adapter. A registered provider answers from its
        class: chat unless it serves text or image embeddings and not chat. A
        class need not subclass ``BaseProvider``, so a predicate it lacks reads
        as no ``supports_chat`` override (chat) and no embedding support. An
        unknown name, or one registered with a module or class that cannot be
        found, reads as chat, so a chat call reports its own unknown-provider
        error. A registered provider whose module raises while importing raises the
        ``RuntimeError`` :meth:`get_provider` raises for it.
        """
        entry = self._entries.get(name)
        if entry is None:
            return True
        if entry.api_protocol is not None:
            return entry.chat
        cls = self.get_provider(name)
        if cls is None:
            return True
        return _class_is_chat(cls)

    def api_key_env_var(self, name: str) -> str | None:
        """Return the variable *name*'s API key arrives in.

        A built-in provider that has not been replaced answers from its entry,
        without importing its adapter; a registered provider answers from its
        class. Returns ``None`` when the provider is keyless, unknown, or
        registered with a module or class that cannot be found. A registered provider whose module raises while importing raises the
        ``RuntimeError`` :meth:`get_provider` raises for it.
        """
        entry = self._entries.get(name)
        if entry is None:
            return None
        if entry.api_protocol is not None:
            return entry.key_env_var
        cls = self.get_provider(name)
        if cls is None:
            return None
        return getattr(cls, "api_key_env_var", None)

    def api_protocol(self, name: str) -> Literal["anthropic", "openai"] | None:
        """Return the protocol a launch speaks to *name*, as its provider declares it.

        A built-in provider that has not been replaced answers from its entry,
        without importing its adapter; a registered provider answers from its
        class, including one registered under a built-in name. Returns ``None``
        for a name no entry describes, or one registered with a module or class
        that cannot be found. A registered provider whose module raises while importing raises the
        ``RuntimeError`` :meth:`get_provider` raises for it.
        """
        entry = self._entries.get(name)
        if entry is None:
            return None
        if entry.api_protocol is not None:
            return entry.api_protocol
        cls = self.get_provider(name)
        if cls is None:
            return None
        return getattr(cls, "api_protocol", None)

    def api_key_env_vars(self) -> dict[str, str | None]:
        """Map every chat provider the registry holds to its API-key variable.

        Built-ins come first in table order, then registrations in registration
        order; a keyless provider maps to ``None``. A provider :meth:`is_chat`
        answers False for is left out, as is a registered name whose module or
        class cannot be found, since it declares nothing. A registered provider
        whose module raises while importing raises the ``RuntimeError``
        :meth:`get_provider` raises for it.
        """
        result: dict[str, str | None] = {}
        for name, entry in list(self._entries.items()):
            if entry.api_protocol is None and self.get_provider(name) is None:
                continue
            if not self.is_chat(name):
                continue
            result[name] = self.api_key_env_var(name)
        return result

    def endpoint_env_var(self, name: str) -> str | None:
        """Return the variable a deployment must set to name *name*'s endpoint.

        A provider has one when it requires a ``base_url`` and ships no
        ``default_base_url``: with no host to fall back to, a launch that names
        none is refused. A built-in provider that has not been replaced answers
        from its entry, without importing its adapter; a registered provider
        answers from its class. Returns ``None`` when the provider needs no
        endpoint from the deployment, names no variable for one, is unknown, or
        is registered with a module or class that cannot be found. A registered provider whose module raises while importing raises the
        ``RuntimeError`` :meth:`get_provider` raises for it.
        """
        entry = self._entries.get(name)
        if entry is None:
            return None
        if entry.api_protocol is not None:
            return entry.endpoint_env_var
        cls = self.get_provider(name)
        if cls is None:
            return None
        return _class_endpoint_env_var(cls)

    # ── Internal ───────────────────────────────────────────────────────

    def _load(self, name: str, entry: _ProviderEntry) -> type[BaseProvider] | None:
        """Import the provider module and cache the class."""
        try:
            module = importlib.import_module(entry.module_path)
            cls: type[BaseProvider] = getattr(module, entry.class_name)
            self._providers[name] = cls
            logger.debug("Loaded provider: %s (%s.%s)", name, entry.module_path, entry.class_name)
            return cls
        except (ImportError, AttributeError) as exc:
            logger.warning("Failed to load provider %s: %s", name, exc)
            return None
        except Exception as exc:
            raise RuntimeError(
                f"Provider '{name}' could not be loaded: importing its module "
                f"'{entry.module_path}' raised {type(exc).__name__}: {exc}"
            ) from exc


def _class_is_chat(cls: type) -> bool:
    """The chat fact of a registered class, read from its predicates."""

    def _answers(predicate_name: str, missing: bool) -> bool:
        predicate = getattr(cls, predicate_name, None)
        return bool(predicate()) if callable(predicate) else missing

    if _answers("supports_chat", missing=True):
        return True
    serves_embeddings = _answers("supports_embeddings", missing=False) or _answers(
        "supports_image_embeddings", missing=False
    )
    return not serves_embeddings


def _class_endpoint_env_var(cls: type) -> str | None:
    """The endpoint variable of a class: named only when it ships no endpoint."""
    from osprey.models.providers.base import declares

    if not declares(cls, "requires_base_url") or getattr(cls, "default_base_url", None):
        return None
    return getattr(cls, "base_url_env_var", None) or None


# ── Singleton ──────────────────────────────────────────────────────────

_registry: ProviderRegistry | None = None


def get_provider_registry() -> ProviderRegistry:
    """Return the global ``ProviderRegistry`` singleton (created on first call)."""
    global _registry
    if _registry is None:
        _registry = ProviderRegistry()
    return _registry


def reset_provider_registry() -> None:
    """Reset the singleton (for test teardown)."""
    global _registry
    _registry = None
