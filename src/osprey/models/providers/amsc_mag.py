"""Provider adapter for the American Science Cloud Model Access Gateway (AmSC MAG).

MAG is a LiteLLM proxy that serves models from several vendors through one
OpenAI-compatible endpoint, ``https://mag.genesis.americansciencecloud.org/v1``.
It replaces the retired AmSC i2 service (provider ``amsc-i2``). Calls go
through LiteLLM, like the other OpenAI-compatible gateways.

Most models are available from more than one cloud. A bare model id
(``claude-sonnet-5-5``) lets MAG choose the cloud; a vendor suffix
(``claude-sonnet-5-5@google``) picks one. For a suffixed id OSPREY also sends
the vendor in MAG's ``X-AmSC-MAG-Provider`` header, so the id and the header
always agree (see :meth:`AMSCMAGProviderAdapter.request_headers`). The suffix
must be written exactly as MAG lists it, in lowercase: the id goes upstream
unchanged, so a suffix such as ``@Google`` gets no header and a logged warning.
"""

import logging

from .litellm_adapter import (
    check_litellm_embedding_health,
    check_litellm_health,
    execute_litellm_completion,
    execute_litellm_embedding,
)
from .litellm_delegating import LiteLLMEmbeddingDelegatingProvider

__all__ = [
    "AMSCMAGProviderAdapter",
    "MAG_PROVIDER_HEADER",
    "MAG_VENDORS",
    "check_litellm_embedding_health",
    "check_litellm_health",
    "execute_litellm_completion",
    "execute_litellm_embedding",
]

#: The header MAG reads to pick the vendor (cloud) that serves a request.
MAG_PROVIDER_HEADER = "X-AmSC-MAG-Provider"

#: The vendors MAG accepts as a model id suffix (``<model>@<vendor>``).
MAG_VENDORS: frozenset[str] = frozenset({"amazon", "cborg", "google", "microsoft", "openai"})

logger = logging.getLogger(__name__)

# Model ids already warned about for a miswritten suffix, so a misconfigured id
# is reported once per process, not on every request.
_warned_suffixes: set[str] = set()


class AMSCMAGProviderAdapter(LiteLLMEmbeddingDelegatingProvider):
    """American Science Cloud Model Access Gateway (AmSC MAG), called through LiteLLM."""

    # Metadata (single source of truth)
    name = "amsc-mag"
    description = "American Science Cloud Model Access Gateway (supports multiple models)"
    requires_api_key = True
    requires_base_url = True
    supports_proxy = True
    # Used when the config gives no base_url. The fallback applies only because
    # ``requires_base_url`` is True (see ``BaseProvider.effective_base_url``).
    default_base_url = "https://mag.genesis.americansciencecloud.org/v1"
    default_model_id = "claude-sonnet-5-5"
    health_check_model_id = "claude-haiku-5-5"

    # API key help. Points to the AmSC documentation instead of copying steps
    # that may change.
    api_key_url = "https://docs.amsc.energy.gov/model-access-gateway"
    api_key_instructions = [
        "Follow https://docs.amsc.energy.gov/model-access-gateway to get access and an API key.",
        "Set AMSC_MAG_API_KEY in your environment.",
    ]
    api_key_note = "Access is described at https://docs.amsc.energy.gov/model-access-gateway."

    # Provider facts (see BaseProvider)
    api_key_env_var = "AMSC_MAG_API_KEY"
    api_protocol = "openai"
    supports_interactive_login = False
    # Every chat model the packaged catalog lists takes images on this route.
    supports_images = True
    supports_thinking = False
    self_hosted = False

    # LiteLLM integration - AmSC MAG is an OpenAI-compatible LiteLLM proxy
    is_openai_compatible = True
    # A LiteLLM proxy: each request carries the acting user's identity, so the
    # gateway's spend logs charge the call to that person, not to the shared key.
    gateway = "litellm"
    supports_native_structured_output = True  # proxies to models with native json_schema support

    @classmethod
    def vendor_for(cls, model_id: str) -> str | None:
        """Return the vendor named by *model_id*'s ``@<vendor>`` suffix.

        Args:
            model_id: A MAG model id, with or without a suffix.

        The suffix must match a vendor exactly. The model id is sent upstream
        as written, so normalising the suffix here would put a header beside an
        id that names something else. A suffix that matches only after
        lowercasing or trimming (``@Google``, ``@google ``) gets ``None`` and a
        warning, logged once per id.

        Args:
            model_id: A MAG model id, with or without a suffix.

        Returns:
            The suffix if it is in :data:`MAG_VENDORS`, else ``None`` (no
            suffix, or one MAG does not know).
        """
        _, sep, vendor = model_id.rpartition("@")
        if not sep:
            return None
        if vendor in MAG_VENDORS:
            return vendor
        normalised = vendor.strip().lower()
        if normalised in MAG_VENDORS and model_id not in _warned_suffixes:
            _warned_suffixes.add(model_id)
            fixed = f"{model_id.rpartition('@')[0]}@{normalised}"
            logger.warning(
                "amsc-mag model id %r has a miswritten vendor suffix; MAG ids are "
                "lowercase, so it is sent as written with no %s header. Use %r.",
                model_id,
                MAG_PROVIDER_HEADER,
                fixed,
            )
        return None

    @classmethod
    def request_headers(cls, model_id: str) -> dict[str, str]:
        """Return MAG's routing header for *model_id*.

        A suffixed id gets ``X-AmSC-MAG-Provider`` set to its vendor. A bare id
        gets no header, and MAG picks the vendor itself.

        Args:
            model_id: A MAG model id, with or without a suffix.

        Returns:
            ``{"X-AmSC-MAG-Provider": <vendor>}``, or an empty dict.
        """
        vendor = cls.vendor_for(model_id)
        return {MAG_PROVIDER_HEADER: vendor} if vendor else {}

    @classmethod
    def accepts_temperature(cls, model_id: str) -> bool:
        """Whether a request for *model_id* may include the caller's temperature.

        Never. MAG serves reasoning models (GPT-6, Claude 5.5) that reject any
        temperature other than their default, and it can add new models before
        this adapter knows their rules. Leaving temperature out is always safe:
        every model then uses its default.

        Args:
            model_id: A MAG model id (ignored).

        Returns:
            False for every model.
        """
        return False

    # execute_completion / check_health and the text-embedding pair are inherited
    # from LiteLLMEmbeddingDelegatingProvider.
