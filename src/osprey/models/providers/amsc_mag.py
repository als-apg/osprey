"""American Science Cloud Model Access Gateway (AmSC MAG) Provider Adapter Implementation.

This provider uses LiteLLM as the backend for unified API access.
AmSC MAG is a LiteLLM proxy that fronts several model vendors behind one
OpenAI-compatible endpoint, served at
``https://mag.genesis.americansciencecloud.org/v1``. It replaces the retired
AmSC i2 service (provider ``amsc-i2``).

MAG serves most models from more than one upstream cloud. A bare model id
(``claude-sonnet-5-5``) leaves the choice to MAG; an id with a vendor suffix
(``claude-sonnet-5-5@google``) pins it. MAG also reads the vendor from its
``X-AmSC-MAG-Provider`` header, which OSPREY sets from that suffix so the two
always agree; see :meth:`AMSCMAGProviderAdapter.request_headers`.
"""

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

#: The header MAG routes a request to its upstream vendor by.
MAG_PROVIDER_HEADER = "X-AmSC-MAG-Provider"

#: The vendor suffixes MAG spells its pinned model ids with (``<model>@<vendor>``).
MAG_VENDORS: frozenset[str] = frozenset({"amazon", "cborg", "google", "microsoft", "openai"})


class AMSCMAGProviderAdapter(LiteLLMEmbeddingDelegatingProvider):
    """American Science Cloud Model Access Gateway (AmSC MAG) provider implementation using LiteLLM."""

    # Metadata (single source of truth)
    name = "amsc-mag"
    description = "American Science Cloud Model Access Gateway (supports multiple models)"
    requires_api_key = True
    requires_base_url = True
    supports_proxy = True
    # The gateway's own endpoint, so a call that names none still reaches it.
    # ``requires_base_url`` above is what makes this value reachable at all.
    default_base_url = "https://mag.genesis.americansciencecloud.org/v1"
    default_model_id = "claude-sonnet-5-5"
    health_check_model_id = "claude-haiku-5-5"

    # API key acquisition information. Access and key creation are documented by
    # the AmSC; this points there rather than repeating steps that may change.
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
    # A LiteLLM proxy: requests carry the acting identity so the gateway's
    # spend logs book each call to a person, not to the deployment's key.
    gateway = "litellm"
    supports_native_structured_output = True  # proxies to models with native json_schema support

    @classmethod
    def vendor_for(cls, model_id: str) -> str | None:
        """The MAG vendor *model_id* pins with its ``@<vendor>`` suffix, or ``None``.

        Args:
            model_id: The model identifier MAG serves, bare or suffixed.

        Returns:
            The suffix when it is one of :data:`MAG_VENDORS`; ``None`` for a bare
            id, whose upstream MAG chooses.
        """
        _, sep, vendor = model_id.rpartition("@")
        if not sep:
            return None
        vendor = vendor.strip().lower()
        return vendor if vendor in MAG_VENDORS else None

    @classmethod
    def request_headers(cls, model_id: str) -> dict[str, str]:
        """Name the vendor a suffixed *model_id* pins in MAG's routing header.

        A bare id sends no header and is left to MAG's own routing.

        Args:
            model_id: The model identifier MAG serves, bare or suffixed.

        Returns:
            ``{"X-AmSC-MAG-Provider": <vendor>}``, or an empty mapping.
        """
        vendor = cls.vendor_for(model_id)
        return {MAG_PROVIDER_HEADER: vendor} if vendor else {}

    @classmethod
    def accepts_temperature(cls, model_id: str) -> bool:
        """Whether a request for *model_id* carries the caller's temperature.

        The gateway fronts reasoning models (GPT-6, Claude 5.5) that refuse every
        temperature but their default, and may front a new model before this
        adapter knows its rules, so no request to it carries one and every
        model samples at its default.

        Args:
            model_id: The bare model identifier the gateway serves.

        Returns:
            False for every model.
        """
        return False

    # execute_completion / check_health and the text-embedding pair are inherited
    # from LiteLLMEmbeddingDelegatingProvider.
