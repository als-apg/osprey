"""Provider adapter for the American Science Cloud Model Access Gateway (AmSC MAG).

MAG is a LiteLLM proxy that serves models from several vendors through one
OpenAI-compatible endpoint, ``https://mag.genesis.americansciencecloud.org/v1``.
It replaces the retired AmSC i2 service (provider ``amsc-i2``). Calls go
through LiteLLM, like the other OpenAI-compatible gateways.

Most models are available from more than one cloud. A bare model id
(``claude-sonnet-5-5``) lets MAG choose the cloud; a vendor suffix
(``claude-sonnet-5-5@amazon``) picks one. The id goes upstream as written, and
MAG reads the cloud from the suffix, so the adapter needs no routing logic. A
pinned cloud must be one the caller's project holds an allocation for, or MAG
answers 403.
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
    "check_litellm_embedding_health",
    "check_litellm_health",
    "execute_litellm_completion",
    "execute_litellm_embedding",
]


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
    # How health checks reach MAG without paying for a model call: they request
    # MAG's model list (GET /v1/models, key sent as "Authorization: Bearer
    # <key>") and check that the model is in it. Without this setting they send
    # a short chat request instead, which MAG bills.
    models_probe = "bearer"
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
    def accepts_temperature(cls, model_id: str) -> bool:
        """Return False for every model, so no request sets a temperature.

        MAG serves reasoning models (GPT-6, Claude 5.5) that reject a
        non-default temperature, and it can add models this adapter does not
        know. Leaving temperature out is always safe.
        """
        return False

    # execute_completion / check_health and the text-embedding pair are inherited
    # from LiteLLMEmbeddingDelegatingProvider.
