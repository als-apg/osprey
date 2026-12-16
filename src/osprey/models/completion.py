"""Direct Chat Completion Interface for Multi-Provider LLM Access.

Provides immediate access to LLM model inference across multiple providers via LiteLLM.
This module handles direct chat completion requests with support for advanced features
like extended thinking, structured outputs, and automatic TypedDict to Pydantic
model conversion.

Key capabilities include:
- Direct inference access via LiteLLM (100+ providers)
- Extended thinking support for Anthropic and Google models
- Structured output generation with Pydantic models or TypedDict
- Automatic TypedDict to Pydantic conversion for seamless integration
- HTTP proxy support via standard environment variables

.. seealso::
   :func:`get_chat_completion` : Main chat completion interface
   :mod:`osprey_connectors.config` : Provider configuration management
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, Field, create_model

from osprey.models.api_keys import api_key_env_var, api_key_missing
from osprey.models.config import get_provider_config
from osprey_connectors.logger import get_logger

if TYPE_CHECKING:
    from osprey.models.messages import ChatCompletionRequest
    from osprey.models.providers.base import BaseProvider

logger = get_logger("completion")


def _is_typed_dict(cls) -> bool:
    """Check if a class is a TypedDict by examining its attributes.

    :param cls: Class to check for TypedDict characteristics
    :return: True if the class appears to be a TypedDict, False otherwise
    """
    return hasattr(cls, "__annotations__") and hasattr(cls, "__total__")


def _convert_typed_dict_to_pydantic(typed_dict_cls) -> type[BaseModel]:
    """Convert a TypedDict class to a dynamically created Pydantic BaseModel.

    :param typed_dict_cls: TypedDict class to convert to Pydantic model
    :raises ValueError: If the provided class is not a valid TypedDict
    :return: Dynamically created Pydantic BaseModel with equivalent structure
    """
    if not _is_typed_dict(typed_dict_cls):
        raise ValueError(f"Expected TypedDict, got {type(typed_dict_cls)}")

    annotations = getattr(typed_dict_cls, "__annotations__", {})

    field_definitions: dict[str, Any] = {}
    for field_name, field_type in annotations.items():
        field_definitions[field_name] = (field_type, Field(description=f"Field {field_name}"))

    model_name = f"{typed_dict_cls.__name__}Pydantic"
    pydantic_model: type[BaseModel] = create_model(model_name, **field_definitions)

    return pydantic_model


def _chat_provider_class(provider: str) -> type[BaseProvider]:
    """Return the adapter class for a provider that serves chat.

    Answered from the provider registry alone, so a refusal needs no
    ``config.yml``.

    :param provider: Provider name
    :raises ValueError: If the provider serves embeddings only, or is unknown
    :return: The provider's adapter class
    """
    # Lightweight registry (no RegistryManager dependency)
    from osprey.models.provider_registry import get_provider_registry, retired_provider_notice

    notice = retired_provider_notice(provider)
    if notice:
        raise ValueError(notice)
    registry = get_provider_registry()
    if not registry.is_chat(provider):
        raise ValueError(f"{provider} serves embeddings only")
    provider_class = registry.get_provider(provider)
    if not provider_class:
        raise ValueError(f"Unknown provider: {provider}")
    return provider_class


def get_chat_completion(
    message: str = "",
    max_tokens: int = 1024,
    model_config: dict | None = None,
    provider: str | None = None,
    model_id: str | None = None,
    budget_tokens: int | None = None,
    enable_thinking: bool = False,
    output_model: type[BaseModel] | None = None,
    base_url: str | None = None,
    provider_config: dict | None = None,
    temperature: float = 0.0,
    chat_request: ChatCompletionRequest | None = None,
    tools: list[dict] | None = None,
    tool_choice: str | dict | None = None,
    timeout: float | None = None,
    num_retries: int | None = None,
) -> str | BaseModel | list:
    """Execute direct chat completion requests across multiple AI providers via LiteLLM.

    This function provides immediate access to LLM model inference with support for
    advanced features including extended thinking, structured outputs, and automatic
    TypedDict conversion.

    :param message: Input prompt or message for the LLM model
    :param max_tokens: Maximum tokens to generate in the response
    :param model_config: Configuration dictionary with provider and model settings
    :param provider: AI provider name ('anthropic', 'google', 'openai', 'ollama', 'cborg', etc.)
    :param model_id: Specific model identifier recognized by the provider
    :param budget_tokens: Thinking budget for Anthropic/Google extended reasoning
    :param enable_thinking: Enable extended thinking capabilities where supported
    :param output_model: Pydantic model or TypedDict for structured output validation
    :param base_url: Custom API endpoint, required for Ollama and CBORG providers
    :param provider_config: Optional provider configuration dict with api_key, base_url,
        extra_body, etc.
    :param temperature: Sampling temperature (0.0-2.0)
    :param timeout: Seconds the request may take; ``None`` leaves the provider's own bound
    :param num_retries: Retries on a transient failure; ``None`` keeps the default of two
    :raises ValueError: If required provider, model_id, api_key, or base_url are missing,
        if the provider is unknown, or if it serves embeddings only
    :return: Model response (str, Pydantic model, or list of content blocks for thinking)

    Examples:
        Simple text completion::

            >>> from osprey.models import get_chat_completion
            >>> response = get_chat_completion(
            ...     message="Explain quantum computing",
            ...     provider="anthropic",
            ...     model_id="claude-sonnet-4",
            ... )

        Structured output::

            >>> from pydantic import BaseModel
            >>> class Result(BaseModel):
            ...     summary: str
            ...     confidence: float
            >>>
            >>> result = get_chat_completion(
            ...     message="Analyze this data",
            ...     provider="openai",
            ...     model_id="gpt-4o",
            ...     output_model=Result
            ... )
    """
    # Validate message / chat_request exclusivity
    if message and chat_request is not None:
        raise ValueError("Cannot pass both 'message' and 'chat_request'")
    if not message and chat_request is None:
        raise ValueError("Must pass either 'message' or 'chat_request'")

    # Mutual exclusion: tools and output_model cannot coexist
    if tools is not None and output_model is not None:
        raise ValueError("Cannot pass both 'tools' and 'output_model'")

    # Handle TypedDict to Pydantic conversion
    is_typed_dict_output = False
    if output_model is not None and _is_typed_dict(output_model):
        is_typed_dict_output = True
        output_model = _convert_typed_dict_to_pydantic(output_model)

    # Configuration setup
    if model_config is not None:
        provider = model_config.get("provider", provider)
        if not provider:
            raise ValueError("Provider must be specified either directly or via model_config")
        provider_class = _chat_provider_class(provider)
        model_id = model_config.get("model_id", model_id)
        max_tokens = model_config.get("max_tokens", max_tokens)
        if provider_config is None:
            provider_config = get_provider_config(provider)
        base_url = provider_config.get("base_url", base_url)
        api_key = provider_config.get("api_key")
    else:
        if not provider:
            raise ValueError("Provider must be specified either directly or via model_config")
        provider_class = _chat_provider_class(provider)
        if provider_config is None:
            provider_config = get_provider_config(provider)
        if not model_id:
            model_id = provider_config.get("default_model_id")
        if base_url is None:
            base_url = provider_config.get("base_url")
        api_key = provider_config.get("api_key")

    # Resolve before validating: a provider may supply its own endpoint from an
    # env override or its declared default_base_url, and rejecting the call for a
    # "missing" base_url it was about to fill in makes that default unreachable.
    # Checking the raw config value instead is only correct while some other
    # source happens to set it — which is how this stayed invisible until an env
    # override was removed.
    base_url = provider_class.effective_base_url(base_url)

    # Validate requirements using provider metadata. Lazy import: importing this
    # module loads no provider module.
    from osprey.models.providers.base import declares

    # An unset `${VAR}` reaches here as the literal placeholder, which is no key:
    # refused here, by name, so nothing is sent to the provider.
    if declares(provider_class, "requires_api_key") and api_key_missing(api_key):
        env_var = api_key_env_var(provider, api_key)
        raise ValueError(
            f"API key required for {provider}" + (f": {env_var} is not set" if env_var else "")
        )
    if declares(provider_class, "requires_base_url") and not base_url:
        raise ValueError(f"Base URL required for {provider}")
    if not model_id:
        raise ValueError(f"Model ID required for {provider}")

    # Execute completion using provider adapter (LiteLLM handles proxy via env vars)
    provider_instance = provider_class()

    completion_kwargs: dict[str, Any] = {
        "enable_thinking": enable_thinking,
        "budget_tokens": budget_tokens,
        "output_format": output_model,
        "is_typed_dict_output": is_typed_dict_output,
        "chat_request": chat_request,
        "tools": tools,
        "tool_choice": tool_choice,
    }
    if timeout is not None:
        completion_kwargs["timeout"] = timeout
    if num_retries is not None:
        completion_kwargs["num_retries"] = num_retries
    if provider_config and isinstance(provider_config.get("extra_body"), dict):
        completion_kwargs["extra_body"] = dict(provider_config["extra_body"])

    result = provider_instance.execute_completion(
        message=message,
        model_id=model_id,
        api_key=api_key,
        base_url=base_url,
        max_tokens=max_tokens,
        temperature=temperature,
        **completion_kwargs,
    )

    # Log API call for transparency and debugging
    from osprey.models.logging import log_api_call

    log_message = chat_request.to_single_string() if chat_request is not None else message

    log_api_call(
        message=log_message,
        result=result,
        provider=provider,
        model_id=model_id,
        max_tokens=max_tokens,
        temperature=temperature,
        enable_thinking=enable_thinking,
        budget_tokens=budget_tokens,
        output_model=output_model,
    )

    return result


async def aget_chat_completion(**kwargs) -> str | BaseModel | list:
    """Async wrapper — runs ``get_chat_completion`` in a thread executor.

    Accepts the same keyword arguments as :func:`get_chat_completion`.
    Useful from ``async def`` routes (FastAPI, MCP tools) that need LLM access
    without blocking the event loop.
    """
    import asyncio

    return await asyncio.to_thread(get_chat_completion, **kwargs)
