"""LiteLLM Adapter for Unified Provider Access.

This module provides a unified interface to 100+ LLM providers through LiteLLM,
replacing Osprey's custom provider implementations with a single adapter layer.

Key features:
- Model name mapping using provider-declared attributes (litellm_prefix, is_openai_compatible)
- Structured output routing via the provider-declared supports_native_structured_output
  flag, falling back to LiteLLM's supports_response_schema() when the flag is None
- Extended thinking support via LiteLLM's standardized interface
- HTTP proxy configuration
- Health check utilities

Provider Integration:
    Providers declare their LiteLLM routing behavior via class attributes:
    - litellm_prefix: The LiteLLM prefix (e.g., "anthropic", "gemini")
    - is_openai_compatible: True for OpenAI-compatible endpoints (CBORG, vLLM, etc.)
    - supports_native_structured_output: True=native json_schema, False=prompt fallback, None=auto-detect
    - max_tokens_param: the request parameter that carries the output-token cap (max_tokens)
    - accepts_temperature(model_id): whether a request for that model carries the caller's temperature

    This prefers provider-declared attributes over the hardcoded fallback maps and allows custom providers to integrate
    without modifying this adapter.
"""

import json
import warnings
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import osprey._litellm_env  # noqa: F401 -- sets LiteLLM's import-time environment

# isort: split
import litellm
from pydantic import BaseModel, ValidationError

from osprey.models.messages import parse_data_url
from osprey.models.spend_attribution import (
    LITELLM_GATEWAY,
    TAGS_HEADER,
    attribution_tags,
)
from osprey_connectors.identity import acting_identity
from osprey_connectors.logger import get_logger

from .base import KEYLESS_API_KEY_PLACEHOLDER, declares
from .health import HealthResult, failure_reason

if TYPE_CHECKING:
    from .base import BaseProvider

# Suppress LiteLLM's verbose logging
litellm.set_verbose = False
litellm.suppress_debug_info = True

# Suppress Pydantic serialization warnings from LiteLLM
# These occur with vLLM/OpenAI-compatible providers that return fewer fields
# than LiteLLM's response models expect (harmless - response is still valid)
warnings.filterwarnings(
    "ignore",
    message="Pydantic serializer warnings:",
    category=UserWarning,
    module="pydantic.main",
)

logger = get_logger("litellm_adapter")

# Max characters of an error or response string to surface in user-facing messages.
_ERR_SNIPPET = 200


def get_litellm_model_name(
    provider: str,
    model_id: str,
    base_url: str | None = None,  # noqa: ARG001 - routing is decided by the adapter's compatibility flag and its litellm prefix
    provider_class: "type[BaseProvider] | None" = None,
) -> str:
    """Map Osprey provider/model to LiteLLM model string.

    LiteLLM uses a prefix/model format to identify providers:
    - anthropic/claude-sonnet-4 for Anthropic
    - gemini/gemini-2.0-flash for Google
    - ollama/llama3.1:8b for Ollama
    - openai/{model} with api_base for OpenAI-compatible endpoints

    This function reads provider-declared attributes (litellm_prefix, is_openai_compatible)
    to determine the correct routing, preferring them over the hardcoded fallback maps below.

    :param provider: Osprey provider name
    :param model_id: Model identifier
    :param base_url: Custom API endpoint URL (for OpenAI-compatible providers)
    :param provider_class: Optional provider class with LiteLLM configuration attributes
    :return: LiteLLM-formatted model string
    """
    if provider_class is None:
        # Lazy import avoids an import cycle: provider_registry imports provider
        # modules, which import this adapter. Resolving the class here makes routing
        # driven by provider-declared attributes instead of the hardcoded maps below.
        from osprey.models.provider_registry import get_provider_registry

        provider_class = get_provider_registry().get_provider(provider)

    # If provider class is available, use its declared attributes
    if provider_class is not None:
        # OpenAI-compatible providers use openai/ prefix with custom api_base
        if getattr(provider_class, "is_openai_compatible", False):
            return f"openai/{model_id}"

        # Use provider-declared LiteLLM prefix
        litellm_prefix = getattr(provider_class, "litellm_prefix", None)
        if litellm_prefix is not None:
            # Empty string means no prefix (like OpenAI native)
            if litellm_prefix == "":
                return model_id
            return f"{litellm_prefix}/{model_id}"

    # Last-resort fallback for providers the registry can't resolve (unregistered
    # names that have no provider class). Registered providers are routed above via
    # their declared attributes, so these maps never drive normal routing.
    _fallback_prefixes = {
        "anthropic": "anthropic",
        "google": "gemini",
        "openai": "openai",
        "ollama": "ollama",
    }
    _openai_compatible = {"cborg", "stanford", "argo", "vllm", "amsc-mag", "als-apg", "ds4"}

    if provider in _openai_compatible:
        return f"openai/{model_id}"

    prefix = _fallback_prefixes.get(provider)
    if prefix is not None:
        if prefix == "":
            return model_id
        return f"{prefix}/{model_id}"

    # Unknown provider - use provider name as prefix (LiteLLM's default behavior)
    logger.debug(f"Provider '{provider}' using default LiteLLM routing: {provider}/{model_id}")
    return f"{provider}/{model_id}"


def _provider_gateway(provider: str) -> str | None:
    """The gateway kind the provider adapter declares, or ``None``.

    Read from the registered adapter class (``gateway`` attribute) so the SDK
    path and the agent's launch paths agree on which providers are LiteLLM
    proxies. An unregistered name is a direct provider for this purpose.
    """
    from osprey.models.provider_registry import get_provider_registry

    try:
        provider_class = get_provider_registry().get_provider(provider)
    except Exception:  # unknown provider: attribute nothing
        return None
    return getattr(provider_class, "gateway", None)


def _max_tokens_param(provider: str) -> str:
    """The request parameter that carries the output-token cap for *provider*.

    Read from the registered adapter class (``max_tokens_param``), so the
    completion and the health probe send the same parameter. An unregistered
    name sends ``max_tokens``, which LiteLLM maps for every route it knows.
    """
    # Lazy import avoids an import cycle: provider_registry imports provider
    # modules, which import this adapter.
    from osprey.models.provider_registry import get_provider_registry

    provider_class = get_provider_registry().get_provider(provider)
    return getattr(provider_class, "max_tokens_param", "max_tokens")


def _accepts_temperature(provider: str, model_id: str) -> bool:
    """Whether a request to *provider* for *model_id* carries the caller's temperature.

    Asked of the registered adapter class. An unregistered name sends the
    temperature, which LiteLLM maps per route.
    """
    from osprey.models.provider_registry import get_provider_registry

    provider_class = get_provider_registry().get_provider(provider)
    return provider_class is None or provider_class.accepts_temperature(model_id)


def _request_headers(provider: str, model_id: str) -> dict[str, str]:
    """The extra headers *provider*'s adapter class declares for *model_id*.

    Asked of the registered adapter class (``request_headers``). An unregistered
    name sends none.
    """
    from osprey.models.provider_registry import get_provider_registry

    provider_class = get_provider_registry().get_provider(provider)
    if provider_class is None:
        return {}
    return dict(provider_class.request_headers(model_id))


def execute_litellm_completion(
    provider: str,
    message: str,
    model_id: str,
    api_key: str | None,
    base_url: str | None,
    max_tokens: int = 1024,
    temperature: float = 0.0,
    **kwargs,
) -> str | BaseModel | list | dict:
    """Execute chat completion using LiteLLM.

    This is the core completion function that handles all provider-specific
    details through LiteLLM's unified interface.

    :param provider: Osprey provider name
    :param message: User message
    :param model_id: Model identifier
    :param api_key: API key for authentication
    :param base_url: Custom API endpoint URL
    :param max_tokens: Maximum tokens to generate
    :param temperature: Sampling temperature (not sent for a model the provider's
        accepts_temperature answers False for)
    :param kwargs: Additional arguments (enable_thinking, budget_tokens, output_format, etc.)
    :return: Response text, Pydantic model instance, dict for a TypedDict output, or list
        of content blocks
    """
    # Pop chat_request and tools from kwargs (passed through from get_chat_completion)
    chat_request = kwargs.pop("chat_request", None)
    tools = kwargs.pop("tools", None)
    tool_choice = kwargs.pop("tool_choice", None)
    timeout = kwargs.pop("timeout", None)
    num_retries = kwargs.pop("num_retries", None)

    # Get LiteLLM model name
    litellm_model = get_litellm_model_name(provider, model_id, base_url)

    # Build completion kwargs
    if chat_request is not None:
        messages = chat_request.to_litellm_messages(provider=provider)
    else:
        messages = [{"role": "user", "content": message}]

    completion_kwargs: dict[str, Any] = {
        "model": litellm_model,
        "messages": messages,
        _max_tokens_param(provider): max_tokens,
    }
    if _accepts_temperature(provider, model_id):
        completion_kwargs["temperature"] = temperature

    extra_body = kwargs.get("extra_body")
    if isinstance(extra_body, dict) and extra_body:
        completion_kwargs["extra_body"] = dict(extra_body)

    # Set API key
    if api_key:
        completion_kwargs["api_key"] = api_key

    # Set base URL for OpenAI-compatible providers
    if base_url:
        completion_kwargs["api_base"] = base_url

    # Add tools if provided
    if tools is not None:
        completion_kwargs["tools"] = tools
        completion_kwargs["tool_choice"] = tool_choice if tool_choice is not None else "auto"

    # HTTP proxy needs no handling here: LiteLLM honors the standard
    # HTTP_PROXY / HTTPS_PROXY environment variables automatically.

    # Spend attribution: on a LiteLLM-fronted provider, book this call to the
    # acting identity (OpenAI `user` field) and tag it like the agent's own
    # requests, so the gateway's spend logs see one caller on both paths.
    if _provider_gateway(provider) == LITELLM_GATEWAY:
        completion_kwargs["user"] = acting_identity()
        completion_kwargs["extra_headers"] = {TAGS_HEADER: attribution_tags()}

    # Headers the provider routes on (a gateway that picks its upstream from a
    # header of its own), set last so the adapter's value always wins.
    routing_headers = _request_headers(provider, model_id)
    if routing_headers:
        completion_kwargs["extra_headers"] = {
            **completion_kwargs.get("extra_headers", {}),
            **routing_headers,
        }

    # Handle extended thinking
    enable_thinking = kwargs.get("enable_thinking", False)
    budget_tokens = kwargs.get("budget_tokens")

    if enable_thinking and budget_tokens is not None:
        if budget_tokens >= max_tokens:
            raise ValueError("budget_tokens must be less than max_tokens")

        if provider == "anthropic":
            # Anthropic extended thinking
            completion_kwargs["thinking"] = {"type": "enabled", "budget_tokens": budget_tokens}
        elif provider == "google":
            # Google thinking config - handled differently
            # LiteLLM passes this through to the Google API
            completion_kwargs["thinking_config"] = {"thinking_budget": budget_tokens}

    # A caller's own bound and retry count are sent only when given; otherwise
    # transient errors (5xx, connection) are retried twice with short backoff.
    if timeout is not None:
        completion_kwargs["timeout"] = timeout
    if num_retries is not None:
        completion_kwargs["num_retries"] = num_retries
    completion_kwargs.setdefault("num_retries", 2)

    # Handle structured output
    output_format = kwargs.get("output_format")
    is_typed_dict_output = kwargs.get("is_typed_dict_output", False)

    if output_format is not None and tools is not None:
        raise ValueError("Cannot use both 'tools' and 'output_format' simultaneously")

    if output_format is not None:
        return _handle_structured_output(
            provider=provider,
            model_id=model_id,
            litellm_model=litellm_model,
            message=message,
            completion_kwargs=completion_kwargs,
            output_format=output_format,
            is_typed_dict_output=is_typed_dict_output,
            chat_request=chat_request,
        )

    # Ollama: Use direct API to bypass LiteLLM bug #15463 with thinking models
    if provider == "ollama":
        return _execute_ollama_completion(
            model_id=model_id,
            messages=messages,
            base_url=completion_kwargs.get("api_base", "http://localhost:11434"),
            max_tokens=max_tokens,
            timeout=timeout,
        )

    # Regular text completion
    response = litellm.completion(**completion_kwargs)

    # Handle extended thinking response (returns content blocks)
    if (
        enable_thinking
        and budget_tokens is not None
        and provider == "anthropic"
        and hasattr(response, "choices")
        and response.choices
    ):
        choice = response.choices[0]
        if hasattr(choice.message, "content") and isinstance(choice.message.content, list):
            return choice.message.content

    # Handle tool call responses
    if hasattr(response, "choices") and response.choices:
        message = response.choices[0].message
        if hasattr(message, "tool_calls") and message.tool_calls:
            return [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.function.name,
                        "arguments": tc.function.arguments,
                    },
                }
                for tc in message.tool_calls
            ]

    # Extract text from response
    if hasattr(response, "choices") and response.choices:
        return response.choices[0].message.content or ""

    return ""


def _handle_structured_output(
    provider: str,
    model_id: str,
    litellm_model: str,
    message: str,
    completion_kwargs: dict[str, Any],
    output_format: type[BaseModel],
    is_typed_dict_output: bool,
    chat_request=None,
) -> BaseModel | dict:
    """Handle structured output generation.

    Uses native JSON schema support for providers that support it,
    falls back to prompt-based approach for others.

    :param provider: Provider name
    :param model_id: Model identifier
    :param litellm_model: LiteLLM-formatted model name
    :param message: Original message
    :param completion_kwargs: Base completion kwargs
    :param output_format: Pydantic model for output validation
    :param is_typed_dict_output: Whether to convert result to dict
    :param chat_request: Optional ChatCompletionRequest (preserves multi-turn messages)
    :return: Validated Pydantic model instance or dict
    """
    # Ollama: Use direct API to bypass LiteLLM bug #15463 with thinking models
    if provider == "ollama":
        if chat_request is not None:
            # The direct structured call sends one user string; a chat request's
            # system turn and image parts would be dropped without a word.
            raise ValueError(
                "ollama structured output takes a single message; chat_request is not supported"
            )
        base_url = completion_kwargs.get("api_base", "http://localhost:11434")
        max_tokens = completion_kwargs.get("max_tokens", 1024)
        return _execute_ollama_structured_output(
            model_id=model_id,
            message=message,
            output_format=output_format,
            base_url=base_url,
            max_tokens=max_tokens,
            is_typed_dict_output=is_typed_dict_output,
            timeout=completion_kwargs.get("timeout"),
        )

    schema = output_format.model_json_schema()

    # Check if model supports native structured outputs using LiteLLM's detection
    supports_native = _supports_native_structured_output(litellm_model, provider)

    if supports_native:
        # Use LiteLLM's native structured output support
        completion_kwargs["response_format"] = {
            "type": "json_schema",
            "json_schema": {"name": output_format.__name__, "schema": schema},
        }
        # Only rebuild messages when chat_request is not providing them
        if chat_request is None:
            completion_kwargs["messages"] = [{"role": "user", "content": message}]

    else:
        # Prompt-based fallback for models without native support
        schema_instruction = "\n\n" + schema_instruction_for(schema)

        if chat_request is not None:
            # Append schema instruction to the last user message
            msgs = completion_kwargs["messages"]
            for i in range(len(msgs) - 1, -1, -1):
                if msgs[i]["role"] == "user":
                    content = msgs[i]["content"]
                    # List content (cache blocks, image parts): the instruction joins
                    # the last text part, or becomes one when there is none.
                    if isinstance(content, list):
                        text_parts = [p for p in content if p.get("type") == "text"]
                        if text_parts:
                            text_parts[-1]["text"] += schema_instruction
                        else:
                            content.append({"type": "text", "text": schema_instruction})
                    else:
                        msgs[i]["content"] = content + schema_instruction
                    break
        else:
            structured_message = f"{message}{schema_instruction}"
            completion_kwargs["messages"] = [{"role": "user", "content": structured_message}]

    # Both paths clean the reply: markdown fences, and Python-style booleans that
    # some models return even under native structured output.
    return _structured_reply(
        lambda: litellm.completion(**completion_kwargs).choices[0].message.content or "",
        output_format,
        source=provider,
        clean=_clean_json_response,
        is_typed_dict_output=is_typed_dict_output,
    )


def _supports_native_structured_output(litellm_model: str, provider: str) -> bool:
    """Decide whether to use native response_format json_schema for *provider*.

    Reads the provider class's ``supports_native_structured_output`` flag:
      - True/False  -> use it directly (explicit assertion)
      - None        -> defer to litellm.supports_response_schema(litellm_model)

    :param litellm_model: LiteLLM-formatted model string (e.g. "anthropic/claude-sonnet-4")
    :param provider: Osprey provider name
    :return: True if native structured output should be used
    """
    # Lazy import avoids an import cycle: provider_registry imports provider
    # modules, which import this adapter.
    from osprey.models.provider_registry import get_provider_registry

    provider_class = get_provider_registry().get_provider(provider)
    if provider_class is not None and provider_class.supports_native_structured_output is not None:
        return provider_class.supports_native_structured_output

    try:
        return litellm.supports_response_schema(model=litellm_model)
    except Exception:
        return False


def schema_instruction_for(schema: dict[str, Any]) -> str:
    """The instruction a prompt-fallback request appends to ask for *schema*.

    The schema is shown so the model knows the fields and their types, and the
    instruction says the reply is an instance of it: a model shown a bare
    schema and told to "match" it can answer with the schema itself, its
    values tucked under ``properties``.
    """
    fields = ", ".join(schema.get("properties", {})) or "(none)"
    return (
        "You must respond with valid JSON: one object that is an INSTANCE of the "
        "schema below, "
        f"not the schema itself: its top-level keys are the field names ({fields}), "
        "each holding that field's value.\n"
        f"{json.dumps(schema, indent=2)}\n\n"
        "Respond ONLY with the JSON object, no additional text or markdown formatting."
    )


class StructuredReplySchemaEchoError(ValueError):
    """A structured reply repeated the schema's shape instead of an instance of it.

    Its message starts like every other unparsed structured reply
    (``Failed to parse structured output from <source>``), so a caller that
    matches that prefix treats it the same way.
    """


#: Top-level keys of a JSON schema that are never a field of an instance.
_SCHEMA_ECHO_KEY = "properties"
_SCHEMA_ECHO_PAIR = frozenset({"type", "title"})


def _schema_echo(text: str, output_format: type[BaseModel]) -> str | None:
    """Name the schema keys *text* repeats at its top level, or ``None``.

    A reply shaped like the schema -- a top-level ``properties``, or a
    ``type``/``title`` pair -- that the model does not itself define as fields
    would otherwise validate: unknown keys are ignored, so a model whose fields
    are all optional comes back with every field unset.
    """
    try:
        data = json.loads(text, strict=False)
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict):
        return None
    defined: set[str] = set()
    for name, field in output_format.model_fields.items():
        defined.add(name)
        if field.alias:
            defined.add(field.alias)
    undefined = set(data) - defined
    if _SCHEMA_ECHO_KEY in undefined:
        return _SCHEMA_ECHO_KEY
    if undefined >= _SCHEMA_ECHO_PAIR:
        return "/".join(sorted(_SCHEMA_ECHO_PAIR))
    return None


#: How many replies a structured request is given. A model samples a reply
#: that is not the JSON it was asked for on some fraction of calls, so one
#: bad reply is asked past; a second is reported, so a caller never waits on
#: more than two replies for one answer.
_STRUCTURED_REPLY_ASKS = 2


def _parse_structured_reply(text: str, output_format: type[BaseModel]) -> BaseModel:
    """Validate a structured reply against *output_format* in JSON mode.

    A model may put a raw control character (a newline, a tab) inside a JSON
    string. The strict parser refuses that, but it carries no ambiguity, so the
    text is read with control characters allowed and re-serialised. Validation
    stays in JSON mode so the model validates exactly as a clean reply would.

    :param text: Reply text, already cleaned by the caller's cleaner
    :param output_format: Pydantic model the reply must become
    :return: Validated model instance
    :raises ValidationError: The reply is not JSON, or breaks the schema
    :raises StructuredReplySchemaEchoError: The reply repeats the schema's shape
    """
    echo = _schema_echo(text, output_format)
    if echo is not None:
        raise StructuredReplySchemaEchoError(
            f"the reply is the schema's shape (top-level {echo!r}), not an instance of it"
        )
    try:
        return output_format.model_validate_json(text)
    except ValidationError as error:
        if not any(item["type"] == "json_invalid" for item in error.errors()):
            raise
        try:
            data = json.loads(text, strict=False)
        except json.JSONDecodeError:
            raise error from None
        return output_format.model_validate_json(json.dumps(data))


def _structured_reply(
    ask: Callable[[], str],
    output_format: type[BaseModel],
    *,
    source: str,
    clean: Callable[[str], str] | None = None,
    is_typed_dict_output: bool = False,
    snippet: int = _ERR_SNIPPET,
) -> BaseModel | dict:
    """Ask for a structured reply and turn it into *output_format*.

    A reply that does not become the model is asked for once more. The second
    ask sends the identical request, because a re-phrased one would make which
    reply parsed a part of the answer. Only a reply that does not become the
    model is asked past; a request that fails is raised as it comes.

    :param ask: Sends the request and returns the reply text
    :param output_format: Pydantic model the reply must become
    :param source: Provider name used in the error message
    :param clean: The provider's reply cleaner, applied before parsing
    :param is_typed_dict_output: Whether to return the model as a dict
    :param snippet: Characters of the reply quoted in the error message
    :return: Validated model instance or dict
    :raises ValueError: The reply does not become the model
    :raises StructuredReplySchemaEchoError: Both replies repeated the schema's shape
    """
    for attempt in range(1, _STRUCTURED_REPLY_ASKS + 1):
        text = ask()
        if clean is not None:
            text = clean(text)
        try:
            result = _parse_structured_reply(text, output_format)
        except ValueError as error:
            if attempt == _STRUCTURED_REPLY_ASKS:
                failure = (
                    StructuredReplySchemaEchoError
                    if isinstance(error, StructuredReplySchemaEchoError)
                    else ValueError
                )
                raise failure(
                    f"Failed to parse structured output from {source}: {error}\n"
                    f"Response: {text[:snippet]}"
                ) from error
            logger.warning(
                "%s: structured reply did not parse, asking once more: %s", source, error
            )
            continue
        if is_typed_dict_output and hasattr(result, "model_dump"):
            return result.model_dump()
        return result
    raise AssertionError("unreachable: the loop returns or raises")  # pragma: no cover


def _clean_json_response(text: str) -> str:
    """Clean markdown code blocks and fix common JSON issues from LLM response.

    :param text: Raw response text
    :return: Cleaned JSON string
    """
    import re

    text = text.strip()

    if text.startswith("```json"):
        text = text[7:]
    elif text.startswith("```"):
        text = text[3:]

    text = text.removesuffix("```")

    text = text.strip()

    # Fix Python-style booleans (True/False) to JSON-style (true/false)
    # Only replace when they appear as values (after : or ,) not inside strings
    # Use word boundaries to avoid replacing inside strings
    text = re.sub(r":\s*True\b", ": true", text)
    text = re.sub(r":\s*False\b", ": false", text)
    text = re.sub(r",\s*True\b", ", true", text)
    return re.sub(r",\s*False\b", ", false", text)


#: Seconds a direct Ollama request may take when the caller gives no timeout.
_OLLAMA_DEFAULT_TIMEOUT = 120.0


def _ollama_chat_messages(messages: list[dict]) -> tuple[list[dict], bool]:
    """Convert LiteLLM chat messages to Ollama ``/api/chat`` messages.

    List content becomes one string of its text parts joined by newlines, and
    its image parts move to the message's ``images`` list as base64 payloads.
    New dicts are built, so the caller's messages are never edited.

    :param messages: LiteLLM ``{role, content, ...}`` message dicts
    :return: ``(ollama_messages, has_images)``
    :raises ValueError: If an image part is not a base64 data URL, or a part
        has a type other than ``text`` or ``image_url``
    """
    converted: list[dict] = []
    has_images = False
    for message in messages:
        content = message.get("content")
        if not isinstance(content, list):
            converted.append(dict(message))
            continue
        texts: list[str] = []
        images: list[str] = []
        for part in content:
            part_type = part.get("type")
            if part_type == "text":
                texts.append(str(part.get("text", "")))
            elif part_type == "image_url":
                image_url = part.get("image_url")
                url = image_url.get("url") if isinstance(image_url, dict) else image_url
                _, _, b64 = parse_data_url(url if isinstance(url, str) else "")
                images.append(b64)
            else:
                raise ValueError(f"ollama cannot send a content part of type {part_type!r}")
        out = {k: v for k, v in message.items() if k != "content"}
        out["content"] = "\n".join(texts)
        if images:
            out["images"] = images
            has_images = True
        converted.append(out)
    return converted, has_images


def _execute_ollama_completion(
    model_id: str,
    messages: list[dict],
    base_url: str,
    max_tokens: int,
    timeout: float | None = None,
) -> str:
    """Direct Ollama API call for text completion.

    Bypasses LiteLLM's response handling which has a bug with thinking models
    (LiteLLM issue #15463). The Ollama API correctly returns content even when
    the model includes a 'thinking' field, but LiteLLM fails to extract it.

    :param model_id: Ollama model identifier
    :param messages: Full chat-message list ({role, content} dicts) — system,
        user, assistant turns are all preserved. Earlier versions of this
        function took a single user-message string and silently dropped any
        system prompt that callers built via ``chat_request`` — this caused
        every multi-turn / system-prompted ollama call to receive an empty
        prompt and hallucinate.
        List content is sent as joined text plus base64 ``images``.
    :param base_url: Ollama server URL
    :param max_tokens: Maximum tokens to generate
    :param timeout: Seconds the request may take; ``None`` means 120
    :return: Response text
    :raises ValueError: If an image part is not a base64 data URL
    """
    import httpx

    url = f"{base_url.rstrip('/')}/api/chat"
    ollama_messages, has_images = _ollama_chat_messages(messages)

    # Thinking models (like gpt-oss) need extra tokens for the thinking phase
    # Ensure minimum of 100 tokens to avoid truncation during thinking
    effective_max_tokens = max(max_tokens, 100)

    body: dict[str, Any] = {
        "model": model_id,
        "messages": ollama_messages,
        "stream": False,
        "options": {"num_predict": effective_max_tokens},
    }
    # A vision request skips the thinking phase, which would spend the token
    # budget before any caption text is produced.
    if has_images:
        body["think"] = False

    response = httpx.post(
        url,
        json=body,
        timeout=_OLLAMA_DEFAULT_TIMEOUT if timeout is None else timeout,
    )
    response.raise_for_status()

    # Extract content - works correctly even with thinking field present
    data = response.json()
    content: str = data["message"]["content"]
    return content


def _execute_ollama_structured_output(
    model_id: str,
    message: str,
    output_format: type[BaseModel],
    base_url: str,
    max_tokens: int,
    is_typed_dict_output: bool = False,
    timeout: float | None = None,
) -> BaseModel | dict:
    """Direct Ollama API call for structured output.

    Bypasses LiteLLM's response handling which has a bug with thinking models
    (LiteLLM issue #15463). The Ollama API correctly returns content even when
    the model includes a 'thinking' field, but LiteLLM fails to extract it.

    :param model_id: Ollama model identifier
    :param message: User message
    :param output_format: Pydantic model for output validation
    :param base_url: Ollama server URL
    :param max_tokens: Maximum tokens to generate
    :param is_typed_dict_output: Whether to convert result to dict
    :param timeout: Seconds each request may take; ``None`` means 120
    :return: Validated Pydantic model instance or dict
    """
    import httpx

    request_timeout = _OLLAMA_DEFAULT_TIMEOUT if timeout is None else timeout

    schema = output_format.model_json_schema()

    # Build prompt with schema instruction
    structured_message = f"{message}\n\n{schema_instruction_for(schema)}"

    def ask() -> str:
        # Direct Ollama API call - bypasses LiteLLM's broken response handling
        response = httpx.post(
            f"{base_url.rstrip('/')}/api/chat",
            json={
                "model": model_id,
                "messages": [{"role": "user", "content": structured_message}],
                "stream": False,
                "format": "json",
                "options": {"num_predict": max_tokens},
            },
            timeout=request_timeout,
        )
        response.raise_for_status()

        # Extract content - works correctly even with thinking field present
        data = response.json()
        content: str = data["message"]["content"]
        return content

    return _structured_reply(
        ask, output_format, source="Ollama", is_typed_dict_output=is_typed_dict_output
    )


def _requires_api_key(provider: str) -> bool:
    """Whether *provider*'s adapter declares that it needs an API key.

    Reads the provider class's own ``requires_api_key`` attribute through the
    registry — the same declaration `models/completion.py`, `cli/web_cmd.py` and
    the production env renderer already consult. A name tuple here instead put
    every keyless adapter but one behind a refusal it does not deserve, and a
    facility's own keyless adapter behind it with no way out.

    An unknown name is assumed to need a key, which is what a name tuple did for
    every name it did not list. A known class that leaves the flag undeclared
    does not need one: an undeclared capability is not required.
    """
    # Lazy import avoids an import cycle: provider_registry imports provider
    # modules, which import this adapter.
    from osprey.models.provider_registry import get_provider_registry

    provider_class = get_provider_registry().get_provider(provider)
    if provider_class is None:
        return True
    return declares(provider_class, "requires_api_key")


def check_litellm_health(
    provider: str,
    api_key: str | None,
    base_url: str | None,
    timeout: float = 5.0,
    model_id: str | None = None,
) -> tuple[bool, str]:
    """Check provider health using LiteLLM.

    Makes a minimal API call to verify connectivity and authentication.

    :param provider: Provider name
    :param api_key: API key
    :param base_url: Custom API endpoint
    :param timeout: Request timeout
    :param model_id: Model to test with
    :return: (success, message) tuple
    """
    if not api_key:
        if _requires_api_key(provider):
            return False, "API key not set"
        # The provider declares no key is needed, but the endpoint still has to
        # be given a non-empty one — see KEYLESS_API_KEY_PLACEHOLDER.
        api_key = KEYLESS_API_KEY_PLACEHOLDER

    # Check for placeholder values
    if api_key and (api_key.startswith("${") or "YOUR_API_KEY" in api_key.upper()):
        return False, "API key not configured (placeholder value detected)"

    if not base_url:
        # The endpoint is checked the same way the key is. A provider that
        # declares requires_base_url routes openai-compatible, and one that
        # resolves no endpoint here (no default declared, nothing configured)
        # would have litellm resolve `openai/<model>` with no api_base and send
        # the call — carrying the gateway's key — to api.openai.com. The failure
        # that comes back names authentication, nowhere near its cause. Lazy
        # import: provider_registry imports the provider modules, which import
        # this adapter.
        from osprey.models.provider_registry import get_provider_registry

        provider_class = get_provider_registry().get_provider(provider)
        if provider_class is not None and declares(provider_class, "requires_base_url"):
            return False, f"Base URL required for {provider}"

    if not model_id:
        return False, "Model ID required for health check"

    litellm_model = get_litellm_model_name(provider, model_id, base_url)

    try:
        completion_kwargs: dict[str, Any] = {
            "model": litellm_model,
            "messages": [{"role": "user", "content": "Hi"}],
            # One token is not enough: reasoning models (GPT-5.x) spend it on reasoning and 400.
            _max_tokens_param(provider): 16,
            "timeout": timeout,
        }

        if api_key:
            completion_kwargs["api_key"] = api_key

        if base_url:
            completion_kwargs["api_base"] = base_url

        routing_headers = _request_headers(provider, model_id)
        if routing_headers:
            completion_kwargs["extra_headers"] = routing_headers

        _ = litellm.completion(**completion_kwargs)
        return True, "API accessible and authenticated"

    except litellm.AuthenticationError:
        return False, "Authentication failed (invalid API key)"
    except litellm.RateLimitError:
        # Rate limited = API key works
        return True, "API key valid (rate limited, but functional)"
    except litellm.NotFoundError:
        return False, f"Model '{model_id}' not found (check model ID)"
    except litellm.BadRequestError as e:
        return False, f"Bad request: {str(e)[:_ERR_SNIPPET]}"
    except litellm.Timeout:
        return False, "Request timeout"
    except litellm.APIConnectionError as e:
        return False, f"Connection failed: {str(e)[:_ERR_SNIPPET]}"
    except litellm.APIError as e:
        return False, f"API error: {str(e)[:_ERR_SNIPPET]}"
    except Exception as e:
        return False, f"Unexpected error: {str(e)[:_ERR_SNIPPET]}"


def execute_litellm_embedding(
    provider: str,
    texts: list[str],
    model_id: str | None,
    api_key: str | None = None,
    base_url: str | None = None,
    dimensions: int | None = None,
    timeout: float = 600.0,
) -> list[list[float]]:
    """Embed *texts* through LiteLLM, one vector per text, in input order.

    The model is routed like a chat model (:func:`get_litellm_model_name`), so
    an OpenAI-compatible proxy gets ``openai/<model>`` against its base URL. A
    key, base URL or dimension count that is not given is left out of the call.
    On a LiteLLM-fronted provider the call carries the acting identity, as a
    chat completion does.

    :param provider: Osprey provider name
    :param texts: Texts to embed
    :param model_id: Embedding model identifier (the adapter resolves its default)
    :param api_key: API key for authentication
    :param base_url: API endpoint URL
    :param dimensions: Output vector length, when the model takes one
    :param timeout: Request timeout in seconds
    :return: One embedding vector per input text
    :raises ValueError: When no model id is given
    :raises RuntimeError: When the call fails; the original exception is the ``__cause__``
    """
    if not texts:
        return []
    if not model_id:
        raise ValueError(
            f"No embedding model configured for provider {provider!r}: set the module's model"
        )

    embed_kwargs: dict[str, Any] = {
        "model": get_litellm_model_name(provider, model_id, base_url),
        "input": texts,
        "timeout": timeout,
    }
    if api_key:
        embed_kwargs["api_key"] = api_key
    if base_url:
        embed_kwargs["api_base"] = base_url
    if dimensions is not None:
        embed_kwargs["dimensions"] = dimensions
    if _provider_gateway(provider) == LITELLM_GATEWAY:
        embed_kwargs["user"] = acting_identity()
        embed_kwargs["extra_headers"] = {TAGS_HEADER: attribution_tags()}
    routing_headers = _request_headers(provider, model_id)
    if routing_headers:
        embed_kwargs["extra_headers"] = {**embed_kwargs.get("extra_headers", {}), **routing_headers}

    try:
        response = litellm.embedding(**embed_kwargs)
    except Exception as e:
        raise RuntimeError(f"Failed to generate embeddings with {provider}: {e}") from e
    return [item["embedding"] for item in response.data]


def check_litellm_embedding_health(
    provider: str,
    api_key: str | None,
    base_url: str | None,
    model_id: str | None = None,
    timeout: float = 10.0,
) -> HealthResult:
    """Embed one one-token text against *model_id*, answering with one typed verdict.

    Never raises for a provider failure: the exception is classified by
    :func:`~osprey.models.providers.health.failure_reason`, and anything it does
    not know is reported ``unreachable``. A missing key, endpoint or model is a
    ``config`` verdict and makes no request.

    :param provider: Osprey provider name
    :param api_key: API key for authentication
    :param base_url: API endpoint URL (already resolved by the adapter)
    :param model_id: Model to check (the adapter resolves its health-check default)
    :param timeout: Request timeout in seconds
    :return: The verdict
    """
    if not api_key and _requires_api_key(provider):
        return HealthResult(False, f"{provider} API key is required", "config")
    if not base_url:
        # Lazy import: provider_registry imports the provider modules, which import this adapter.
        from osprey.models.provider_registry import get_provider_registry

        provider_class = get_provider_registry().get_provider(provider)
        if provider_class is not None and declares(provider_class, "requires_base_url"):
            return HealthResult(False, f"Base URL required for {provider}", "config")
    if not model_id:
        return HealthResult(
            False, f"No embedding model configured for provider {provider!r}", "config"
        )

    try:
        execute_litellm_embedding(
            provider, ["ping"], model_id, api_key=api_key, base_url=base_url, timeout=timeout
        )
    except Exception as e:
        cause = e.__cause__ if isinstance(e.__cause__, BaseException) else e
        reason = failure_reason(cause) or "unreachable"
        return HealthResult(False, f"{provider} embedding health check failed: {cause}", reason)
    return HealthResult(True, f"{provider} embedding API healthy (model: {model_id})", None)
