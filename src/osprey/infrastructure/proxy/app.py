"""FastAPI application that translates Anthropic Messages API to OpenAI's API.

Claude Code sends requests here (via ANTHROPIC_BASE_URL); the proxy translates
and forwards to the real OpenAI-compatible upstream provider, on Chat
Completions or, for a provider that declares it, on Responses.
"""

from __future__ import annotations

import contextlib
import json
import logging
import re
from collections import OrderedDict
from collections.abc import Awaitable, Callable, Iterable, Mapping
from typing import Literal

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse
from starlette.background import BackgroundTask

from osprey.infrastructure.proxy.responses_translator import (
    anthropic_to_responses_request,
    responses_stop_reason,
    responses_to_anthropic_response,
)
from osprey.infrastructure.proxy.translator import (
    _FINISH_REASON_MAP,
    _gen_id,
    anthropic_to_openai_request,
    coerce_tool_arguments,
    format_sse,
    make_content_block_start,
    make_content_block_stop,
    make_message_delta,
    make_message_start,
    make_message_stop,
    make_text_delta,
    make_tool_input_delta,
    openai_to_anthropic_response,
)

logger = logging.getLogger("osprey.infrastructure.proxy")

# Headers the proxy sets itself, consumes from the client, or that belong to one
# hop, so a client's value never goes upstream.
_PROXY_OWNED_HEADERS: frozenset[str] = frozenset(
    {
        "authorization",
        "x-api-key",
        "content-type",
        "content-length",
        "host",
        "connection",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "te",
        "trailer",
        "transfer-encoding",
        "upgrade",
    }
)

#: The agent CLI names the conversation with this header on every request, and
#: one proxy serves every conversation of its process.
_CONVERSATION_HEADER = "x-claude-code-session-id"

#: The most conversations whose drop notices are remembered; the oldest is
#: forgotten first, so a long-lived process does not grow without bound.
_MAX_CONVERSATIONS = 1024


class _DropNotices:
    """The kinds of left-out content already named, per conversation.

    The request handler runs on one event loop with no ``await`` between the
    check and the record, so no lock is needed.
    """

    def __init__(self) -> None:
        self._named: OrderedDict[str, set[str]] = OrderedDict()

    def unnamed(self, conversation: str, kinds: frozenset[str]) -> list[str]:
        """The sorted *kinds* not yet named for *conversation*, recorded as named now."""
        named = self._named.get(conversation)
        if named is None:
            named = self._named[conversation] = set()
            while len(self._named) > _MAX_CONVERSATIONS:
                self._named.popitem(last=False)
        new = sorted(kinds - named)
        named.update(new)
        return new


def create_proxy_app(
    upstream_base_url: str,
    upstream_api_key: str | None = None,
    *,
    provider: str | None = None,
    max_tokens_param: str = "max_tokens",
    accepts_temperature: Callable[[str], bool] | None = None,
    forward_headers: Iterable[str] = (),
    supports_images: bool = False,
    usage_per_chunk: bool = False,
    openai_route: Literal["chat_completions", "responses"] = "chat_completions",
) -> FastAPI:
    """Create the translation proxy FastAPI app.

    Args:
        upstream_base_url: OpenAI-compatible endpoint (e.g. https://aiapi-prod.stanford.edu/v1).
        upstream_api_key: API key for the upstream provider.
        provider: The provider behind the upstream, named in the proxy's
            warnings and errors.
        max_tokens_param: The upstream parameter that carries the output-token cap.
        accepts_temperature: Asked with each request's model whether the upstream
            takes a caller-chosen temperature for it; None sends every temperature.
        forward_headers: The client headers to carry upstream, which are the names
            the launch declared in ``ANTHROPIC_CUSTOM_HEADERS``. Matching ignores
            case, and a header the proxy owns is refused.
        supports_images: Whether the upstream route takes images, as resolved by
            the lifecycle; when False every image is replaced by a note.
        usage_per_chunk: Whether the upstream reports token usage on every
            stream chunk when asked, so a streamed reply starts with the
            prompt size.
        openai_route: The upstream route: ``chat_completions``, or
            ``responses``, which OpenAI's reasoning models need for tool calls.
    """
    if openai_route not in ("chat_completions", "responses"):
        raise ValueError(
            f"openai_route is {openai_route!r}; expected chat_completions or responses"
        )
    use_responses = openai_route == "responses"
    declared = frozenset(n.strip().lower() for n in forward_headers if n.strip())
    refused = declared & _PROXY_OWNED_HEADERS
    forwarded = declared - refused
    if refused:
        logger.warning(
            "The translation proxy does not forward %s: it sets these headers itself",
            ", ".join(sorted(refused)),
        )

    # One pooled client for the app's lifetime. A fresh AsyncClient per request
    # opens and tears down an upstream TCP connection every call; at matrix
    # volume that exhausts the host's ephemeral port pool via tens of thousands
    # of TIME_WAIT sockets.
    # Construction is safe without a running loop — httpx connects lazily.
    upstream_client = httpx.AsyncClient(
        timeout=300.0,
        limits=httpx.Limits(
            max_keepalive_connections=20,
            max_connections=100,
            keepalive_expiry=30.0,
        ),
    )

    @contextlib.asynccontextmanager
    async def lifespan(_app: FastAPI):
        try:
            yield
        finally:
            await upstream_client.aclose()

    notices = _DropNotices()

    app = FastAPI(title="osprey-proxy", docs_url=None, redoc_url=None, lifespan=lifespan)

    @app.get("/health")
    async def health():
        return {"status": "ok", "upstream": upstream_base_url}

    @app.post("/v1/messages")
    async def messages(request: Request):
        body = await request.json()
        model = body.get("model", "")
        is_stream = body.get("stream", False)

        # Extract auth — prefer upstream_api_key, fall back to request headers
        api_key = upstream_api_key
        if not api_key:
            api_key = request.headers.get("x-api-key") or ""
            auth_header = request.headers.get("authorization", "")
            if auth_header.startswith("Bearer "):
                api_key = auth_header[7:]

        # Translate request
        takes_temperature = accepts_temperature is None or accepts_temperature(model)
        if use_responses:
            translated = anthropic_to_responses_request(
                body, accepts_temperature=takes_temperature, supports_images=supports_images
            )
        else:
            translated = anthropic_to_openai_request(
                body,
                max_tokens_param=max_tokens_param,
                accepts_temperature=takes_temperature,
                supports_images=supports_images,
                usage_per_chunk=usage_per_chunk,
            )
        if translated.dropped:
            conversation = request.headers.get(_CONVERSATION_HEADER, "")
            new = notices.unnamed(conversation, translated.dropped)
            if new:
                hint = (
                    " Its providers.yml entry takes `supports_images: true` when the model"
                    " it serves takes images."
                    if "image" in new
                    else ""
                )
                logger.warning(
                    "Provider %s: the proxy left out what its OpenAI route does not carry: "
                    "%s (conversation %s).%s",
                    provider or upstream_base_url,
                    ", ".join(new),
                    conversation or "without an id",
                    hint,
                )

        # Build upstream URL and headers
        route = "/responses" if use_responses else "/chat/completions"
        url = upstream_base_url.rstrip("/") + route
        # Exactly the headers the launch declared go upstream, so the upstream sees
        # the same operator and attribution headers as on the Anthropic-native
        # route. The proxy's own values are set last and always win.
        headers = {
            name: value for name, value in request.headers.items() if name.lower() in forwarded
        }
        headers["Authorization"] = f"Bearer {api_key}"
        headers["Content-Type"] = "application/json"

        if is_stream:
            # The upstream is opened before the response starts, so a refusal
            # keeps its own status rather than arriving inside a 200.
            opened = contextlib.AsyncExitStack()
            try:
                upstream = await opened.enter_async_context(
                    upstream_client.stream("POST", url, json=translated.body, headers=headers)
                )
            except httpx.RequestError as exc:
                await opened.aclose()
                return _unreachable(exc)
            if upstream.status_code != 200:
                error_body = b""
                async for chunk in upstream.aiter_bytes():
                    error_body += chunk
                await opened.aclose()
                return _error_response(
                    upstream.status_code,
                    error_body.decode(errors="replace"),
                    images_sent=translated.images_sent,
                    provider=provider,
                )
            stream = _stream_responses_proxy if use_responses else _stream_proxy
            return StreamingResponse(
                stream(upstream, model, translated.tool_schemas, close=opened.aclose),
                media_type="text/event-stream",
                headers={"Cache-Control": "no-cache", "Connection": "keep-alive"},
                # Closes the upstream when the client leaves before the stream starts.
                background=BackgroundTask(opened.aclose),
            )
        try:
            resp = await upstream_client.post(url, json=translated.body, headers=headers)
            resp.raise_for_status()
        except httpx.HTTPStatusError as exc:
            return _error_response(
                exc.response.status_code,
                exc.response.text,
                images_sent=translated.images_sent,
                provider=provider,
            )
        except httpx.RequestError as exc:
            return _unreachable(exc)

        to_anthropic = (
            responses_to_anthropic_response if use_responses else openai_to_anthropic_response
        )
        anthropic_resp = to_anthropic(resp.json(), model, tool_schemas=translated.tool_schemas)
        return JSONResponse(anthropic_resp)

    return app


async def _stream_proxy(
    resp: httpx.Response,
    model: str,
    tool_schemas: Mapping[str, dict],
    *,
    close: Callable[[], Awaitable[object]],
):
    """Translate an open upstream OpenAI SSE stream to Anthropic SSE.

    *resp* is the upstream response, already known to be a 200; *close* closes
    it. ``message_start`` waits for the first chunk, so it carries the prompt
    size when the upstream reports usage on every chunk. A tool call's
    arguments are held until its block closes and then sent coerced to the
    offered tool's schema in *tool_schemas*.
    """
    msg_id = _gen_id("msg_")
    block_index = 0
    in_text = False
    tool_blocks: dict[int, dict] = {}  # openai tool_call index → {block_index, id, name, arguments}
    output_tokens = 0
    input_tokens: int | None = None
    stop_reason: str | None = None
    started = False

    def close_tool_blocks():
        for tb in tool_blocks.values():
            arguments = coerce_tool_arguments(
                "".join(tb["arguments"]), tool_schemas.get(tb["name"])
            )
            if arguments:
                yield make_tool_input_delta(tb["block_index"], arguments)
            yield make_content_block_stop(tb["block_index"])

    try:
        async for line in resp.aiter_lines():
            if not line.startswith("data: "):
                continue
            data_str = line[6:].strip()
            if data_str == "[DONE]":
                break

            try:
                chunk = json.loads(data_str)
            except json.JSONDecodeError:
                continue

            choice = (chunk.get("choices") or [{}])[0]
            delta = choice.get("delta", {})
            finish = choice.get("finish_reason")

            # Usage may ride on any chunk, including a trailing one with no
            # choices that arrives after the finish_reason.
            usage = chunk.get("usage")
            if usage and "completion_tokens" in usage:
                output_tokens = usage["completion_tokens"]
            if usage and "prompt_tokens" in usage:
                input_tokens = usage["prompt_tokens"]
            if not started:
                yield make_message_start(model, msg_id, input_tokens or 0)
                started = True

            # Text content
            text = delta.get("content")
            if text:
                if not in_text:
                    yield make_content_block_start(block_index, "text")
                    in_text = True
                yield make_text_delta(block_index, text)

            # Tool calls
            for tc_delta in delta.get("tool_calls") or []:
                tc_idx = tc_delta.get("index", 0)
                func = tc_delta.get("function", {})

                if tc_idx not in tool_blocks:
                    # New tool call — close text block if open
                    if in_text:
                        yield make_content_block_stop(block_index)
                        block_index += 1
                        in_text = False

                    tool_id = tc_delta.get("id", _gen_id("toolu_"))
                    tool_name = func.get("name", "")
                    tool_blocks[tc_idx] = {
                        "block_index": block_index,
                        "id": tool_id,
                        "name": tool_name,
                        "arguments": [],
                    }
                    yield make_content_block_start(
                        block_index,
                        "tool_use",
                        tool_id=tool_id,
                        tool_name=tool_name,
                    )
                    block_index += 1

                # Argument fragment, held until the block closes
                args_fragment = func.get("arguments", "")
                if args_fragment:
                    tool_blocks[tc_idx]["arguments"].append(args_fragment)

            # Finish reason: close the open blocks now, but keep reading —
            # the usage report can still follow.
            if finish and stop_reason is None:
                if in_text:
                    yield make_content_block_stop(block_index)
                    in_text = False
                for event in close_tool_blocks():
                    yield event
                stop_reason = _FINISH_REASON_MAP.get(finish, "end_turn")

        if not started:
            yield make_message_start(model, msg_id, input_tokens or 0)
        if stop_reason is None:
            # Stream ended without an explicit finish_reason
            if in_text:
                yield make_content_block_stop(block_index)
            for event in close_tool_blocks():
                yield event
            stop_reason = "end_turn"
        yield make_message_delta(stop_reason, output_tokens, input_tokens)
        yield make_message_stop()

    except httpx.RequestError as exc:
        yield format_sse(
            "error",
            {
                "type": "error",
                "error": {"type": "api_error", "message": str(exc)},
            },
        )
    finally:
        await close()


async def _stream_responses_proxy(
    resp: httpx.Response,
    model: str,
    tool_schemas: Mapping[str, dict],
    *,
    close: Callable[[], Awaitable[object]],
):
    """Translate an open upstream OpenAI Responses SSE stream to Anthropic SSE.

    *resp* is the upstream response, already known to be a 200; *close* closes
    it. Each output item becomes at most one Anthropic block: a message's text
    streams as it arrives, and a function call's arguments are held until the
    item is done and then sent coerced to the offered tool's schema in
    *tool_schemas*. Reasoning items are left out. The token usage arrives with
    the finished response, so ``message_start`` carries none.
    """
    msg_id = _gen_id("msg_")
    block_index = 0
    open_block: tuple[int, str] | None = None  # (output_index, "text" | "tool")
    tool_blocks: dict[int, dict] = {}  # output_index → {name, arguments}
    called_tool = False
    output_tokens = 0
    input_tokens: int | None = None
    stop_reason: str | None = None

    def close_open_block():
        nonlocal block_index, open_block
        if open_block is None:
            return
        output_index, kind = open_block
        if kind == "tool":
            tb = tool_blocks.pop(output_index)
            arguments = coerce_tool_arguments(
                "".join(tb["arguments"]), tool_schemas.get(tb["name"])
            )
            if arguments:
                yield make_tool_input_delta(block_index, arguments)
        yield make_content_block_stop(block_index)
        block_index += 1
        open_block = None

    yield make_message_start(model, msg_id, 0)
    try:
        async for line in resp.aiter_lines():
            if not line.startswith("data: "):
                continue
            try:
                event = json.loads(line[6:].strip())
            except json.JSONDecodeError:
                continue
            etype = event.get("type")
            output_index = event.get("output_index", 0)

            if etype == "response.output_item.added":
                item = event.get("item") or {}
                if item.get("type") == "function_call":
                    for e in close_open_block():
                        yield e
                    called_tool = True
                    name = item.get("name", "")
                    tool_blocks[output_index] = {"name": name, "arguments": []}
                    open_block = (output_index, "tool")
                    yield make_content_block_start(
                        block_index,
                        "tool_use",
                        tool_id=item.get("call_id") or _gen_id("toolu_"),
                        tool_name=name,
                    )
            elif etype == "response.output_text.delta":
                text = event.get("delta", "")
                if not text:
                    continue
                if open_block != (output_index, "text"):
                    for e in close_open_block():
                        yield e
                    open_block = (output_index, "text")
                    yield make_content_block_start(block_index, "text")
                yield make_text_delta(block_index, text)
            elif etype == "response.function_call_arguments.delta":
                tb = tool_blocks.get(output_index)
                if tb is not None and event.get("delta"):
                    tb["arguments"].append(event["delta"])
            elif etype == "response.output_item.done":
                item = event.get("item") or {}
                tb = tool_blocks.get(output_index)
                if tb is not None and isinstance(item.get("arguments"), str):
                    # The finished item carries the arguments whole.
                    tb["arguments"] = [item["arguments"]]
                if open_block is not None and open_block[0] == output_index:
                    for e in close_open_block():
                        yield e
            elif etype in ("response.completed", "response.incomplete"):
                response = event.get("response") or {}
                usage = response.get("usage") or {}
                output_tokens = usage.get("output_tokens", output_tokens)
                input_tokens = usage.get("input_tokens", input_tokens)
                stop_reason = responses_stop_reason(response, called_tool=called_tool)
                break
            elif etype in ("response.failed", "error"):
                failed = (event.get("response") or {}).get("error") or event.get("error") or event
                message = failed.get("message") if isinstance(failed, dict) else None
                for e in close_open_block():
                    yield e
                yield format_sse(
                    "error",
                    {
                        "type": "error",
                        "error": {"type": "api_error", "message": message or json.dumps(event)},
                    },
                )
                return

        for e in close_open_block():
            yield e
        if stop_reason is None:
            # Stream ended without a finished response
            stop_reason = "tool_use" if called_tool else "end_turn"
        yield make_message_delta(stop_reason, output_tokens, input_tokens)
        yield make_message_stop()

    except httpx.RequestError as exc:
        yield format_sse(
            "error",
            {
                "type": "error",
                "error": {"type": "api_error", "message": str(exc)},
            },
        )
    finally:
        await close()


#: The Anthropic API's own error type for each upstream status; any other
#: status is an ``api_error``.
_ERROR_TYPES = {
    400: "invalid_request_error",
    401: "authentication_error",
    403: "permission_error",
    404: "not_found_error",
    413: "request_too_large",
    422: "invalid_request_error",
    429: "rate_limit_error",
}

#: The statuses with which an upstream refuses a request it cannot take, so a
#: refusal of a request carrying images names the images.
_IMAGE_REFUSAL_STATUSES = frozenset({400, 413, 415, 422})


def _upstream_message(text: str) -> str:
    """The ``error.message`` of an upstream JSON error body, else the body text."""
    try:
        body = json.loads(text)
    except ValueError:
        return text
    error = body.get("error") if isinstance(body, dict) else None
    message = error.get("message") if isinstance(error, dict) else None
    return message if isinstance(message, str) else text


#: An upstream's report of the model's context window, as vLLM and OpenAI word it.
_CONTEXT_LIMIT = re.compile(r"maximum context length is (\d+) tokens")

#: The prompt size in that report, as each wording gives it.
_PROMPT_TOKENS = (
    re.compile(r"(\d+) input tokens"),
    re.compile(r"messages resulted in (\d+) tokens"),
    re.compile(r"(\d+) in the messages"),
)

#: The requested output in that report, when it names one.
_OUTPUT_TOKENS = (
    re.compile(r"(\d+) output tokens"),
    re.compile(r"(\d+) in the completion"),
)


def _context_overflow(message: str) -> str | None:
    """An upstream's context-window refusal in the Anthropic API's own words.

    The agent recovers from an overlong request only on Anthropic's wording:
    it compacts the conversation on "prompt is too long", and retries with a
    smaller output cap on "input length and `max_tokens` exceed context
    limit". None when *message* is not a context-window refusal.
    """
    limit = _CONTEXT_LIMIT.search(message)
    prompt = next((m for p in _PROMPT_TOKENS if (m := p.search(message))), None)
    if limit is None or prompt is None:
        return None
    window, prompt_tokens = int(limit.group(1)), int(prompt.group(1))
    if prompt_tokens > window:
        return f"prompt is too long: {prompt_tokens} tokens > {window} maximum"
    output = next((m for p in _OUTPUT_TOKENS if (m := p.search(message))), None)
    if output is None:
        return None
    return (
        f"input length and `max_tokens` exceed context limit: {prompt_tokens} + "
        f"{output.group(1)} > {window}, decrease input length or `max_tokens` and try again"
    )


def _anthropic_error(status: int, message: str, *, images_sent: int, provider: str | None) -> dict:
    """An upstream error as an Anthropic error body.

    A refusal for the context window reads as the Anthropic API's own (see
    :func:`_context_overflow`). Any other refusal of a request that carried
    images names the images and the catalog key that stops sending them; it
    never claims they were the cause.
    """
    error_type = _ERROR_TYPES.get(status, "api_error")
    overflow = _context_overflow(message) if status == 400 else None
    if overflow is not None:
        return {"type": "error", "error": {"type": "invalid_request_error", "message": overflow}}
    if images_sent and status in _IMAGE_REFUSAL_STATUSES:
        error_type = "request_too_large" if status == 413 else "invalid_request_error"
        who = f"Provider '{provider}'" if provider else "The upstream"
        where = f"`{provider}`" if provider else "its entry"
        plural = "s" if images_sent != 1 else ""
        message = (
            f"{who} refused a request carrying {images_sent} image{plural}: {message} "
            f"If the model it serves takes no image input, set `supports_images: false` "
            f"under {where} in providers.yml."
        )
    return {"type": "error", "error": {"type": error_type, "message": message}}


def _error_response(
    status: int, body: str, *, images_sent: int, provider: str | None
) -> JSONResponse:
    """An upstream HTTP error, with its status, as an Anthropic error response."""
    return JSONResponse(
        _anthropic_error(
            status, _upstream_message(body), images_sent=images_sent, provider=provider
        ),
        status_code=status,
    )


def _unreachable(exc: httpx.RequestError) -> JSONResponse:
    """A request the upstream never answered, as a 502."""
    return JSONResponse(
        {"type": "error", "error": {"type": "api_error", "message": str(exc)}},
        status_code=502,
    )
