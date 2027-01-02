"""Pure translation functions between Anthropic Messages API and OpenAI Chat Completions.

All functions are stateless and perform no I/O — they transform dicts.
"""

from __future__ import annotations

import json
import random
import re
import string
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field


def _gen_id(prefix: str = "msg_") -> str:
    chars = string.ascii_lowercase + string.digits
    return prefix + "".join(random.choices(chars, k=24))


# ── Request: Anthropic → OpenAI ──────────────────────────────────────

#: The model reads this in place of an image given by a source the proxy cannot send.
_IMAGE_SOURCE_NOT_CARRIED = "[image not sent: the proxy carries base64 and URL images only]"

#: The model reads this in a tool message in place of an image that rides the
#: user message following the tool messages.
_IMAGE_IN_NEXT_MESSAGE = "[image: sent in the next user message]"


def _not_carried(kind: str) -> str:
    """The note the model reads in place of a *kind* of content the route does not carry."""
    return f"[{kind} not sent: this provider's route does not carry it]"


@dataclass(frozen=True)
class TranslatedRequest:
    """An OpenAI Chat Completions request and what translating it left out.

    Attributes:
        body: The OpenAI request body.
        dropped: The kinds of content this request lost; the proxy reads it to
            name what it left out.
        images_sent: The ``image_url`` parts in ``body``; the proxy reads it to
            name the images in an upstream refusal.
        tool_schemas: Each offered tool's name → its input schema; the proxy
            coerces the model's tool-call arguments to it.
    """

    body: dict
    dropped: frozenset[str] = frozenset()
    images_sent: int = 0
    tool_schemas: Mapping[str, dict] = field(default_factory=dict)


@dataclass
class _Notes:
    """What the converters record while translating one request."""

    supports_images: bool
    dropped: set[str] = field(default_factory=set)
    images_sent: int = 0


def anthropic_to_openai_request(
    body: dict,
    *,
    max_tokens_param: str = "max_tokens",
    accepts_temperature: bool = True,
    supports_images: bool = False,
    usage_per_chunk: bool = False,
) -> TranslatedRequest:
    """Convert an Anthropic Messages API request body to OpenAI Chat Completions.

    Args:
        body: The Anthropic Messages request.
        max_tokens_param: The upstream parameter that carries the output-token cap.
        accepts_temperature: Whether the upstream takes a caller-chosen temperature;
            when False the request carries none.
        supports_images: Whether the upstream route takes ``image_url`` parts;
            when False every image is replaced by a note.
        usage_per_chunk: Whether a streamed request asks for token usage on
            every chunk, so the prompt size is known when the reply starts.

    Returns:
        The OpenAI request body, with the kinds of content it left out and the
        number of images it carries.
    """
    notes = _Notes(supports_images=supports_images)
    messages = _convert_messages(body.get("messages", []), body.get("system"), notes)
    tools = _convert_tools_to_openai(body.get("tools"))

    openai_body: dict = {
        "model": body.get("model", ""),
        "messages": messages,
        "stream": body.get("stream", False),
    }
    if openai_body["stream"]:
        # OpenAI-protocol servers report token usage on a stream only when asked;
        # the agent's token accounting is built from that report.
        openai_body["stream_options"] = {"include_usage": True}
        if usage_per_chunk:
            openai_body["stream_options"]["continuous_usage_stats"] = True

    if body.get("max_tokens"):
        openai_body[max_tokens_param] = body["max_tokens"]
    _add_sampling(body, openai_body, notes, accepts_temperature=accepts_temperature)
    if body.get("stop_sequences"):
        openai_body["stop"] = body["stop_sequences"]
    if tools:
        openai_body["tools"] = tools
    tool_choice = _tool_choice(
        body.get("tool_choice"), lambda name: {"type": "function", "function": {"name": name}}
    )
    if tool_choice is not None:
        openai_body["tool_choice"] = tool_choice

    return TranslatedRequest(
        openai_body, frozenset(notes.dropped), notes.images_sent, _tool_schemas(body)
    )


def _add_sampling(body: dict, out: dict, notes: _Notes, *, accepts_temperature: bool) -> None:
    """Copy the request's temperature and top_p into *out*; note what is left out."""
    if body.get("temperature") is not None:
        if accepts_temperature:
            out["temperature"] = body["temperature"]
        else:
            notes.dropped.add("temperature")
    thinking = body.get("thinking")
    if isinstance(thinking, dict) and thinking.get("type") != "disabled":
        notes.dropped.add("thinking")
    if body.get("top_p") is not None:
        out["top_p"] = body["top_p"]


def _tool_choice(tc, named: Callable[[str], dict]) -> str | dict | None:
    """An Anthropic ``tool_choice`` as OpenAI's; *named* builds the one for a named tool."""
    if not isinstance(tc, dict):
        return None
    tc_type = tc.get("type")
    if tc_type == "auto":
        return "auto"
    if tc_type == "any":
        return "required"
    if tc_type == "tool":
        return named(tc.get("name", ""))
    return None


def _tool_schemas(body: dict) -> dict[str, dict]:
    """Each tool the request offers: its name → its input schema."""
    return {
        tool.get("name", ""): tool.get("input_schema") or {} for tool in body.get("tools") or []
    }


def _system_text(content: str | list | None) -> str:
    """Flatten an Anthropic system value (str or content-block list) to text."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        text_parts = [b["text"] for b in content if isinstance(b, dict) and b.get("type") == "text"]
        return "\n".join(text_parts)
    return ""


def _convert_messages(
    anthropic_messages: list[dict],
    system: str | list | None,
    notes: _Notes,
) -> list[dict]:
    """Convert Anthropic message array to OpenAI message array.

    Every system text goes into one leading system message. Some chat
    templates render every tool definition once per system message, so a
    second system message doubles the prompt.
    """
    system_text, openai_messages = _walk_messages(
        anthropic_messages,
        system,
        notes,
        user=_convert_user_message,
        assistant=_convert_assistant_message,
    )
    if system_text:
        openai_messages.insert(0, {"role": "system", "content": system_text})
    return openai_messages


def _walk_messages(
    anthropic_messages: list[dict],
    system: str | list | None,
    notes: _Notes,
    *,
    user: Callable[[object, _Notes], list[dict]],
    assistant: Callable[[object, _Notes], list[dict]],
) -> tuple[str, list[dict]]:
    """The joined system text, and each message converted by *user* or *assistant*.

    The top-level ``system`` comes first in the system text.
    """
    items: list[dict] = []
    system_texts = [_system_text(system)] if system else []

    for msg in anthropic_messages:
        role = msg.get("role", "user")
        content = msg.get("content")

        if role == "user":
            items.extend(user(content, notes))
        elif role == "assistant":
            items.extend(assistant(content, notes))
        elif role == "system":
            # The Anthropic API carries the system prompt in the top-level
            # ``system`` field, but some clients put a ``role: system`` entry in
            # the array. Hoist it into the system text rather than dropping
            # it on the floor and silently losing the instruction.
            system_texts.append(_system_text(content))

    return "\n\n".join(t for t in system_texts if t), items


def _image_part(block: dict, notes: _Notes) -> dict | str:
    """An Anthropic image block as an OpenAI ``image_url`` part, or the note in its place."""
    if not notes.supports_images:
        notes.dropped.add("image")
        return _not_carried("image")
    source = block.get("source")
    source = source if isinstance(source, dict) else {}
    url = None
    if source.get("type") == "base64" and source.get("data"):
        url = f"data:{source.get('media_type') or 'image/png'};base64,{source['data']}"
    elif source.get("type") == "url" and source.get("url"):
        url = source["url"]
    if url is None:
        notes.dropped.add("image reference")
        return _IMAGE_SOURCE_NOT_CARRIED
    notes.images_sent += 1
    return {"type": "image_url", "image_url": {"url": url}}


def _tool_result_text(content, images: list[dict], notes: _Notes) -> str:
    """A tool result's content as tool-message text; carried images go to *images*."""
    if not isinstance(content, list):
        return str(content)
    lines = []
    for block in content:
        if not isinstance(block, dict):
            continue
        btype = block.get("type")
        if btype == "text":
            lines.append(block.get("text", ""))
        elif btype == "image":
            part = _image_part(block, notes)
            if isinstance(part, dict):
                images.append(part)
                lines.append(_IMAGE_IN_NEXT_MESSAGE)
            else:
                lines.append(part)
        else:
            notes.dropped.add(str(btype))
            lines.append(_not_carried(str(btype)))
    return "\n".join(lines)


def _convert_user_message(content, notes: _Notes) -> list[dict]:
    """Convert a single Anthropic user message to OpenAI format."""
    if isinstance(content, str):
        return [{"role": "user", "content": content}]

    if isinstance(content, list):
        # The turn's own parts, in block order: text strings and image_url parts.
        parts: list[str | dict] = []
        tool_messages: list[dict] = []
        tool_images: list[tuple[str, list[dict]]] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict):
                btype = block.get("type")
                if btype == "text":
                    parts.append(block.get("text", ""))
                elif btype == "image":
                    parts.append(_image_part(block, notes))
                elif btype == "tool_result":
                    tool_use_id = block.get("tool_use_id", "")
                    images: list[dict] = []
                    text = _tool_result_text(block.get("content", ""), images, notes)
                    tool_messages.append(
                        {"role": "tool", "tool_call_id": tool_use_id, "content": text}
                    )
                    if images:
                        tool_images.append((tool_use_id, images))
                else:
                    notes.dropped.add(str(btype))
                    parts.append(_not_carried(str(btype)))

        # Chat Completions tool messages carry text only, and they must directly
        # follow the assistant turn that called them, so a tool's images ride
        # the one user message emitted after every tool message.
        messages = list(tool_messages)
        if tool_images or any(isinstance(p, dict) for p in parts):
            content_parts: list[dict] = []
            for tool_use_id, images in tool_images:
                content_parts.append(
                    {"type": "text", "text": f"Images returned by tool call {tool_use_id}:"}
                )
                content_parts.extend(images)
            content_parts.extend(
                p if isinstance(p, dict) else {"type": "text", "text": p} for p in parts
            )
            messages.append({"role": "user", "content": content_parts})
        elif parts:
            messages.append({"role": "user", "content": "\n".join(str(p) for p in parts)})

        return messages or [{"role": "user", "content": ""}]

    return [{"role": "user", "content": str(content)}]


def _convert_assistant_message(content, notes: _Notes) -> list[dict]:
    """Convert an Anthropic assistant message to OpenAI format."""
    if isinstance(content, str):
        return [{"role": "assistant", "content": content}]

    if isinstance(content, list):
        text_parts = []
        tool_calls = []
        for block in content:
            if isinstance(block, dict):
                btype = block.get("type")
                if btype == "text":
                    text_parts.append(block.get("text", ""))
                elif btype == "tool_use":
                    tool_calls.append(
                        {
                            "id": block.get("id", _gen_id("call_")),
                            "type": "function",
                            "function": {
                                "name": block.get("name", ""),
                                "arguments": json.dumps(block.get("input", {})),
                            },
                        }
                    )
                elif btype in ("thinking", "redacted_thinking"):
                    notes.dropped.add("thinking")
                else:
                    # The model's own history: what the route cannot carry is
                    # named as dropped and leaves no text in the assistant turn.
                    notes.dropped.add(str(btype))

        msg: dict = {"role": "assistant"}
        msg["content"] = "\n".join(text_parts) if text_parts else None
        if tool_calls:
            msg["tool_calls"] = tool_calls
        return [msg]

    return [{"role": "assistant", "content": str(content)}]


def _convert_tools_to_openai(anthropic_tools: list[dict] | None) -> list[dict] | None:
    """Convert Anthropic tool definitions to OpenAI function-calling format."""
    if not anthropic_tools:
        return None

    return [
        {
            "type": "function",
            "function": {
                "name": tool.get("name", ""),
                "description": tool.get("description", ""),
                "parameters": tool.get("input_schema", {}),
            },
        }
        for tool in anthropic_tools
    ]


# ── Response: OpenAI → Anthropic ─────────────────────────────────────


_FINISH_REASON_MAP = {
    "stop": "end_turn",
    "tool_calls": "tool_use",
    "length": "max_tokens",
    "content_filter": "end_turn",
}


def openai_to_anthropic_response(
    openai_resp: dict, model: str, *, tool_schemas: Mapping[str, dict] | None = None
) -> dict:
    """Convert an OpenAI Chat Completions response to Anthropic Messages format.

    A tool call's arguments are coerced to the offered tool's schema in
    *tool_schemas* (see :func:`coerce_tool_input`).
    """
    choice = (openai_resp.get("choices") or [{}])[0]
    message = choice.get("message", {})
    finish = choice.get("finish_reason", "stop")

    content_blocks: list[dict] = []

    # Text content
    text = message.get("content")
    if text:
        content_blocks.append({"type": "text", "text": text})

    # Tool calls
    for tc in message.get("tool_calls") or []:
        func = tc.get("function", {})
        content_blocks.append(
            _tool_use_block(
                tc.get("id", _gen_id("toolu_")),
                func.get("name", ""),
                func.get("arguments", "{}"),
                tool_schemas,
            )
        )

    usage = openai_resp.get("usage", {})
    return _anthropic_message(
        content_blocks,
        model,
        _FINISH_REASON_MAP.get(finish, "end_turn"),
        usage.get("prompt_tokens", 0),
        usage.get("completion_tokens", 0),
    )


def _tool_use_block(
    tool_id: str, name: str, arguments: str, tool_schemas: Mapping[str, dict] | None
) -> dict:
    """A tool call's JSON *arguments* as an Anthropic ``tool_use`` block, coerced to its schema."""
    try:
        input_data = json.loads(arguments)
    except json.JSONDecodeError:
        input_data = {"raw": arguments}
    schema = (tool_schemas or {}).get(name)
    if schema is not None and isinstance(input_data, dict):
        input_data = coerce_tool_input(input_data, schema)
    return {"type": "tool_use", "id": tool_id, "name": name, "input": input_data}


def _anthropic_message(
    content_blocks: list[dict],
    model: str,
    stop_reason: str,
    input_tokens: int,
    output_tokens: int,
) -> dict:
    """An Anthropic Messages response carrying *content_blocks*."""
    return {
        "id": _gen_id("msg_"),
        "type": "message",
        "role": "assistant",
        "content": content_blocks or [{"type": "text", "text": ""}],
        "model": model,
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "usage": {"input_tokens": input_tokens, "output_tokens": output_tokens},
    }


# ── Tool-call arguments: coerced to the offered schema ───────────────

#: A whole number as JSON writes it: no leading zeros, no plus sign.
_JSON_INTEGER = re.compile(r"-?(?:0|[1-9][0-9]*)")

#: Marks a value no lossless conversion reaches.
_UNCHANGED = object()


def coerce_tool_input(arguments: dict, schema: Mapping) -> dict:
    """*arguments* with every lossless type mismatch against *schema* corrected.

    Open models often send a tool argument in the wrong JSON type (an id as a
    number where the schema asks for a string), and the tool then refuses the
    call. A value is converted only when its schema names one type and the
    conversion loses nothing: a number to a string, a string spelling a JSON
    number or boolean to that value, a JSON string to the array or object it
    encodes. A union type, an ``anyOf``, a schema with
    no type and any lossy case leave the value as sent.
    """
    coerced = _coerce(arguments, schema)
    return coerced if isinstance(coerced, dict) else arguments


def coerce_tool_arguments(arguments: str, schema: Mapping | None) -> str:
    """A tool call's JSON *arguments* coerced to *schema*, unchanged when nothing changed."""
    if schema is None:
        return arguments
    try:
        parsed = json.loads(arguments)
    except ValueError:
        return arguments
    if not isinstance(parsed, dict):
        return arguments
    coerced = coerce_tool_input(parsed, schema)
    rewritten = json.dumps(coerced)
    return arguments if rewritten == json.dumps(parsed) else rewritten


def _coerce(value, schema):
    """*value* coerced to *schema*, or *value* itself."""
    if not isinstance(schema, Mapping):
        return value
    declared = schema.get("type")
    if declared is not None and not isinstance(declared, str):
        return value
    if declared is not None and not _is_json_type(value, declared):
        converted = _convert(value, declared)
        return value if converted is _UNCHANGED else converted
    if isinstance(value, dict) and isinstance(schema.get("properties"), Mapping):
        properties = schema["properties"]
        return {k: _coerce(v, properties.get(k)) for k, v in value.items()}
    if isinstance(value, list) and isinstance(schema.get("items"), Mapping):
        return [_coerce(v, schema["items"]) for v in value]
    return value


def _is_json_type(value, json_type: str) -> bool:
    """Whether *value* is of JSON Schema type *json_type*; an unknown type matches anything."""
    is_number = isinstance(value, int | float) and not isinstance(value, bool)
    return {
        "string": isinstance(value, str),
        "integer": is_number and float(value).is_integer(),
        "number": is_number,
        "boolean": isinstance(value, bool),
        "array": isinstance(value, list),
        "object": isinstance(value, dict),
        "null": value is None,
    }.get(json_type, True)


def _refuse_constant(name: str):
    """Refuse ``NaN`` and ``Infinity``, which JSON itself does not have."""
    raise ValueError(name)


def _convert(value, json_type: str):
    """*value* as *json_type* when nothing is lost, else :data:`_UNCHANGED`."""
    is_number = isinstance(value, int | float) and not isinstance(value, bool)
    if json_type == "string" and is_number:
        return json.dumps(value)
    if not isinstance(value, str):
        return _UNCHANGED
    if json_type == "integer":
        return int(value) if _JSON_INTEGER.fullmatch(value) else _UNCHANGED
    try:
        parsed = json.loads(value, parse_constant=_refuse_constant)
    except ValueError:
        return _UNCHANGED
    if not _is_json_type(parsed, json_type) or isinstance(parsed, str):
        return _UNCHANGED
    if json_type in ("number", "boolean") and json.dumps(parsed) != value:
        return _UNCHANGED
    return parsed


# ── Streaming: OpenAI SSE → Anthropic SSE ────────────────────────────


def format_sse(event: str, data: dict) -> str:
    """Format a single Anthropic SSE event."""
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


def make_message_start(model: str, msg_id: str, input_tokens: int = 0) -> str:
    return format_sse(
        "message_start",
        {
            "type": "message_start",
            "message": {
                "id": msg_id,
                "type": "message",
                "role": "assistant",
                "content": [],
                "model": model,
                "stop_reason": None,
                "stop_sequence": None,
                "usage": {"input_tokens": input_tokens, "output_tokens": 0},
            },
        },
    )


def make_content_block_start(index: int, block_type: str, **kwargs) -> str:
    block: dict = {"type": block_type}
    if block_type == "text":
        block["text"] = ""
    elif block_type == "tool_use":
        block["id"] = kwargs.get("tool_id", _gen_id("toolu_"))
        block["name"] = kwargs.get("tool_name", "")
        block["input"] = {}
    return format_sse(
        "content_block_start",
        {
            "type": "content_block_start",
            "index": index,
            "content_block": block,
        },
    )


def make_text_delta(index: int, text: str) -> str:
    return format_sse(
        "content_block_delta",
        {
            "type": "content_block_delta",
            "index": index,
            "delta": {"type": "text_delta", "text": text},
        },
    )


def make_tool_input_delta(index: int, json_fragment: str) -> str:
    return format_sse(
        "content_block_delta",
        {
            "type": "content_block_delta",
            "index": index,
            "delta": {"type": "input_json_delta", "partial_json": json_fragment},
        },
    )


def make_content_block_stop(index: int) -> str:
    return format_sse(
        "content_block_stop",
        {
            "type": "content_block_stop",
            "index": index,
        },
    )


def make_message_delta(
    stop_reason: str, output_tokens: int = 0, input_tokens: int | None = None
) -> str:
    usage = {"output_tokens": output_tokens}
    if input_tokens is not None:
        usage = {"input_tokens": input_tokens, **usage}
    return format_sse(
        "message_delta",
        {
            "type": "message_delta",
            "delta": {"stop_reason": stop_reason, "stop_sequence": None},
            "usage": usage,
        },
    )


def make_message_stop() -> str:
    return format_sse("message_stop", {"type": "message_stop"})
