"""Pure translation functions between Anthropic Messages API and OpenAI Responses.

OpenAI's newest reasoning models take tool calls only on ``/v1/responses``; a
provider whose adapter declares ``openai_route = "responses"`` is translated
here instead of to Chat Completions (see :mod:`.translator`).

The request carries no ``reasoning`` setting, so every model runs at its own
default effort: these models refuse ``reasoning.effort: none``, the one value
that would let a Chat Completions request carry tools. ``store`` is False, so
the upstream keeps nothing between turns; the proxy is stateless and replays
the whole conversation on every request, as on the Chat Completions route.

All functions are stateless and perform no I/O — they transform dicts.
"""

from __future__ import annotations

import json
from collections.abc import Mapping

from osprey.infrastructure.proxy.translator import (
    _IMAGE_IN_NEXT_MESSAGE,
    TranslatedRequest,
    _gen_id,
    _image_part,
    _not_carried,
    _Notes,
    _system_text,
    coerce_tool_input,
)

# ── Request: Anthropic → Responses ───────────────────────────────────


def anthropic_to_responses_request(
    body: dict,
    *,
    accepts_temperature: bool = True,
    supports_images: bool = False,
) -> TranslatedRequest:
    """Convert an Anthropic Messages API request body to an OpenAI Responses request.

    Args:
        body: The Anthropic Messages request.
        accepts_temperature: Whether the upstream takes a caller-chosen temperature;
            when False the request carries none.
        supports_images: Whether the upstream route takes ``input_image`` parts;
            when False every image is replaced by a note.

    Returns:
        The Responses request body, with the kinds of content it left out and
        the number of images it carries.
    """
    notes = _Notes(supports_images=supports_images)
    instructions, items = _convert_input(body.get("messages", []), body.get("system"), notes)

    responses_body: dict = {
        "model": body.get("model", ""),
        "input": items,
        "stream": body.get("stream", False),
        "store": False,
    }
    if instructions:
        responses_body["instructions"] = instructions
    if body.get("max_tokens"):
        responses_body["max_output_tokens"] = body["max_tokens"]
    if body.get("temperature") is not None:
        if accepts_temperature:
            responses_body["temperature"] = body["temperature"]
        else:
            notes.dropped.add("temperature")
    thinking = body.get("thinking")
    if isinstance(thinking, dict) and thinking.get("type") != "disabled":
        notes.dropped.add("thinking")
    if body.get("top_p") is not None:
        responses_body["top_p"] = body["top_p"]
    if body.get("stop_sequences"):
        # The Responses API has no stop sequences.
        notes.dropped.add("stop sequences")

    anthropic_tools = body.get("tools") or []
    if anthropic_tools:
        responses_body["tools"] = [
            {
                "type": "function",
                "name": tool.get("name", ""),
                "description": tool.get("description", ""),
                "parameters": tool.get("input_schema", {}),
                # Responses defaults to strict schemas, which refuse any schema
                # that does not list every property as required.
                "strict": False,
            }
            for tool in anthropic_tools
        ]

    tc = body.get("tool_choice")
    if tc and isinstance(tc, dict):
        tc_type = tc.get("type")
        if tc_type == "auto":
            responses_body["tool_choice"] = "auto"
        elif tc_type == "any":
            responses_body["tool_choice"] = "required"
        elif tc_type == "tool":
            responses_body["tool_choice"] = {"type": "function", "name": tc.get("name", "")}

    tool_schemas = {
        tool.get("name", ""): tool.get("input_schema") or {} for tool in anthropic_tools
    }
    return TranslatedRequest(
        responses_body, frozenset(notes.dropped), notes.images_sent, tool_schemas
    )


def _input_image(part: dict | str) -> dict:
    """A Chat Completions ``image_url`` part, or the note in its place, as a Responses part."""
    if isinstance(part, dict):
        return {"type": "input_image", "image_url": part["image_url"]["url"]}
    return {"type": "input_text", "text": part}


def _convert_input(
    anthropic_messages: list[dict],
    system: str | list | None,
    notes: _Notes,
) -> tuple[str, list[dict]]:
    """The Anthropic messages as Responses ``instructions`` and ``input`` items.

    Every system text, the top-level ``system`` first, goes into the one
    ``instructions`` string.
    """
    items: list[dict] = []
    system_texts = [_system_text(system)] if system else []

    for msg in anthropic_messages:
        role = msg.get("role", "user")
        content = msg.get("content")
        if role == "user":
            items.extend(_convert_user_message(content, notes))
        elif role == "assistant":
            items.extend(_convert_assistant_message(content, notes))
        elif role == "system":
            system_texts.append(_system_text(content))

    return "\n\n".join(t for t in system_texts if t), items


def _tool_output_text(content, images: list[dict], notes: _Notes) -> str:
    """A tool result's content as ``function_call_output`` text; carried images go to *images*."""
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
                images.append(_input_image(part))
                lines.append(_IMAGE_IN_NEXT_MESSAGE)
            else:
                lines.append(part)
        else:
            notes.dropped.add(str(btype))
            lines.append(_not_carried(str(btype)))
    return "\n".join(lines)


def _convert_user_message(content, notes: _Notes) -> list[dict]:
    """Convert a single Anthropic user message to Responses input items.

    Tool results become ``function_call_output`` items, first, so each follows
    the assistant turn that called it; a tool's images ride the one user
    message after them, as on the Chat Completions route.
    """
    if not isinstance(content, list):
        return [{"role": "user", "content": str(content) if content is not None else ""}]

    parts: list[dict] = []
    outputs: list[dict] = []
    tool_images: list[tuple[str, list[dict]]] = []
    for block in content:
        if isinstance(block, str):
            parts.append({"type": "input_text", "text": block})
        elif isinstance(block, dict):
            btype = block.get("type")
            if btype == "text":
                parts.append({"type": "input_text", "text": block.get("text", "")})
            elif btype == "image":
                parts.append(_input_image(_image_part(block, notes)))
            elif btype == "tool_result":
                call_id = block.get("tool_use_id", "")
                images: list[dict] = []
                text = _tool_output_text(block.get("content", ""), images, notes)
                outputs.append({"type": "function_call_output", "call_id": call_id, "output": text})
                if images:
                    tool_images.append((call_id, images))
            else:
                notes.dropped.add(str(btype))
                parts.append({"type": "input_text", "text": _not_carried(str(btype))})

    items = list(outputs)
    message_parts: list[dict] = []
    for call_id, images in tool_images:
        message_parts.append(
            {"type": "input_text", "text": f"Images returned by tool call {call_id}:"}
        )
        message_parts.extend(images)
    message_parts.extend(parts)
    if message_parts:
        items.append({"role": "user", "content": message_parts})
    return items or [{"role": "user", "content": ""}]


def _convert_assistant_message(content, notes: _Notes) -> list[dict]:
    """Convert an Anthropic assistant message to Responses input items.

    Its text, in one assistant message, comes before its function calls.
    """
    if not isinstance(content, list):
        return [{"role": "assistant", "content": str(content) if content is not None else ""}]

    text_parts = []
    calls = []
    for block in content:
        if not isinstance(block, dict):
            continue
        btype = block.get("type")
        if btype == "text":
            text_parts.append(block.get("text", ""))
        elif btype == "tool_use":
            calls.append(
                {
                    "type": "function_call",
                    "call_id": block.get("id", _gen_id("call_")),
                    "name": block.get("name", ""),
                    "arguments": json.dumps(block.get("input", {})),
                }
            )
        elif btype in ("thinking", "redacted_thinking"):
            notes.dropped.add("thinking")
        else:
            notes.dropped.add(str(btype))

    items: list[dict] = []
    text = "\n".join(t for t in text_parts if t)
    if text:
        items.append({"role": "assistant", "content": text})
    items.extend(calls)
    return items


# ── Response: Responses → Anthropic ──────────────────────────────────


def responses_stop_reason(response: Mapping, *, called_tool: bool) -> str:
    """The Anthropic ``stop_reason`` of a finished Responses *response*."""
    if response.get("status") == "incomplete":
        details = response.get("incomplete_details") or {}
        if details.get("reason") == "max_output_tokens":
            return "max_tokens"
    return "tool_use" if called_tool else "end_turn"


def responses_to_anthropic_response(
    response: dict, model: str, *, tool_schemas: Mapping[str, dict] | None = None
) -> dict:
    """Convert an OpenAI Responses response to Anthropic Messages format.

    Reasoning items are left out: the route carries no thinking. A function
    call's arguments are coerced to the offered tool's schema in
    *tool_schemas* (see :func:`~.translator.coerce_tool_input`).
    """
    content_blocks: list[dict] = []
    called_tool = False

    for item in response.get("output") or []:
        itype = item.get("type")
        if itype == "message":
            text = "".join(
                part.get("text", "")
                for part in item.get("content") or []
                if part.get("type") == "output_text"
            )
            if text:
                content_blocks.append({"type": "text", "text": text})
        elif itype == "function_call":
            called_tool = True
            name = item.get("name", "")
            try:
                input_data = json.loads(item.get("arguments") or "{}")
            except json.JSONDecodeError:
                input_data = {"raw": item.get("arguments", "")}
            schema = (tool_schemas or {}).get(name)
            if schema is not None and isinstance(input_data, dict):
                input_data = coerce_tool_input(input_data, schema)
            content_blocks.append(
                {
                    "type": "tool_use",
                    "id": item.get("call_id") or _gen_id("toolu_"),
                    "name": name,
                    "input": input_data,
                }
            )

    usage = response.get("usage") or {}
    return {
        "id": _gen_id("msg_"),
        "type": "message",
        "role": "assistant",
        "content": content_blocks or [{"type": "text", "text": ""}],
        "model": model,
        "stop_reason": responses_stop_reason(response, called_tool=called_tool),
        "stop_sequence": None,
        "usage": {
            "input_tokens": usage.get("input_tokens", 0),
            "output_tokens": usage.get("output_tokens", 0),
        },
    }
