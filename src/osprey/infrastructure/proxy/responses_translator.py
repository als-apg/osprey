"""Pure translation functions between Anthropic Messages API and OpenAI Responses.

The proxy translates here, instead of to Chat Completions (see
:mod:`.translator`), for a provider that declares ``openai_route =
"responses"``. The request carries no ``reasoning`` setting, so each model
runs at its own default effort, and ``store`` is False: the proxy replays the
whole conversation on every request, as on the Chat Completions route.

All functions are stateless and perform no I/O — they transform dicts.
"""

from __future__ import annotations

import json
from collections.abc import Mapping

from osprey.infrastructure.proxy.translator import (
    TranslatedRequest,
    _add_sampling,
    _anthropic_message,
    _gen_id,
    _image_part,
    _not_carried,
    _Notes,
    _tool_choice,
    _tool_result_text,
    _tool_schemas,
    _tool_use_block,
    _walk_messages,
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
    instructions, items = _walk_messages(
        body.get("messages", []),
        body.get("system"),
        notes,
        user=_convert_user_message,
        assistant=_convert_assistant_message,
    )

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
    _add_sampling(body, responses_body, notes, accepts_temperature=accepts_temperature)
    if body.get("stop_sequences"):
        # The Responses API has no stop sequences.
        notes.dropped.add("stop sequences")
    if body.get("tools"):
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
            for tool in body["tools"]
        ]
    tool_choice = _tool_choice(
        body.get("tool_choice"), lambda name: {"type": "function", "name": name}
    )
    if tool_choice is not None:
        responses_body["tool_choice"] = tool_choice

    return TranslatedRequest(
        responses_body, frozenset(notes.dropped), notes.images_sent, _tool_schemas(body)
    )


def _input_image(part: dict | str) -> dict:
    """A Chat Completions ``image_url`` part, or the note in its place, as a Responses part."""
    if isinstance(part, dict):
        return {"type": "input_image", "image_url": part["image_url"]["url"]}
    return {"type": "input_text", "text": part}


def _convert_user_message(content, notes: _Notes) -> list[dict]:
    """Convert a single Anthropic user message to Responses input items.

    Tool results become ``function_call_output`` items, first, so each follows
    the assistant turn that called it; a tool's images ride the one user
    message after them, as on the Chat Completions route.
    """
    if not isinstance(content, list):
        return [{"role": "user", "content": str(content) if content is not None else ""}]

    parts: list[dict] = []
    items: list[dict] = []
    image_parts: list[dict] = []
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
                text = _tool_result_text(block.get("content", ""), images, notes)
                items.append({"type": "function_call_output", "call_id": call_id, "output": text})
                if images:
                    image_parts.append(
                        {"type": "input_text", "text": f"Images returned by tool call {call_id}:"}
                    )
                    image_parts.extend(_input_image(image) for image in images)
            else:
                notes.dropped.add(str(btype))
                parts.append({"type": "input_text", "text": _not_carried(str(btype))})

    if image_parts or parts:
        items.append({"role": "user", "content": image_parts + parts})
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

    text = "\n".join(t for t in text_parts if t)
    return ([{"role": "assistant", "content": text}] if text else []) + calls


# ── Response: Responses → Anthropic ──────────────────────────────────


def responses_stop_reason(response: Mapping) -> str:
    """The Anthropic ``stop_reason`` of a finished Responses *response*."""
    details = response.get("incomplete_details") or {}
    if response.get("status") == "incomplete" and details.get("reason") == "max_output_tokens":
        return "max_tokens"
    called = any(item.get("type") == "function_call" for item in response.get("output") or [])
    return "tool_use" if called else "end_turn"


def responses_to_anthropic_response(
    response: dict, model: str, *, tool_schemas: Mapping[str, dict] | None = None
) -> dict:
    """Convert an OpenAI Responses response to Anthropic Messages format.

    Reasoning items are left out: the route carries no thinking.
    """
    content_blocks: list[dict] = []
    for item in response.get("output") or []:
        if item.get("type") == "message":
            text = "".join(
                part.get("text", "")
                for part in item.get("content") or []
                if part.get("type") == "output_text"
            )
            if text:
                content_blocks.append({"type": "text", "text": text})
        elif item.get("type") == "function_call":
            content_blocks.append(
                _tool_use_block(
                    item.get("call_id") or _gen_id("toolu_"),
                    item.get("name", ""),
                    item.get("arguments") or "{}",
                    tool_schemas,
                )
            )

    usage = response.get("usage") or {}
    return _anthropic_message(
        content_blocks,
        model,
        responses_stop_reason(response),
        usage.get("input_tokens", 0),
        usage.get("output_tokens", 0),
    )
