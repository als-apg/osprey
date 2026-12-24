"""Translation between the Anthropic Messages API and OpenAI Responses.

The app's Responses route is tested in ``test_proxy_app_streaming.py``.
"""

from __future__ import annotations

import json

from osprey.infrastructure.proxy.lifecycle import _request_shape
from osprey.infrastructure.proxy.responses_translator import (
    anthropic_to_responses_request,
    responses_to_anthropic_response,
)

_TOOL = {
    "name": "read_pv",
    "description": "Read a PV",
    "input_schema": {
        "type": "object",
        "properties": {"name": {"type": "string"}, "count": {"type": "integer"}},
        "required": ["name"],
    },
}


# ── Request translation ──────────────────────────────────────────────


def test_a_tool_conversation_becomes_responses_input_items():
    translated = anthropic_to_responses_request(
        {
            "model": "gpt-6-sol",
            "system": "You run a beamline.",
            "max_tokens": 64,
            "tools": [_TOOL],
            "tool_choice": {"type": "tool", "name": "read_pv"},
            "messages": [
                {"role": "user", "content": "Read SR:CURRENT"},
                {
                    "role": "assistant",
                    "content": [
                        {"type": "text", "text": "Reading it."},
                        {
                            "type": "tool_use",
                            "id": "toolu_1",
                            "name": "read_pv",
                            "input": {"name": "SR:CURRENT"},
                        },
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "tool_result", "tool_use_id": "toolu_1", "content": "500.1"},
                        {"type": "text", "text": "Thanks"},
                    ],
                },
            ],
        }
    )
    body = translated.body

    assert body["instructions"] == "You run a beamline."
    assert body["max_output_tokens"] == 64
    assert body["store"] is False
    assert "reasoning" not in body
    assert "messages" not in body
    assert body["tools"] == [
        {
            "type": "function",
            "name": "read_pv",
            "description": "Read a PV",
            "parameters": _TOOL["input_schema"],
            "strict": False,
        }
    ]
    assert body["tool_choice"] == {"type": "function", "name": "read_pv"}
    assert body["input"] == [
        {"role": "user", "content": "Read SR:CURRENT"},
        {"role": "assistant", "content": "Reading it."},
        {
            "type": "function_call",
            "call_id": "toolu_1",
            "name": "read_pv",
            "arguments": json.dumps({"name": "SR:CURRENT"}),
        },
        {"type": "function_call_output", "call_id": "toolu_1", "output": "500.1"},
        {"role": "user", "content": [{"type": "input_text", "text": "Thanks"}]},
    ]
    assert translated.tool_schemas == {"read_pv": _TOOL["input_schema"]}


def test_a_tool_image_rides_the_user_message_after_the_outputs():
    translated = anthropic_to_responses_request(
        {
            "model": "gpt-6-sol",
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "toolu_1",
                            "content": [
                                {
                                    "type": "image",
                                    "source": {
                                        "type": "base64",
                                        "media_type": "image/png",
                                        "data": "AAAA",
                                    },
                                }
                            ],
                        }
                    ],
                }
            ],
        },
        supports_images=True,
    )

    output, message = translated.body["input"]
    assert output["type"] == "function_call_output"
    assert message["content"][1] == {
        "type": "input_image",
        "image_url": "data:image/png;base64,AAAA",
    }
    assert translated.images_sent == 1


def test_what_responses_cannot_carry_is_named_as_dropped():
    translated = anthropic_to_responses_request(
        {
            "model": "gpt-6-sol",
            "temperature": 0.2,
            "stop_sequences": ["END"],
            "thinking": {"type": "enabled", "budget_tokens": 1024},
            "messages": [{"role": "user", "content": "hi"}],
        },
        accepts_temperature=False,
    )

    assert "temperature" not in translated.body
    assert "stop" not in translated.body
    assert translated.dropped == {"temperature", "stop sequences", "thinking"}


# ── Replies ──────────────────────────────────────────────────────────


def test_a_responses_reply_with_a_function_call_reads_as_tool_use():
    reply = responses_to_anthropic_response(
        {
            "status": "completed",
            "output": [
                {"type": "reasoning", "id": "rs_1", "summary": []},
                {
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "Checking."}],
                },
                {
                    "type": "function_call",
                    "call_id": "call_9",
                    "name": "read_pv",
                    "arguments": '{"name": "SR:CURRENT", "count": "3"}',
                },
            ],
            "usage": {"input_tokens": 12, "output_tokens": 5},
        },
        "gpt-6-sol",
        tool_schemas={"read_pv": _TOOL["input_schema"]},
    )

    assert reply["content"] == [
        {"type": "text", "text": "Checking."},
        {
            "type": "tool_use",
            "id": "call_9",
            "name": "read_pv",
            "input": {"name": "SR:CURRENT", "count": 3},
        },
    ]
    assert reply["stop_reason"] == "tool_use"
    assert reply["usage"] == {"input_tokens": 12, "output_tokens": 5}


def test_an_incomplete_reply_at_the_token_cap_reads_as_max_tokens():
    reply = responses_to_anthropic_response(
        {
            "status": "incomplete",
            "incomplete_details": {"reason": "max_output_tokens"},
            "output": [],
        },
        "gpt-6-sol",
    )
    assert reply["stop_reason"] == "max_tokens"


def test_only_the_openai_provider_speaks_responses():
    assert _request_shape("openai")["openai_route"] == "responses"
    assert _request_shape("vllm")["openai_route"] == "chat_completions"
