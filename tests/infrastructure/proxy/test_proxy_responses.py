"""The proxy's OpenAI Responses route: request translation, replies and streaming.

OpenAI's GPT-6 reasoning models take tool calls only on ``/v1/responses`` and
refuse ``reasoning.effort: none``, so the ``openai`` provider's proxy speaks
Responses. No network — ``httpx.AsyncClient`` is faked.
"""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

import osprey.infrastructure.proxy.app as app_module
from osprey.infrastructure.proxy.app import create_proxy_app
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


# ── The app ──────────────────────────────────────────────────────────


class _FakeResp:
    status_code = 200

    def __init__(self, payload: dict):
        self._payload = payload

    def json(self) -> dict:
        return self._payload

    def raise_for_status(self) -> None:
        return None


class _FakeStreamResp:
    status_code = 200

    def __init__(self, lines: list[str]):
        self._lines = lines

    async def __aenter__(self):
        return self

    async def __aexit__(self, *a):
        return False

    async def aiter_lines(self):
        for line in self._lines:
            yield line


def _install(monkeypatch, *, payload=None, lines=None) -> dict:
    captured: dict = {}

    class _FakeAsyncClient:
        def __init__(self, *a, **k):
            pass

        async def aclose(self):
            return None

        async def post(self, url, json=None, headers=None):
            captured["url"], captured["json"], captured["headers"] = url, json, headers
            return _FakeResp(payload)

        def stream(self, _method, url, json=None, headers=None):
            captured["url"], captured["json"], captured["headers"] = url, json, headers
            return _FakeStreamResp(lines)

    monkeypatch.setattr(app_module.httpx, "AsyncClient", _FakeAsyncClient)
    return captured


def _events(raw: str) -> list[tuple[str, dict]]:
    events = []
    for chunk in raw.strip().split("\n\n"):
        name, data = chunk.split("\n", 1)
        events.append((name.removeprefix("event: "), json.loads(data.removeprefix("data: "))))
    return events


def _data(event: dict) -> str:
    return f"event: {event['type']}\ndata: {json.dumps(event)}"


def test_the_openai_provider_speaks_responses():
    assert _request_shape("openai")["openai_route"] == "responses"
    assert _request_shape("vllm")["openai_route"] == "chat_completions"


def test_an_unknown_route_is_refused():
    with pytest.raises(ValueError, match="openai_route"):
        create_proxy_app("https://up.example/v1", openai_route="assistants")  # type: ignore[arg-type]


def test_a_request_goes_to_the_responses_endpoint(monkeypatch):
    captured = _install(
        monkeypatch,
        payload={
            "status": "completed",
            "output": [{"type": "message", "content": [{"type": "output_text", "text": "PONG"}]}],
            "usage": {"input_tokens": 3, "output_tokens": 1},
        },
    )
    app = create_proxy_app("https://api.openai.com/v1", "k", openai_route="responses")

    resp = TestClient(app).post(
        "/v1/messages",
        json={
            "model": "gpt-6-sol",
            "max_tokens": 8,
            "messages": [{"role": "user", "content": "ping"}],
        },
    )

    assert resp.status_code == 200
    assert captured["url"] == "https://api.openai.com/v1/responses"
    assert captured["json"]["input"] == [{"role": "user", "content": "ping"}]
    assert resp.json()["content"] == [{"type": "text", "text": "PONG"}]
    assert resp.json()["usage"] == {"input_tokens": 3, "output_tokens": 1}


def test_a_streamed_reply_translates_text_and_a_function_call(monkeypatch):
    lines = []
    for event in [
        {"type": "response.created", "response": {"status": "in_progress"}},
        {"type": "response.output_item.added", "output_index": 0, "item": {"type": "reasoning"}},
        {"type": "response.output_item.done", "output_index": 0, "item": {"type": "reasoning"}},
        {"type": "response.output_item.added", "output_index": 1, "item": {"type": "message"}},
        {"type": "response.output_text.delta", "output_index": 1, "delta": "Check"},
        {"type": "response.output_text.delta", "output_index": 1, "delta": "ing."},
        {"type": "response.output_item.done", "output_index": 1, "item": {"type": "message"}},
        {
            "type": "response.output_item.added",
            "output_index": 2,
            "item": {"type": "function_call", "call_id": "call_9", "name": "read_pv"},
        },
        {"type": "response.function_call_arguments.delta", "output_index": 2, "delta": '{"name"'},
        {
            "type": "response.function_call_arguments.delta",
            "output_index": 2,
            "delta": ': "X", "count": "2"}',
        },
        {
            "type": "response.output_item.done",
            "output_index": 2,
            "item": {
                "type": "function_call",
                "call_id": "call_9",
                "name": "read_pv",
                "arguments": '{"name": "X", "count": "2"}',
            },
        },
        {
            "type": "response.completed",
            "response": {"status": "completed", "usage": {"input_tokens": 40, "output_tokens": 9}},
        },
    ]:
        lines.extend(_data(event).split("\n"))
        lines.append("")
    captured = _install(monkeypatch, lines=lines)
    app = create_proxy_app("https://api.openai.com/v1", "k", openai_route="responses")

    resp = TestClient(app).post(
        "/v1/messages",
        json={
            "model": "gpt-6-sol",
            "stream": True,
            "tools": [_TOOL],
            "messages": [{"role": "user", "content": "read X twice"}],
        },
    )

    assert captured["url"] == "https://api.openai.com/v1/responses"
    assert "stream_options" not in captured["json"]
    events = _events(resp.text)
    names = [name for name, _ in events]
    assert names == [
        "message_start",
        "content_block_start",
        "content_block_delta",
        "content_block_delta",
        "content_block_stop",
        "content_block_start",
        "content_block_delta",
        "content_block_stop",
        "message_delta",
        "message_stop",
    ]
    assert events[1][1]["index"] == 0
    assert events[5][1]["content_block"] == {
        "type": "tool_use",
        "id": "call_9",
        "name": "read_pv",
        "input": {},
    }
    assert events[5][1]["index"] == 1
    assert json.loads(events[6][1]["delta"]["partial_json"]) == {"name": "X", "count": 2}
    assert events[8][1]["delta"]["stop_reason"] == "tool_use"
    assert events[8][1]["usage"] == {"input_tokens": 40, "output_tokens": 9}


def test_a_failed_stream_becomes_an_error_event(monkeypatch):
    failed = {
        "type": "response.failed",
        "response": {"status": "failed", "error": {"code": "server_error", "message": "boom"}},
    }
    _install(monkeypatch, lines=[*_data(failed).split("\n"), ""])
    app = create_proxy_app("https://api.openai.com/v1", "k", openai_route="responses")

    resp = TestClient(app).post(
        "/v1/messages",
        json={"model": "gpt-6-sol", "stream": True, "messages": [{"role": "user", "content": "x"}]},
    )

    events = _events(resp.text)
    assert events[-1] == (
        "error",
        {"type": "error", "error": {"type": "api_error", "message": "boom"}},
    )
