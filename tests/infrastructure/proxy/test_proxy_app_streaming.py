"""Mock-upstream tests for the proxy's streaming and error paths.

``test_proxy_app_mock.py`` covers the non-streaming happy path, health, auth
fallback and client pooling. This module extends coverage to the parts it
leaves out: the SSE streaming translation (``_stream_proxy``), upstream HTTP
error translation (``_anthropic_error``) on both paths, and the request-error
502 path. No network — ``httpx.AsyncClient`` is faked.
"""

from __future__ import annotations

import json

import httpx
import pytest
from fastapi.testclient import TestClient

import osprey.infrastructure.proxy.app as app_module
from osprey.infrastructure.proxy.app import create_proxy_app


class _FakeStreamResp:
    """Async-context-manager stand-in for ``client.stream(...)``'s response."""

    def __init__(self, status_code: int, lines: list[str] | None = None, body: bytes = b""):
        self.status_code = status_code
        self._lines = lines or []
        self._body = body

    async def __aenter__(self):
        return self

    async def __aexit__(self, *a):
        return False

    async def aiter_lines(self):
        for line in self._lines:
            yield line

    async def aiter_bytes(self):
        yield self._body


def _install_fake_stream_client(monkeypatch, *, stream_resp=None, post_behavior=None):
    """Patch ``app_module.httpx.AsyncClient`` with a streaming-aware fake."""
    captured: dict = {}

    class _FakeAsyncClient:
        def __init__(self, *a, **k):
            pass

        async def aclose(self):
            return None

        # The httpx client this stands in for is called with the body and the headers
        # by keyword.
        def stream(self, _method, url, json=None, headers=None):
            captured["stream_url"] = url
            captured["stream_json"] = json
            captured["stream_headers"] = headers
            return stream_resp

        # The httpx client this stands in for is called with the body and the headers
        # by keyword.
        async def post(self, url, json=None, headers=None):  # noqa: ARG002
            captured["post_url"] = url
            return post_behavior()

    monkeypatch.setattr(app_module.httpx, "AsyncClient", _FakeAsyncClient)
    return captured


#: A request carrying one base64 image.
_IMAGE_MESSAGES = [
    {
        "role": "user",
        "content": [
            {"type": "text", "text": "see"},
            {
                "type": "image",
                "source": {"type": "base64", "media_type": "image/png", "data": "iVBORw0KGgo="},
            },
        ],
    }
]

_IMAGE_REFUSAL = {"error": {"message": "model does not support images"}}

#: vLLM's refusal of a prompt longer than the served window.
_VLLM_PROMPT_TOO_LONG = (
    "This model's maximum context length is 131072 tokens. However, your prompt contains "
    "at least 131073 input tokens, which exceeds this limit even without any output tokens. "
    "Please reduce the length of the input prompt. (parameter=input_tokens, value=131073)"
)

#: vLLM's refusal of a prompt that fits but leaves no room for the requested output.
_VLLM_OUTPUT_TOO_LONG = (
    "This model's maximum context length is 131072 tokens. However, you requested 32000 "
    "output tokens and your prompt contains at least 100001 input tokens, for a total of at "
    "least 132001 tokens. Please reduce the length of the input prompt or the number of "
    "requested output tokens. (parameter=input_tokens, value=100001)"
)

_TASK_UPDATE_SCHEMA = {"type": "object", "properties": {"taskId": {"type": "string"}}}


class _UnreachableStream:
    """A ``client.stream(...)`` whose connection is refused."""

    async def __aenter__(self):
        raise httpx.ConnectError("connection refused")

    async def __aexit__(self, *a):
        return False


def _parse_sse(raw: str) -> list[tuple[str, dict]]:
    """Parse an SSE stream body into a list of (event, data-dict) pairs."""
    events: list[tuple[str, dict]] = []
    event = None
    for line in raw.splitlines():
        if line.startswith("event: "):
            event = line[len("event: ") :]
        elif line.startswith("data: "):
            events.append((event, json.loads(line[len("data: ") :])))
    return events


def _sse_line(payload: dict) -> str:
    return "data: " + json.dumps(payload)


class TestStreaming:
    def test_text_stream_translated_to_anthropic_sse(self, monkeypatch):
        lines = [
            _sse_line({"choices": [{"delta": {"content": "Hel"}, "finish_reason": None}]}),
            _sse_line({"choices": [{"delta": {"content": "lo"}, "finish_reason": None}]}),
            _sse_line(
                {
                    "choices": [{"delta": {}, "finish_reason": "stop"}],
                    "usage": {"completion_tokens": 2},
                }
            ),
            "data: [DONE]",
        ]
        _install_fake_stream_client(monkeypatch, stream_resp=_FakeStreamResp(200, lines=lines))
        app = create_proxy_app("https://up.example/v1", upstream_api_key="k")
        client = TestClient(app)

        resp = client.post(
            "/v1/messages",
            json={
                "model": "m",
                "stream": True,
                "messages": [{"role": "user", "content": "hi"}],
            },
        )
        assert resp.status_code == 200
        events = _parse_sse(resp.text)
        names = [e for e, _ in events]

        assert names[0] == "message_start"
        assert "content_block_start" in names
        # Both text fragments were forwarded as deltas.
        text_deltas = [
            d["delta"]["text"]
            for e, d in events
            if e == "content_block_delta" and d.get("delta", {}).get("type") == "text_delta"
        ]
        assert "".join(text_deltas) == "Hello"
        assert names[-1] == "message_stop"
        # completion_tokens surfaced in the message_delta usage.
        deltas = [d for e, d in events if e == "message_delta"]
        assert deltas and deltas[-1]["usage"]["output_tokens"] == 2

    def test_usage_after_the_finish_chunk_reaches_the_message_delta(self, monkeypatch):
        """With ``include_usage`` the upstream sends usage in a final chunk with no
        choices, after the one carrying ``finish_reason``; it must still be counted."""
        lines = [
            _sse_line({"choices": [{"delta": {"content": "ok"}, "finish_reason": None}]}),
            _sse_line({"choices": [{"delta": {}, "finish_reason": "stop"}]}),
            _sse_line({"choices": [], "usage": {"prompt_tokens": 120, "completion_tokens": 7}}),
            "data: [DONE]",
        ]
        captured = _install_fake_stream_client(
            monkeypatch, stream_resp=_FakeStreamResp(200, lines=lines)
        )
        app = create_proxy_app("https://up.example/v1", upstream_api_key="k")
        resp = TestClient(app).post(
            "/v1/messages",
            json={"model": "m", "stream": True, "messages": [{"role": "user", "content": "hi"}]},
        )
        events = _parse_sse(resp.text)
        names = [e for e, _ in events]

        assert captured["stream_json"]["stream_options"] == {"include_usage": True}
        deltas = [d for e, d in events if e == "message_delta"]
        assert len(deltas) == 1
        assert deltas[0]["delta"]["stop_reason"] == "end_turn"
        assert deltas[0]["usage"] == {"input_tokens": 120, "output_tokens": 7}
        assert names[-1] == "message_stop"
        assert names.count("message_stop") == 1

    def test_tool_call_stream_emits_tool_use_block(self, monkeypatch):
        lines = [
            _sse_line(
                {
                    "choices": [
                        {
                            "delta": {
                                "tool_calls": [
                                    {
                                        "index": 0,
                                        "id": "call_1",
                                        "function": {"name": "read_pv", "arguments": ""},
                                    }
                                ]
                            },
                            "finish_reason": None,
                        }
                    ]
                }
            ),
            _sse_line(
                {
                    "choices": [
                        {
                            "delta": {
                                "tool_calls": [{"index": 0, "function": {"arguments": '{"n": 1}'}}]
                            },
                            "finish_reason": None,
                        }
                    ]
                }
            ),
            _sse_line({"choices": [{"delta": {}, "finish_reason": "tool_calls"}]}),
            "data: [DONE]",
        ]
        _install_fake_stream_client(monkeypatch, stream_resp=_FakeStreamResp(200, lines=lines))
        app = create_proxy_app("https://up.example/v1", upstream_api_key="k")
        client = TestClient(app)

        resp = client.post(
            "/v1/messages",
            json={"model": "m", "stream": True, "messages": [{"role": "user", "content": "x"}]},
        )
        events = _parse_sse(resp.text)

        starts = [d for e, d in events if e == "content_block_start"]
        assert any(s["content_block"].get("type") == "tool_use" for s in starts)
        tool_start = next(s for s in starts if s["content_block"]["type"] == "tool_use")
        assert tool_start["content_block"]["name"] == "read_pv"
        # tool_calls finish reason maps to tool_use stop_reason.
        deltas = [d for e, d in events if e == "message_delta"]
        assert deltas[-1]["delta"]["stop_reason"] == "tool_use"

    def test_stream_without_finish_reason_still_closes_cleanly(self, monkeypatch):
        lines = [
            _sse_line({"choices": [{"delta": {"content": "hi"}, "finish_reason": None}]}),
            "data: [DONE]",
        ]
        _install_fake_stream_client(monkeypatch, stream_resp=_FakeStreamResp(200, lines=lines))
        app = create_proxy_app("https://up.example/v1", upstream_api_key="k")
        client = TestClient(app)

        resp = client.post(
            "/v1/messages",
            json={"model": "m", "stream": True, "messages": [{"role": "user", "content": "x"}]},
        )
        events = _parse_sse(resp.text)
        names = [e for e, _ in events]
        # [DONE] with no finish_reason → fallback close (block stop + end_turn).
        assert names[-1] == "message_stop"
        deltas = [d for e, d in events if e == "message_delta"]
        assert deltas[-1]["delta"]["stop_reason"] == "end_turn"

    def test_an_upstream_error_on_a_stream_keeps_its_status(self, monkeypatch):
        """A refused stream is an HTTP error, not an error event inside a 200:
        the agent decides on retry and recovery by the status."""
        _install_fake_stream_client(
            monkeypatch,
            stream_resp=_FakeStreamResp(500, body=b"upstream boom"),
        )
        app = create_proxy_app("https://up.example/v1", upstream_api_key="k")
        client = TestClient(app)

        resp = client.post(
            "/v1/messages",
            json={"model": "m", "stream": True, "messages": [{"role": "user", "content": "x"}]},
        )
        assert resp.status_code == 500
        assert resp.json() == {
            "type": "error",
            "error": {"type": "api_error", "message": "upstream boom"},
        }

    def test_an_unreachable_upstream_on_a_stream_is_a_502(self, monkeypatch):
        _install_fake_stream_client(monkeypatch, stream_resp=_UnreachableStream())
        app = create_proxy_app("https://up.example/v1", upstream_api_key="k")

        resp = TestClient(app).post(
            "/v1/messages",
            json={"model": "m", "stream": True, "messages": [{"role": "user", "content": "x"}]},
        )
        assert resp.status_code == 502
        assert resp.json()["error"]["type"] == "api_error"

    def test_message_start_carries_the_prompt_size_the_upstream_reports(self, monkeypatch):
        lines = [
            _sse_line(
                {
                    "choices": [{"delta": {"role": "assistant"}, "finish_reason": None}],
                    "usage": {"prompt_tokens": 61839, "completion_tokens": 0},
                }
            ),
            _sse_line({"choices": [{"delta": {"content": "ok"}, "finish_reason": "stop"}]}),
            "data: [DONE]",
        ]
        _install_fake_stream_client(monkeypatch, stream_resp=_FakeStreamResp(200, lines=lines))
        app = create_proxy_app("https://up.example/v1", upstream_api_key="k")
        resp = TestClient(app).post(
            "/v1/messages",
            json={"model": "m", "stream": True, "messages": [{"role": "user", "content": "x"}]},
        )
        events = _parse_sse(resp.text)
        assert events[0][0] == "message_start"
        assert events[0][1]["message"]["usage"]["input_tokens"] == 61839

    def test_a_route_that_reports_usage_per_chunk_is_asked_for_it(self, monkeypatch):
        lines = [
            _sse_line({"choices": [{"delta": {"content": "ok"}, "finish_reason": "stop"}]}),
            "data: [DONE]",
        ]
        captured = _install_fake_stream_client(
            monkeypatch, stream_resp=_FakeStreamResp(200, lines=lines)
        )
        app = create_proxy_app("https://up.example/v1", upstream_api_key="k", usage_per_chunk=True)
        TestClient(app).post(
            "/v1/messages",
            json={"model": "m", "stream": True, "messages": [{"role": "user", "content": "x"}]},
        )
        assert captured["stream_json"]["stream_options"]["continuous_usage_stats"] is True

    def test_a_streamed_tool_call_is_coerced_to_the_offered_schema(self, monkeypatch):
        """An id sent as a number where the tool asks for a string reaches the
        agent as a string, so the tool does not refuse the call."""
        lines = [
            _sse_line(
                {
                    "choices": [
                        {
                            "delta": {
                                "tool_calls": [
                                    {
                                        "index": 0,
                                        "id": "call_1",
                                        "function": {"name": "TaskUpdate", "arguments": '{"task'},
                                    }
                                ]
                            },
                            "finish_reason": None,
                        }
                    ]
                }
            ),
            _sse_line(
                {
                    "choices": [
                        {
                            "delta": {
                                "tool_calls": [{"index": 0, "function": {"arguments": 'Id": 1}'}}]
                            },
                            "finish_reason": "tool_calls",
                        }
                    ]
                }
            ),
            "data: [DONE]",
        ]
        _install_fake_stream_client(monkeypatch, stream_resp=_FakeStreamResp(200, lines=lines))
        app = create_proxy_app("https://up.example/v1", upstream_api_key="k")
        resp = TestClient(app).post(
            "/v1/messages",
            json={
                "model": "m",
                "stream": True,
                "messages": [{"role": "user", "content": "x"}],
                "tools": [{"name": "TaskUpdate", "input_schema": _TASK_UPDATE_SCHEMA}],
            },
        )
        events = _parse_sse(resp.text)
        partial = "".join(
            d["delta"]["partial_json"]
            for e, d in events
            if e == "content_block_delta" and d["delta"]["type"] == "input_json_delta"
        )
        assert json.loads(partial) == {"taskId": "1"}

    def test_streamed_tool_arguments_that_need_nothing_pass_unchanged(self, monkeypatch):
        raw = '{"taskId":  "1"}'
        lines = [
            _sse_line(
                {
                    "choices": [
                        {
                            "delta": {
                                "tool_calls": [
                                    {
                                        "index": 0,
                                        "id": "call_1",
                                        "function": {"name": "TaskUpdate", "arguments": raw},
                                    }
                                ]
                            },
                            "finish_reason": "tool_calls",
                        }
                    ]
                }
            ),
            "data: [DONE]",
        ]
        _install_fake_stream_client(monkeypatch, stream_resp=_FakeStreamResp(200, lines=lines))
        app = create_proxy_app("https://up.example/v1", upstream_api_key="k")
        resp = TestClient(app).post(
            "/v1/messages",
            json={
                "model": "m",
                "stream": True,
                "messages": [{"role": "user", "content": "x"}],
                "tools": [{"name": "TaskUpdate", "input_schema": _TASK_UPDATE_SCHEMA}],
            },
        )
        partial = "".join(
            d["delta"]["partial_json"]
            for e, d in _parse_sse(resp.text)
            if e == "content_block_delta" and d["delta"]["type"] == "input_json_delta"
        )
        assert partial == raw

    def test_a_refused_image_stream_names_the_image(self, monkeypatch):
        _install_fake_stream_client(
            monkeypatch,
            stream_resp=_FakeStreamResp(400, body=json.dumps(_IMAGE_REFUSAL).encode()),
        )
        app = create_proxy_app(
            "https://up.example/v1", upstream_api_key="k", provider="vllm", supports_images=True
        )

        resp = TestClient(app).post(
            "/v1/messages", json={"model": "m", "stream": True, "messages": _IMAGE_MESSAGES}
        )
        assert resp.status_code == 400
        error = resp.json()["error"]
        assert error["type"] == "invalid_request_error"
        assert "Provider 'vllm' refused a request carrying 1 image" in error["message"]
        assert "model does not support images" in error["message"]

    def test_malformed_sse_line_is_skipped(self, monkeypatch):
        lines = [
            "event: ignored-non-data-line",
            "data: not-json-at-all",
            _sse_line({"choices": [{"delta": {"content": "ok"}, "finish_reason": "stop"}]}),
            "data: [DONE]",
        ]
        _install_fake_stream_client(monkeypatch, stream_resp=_FakeStreamResp(200, lines=lines))
        app = create_proxy_app("https://up.example/v1", upstream_api_key="k")
        client = TestClient(app)

        resp = client.post(
            "/v1/messages",
            json={"model": "m", "stream": True, "messages": [{"role": "user", "content": "x"}]},
        )
        # The un-parseable line is dropped; the valid one still produces output.
        events = _parse_sse(resp.text)
        text_deltas = [
            d["delta"]["text"]
            for e, d in events
            if e == "content_block_delta" and d.get("delta", {}).get("type") == "text_delta"
        ]
        assert "".join(text_deltas) == "ok"

    def test_stream_forwards_exactly_the_declared_headers(self, monkeypatch):
        lines = [
            _sse_line({"choices": [{"delta": {"content": "ok"}, "finish_reason": "stop"}]}),
            "data: [DONE]",
        ]
        captured = _install_fake_stream_client(
            monkeypatch, stream_resp=_FakeStreamResp(200, lines=lines)
        )
        app = create_proxy_app(
            "https://up.example/v1", upstream_api_key="k", forward_headers={"X-Corp-Trace"}
        )
        client = TestClient(app)

        resp = client.post(
            "/v1/messages",
            json={"model": "m", "stream": True, "messages": [{"role": "user", "content": "x"}]},
            headers={"X-Corp-Trace": "abc123", "X-Other": "1"},
        )
        assert resp.status_code == 200

        sent = captured["stream_headers"]
        lowered = {k.lower() for k in sent}
        assert "x-corp-trace" in lowered
        assert "x-other" not in lowered
        assert sent["Authorization"] == "Bearer k"


class TestNonStreamErrorTranslation:
    def _error_resp(self, status: int, payload: dict):
        return httpx.Response(
            status_code=status,
            json=payload,
            request=httpx.Request("POST", "http://up.example/v1/chat/completions"),
        )

    def test_401_maps_to_authentication_error(self, monkeypatch):
        resp = self._error_resp(401, {"error": {"message": "bad key"}})

        def _post():
            r = _NonRaisingResp(resp)
            return r

        _install_fake_stream_client(monkeypatch, post_behavior=_post)
        app = create_proxy_app("https://up.example/v1", upstream_api_key="k")
        client = TestClient(app)

        out = client.post(
            "/v1/messages", json={"model": "m", "messages": [{"role": "user", "content": "x"}]}
        )
        assert out.status_code == 401
        body = out.json()
        assert body["error"]["type"] == "authentication_error"
        assert body["error"]["message"] == "bad key"

    @pytest.mark.parametrize(
        ("status", "message", "error_type"),
        [
            pytest.param(429, "slow down", "rate_limit_error", id="429-rate-limit"),
            pytest.param(404, "no model", "not_found_error", id="404-not-found"),
        ],
    )
    def test_status_maps_to_its_error_type(self, monkeypatch, status, message, error_type):
        resp = self._error_resp(status, {"error": {"message": message}})
        _install_fake_stream_client(monkeypatch, post_behavior=lambda: _NonRaisingResp(resp))
        app = create_proxy_app("https://up.example/v1", upstream_api_key="k")
        client = TestClient(app)

        out = client.post(
            "/v1/messages", json={"model": "m", "messages": [{"role": "user", "content": "x"}]}
        )
        assert out.status_code == status
        assert out.json()["error"]["type"] == error_type

    def _post_error(self, monkeypatch, status, payload, messages=None, **app_kwargs):
        resp = self._error_resp(status, payload)
        _install_fake_stream_client(monkeypatch, post_behavior=lambda: _NonRaisingResp(resp))
        app = create_proxy_app("https://up.example/v1", upstream_api_key="k", **app_kwargs)
        messages = messages or [{"role": "user", "content": "x"}]
        return TestClient(app).post("/v1/messages", json={"model": "m", "messages": messages})

    @pytest.mark.parametrize(
        ("status", "err_type", "message"),
        [
            pytest.param(400, "invalid_request_error", "bad field", id="400-invalid-request"),
            pytest.param(413, "request_too_large", "too big", id="413-request-too-large"),
        ],
    )
    def test_status_maps_to_its_error_type_and_keeps_the_message(
        self, monkeypatch, status, err_type, message
    ):
        out = self._post_error(monkeypatch, status, {"error": {"message": message}})
        assert out.status_code == status
        assert out.json()["error"] == {"type": err_type, "message": message}

    def test_a_refused_image_request_names_the_image(self, monkeypatch):
        out = self._post_error(
            monkeypatch,
            400,
            _IMAGE_REFUSAL,
            _IMAGE_MESSAGES,
            provider="vllm",
            supports_images=True,
        )
        assert out.status_code == 400
        error = out.json()["error"]
        assert error["type"] == "invalid_request_error"
        assert "Provider 'vllm' refused a request carrying 1 image" in error["message"]
        assert "model does not support images" in error["message"]
        assert "supports_images: false" in error["message"]

    def test_a_server_error_on_an_image_request_is_not_blamed_on_the_image(self, monkeypatch):
        out = self._post_error(
            monkeypatch,
            500,
            {"error": {"message": "internal"}},
            _IMAGE_MESSAGES,
            provider="vllm",
            supports_images=True,
        )
        assert out.status_code == 500
        assert out.json()["error"] == {"type": "api_error", "message": "internal"}

    @pytest.mark.parametrize("messages", [None, _IMAGE_MESSAGES], ids=["text", "with-image"])
    def test_a_prompt_over_the_window_reads_as_prompt_too_long(self, monkeypatch, messages):
        """The agent compacts on Anthropic's own wording, and a length refusal
        is not blamed on an image the request happens to carry."""
        out = self._post_error(
            monkeypatch,
            400,
            {"error": {"message": _VLLM_PROMPT_TOO_LONG}},
            messages,
            provider="vllm",
            supports_images=True,
        )
        assert out.status_code == 400
        assert out.json()["error"] == {
            "type": "invalid_request_error",
            "message": "prompt is too long: 131073 tokens > 131072 maximum",
        }

    def test_requested_output_over_the_window_reads_as_anthropics_max_tokens_error(
        self, monkeypatch
    ):
        out = self._post_error(monkeypatch, 400, {"error": {"message": _VLLM_OUTPUT_TOO_LONG}})
        assert out.json()["error"]["message"] == (
            "input length and `max_tokens` exceed context limit: 100001 + 32000 > 131072, "
            "decrease input length or `max_tokens` and try again"
        )

    def test_a_streamed_prompt_over_the_window_reads_as_prompt_too_long(self, monkeypatch):
        body = json.dumps({"error": {"message": _VLLM_PROMPT_TOO_LONG}}).encode()
        _install_fake_stream_client(monkeypatch, stream_resp=_FakeStreamResp(400, body=body))
        app = create_proxy_app("https://up.example/v1", upstream_api_key="k")
        resp = TestClient(app).post(
            "/v1/messages",
            json={"model": "m", "stream": True, "messages": [{"role": "user", "content": "x"}]},
        )
        assert resp.status_code == 400
        assert resp.json()["error"]["message"] == (
            "prompt is too long: 131073 tokens > 131072 maximum"
        )

    def test_a_tool_call_is_coerced_to_the_offered_schema(self, monkeypatch):
        upstream = {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "c1",
                                "type": "function",
                                "function": {"name": "TaskUpdate", "arguments": '{"taskId": 1}'},
                            }
                        ],
                    },
                    "finish_reason": "tool_calls",
                }
            ]
        }
        ok = httpx.Response(
            200, json=upstream, request=httpx.Request("POST", "http://up.example/v1")
        )
        _install_fake_stream_client(monkeypatch, post_behavior=lambda: ok)
        app = create_proxy_app("https://up.example/v1", upstream_api_key="k")
        out = TestClient(app).post(
            "/v1/messages",
            json={
                "model": "m",
                "messages": [{"role": "user", "content": "x"}],
                "tools": [{"name": "TaskUpdate", "input_schema": _TASK_UPDATE_SCHEMA}],
            },
        )
        assert out.json()["content"][0]["input"] == {"taskId": "1"}

    def test_request_error_maps_to_502(self, monkeypatch):
        def _post():
            raise httpx.ConnectError("connection refused")

        _install_fake_stream_client(monkeypatch, post_behavior=_post)
        app = create_proxy_app("https://up.example/v1", upstream_api_key="k")
        client = TestClient(app)

        out = client.post(
            "/v1/messages", json={"model": "m", "messages": [{"role": "user", "content": "x"}]}
        )
        assert out.status_code == 502
        assert out.json()["error"]["type"] == "api_error"


def _responses_lines(*events: dict) -> list[str]:
    """Responses SSE lines carrying *events*."""
    return [line for e in events for line in (f"event: {e['type']}", _sse_line(e), "")]


class TestResponsesRoute:
    """The ``openai_route="responses"`` app: OpenAI's ``/v1/responses``."""

    def test_a_request_goes_to_the_responses_endpoint(self, monkeypatch):
        reply = {
            "status": "completed",
            "output": [{"type": "message", "content": [{"type": "output_text", "text": "PONG"}]}],
            "usage": {"input_tokens": 3, "output_tokens": 1},
        }
        captured = _install_fake_stream_client(
            monkeypatch,
            post_behavior=lambda: httpx.Response(
                200, json=reply, request=httpx.Request("POST", "http://x")
            ),
        )
        app = create_proxy_app("https://api.openai.com/v1", "k", openai_route="responses")

        resp = TestClient(app).post(
            "/v1/messages",
            json={"model": "gpt-6-sol", "messages": [{"role": "user", "content": "ping"}]},
        )

        assert captured["post_url"] == "https://api.openai.com/v1/responses"
        assert resp.json()["content"] == [{"type": "text", "text": "PONG"}]
        assert resp.json()["usage"] == {"input_tokens": 3, "output_tokens": 1}

    def test_a_streamed_reply_translates_text_and_a_function_call(self, monkeypatch):
        call = {"type": "function_call", "call_id": "call_9", "name": "task_update"}
        done_call = {**call, "arguments": '{"taskId": 7}'}
        lines = _responses_lines(
            {"type": "response.created", "response": {"status": "in_progress"}},
            {
                "type": "response.output_item.added",
                "output_index": 0,
                "item": {"type": "reasoning"},
            },
            {"type": "response.output_item.done", "output_index": 0, "item": {"type": "reasoning"}},
            {"type": "response.output_item.added", "output_index": 1, "item": {"type": "message"}},
            {"type": "response.output_text.delta", "output_index": 1, "delta": "Check"},
            {"type": "response.output_text.delta", "output_index": 1, "delta": "ing."},
            {"type": "response.output_item.done", "output_index": 1, "item": {"type": "message"}},
            {"type": "response.output_item.added", "output_index": 2, "item": call},
            {"type": "response.function_call_arguments.delta", "output_index": 2, "delta": "{"},
            {"type": "response.output_item.done", "output_index": 2, "item": done_call},
            {
                "type": "response.completed",
                "response": {
                    "status": "completed",
                    "output": [done_call],
                    "usage": {"input_tokens": 40, "output_tokens": 9},
                },
            },
        )
        captured = _install_fake_stream_client(
            monkeypatch, stream_resp=_FakeStreamResp(200, lines=lines)
        )
        app = create_proxy_app("https://api.openai.com/v1", "k", openai_route="responses")

        resp = TestClient(app).post(
            "/v1/messages",
            json={
                "model": "gpt-6-sol",
                "stream": True,
                "tools": [{"name": "task_update", "input_schema": _TASK_UPDATE_SCHEMA}],
                "messages": [{"role": "user", "content": "x"}],
            },
        )

        assert captured["stream_url"] == "https://api.openai.com/v1/responses"
        events = _parse_sse(resp.text)
        assert [name for name, _ in events] == [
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
        assert events[5][1]["index"] == 1
        assert events[5][1]["content_block"]["id"] == "call_9"
        # The id sent as a number reaches the tool as the string its schema asks for.
        assert json.loads(events[6][1]["delta"]["partial_json"]) == {"taskId": "7"}
        assert events[8][1]["delta"]["stop_reason"] == "tool_use"
        assert events[8][1]["usage"] == {"input_tokens": 40, "output_tokens": 9}

    def test_a_failed_stream_becomes_an_error_event(self, monkeypatch):
        failed = {
            "type": "response.failed",
            "response": {"status": "failed", "error": {"message": "boom"}},
        }
        _install_fake_stream_client(
            monkeypatch, stream_resp=_FakeStreamResp(200, lines=_responses_lines(failed))
        )
        app = create_proxy_app("https://api.openai.com/v1", "k", openai_route="responses")

        resp = TestClient(app).post(
            "/v1/messages",
            json={
                "model": "gpt-6-sol",
                "stream": True,
                "messages": [{"role": "user", "content": "x"}],
            },
        )

        assert _parse_sse(resp.text)[-1] == (
            "error",
            {"type": "error", "error": {"type": "api_error", "message": "boom"}},
        )


class _NonRaisingResp:
    """Wrap a real httpx.Response so raise_for_status raises HTTPStatusError.

    The proxy calls ``resp.raise_for_status()``; we delegate to the wrapped
    response's status so 4xx/5xx codes trigger the error-translation branch.
    """

    def __init__(self, response: httpx.Response):
        self._response = response
        self.status_code = response.status_code
        self.text = response.text

    def json(self):
        return self._response.json()

    def raise_for_status(self):
        raise httpx.HTTPStatusError("err", request=self._response.request, response=self._response)
