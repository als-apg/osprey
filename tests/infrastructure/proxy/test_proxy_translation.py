"""L2a — deterministic unit tests for the Anthropic<->OpenAI translation layer.

These exercise the pure functions in osprey.infrastructure.proxy.translator with
no network, establishing that the Route B mechanism (Claude Code speaks Anthropic
to the local proxy; proxy speaks OpenAI to the upstream) translates text AND tool
calls correctly. This is the core of "CBORG self-hosted models in Claude Code".

Experiment branch: experiment/cborg-claude-code (issue #259).
"""

from __future__ import annotations

import ast
import inspect
import json

import pytest

from osprey.infrastructure.proxy import translator
from osprey.infrastructure.proxy.translator import (
    _IMAGE_SOURCE_NOT_CARRIED,
    anthropic_to_openai_request,
    coerce_tool_input,
    make_message_start,
    openai_to_anthropic_response,
)


def _png_block(data: str = "iVBORw0KGgo=") -> dict:
    """A base64 ``image/png`` content block."""
    return {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": data}}


def _tool_use_turn(*ids: str) -> dict:
    """An assistant turn calling ``read_screen`` once per id."""
    return {
        "role": "assistant",
        "content": [{"type": "tool_use", "id": i, "name": "read_screen", "input": {}} for i in ids],
    }


# ── Request translation: Anthropic → OpenAI ──────────────────────────


def test_system_and_user_text_request():
    body = {
        "model": "cborg-coder",
        "system": "You are a control-system assistant.",
        "messages": [{"role": "user", "content": "What is a PV?"}],
        "max_tokens": 64,
    }
    out = anthropic_to_openai_request(body).body
    assert out["model"] == "cborg-coder"
    assert out["max_tokens"] == 64
    assert out["messages"][0] == {
        "role": "system",
        "content": "You are a control-system assistant.",
    }
    assert out["messages"][1] == {"role": "user", "content": "What is a PV?"}


def test_a_streamed_request_asks_the_upstream_for_token_usage():
    """OpenAI-protocol servers report usage on a stream only when asked, and the
    agent's token accounting comes from that report."""
    body = {"model": "m", "stream": True, "messages": [{"role": "user", "content": "hi"}]}
    assert anthropic_to_openai_request(body).body["stream_options"] == {"include_usage": True}


def test_a_streamed_request_asks_for_usage_on_every_chunk_where_the_route_reports_it():
    """vLLM reports the prompt size on its first chunk only when asked; the
    proxy then puts it in ``message_start``."""
    body = {"model": "m", "stream": True, "messages": [{"role": "user", "content": "hi"}]}
    out = anthropic_to_openai_request(body, usage_per_chunk=True).body
    assert out["stream_options"] == {"include_usage": True, "continuous_usage_stats": True}


def test_a_non_streamed_request_carries_no_stream_options():
    body = {"model": "m", "messages": [{"role": "user", "content": "hi"}]}
    assert "stream_options" not in anthropic_to_openai_request(body).body


def test_system_as_block_list_is_flattened():
    body = {
        "model": "cborg-coder",
        "system": [
            {"type": "text", "text": "Line one."},
            {"type": "text", "text": "Line two."},
        ],
        "messages": [{"role": "user", "content": "hi"}],
    }
    out = anthropic_to_openai_request(body).body
    assert out["messages"][0] == {"role": "system", "content": "Line one.\nLine two."}


def test_embedded_system_message_is_hoisted_not_dropped():
    """A ``role: system`` entry *inside* ``messages`` must be preserved as an
    OpenAI system message, not silently dropped (issue #285).

    The Anthropic Messages API places the system prompt in the top-level
    ``system`` field, so a strict gateway rejects a ``role: system`` entry in
    the array. The proxy used to drop it on the floor, silently losing the
    instruction; it must hoist it into an OpenAI system message instead.
    """
    body = {
        "model": "cborg-coder",
        "messages": [
            {"role": "system", "content": "You are the channel-finder subagent."},
            {"role": "user", "content": "find PV X"},
        ],
    }
    out = anthropic_to_openai_request(body).body
    roles = [m["role"] for m in out["messages"]]
    assert roles == ["system", "user"]
    assert out["messages"][0] == {
        "role": "system",
        "content": "You are the channel-finder subagent.",
    }
    assert out["messages"][1] == {"role": "user", "content": "find PV X"}


def test_embedded_system_block_list_is_flattened():
    """A ``role: system`` message whose content is a block list is flattened
    to text, mirroring how the top-level ``system`` field is handled."""
    body = {
        "model": "cborg-coder",
        "messages": [
            {
                "role": "system",
                "content": [
                    {"type": "text", "text": "Line one."},
                    {"type": "text", "text": "Line two."},
                ],
            },
            {"role": "user", "content": "hi"},
        ],
    }
    out = anthropic_to_openai_request(body).body
    assert out["messages"][0] == {"role": "system", "content": "Line one.\nLine two."}
    assert out["messages"][1] == {"role": "user", "content": "hi"}


def test_top_level_and_embedded_system_become_one_system_message():
    """A top-level ``system`` and an embedded ``role: system`` entry reach the
    upstream as one system message, top-level text first. Some chat templates
    render every tool definition once per system message, so a second one
    doubles the prompt."""
    body = {
        "model": "cborg-coder",
        "system": "Top-level system.",
        "messages": [
            {"role": "system", "content": "Embedded system."},
            {"role": "user", "content": "go"},
        ],
    }
    out = anthropic_to_openai_request(body).body
    assert out["messages"] == [
        {"role": "system", "content": "Top-level system.\n\nEmbedded system."},
        {"role": "user", "content": "go"},
    ]


def test_a_system_entry_later_in_the_conversation_joins_the_leading_one():
    body = {
        "model": "m",
        "system": "Base.",
        "messages": [
            {"role": "user", "content": "one"},
            {"role": "assistant", "content": "two"},
            {"role": "system", "content": "Late note."},
            {"role": "user", "content": "three"},
        ],
    }
    out = anthropic_to_openai_request(body).body
    assert [m["role"] for m in out["messages"]] == ["system", "user", "assistant", "user"]
    assert out["messages"][0]["content"] == "Base.\n\nLate note."


def test_tool_definitions_become_openai_functions():
    body = {
        "model": "cborg-coder",
        "messages": [{"role": "user", "content": "read PV X"}],
        "tools": [
            {
                "name": "read_pv",
                "description": "Read a process variable.",
                "input_schema": {
                    "type": "object",
                    "properties": {"name": {"type": "string"}},
                    "required": ["name"],
                },
            }
        ],
        "tool_choice": {"type": "any"},
    }
    out = anthropic_to_openai_request(body).body
    assert out["tool_choice"] == "required"  # any → required
    assert out["tools"][0]["type"] == "function"
    fn = out["tools"][0]["function"]
    assert fn["name"] == "read_pv"
    assert fn["description"] == "Read a process variable."
    assert fn["parameters"]["properties"]["name"]["type"] == "string"


def test_tool_choice_specific_tool_maps_to_function():
    body = {
        "model": "cborg-coder",
        "messages": [{"role": "user", "content": "x"}],
        "tools": [{"name": "read_pv", "input_schema": {}}],
        "tool_choice": {"type": "tool", "name": "read_pv"},
    }
    out = anthropic_to_openai_request(body).body
    assert out["tool_choice"] == {"type": "function", "function": {"name": "read_pv"}}


def test_assistant_tool_use_and_user_tool_result_roundtrip():
    """A full tool-call turn must preserve the tool_use_id <-> tool_call_id link."""
    body = {
        "model": "cborg-coder",
        "messages": [
            {"role": "user", "content": "read PV X"},
            {
                "role": "assistant",
                "content": [
                    {"type": "text", "text": "Calling the tool."},
                    {
                        "type": "tool_use",
                        "id": "toolu_abc",
                        "name": "read_pv",
                        "input": {"name": "X"},
                    },
                ],
            },
            {
                "role": "user",
                "content": [{"type": "tool_result", "tool_use_id": "toolu_abc", "content": "3.14"}],
            },
        ],
    }
    out = anthropic_to_openai_request(body).body
    roles = [m["role"] for m in out["messages"]]
    assert roles == ["user", "assistant", "tool"]

    assistant = out["messages"][1]
    assert assistant["content"] == "Calling the tool."
    tc = assistant["tool_calls"][0]
    assert tc["id"] == "toolu_abc"
    assert tc["function"]["name"] == "read_pv"
    assert json.loads(tc["function"]["arguments"]) == {"name": "X"}

    tool_msg = out["messages"][2]
    assert tool_msg["tool_call_id"] == "toolu_abc"  # link preserved
    assert tool_msg["content"] == "3.14"


def test_thinking_blocks_are_stripped():
    """Open models via OpenAI format can't take Anthropic thinking blocks."""
    body = {
        "model": "cborg-coder",
        "messages": [
            {
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": "secret reasoning"},
                    {"type": "text", "text": "answer"},
                ],
            }
        ],
    }
    out = anthropic_to_openai_request(body)
    assert out.body["messages"][0]["content"] == "answer"
    assert "thinking" not in json.dumps(out.body)
    assert out.dropped == {"thinking"}


def test_the_request_keeps_max_tokens_and_temperature_by_default():
    body = {
        "model": "cborg-coder",
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 64,
        "temperature": 0.0,
    }
    out = anthropic_to_openai_request(body)
    assert out.body["max_tokens"] == 64
    assert out.body["temperature"] == 0.0
    assert "max_completion_tokens" not in out.body
    assert out.dropped == frozenset()


def test_the_token_cap_goes_out_under_the_declared_parameter():
    """OpenAI's own API refuses max_tokens on its reasoning models."""
    body = {
        "model": "gpt-6-sol",
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 64,
    }
    out = anthropic_to_openai_request(body, max_tokens_param="max_completion_tokens").body
    assert out["max_completion_tokens"] == 64
    assert "max_tokens" not in out


def test_no_temperature_goes_out_where_the_upstream_refuses_one():
    body = {
        "model": "gpt-6-sol",
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 64,
        "temperature": 0.0,
    }
    out = anthropic_to_openai_request(
        body, max_tokens_param="max_completion_tokens", accepts_temperature=False
    )
    assert "temperature" not in out.body
    assert out.body["max_completion_tokens"] == 64
    assert "temperature" in out.dropped


# ── Images, and what the route does not carry ────────────────────────

#: The note the model reads in place of a kind of content the route does not carry.
_NOT_CARRIED_NOTE = "[{kind} not sent: this provider's route does not carry it]"

_PDF = {
    "type": "document",
    "source": {"type": "base64", "media_type": "application/pdf", "data": "JVBERi0="},
}


def test_a_text_only_request_translates_as_before():
    body = {
        "model": "m",
        "messages": [
            _tool_use_turn("toolu_1"),
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "toolu_1",
                        "content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}],
                    },
                    {"type": "text", "text": "one"},
                    {"type": "text", "text": "two"},
                ],
            },
        ],
    }
    out = anthropic_to_openai_request(body, supports_images=True)
    assert out.body["messages"][1:] == [
        {"role": "tool", "tool_call_id": "toolu_1", "content": "a\nb"},
        {"role": "user", "content": "one\ntwo"},
    ]
    assert out.dropped == frozenset()
    assert out.images_sent == 0


def test_a_user_image_becomes_a_data_url_part_where_the_route_takes_images():
    body = {
        "model": "m",
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "before"},
                    _png_block(),
                    {"type": "text", "text": "after"},
                ],
            }
        ],
    }
    out = anthropic_to_openai_request(body, supports_images=True)
    assert out.body["messages"] == [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "before"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}},
                {"type": "text", "text": "after"},
            ],
        }
    ]
    assert out.images_sent == 1
    assert out.dropped == frozenset()


def test_a_url_image_passes_its_url_through():
    block = {"type": "image", "source": {"type": "url", "url": "https://example.test/a.png"}}
    body = {"model": "m", "messages": [{"role": "user", "content": [block]}]}
    out = anthropic_to_openai_request(body, supports_images=True)
    assert out.body["messages"][0]["content"] == [
        {"type": "image_url", "image_url": {"url": "https://example.test/a.png"}}
    ]
    assert out.images_sent == 1


def test_a_tool_result_image_rides_the_next_user_message():
    body = {
        "model": "m",
        "messages": [
            _tool_use_turn("toolu_1"),
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "toolu_1",
                        "content": [{"type": "text", "text": "shot"}, _png_block()],
                    },
                    {"type": "text", "text": "look"},
                ],
            },
        ],
    }
    out = anthropic_to_openai_request(body, supports_images=True)
    messages = out.body["messages"]
    assert [m["role"] for m in messages] == ["assistant", "tool", "user"]
    assert messages[1] == {
        "role": "tool",
        "tool_call_id": "toolu_1",
        "content": "shot\n[image: sent in the next user message]",
    }
    assert messages[2]["content"] == [
        {"type": "text", "text": "Images returned by tool call toolu_1:"},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}},
        {"type": "text", "text": "look"},
    ]
    assert out.images_sent == 1


def test_images_from_two_tool_results_follow_both_tool_messages():
    body = {
        "model": "m",
        "messages": [
            _tool_use_turn("toolu_1", "toolu_2"),
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "toolu_1",
                        "content": [_png_block("QQ==")],
                    },
                    {
                        "type": "tool_result",
                        "tool_use_id": "toolu_2",
                        "content": [_png_block("Qg==")],
                    },
                ],
            },
        ],
    }
    out = anthropic_to_openai_request(body, supports_images=True)
    messages = out.body["messages"]
    assert [m["role"] for m in messages] == ["assistant", "tool", "tool", "user"]
    assert messages[3]["content"] == [
        {"type": "text", "text": "Images returned by tool call toolu_1:"},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,QQ=="}},
        {"type": "text", "text": "Images returned by tool call toolu_2:"},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,Qg=="}},
    ]
    assert out.images_sent == 2


@pytest.mark.parametrize("where", ["user", "tool_result"])
def test_an_image_on_a_route_without_images_is_named_in_the_turn(where):
    if where == "user":
        messages = [{"role": "user", "content": [{"type": "text", "text": "see"}, _png_block()]}]
    else:
        messages = [
            _tool_use_turn("toolu_1"),
            {
                "role": "user",
                "content": [
                    {"type": "tool_result", "tool_use_id": "toolu_1", "content": [_png_block()]}
                ],
            },
        ]
    out = anthropic_to_openai_request({"model": "m", "messages": messages})
    assert _NOT_CARRIED_NOTE.format(kind="image") in json.dumps(out.body)
    assert "image_url" not in json.dumps(out.body)
    assert "image" in out.dropped
    assert out.images_sent == 0


def test_an_image_by_file_reference_is_named_as_not_carried():
    block = {"type": "image", "source": {"type": "file", "file_id": "file_1"}}
    body = {"model": "m", "messages": [{"role": "user", "content": [block]}]}
    out = anthropic_to_openai_request(body, supports_images=True)
    assert out.body["messages"] == [{"role": "user", "content": _IMAGE_SOURCE_NOT_CARRIED}]
    assert "image reference" in out.dropped
    assert out.images_sent == 0


def test_a_document_is_named_in_the_turn():
    body = {
        "model": "m",
        "messages": [{"role": "user", "content": [{"type": "text", "text": "read"}, _PDF]}],
    }
    out = anthropic_to_openai_request(body, supports_images=True)
    assert out.body["messages"][0]["content"] == "read\n" + _NOT_CARRIED_NOTE.format(
        kind="document"
    )
    assert "document" in out.dropped


@pytest.mark.parametrize(
    ("block", "kind"),
    [
        (_png_block(), "image"),
        (_PDF, "document"),
        ({"type": "container_upload"}, "container_upload"),
    ],
)
@pytest.mark.parametrize("where", ["user", "tool_result"])
def test_every_kind_the_route_does_not_carry_reads_the_same_note(block, kind, where):
    if where == "user":
        messages = [{"role": "user", "content": [block]}]
    else:
        messages = [
            _tool_use_turn("toolu_1"),
            {
                "role": "user",
                "content": [{"type": "tool_result", "tool_use_id": "toolu_1", "content": [block]}],
            },
        ]
    out = anthropic_to_openai_request({"model": "m", "messages": messages})
    assert out.body["messages"][-1]["content"] == _NOT_CARRIED_NOTE.format(kind=kind)
    assert kind in out.dropped


def test_one_producer_writes_every_not_carried_note():
    tree = ast.parse(inspect.getsource(translator))
    producer = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "_not_carried"
    )
    inside = {id(node) for node in ast.walk(producer)}
    others = [
        node.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant)
        and isinstance(node.value, str)
        and " not sent:" in node.value
        and id(node) not in inside
        and node.value != _IMAGE_SOURCE_NOT_CARRIED
    ]
    assert others == []


def test_a_thinking_request_is_named_as_dropped():
    body = {
        "model": "m",
        "messages": [{"role": "user", "content": "hi"}],
        "thinking": {"type": "enabled", "budget_tokens": 1024},
    }
    out = anthropic_to_openai_request(body)
    assert "thinking" not in out.body
    assert out.dropped == {"thinking"}


def test_disabled_thinking_is_not_a_drop():
    body = {
        "model": "m",
        "messages": [{"role": "user", "content": "hi"}],
        "thinking": {"type": "disabled"},
    }
    assert anthropic_to_openai_request(body).dropped == frozenset()


# ── Response translation: OpenAI → Anthropic ─────────────────────────


def test_text_response_translation():
    openai_resp = {
        "choices": [
            {"message": {"role": "assistant", "content": "A PV is..."}, "finish_reason": "stop"}
        ],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5},
    }
    out = openai_to_anthropic_response(openai_resp, "cborg-coder")
    assert out["type"] == "message"
    assert out["role"] == "assistant"
    assert out["model"] == "cborg-coder"
    assert out["stop_reason"] == "end_turn"
    assert out["content"] == [{"type": "text", "text": "A PV is..."}]
    assert out["usage"] == {"input_tokens": 10, "output_tokens": 5}


def test_tool_call_response_translation():
    openai_resp = {
        "choices": [
            {
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_xyz",
                            "type": "function",
                            "function": {"name": "read_pv", "arguments": '{"name": "X"}'},
                        }
                    ],
                },
                "finish_reason": "tool_calls",
            }
        ],
        "usage": {"prompt_tokens": 12, "completion_tokens": 8},
    }
    out = openai_to_anthropic_response(openai_resp, "cborg-coder")
    assert out["stop_reason"] == "tool_use"  # tool_calls → tool_use
    block = out["content"][0]
    assert block["type"] == "tool_use"
    assert block["id"] == "call_xyz"
    assert block["name"] == "read_pv"
    assert block["input"] == {"name": "X"}


def test_malformed_tool_arguments_dont_crash():
    """Open models sometimes emit invalid JSON in tool arguments."""
    openai_resp = {
        "choices": [
            {
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "c1",
                            "type": "function",
                            "function": {"name": "f", "arguments": "{not json"},
                        }
                    ],
                },
                "finish_reason": "tool_calls",
            }
        ],
    }
    out = openai_to_anthropic_response(openai_resp, "cborg-coder")
    block = out["content"][0]
    assert block["type"] == "tool_use"
    assert block["input"] == {"raw": "{not json"}  # falls back, no crash


def test_message_start_carries_the_prompt_size():
    event = make_message_start("m", "msg_1", input_tokens=61839)
    data = json.loads(event.split("data: ", 1)[1])
    assert data["message"]["usage"] == {"input_tokens": 61839, "output_tokens": 0}


# ── Tool-call arguments coerced to the offered schema ────────────────

_TASK_UPDATE_SCHEMA = {
    "type": "object",
    "properties": {
        "taskId": {"type": "string"},
        "limit": {"type": "integer"},
        "ratio": {"type": "number"},
        "done": {"type": "boolean"},
        "tags": {"type": "array", "items": {"type": "string"}},
        "options": {"type": "object", "properties": {"id": {"type": "string"}}},
        "either": {"type": ["string", "integer"]},
        "any_of": {"anyOf": [{"type": "string"}, {"type": "integer"}]},
        "free": {},
    },
}


@pytest.mark.parametrize(
    ("given", "expected"),
    [
        pytest.param({"taskId": 1}, {"taskId": "1"}, id="int-to-string"),
        pytest.param({"taskId": 2.5}, {"taskId": "2.5"}, id="float-to-string"),
        pytest.param({"limit": "9"}, {"limit": 9}, id="string-to-integer"),
        pytest.param({"ratio": "0.5"}, {"ratio": 0.5}, id="string-to-number"),
        pytest.param({"done": "true"}, {"done": True}, id="string-to-boolean"),
        pytest.param({"tags": '["a", "b"]'}, {"tags": ["a", "b"]}, id="json-string-to-array"),
        pytest.param({"tags": [1, "b"]}, {"tags": ["1", "b"]}, id="inside-an-array"),
        pytest.param({"options": {"id": 7}}, {"options": {"id": "7"}}, id="inside-an-object"),
        pytest.param({"options": '{"id": "x"}'}, {"options": {"id": "x"}}, id="json-to-object"),
    ],
)
def test_a_lossless_mismatch_is_coerced_to_the_schema(given, expected):
    assert coerce_tool_input(given, _TASK_UPDATE_SCHEMA) == expected


@pytest.mark.parametrize(
    "given",
    [
        pytest.param({"taskId": "1"}, id="already-right"),
        pytest.param({"taskId": True}, id="boolean-to-string-is-ambiguous"),
        pytest.param({"limit": "007"}, id="leading-zeros-would-be-lost"),
        pytest.param({"limit": "9.5"}, id="not-a-whole-number"),
        pytest.param({"limit": 9.5}, id="fraction-would-be-lost"),
        pytest.param({"ratio": "1.50"}, id="trailing-zero-would-be-lost"),
        pytest.param({"done": "yes"}, id="not-a-json-boolean"),
        pytest.param({"ratio": "NaN"}, id="not-a-json-number"),
        pytest.param({"tags": "a, b"}, id="not-json"),
        pytest.param({"tags": '{"a": 1}'}, id="json-of-the-wrong-type"),
        pytest.param({"either": 1.5}, id="a-union-type-is-left-alone"),
        pytest.param({"any_of": 1.5}, id="an-anyof-is-left-alone"),
        pytest.param({"free": 3}, id="no-type"),
        pytest.param({"unknown": 3}, id="not-in-the-schema"),
    ],
)
def test_an_ambiguous_or_lossy_mismatch_is_left_alone(given):
    assert coerce_tool_input(given, _TASK_UPDATE_SCHEMA) == given


def test_the_request_records_each_offered_tools_schema():
    schema = {"type": "object", "properties": {"n": {"type": "string"}}}
    body = {
        "model": "m",
        "messages": [{"role": "user", "content": "x"}],
        "tools": [{"name": "f", "description": "", "input_schema": schema}],
    }
    assert anthropic_to_openai_request(body).tool_schemas == {"f": schema}


def test_a_response_tool_call_is_coerced_to_the_offered_schema():
    openai_resp = {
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
        ],
    }
    out = openai_to_anthropic_response(
        openai_resp, "m", tool_schemas={"TaskUpdate": _TASK_UPDATE_SCHEMA}
    )
    assert out["content"][0]["input"] == {"taskId": "1"}
