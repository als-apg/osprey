"""Tests for the Amazon Bedrock model provider adapter."""

from __future__ import annotations

import json

import httpx
import pytest
from litellm.llms.custom_httpx.http_handler import HTTPHandler

from osprey.models.providers import bedrock
from osprey.models.providers.bedrock import AWS_SDK_MISSING, BedrockProviderAdapter

REGIONAL = "https://bedrock-runtime.us-east-2.amazonaws.com"
MODEL = "us.anthropic.claude-haiku-5-5"


@pytest.fixture
def bedrock_requests(monkeypatch):
    """Answer LiteLLM's Bedrock requests locally and record each one."""
    sent: list[dict] = []

    def post(_self, url, data=None, headers=None, **_kwargs):
        sent.append({"url": str(url), "headers": dict(headers or {}), "body": json.loads(data)})
        return httpx.Response(
            200,
            request=httpx.Request("POST", url),
            json={
                "id": "msg_1",
                "type": "message",
                "role": "assistant",
                "model": MODEL,
                "content": [{"type": "text", "text": "pong"}],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 1, "output_tokens": 1},
            },
        )

    monkeypatch.setattr(HTTPHandler, "post", post)
    return sent


def test_a_completion_goes_to_the_named_endpoint_with_the_key_as_bearer(bedrock_requests):
    answer = BedrockProviderAdapter().execute_completion(
        "ping", MODEL, "bedrock-key", REGIONAL, max_tokens=5
    )

    assert answer == "pong"
    (request,) = bedrock_requests
    assert request["url"] == f"{REGIONAL}/model/{MODEL}/invoke"
    assert request["headers"]["Authorization"] == "Bearer bedrock-key"


def test_no_request_carries_a_temperature(bedrock_requests):
    BedrockProviderAdapter().execute_completion(
        "ping", MODEL, "bedrock-key", REGIONAL, max_tokens=5, temperature=0.0
    )

    (request,) = bedrock_requests
    assert "temperature" not in request["body"]


def test_a_call_with_no_endpoint_reaches_the_default_region(bedrock_requests):
    BedrockProviderAdapter().execute_completion("ping", MODEL, "bedrock-key", None, max_tokens=5)

    (request,) = bedrock_requests
    assert request["url"].startswith("https://bedrock-runtime.us-east-1.amazonaws.com/")


def test_a_completion_without_the_aws_sdk_names_the_extra(monkeypatch, bedrock_requests):
    monkeypatch.setattr(bedrock, "_aws_sdk_installed", lambda: False)

    with pytest.raises(ImportError, match=r"osprey-framework\[bedrock\]"):
        BedrockProviderAdapter().execute_completion("ping", MODEL, "bedrock-key", REGIONAL)

    assert bedrock_requests == []


def test_health_without_the_aws_sdk_reports_the_extra(monkeypatch):
    monkeypatch.setattr(bedrock, "_aws_sdk_installed", lambda: False)

    assert BedrockProviderAdapter().check_health("bedrock-key", REGIONAL) == (
        False,
        AWS_SDK_MISSING,
    )
