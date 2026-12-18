"""Tests for the AmSC Model Access Gateway provider and its routing header.

A model id with a vendor suffix (``<model>@<vendor>``) sends that vendor in
``X-AmSC-MAG-Provider``; a bare id sends no header and MAG picks the vendor.
These tests check that mapping, that every call path (LiteLLM completion,
health check, translation proxy) sends the header, that the retired
``amsc-i2`` name is refused with a pointer to ``amsc-mag`` (chat, health check,
embedding modules, agent launch), and that a suffixed Claude id displays as
its model and the cloud it is pinned to. Nothing here touches the network.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

import osprey.infrastructure.proxy.app as app_module
from osprey.infrastructure.proxy.app import create_proxy_app
from osprey.models.provider_registry import (
    RETIRED_PROVIDERS,
    get_provider_registry,
    retired_provider_notice,
)
from osprey.models.providers.amsc_mag import MAG_PROVIDER_HEADER, AMSCMAGProviderAdapter
from osprey.models.providers.base import BaseProvider
from osprey.models.providers.litellm_adapter import (
    check_litellm_health,
    execute_litellm_completion,
)

_URL = "https://mag.example/v1"


class TestVendorMapping:
    @pytest.mark.parametrize(
        ("model_id", "vendor"),
        [
            ("gpt-6-luna@openai", "openai"),
            ("gpt-6-luna@microsoft", "microsoft"),
            ("claude-sonnet-5-5@google", "google"),
            ("claude-sonnet-5-5@amazon", "amazon"),
            ("nomic-embed-text@cborg", "cborg"),
        ],
    )
    def test_a_pinned_id_names_its_vendor(self, model_id, vendor):
        assert AMSCMAGProviderAdapter.request_headers(model_id) == {MAG_PROVIDER_HEADER: vendor}

    @pytest.mark.parametrize(
        "model_id", ["claude-sonnet-5-5", "gpt-6-luna", "gemini-3.8-flash", "model@nowhere"]
    )
    def test_a_bare_or_unknown_pin_sends_no_header(self, model_id):
        assert AMSCMAGProviderAdapter.request_headers(model_id) == {}

    @pytest.mark.parametrize(
        ("model_id", "fixed"),
        [
            ("claude-sonnet-5-5@Google", "claude-sonnet-5-5@google"),
            ("gpt-6-luna@openai ", "gpt-6-luna@openai"),
        ],
    )
    def test_a_miswritten_suffix_sends_no_header_and_warns_once(self, model_id, fixed, caplog):
        import osprey.models.providers.amsc_mag as amsc_mag

        amsc_mag._warned_suffixes.discard(model_id)
        with caplog.at_level("WARNING", logger=amsc_mag.__name__):
            assert AMSCMAGProviderAdapter.request_headers(model_id) == {}
            assert AMSCMAGProviderAdapter.request_headers(model_id) == {}

        warnings = [r for r in caplog.records if r.name == amsc_mag.__name__]
        assert len(warnings) == 1
        assert repr(fixed) in warnings[0].getMessage()

    def test_a_provider_that_declares_nothing_sends_no_header(self):
        assert BaseProvider.request_headers("gpt-6-luna") == {}

    def test_it_is_registered_under_its_name(self):
        assert get_provider_registry().get_provider("amsc-mag") is AMSCMAGProviderAdapter
        assert get_provider_registry().api_key_env_var("amsc-mag") == "AMSC_MAG_API_KEY"

    def test_no_request_carries_a_temperature(self):
        assert AMSCMAGProviderAdapter.accepts_temperature("gpt-6-luna") is False


class TestLiteLLMCallPaths:
    @patch("osprey.models.providers.litellm_adapter.litellm")
    def test_a_completion_names_the_vendor_beside_the_attribution(self, mock_litellm, monkeypatch):
        monkeypatch.setenv("OSPREY_TERMINAL_USER", "alice")
        mock_litellm.completion.return_value = MagicMock(
            choices=[MagicMock(message=MagicMock(content="hi", tool_calls=None))]
        )

        execute_litellm_completion(
            provider="amsc-mag",
            message="hi",
            model_id="gpt-6-luna@openai",
            api_key="k",
            base_url=_URL,
        )

        kwargs = mock_litellm.completion.call_args.kwargs
        assert kwargs["model"] == "openai/gpt-6-luna@openai"
        assert kwargs["api_base"] == _URL
        assert kwargs["user"] == "alice"
        assert kwargs["extra_headers"] == {
            "x-litellm-tags": "osprey,surface:terminal",
            MAG_PROVIDER_HEADER: "openai",
        }
        assert "temperature" not in kwargs

    @patch("osprey.models.providers.litellm_adapter.litellm")
    def test_the_health_probe_names_the_vendor(self, mock_litellm):
        ok, _ = check_litellm_health("amsc-mag", "k", _URL, model_id="claude-haiku-5-5@google")

        assert ok
        assert mock_litellm.completion.call_args.kwargs["extra_headers"] == {
            MAG_PROVIDER_HEADER: "google"
        }

    @patch("osprey.models.providers.litellm_adapter.litellm")
    def test_a_bare_id_carries_only_the_attribution(self, mock_litellm, monkeypatch):
        monkeypatch.setenv("OSPREY_TERMINAL_USER", "alice")
        mock_litellm.completion.return_value = MagicMock(
            choices=[MagicMock(message=MagicMock(content="hi", tool_calls=None))]
        )

        execute_litellm_completion(
            provider="amsc-mag",
            message="hi",
            model_id="claude-sonnet-5-5",
            api_key="k",
            base_url=_URL,
        )

        assert mock_litellm.completion.call_args.kwargs["extra_headers"] == {
            "x-litellm-tags": "osprey,surface:terminal"
        }

    @patch("osprey.models.providers.litellm_adapter.litellm")
    def test_a_provider_without_routing_headers_sends_none(self, mock_litellm):
        check_litellm_health("stanford", "k", "https://s.example/v1", model_id="gpt-4o")

        assert "extra_headers" not in mock_litellm.completion.call_args.kwargs


class _FakeResp:
    status_code = 200

    def json(self) -> dict:
        return {
            "choices": [
                {"message": {"role": "assistant", "content": "PONG"}, "finish_reason": "stop"}
            ],
            "usage": {"prompt_tokens": 3, "completion_tokens": 1},
        }

    def raise_for_status(self) -> None:
        return None


def _install_fake_upstream(monkeypatch) -> dict:
    captured: dict = {}

    class _FakeAsyncClient:
        def __init__(self, *a, **k):
            pass

        async def aclose(self):
            return None

        async def post(self, url, json=None, headers=None):
            captured["url"] = url
            captured["body"] = json
            captured["headers"] = dict(headers or {})
            return _FakeResp()

    monkeypatch.setattr(app_module.httpx, "AsyncClient", _FakeAsyncClient)
    return captured


class TestTranslationProxy:
    @pytest.mark.parametrize(
        ("model", "vendor"), [("gpt-6-luna@openai", "openai"), ("claude-opus-5-5@amazon", "amazon")]
    )
    def test_each_request_names_the_vendor_of_its_own_model(self, monkeypatch, model, vendor):
        captured = _install_fake_upstream(monkeypatch)
        app = create_proxy_app(
            _URL,
            upstream_api_key="secret",
            provider="amsc-mag",
            request_headers=AMSCMAGProviderAdapter.request_headers,
        )

        resp = TestClient(app).post(
            "/v1/messages",
            json={
                "model": model,
                "messages": [{"role": "user", "content": "ping"}],
                "max_tokens": 8,
            },
        )

        assert resp.status_code == 200
        assert captured["headers"][MAG_PROVIDER_HEADER] == vendor
        assert captured["headers"]["Authorization"] == "Bearer secret"

    def test_the_adapters_value_beats_a_forwarded_client_header(self, monkeypatch):
        captured = _install_fake_upstream(monkeypatch)
        app = create_proxy_app(
            _URL,
            upstream_api_key="secret",
            forward_headers={MAG_PROVIDER_HEADER},
            request_headers=AMSCMAGProviderAdapter.request_headers,
        )

        TestClient(app).post(
            "/v1/messages",
            json={
                "model": "gpt-6-luna@openai",
                "messages": [{"role": "user", "content": "p"}],
                "max_tokens": 8,
            },
            headers={"x-amsc-mag-provider": "google"},
        )

        sent = {k.lower(): v for k, v in captured["headers"].items()}
        assert sent["x-amsc-mag-provider"] == "openai"

    def test_the_lifecycle_hands_the_adapters_hook_to_the_app(self):
        from osprey.infrastructure.proxy.lifecycle import _request_shape

        shape = _request_shape("amsc-mag")
        assert shape["request_headers"] == AMSCMAGProviderAdapter.request_headers


class TestTheRetiredName:
    def test_amsc_i2_resolves_to_no_provider(self):
        assert get_provider_registry().get_provider("amsc-i2") is None
        assert "amsc-i2" in RETIRED_PROVIDERS

    def test_the_notice_names_the_replacement_and_its_key(self):
        notice = retired_provider_notice("amsc-i2")
        assert notice is not None
        assert "amsc-mag" in notice
        assert "AMSC_MAG_API_KEY" in notice

    def test_a_current_name_is_not_retired(self):
        assert retired_provider_notice("amsc-mag") is None
        assert retired_provider_notice(None) is None

    def test_a_chat_call_naming_it_is_refused_with_the_notice(self):
        from osprey.models.completion import get_chat_completion

        with pytest.raises(ValueError, match="amsc-mag"):
            get_chat_completion("hi", provider="amsc-i2", model_id="claude-haiku")

    async def test_the_health_canary_reports_the_notice(self):
        from osprey.health.models import Status
        from osprey.health.probes import ProbeContext
        from osprey.health.probes.provider_canary import run
        from osprey.health.runtime import HealthRuntime

        # An api.providers block left by an old build must not turn it into a skip.
        config = {"api": {"providers": {"amsc-i2": {"base_url": "https://i2.example/v1"}}}}
        ctx = ProbeContext(runtime=HealthRuntime({}), config=config)
        result = await run({"name": "amsc-i2"}, ctx)

        assert result.status is Status.WARNING
        assert result.message == retired_provider_notice("amsc-i2")

    def test_an_embedding_module_naming_it_is_refused_with_the_notice(self):
        from osprey.services.ariel_search.enhancement.provider_resolver import resolve_provider
        from osprey.services.ariel_search.exceptions import ModuleConfigError

        key = "ariel.enhancement_modules.text_embedding.provider"
        with pytest.raises(ModuleConfigError, match="amsc-mag"):
            resolve_provider("amsc-i2", provider_key=key, default=None)

    def test_the_agent_launch_is_refused_with_the_notice(self):
        from osprey.agent_runner.provider_env import ClaudeCodeModelResolver

        api_providers = {"amsc-i2": {"base_url": "https://i2.example/v1"}}
        with pytest.raises(ValueError, match="amsc-mag"):
            ClaudeCodeModelResolver.resolve({"provider": "amsc-i2"}, api_providers)


class TestDisplayAndAliases:
    def test_a_pinned_claude_id_reads_as_its_model_and_cloud(self):
        from osprey.models.display import display_model_name

        assert display_model_name("claude-sonnet-5-5@google") == "Sonnet 5.5 (google)"
        assert display_model_name("claude-sonnet-5-5@amazon") == "Sonnet 5.5 (amazon)"
        assert display_model_name("claude-sonnet-5-5") == "Sonnet 5.5"

    def test_the_packaged_catalog_fills_every_claude_code_alias(self):
        from osprey.models.display import claude_code_alias_candidates

        assert claude_code_alias_candidates(
            ["claude-opus-5-5", "claude-sonnet-5-5", "claude-haiku-5-5", "gpt-6-luna"]
        ) == {"haiku": "claude-haiku-5-5", "sonnet": "claude-sonnet-5-5", "opus": "claude-opus-5-5"}
