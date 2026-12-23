"""A run can send every judge call through another provider adapter.

The agentic suites name the gateway as their grader. A benchmark run whose
grader is somewhere else (the Anthropic API itself, say) redirects them through
``OSPREY_E2E_JUDGE_PROVIDER`` instead of editing each suite.
"""

from __future__ import annotations

from tests.e2e.judge import JUDGE_PROVIDER_ENV, LLMJudge


def test_judge_keeps_the_tests_provider_when_nothing_redirects_it(monkeypatch):
    monkeypatch.setenv(JUDGE_PROVIDER_ENV, "")
    monkeypatch.setenv("ALS_APG_API_KEY", "gw-key")
    monkeypatch.setenv("ALS_APG_BASE_URL", "https://gateway.example/v1")

    judge = LLMJudge(provider="als-apg")

    assert judge.provider == "als-apg"
    assert judge.provider_config == {"api_key": "gw-key", "base_url": "https://gateway.example/v1"}


def test_judge_follows_a_redirect_and_leaves_the_endpoint_to_the_adapter(monkeypatch):
    monkeypatch.setenv(JUDGE_PROVIDER_ENV, "anthropic")
    monkeypatch.setenv("ALS_APG_API_KEY", "judge-key")
    monkeypatch.setenv("ALS_APG_BASE_URL", "https://api.anthropic.com")

    judge = LLMJudge(provider="als-apg")

    assert judge.provider == "anthropic"
    # the gateway URL convention (OpenAI route) is not the adapter's endpoint
    assert judge.provider_config == {"api_key": "judge-key"}
