"""Tests for the provider pre-flight probe every model-spending lane in ci.yml runs.

A stand-in adapter takes the place of the named provider's, so what the probe
asks for and how it reports the answer are checked without a network.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

import pytest

_SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "ci" / "llm_preflight_probe.py"


def _load() -> Any:
    spec = importlib.util.spec_from_file_location("llm_preflight_probe", _SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def asked(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Stand in for the bedrock adapter's health check; holds what it was asked and answers."""
    from osprey.models.providers.bedrock import BedrockProviderAdapter

    call: dict[str, Any] = {"answer": (True, "API accessible and authenticated")}

    def check_health(_self: Any, api_key: Any, base_url: Any, **named: Any) -> tuple[bool, str]:
        call.update(api_key=api_key, base_url=base_url, model_id=named.get("model_id"))
        return call["answer"]

    monkeypatch.setattr(BedrockProviderAdapter, "check_health", check_health)
    for variable in ("OSPREY_E2E_FORCE_PROVIDER", "OSPREY_E2E_PROVIDER", "OSPREY_E2E_FORCE_MODEL"):
        monkeypatch.delenv(variable, raising=False)
    monkeypatch.setenv("OSPREY_E2E_PROVIDER", "bedrock")
    monkeypatch.setenv("OSPREY_E2E_FORCE_MODEL", "some-model")
    monkeypatch.setenv("AWS_BEARER_TOKEN_BEDROCK", "k")
    return call


def test_the_probe_asks_the_named_provider_for_the_lanes_model(
    asked: dict[str, Any], capsys: pytest.CaptureFixture[str]
) -> None:
    from osprey.models.providers.bedrock import BedrockProviderAdapter

    assert _load().main() == 0
    assert asked["api_key"] == "k"
    assert asked["model_id"] == "some-model"
    assert asked["base_url"] == BedrockProviderAdapter.default_base_url
    assert "model provider reachable" in capsys.readouterr().out


def test_the_forced_provider_is_the_one_probed(
    asked: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OSPREY_E2E_PROVIDER", "no-such-provider")
    monkeypatch.setenv("OSPREY_E2E_FORCE_PROVIDER", "bedrock")
    assert _load().main() == 0
    assert asked["model_id"] == "some-model"


def test_an_unhealthy_answer_reds_the_step_with_the_reason(
    asked: dict[str, Any], capsys: pytest.CaptureFixture[str]
) -> None:
    asked["answer"] = (False, "Authentication failed")
    assert _load().main() == 1
    out = capsys.readouterr().out
    assert "probe failed" in out
    assert "Authentication failed" in out


def test_a_missing_key_reds_before_any_request(
    asked: dict[str, Any], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("AWS_BEARER_TOKEN_BEDROCK", "")
    assert _load().main() == 1
    assert "AWS_BEARER_TOKEN_BEDROCK secret is not set" in capsys.readouterr().out
    assert "api_key" not in asked


@pytest.mark.parametrize(
    ("variable", "reason"),
    [
        ("OSPREY_E2E_PROVIDER", "OSPREY_E2E_PROVIDER is not set"),
        ("OSPREY_E2E_FORCE_MODEL", "OSPREY_E2E_FORCE_MODEL is not set"),
    ],
)
def test_an_unnamed_provider_or_model_reds_before_any_request(
    asked: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    variable: str,
    reason: str,
) -> None:
    monkeypatch.delenv(variable)
    assert _load().main() == 1
    assert reason in capsys.readouterr().out
    assert "api_key" not in asked


def test_an_unknown_provider_reds_before_any_request(
    asked: dict[str, Any],  # noqa: ARG001 - the fixture sets the run's environment
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("OSPREY_E2E_PROVIDER", "no-such-provider")
    assert _load().main() == 1
    assert "is not a provider this OSPREY knows" in capsys.readouterr().out
