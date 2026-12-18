"""Human-facing model names and Claude Code alias candidates."""

from __future__ import annotations

import pytest

from osprey.models.display import claude_code_alias_candidates, display_model_name


@pytest.mark.parametrize(
    ("model_id", "expected"),
    [
        ("claude-sonnet-5", "Sonnet 5"),
        ("claude-haiku-4-5-20251001", "Haiku 4.5"),
        ("claude-haiku-4-5", "Haiku 4.5"),
        ("claude-fable-5-1", "Fable 5.1"),
        ("claude-opus-5", "Opus 5"),
        ("claude-opus-5-5", "Opus 5.5"),
        ("claudeopus41", "Opus 4.1"),
        ("claudehaiku45", "Haiku 4.5"),
        ("us.anthropic.claude-opus-4-8", "Opus 4.8"),
        ("us.anthropic.claude-opus-4-6-v1", "Opus 4.6"),
        ("claude-opus-4.6-high", "Opus 4.6 high"),
        ("anthropic/claude-sonnet-5", "Sonnet 5"),
        ("claude-opus-5-5[1m]", "Opus 5.5"),
        ("claude-sonnet", "Sonnet"),
        ("gpt-6-sol", "gpt-6-sol"),
        ("ollama/gpt-oss:20b", "gpt-oss:20b"),
        ("gemini-3.8-flash", "gemini-3.8-flash"),
        ("deepseek-v4-pro", "deepseek-v4-pro"),
        ("claude-sonnet-5-5@google", "Sonnet 5.5 (google)"),
        ("claude-sonnet-5-5@amazon", "Sonnet 5.5 (amazon)"),
        ("claude-opus-5-5@google[1m]", "Opus 5.5 (google)"),
        ("gpt-6-luna@openai", "gpt-6-luna (openai)"),
        ("claude-sonnet-4-5@20250929", "Sonnet 4.5"),
    ],
)
def test_display_model_name(model_id, expected):
    assert display_model_name(model_id) == expected


def test_display_name_never_carries_the_vendor():
    for model_id in ("claude-sonnet-5", "anthropic/claude-opus-5", "us.anthropic.claude-opus-4-8"):
        name = display_model_name(model_id)
        assert "Claude" not in name and "claude" not in name
        assert "anthropic" not in name


class TestAliasCandidates:
    @pytest.mark.parametrize(
        ("served", "expected"),
        [
            pytest.param(
                ["claude-sonnet-5", "claude-sonnet-4-6"],
                {"sonnet": "claude-sonnet-5"},
                id="newest_version_of_a_family_wins",
            ),
            pytest.param(
                ["claude-sonnet-4-6", "claude-sonnet-5"],
                {"sonnet": "claude-sonnet-5"},
                id="order_of_the_served_list_does_not_decide",
            ),
            pytest.param(
                ["claude-opus-5", "claude-opus-5-5"],
                {"opus": "claude-opus-5-5"},
                id="minor_version_ranks_above_its_major",
            ),
            pytest.param(
                ["claudehaiku45", "claudesonnet45", "claudeopus41"],
                {"haiku": "claudehaiku45", "sonnet": "claudesonnet45", "opus": "claudeopus41"},
                id="argo_compact_spelling_fills_all_three",
            ),
            pytest.param(
                [
                    "claude-fable-5-1",
                    "claude-opus-5-5",
                    "claude-sonnet-5",
                    "claude-haiku-4-5-20251001",
                    "gpt-6-sol",
                    "gpt-6-luna",
                    "gpt-6-astra",
                ],
                {
                    "haiku": "claude-haiku-4-5-20251001",
                    "sonnet": "claude-sonnet-5",
                    "opus": "claude-opus-5-5",
                },
                id="the_als_apg_list_fills_all_three_and_never_fable",
            ),
            pytest.param(
                ["claude-haiku", "claude-sonnet", "claude-opus"],
                {"haiku": "claude-haiku", "sonnet": "claude-sonnet", "opus": "claude-opus"},
                id="an_unversioned_id_still_qualifies",
            ),
            pytest.param(
                ["claude-sonnet", "claude-sonnet-4-6"],
                {"sonnet": "claude-sonnet-4-6"},
                id="a_versioned_id_ranks_above_an_unversioned_one",
            ),
            pytest.param(
                ["claude-haiku-4-5-20251001", "claude-haiku-4-5"],
                {"haiku": "claude-haiku-4-5"},
                id="a_tie_is_broken_by_id",
            ),
        ],
    )
    def test_alias_candidates(self, served, expected):
        assert claude_code_alias_candidates(served) == expected

    def test_a_non_claude_gateway_yields_nothing(self):
        assert claude_code_alias_candidates(["gpt-6-sol"]) == {}
        assert claude_code_alias_candidates(["gpt-oss:20b", "mistral:7b"]) == {}
