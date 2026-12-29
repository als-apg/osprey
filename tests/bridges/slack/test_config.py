"""SlackBridgeConfig: env parsing, the version fallback, token redaction.

What it shares with the other adapters (the ``CoreConfig`` projection, the mentions
switch, the startup and boot requires) is in ``tests/bridges/test_adapter_contract.py``.
"""

from importlib import metadata

import pytest

from osprey.bridges.core import CoreConfig
from osprey.bridges.slack import SlackBridgeConfig
from osprey.bridges.slack import config as config_module

# A fully-configured deployment: the five values require_startup() insists on.
# The first key is a credential — the cross-adapter contract suite relies on that.
COMPLETE_ENV = {
    "SLACK_BOT_TOKEN": "xoxb-1111-2222-bot-secret",
    "SLACK_APP_TOKEN": "xapp-1-A111-3333-app-secret",  # gitleaks:allow - a fake test token
    "DISPATCH_TRIGGER": "slack-question",
    "EVENT_DISPATCHER_TOKEN": "disp-token",
    "DISPATCH_WORKER_TOKEN": "work-token",
}

# The installed distribution's version — what from_env falls back to when the
# image carries no APP_VERSION_DISPLAY.
INSTALLED_VERSION = metadata.version("osprey-framework")


def complete(**overrides: str) -> dict[str, str]:
    """A complete env with `overrides` applied (an empty value means "unset")."""
    return {**COMPLETE_ENV, **overrides}


# --- from_env parsing -----------------------------------------------------


def test_from_env_maps_the_slack_specific_fields():
    cfg = SlackBridgeConfig.from_env(complete())
    assert cfg.bot_token == "xoxb-1111-2222-bot-secret"
    assert cfg.app_token == "xapp-1-A111-3333-app-secret"  # gitleaks:allow - a fake test token
    assert cfg.mentions is True


def test_from_env_defaults_every_credential_to_empty_and_applies_no_trigger_default():
    cfg = SlackBridgeConfig.from_env({})
    assert cfg.bot_token == ""
    assert cfg.app_token == ""
    assert cfg.core.trigger == ""


def test_dataclass_defaults_match_from_env_defaults():
    cfg = SlackBridgeConfig()
    assert (cfg.bot_token, cfg.app_token, cfg.version_tag) == ("", "", "")
    assert cfg.mentions is True
    assert cfg.core == CoreConfig()


def test_from_env_reads_os_environ_when_no_mapping_given(monkeypatch):
    for name, value in complete().items():
        monkeypatch.setenv(name, value)
    cfg = SlackBridgeConfig.from_env()
    assert cfg.bot_token == COMPLETE_ENV["SLACK_BOT_TOKEN"]
    assert cfg.core.trigger == "slack-question"


@pytest.mark.parametrize(
    "prefixed",
    ["SLACK_DISPATCH_TRIGGER", "SLACK_POLL_BUDGET", "SLACK_DEDUP_PATH", "SLACK_VERSION_TAG"],
)
def test_prefixed_spellings_of_shared_names_are_not_read(prefixed):
    cfg = SlackBridgeConfig.from_env({prefixed: "999"})
    assert cfg.core.trigger == ""
    assert cfg.core.poll_budget == 330.0
    assert cfg.core.dedup_path == "/data/dedup.json"
    assert cfg.version_tag == INSTALLED_VERSION


# --- version tag ----------------------------------------------------------


def test_version_tag_prefers_app_version_display():
    cfg = SlackBridgeConfig.from_env(complete(APP_VERSION_DISPLAY="v2026.11.1+abc"))
    assert cfg.version_tag == "v2026.11.1+abc"


@pytest.mark.parametrize("env", [{}, {"APP_VERSION_DISPLAY": ""}])
def test_unset_or_empty_version_falls_back_to_installed_version(env):
    assert SlackBridgeConfig.from_env(env).version_tag == INSTALLED_VERSION


def test_version_tag_is_empty_without_an_installed_distribution(monkeypatch):
    def missing(_name):
        raise metadata.PackageNotFoundError(_name)

    monkeypatch.setattr(config_module.metadata, "version", missing)
    assert SlackBridgeConfig.from_env({}).version_tag == ""


# --- tokens never in repr -------------------------------------------------


def test_tokens_are_never_in_repr():
    cfg = SlackBridgeConfig.from_env(complete())
    text = repr(cfg)
    assert COMPLETE_ENV["SLACK_BOT_TOKEN"] not in text
    assert COMPLETE_ENV["SLACK_APP_TOKEN"] not in text
    assert "bot_token" not in text
    assert "app_token" not in text
    # Fields that are not credentials stay visible for diagnosis.
    assert "mentions=True" in text
