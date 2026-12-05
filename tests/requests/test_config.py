"""The ``requests:`` config keys and the one helper that reads them.

Six keys, all optional: ``requests.enabled`` (on unless spelled off),
``requests.tracker.url`` (no default; a GitHub ``owner/name`` repository or a
GitLab project URL), ``requests.tracker.token_env``, and for prepared limit
changes ``requests.changes.repository`` (the tracker's two forms, no default),
``requests.changes.token_env`` and ``requests.changes.limits_path`` (default
``facility/limits.yaml``). The manifest pins them so the config-key guard and
``osprey config --defaults`` see the same facts the helper applies, and the
demo preset names neither a tracker nor a limits repository. Whether a tracker
is configured is the config's half of the listing's ``tracker_configured``.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path

import pytest
import yaml

from osprey.requests import config as rc

_REPO_ROOT = Path(__file__).resolve().parents[2]
_MANIFEST = _REPO_ROOT / "src/osprey/profiles/config_key_manifest.yml"
_CONFIG_SOURCE = _REPO_ROOT / "src/osprey/requests/config.py"
_DEMO = _REPO_ROOT / "src/osprey/profiles/presets/demo.yml"


def _manifest_keys() -> dict:
    return yaml.safe_load(_MANIFEST.read_text(encoding="utf-8"))["keys"]


# -- manifest pin -------------------------------------------------------------


@pytest.mark.parametrize(
    ("key", "default"),
    [
        ("requests.enabled", True),
        ("requests.tracker.url", None),
        ("requests.tracker.token_env", None),
        ("requests.changes.repository", None),
        ("requests.changes.token_env", None),
        ("requests.changes.limits_path", "facility/limits.yaml"),
    ],
)
def test_manifest_pins_each_key_with_its_default(key: str, default: object) -> None:
    entry = _manifest_keys()[key]
    assert entry["default"] == default
    assert entry["rendered"] is False


@pytest.mark.parametrize(
    "key",
    [
        "requests.enabled",
        "requests.tracker.url",
        "requests.tracker.token_env",
        "requests.changes.repository",
        "requests.changes.token_env",
        "requests.changes.limits_path",
    ],
)
def test_manifest_evidence_anchors_on_this_helper(key: str) -> None:
    """Each key's evidence names this module's reader, so it dies with the reader."""
    evidence = _manifest_keys()[key]["evidence"]
    assert re.search(evidence, _CONFIG_SOURCE.read_text(encoding="utf-8"), re.M)


def test_manifest_has_no_mirror_keys() -> None:
    assert not [key for key in _manifest_keys() if key.startswith("requests.mirror")]


def test_manifest_defaults_match_the_helper() -> None:
    keys = _manifest_keys()
    settings = rc.requests_settings(None)
    assert keys["requests.enabled"]["default"] is settings.enabled
    assert keys["requests.tracker.url"]["default"] is settings.tracker
    assert keys["requests.tracker.token_env"]["default"] is settings.token_env
    assert keys["requests.changes.repository"]["default"] is settings.changes.repository
    assert keys["requests.changes.token_env"]["default"] is settings.changes.token_env
    assert keys["requests.changes.limits_path"]["default"] == settings.changes.limits_path


def test_demo_preset_names_no_tracker() -> None:
    demo = yaml.safe_load(_DEMO.read_text(encoding="utf-8"))
    config = demo.get("config") or {}
    assert not any(key.startswith("requests.tracker") for key in config)
    assert "tracker" not in (config.get("requests") or {})
    assert rc.requests_settings(config).tracker is None
    assert rc.requests_settings(config).tracker_configured is False
    assert "changes" not in (config.get("requests") or {})
    assert not any(key.startswith("requests.changes") for key in config)
    assert rc.requests_settings(config).changes.on is False


# -- defaults -------------------------------------------------------------------


@pytest.mark.parametrize("config", [None, {}, {"requests": None}, {"requests": {}}])
def test_defaults_when_nothing_is_spelled(config: object) -> None:
    settings = rc.requests_settings(config)
    assert settings.enabled is True
    assert settings.tracker is None
    assert settings.token_env is None
    assert settings.tracker_configured is False
    assert settings.changes == rc.ChangesSettings()
    assert settings.changes.repository is None
    assert settings.changes.token_env is None
    assert settings.changes.limits_path == "facility/limits.yaml"
    assert settings.changes.on is False
    assert rc.requests_enabled(config) is True


# -- the helper -----------------------------------------------------------------


def test_switched_off() -> None:
    config = {"requests": {"enabled": False}}
    assert rc.requests_settings(config).enabled is False
    assert rc.requests_enabled(config) is False


def test_switch_that_is_not_a_bool_reads_as_the_default(caplog) -> None:
    with caplog.at_level(logging.WARNING):
        settings = rc.requests_settings({"requests": {"enabled": "no"}})
    assert settings.enabled is True
    assert "requests.enabled" in caplog.text


def _tracker_block(**block: object) -> rc.RequestsSettings:
    return rc.requests_settings({"requests": {"tracker": block}})


def test_github_tracker() -> None:
    settings = _tracker_block(url=" als-apg/requests ", token_env="TRACKER_TOKEN")
    assert settings.tracker == rc.Tracker(kind="github", target="als-apg/requests")
    assert settings.tracker.display_name == "als-apg/requests"
    assert settings.token_env == "TRACKER_TOKEN"
    assert settings.tracker_configured is True


def test_gitlab_tracker_drops_trailing_slash_and_names_host_and_path() -> None:
    settings = _tracker_block(url="https://git.example.org/ops/requests/")
    assert settings.tracker == rc.Tracker(
        kind="gitlab", target="https://git.example.org/ops/requests"
    )
    assert settings.tracker.display_name == "git.example.org/ops/requests"


@pytest.mark.parametrize(
    ("block", "configured"),
    [
        ({"url": "als-apg/requests", "token_env": "TRACKER_TOKEN"}, True),
        ({"url": "https://git.example.org/ops/requests", "token_env": "TRACKER_TOKEN"}, True),
        ({"url": "als-apg/requests"}, False),
        ({"token_env": "TRACKER_TOKEN"}, False),
        ({"url": "just-a-name", "token_env": "TRACKER_TOKEN"}, False),
        ({"url": "als-apg/requests", "token_env": "MY-TOKEN"}, False),
        ({}, False),
    ],
)
def test_tracker_configured_needs_the_url_and_the_token_variable(
    block: dict, configured: bool
) -> None:
    assert _tracker_block(**block).tracker_configured is configured


@pytest.mark.parametrize(
    "old",
    [
        {"mirror": {"tracker": "als-apg/requests", "token_env": "TRACKER_TOKEN"}},
        {"tracker": {"tracker": "als-apg/requests", "token_env": "TRACKER_TOKEN"}},
    ],
)
def test_the_old_spelling_names_no_tracker(old: dict) -> None:
    """``requests.mirror.*`` is gone, and the tracker's location key is ``url``."""
    settings = rc.requests_settings({"requests": old})
    assert settings.tracker is None
    assert settings.tracker_configured is False


@pytest.mark.parametrize(
    "tracker",
    [
        "",
        "   ",
        "just-a-name",
        "a/b/c",
        "owner/",
        "/name",
        "own er/name",
        "ftp://git.example.org/ops/requests",
        "https://",
        "https://git.example.org/a b",
        42,
        ["als-apg/requests"],
    ],
)
def test_malformed_tracker_reads_as_no_tracker(tracker: object, caplog) -> None:
    with caplog.at_level(logging.WARNING):
        settings = _tracker_block(url=tracker, token_env="TRACKER_TOKEN")
    assert settings.tracker is None
    assert settings.tracker_configured is False
    # The switch is independent of the tracker: a bad tracker never turns requests off.
    assert settings.enabled is True
    if not (isinstance(tracker, str) and not tracker.strip()):
        assert "requests.tracker.url" in caplog.text


@pytest.mark.parametrize("token_env", ["", "1TOKEN", "MY-TOKEN", "A B", 7, ["X"]])
def test_malformed_token_env_reads_as_unset(token_env: object, caplog) -> None:
    with caplog.at_level(logging.WARNING):
        settings = _tracker_block(url="als-apg/requests", token_env=token_env)
    assert settings.token_env is None
    assert settings.tracker_configured is False
    assert "requests.tracker.token_env" in caplog.text


def test_token_env_is_a_name_never_a_value(monkeypatch) -> None:
    """The helper reports the variable's name; it never reads the environment."""
    monkeypatch.setenv("TRACKER_TOKEN", "secret-value")
    settings = _tracker_block(url="als-apg/requests", token_env="TRACKER_TOKEN")
    assert settings.token_env == "TRACKER_TOKEN"
    assert "secret-value" not in repr(settings)


def test_block_that_is_not_a_mapping_reads_as_defaults(caplog) -> None:
    with caplog.at_level(logging.WARNING):
        settings = rc.requests_settings({"requests": "on"})
    assert settings == rc.RequestsSettings()
    assert "requests" in caplog.text


def test_tracker_block_that_is_not_a_mapping_reads_as_no_tracker(caplog) -> None:
    with caplog.at_level(logging.WARNING):
        settings = rc.requests_settings({"requests": {"tracker": "als-apg/requests"}})
    assert settings.tracker is None
    assert settings.token_env is None
    assert "requests.tracker" in caplog.text


def test_switch_off_keeps_the_tracker_facts() -> None:
    """Off is the feature's answer; the tracker keys are still read as written."""
    settings = rc.requests_settings(
        {"requests": {"enabled": False, "tracker": {"url": "als-apg/requests"}}}
    )
    assert settings.enabled is False
    assert settings.tracker == rc.Tracker(kind="github", target="als-apg/requests")


# -- requests.changes -------------------------------------------------------------


def _changes(**block: object) -> rc.ChangesSettings:
    return rc.requests_settings({"requests": {"changes": block}}).changes


def test_changes_on_with_a_github_repository_and_a_token_variable() -> None:
    changes = _changes(repository=" facility/machine ", token_env="LIMITS_TOKEN")
    assert changes.repository == rc.Tracker(kind="github", target="facility/machine")
    assert changes.token_env == "LIMITS_TOKEN"
    assert changes.limits_path == "facility/limits.yaml"
    assert changes.on is True


def test_changes_on_with_a_self_hosted_gitlab_project() -> None:
    changes = _changes(
        repository="https://git.example.org/ops/machine/",
        token_env="LIMITS_TOKEN",
        limits_path="config/limits.yaml",
    )
    assert changes.repository == rc.Tracker(
        kind="gitlab", target="https://git.example.org/ops/machine"
    )
    assert changes.limits_path == "config/limits.yaml"
    assert changes.on is True


@pytest.mark.parametrize(
    ("block", "missing"),
    [
        ({"repository": "facility/machine"}, "requests.changes.token_env"),
        ({"token_env": "LIMITS_TOKEN"}, "requests.changes.repository"),
    ],
)
def test_one_key_without_the_other_is_off_and_names_the_missing_key(
    block: dict, missing: str, caplog
) -> None:
    with caplog.at_level(logging.WARNING):
        changes = _changes(**block)
    assert changes.on is False
    assert f"and {missing} is not" in caplog.text


def test_changes_keys_are_independent_of_the_tracker() -> None:
    settings = _tracker_block(url="als-apg/requests", token_env="TRACKER_TOKEN")
    assert settings.tracker_configured is True
    assert settings.changes.on is False


def test_the_tracker_is_independent_of_the_changes_keys() -> None:
    settings = rc.requests_settings(
        {"requests": {"changes": {"repository": "facility/machine", "token_env": "LIMITS_TOKEN"}}}
    )
    assert settings.changes.on is True
    assert settings.tracker is None
    assert settings.tracker_configured is False


@pytest.mark.parametrize("repository", ["just-a-name", "a/b/c", "ftp://git.example.org/x/y", 42])
def test_malformed_repository_reads_as_unset(repository: object, caplog) -> None:
    with caplog.at_level(logging.WARNING):
        changes = _changes(repository=repository, token_env="LIMITS_TOKEN")
    assert changes.repository is None
    assert changes.on is False
    assert "requests.changes.repository" in caplog.text


@pytest.mark.parametrize("token_env", ["", "1TOKEN", "MY-TOKEN", 7])
def test_malformed_changes_token_env_reads_as_unset(token_env: object, caplog) -> None:
    with caplog.at_level(logging.WARNING):
        changes = _changes(repository="facility/machine", token_env=token_env)
    assert changes.token_env is None
    assert changes.on is False
    assert "requests.changes.token_env" in caplog.text


@pytest.mark.parametrize(
    "limits_path",
    [
        "/etc/limits.yaml",
        "../limits.yaml",
        "facility/../../limits.yaml",
        "facility/./limits.yaml",
        "facility//limits.yaml",
        "facility/",
        "C:/limits.yaml",
        "facility\\limits.yaml",
        42,
    ],
)
def test_a_limits_path_outside_the_repository_turns_changes_off(
    limits_path: object, caplog
) -> None:
    with caplog.at_level(logging.WARNING):
        changes = _changes(
            repository="facility/machine", token_env="LIMITS_TOKEN", limits_path=limits_path
        )
    assert changes.limits_path is None
    assert changes.on is False
    assert "requests.changes.limits_path" in caplog.text


@pytest.mark.parametrize("limits_path", [None, "", "  "])
def test_an_unspelled_limits_path_is_the_default(limits_path: object) -> None:
    assert _changes(limits_path=limits_path).limits_path == "facility/limits.yaml"


def test_changes_token_env_is_a_name_never_a_value(monkeypatch) -> None:
    monkeypatch.setenv("LIMITS_TOKEN", "secret-value")
    changes = _changes(repository="facility/machine", token_env="LIMITS_TOKEN")
    assert changes.token_env == "LIMITS_TOKEN"
    assert "secret-value" not in repr(changes)


def test_changes_block_that_is_not_a_mapping_reads_as_off(caplog) -> None:
    with caplog.at_level(logging.WARNING):
        settings = rc.requests_settings({"requests": {"changes": "facility/machine"}})
    assert settings.changes == rc.ChangesSettings()
    assert "requests.changes" in caplog.text
