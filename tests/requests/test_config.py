"""The ``requests:`` config keys and the one helper that reads them.

Three keys, all optional: ``requests.enabled`` (on unless spelled off),
``requests.mirror.tracker`` (no default; a GitHub ``owner/name`` repository or a
GitLab project URL) and ``requests.mirror.token_env``. The manifest pins them so
the config-key guard and ``osprey config --defaults`` see the same facts the
helper applies, and the demo preset names no mirror tracker.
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
        ("requests.mirror.tracker", None),
        ("requests.mirror.token_env", None),
    ],
)
def test_manifest_pins_each_key_with_its_default(key: str, default: object) -> None:
    entry = _manifest_keys()[key]
    assert entry["default"] == default
    assert entry["rendered"] is False


@pytest.mark.parametrize(
    "key", ["requests.enabled", "requests.mirror.tracker", "requests.mirror.token_env"]
)
def test_manifest_evidence_anchors_on_this_helper(key: str) -> None:
    """Each key's evidence names this module's reader, so it dies with the reader."""
    evidence = _manifest_keys()[key]["evidence"]
    assert re.search(evidence, _CONFIG_SOURCE.read_text(encoding="utf-8"), re.M)


def test_manifest_defaults_match_the_helper() -> None:
    keys = _manifest_keys()
    settings = rc.requests_settings(None)
    assert keys["requests.enabled"]["default"] is settings.enabled
    assert keys["requests.mirror.tracker"]["default"] is settings.mirror_tracker
    assert keys["requests.mirror.token_env"]["default"] is settings.token_env


def test_demo_preset_names_no_mirror_tracker() -> None:
    demo = yaml.safe_load(_DEMO.read_text(encoding="utf-8"))
    config = demo.get("config") or {}
    assert "requests.mirror.tracker" not in config
    assert "requests.mirror" not in config
    mirror = ((config.get("requests") or {}).get("mirror")) or {}
    assert "tracker" not in mirror
    assert rc.requests_settings(config).mirror is None


# -- defaults -------------------------------------------------------------------


@pytest.mark.parametrize("config", [None, {}, {"requests": None}, {"requests": {}}])
def test_defaults_when_nothing_is_spelled(config: object) -> None:
    settings = rc.requests_settings(config)
    assert settings.enabled is True
    assert settings.mirror is None
    assert settings.mirror_tracker is None
    assert settings.token_env is None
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


def test_github_tracker() -> None:
    settings = rc.requests_settings(
        {"requests": {"mirror": {"tracker": " als-apg/requests ", "token_env": "MIRROR_TOKEN"}}}
    )
    assert settings.mirror == rc.MirrorTracker(kind="github", target="als-apg/requests")
    assert settings.mirror_tracker == "als-apg/requests"
    assert settings.token_env == "MIRROR_TOKEN"


def test_gitlab_tracker_drops_trailing_slash_and_names_host_and_path() -> None:
    settings = rc.requests_settings(
        {"requests": {"mirror": {"tracker": "https://git.example.org/ops/requests/"}}}
    )
    assert settings.mirror == rc.MirrorTracker(
        kind="gitlab", target="https://git.example.org/ops/requests"
    )
    assert settings.mirror_tracker == "git.example.org/ops/requests"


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
def test_malformed_tracker_reads_as_no_mirror(tracker: object, caplog) -> None:
    with caplog.at_level(logging.WARNING):
        settings = rc.requests_settings({"requests": {"mirror": {"tracker": tracker}}})
    assert settings.mirror is None
    assert settings.mirror_tracker is None
    # The switch is independent of the mirror: a bad tracker never turns requests off.
    assert settings.enabled is True
    if not (isinstance(tracker, str) and not tracker.strip()):
        assert "requests.mirror.tracker" in caplog.text


@pytest.mark.parametrize("token_env", ["", "1TOKEN", "MY-TOKEN", "A B", 7, ["X"]])
def test_malformed_token_env_reads_as_unset(token_env: object) -> None:
    settings = rc.requests_settings({"requests": {"mirror": {"token_env": token_env}}})
    assert settings.token_env is None


def test_token_env_is_a_name_never_a_value(monkeypatch) -> None:
    """The helper reports the variable's name; it never reads the environment."""
    monkeypatch.setenv("MIRROR_TOKEN", "secret-value")
    settings = rc.requests_settings({"requests": {"mirror": {"token_env": "MIRROR_TOKEN"}}})
    assert settings.token_env == "MIRROR_TOKEN"
    assert "secret-value" not in repr(settings)


def test_block_that_is_not_a_mapping_reads_as_defaults(caplog) -> None:
    with caplog.at_level(logging.WARNING):
        settings = rc.requests_settings({"requests": "on"})
    assert settings == rc.RequestsSettings()
    assert "requests" in caplog.text


def test_mirror_block_that_is_not_a_mapping_reads_as_no_mirror() -> None:
    settings = rc.requests_settings({"requests": {"mirror": "als-apg/requests"}})
    assert settings.mirror is None
    assert settings.token_env is None


def test_switch_off_keeps_the_mirror_facts() -> None:
    """Off is the feature's answer; the mirror keys are still read as written."""
    settings = rc.requests_settings(
        {"requests": {"enabled": False, "mirror": {"tracker": "als-apg/requests"}}}
    )
    assert settings.enabled is False
    assert settings.mirror_tracker == "als-apg/requests"
