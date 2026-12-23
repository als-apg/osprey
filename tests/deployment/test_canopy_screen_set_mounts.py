"""Every web terminal that shows the screen viewer binds the declared screen sets.

A deployment declares screens its host holds outside the repository under
``web.panels.canopy.screen_sets``. The deploy creates a missing directory
before compose runs and binds each set read-only at ``screens/<folder>/`` of
the screen library of every terminal whose project shows the CANOPY panel.
"""

from __future__ import annotations

import copy
import logging
from pathlib import Path
from typing import Any

import pytest
import yaml

from osprey.deployment.compose_generator import (
    canopy_screen_set_mounts,
    configured_canopy_screen_sets,
    ensure_canopy_screen_set_dirs,
)
from osprey.deployment.web_terminals.render import render_web_terminals

from .web_terminals.test_golden_render import EXAMPLE_CONFIG

SETS = {"generated": "var/canopy/generated", "survey": "/srv/screens/survey"}


def _config(sets: Any = None) -> dict[str, Any]:
    config = copy.deepcopy(EXAMPLE_CONFIG)
    config["web"] = {
        "panels": {"canopy": {"enabled": True, "screen_sets": SETS if sets is None else sets}}
    }
    return config


def _terminals(config: dict[str, Any], **inputs: Any) -> dict[str, list[str]]:
    document = yaml.safe_load(render_web_terminals(config, **inputs)["docker-compose.web.yml"])
    return {
        name: [volume for volume in service["volumes"] if isinstance(volume, str)]
        for name, service in document["services"].items()
        if any(
            str(entry).startswith("OSPREY_GUARDED_RUN_DIR=")
            for entry in service.get("environment") or []
        )
    }


def test_a_set_is_bound_read_only_at_its_folder_of_the_library() -> None:
    assert canopy_screen_set_mounts(_config(), "/app/dls_controls-assistant") == [
        "./var/canopy/generated:"
        "/app/dls_controls-assistant/web/canopy/library/screens/generated:ro",
        "/srv/screens/survey:/app/dls_controls-assistant/web/canopy/library/screens/survey:ro",
    ]


def test_an_environment_reference_is_left_for_compose_to_read() -> None:
    mounts = canopy_screen_set_mounts(_config({"generated": "${SCREENS_DIR}/generated"}), "/app/p")
    assert mounts == ["${SCREENS_DIR}/generated:/app/p/web/canopy/library/screens/generated:ro"]


@pytest.mark.parametrize("config", [{}, {"web": None}, {"web": {"panels": {"canopy": True}}}])
def test_no_declaration_binds_nothing(config: dict[str, Any]) -> None:
    assert canopy_screen_set_mounts(config, "/app/p") == []
    assert configured_canopy_screen_sets(config, "/repo") == ()


def test_every_terminal_showing_the_viewer_binds_every_set() -> None:
    terminals = _terminals(_config(), canopy_renders={"assistant"})

    assert len(terminals) >= 2, sorted(terminals)
    for name, volumes in terminals.items():
        bound = [volume for volume in volumes if "/web/canopy/library/screens/" in volume]
        assert [volume.split(":", 1)[0] for volume in bound] == [
            "./var/canopy/generated",
            "/srv/screens/survey",
        ], name
        assert all(volume.endswith(":ro") for volume in bound), name


def test_a_terminal_that_does_not_show_the_viewer_binds_none() -> None:
    for name, volumes in _terminals(_config(), canopy_renders=set()).items():
        assert not [v for v in volumes if "/web/canopy/library/" in v], name


def test_a_deployment_declaring_no_set_renders_as_before() -> None:
    plain = render_web_terminals(copy.deepcopy(EXAMPLE_CONFIG))["docker-compose.web.yml"]
    declared_none = render_web_terminals(
        copy.deepcopy(EXAMPLE_CONFIG), canopy_renders={"assistant"}
    )["docker-compose.web.yml"]
    assert declared_none == plain


def test_a_missing_directory_is_created_and_an_empty_set_warned_about(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    config = _config({"generated": "var/canopy/generated"})

    with caplog.at_level(logging.WARNING):
        found = ensure_canopy_screen_set_dirs(tmp_path, config)

    assert found == [tmp_path / "var" / "canopy" / "generated"]
    assert found[0].is_dir()
    assert "holds no screen" in caplog.text


def test_a_set_that_holds_a_screen_is_left_alone_without_a_word(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    screen = tmp_path / "var" / "canopy" / "generated" / "home" / "home.screen.json"
    screen.parent.mkdir(parents=True)
    screen.write_text('{"kind": "screen"}')

    with caplog.at_level(logging.WARNING):
        ensure_canopy_screen_set_dirs(tmp_path, _config({"generated": "var/canopy/generated"}))

    assert caplog.text == ""
    assert screen.is_file()


def test_a_directory_that_cannot_be_created_warns_and_goes_on(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    (tmp_path / "var").write_text("a file where the directory would go")

    with caplog.at_level(logging.WARNING):
        found = ensure_canopy_screen_set_dirs(tmp_path, _config({"generated": "var/generated"}))

    assert found == []
    assert "cannot create" in caplog.text
