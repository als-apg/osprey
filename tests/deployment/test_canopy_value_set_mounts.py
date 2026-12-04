"""Every web terminal shares one host ``var/canopy_value_sets``.

A set of values a screen saves on one console is the set a restore on another
reads, so the deploy provisions ``var/canopy_value_sets/<target>/`` on the
host before compose runs and binds ``var/canopy_value_sets`` read-write under
the container repo root of every web terminal.
"""

from __future__ import annotations

import copy
import stat
from pathlib import Path
from typing import Any

import yaml

from osprey.deployment.compose_generator import (
    VALUE_SETS_DIR_ENV_VAR,
    _ensure_agent_data_structure,
    canopy_value_sets_relpath,
    ensure_canopy_value_set_dirs,
)
from osprey.deployment.web_terminals.render import render_web_terminals
from osprey.integrations.canopy.value_sets import VALUE_SETS_DIR

from .web_terminals.test_golden_render import EXAMPLE_CONFIG

SOURCE = "./var/canopy_value_sets"

#: A deployment on a real control system with the Virtual Accelerator beside it.
LIVE_AND_VA = {
    "type": "epics",
    "connector": {"epics": {"gateways": {}}, "virtual_accelerator": {"port": 5064}},
}


def _assert_shared(path: Path) -> None:
    mode = path.stat().st_mode
    assert path.is_dir()
    assert mode & stat.S_ISGID
    assert mode & stat.S_IWGRP


def test_the_relpath_is_the_stores_own_directory() -> None:
    assert canopy_value_sets_relpath() == f"var/{VALUE_SETS_DIR}"


def test_each_configured_target_is_provisioned(tmp_path: Path) -> None:
    gid = ensure_canopy_value_set_dirs(tmp_path, {"control_system": LIVE_AND_VA})

    root = tmp_path / "var" / VALUE_SETS_DIR
    _assert_shared(root)
    assert sorted(path.name for path in root.iterdir()) == ["live", "va"]
    for target in root.iterdir():
        _assert_shared(target)
    assert gid == root.stat().st_gid


def test_the_build_path_provisions_it(tmp_path: Path) -> None:
    config: dict[str, Any] = {
        "project_root": str(tmp_path),
        "control_system": {
            "type": "virtual_accelerator",
            "connector": {"virtual_accelerator": {"serving": "in_process"}},
        },
    }

    _ensure_agent_data_structure(config)

    _assert_shared(tmp_path / "var" / VALUE_SETS_DIR / "va")


def test_every_web_terminal_mounts_the_one_host_directory() -> None:
    document = yaml.safe_load(
        render_web_terminals(copy.deepcopy(EXAMPLE_CONFIG))["docker-compose.web.yml"]
    )

    terminals = {
        name: service
        for name, service in document["services"].items()
        if any(
            str(entry).startswith("OSPREY_GUARDED_RUN_DIR=")
            for entry in service.get("environment") or []
        )
    }
    assert len(terminals) >= 2, sorted(document["services"])
    for name, service in terminals.items():
        environment = dict(str(entry).split("=", 1) for entry in service["environment"])
        target = environment[VALUE_SETS_DIR_ENV_VAR]
        assert target.endswith(f"/{canopy_value_sets_relpath()}"), name
        mounts = [
            volume
            for volume in service["volumes"]
            if isinstance(volume, str) and volume.split(":", 1)[0] == SOURCE
        ]
        assert mounts == [f"{SOURCE}:{target}"], name
