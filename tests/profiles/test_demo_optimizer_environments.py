"""The demo's optimizer environments load, and name what its facility holds.

The demo preset points ``optimizer.environments_dir`` at a directory that
``osprey init`` seeds from the demo app template. Each file there must load
with the optimizer's own loader, and every channel it names must be a channel
of the facility the preset copies, in that channel's unit. Each knob's range
must lie inside its channel's limits, and no step or preset window may be wider
than the channel's ``max_step``.
"""

from __future__ import annotations

from pathlib import PurePosixPath
from typing import Any

import pytest
import yaml

from osprey import repo_layout
from osprey.cli.build_profile_resolve import resolve_build_document
from osprey.cli.profile_cmd import _preset_data
from osprey.cli.templates.manager import TemplateManager
from osprey.cli.templates.preset_data import PresetData
from osprey_facility import source_tree
from osprey_optimizer.environments.spec import (
    EnvironmentFile,
    expand_channels,
    load_environment_file,
)

PRESET = "demo"


@pytest.fixture(scope="module")
def demo() -> PresetData:
    return _preset_data(TemplateManager(), PRESET)


@pytest.fixture(scope="module")
def environments_dir() -> str:
    optimizer = resolve_build_document(None, PRESET).profile.optimizer
    assert optimizer is not None and optimizer.environments_dir
    return optimizer.environments_dir


@pytest.fixture(scope="module")
def environments(demo: PresetData, environments_dir: str) -> dict[str, EnvironmentFile]:
    """Every file the optimizer loads from the directory: ``*.yml`` and ``*.yaml``."""
    directory = demo.app_root / environments_dir
    shipped = sorted([*directory.glob("*.yml"), *directory.glob("*.yaml")])
    return {path.name: load_environment_file(path) for path in shipped}


@pytest.fixture(scope="module")
def channels(demo: PresetData) -> dict[str, dict[str, Any]]:
    assert demo.facility_root is not None
    path = demo.facility_root / source_tree.path("channels")
    return {record["id"]: record for record in yaml.safe_load(path.read_text(encoding="utf-8"))}


@pytest.fixture(scope="module")
def limits(demo: PresetData) -> dict[str, dict[str, Any]]:
    assert demo.facility_root is not None
    path = demo.facility_root / source_tree.path("limits")
    document = yaml.safe_load(path.read_text(encoding="utf-8"))
    return {record["address"]: record for record in document["records"]}


def test_init_seeds_the_directory_the_profile_names(demo: PresetData, environments_dir: str):
    """The files sit in the app template where the seeded row copies them from."""
    seeded = repo_layout.paths(repo_layout.rows_with_init(repo_layout.InitRole.SEEDED))
    assert any(PurePosixPath(environments_dir).is_relative_to(row) for row in seeded)
    assert (demo.app_root / environments_dir).is_dir()


def test_two_environments_load_under_their_own_names(environments: dict[str, EnvironmentFile]):
    names = [env.name for env in environments.values()]
    assert len(names) >= 2
    assert len(set(names)) == len(names)


def _knobs(environments: dict[str, EnvironmentFile]) -> list[tuple[str, EnvironmentFile, str]]:
    return [(file, env, name) for file, env in environments.items() for name in env.variables]


def test_every_channel_is_a_facility_channel_in_its_unit(
    environments: dict[str, EnvironmentFile], channels: dict[str, dict[str, Any]]
):
    for file, env, name in _knobs(environments):
        variable = env.variables[name]
        setpoint = channels[variable.setpoint or name]
        assert setpoint.get("role") == "setpoint", (file, name)
        assert variable.readback == setpoint.get("pair"), (file, name)
        assert variable.units == setpoint.get("unit"), (file, name)
        tolerance = (setpoint.get("tolerance") or {}).get("absolute")
        if tolerance is not None:
            assert env.readback_tolerance(name) >= tolerance, (file, name)
    for file, env in environments.items():
        for key, observable in env.observables.items():
            patterns = observable.channels or [observable.channel]
            for channel in (c for pattern in patterns for c in expand_channels(pattern)):
                assert channel in channels, (file, key, channel)
                assert observable.units == channels[channel].get("unit"), (file, key, channel)


def _window(override: Any, variable: Any) -> float:
    """The widest search window a preset override allows the knob."""
    if override.window_abs is not None:
        return 2 * override.window_abs
    if override.window_fraction is not None:
        return override.window_fraction * (variable.max - variable.min)
    low = variable.min if override.min is None else override.min
    high = variable.max if override.max is None else override.max
    return high - low


def test_every_knob_stays_inside_its_channel_limits(
    environments: dict[str, EnvironmentFile], limits: dict[str, dict[str, Any]]
):
    for file, env, name in _knobs(environments):
        variable = env.variables[name]
        entry = limits[variable.setpoint or name]
        assert entry.get("writable", True), (file, name)
        low, high = entry["min_value"], entry["max_value"]
        assert low <= variable.min <= variable.max <= high, (file, name)
        max_step = entry.get("max_step")
        if max_step is not None:
            assert variable.step_size <= max_step, (file, name)
        for preset, setup in env.presets.items():
            override = setup.variable_overrides.get(name)
            if override is None:
                continue
            for bound in (override.min, override.max):
                assert bound is None or variable.min <= bound <= variable.max, (file, preset, name)
            if max_step is not None:
                assert _window(override, variable) <= max_step, (file, preset, name)
