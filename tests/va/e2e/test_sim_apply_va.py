"""A scenario fault ``osprey sim apply`` turns on reaches a live reading within two ticks.

The container's composite re-reads the ``active_scenarios`` file on every
runner pass and rebuilds at the newly active set when the file has changed;
the next pass serves the rebuilt model. So once the container can see the
changed file, a fault the new set turns on is served within two runner ticks.

The clock starts when the file the host wrote reads the same inside the
container: how long a desktop container runtime's file sharing takes to show
a host write to the container is the runtime's, not the virtual accelerator's.

The directory conftest's kick scenario puts a nonzero vertical closed orbit
at :data:`~tests.va.e2e.conftest.KICK_MONITOR`, and the session container
serves its monitors without their declared motion, so the reading there is
the solved orbit exactly. Adding the shipped ``bpm-polarity`` scenario, which
inverts that monitor's polarity, turns the reading ``r`` into ``-r``.

``osprey sim reset`` writes the same file again; the container rebuilds at the
same set and a setpoint a client wrote reads its start value again.
"""

from __future__ import annotations

import asyncio
import subprocess
import time
from typing import Any

import pytest

from osprey_connectors.simulation import DEFAULT_TICK_S
from tests._live import wait_until
from tests.va._collection import assert_module_collected
from tests.va.e2e import conftest as e2e_conftest

#: The session container is booted without ``VA_POLL_INTERVAL_S``, so its
#: runner ticks at the default.
TICK_S = DEFAULT_TICK_S
#: The shipped scenario that inverts the kick monitor's polarity.
POLARITY_SCENARIO = "bpm-polarity"
#: How long an apply may take to become visible inside the container: a
#: desktop runtime's file sharing, not a property of the virtual accelerator.
VISIBLE_BOUND_S = 30.0
#: How long the container may take to serve a scenario set this module only
#: prepares, rather than times.
SETTLE_BOUND_S = 30.0
#: The interval between polls while a reading is timed.
POLL_S = 0.05

#: Floor for this module's own test count -- a guard against a refactor that
#: leaves the file importable but empty, which would otherwise pass silently.
MIN_COLLECTED_TESTS = 3


def _active_inside_container() -> str:
    """The ``active_scenarios`` file as the session container reads it."""
    result = subprocess.run(
        [
            "docker",
            "exec",
            e2e_conftest.CONTAINER_NAME,
            "cat",
            "/state/simulation/active_scenarios",
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    return result.stdout if result.returncode == 0 else ""


def _apply(project: e2e_conftest.VaProject, *scenarios: str) -> None:
    """``osprey sim apply`` the scenarios, then wait until the container sees the file."""
    applied = project.sim_apply(*scenarios)
    assert applied.returncode == 0, applied.stdout + applied.stderr
    written = (project.state_dir / "active_scenarios").read_text(encoding="utf-8")
    wait_until(
        lambda: _active_inside_container() == written,
        timeout=VISIBLE_BOUND_S,
        interval=POLL_S,
        what=f"the container seeing the active_scenarios file the host wrote ({written!r})",
    )


async def _read(connector: Any) -> float:
    return float((await connector.read_channel(e2e_conftest.KICK_MONITOR)).value)


async def _settle(connector: Any, predicate: Any) -> float:
    """Poll the kick monitor until ``predicate`` holds; return the reading."""
    deadline = time.monotonic() + SETTLE_BOUND_S
    value = await _read(connector)
    while not predicate(value):
        assert time.monotonic() < deadline, (
            f"{e2e_conftest.KICK_MONITOR} never settled (last read {value})"
        )
        await asyncio.sleep(POLL_S)
        value = await _read(connector)
    return value


@pytest.mark.asyncio
async def test_sim_apply_flips_the_monitor_sign_within_two_ticks(
    va_container: e2e_conftest.VaProject,
) -> None:
    project = va_container
    with e2e_conftest.patched_config(**{"control_system.writes": "allowed"}):
        connector = await e2e_conftest.connect_va()
        try:
            _apply(project, e2e_conftest.KICK_SCENARIO_NAME)
            before = await _settle(connector, lambda value: value != 0.0)

            _apply(project, e2e_conftest.KICK_SCENARIO_NAME, POLARITY_SCENARIO)
            visible = time.monotonic()
            deadline = visible + 2 * TICK_S
            issued = visible
            after = await _read(connector)
            while after != -before:
                await asyncio.sleep(POLL_S)
                if time.monotonic() > deadline:
                    break
                issued = time.monotonic()
                after = await _read(connector)
        finally:
            _apply(project, "nominal")
            await _settle(connector, lambda value: value == 0.0)

    assert before != 0.0
    assert after == -before, (
        f"{e2e_conftest.KICK_MONITOR} read {after}, not {-before}, by "
        f"{issued - visible:.2f} s after the container saw {POLARITY_SCENARIO!r}; "
        f"the bound is two ticks, {2 * TICK_S} s, plus one read"
    )


@pytest.mark.asyncio
@pytest.mark.usefixtures("va_switch_on")
async def test_sim_reset_drops_a_client_write_and_serves_the_start_value(
    va_container: e2e_conftest.VaProject,
) -> None:
    project = va_container
    address = e2e_conftest.TEXTURE_ECHO_SETPOINT
    written = e2e_conftest.TEXTURE_PLANTED_VALUE
    with e2e_conftest.patched_config(**{"control_system.writes": "allowed"}):
        connector = await e2e_conftest.connect_va()
        start = float((await connector.read_channel(address)).value)
        assert start != written

        result = await connector.write_channel(address, written)
        assert result.outcome == "confirmed", (
            f"setup write was {result.outcome}: {result.error_message or result.notes}"
        )
        held = float((await connector.read_channel(address)).value)

        before = (project.state_dir / "active_scenarios").stat().st_mtime_ns
        reset = project.sim_reset()
        assert reset.returncode == 0, reset.stdout + reset.stderr
        assert reset.stdout.startswith("\u2713 Reset: ")
        assert (project.state_dir / "active_scenarios").stat().st_mtime_ns > before

        deadline = time.monotonic() + VISIBLE_BOUND_S + SETTLE_BOUND_S
        after = held
        while after != start and time.monotonic() < deadline:
            await asyncio.sleep(POLL_S)
            after = float((await connector.read_channel(address)).value)

    assert held == pytest.approx(written)
    assert after == start, f"{address} read {after} after the reset, not its start value {start}"


# ---------------------------------------------------------------------------


def test_this_module_collects_its_whole_suite(request: pytest.FixtureRequest) -> None:
    """Vacuous-green guard: an empty or half-collected module fails here."""
    assert_module_collected(request, __file__, MIN_COLLECTED_TESTS)
