"""A session-writes journal planted in the state mount moves no served setpoint.

The mock connector keeps the writes it took in ``<state dir>/mock/writes.json``
and replays them in every mock connector on the same view; that journal is the
mock's alone. A virtual accelerator container mounts the same state directory
for its active scenarios, so a journal found there must leave it untouched:
the container serves its wiring, never a write some other process recorded.

This module plants a well-formed journal -- the shape the mock connector
writes, under the active set the containers serve, naming writable setpoints
at values inside their bands and away from their defaults -- before booting
two containers over the same view and state directory, the sandbox
(``VA_INSTANCE=virtual_accelerator``) and the stand-in
(``VA_INSTANCE=live_standin``). A wired setpoint's start value is its wiring
default and a texture setpoint's is its seed's nominal, and the journal names
one of each kind. Three ticks after each container serves, every such setpoint
reads its start value over Channel Access.

A last leg is the control: a mock connector on the same view and state
directory reads the planted values back, so the journal the containers ignored
is one its own reader replays.

Every Channel Access operation happens in a subprocess that leaves through
``os._exit``, for the reasons ``conftest.py`` gives; this process never becomes
a Channel Access client.

The whole directory is opt-in behind ``OSPREY_VA_E2E_ENABLE=1``; the skip is
applied by ``conftest.pytest_collection_modifyitems``.
"""

from __future__ import annotations

import contextlib
import json
import os
import subprocess
import sys
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from osprey_connectors.simulation.values import DEFAULT_BOOL_OPTIONS, LABELLED_TYPES
from osprey_connectors.simulation.view import VIEW_RELPATH, Channel, SimulatorView
from osprey_connectors_tests._harness._ports import reserved_port
from osprey_facility import TEXTURE
from tests.va._collection import assert_module_collected
from tests.va.e2e import conftest as e2e_conftest

#: Container-name prefix; ``_serving`` appends the run's own reserved port.
CONTAINER_PREFIX = "osprey-va-e2e-journal"

#: The instance each container serves as.
SANDBOX_INSTANCE = "virtual_accelerator"
STANDIN_INSTANCE = "live_standin"
INSTANCES = (SANDBOX_INSTANCE, STANDIN_INSTANCE)

#: A local run on Apple Silicon is emulated.
BOOT_TIMEOUT_S = 180.0

#: What the readiness probe waits for.
PROBE_CHANNEL = e2e_conftest.READINESS_ADDRESS

#: The containers' tick, stated rather than left to the default, and how many
#: of them pass before the setpoints are read.
TICK_S = 1.0
TICKS = 3

#: The prefix of the one line a Channel Access child reports on; the client
#: library writes notices of its own to the same stream.
REPORT_MARK = "REPORT "

#: Bound on one Channel Access subprocess reading every wired setpoint.
CA_CHILD_TIMEOUT_S = 120.0

#: The mock connector's journal, under the state directory.
JOURNAL = ("in_process", "writes.json")


#: Floor for this module's own test count -- a guard against a refactor that
#: leaves the file importable but empty, which would otherwise pass silently.
MIN_COLLECTED_TESTS = 3


# ---------------------------------------------------------------------------
# The served tree, its wiring defaults and the planted journal
# ---------------------------------------------------------------------------


def _wiring_defaults(view: SimulatorView) -> dict[str, float]:
    """Every writable setpoint the view's wiring gives a default, with that default."""
    return {
        binding.address: float(binding.record["default"])
        for binding in view.bindings(served_only=False)
        if binding.direction == "write"
        and binding.record.get("default") is not None
        and _writable_setpoint(view.channel(binding.address))
    }


def _seed_nominals(view: SimulatorView) -> dict[str, float]:
    """Every writable texture setpoint whose seed states a nominal, as Channel Access reads it.

    A bool or enum seed states a label, which Channel Access reads as its index.
    """
    nominals: dict[str, float] = {}
    for address in view.channels():
        channel = view.channel(address)
        nominal = (view.seed(address) or {}).get("start")
        if _writable_setpoint(channel) and channel.owner == TEXTURE and nominal is not None:
            if channel.value_type in LABELLED_TYPES:
                nominal = list(channel.options or DEFAULT_BOOL_OPTIONS).index(nominal)
            nominals[address] = float(nominal)
    return nominals


def _writable_setpoint(channel: Channel) -> bool:
    return channel.role == "setpoint" and channel.writable


def _state_stamp(stat: os.stat_result) -> list[int]:
    """The state stamp a journal records: the state file's inode, mtime and size."""
    return [stat.st_ino, stat.st_mtime_ns, stat.st_size]


def _plant_journal(state_dir: Path, planted: dict[str, float]) -> Path:
    """Write the journal the mock connector would have written; return its path."""
    from osprey_connectors.control_system._va_in_process_connector import active_set_sha256
    from osprey_connectors.simulation.state import (
        ACTIVE_SCENARIOS_FILENAME,
        read_active_state,
        resolve_active_scenarios,
    )

    active = resolve_active_scenarios(read_active_state(state_dir)[0])
    path = state_dir.joinpath(*JOURNAL)
    path.parent.mkdir(parents=True, exist_ok=True)
    writes = [[seq, address, value] for seq, (address, value) in enumerate(planted.items(), 1)]
    document = {
        "active_set_sha256": active_set_sha256(active),
        "state_stamp": _state_stamp((state_dir / ACTIVE_SCENARIOS_FILENAME).stat()),
        "seq": len(writes),
        "writes": writes,
    }
    path.write_text(json.dumps(document), encoding="utf-8")
    return path


def _readable_by_anyone(root: Path) -> None:
    """Open *root*'s tree to the container's user, which is not this process's."""
    for directory, _subdirs, files in os.walk(root):
        Path(directory).chmod(0o755)
        for name in files:
            (Path(directory) / name).chmod(0o644)


@pytest.fixture(scope="module")
def planted() -> dict[str, float]:
    """The planted writes: wired setpoints and one texture setpoint, each at a
    value inside its band and away from its start value.

    The wired setpoints are the correctors of slots 0 and 1; the texture
    setpoint is the scenario world's echo setpoint, at its planted value.
    """
    return {
        e2e_conftest.corrector_at_slot(0).setpoint_address: 3.0,
        e2e_conftest.corrector_at_slot(1).setpoint_address: 2.5,
        e2e_conftest.TEXTURE_ECHO_SETPOINT: e2e_conftest.TEXTURE_PLANTED_VALUE,
    }


@pytest.fixture(scope="module")
def project(
    tmp_path_factory: pytest.TempPathFactory, planted: dict[str, float]
) -> e2e_conftest.VaProject:
    """A scratch deployment whose state directory holds the planted journal."""
    staged = e2e_conftest.stage_va_project(tmp_path_factory.mktemp("va_planted_journal"))
    _plant_journal(staged.state_dir, planted)
    _readable_by_anyone(staged.state_dir)
    _readable_by_anyone(staged.data_dir)
    return staged


@pytest.fixture(scope="module")
def defaults(project: e2e_conftest.VaProject, planted: dict[str, float]) -> dict[str, float]:
    """The start value of every writable setpoint the containers serve with one."""
    view = SimulatorView.open(project.data_dir / VIEW_RELPATH.name)
    wired = _wiring_defaults(view)
    textured = _seed_nominals(view)
    assert not wired.keys() & textured.keys(), "a setpoint is both wired and texture-owned"
    found = {**wired, **textured}
    for address, value in planted.items():
        assert address in found, f"{address} has no start value in the served view"
        assert value != found[address], f"{address} is planted at its own start value"
    return found


# ---------------------------------------------------------------------------
# The containers
# ---------------------------------------------------------------------------


def _caget_many(port: int, addresses: list[str], *, timeout: float) -> dict[str, Any]:
    """Each address's value on the container serving *port*, read out of process.

    An address that does not answer reads ``None``.
    """
    code = (
        "import asyncio, json, os, sys, aioca\n"
        f"names = {addresses!r}\n"
        f"values = asyncio.run(aioca.caget(names, timeout={timeout}, throw=False))\n"
        "out = {n: (None if isinstance(v, aioca.CANothing) else float(v))\n"
        "       for n, v in zip(names, values)}\n"
        f"sys.stdout.write('\\n' + {REPORT_MARK!r} + json.dumps(out) + '\\n')\n"
        "sys.stdout.flush()\n"
        "os._exit(0)\n"
    )
    run = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        timeout=CA_CHILD_TIMEOUT_S,
        env=e2e_conftest.ca_client_environment(port),
    )
    lines = [line for line in run.stdout.splitlines() if line.startswith(REPORT_MARK)]
    assert lines, f"the Channel Access child reported nothing:\n{run.stdout}\n{run.stderr}"
    report: dict[str, Any] = json.loads(lines[-1][len(REPORT_MARK) :])
    return report


def _served(port: int) -> bool:
    """Whether the container on *port* answers the probe channel, asked out of process."""
    try:
        return _caget_many(port, [PROBE_CHANNEL], timeout=1.0)[PROBE_CHANNEL] is not None
    except (subprocess.TimeoutExpired, AssertionError):
        return False


@contextlib.contextmanager
def _serving(project: e2e_conftest.VaProject, *, instance: str) -> Iterator[int]:
    """Boot one container as *instance* over the project's view and state; yield its port."""
    with reserved_port() as port:
        with e2e_conftest.serving_container(
            f"{CONTAINER_PREFIX}-{port}",
            port,
            "-e",
            f"VA_INSTANCE={instance}",
            "-e",
            f"VA_POLL_INTERVAL_S={TICK_S}",
            "-e",
            "VA_STATE_DIR=/state/simulation",
            *e2e_conftest.data_root_run_args(project.data_dir),
            "-v",
            f"{project.state_dir}:/state/simulation:ro",
            boot_timeout=BOOT_TIMEOUT_S,
            served=_served,
        ):
            yield port


@pytest.fixture(scope="module")
def ports(project: e2e_conftest.VaProject) -> Iterator[dict[str, int]]:
    """Both instances, booted after the journal was planted, by instance name."""
    e2e_conftest.require_image()
    with _serving(project, instance=SANDBOX_INSTANCE) as sandbox:
        with _serving(project, instance=STANDIN_INSTANCE) as standin:
            yield {SANDBOX_INSTANCE: sandbox, STANDIN_INSTANCE: standin}


# ---------------------------------------------------------------------------
# The legs
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("instance", INSTANCES)
def test_every_setpoint_holds_its_wiring_default_after_three_ticks(
    ports: dict[str, int], defaults: dict[str, float], instance: str
) -> None:
    time.sleep(TICKS * TICK_S)

    served = _caget_many(ports[instance], sorted(defaults), timeout=10.0)

    unanswered = sorted(address for address, value in served.items() if value is None)
    moved = {
        address: (served[address], default)
        for address, default in defaults.items()
        if served[address] is not None
        and served[address] != pytest.approx(default, rel=1e-9, abs=1e-12)
    }
    assert not unanswered, f"{instance} does not answer {unanswered}"
    assert not moved, f"{instance} serves setpoints away from their wiring default: {moved}"


@pytest.mark.asyncio
async def test_the_in_process_connector_replays_the_planted_journal(
    project: e2e_conftest.VaProject, ports: dict[str, int], planted: dict[str, float]
) -> None:
    from osprey_connectors.control_system._va_in_process_connector import VAInProcessConnector

    del ports  # the containers read the journal first, and the mock may rewrite it
    connector = VAInProcessConnector()
    with e2e_conftest.patched_config():
        await connector.connect(
            {
                "simulator_view": str(project.data_dir / VIEW_RELPATH.name),
                "response_delay_ms": 0,
            }
        )
        try:
            replayed = {
                address: (await connector.read_channel(address)).value for address in planted
            }
        finally:
            await connector.disconnect()

    assert replayed == pytest.approx(planted)


# ---------------------------------------------------------------------------


def test_this_module_collects_its_whole_suite(request: pytest.FixtureRequest) -> None:
    """Vacuous-green guard: an empty or half-collected module fails here."""
    assert_module_collected(request, __file__, MIN_COLLECTED_TESTS)
