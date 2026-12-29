"""Shared fixtures for the Virtual Accelerator live-container e2e suite.

Every test in this directory needs a real ``osprey-va-full`` container
actually serving Channel Access -- these are integration tests against a
live soft-IOC, not unit tests, and are opt-in via ``OSPREY_VA_E2E_ENABLE=1``
(unset, the whole directory collects cleanly and every test skips).

Container lifecycle: ONE session-scoped container per pytest process, named
``osprey-va-e2e-<pid>`` and never anything else (the containment rules in the
run notes apply to that exact name), shared by every test in this directory;
they run serially in one pytest process, so there's no port contention. The
pid suffix is what keeps two concurrent runs from destroying each other: this
fixture force-removes its container by name on the way in, as stale-cleanup
from a crashed prior run, and against a *live* peer sharing one fixed name
that is not cleanup -- it kills the peer mid-test, which then fails with a
boot timeout or a dropped connection that reads as environmental rather than
as a collision. The ``osprey-va-e2e`` prefix is kept so a stray container is
still recognisable by eye. It's bind-mounted against a *scratch* data root
rendered from the Demo preset (never the repo's own copy --
``osprey sim apply`` mutates ``active_scenarios`` and this suite adds its own
synthetic scenarios), so the fixture is free to write into it. What gets
rendered is the layout ``osprey build`` writes for a project: the simulator
view under ``data/simulator/``, from the preset's ``facility/``. Every
container of this suite starts in the suite set (:data:`SUITE_SCENARIOS`),
which serves the monitor readings without their declared motion, and every set
the suite applies keeps it. The container serves as the instance
``VA_INSTANCE`` names: the entrypoint refuses to boot without one. See
``stage_demo_data_dir``.

Process-boundary note: this conftest and every test module in this directory
may import ``aioca`` (a CA *client*), but must NEVER import a Channel Access
server -- the server extension bundles its own EPICS base, and importing it
in-process breaks this process's ability to act as a CA client. The IOC itself
only ever runs inside the container, in its own process.

``sweep_check`` (below) is loaded here, once, from its file path -- it's a
script under ``scripts/va/``, not an importable dotted package -- so
test_full_sweep.py and test_finder_live_reads.py can both import it from this
conftest instead of each re-doing the ``importlib.util`` load.
"""

from __future__ import annotations

import atexit
import gc
import importlib.util
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
import yaml

from osprey.services.virtual_accelerator.entrypoint import READY_MARKER
from osprey_connectors.simulation.engines import wired_channels
from osprey_connectors.simulation.view import VIEW_RELPATH, SimulatorView
from osprey_connectors_tests._harness._ports import hold_ports, reserved_port
from osprey_facility.records import FacilityRecords
from tests._builds import FRAMEWORK_CHECKS
from tests._facility_file import demo_facility_document
from tests._simulator_view import channel_record
from tests.e2e._deploy_support import find_osprey_console_script
from tests.e2e._facility_select import LaneSelection, lane_selection, second_model

# Re-exported: the modules of this directory read the image under test and its
# remedy as ``e2e_conftest.IMAGE`` and ``e2e_conftest.IMAGE_REMEDY``.
from tests.va.e2e._image import IMAGE as IMAGE
from tests.va.e2e._image import IMAGE_REMEDY as IMAGE_REMEDY

REPO_ROOT = Path(__file__).resolve().parents[3]

# import-time required because scripts/ is not a package: sweep_check.py is
# loaded by path and registered in sys.modules before exec so the fixtures
# below can reference it at collection time.
_SWEEP_SCRIPT = REPO_ROOT / "scripts" / "va" / "sweep_check.py"
_spec = importlib.util.spec_from_file_location("va_sweep_check", _SWEEP_SCRIPT)
assert _spec is not None and _spec.loader is not None
sweep_check = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = sweep_check
_spec.loader.exec_module(sweep_check)

ENV_FLAG = "OSPREY_VA_E2E_ENABLE"
E2E_ENABLED = os.environ.get(ENV_FLAG) == "1"

# Per-process, so two concurrent runs cannot force-remove each other's live
# container -- see the module docstring. Everything that creates, inspects or
# removes the container uses this one name.
CONTAINER_NAME = f"osprey-va-e2e-{os.getpid()}"
# The CONTAINER serves Channel Access on the protocol default, which the image
# fixes; the HOST side of the publish is a reserved port, because 5064
# on this host belongs to whatever real deployment the operator is running
# (`port_layout.CA_DEFAULT_PORT` keeps VA instance 1 there on purpose, so a
# dev machine routinely holds it). Name-server mode (`use_name_server: true`,
# EPICS_CA_NAME_SERVERS) carries the remap: the client dials the mapped host
# port over TCP and never needs the container's own number. The shipped 5064
# default itself is covered at render level — tests/cli/test_va_default_config.py
# and tests/cli/test_rendered_va_block.py pin it — so nothing here has to
# squat the live port to keep that contract tested.
CONTAINER_CA_PORT = 5064


# import-time required because CA_PORT is per-process module state: every
# fixture and helper in this package must agree on the one reserved number,
# and a fixture-scoped reservation would hand xdist workers different ports
# for constants already bound at collection. The reservation is held until the
# process exits, so no other test process on the host is handed the number
# before docker publishes it.
(CA_PORT,) = hold_ports(1)
# Generous on purpose. Boot-to-first-served-answer measured 9-15 s across six
# container boots on this host -- the VA images are pinned ``linux/amd64`` and
# the host is Apple Silicon, so every local boot is emulated. A 30 s ceiling is
# ~2x a 15 s boot, thin enough to flake; a slow boot that still succeeds costs
# nothing here, while a real failure gets its container logs into the error
# either way.
CONTAINER_BOOT_TIMEOUT_S = 120.0

PRESET_FACILITY_DIR = REPO_ROOT / "src/osprey/templates/facilities/example"

#: The config a demo view is rendered with: the preset's control-system type
#: and limits posture, every model served.
VIEW_CONFIG: dict[str, Any] = {
    "control_system": {
        "type": "virtual_accelerator",
        "limits_checking": {"enabled": True, "mode": "optional"},
    }
}


def _render_view(facility: Path, root: Path, doc: Any = None) -> tuple[Any, SimulatorView]:
    """Build ``facility``, unless ``doc`` is its build, and render its simulator view under ``root``.

    The view lands where a container mounts it, ``<root>/simulator/``, rendered
    with :data:`VIEW_CONFIG`.

    Returns:
        The built facility document and the rendered view.
    """
    from osprey.facility.views import ViewInputs
    from osprey.facility.views.simulator import write_simulator_view
    from osprey_facility.build import build_facility
    from osprey_facility.simulated_models import resolve_simulated

    if doc is None:
        doc = build_facility(facility, project_name="demo", extra_checks=FRAMEWORK_CHECKS)
    write_simulator_view(
        root / VIEW_RELPATH.name,
        ViewInputs(
            records=FacilityRecords(doc),
            rendered_config=VIEW_CONFIG,
            facility_dir=facility,
            simulated=resolve_simulated(VIEW_CONFIG, FacilityRecords(doc)),
            reported=None,
        ),
    )
    return doc, SimulatorView.open(root / VIEW_RELPATH.name)


def _render_preset() -> tuple[Any, SimulatorView]:
    """The preset's ``facility/``, built and rendered once per process.

    The render lands in a per-process temp directory removed at exit.
    """
    root = Path(tempfile.mkdtemp(prefix="osprey-va-e2e-preset-"))
    atexit.register(shutil.rmtree, root, ignore_errors=True)
    return _render_view(PRESET_FACILITY_DIR, root, demo_facility_document())


def _render_limits_view(document: Any) -> Path:
    """The limits view of the built preset ``document``.

    The view is what a build writes as ``channel_limits.json``, so the suite's
    lanes read exactly the bands a built project carries. It lands in a
    per-process temp directory removed at exit.
    """
    from osprey.facility.views.limits import LIMITS_FILE, limits_document

    root = Path(tempfile.mkdtemp(prefix="osprey-va-e2e-limits-"))
    atexit.register(shutil.rmtree, root, ignore_errors=True)
    target = root / LIMITS_FILE
    target.write_text(
        json.dumps(limits_document(FacilityRecords(document)), indent=2), encoding="utf-8"
    )
    return target


# import-time required because lanes read the bands and the lane's channels at
# import (``LIMITS_OVERRIDES`` in test_limits_enforcement, the module constants
# built from ``LANE``), before any fixture runs. The two share one build.
PRESET_DOCUMENT, PRESET_VIEW = _render_preset()
LIMITS_DB_PATH = _render_limits_view(PRESET_DOCUMENT)

#: The lane model and the channels of it every lane of this suite reads and
#: writes, selected from the preset's own view.
LANE: LaneSelection = lane_selection(PRESET_VIEW)
LANE_MODEL = LANE.model
#: A channel harmless to read at boot time: the lane corrector's readback,
#: coupled to the physics model and never written by a readiness probe.
READINESS_ADDRESS = LANE.readback
#: The lane model's corrector a limits record bounds at both ends.
BOUNDED_SETPOINT = LANE.setpoint
#: A model a lane tests beside the lane model on purpose.
SECOND_MODEL = second_model(PRESET_VIEW, PRESET_DOCUMENT)

#: The instance every container of this suite serves as, and the ``docker
#: run`` arguments naming it. The entrypoint refuses a boot without one.
INSTANCE = "virtual_accelerator"
DEMO_NAMESPACE_RUN_ARGS = ("-e", f"VA_INSTANCE={INSTANCE}")


def stage_demo_data_dir(root: Path) -> Path:
    """Render, under *root*, the data root a demo container mounts; return *root*.

    The layout the IOC reads is the one ``osprey build`` writes for a project:
    the simulator view under ``<root>/simulator/``. It is rendered from a copy
    of the preset's ``facility/`` that also carries this suite's synthetic
    additions, so each is one the container's composite and ``osprey sim
    apply`` both know:

    * the burst scenario (:data:`BURST_SCENARIO_NAME`), which moves one gauge;
    * the unstable scenario (:data:`UNSTABLE_SCENARIO_NAME`), under which the
      physics model's closed-orbit solve fails;
    * the kick scenario (:data:`KICK_SCENARIO_NAME`), which puts a nonzero
      closed orbit at :data:`KICK_MONITOR`;
    * the seeded-readout scenario (:data:`SEEDED_READOUT_SCENARIO_NAME`),
      which gives :data:`SEEDED_READOUT_BPM` a readout offset and gain;
    * the still-monitors scenario (:data:`STILL_MONITORS_SCENARIO_NAME`),
      which serves every monitor reading without its declared noise and drift;
    * a string channel (:data:`STRING_CHANNEL`) seeded with
      :data:`STRING_NOMINAL`, so the served view holds a string channel the
      texture owns beside the physics model's status channel.

    The ``nominal`` scenario is the shipped one. The still-monitors scenario
    is what serves the monitors still, and a container starts in it by its
    active set (:data:`SUITE_SCENARIOS`); one booted with no scenario state
    serves ``nominal`` alone, with the declared motion.

    Rendered rather than layered on with extra bind mounts because a bind
    mount INTO a read-only mount cannot create its own mountpoint: the runtime
    refuses with EROFS.
    """
    with tempfile.TemporaryDirectory(prefix="osprey-va-e2e-facility-") as scratch:
        facility = Path(scratch) / "facility"
        shutil.copytree(PRESET_FACILITY_DIR, facility)
        for name, description, overrides in (
            (
                BURST_SCENARIO_NAME,
                "e2e-only synthetic scenario: overrides one VAC gauge to a "
                "value unambiguously distinct from its nominal baseline.",
                {BURST_CHANNEL: BURST_VALUE},
            ),
            (
                UNSTABLE_SCENARIO_NAME,
                "e2e-only synthetic scenario: a focusing quadrupole at a current "
                "with no stable closed orbit, so the physics model fails.",
                {UNSTABLE_QUADRUPOLE: UNSTABLE_CURRENT},
            ),
            (
                KICK_SCENARIO_NAME,
                "e2e-only synthetic scenario: one vertical corrector excited, so "
                "the vertical closed orbit is nonzero at the monitors.",
                {KICK_CORRECTOR: KICK_CURRENT},
            ),
        ):
            (facility / "simulation" / "scenarios" / f"{name}.yaml").write_text(
                yaml.safe_dump({"description": description, "overrides": overrides}),
                encoding="utf-8",
            )
        (facility / "simulation" / "scenarios" / f"{SEEDED_READOUT_SCENARIO_NAME}.yaml").write_text(
            yaml.safe_dump(
                {
                    "description": "e2e-only synthetic scenario: one monitor's readout offset "
                    "and gain, so a container booted with it reads that monitor differently "
                    "from one booted without it.",
                    "errors": {
                        "channels": {
                            SEEDED_READOUT_BPM: {
                                "offset": SEEDED_READOUT_OFFSET,
                                "gain": SEEDED_READOUT_GAIN,
                            }
                        }
                    },
                }
            ),
            encoding="utf-8",
        )
        monitors = _monitor_addresses(facility)
        (facility / "simulation" / "scenarios" / f"{STILL_MONITORS_SCENARIO_NAME}.yaml").write_text(
            yaml.safe_dump(
                {
                    "description": "e2e-only synthetic scenario: every monitor reading serves "
                    "without its declared noise and drift, so a reading is the solved orbit.",
                    "still": monitors,
                }
            ),
            encoding="utf-8",
        )
        with (facility / "records" / "channels.yaml").open("a", encoding="utf-8") as records:
            records.write(
                yaml.safe_dump(
                    [
                        {
                            "id": STRING_CHANNEL,
                            "value_type": "string",
                            "description": "e2e-only synthetic string channel",
                        }
                    ]
                )
            )
        with (facility / "simulation" / "behaviours.yaml").open("a", encoding="utf-8") as seeds:
            seeds.write(yaml.safe_dump({STRING_CHANNEL: {"start": STRING_NOMINAL}}))
        _, view = _render_view(facility, root)
    served_lane = lane_selection(view)
    assert served_lane == LANE, (
        f"the served view selects {served_lane}, the preset's own view {LANE}"
    )
    moving = {
        address
        for address in monitors
        if view.motion_envelope(address, active=SUITE_SCENARIOS) != 0.0
    }
    assert not moving, f"the suite set leaves these monitors moving: {sorted(moving)}"
    assert any(view.motion_envelope(address, active=()) != 0.0 for address in monitors), (
        "no monitor moves under nominal alone: the staged baseline stills the monitors"
    )
    return root


def _monitor_addresses(facility: Path) -> list[str]:
    """The monitor readings the facility's models wire, sorted.

    A monitor reading is an address whose wiring record in ``simulation/models.yaml``
    the model's engine describes as a ``monitor``, or as an ``output`` of one
    plane (a tune or a chromaticity). The source states no direction, so each
    record is described as a reading; a setting record then describes as its
    readback and is not one.
    """
    from importlib import metadata

    from osprey_connectors.simulation.engines import ENGINE_GROUP
    from osprey_facility import TEXTURE

    models = (
        yaml.safe_load((facility / "simulation" / "models.yaml").read_text(encoding="utf-8")) or []
    )
    monitors: set[str] = set()
    for model in models:
        if model.get("engine") == TEXTURE or not model.get("wiring"):
            continue
        describe = metadata.entry_points(group=ENGINE_GROUP)[str(model["engine"])].load()
        for record in wired_channels(model["wiring"]):
            described = describe.describe(channel_record({**record, "direction": "read"}))
            if described["engine_role"] == "monitor" or (
                described["engine_role"] == "output" and described["plane"] is not None
            ):
                monitors.add(str(record["address"]))
    return sorted(monitors)


def data_root_run_args(data_root: Path) -> tuple[str, ...]:
    """The ``docker run`` arguments that mount *data_root* as the container's ``/data``.

    The entrypoint serves ``/data/simulator/``, its default data root, so the
    mount is all a container needs to find the view.
    """
    return ("-v", f"{data_root}:/data:ro")


def demo_data_run_args() -> tuple[str, ...]:
    """The ``docker run`` arguments that serve this process's demo data root in the suite set.

    :func:`data_root_run_args` for the rendered demo data root, plus the
    scenario state mount of :func:`demo_state_dir`, so a container booted with
    these starts in :data:`SUITE_SCENARIOS`. A container that wants the
    declared motion mounts the data root alone and serves ``nominal``.
    """
    return (
        *data_root_run_args(demo_data_dir()),
        "-v",
        f"{demo_state_dir()}:/state/simulation:ro",
        "-e",
        "VA_STATE_DIR=/state/simulation",
    )


_DEMO_DATA_DIR: Path | None = None
_DEMO_STATE_DIR: Path | None = None


def demo_data_dir() -> Path:
    """The rendered demo data root, one per pytest process.

    A plain function rather than a fixture because most of this suite's
    containers are booted from context-manager helpers, not from fixtures, and
    every one of them wants the same directory. Rendered on first use and
    removed at process exit, so a run that skips the whole directory renders
    nothing.
    """
    global _DEMO_DATA_DIR
    if _DEMO_DATA_DIR is None:
        root = Path(tempfile.mkdtemp(prefix="osprey-va-demo-data-"))
        atexit.register(shutil.rmtree, root, ignore_errors=True)
        _DEMO_DATA_DIR = stage_demo_data_dir(root)
    return _DEMO_DATA_DIR


def demo_state_dir() -> Path:
    """The scenario state of the demo data root's containers, one per pytest process.

    Its ``active_scenarios`` names :data:`SUITE_SCENARIOS`, written by the
    state writer ``osprey sim apply`` uses against the scenarios the rendered
    view lists, so the set is validated as an apply validates it. Readable by
    the container's user, which is not this process's.
    """
    from osprey_connectors.simulation.state import (
        ACTIVE_SCENARIOS_FILENAME,
        scenario_targets,
        write_active_state,
    )

    global _DEMO_STATE_DIR
    if _DEMO_STATE_DIR is None:
        view = SimulatorView.open(demo_data_dir() / VIEW_RELPATH.name)
        state_dir = Path(tempfile.mkdtemp(prefix="osprey-va-demo-state-"))
        atexit.register(shutil.rmtree, state_dir, ignore_errors=True)
        active = write_active_state(
            state_dir / ACTIVE_SCENARIOS_FILENAME,
            {str(scenario["name"]): scenario_targets(scenario) for scenario in view.scenarios()},
            SUITE_SCENARIOS,
        )
        assert STILL_MONITORS_SCENARIO_NAME in active, active
        state_dir.chmod(0o755)
        _DEMO_STATE_DIR = state_dir
    return _DEMO_STATE_DIR


# ---------------------------------------------------------------------------
# The suite's scenario world: the addresses this suite's own scenarios and
# operating points author, each named once here and vouched against the preset's
# view by tests/va/test_suite_world.py.
# ---------------------------------------------------------------------------

# Synthetic scenario this suite adds to the rendered preset view, so
# test_scenario_reload.py has a scenario with a real ``overrides`` entry to
# apply (the shipped nominal/rf-thermal/vacuum-burst scenarios only carry
# archiver history events, not live-telemetry overrides -- see that test's
# module docstring for why).
BURST_SCENARIO_NAME = "va-e2e-burst"
BURST_CHANNEL = "SR:VAC:GAUGE:SR07:PRESSURE:RB"
#: An unambiguous jump: above the gauge's seeded nominal by far more than its
#: seeded noise.
BURST_VALUE = 3.0e-6

#: Synthetic scenario under which the physics model's closed-orbit solve
#: fails: the quadrupole at twice its demo current has no stable orbit.
UNSTABLE_SCENARIO_NAME = "va-e2e-unstable"
UNSTABLE_QUADRUPOLE = "SR:MAG:QF:01:CURRENT:SP"
_unstable_binding = PRESET_VIEW.binding(UNSTABLE_QUADRUPOLE)
assert _unstable_binding is not None, f"no simulated model wires {UNSTABLE_QUADRUPOLE}"
UNSTABLE_CURRENT = 2 * float(_unstable_binding.record["default"])

#: Synthetic scenario that excites one vertical corrector, so the vertical
#: closed orbit at :data:`KICK_MONITOR` is nonzero: at rest the demo's closed
#: orbit is exactly zero at every monitor.
KICK_SCENARIO_NAME = "va-e2e-kick"
KICK_CORRECTOR = "SR:MAG:VCM:05:CURRENT:SP"
KICK_CURRENT = 1.0
KICK_MONITOR = "SR:DIAG:BPM:17:POSITION:Y"

#: Synthetic scenario that gives one monitor a readout offset and gain, so a
#: container booted with it active reads that monitor as
#: ``(x - SEEDED_READOUT_OFFSET) * SEEDED_READOUT_GAIN`` of the position ``x`` a
#: container booted without it reads.
SEEDED_READOUT_SCENARIO_NAME = "va-e2e-seeded-readout"
SEEDED_READOUT_BPM = "SR:DIAG:BPM:11:POSITION:X"
SEEDED_READOUT_OFFSET = 50e-6
SEEDED_READOUT_GAIN = 1.05

#: A texture setpoint whose write echoes into its readback: no model wires
#: either, so a value written there is the value read back.
TEXTURE_ECHO_SETPOINT = "SR:VAC:ION-PUMP:02:VOLTAGE:SP"
TEXTURE_ECHO_READBACK = "SR:VAC:ION-PUMP:02:VOLTAGE:RB"
_echo_seed = PRESET_VIEW.behaviour(TEXTURE_ECHO_SETPOINT)
assert _echo_seed is not None, f"{TEXTURE_ECHO_SETPOINT} carries no seed"
#: The value a planted journal writes to the echo setpoint: four fifths of its
#: seed, away from its start value.
TEXTURE_PLANTED_VALUE = 0.8 * float(_echo_seed["start"])

#: The operating point the substrate comparison is taken at: a horizontal and
#: a vertical corrector of the lane model no lane drives, so the closed orbit
#: is nonzero at every monitor, and a texture setpoint whose write echoes into
#: its readback.
OPERATING_POINT: dict[str, float] = {
    "SR:MAG:HCM:11:CURRENT:SP": 1.5,
    "SR:MAG:VCM:11:CURRENT:SP": -0.75,
    "SR:RF:CAVITY:01:VOLTAGE:SP": 2.6,
}

#: The lane model's chromaticity outputs.
CHROMATICITY = frozenset({"SR:DIAG:CHROM:X", "SR:DIAG:CHROM:Y"})

#: Synthetic scenario that serves every monitor reading without its declared
#: noise and drift, so a monitor reading is the solved orbit.
STILL_MONITORS_SCENARIO_NAME = "va-e2e-still-monitors"

#: The set every container of this suite starts in, and every set it applies keeps.
SUITE_SCENARIOS: tuple[str, ...] = (STILL_MONITORS_SCENARIO_NAME,)

#: Synthetic string channel, owned by the texture, and the text it is seeded with.
STRING_CHANNEL = "SR:DIAG:E2E:TEXT"
STRING_NOMINAL = "synthetic e2e text"

# CA gateway config: read_only and write_access both point at the container's
# single published port (matches the preset's config.yml.j2 virtual_accelerator
# block), so gateway selection is inert here -- writes are gated purely by the
# base-class write verdict tested by test_approval_smoke.py.
VA_GATEWAY_CONFIG: dict[str, Any] = {
    "timeout_s": 5.0,
    "gateways": {
        "read_only": {"address": "localhost", "port": CA_PORT, "use_name_server": True},
        "write_access": {"address": "localhost", "port": CA_PORT, "use_name_server": True},
    },
}
CONNECTOR_CONFIG: dict[str, Any] = {
    "type": "virtual_accelerator",
    "connector": {"virtual_accelerator": VA_GATEWAY_CONFIG},
}


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:  # noqa: ARG001 - pytest resolves a hook's arguments by name
    """Skip every test under this directory unless the e2e flag is set.

    Applied at collection time (not via a per-file ``pytestmark``) so the
    guard can never be accidentally dropped by a new test module -- the
    directory must always collect cleanly and skip cleanly with the flag
    unset.
    """
    if E2E_ENABLED:
        return
    skip = pytest.mark.skip(reason=f"set {ENV_FLAG}=1 to run VA live-container e2e tests")
    # The hook sees every item in the session, not just this directory's, so
    # it compares paths as pytest hands them over rather than resolving each
    # one (a filesystem walk per item, tens of thousands of them). Both
    # spellings of this directory are accepted so a symlinked checkout still
    # matches whichever one pytest collected through.
    here = Path(__file__).parent
    these_dirs = tuple(f"{directory}{os.sep}" for directory in {here, here.resolve()})
    for item in items:
        if str(item.path).startswith(these_dirs):
            item.add_marker(skip)


@contextmanager
def patched_config(**overrides: Any) -> Iterator[None]:
    """Patch ``osprey_connectors.config.get_config_value`` for the duration of the block.

    Every connector config lookup in this suite goes through this instead of
    relying on an ambient ``config.yml`` -- explicit and immune to whatever
    CONFIG_FILE/cwd state another test in the same pytest process left behind
    (see ``tests/connectors/test_simulation_integration.py`` for the same
    pattern). Must stay active for the entire connect()+read/write sequence:
    the write verdict is re-evaluated by the base-class guard on every single
    write call, not cached at connect time.
    """

    def _get_config_value(key: str, default: Any = None) -> Any:
        # Answer a SECTION read the way the real loader does: a nested mapping
        # assembled from every override under that prefix. The per-type write
        # posture reads ``control_system`` whole and indexes the connector
        # block by name (a custom type is a dotted module path, so the leaf
        # cannot be looked up by dotted path), and a flat map that only
        # answered exact keys would leave that read empty and writes unarmed.
        if key in overrides:
            return overrides[key]
        prefix = key + "."
        section: dict[str, Any] = {}
        for dotted, value in overrides.items():
            if not dotted.startswith(prefix):
                continue
            node = section
            *parents, leaf = dotted[len(prefix) :].split(".")
            for part in parents:
                node = node.setdefault(part, {})
            node[leaf] = value
        return section or default

    with patch("osprey_connectors.config.get_config_value", side_effect=_get_config_value):
        yield


# Connectors handed out by connect_va(), pending deterministic teardown. aioca
# keeps a subscription alive on the process's one CA loop until it is closed,
# whatever becomes of the connector that opened it, so a test that left its
# connector to the garbage collector would leave its monitors firing into every
# later test. Each one is disconnected, closing its subscriptions, after its
# test.
_LIVE_CONNECTORS: list[Any] = []


async def connect_va(**config_overrides: Any):
    """Create + connect a VirtualAcceleratorConnector via the real ConnectorFactory.

    Must be called from inside a ``with patched_config(...):`` block that
    stays open for as long as the returned connector is used to write.

    The connector is registered for automatic disconnect after the test (see
    ``_disconnect_va_connectors``); callers need no try/finally of their own.
    """
    from osprey_connectors.factory import ConnectorFactory, register_builtin_connectors
    from osprey_connectors.types import TARGET_VA

    register_builtin_connectors()
    # Stamped with the machine it writes to, as a controls server's factory call
    # stamps it: the write verdict is per target, and an unstamped connector
    # names no machine and is refused before its tier is read.
    connector = await ConnectorFactory.create_control_system_connector(
        CONNECTOR_CONFIG, control_target=TARGET_VA
    )
    _LIVE_CONNECTORS.append(connector)
    return connector


@pytest.fixture
def va_switch_on(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path | None:
    """The login's switch on for the simulator, in a record of this test's own.

    A write needs the login tier (``control_system.writes: allowed``, served by
    :func:`patched_config`) AND the session's switch on for its machine. This is
    the second half, written through the person's gesture into a record under
    *tmp_path*, with the acting identity pinned and every variable that would
    change the verdict cleared. A test that serves ``writes: never`` still
    refuses — the tier is read first.
    """
    from osprey_connectors.types import TARGET_VA
    from osprey_connectors_tests._write_fakes import arm_switch

    return arm_switch(monkeypatch, tmp_path / "armed-data", TARGET_VA, stamp=False)


@pytest.fixture(autouse=True)
async def _disconnect_va_connectors() -> Any:
    """Disconnect every connector a test created, then collect finalizers.

    Runs in the test's own event loop while the CA context is healthy, so PV
    subscriptions are cleared on the supported path; the explicit
    ``gc.collect()`` then runs any remaining ``PV.__del__`` on
    already-disconnected PVs (a no-op for subscriptions) at a controlled
    moment instead of mid-test.
    """
    yield
    while _LIVE_CONNECTORS:
        connector = _LIVE_CONNECTORS.pop()
        # best-effort: teardown must never mask a test result
        with suppress(Exception):
            await connector.disconnect()
    gc.collect()


@dataclass
class VaProject:
    """A scratch deployment repo: a ``profile.yml`` root, a render under
    ``build/`` holding its ``config.yml`` and the simulator view under
    ``build/data/simulator/`` (``data_dir`` is that render's data root), and the
    mutable state dir under ``var/agent_data/`` -- the three zones ``osprey sim
    apply`` resolves, and nothing more. Its active set starts as
    :data:`SUITE_SCENARIOS` and every set :meth:`sim_apply` writes keeps it."""

    project_dir: Path
    data_dir: Path
    state_dir: Path

    def sim_apply(self, *scenario_names: str, timeout: float = 30.0) -> subprocess.CompletedProcess:
        """``osprey sim apply`` the scenarios, with :data:`SUITE_SCENARIOS` kept in the set.

        Every set this suite applies keeps the suite scenarios, so a test names
        only the scenarios it is about, and ``nominal`` means the suite's
        baseline.
        """
        return subprocess.run(
            [
                str(find_osprey_console_script()),
                "sim",
                "apply",
                *SUITE_SCENARIOS,
                *scenario_names,
                "--no-seed",
            ],
            cwd=self.project_dir,
            capture_output=True,
            text=True,
            timeout=timeout,
        )

    def sim_reset(self, timeout: float = 30.0) -> subprocess.CompletedProcess:
        """``osprey sim reset`` the repo's simulator, keeping its active set."""
        return subprocess.run(
            [str(find_osprey_console_script()), "sim", "reset"],
            cwd=self.project_dir,
            capture_output=True,
            text=True,
            timeout=timeout,
        )


def stage_va_project(root: Path) -> VaProject:
    """Materialize, under *root*, the deployment repo this suite's container serves.

    The exemplar repo supplies the root ``profile.yml`` that ``osprey sim
    apply`` discovers by walking up from its working directory, and the state
    zone it writes ``active_scenarios`` into; a stubbed render supplies the
    ``build/config.yml`` every repo-scoped verb reads, and the preset's
    simulator view is laid beside it, so ``osprey sim apply`` and the
    container read the same view. The view is a copy of this process's
    :func:`demo_data_dir`: ``stage_demo_data_dir`` renders the same bytes
    under any root, so one render serves both. The render's
    config names :data:`SUITE_SCENARIOS` in ``simulation.default_scenarios``,
    and the repo starts in that set the way a deploy's first start activates
    it.

    A plain function rather than the fixture body so a caller can stage the
    repo and drive ``osprey sim apply`` at it without a pytest session.
    """
    from osprey.simulation.apply import activate_default_scenarios
    from osprey_connectors.workspace import resolve_simulation_state_dir
    from tests.cli._lifecycle_build import stub_build
    from tests.fixtures.lifecycle_repo import build_exemplar_repo

    project_dir = build_exemplar_repo(root / "va-e2e")

    config = {
        "control_system": {
            "type": "virtual_accelerator",
            "writes": "allowed",
        },
        "simulation": {"default_scenarios": list(SUITE_SCENARIOS)},
    }
    build = stub_build(project_dir, config=yaml.safe_dump(config))
    data_dir = build / "data"
    # The copy takes the mode of demo_data_dir()'s mkdtemp root (0o700); a render
    # here makes this directory as a plain mkdir does, so it keeps that mode.
    data_dir.mkdir()
    mode = data_dir.stat().st_mode & 0o7777
    shutil.copytree(demo_data_dir(), data_dir, dirs_exist_ok=True)
    data_dir.chmod(mode)

    active = activate_default_scenarios(config, project_dir)
    assert STILL_MONITORS_SCENARIO_NAME in active, active
    state_dir = resolve_simulation_state_dir(config, project_dir)

    return VaProject(project_dir=project_dir, data_dir=data_dir, state_dir=state_dir)


@pytest.fixture(scope="session")
def va_project(tmp_path_factory: pytest.TempPathFactory) -> VaProject:
    """The scratch deployment repo this session's container serves."""
    return stage_va_project(tmp_path_factory.mktemp("va_e2e_project"))


def _docker_rm(name: str) -> None:
    subprocess.run(["docker", "rm", "-f", name], capture_output=True, timeout=30)


#: How many ports a boot tries before giving up on publishing one.
PUBLISH_ATTEMPTS = 5


def run_on_free_port(
    container_for: Callable[[int], tuple[str, list[str]]],
) -> tuple[int, str]:
    """``docker run`` a container published on a reserved port, retrying a lost race.

    The reservation is held until ``docker run`` returns, so no other test
    process is handed the port in between; a process that binds explicit ports
    without reserving them can still take it first. Docker then refuses the
    publish with "address already in use", and the answer is another port
    rather than a failed boot.

    Args:
        container_for: Given a port, the container's name and the arguments
            after ``docker``.

    Returns:
        The port the container is published on, and its name.
    """
    for _ in range(PUBLISH_ATTEMPTS):
        with reserved_port() as port:
            name, arguments = container_for(port)
            # Stale-cleanup only, of a container an earlier run left under this name.
            _docker_rm(name)
            started = subprocess.run(
                ["docker", *arguments], capture_output=True, text=True, timeout=120
            )
        if started.returncode == 0:
            return port, name
        # A refused publish still leaves the created container behind.
        _docker_rm(name)
        if "address already in use" not in started.stderr:
            raise RuntimeError(f"docker run failed: {started.stdout}\n{started.stderr}")
    raise RuntimeError(f"no free port could be published in {PUBLISH_ATTEMPTS} attempts")


def _listening_ports(proc_net: str, *, tcp: bool) -> list[int]:
    """Local ports in a ``/proc/net/{tcp,tcp6,udp,udp6}`` dump; TCP in LISTEN only."""
    ports: set[int] = set()
    for line in proc_net.splitlines():
        fields = line.split()
        if len(fields) < 4 or ":" not in fields[1] or fields[0] == "sl":
            continue
        if tcp and fields[3] != "0A":
            continue
        ports.add(int(fields[1].rsplit(":", 1)[1], 16))
    return sorted(ports)


def boot_report(container: str, host_port: int) -> str:
    """What the host and the container say about a port a client could not reach.

    For a boot that logged it was serving yet never answered: which ports the
    container publishes, which its server listens on inside, whether a plain
    TCP connect to the published port lands, and who holds that port on the
    host.
    """

    def run(*command: str) -> str:
        try:
            done = subprocess.run(command, capture_output=True, text=True, timeout=30)
        except (OSError, subprocess.TimeoutExpired) as exc:
            return f"<{type(exc).__name__}: {exc}>"
        return (done.stdout + done.stderr).strip() or "<nothing>"

    lines = [f"docker port: {run('docker', 'port', container)}"]
    for family, tcp in (("tcp", True), ("tcp6", True), ("udp", False), ("udp6", False)):
        dump = run("docker", "exec", container, "cat", f"/proc/net/{family}")
        lines.append(f"container {family} ports: {_listening_ports(dump, tcp=tcp)}")
    try:
        with socket.create_connection(("127.0.0.1", host_port), timeout=5):
            lines.append(f"host TCP connect to 127.0.0.1:{host_port}: accepted")
    except OSError as exc:
        lines.append(f"host TCP connect to 127.0.0.1:{host_port}: {exc!r}")
    if shutil.which("ss"):
        lines.append(f"host holders of {host_port}: {run('ss', '-Htanp', f'sport = :{host_port}')}")
    return "\n".join(lines)


def _readiness_pv_served() -> bool:
    """Probe container readiness in a SUBPROCESS.

    Channel Access reads ``EPICS_CA_*`` once, when a process's context is
    created, and the probe points it at the container's published port. A
    probe made in this process would pin its context to that port, and the
    next connector to point elsewhere would drop that context and every
    channel and monitor on it (``ca_loop.CaLoop.point_at``) -- so the
    readiness check never touches Channel Access in-process: it runs
    out-of-process, exactly as the probe's caget check does. Returns True once the readiness PV is served.

    The probe leaves through ``os._exit`` rather than returning. aioca's exit
    hook destroys the CA context, and that destroy blocks for as long as a
    name-server circuit is still retrying a port nothing serves yet -- the very
    case a readiness probe polls through, and one seen to outlast this probe's
    timeout. The word is written and flushed before the exit.
    """
    return ca_served(CA_PORT, timeout=10)


def docker(*args: str, timeout: float = 180.0) -> subprocess.CompletedProcess[str]:
    """``docker *args``, its output captured as text."""
    return subprocess.run(["docker", *args], capture_output=True, text=True, timeout=timeout)


def require_image() -> None:
    """Fail loudly unless the image is present."""
    inspected = docker("image", "inspect", IMAGE, "--format", "{{.Id}}", timeout=60)
    if inspected.returncode != 0:
        pytest.fail(f"image {IMAGE!r} is not present. {IMAGE_REMEDY}")


def require_image_serving_any_port() -> None:
    """Fail loudly unless the image can serve on a port other than 5064.

    A precondition, not a nicety: the Channel Access *server* library reads
    ``EPICS_CAS_SERVER_PORT`` and does not fall back to the client-side
    variable, so an image whose entry point does not derive one from the other
    keeps binding its build-time default while telling this suite's clients some
    other port. The symptom would be an unexplained boot timeout; this turns it
    into a sentence naming the fix.
    """
    inspected = docker(
        "image", "inspect", IMAGE, "--format", "{{.Architecture}}|{{.Config.Cmd}}", timeout=60
    )
    if inspected.returncode != 0:
        pytest.fail(f"image {IMAGE!r} is not present. {IMAGE_REMEDY}")
    architecture, _, command = inspected.stdout.strip().partition("|")
    if "EPICS_CAS_SERVER_PORT" not in command:
        pytest.fail(
            f"image {IMAGE!r} ({architecture}) does not derive EPICS_CAS_SERVER_PORT from "
            f"EPICS_CA_SERVER_PORT, so it cannot serve on any port but its baked default. "
            f"{IMAGE_REMEDY} Its entry point is: {command}"
        )


def ca_client_environment(port: int) -> dict[str, str]:
    """This process's environment, with a Channel Access client pointed at *port* alone."""
    environment = {
        **os.environ,
        "EPICS_CA_NAME_SERVERS": f"localhost:{port}",
        "EPICS_CA_AUTO_ADDR_LIST": "NO",
    }
    for stale in ("EPICS_CA_ADDR_LIST", "EPICS_CA_SERVER_PORT", "EPICS_CAS_SERVER_PORT"):
        environment.pop(stale, None)
    return environment


def ca_served(port: int, *, timeout: float = 15.0) -> bool:
    """Whether a virtual accelerator serves :data:`READINESS_ADDRESS` on *port*.

    Asked in a subprocess that leaves through ``os._exit``, for the reasons
    :func:`_readiness_pv_served` gives.
    """
    code = (
        "import asyncio, os, sys, aioca\n"
        f"v = asyncio.run(aioca.caget({READINESS_ADDRESS!r}, timeout=2.0, throw=False))\n"
        "sys.stdout.write('SERVED' if v.ok else 'NONE')\n"
        "sys.stdout.flush()\n"
        "os._exit(0)\n"
    )
    try:
        probe = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            timeout=timeout,
            env=ca_client_environment(port),
        )
    except subprocess.TimeoutExpired:
        return False
    return probe.stdout.strip() == "SERVED"


def first_pass_published(name: str) -> bool:
    """Whether container *name* has printed its ready line.

    The Channel Access server answers from the moment the runner is built,
    with every channel at its type's default; the entrypoint prints the ready
    line only once the first publishing pass has posted the values the
    composite computed. A read that follows only an answered probe can
    therefore land before that pass and see a default the pass then replaces.
    """
    return READY_MARKER in docker("logs", name, timeout=60).stdout


@contextmanager
def serving_container(
    name: str,
    port: int,
    *run_args: str,
    boot_timeout: float,
    served: Callable[[int], bool] = ca_served,
) -> Iterator[None]:
    """Run the image as *name* on *port*; wait until it is ready and *served* says it answers.

    Ready is :func:`first_pass_published`: no caller reads a channel before the
    first publishing pass has posted it.
    The published port and the server's own port are the same number, since a
    Channel Access search reply carries the server's own port and a remap would
    hand every client an address nothing answers on. *run_args* are the
    ``docker run`` arguments beyond those. The container is force-removed by
    name on the way in, as stale-cleanup, and on the way out.
    """
    docker("rm", "-f", name, timeout=60)
    started = docker(
        "run",
        "-d",
        "--name",
        name,
        "-e",
        f"EPICS_CA_SERVER_PORT={port}",
        "-p",
        f"127.0.0.1:{port}:{port}/tcp",
        *run_args,
        IMAGE,
    )
    if started.returncode != 0:
        raise RuntimeError(f"docker run failed: {started.stdout}\n{started.stderr}")
    try:
        deadline = time.monotonic() + boot_timeout
        while time.monotonic() < deadline:
            if first_pass_published(name) and served(port):
                break
            time.sleep(1.0)
        else:
            logs = docker("logs", "--tail", "40", name, timeout=60)
            raise RuntimeError(
                f"{name} never printed its ready line and served {READINESS_ADDRESS} "
                f"within {boot_timeout}s.\n"
                f"{logs.stdout}\n{logs.stderr}"
            )
        yield
    finally:
        docker("rm", "-f", name, timeout=60)


@contextmanager
def boot_va_container(project: VaProject) -> Iterator[VaProject]:
    """Boot a VA container serving *project* and wait until it serves PVs.

    Exact container name ``CONTAINER_NAME`` -- ``osprey-va-e2e-<pid>``
    (containment rule); created, logged and torn down by that same name
    regardless of how the block exits, and by no other. On the way in, this
    process's Channel Access environment is pointed at the container's
    published port, and on the way out it is put back.

    A plain context manager rather than the fixture body so a caller can boot
    the container without a pytest session.
    """
    # Stale-cleanup only: with the pid suffix this can name nothing but a
    # container left behind by an earlier process that has since exited and
    # whose pid was reused. It can no longer reach a concurrent peer's.
    _docker_rm(CONTAINER_NAME)

    result = subprocess.run(
        [
            "docker",
            "run",
            "-d",
            "--name",
            CONTAINER_NAME,
            "-p",
            f"127.0.0.1:{CA_PORT}:{CONTAINER_CA_PORT}/tcp",
            *data_root_run_args(project.data_dir),
            # Scenario state is a SEPARATE mount: the host writes it at run
            # time (`osprey sim apply`) while data/ is build-owned.
            "-v",
            f"{project.state_dir}:/state/simulation:ro",
            "-e",
            "VA_STATE_DIR=/state/simulation",
            # The instance, named. Without it the IOC refuses to boot.
            *DEMO_NAMESPACE_RUN_ARGS,
            IMAGE,
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    if result.returncode != 0:
        raise RuntimeError(f"docker run failed: {result.stdout}\n{result.stderr}")

    with patch.dict(
        os.environ,
        {"EPICS_CA_NAME_SERVERS": f"localhost:{CA_PORT}", "EPICS_CA_AUTO_ADDR_LIST": "NO"},
    ):
        os.environ.pop("EPICS_CA_ADDR_LIST", None)
        os.environ.pop("EPICS_CA_SERVER_PORT", None)

        deadline = time.monotonic() + CONTAINER_BOOT_TIMEOUT_S
        served = False
        while time.monotonic() < deadline:
            if first_pass_published(CONTAINER_NAME) and _readiness_pv_served():
                served = True
                break
            time.sleep(0.5)

        if not served:
            logs = subprocess.run(
                ["docker", "logs", CONTAINER_NAME], capture_output=True, text=True, timeout=10
            )
            _docker_rm(CONTAINER_NAME)
            raise RuntimeError(
                f"VA container never came up (no ready line and value for {READINESS_ADDRESS} after "
                f"{CONTAINER_BOOT_TIMEOUT_S}s). Container logs:\n{logs.stdout}\n{logs.stderr}"
            )

        try:
            yield project
        finally:
            _docker_rm(CONTAINER_NAME)


@pytest.fixture(scope="session")
def va_container(va_project: VaProject) -> Iterator[VaProject]:
    """The session-shared VA container, booted by :func:`boot_va_container`."""
    with boot_va_container(va_project) as project:
        yield project


#: Fast enough that a switch tool's wait is never the reconciler's clock.
RECONCILE_INTERVAL_S = 0.05


@pytest.fixture
async def reconciling():
    """``await reconciling()`` runs this server's reconcile loop, as its lifespan does.

    ``control_target_set`` writes the control-context record and then waits for
    THIS server's connector host to reach the generation it minted; the loop is
    what moves it. Started on the call rather than on the fixture, because a
    pass that ran before the server context was installed would claim the
    record at the deployment baseline rather than at the target the suite
    started its manager on.
    """
    from osprey.mcp_server.control_system.session_control import SessionControlReconciler

    started: list[Any] = []

    async def start() -> Any:
        loop = SessionControlReconciler(interval_s=RECONCILE_INTERVAL_S)
        await loop.start()
        started.append(loop)
        return loop

    yield start
    for loop in started:
        await loop.stop()


# ---------------------------------------------------------------------------
# The corrector a lane drives
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Corrector:
    """One corrector of the served view: the address a lane writes and the one it reads back.

    Attributes:
        setpoint_address: The address a lane writes a demand to.
        readback_address: The address the same magnet reads its own field back on.
        readback_band: The band two reads of a quiet readback keep within:
            twice the motion the served tree declares for it under the suite's
            scenarios, plus a float floor
            (:func:`tests.facility.served_tree.unmoved_band` with
            :data:`SUITE_SCENARIOS`).
    """

    setpoint_address: str
    readback_address: str
    readback_band: float


def corrector_at_slot(slot: int) -> Corrector:
    """The ``slot``-th corrector of the view this suite's containers serve.

    A lane names the corrector it drives by SLOT rather than by address: which
    channels kick the beam is the served view's wiring to answer, and where
    each of them reads its own field back is its channel's ``pair``, rather
    than a device name written into a test. Wiring order is the facility
    file's record order, so one slot names one magnet on every run against a
    given tree.

    The slots are the correctors of the lane model
    (``_facility_select.lane_model``), the model whose corrector a limits
    record bounds. A lane then drives correctors that model holds at the
    lane's demands, and slot 0 is that bounded corrector when it is the
    model's first in wiring order.

    A slot is owned by one lane for the life of the session container -- two
    lanes driving one corrector would read each other's writes -- so each lane
    takes a slot of its own.

    Called from a lane's fixture rather than at import: a served view that is
    absent, unreadable or unusable then fails the lanes that drive a
    corrector, instead of failing collection for every lane in this directory.

    Raises:
        AssertionError: If no corrector of the view has a limits record at
            both ends, if its model wires fewer correctors than ``slot``
            requires, or if the corrector at ``slot`` is served with no
            readback of its own.
    """
    from tests.e2e._facility_select import lane_model
    from tests.facility.served_tree import unmoved_band

    view = SimulatorView.open(demo_data_dir() / VIEW_RELPATH.name)
    model = lane_model(view)
    kicks = [
        binding.address
        for binding in view.bindings(engine_role="setpoint", model=model)
        if binding.plane is not None
    ]
    assert len(kicks) > slot, (
        f"model {model} of the served view wires {len(kicks)} correctors, "
        f"too few for a lane's slot {slot}"
    )
    setpoint = kicks[slot]
    readback = view.channel(setpoint).pair
    assert readback is not None and readback != setpoint, (
        f"{setpoint} is served with no readback of its own, so a "
        f"lane cannot tell a magnet's reading from the demand written to it"
    )
    return Corrector(
        setpoint_address=setpoint,
        readback_address=str(readback),
        readback_band=unmoved_band(view, str(readback), SUITE_SCENARIOS),
    )
