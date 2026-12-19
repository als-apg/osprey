#!/usr/bin/env python3
"""The osprey-connectors V1 freeze: the public API stays as the V1 contract release states it.

From ``V1_CONTRACT_TAG`` until the maintainer lifts the freeze, the public API of
``osprey_connectors`` does not change (the contribute skill, "osprey-connectors V1
is frozen"). This guard reads the package's source twice with griffe, from the
tag's tree and from the working tree, without importing it, and fails on:

- a public object (a module, a name, a class member) the tag has and the tree
  does not, or the other way round;
- a breaking change griffe finds in what both have: an object of another kind,
  a parameter removed, moved, made required or given another default, a return
  type or a public attribute's value changed, a base class removed. It does not
  see a value changed inside a ``Literal`` annotation: such a change is recorded
  by hand in ``ACCEPTED_UNSEEN_CHANGES``.

The V2 API, ``osprey_connectors.v2``, is built beside V1 and is not part of
what is frozen: a name under it is no departure.

A public object is one griffe judges public: in ``__all__`` where a module has
one, otherwise not ``_``-prefixed; names re-exported from private modules count
under their public path.

A stated exception to the freeze is a change accepted into V1 after the tag.
Each one is listed exactly, with a one-line reason: a new public name in
``ACCEPTED_NAMES`` by its path, a removed one in ``ACCEPTED_REMOVALS``, and a
changed one in ``ACCEPTED_CHANGES`` by its path and the change in the guard's
own words. Anything else at the same path, and any other name, is a departure
like any other.

While the clone lacks the tag (not cut yet, or tags not fetched) the guard
stands down and says so.
"""

from __future__ import annotations

import argparse
import io
import logging
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

import griffe

REPO_ROOT = Path(__file__).resolve().parents[1]

#: The V1 contract release: its public API is the frozen V1 surface.
V1_CONTRACT_TAG = "osprey-connectors-v2026.12.2"

PACKAGE = "osprey_connectors"
SOURCE = "packages/osprey-connectors/src"
RULE = 'the contribute skill, "osprey-connectors V1 is frozen"'
#: The V2 API, built beside V1 in its own subpackage: not part of the frozen surface.
V2 = f"{PACKAGE}.v2"

#: Public names accepted into V1 after the tag: the stated exceptions to the freeze.
ACCEPTED_NAMES: frozenset[str] = frozenset(
    {
        # The view's behaviours file and its start value (were seeds.json and nominal).
        "osprey_connectors.simulation.view.BEHAVIOURS_FILE",
        "osprey_connectors.simulation.view.BEHAVIOURS_SCHEMA",
        # What a behaviours document still states under a retired name.
        "osprey_connectors.simulation.view.retired_behaviours_spelling",
        # The instant the stored archive's generated history ends (was seeded_at).
        "osprey_connectors.simulation.archive.FingerprintComparison.generated_until",
        # The target a deployment starts on is its default target (was baseline_target).
        "osprey_connectors.types.default_target",
        # The venue value "container" (was "served"), and the refusal naming the new spelling.
        "osprey_connectors.types.CONTAINER",
        "osprey_connectors.types.serving_value_error",
        # The one target kind every reader asks of the config.
        "osprey_connectors.types.target_kind",
        # The pass rules both simulator venues drive, in process and in a
        # container: what each pass reads and posts, and when each falls due
        # (one pass scheduler, additive).
        "osprey_connectors.simulation.passes",
        "osprey_connectors.simulation.passes.Due",
        "osprey_connectors.simulation.passes.PassRoster",
        "osprey_connectors.simulation.passes.PassScheduler",
        "osprey_connectors.simulation.passes.changed_outputs",
        "osprey_connectors.simulation.passes.forced_names",
        "osprey_connectors.simulation.passes.readback",
        "osprey_connectors.simulation.passes.timed_pass_names",
        "osprey_connectors.simulation.passes.untimed_outputs",
        "osprey_connectors.simulation.passes.Due.__init__",
        "osprey_connectors.simulation.passes.Due.fast",
        "osprey_connectors.simulation.passes.Due.periodic",
        "osprey_connectors.simulation.passes.Due.timed",
        "osprey_connectors.simulation.passes.PassRoster.__init__",
        "osprey_connectors.simulation.passes.PassRoster.counters",
        "osprey_connectors.simulation.passes.PassRoster.event",
        "osprey_connectors.simulation.passes.PassRoster.fast",
        "osprey_connectors.simulation.passes.PassRoster.of",
        "osprey_connectors.simulation.passes.PassRoster.periodic",
        "osprey_connectors.simulation.passes.PassRoster.readback",
        "osprey_connectors.simulation.passes.PassRoster.streams",
        "osprey_connectors.simulation.passes.PassRoster.timed",
        "osprey_connectors.simulation.passes.PassRoster.writes",
        "osprey_connectors.simulation.passes.PassScheduler.__init__",
        "osprey_connectors.simulation.passes.PassScheduler.due",
        "osprey_connectors.simulation.passes.PassScheduler.fast_tick_s",
        "osprey_connectors.simulation.passes.PassScheduler.periodic_ended",
        "osprey_connectors.simulation.passes.PassScheduler.periodic_running",
        "osprey_connectors.simulation.passes.PassScheduler.periodic_started",
        "osprey_connectors.simulation.passes.PassScheduler.tick_s",
        "osprey_connectors.simulation.passes.PassScheduler.timed",
        "osprey_connectors.simulation.passes.PassScheduler.timed_ran",
        "osprey_connectors.simulation.passes.PassScheduler.wake",
        # Alarm limits on simulated channels: a seed's limits and the alarm of a value (additive).
        "osprey_connectors.simulation.alarms",
        "osprey_connectors.simulation.alarms.LimitAlarm",
        "osprey_connectors.simulation.alarms.LimitAlarm.severity",
        "osprey_connectors.simulation.alarms.LimitAlarm.status",
        "osprey_connectors.simulation.alarms.limit_alarm",
        "osprey_connectors.simulation.composite.Composite.alarm_limits",
        "osprey_connectors.simulation.composite.Composite.limit_alarm",
        "osprey_connectors.simulation.records.AlarmLimitsRecord",
        "osprey_connectors.simulation.records.AlarmLimitsRecord.alarm",
        "osprey_connectors.simulation.records.AlarmLimitsRecord.warning",
        "osprey_connectors.simulation.texture.TextureModel.alarm_limits",
        # A waveform posted at a rate: what its seed states, the seed of the
        # channel that counts its posts, and the count the composite answers.
        "osprey_connectors.simulation.composite.Composite.stream_posts",
        "osprey_connectors.simulation.records.StreamRecord",
        "osprey_connectors.simulation.records.StreamRecord.enable",
        "osprey_connectors.simulation.records.StreamRecord.rate_hz",
        # The element type of a waveform channel, as the view states it.
        "osprey_connectors.simulation.records.ChannelRecord.element_type",
        "osprey_connectors.simulation.view.Channel.element_type",
        # The view directory holding the array files behaviours name.
        "osprey_connectors.simulation.view.ARRAYS_DIR",
        "osprey_connectors.simulation.view.SimulatorView.start_array_file",
        # The archive's size rule for waveforms: the two knobs, what the rule
        # answers for a channel, and how a reduced trace states its reduction.
        "osprey_connectors.simulation.archive.REDUCTION_FIELD",
        "osprey_connectors.simulation.archive.SeedKnobs.stored_waveform",
        "osprey_connectors.simulation.archive.SeedKnobs.waveform_max_elements",
        "osprey_connectors.simulation.archive.SeedKnobs.waveform_note",
        "osprey_connectors.simulation.archive.SeedKnobs.waveform_oversize",
        "osprey_connectors.simulation.archive.StoredWaveform",
        "osprey_connectors.simulation.archive.StoredWaveform.__init__",
        "osprey_connectors.simulation.archive.StoredWaveform.factors",
        "osprey_connectors.simulation.archive.StoredWaveform.metadata",
        "osprey_connectors.simulation.archive.StoredWaveform.reduce",
        "osprey_connectors.simulation.archive.StoredWaveform.reduced",
        "osprey_connectors.simulation.archive.StoredWaveform.shape",
        "osprey_connectors.simulation.archive.StoredWaveform.stored_shape",
        # The cadence of archived waveforms: the cadence in force and what
        # the archive of a set of waveforms costs at it.
        "osprey_connectors.simulation.archive.SeedKnobs.waveform_cost_notes",
        "osprey_connectors.simulation.archive.SeedKnobs.waveform_grid_s",
        # The reduced waveforms: the most elements one is stored with and its
        # cadence (the knob that took the place of ``waveform_cadence_sec``,
        # which slowed every waveform and was never in a release), the knob
        # that stores an image by its dimensions, and which stored waveform
        # is on the reduced grid, asked by the seed and the recorder alike.
        "osprey_connectors.simulation.archive.SeedKnobs.waveform_reduced_elements",
        "osprey_connectors.simulation.archive.SeedKnobs.waveform_reduced_cadence_sec",
        "osprey_connectors.simulation.archive.SeedKnobs.waveform_reduce_images",
        "osprey_connectors.simulation.archive.SeedKnobs.waveform_on_reduced_grid",
        # The run lock, one read-write run per control target, moved from the
        # framework so every driver of a run can take it; its holder record is
        # a stored format every release reads.
        "osprey_connectors.run_lock",
        "osprey_connectors.run_lock.ActionContext",
        "osprey_connectors.run_lock.ActionContext.__init__",
        "osprey_connectors.run_lock.ActionContext.approved_target",
        "osprey_connectors.run_lock.ActionContext.limits_off",
        "osprey_connectors.run_lock.ActionContext.owner",
        "osprey_connectors.run_lock.ActionContext.target",
        "osprey_connectors.run_lock.ActionContext.tool",
        "osprey_connectors.run_lock.BLUESKY_PLAN_TOOL",
        "osprey_connectors.run_lock.ENV_CONTROL_IDENTITY",
        "osprey_connectors.run_lock.GUARDED_RUN_DIR",
        "osprey_connectors.run_lock.GUARDED_RUN_DIR_MODE",
        "osprey_connectors.run_lock.GuardedRunDirError",
        "osprey_connectors.run_lock.LOCK_DIR_ENV_VAR",
        "osprey_connectors.run_lock.LOCK_FILE_NAME",
        "osprey_connectors.run_lock.OspreyRunBusy",
        "osprey_connectors.run_lock.OspreyRunBusy.__init__",
        "osprey_connectors.run_lock.OspreyRunBusy.identity",
        "osprey_connectors.run_lock.OspreyRunBusy.owner",
        "osprey_connectors.run_lock.OspreyRunBusy.pid",
        "osprey_connectors.run_lock.OspreyRunBusy.root",
        "osprey_connectors.run_lock.OspreyRunBusy.started",
        "osprey_connectors.run_lock.OspreyRunBusy.target",
        "osprey_connectors.run_lock.OspreyRunBusy.tool",
        "osprey_connectors.run_lock.OspreyWriteRefused",
        "osprey_connectors.run_lock.OspreyWriteRefused.__init__",
        "osprey_connectors.run_lock.OspreyWriteRefused.channel_address",
        "osprey_connectors.run_lock.OspreyWriteRefused.reason",
        "osprey_connectors.run_lock.guarded_run_dir",
        "osprey_connectors.run_lock.guarded_run_target",
        "osprey_connectors.run_lock.held_context",
        "osprey_connectors.run_lock.lock",
        "osprey_connectors.run_lock.target_limits_off",
        # The archiver type of a deployment that keeps no history.
        "osprey_connectors.types.NO_ARCHIVER",
        # A scenario's errors, resolved by the build to their model and targets.
        "osprey_connectors.simulation.records.ScenarioRecord.errors",
        # Whether a channel fault still answers: `unreachable` gives no answer.
        "osprey_connectors.simulation.channel_faults.ChannelFault.answers",
        # A scenario's channel faults on channels the deployment does not
        # simulate, listed apart with why they have no effect.
        "osprey_connectors.simulation.records.ScenarioRecord.inactive_channel_faults",
        # The reason the view gives for scenario content on a model not simulated.
        "osprey_connectors.simulation.view.INACTIVE_NOT_SIMULATED",
        # The reset of a simulator target: its readers rebuild, nothing is written.
        "osprey_connectors.simulation.state.signal_reset",
        # Renamed standin: the stand-in's connector type is standin (was live_standin).
        "osprey_connectors.standin.STANDIN_PORT_KEY",
        "osprey_connectors.standin.standin_active",
        "osprey_connectors.standin.standin_port",
        "osprey_connectors.types.STANDIN",
        # Renamed behaviour: a channel's simulation is its behaviour, never a seed.
        "osprey_connectors.simulation.records.BehaviourRecord",
        "osprey_connectors.simulation.records.BehavioursDocument",
        "osprey_connectors.simulation.view.SimulatorView.behaviour",
        # Renamed behaviour: the members of BehaviourRecord and BehavioursDocument (were SeedRecord, SeedsDocument).
        "osprey_connectors.simulation.records.BehaviourRecord.alarm_limits",
        "osprey_connectors.simulation.records.BehaviourRecord.clamp",
        "osprey_connectors.simulation.records.BehaviourRecord.counts",
        "osprey_connectors.simulation.records.BehaviourRecord.drift",
        "osprey_connectors.simulation.records.BehaviourRecord.gate",
        "osprey_connectors.simulation.records.BehaviourRecord.linear",
        "osprey_connectors.simulation.records.BehaviourRecord.momentary",
        "osprey_connectors.simulation.records.BehaviourRecord.noise",
        "osprey_connectors.simulation.records.BehaviourRecord.pulse",
        "osprey_connectors.simulation.records.BehaviourRecord.responds",
        "osprey_connectors.simulation.records.BehaviourRecord.start",
        "osprey_connectors.simulation.records.BehaviourRecord.start_array",
        "osprey_connectors.simulation.records.BehaviourRecord.stream",
        "osprey_connectors.simulation.records.BehaviourRecord.topoff",
        "osprey_connectors.simulation.records.BehaviourRecord.topoff_lifetime",
        "osprey_connectors.simulation.records.BehavioursDocument.behaviours",
        "osprey_connectors.simulation.records.BehavioursDocument.schema",
        # Renamed target kind: a control target is not a machine.
        "osprey_connectors.types.published_target_kind",
        "osprey_connectors.types.target_kind_by_name",
        # Renamed simulated: a model the render runs is simulated, not served.
        "osprey_connectors.simulation.records.ModelEntry.simulated",
        "osprey_connectors.simulation.records.SimulatedModelsDocument",
        "osprey_connectors.simulation.view.Model.simulated",
        "osprey_connectors.simulation.view.SIMULATED_MODELS_FILE",
        "osprey_connectors.simulation.view.SIMULATED_MODELS_SCHEMA",
        "osprey_connectors.simulation.view.SimulatorView.simulated",
        # Renamed simulated: the fields of the simulated models file.
        "osprey_connectors.simulation.records.SimulatedModelsDocument.models",
        "osprey_connectors.simulation.records.SimulatedModelsDocument.schema",
        # A wiring record is one quantity of a node: its channels listed one by
        # one for an engine or reader that works per channel, and the records
        # of a model as the view states them.
        "osprey_connectors.simulation.engines.record_addresses",
        # The engine-block words a wiring record's id writes bare.
        "osprey_connectors.simulation.engines.BARE_QUANTITY_WORDS",
        "osprey_connectors.simulation.engines.wired_channels",
        "osprey_connectors.simulation.view.Model.wiring",
    }
)

#: Public names the tag has, removed after it. Each is a rename: its new name is in
#: ACCEPTED_NAMES, and the old spelling is refused rather than kept as an alias.
ACCEPTED_REMOVALS: frozenset[str] = frozenset(
    {
        # Renamed BEHAVIOURS_FILE, BEHAVIOURS_SCHEMA, start and behaviours.
        "osprey_connectors.simulation.view.SEEDS_FILE",
        "osprey_connectors.simulation.view.SEEDS_SCHEMA",
        "osprey_connectors.simulation.records.SeedRecord.nominal",
        "osprey_connectors.simulation.records.SeedsDocument.seeds",
        # Renamed generated_until.
        "osprey_connectors.simulation.archive.FingerprintComparison.seeded_at",
        # Renamed default_target.
        "osprey_connectors.types.baseline_target",
        # The venue value "served" is now CONTAINER, "container".
        "osprey_connectors.types.SERVED",
        # Renamed errors: a scenario states its errors by where they sit.
        "osprey_connectors.simulation.records.ScenarioRecord.faults",
        # A channel that gives no answer is the `unreachable` channel fault, by
        # address; a scenario no longer stops a whole simulated server.
        "osprey_connectors.simulation.records.ScenarioRecord.stopped_servers",
        # Its one caller stopped whole servers; `unreachable` faults by address.
        "osprey_connectors.simulation.servers.server_addresses",
        # Renamed standin: the stand-in's connector type is standin (was live_standin).
        "osprey_connectors.standin.LIVE_STANDIN_PORT_KEY",
        "osprey_connectors.standin.live_standin_active",
        "osprey_connectors.standin.live_standin_port",
        "osprey_connectors.types.LIVE_STANDIN",
        # Renamed behaviour: a channel's simulation is its behaviour, never a seed.
        "osprey_connectors.simulation.records.SeedRecord",
        "osprey_connectors.simulation.records.SeedsDocument",
        "osprey_connectors.simulation.view.SimulatorView.seed",
        # Renamed target kind: a control target is not a machine.
        "osprey_connectors.types.machine_kind",
        "osprey_connectors.types.published_machine_kind",
        # Renamed simulated: a model the render runs is simulated, not served.
        "osprey_connectors.simulation.records.ModelEntry.served",
        "osprey_connectors.simulation.records.ServedModelsDocument",
        "osprey_connectors.simulation.view.Model.served",
        "osprey_connectors.simulation.view.SERVED_MODELS_FILE",
        "osprey_connectors.simulation.view.SERVED_MODELS_SCHEMA",
        "osprey_connectors.simulation.view.SimulatorView.served",
        # Renamed server health: the aliases of SERVER_HEALTH_SIGNALS,
        # PERIODIC_SERVER_HEALTH and server_health_by_model, and the view key
        # ioc_health, which is refused naming server_health.
        "osprey_connectors.simulation.records.AddressesDocument.ioc_health",
        "osprey_connectors.simulation.view.IOC_HEALTH_SIGNALS",
        "osprey_connectors.simulation.view.PERIODIC_IOC_HEALTH",
        "osprey_connectors.simulation.view.SimulatorView.ioc_health_by_model",
    }
)

#: Changes to what the tag has, accepted into V1 after it: path -> the changes, as
#: the guard words them.
ACCEPTED_CHANGES: dict[str, tuple[str, ...]] = {
    # The view's schemas name the behaviours file (was seeds.json) and the
    # simulated models file (was served_models.json).
    "osprey_connectors.simulation.view.SCHEMAS": (
        "Attribute value was changed: MappingProxyType({SERVED_MODELS_FILE: "
        "SERVED_MODELS_SCHEMA, ADDRESSES_FILE: ADDRESSES_SCHEMA, VARIABLES_FILE: "
        "VARIABLES_SCHEMA, SEEDS_FILE: SEEDS_SCHEMA, SCENARIOS_FILE: SCENARIOS_SCHEMA}) -> "
        "MappingProxyType({SIMULATED_MODELS_FILE: SIMULATED_MODELS_SCHEMA, ADDRESSES_FILE: "
        "ADDRESSES_SCHEMA, VARIABLES_FILE: VARIABLES_SCHEMA, BEHAVIOURS_FILE: "
        "BEHAVIOURS_SCHEMA, SCENARIOS_FILE: SCENARIOS_SCHEMA})",
    ),
    # The comparison's instant is generated_until (was seeded_at).
    "osprey_connectors.simulation.archive.FingerprintComparison.__init__": (
        "Parameter was removed: [positional or keyword] seeded_at: datetime | None = None -> None",
    ),
    # The value a simulator model holds for a waveform that states its element
    # type: the flat array of that type, beside the list of every other waveform.
    "osprey_connectors.simulation.values.StoredValue": (
        "Attribute value was changed: float | int | str | list[float] -> "
        "'float | int | str | list[float] | npt.NDArray[np.generic[object]]'",
    ),
    # The venue values are "container" and "in_process".
    "osprey_connectors.types.SERVING_MODES": (
        "Attribute value was changed: (SERVED, IN_PROCESS) -> (CONTAINER, IN_PROCESS)",
    ),
    # The in-process instance is named "in_process" in journal folders and log records.
    "osprey_connectors.simulation.composite.Composite.__init__": (
        "Parameter default was changed: [keyword-only] instance: str = 'inprocess' -> "
        "[keyword-only] instance: str = 'in_process'",
    ),
    # The kinds are real, rehearsal and virtual (was simulator); a refusal names the
    # stand-in and the virtual accelerator rather than calling either a machine.
    "osprey_connectors.refusals.KIND_WORDS": (
        "Attribute value was changed: {'real': 'the live machine', 'rehearsal': "
        "'the rehearsal machine', 'simulator': 'the simulator'} -> {'real': "
        "'the live machine', 'rehearsal': 'the stand-in', 'virtual': 'the virtual accelerator'}",
    ),
    # The virtual kind's banner says Virtual.
    "osprey_connectors.write_target.KIND_BANNERS": (
        "Attribute value was changed: {'real': 'Live — writes move hardware', 'rehearsal': "
        "'Rehearsal — nothing moves', 'simulator': 'Simulator — nothing moves'} -> {'real': "
        "'Live — writes move hardware', 'rehearsal': 'Rehearsal — nothing moves', "
        "'virtual': 'Virtual — nothing moves'}",
    ),
    # Renamed standin: the stand-in's connector type is standin (was live_standin).
    "osprey_connectors.factory.BUILTIN_CONNECTORS": (
        "Attribute value was changed: (BuiltinConnector(types.EPICS, 'control_system', "
        "'osprey_connectors.control_system._epics_connector', 'EPICSConnector', 'EPICS "
        "Channel Access control system connector'), "
        "BuiltinConnector(types.VIRTUAL_ACCELERATOR, 'control_system', "
        "'osprey_connectors.control_system._va_connector', 'VirtualAcceleratorConnector',"
        " 'Virtual Accelerator connector for PyAT-backed soft-IOC simulations'), "
        "BuiltinConnector(types.DOOCS, 'control_system', "
        "'osprey_connectors.control_system._doocs_connector', 'DOOCSConnector', 'DOOCS "
        "control system connector (requires doocs4py)'), BuiltinConnector(types.TANGO, "
        "'control_system', 'osprey_connectors.control_system._tango_connector', "
        "'TangoConnector', 'TANGO Controls control system connector (requires PyTango)'),"
        " BuiltinConnector(types.OPCUA, 'control_system', "
        "'osprey_connectors.control_system._opcua_connector', 'OPCUAConnector', 'OPC UA "
        "control system connector (requires asyncua)'), "
        "BuiltinConnector(types.LIVE_STANDIN, 'control_system', "
        "'osprey_connectors.control_system._epics_connector', 'EPICSConnector', 'Live "
        "stand-in connector: the facility-shaped soft IOC a deployment runs for itself, "
        "served over Channel Access'), BuiltinConnector(types.MOCK_ARCHIVER, 'archiver', "
        "'osprey_connectors.archiver._mock_archiver_connector', 'MockArchiverConnector', "
        "'Mock archiver connector for development and testing'), "
        "BuiltinConnector(types.EPICS_ARCHIVER, 'archiver', "
        "'osprey_connectors.archiver._epics_archiver_connector', "
        "'EPICSArchiverConnector', 'EPICS Archiver Appliance connector'), "
        "BuiltinConnector(types.MONGODB_ARCHIVER, 'archiver', "
        "'osprey_connectors.archiver._mongodb_archiver_connector', "
        "'MongoDBArchiverConnector', 'MongoDB archiver connector for time-series PV "
        "data'), BuiltinConnector(types.DOOCS_ARCHIVER, 'archiver', "
        "'osprey_connectors.archiver._doocs_archiver_connector', "
        "'DOOCSArchiverConnector', 'DOOCS local history connector (requires doocs4py)'), "
        "BuiltinConnector(types.MYA_ARCHIVER, 'archiver', "
        "'osprey_connectors.archiver._mya_archiver_connector', 'MYAArchiverConnector', "
        "'MYA archiver connector, read over the myquery HTTP service (requires "
        "jlab-archiver-client)')) -> (BuiltinConnector(types.EPICS, 'control_system', "
        "'osprey_connectors.control_system._epics_connector', 'EPICSConnector', 'EPICS "
        "Channel Access control system connector'), "
        "BuiltinConnector(types.VIRTUAL_ACCELERATOR, 'control_system', "
        "'osprey_connectors.control_system._va_connector', 'VirtualAcceleratorConnector',"
        " 'Virtual Accelerator connector for PyAT-backed soft-IOC simulations'), "
        "BuiltinConnector(types.DOOCS, 'control_system', "
        "'osprey_connectors.control_system._doocs_connector', 'DOOCSConnector', 'DOOCS "
        "control system connector (requires doocs4py)'), BuiltinConnector(types.TANGO, "
        "'control_system', 'osprey_connectors.control_system._tango_connector', "
        "'TangoConnector', 'TANGO Controls control system connector (requires PyTango)'),"
        " BuiltinConnector(types.OPCUA, 'control_system', "
        "'osprey_connectors.control_system._opcua_connector', 'OPCUAConnector', 'OPC UA "
        "control system connector (requires asyncua)'), BuiltinConnector(types.STANDIN, "
        "'control_system', 'osprey_connectors.control_system._epics_connector', "
        "'EPICSConnector', 'Live stand-in connector: the facility-shaped soft IOC a "
        "deployment runs for itself, served over Channel Access'), "
        "BuiltinConnector(types.MOCK_ARCHIVER, 'archiver', "
        "'osprey_connectors.archiver._mock_archiver_connector', 'MockArchiverConnector', "
        "'Mock archiver connector for development and testing'), "
        "BuiltinConnector(types.EPICS_ARCHIVER, 'archiver', "
        "'osprey_connectors.archiver._epics_archiver_connector', "
        "'EPICSArchiverConnector', 'EPICS Archiver Appliance connector'), "
        "BuiltinConnector(types.MONGODB_ARCHIVER, 'archiver', "
        "'osprey_connectors.archiver._mongodb_archiver_connector', "
        "'MongoDBArchiverConnector', 'MongoDB archiver connector for time-series PV "
        "data'), BuiltinConnector(types.DOOCS_ARCHIVER, 'archiver', "
        "'osprey_connectors.archiver._doocs_archiver_connector', "
        "'DOOCSArchiverConnector', 'DOOCS local history connector (requires doocs4py)'), "
        "BuiltinConnector(types.MYA_ARCHIVER, 'archiver', "
        "'osprey_connectors.archiver._mya_archiver_connector', 'MYAArchiverConnector', "
        "'MYA archiver connector, read over the myquery HTTP service (requires "
        "jlab-archiver-client)'), BuiltinConnector(types.NO_ARCHIVER, 'archiver', "
        "'osprey_connectors.archiver._no_archiver_connector', 'NoArchiverConnector', 'The"
        " archiver of a deployment that keeps no history: every read is empty'))",
    ),
    # A framework tool is known by its full name against the render's
    # framework_prefixes, so a short name handed in can no longer decide it.
    "osprey_connectors.write_target.write_target_for_tool": (
        "Parameter was removed: [keyword-only] short_name: str | None = None -> None",
    ),
    # The engine hook that declares a model's errors, renamed with the scenario key.
    "osprey_connectors.simulation.engines.OPTIONAL_NAMES": (
        "Attribute value was changed: (*TIME_CONTRACT, 'deck_length', "
        "'deckless_start_values', 'describe_input', 'element_index', 'error_text', "
        "'fault_variables', 'polynomial_kicks', 'readout', 'response_matrix', "
        "'scenario_stops', 'served_settings', 'take_inputs', 'undefined', "
        "'REFUSAL_ERRORS', 'SOLVE_ERRORS') -> (*TIME_CONTRACT, 'deck_length', "
        "'deckless_start_values', 'describe_input', 'element_index', 'error_text', "
        "'error_variables', 'polynomial_kicks', 'readout', 'response_matrix', "
        "'scenario_stops', 'served_settings', 'take_inputs', 'undefined', "
        "'REFUSAL_ERRORS', 'SOLVE_ERRORS')",
    ),
    # The view's scenarios carry resolved errors in place of faults (schema 4),
    # and an `unreachable` channel fault in place of stopped servers (schema 5).
    # The fourth channel fault word: an `unreachable` channel gives no answer.
    "osprey_connectors.simulation.channel_faults.CHANNEL_FAULTS": (
        "Attribute value was changed: MappingProxyType({STUCK: ChannelFault(roles=("
        "frozenset({SETPOINT})), write=True, read=None, severity=None), _FROZEN: "
        "ChannelFault(roles=(frozenset({READBACK, _NONE})), write=False, read=_snapshot, "
        "severity=None), _DISCONNECTED: ChannelFault(roles=(frozenset({SETPOINT, READBACK, "
        "_NONE})), write=True, read=_not_a_number, severity=_UNDEFINED)}) -> "
        "MappingProxyType({STUCK: ChannelFault(roles=(frozenset({SETPOINT})), write=True, "
        "read=None, severity=None), _FROZEN: ChannelFault(roles=(frozenset({READBACK, "
        "_NONE})), write=False, read=_snapshot, severity=None), _DISCONNECTED: "
        "ChannelFault(roles=(frozenset({SETPOINT, READBACK, _NONE})), write=True, "
        "read=_not_a_number, severity=_UNDEFINED), _UNREACHABLE: ChannelFault(roles=("
        "frozenset({SETPOINT, READBACK, _NONE})), write=False, read=None, severity=None, "
        "answers=False)})",
    ),
    "osprey_connectors.simulation.view.SCENARIOS_SCHEMA": (
        "Attribute value was changed: 'osprey.facility.scenarios/3' -> "
        "'osprey.facility.scenarios/5'",
    ),
    # Renamed standin: the stand-in's connector type is standin (was live_standin).
    "osprey_connectors.types.INVENTED_HISTORY_TYPES": (
        "Attribute value was changed: (VIRTUAL_ACCELERATOR, LIVE_STANDIN) -> "
        "(VIRTUAL_ACCELERATOR, STANDIN)",
    ),
    # Renamed standin: the stand-in's connector type is standin (was live_standin).
    "osprey_connectors.types.RETIRED_CONTROL_SYSTEM_TYPES": (
        "Attribute value was changed: {'mock': VIRTUAL_ACCELERATOR} -> {'mock': "
        "VIRTUAL_ACCELERATOR, 'live_standin': STANDIN}",
    ),
    # Renamed standin: the stand-in's connector type is standin (was live_standin).
    "osprey_connectors.types.SET_CONTROL_SYSTEM_TYPES": (
        "Attribute value was changed: [*CLI_CONTROL_SYSTEM_TYPES, LIVE_STANDIN] -> "
        "[*CLI_CONTROL_SYSTEM_TYPES, STANDIN]",
    ),
    # Renamed standin: the stand-in's connector type is standin (was live_standin).
    "osprey_connectors.types.STANDIN_TYPES": (
        "Attribute value was changed: (LIVE_STANDIN,) -> (STANDIN,)",
    ),
    # Renamed no_deck: a deckless model's status has one spelling, no_deck.
    "osprey_connectors.simulation.status.STATUS_NO_DECK": (
        "Attribute value was changed: 'no deck' -> 'no_deck'",
    ),
    # Renamed simulated: a model the render runs is simulated, not served.
    "osprey_connectors.simulation.view.Model.__init__": (
        "Parameter was removed: [positional or keyword] served: bool = None -> None",
        "Parameter was added as required: None -> [positional or keyword] simulated: bool = None",
    ),
    # The view's wiring records are one per quantity of a node.
    "osprey_connectors.simulation.view.VARIABLES_SCHEMA": (
        "Attribute value was changed: 'osprey.facility.simulator/4' -> "
        "'osprey.facility.simulator/5'",
    ),
}

#: Changes accepted into V1 after the tag that the guard does not report: a value
#: changed inside a ``Literal`` annotation. Recorded here, path -> the change, so
#: the departure is stated even though no check reads it.
ACCEPTED_UNSEEN_CHANGES: dict[str, str] = {
    "osprey_connectors.simulation.view.SimulatorView.document": (
        "the overload typing the behaviours document takes the file's new name, "
        "behaviours.json, as its Literal where the tag takes seeds.json"
    ),
    "osprey_connectors.simulation.texture.TextureModel": (
        "refuses a behaviours document that states `seeds`, or a record that states "
        "`nominal` or `nominal_array`, where the tag read the first as no behaviours "
        "and ignored the others"
    ),
    "osprey_connectors.simulation.view.SimulatorView": (
        "refuses a behaviours.json that states `seeds`, or a record that states `nominal` "
        "or `nominal_array`, naming the new key, where the tag read them as absent"
    ),
    "osprey_connectors.posture_store.WriteVerdict.kind": (
        "is 'virtual' where the tag has 'simulator'"
    ),
    "osprey_connectors.simulation.composite.Composite.reset": (
        "rebuilds every model at the active scenarios, as an apply does, where the tag "
        "reset each model in place and kept the channel-fault snapshot"
    ),
    "osprey_connectors.simulation.composite.Composite.set": (
        "raises WriteRefusedError for a client value, or a waveform element, outside the "
        "channel's value_range, where the tag took it"
    ),
    "osprey_connectors.simulation.composite.Composite.write": (
        "raises WriteRefusedError for a client value, or a waveform element, outside the "
        "channel's value_range, where the tag took it"
    ),
}


def has_tag(repo: Path, tag: str) -> bool:
    """Whether the clone at *repo* has *tag*."""
    found = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "--verify", "--quiet", f"refs/tags/{tag}^{{commit}}"],
        capture_output=True,
        check=False,
    )
    return found.returncode == 0


def public_paths(package: griffe.Object | griffe.Alias) -> set[str]:
    """The path of every public object of *package*, class members included.

    A name re-exported from another module counts under the path it is exported
    at; a re-exported module is not walked again under it.
    """
    paths: set[str] = set()
    walked: set[str] = set()

    def walk(obj: griffe.Object | griffe.Alias, path: str) -> None:
        for name, member in obj.members.items():
            try:
                if not member.is_public:
                    continue
                target = member.final_target if member.is_alias else member
            except (griffe.AliasResolutionError, griffe.CyclicAliasError):
                # A re-export of something outside the package: the name is public.
                paths.add(f"{path}.{name}")
                continue
            here = f"{path}.{name}"
            paths.add(here)
            if target.is_module:
                if member.is_alias or target.path in walked:
                    continue
                walked.add(target.path)
                walk(target, here)
            elif target.is_class:
                walk(target, here)

    walk(package, package.path)
    return {path for path in paths if path != V2 and not path.startswith(f"{V2}.")}


def _load(repo: Path, tag: str | None) -> griffe.Object | griffe.Alias:
    options = {"resolve_aliases": True, "resolve_external": False, "allow_inspection": False}
    if tag is None:
        return griffe.load(PACKAGE, search_paths=[repo / SOURCE], **options)
    # The tag's source is unpacked into a private directory. griffe.load_git adds a
    # worktree on a branch named after the tag, and branches are shared by every
    # worktree of a clone, so two runs at once would refuse each other.
    with tempfile.TemporaryDirectory(prefix="v1-freeze-") as scratch:
        archive = subprocess.run(
            ["git", "-C", str(repo), "archive", "--format=tar", tag, SOURCE],
            capture_output=True,
            check=True,
        )
        with tarfile.open(fileobj=io.BytesIO(archive.stdout)) as tar:
            tar.extractall(scratch, filter="data")
        return griffe.load(PACKAGE, search_paths=[Path(scratch) / SOURCE], **options)


def departures(repo: Path, tag: str) -> dict[str, list[str]] | None:
    """Each departure from *tag*'s public API, as path -> what changed; None without the tag."""
    if not has_tag(repo, tag):
        return None
    old, new = _load(repo, tag), _load(repo, None)
    found: dict[str, list[str]] = {}
    for breakage in griffe.find_breaking_changes(old, new):
        # Removals come from the public paths below: griffe misses a name dropped
        # from ``__all__`` whose object stays, and names a re-export by its definition.
        if breakage.kind is griffe.BreakageKind.OBJECT_REMOVED:
            continue
        change = f"{breakage.kind.value}: {breakage.old_value} -> {breakage.new_value}"
        if change in ACCEPTED_CHANGES.get(breakage.obj.path, ()):
            continue
        found.setdefault(breakage.obj.path, []).append(change)
    was, now = public_paths(old), public_paths(new) - ACCEPTED_NAMES
    # A module or class brings its members; the outermost object is the departure,
    # and an accepted removal takes its members with it.
    for paths, change, accepted in (
        (now - was, "new public API", frozenset()),
        (was - now, "no longer public API", ACCEPTED_REMOVALS),
    ):
        for path in sorted(paths):
            if path.rpartition(".")[0] not in paths and path not in accepted:
                found.setdefault(path, []).append(change)
    return found


def check(repo: Path, tag: str) -> list[str] | None:
    """One line per departure from *tag*'s public API; None without the tag."""
    found = departures(repo, tag)
    if found is None:
        return None
    return [f"{path}: {change}" for path, changes in sorted(found.items()) for change in changes]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="The osprey-connectors V1 freeze guard.")
    parser.add_argument("--tag", default=V1_CONTRACT_TAG, help="the release to compare with")
    args = parser.parse_args(argv)
    logging.getLogger("griffe").setLevel(logging.ERROR)
    lines = check(REPO_ROOT, args.tag)
    if lines is None:
        print(f"{args.tag} is not in this clone (not cut yet, or tags not fetched): stood down")
        return 0
    if not lines:
        print(f"the public API of {PACKAGE} is as {args.tag} states it")
        return 0
    print(f"the public API of {PACKAGE} departs from {args.tag}; V1 is frozen ({RULE}):")
    for line in lines:
        print(f"  {line}")
    print("Restore the frozen API; a new name can be made private, or wait for v2/.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
