# Changelog

All notable changes to `osprey-connectors` will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this package adheres to [Calendar Versioning](https://calver.org/).

The package has its own calendar stream, released from its own
`osprey-connectors-vYYYY.M.P` tags by
`.github/workflows/release-package.yml`, independently of the framework's
`v*` tags. Releases are stable by default. Each release stays backward-compatible with every supported
framework release. Changes from before this stream began are recorded in the
repository's root `CHANGELOG.md`, under the framework releases that shipped
them.

Unreleased changes are written as fragments in `changelog.d/` beside this file
and folded into the `[Unreleased]` section below when a release is cut:

    python scripts/changelog_fragments.py apply --root packages/osprey-connectors

## [Unreleased]

## [2026.12.5] - 2026-12-24

### Added

- A control-context record can name no target, the state of a login that has no control target. A login opts in by stating `control_system.target_switch.targets`; for such a login whose targets leave it on none, `ControlContext.target` is `None` and `ControlContext.no_target` (a `NoTarget`) names its own targets and its start. A login without the key always has a target and writes its record exactly as before, at schema 1. A record on no target is written at schema 2, and `parse_record` accepts schema 1 on a target and schema 2 on no target only. `write_target` resolves a record on no target as unresolved, so its writes are refused. `ControlContext.no_target`, `ControlContext.__post_init__`, `NoTarget` and `opened` are additive exceptions to the V1 freeze. (#3451)
- A behaviour's `frame` in the simulator view makes the texture compute the array of
  a streamed waveform of two dimensions and an integer element type at each
  post: a background under `arrays/`, a spot read from channels and keyed
  noise. The view reader refuses a `frame` whose background names no array file
  of the view. No public name is added.
- An engine plug-in may state `deck_format = "pyat"` when its deck is a lattice
  file `at.load_lattice` reads; the engine host carries it across a route.
- `envelope.motion_envelope` takes `start` and `envelope.active_envelopes` takes `starts`, the engine's start values a relative noise on a wired reading is taken of. `SimulatorView.motion_envelope` takes it of the record's start value under each `also` address too.
- `simulation.view.INACTIVE_NOT_SIMULATED` names the reason the simulator view gives
  for scenario content on a model the deployment does not simulate.
- The `no_archiver` archiver type (`types.NO_ARCHIVER`) is the archive of a
  deployment that keeps no history: its connector dials nothing, every read is
  the empty frame, no channel is archived, and `archive_targets` gives it no
  control target, so `archive_withheld` is true for every target.
- `osprey_connectors.simulation.passes` holds the pass rules both simulator
  venues follow, and the in-process connector now fires a subscription at the
  pass of its channel's `refresh`, posting streams when it evolves.
- `simulation.state.signal_reset` asks every simulator reading an
  `active_scenarios` file to rebuild at its set without writing into the file.

### Changed

- **Breaking change:** the active-scenario file records its apply time as
  `applied_at=` and an `anchor=` line is refused, `write_active_state` and
  `archive.build` take `applied_at` and `applied_at_s`, and
  `series.anchored_instant` is `series.placed_instant`.
- **Breaking change:** The archive manifest field `seeded_at` is now
  `generated_until`, and `FingerprintComparison.seeded_at` is
  `FingerprintComparison.generated_until`; a manifest that states only
  `seeded_at` compares as a mismatch.
- **Breaking change:** The simulator view's `SeedRecord`, `SeedsDocument` and `SimulatorView.seed` are now `BehaviourRecord`, `BehavioursDocument` and `SimulatorView.behaviour`.
- **Breaking change:** The simulator view's `seeds.json` is now `behaviours.json`
  (`BEHAVIOURS_FILE`, `BEHAVIOURS_SCHEMA`, document key `behaviours`), and a
  record's `nominal` and `nominal_array` are `start` and `start_array`; a view that
  still holds `seeds.json`, and a behaviours document that still states `seeds` or
  `nominal`, are refused with a message naming the new key.
- **Breaking change:** the simulator view's `scenarios.json` is schema
  `osprey.facility.scenarios/5`. Each scenario carries its resolved `errors`
  (`{<model>: {targets, stated}}`) in place of `faults`, and the engine hook
  `scenario_stops(wiring, errors)` receives errors by target. A scenario's
  channels that give no answer are `unreachable` under `channel_faults`,
  `ScenarioRecord.stopped_servers` and `simulation.servers.server_addresses` are
  gone, and `ChannelFault.answers` says whether a fault still answers. An older
  view is not read; rebuild it with `osprey build`.
- **Breaking change:** `simulation.status.STATUS_NO_DECK` is `"no_deck"` (was `"no deck"`), the spelling the framework already sorts the status by.
- **Breaking change:** `simulation.state.Overlap`, `overlap_record`,
  `format_overlap_record` and `OVERLAP_EVENT` are `Conflict`, `conflict_record`,
  `format_conflict_record` and `CONFLICT_EVENT`, and the simulator log's event is
  `scenario-conflict` (was `scenario-overlap`).
- **Breaking change:** `IOC_HEALTH_SIGNALS`, `PERIODIC_IOC_HEALTH` and `SimulatorView.ioc_health_by_model` are removed; use `SERVER_HEALTH_SIGNALS`, `PERIODIC_SERVER_HEALTH` and `server_health_by_model`. A view whose `addresses.json` lists `ioc_health` is refused naming `server_health`, and `AddressesDocument` no longer has the `ioc_health` field.
- **Breaking change:** `simulation.view.SIMULATED_MODELS_FILE`, `SIMULATED_MODELS_SCHEMA`, `records.SimulatedModelsDocument`, `Model.simulated`, `ModelEntry.simulated` and `SimulatorView.simulated()` replace the `served` names; a view holding `served_models.json` or a model stating `served` is refused with a message naming the new spelling.
- **Breaking change:** The stand-in's connector type is `types.STANDIN`, `"standin"` (was `LIVE_STANDIN`, `"live_standin"`), and `osprey_connectors.standin` names `STANDIN_PORT_KEY`, `standin_active` and `standin_port` (were `LIVE_STANDIN_PORT_KEY`, `live_standin_active`, `live_standin_port`); the old type and a `control_system.connector.live_standin` block are refused with a message naming `standin`.
- **Breaking change:** `SimulatorView.seed_array` is `SimulatorView.start_array_file`: it answers the array file a channel's behaviour names under `start_array`.
- **Breaking change:** `types.machine_kind` and `types.published_machine_kind` are `types.target_kind_by_name` and `types.published_target_kind`, and the write-approval frame's target names its kind `target_kind` (was `machine_kind`).
- **Breaking change:** The simulator view's `variables.json` is schema `osprey.facility.simulator/5`: a model's wiring records are one per quantity, with their channels under `inputs` and `reads`, `Model.wiring` holds them, a `Binding` is one channel of a record, and `simulation.engines.wired_channels` lists the channels for an engine that serves one variable per channel; a `/3` or `/4` view is refused with a message to rebuild it.
- `load_project_config` no longer loads the working directory's env chain into
  `os.environ`; it reads the config against the environment as it stands. A
  process entry point loads the chain first with `load_project_dotenv`, which now
  takes the directory to read it from (the working directory when none is named). (#3463)
- A client write outside a channel's `value_range`, or a waveform with an element
  outside it, is refused with `WriteRefusedError` and leaves the channel as it
  was; a restore still puts any value back.
- `Composite.reset` rebuilds every model at the active scenarios, as an apply
  does, and the in-process connector drops its journalled writes when the active
  set is written again, of the same set too. A reset of one in-process connector
  rebuilds every simulator that reads the same active scenarios file.
- Refusal texts and docstrings say control target where they said machine, and
  the README calls the simulator a simulated facility rather than a simulated
  machine.
- osprey-connectors now depends on pydantic (`>=2.11.2,<3`). It is used only by `osprey_connectors.v2`, the V2 API that is being built beside V1 one module at a time; V2 is not supported until a release announces it, and nothing in V1 changes.

### Fixed

- Two scenarios of one active set that each define a driver of one name conflict,
  where the later definition replaced the earlier one without a word.
- Two scenarios of one active set conflict only when they write the same
  quantity: the same error field on the same target of one model, or the same
  address. Scenarios that state different fields on one target compose again,
  such as a `polarity` and an `offset` on one reading, and the composite applies
  both fields. An override, a `noise` or a `couple` beside an error on one
  channel composes as well. A conflict between two errors names
  `<target>/<field>`. A channel fault still conflicts with an error on its
  channel.

## [2026.12.4] - 2026-12-18

### Added

- The archive seed takes a cadence for the waveforms it stores as block means.
  `SeedKnobs.waveform_reduced_cadence_sec` (default `None`, the tail cadence) is
  the seconds between the stored traces of such a waveform, a whole multiple of
  `tail_cadence_sec`, read from the config's `va_archiver` block like the other
  knobs; `SeedKnobs.waveform_grid_s` is that cadence in force. `seed_base` stores
  a reduced waveform's traces on that grid and a whole waveform's on the tail
  grid, each kept for the retention span. `SeedKnobs.waveform_cost_notes` states
  each cadence, the documents it makes of a channel, the size of each reduced
  channel's documents, of the waveforms stored whole and of all archived
  waveforms before the store compresses them, and warns above 100 GB;
  `seed_base` logs those lines. `seed_fingerprint` counts the cadence only where
  it is not the tail cadence, so a store seeded before the knob still matches.
  `SeedKnobs.from_config` refuses a config that states `waveform_cadence_sec`,
  the unreleased spelling under which the key slowed every waveform. The seed
  also encodes an unchanging waveform's stored trace once, with the store
  driver's encoder where it is installed, and writes that encoding into each of
  the trace's documents.
- The archive's size rule can store an image by its dimensions.
  `SeedKnobs.waveform_reduce_images` (default `False`, read from the config's
  `va_archiver` block; it needs `waveform_reduced_elements`) makes
  `SeedKnobs.stored_waveform` reduce a waveform of two or more axes longer than
  one to `waveform_reduced_elements`, or keep it whole where it has no more,
  whatever the limit and the mode say. `SeedKnobs.waveform_on_reduced_grid`
  says whether a stored waveform has the cadence of the reduced ones
  (`waveform_grid_s`): one stored as block means, and every image under the
  knob. `seed_base` writes on that grid, `SeedKnobs.waveform_cost_notes` counts
  the waveforms on it, and `seed_fingerprint` counts the knob only where it is
  on, so a store seeded before it still matches.
- The archive's size rule takes the size of a reduced waveform apart from the
  limit. `SeedKnobs.waveform_reduced_elements` (default `None`, which is
  `waveform_max_elements`; never above it) is the most elements the block means
  of a waveform above the limit have, read from the config's `va_archiver` block
  like the other knobs. `SeedKnobs.stored_waveform` reduces to it,
  `SeedKnobs.waveform_note` names it where it is stated, and `seed_fingerprint`
  counts it only where it is not the limit, so a store seeded before the knob
  still matches.
- The archive seed applies a size rule to waveforms. `SeedKnobs` takes
  `waveform_max_elements` (default 500,000) and `waveform_oversize` (`omit`, the
  default, or `downsample`), read from the config's `va_archiver` block like the
  other knobs, and `seed_base` leaves a waveform above the limit out or stores it
  as block means, with one log line naming each such channel. The seed reduces an
  unchanging waveform once, lists it once per chunk and writes its documents in
  inserts of bounded size, so thousands of instants of a large frame cost a few
  frames of memory. A reduced document states its reduction under `reduction`,
  and `MongoDBArchiverConnector.get_data` reports it per channel in the frame's
  `attrs["waveform_reductions"]`; it refuses a window that holds one channel
  under more than one reduction. `seed_fingerprint` counts the two knobs only
  away from their defaults, so a store seeded before them still matches. The
  additions to the public API are a stated exception to the V1 freeze: each is
  optional and additive, and no existing call, document or view changes. They
  are the fields `SeedKnobs.waveform_max_elements` and
  `SeedKnobs.waveform_oversize`, the methods `SeedKnobs.stored_waveform` and
  `SeedKnobs.waveform_note`, the class `StoredWaveform` (`shape`, `factors`,
  `stored_shape`, `reduced`, `reduce`, `metadata`), the constant
  `REDUCTION_FIELD`, and one optional keyword argument: `waveform_document` takes
  `stored`, how the rule stores the channel.
- A deployment with no rendered write list places `pyaml_apply` as a write, and the run lock names a run it holds as a pyAML correction.
- The run lock: `osprey_connectors.run_lock` holds one read-write run per
  control target, a non-blocking `flock` on `<lock directory>/<target>/run.lock`
  with a holder record that names the run, so a second run on the target is
  refused with `OspreyRunBusy`. It is the framework's run lock, moved so that
  every driver of a run can take it without the framework. The lock directory is
  `root` when given, else `OSPREY_GUARDED_RUN_DIR`, else a deployment repo's
  `var/guarded_run`; with none of them the lock is refused. The module is a
  stated exception to the V1 freeze: it is new and additive, and no existing
  call changes. Its public names are `lock`, `held_context`, `guarded_run_dir`,
  `guarded_run_target`, `target_limits_off`, `ActionContext`, `OspreyRunBusy`,
  `OspreyWriteRefused`, `GuardedRunDirError` and the constants
  `LOCK_DIR_ENV_VAR`, `GUARDED_RUN_DIR`, `LOCK_FILE_NAME`, `GUARDED_RUN_DIR_MODE`,
  `ENV_CONTROL_IDENTITY` and `BLUESKY_PLAN_TOOL`. The holder record is a stored
  format: a reader ignores a key it does not know, and a missing key is unknown.
- The simulator reports an alarm for a channel whose seed states `alarm_limits`:
  each read carries the status and severity that follow from its value
  (`LOLO`/`HIHI` major, `LOW`/`HIGH` minor, else `NO_ALARM`), and the in-process
  connector reports the limits as the channel's warning and alarm limits.
- `types.target_kind(config, target)` answers `real`, `rehearsal` or `virtual` from the full config, and `types.serving_value_error(value)` says what is wrong with a venue value and what to write instead.
- The texture model builds a waveform channel's variable in the channel's
  `element_type` and reads it in that type; a seed's `nominal_array` names an
  array file under the view, loaded without unpickling. The view reader takes
  `seeds.json` of schema `osprey.facility.seeds/3` beside `/2`. The additions to
  the public API are a stated exception to the V1 freeze: each is optional and
  additive, and no existing call, record or view changes. They are the keys
  `ChannelRecord.element_type` and `SeedRecord.nominal_array`, the field
  `Channel.element_type` (`None` unless the view states it), the method
  `SimulatorView.seed_array`, the constants `ARRAYS_DIR` and
  `SEEDS_ARRAYS_SCHEMA`, and two optional arguments: `TextureModel` takes
  `view_dir`, keyword-only, the directory a seed's array is read from, and
  `values.coerce` takes `element_type`, which refuses a waveform element that is
  no whole number for an integer type or lies outside the type's range.
- A `Composite` built with `streams=True` posts each waveform whose seed states
  `stream` at its rate: the post is a deadline, is emitted, and is counted, and
  `Composite.stream_posts` returns the count. The seeded archive
  history leaves out a channel whose seed states `counts`.

### Changed

- **Breaking change:** the `short_name` keyword of `write_target_for_tool` is
  removed. The function now recognises a framework tool only under the render's
  `framework_prefixes`, so an application or facility tool named `execute` or
  like a queue tool is placed as its own server's write.
- **Breaking change:** `types.baseline_target` is renamed `default_target`, `types.SERVED` is replaced by `types.CONTAINER` (`"container"`), and the kind `simulator` is `virtual` in `KIND_BANNERS`, `KIND_WORDS` and every kind a function returns; the old names and values are gone, not aliased. The in-process venue's journal folder and log records are named `in_process`.

### Fixed

- **Scenarios of two models that each hold a variable of one name compose.** The composition rule compared fault writes by variable name alone, so `osprey sim apply` refused, and a simulator served as `nominal`, a set in which one scenario wrote a variable in one model and another wrote the variable of that name in another model, although the engine applies each write to its own model. A fault write is now a target of its model. Two scenarios that write one variable of one model are refused as before.
- A simulator model holds a waveform that states its `element_type` as a flat,
  read-only NumPy array of that type, from the seed's array file to every read,
  and no longer as a list of Python floats: a facility with many camera frames
  of a million pixels each cost some twenty times the frames' bytes and could
  not be served. Channels whose seeds name the same array file hold one array
  until one of them is written; a write holds another array and changes none in
  place. A read of such a channel is a read-only view of the held array, and
  `TextureModel.held` and `Composite.held` answer with the array. A written
  array is checked whole and refused in the same words as before. A waveform
  that states no `element_type` is held as the list it was; it states
  `element_type: float64` to be held as an array. One change to the public API
  is a stated exception to the V1 freeze: the type `values.StoredValue` is
  widened by the array, and every value it took before it still takes.

## [2026.12.3] - 2026-12-12

### Added

- `Composite` takes an optional `read_clock`: the instant the keyed motion of a
  read is taken at. Without it a read takes its motion at `clock`, as before.
  The argument is a stated exception to the V1 freeze: it is optional and
  keyword-only, and no existing call changes.

## [2026.12.2] - 2026-12-11

### Added

- An OPC UA control system connector, type `opcua`: it reads, writes and
  subscribes to the Variable nodes of one server
  (`control_system.connector.opcua.url`), addressed by NodeId (`ns=2;s=Name` or
  `nsu=<namespace uri>;s=Name`). Its writes go through the same limits
  validator and confirmation policy as the other connectors. `security` must be
  stated, `policy: none` included. It needs `asyncua`, which the package does
  not install.

### Changed

- Registering the archiver connectors no longer imports pandas; it is loaded
  when a query returns data, which shortens the start of every process that
  registers the built-in connectors.
- The in-process simulator builds its model in a worker thread, so the process
  that connects it keeps answering while the model stack loads.

### Fixed

- `control_context.claimed` takes an optional `targets`, the deployment's
  configured targets, and moves a switched record on a target that is not among
  them to the baseline at a new generation.

## [2026.12.1] - 2026-12-05

### Added

- The EPICS Archiver Appliance connector has `instance_status()`, which reads
  `getInstanceMetrics` from the management interface and returns each
  instance's name, status and channel counts.
- An owner can decline a program's write request with `decline_request()`, so
  the program stops waiting at once instead of at the request's expiry. The grant
  the holder waits for is written already revoked: `approved_grant()` raises
  `auth_revoked` with the detail `Declined by <login>.`, a write named under it
  is refused the same way, and the request can no longer be approved. A listing
  keeps the declined grant until the request's expiry, so the request is not
  shown as waiting again. A decline only reads the owner's control-context
  record: it creates none and changes none. `approved_grant()` and
  `start_lease()` now say who stopped a revoked grant (`Stopped by <login>.`).
- Simulation engines can come from an installed package: the engine lookup finds an engine by name, an engine host runs it, and an engine's `prepare` step has a defined contract.
- The EPICS Archiver Appliance connector asks the appliance what it holds when
  `archiver.settings.management_url` names its management interface:
  `get_metadata` and `check_availability` say whether a channel is archived and
  whether the appliance still reaches it, and `store_extent` lists the channels
  the appliance holds. Without the key every one of those answers stays unknown,
  as before.
- The simulator reads a command that states `momentary` at a written value for `for_s` seconds after each write, then at its nominal.
- A simulation engine can state that a built model has readings with no value:
  the optional `undefined(model)` returns `None`, or a reason and the addresses.
  The composite serves those addresses with the `udf` condition, takes every
  write, and puts the reason on the model's status until a write brings the
  values back. A reason of `None` says the model serves what it is configured
  to serve all the same: the addresses carry the condition and the status stays
  the model's own. An engine without the name has no such state.

### Changed

- An EPICS connector built for one control target refuses to connect (`CaContextInUseError`) while a connector for another target is still connected in the same process: the connect used to repoint the process's one Channel Access context and move the first connector to the second machine. A gateway change within one target repoints as before.
- A model input that names a channel no model wires is delivered the value the texture serves for it.
- The simulator holds a `string` channel to its length: short text takes at
  most 39 bytes, and a channel that states `shape: [<length>]` takes one byte
  less than that length. A text that does not fit is refused whole. Before, a
  text of any length was held.

### Fixed

- A process that holds every login's record and has none bound when it connects (an application backend, a lane's worker) chooses its Channel Access gateway by run mode, tier and target, so a write a later login is allowed is no longer refused `switching`; each write is still judged under the login bound for it. `posture_store.serves_any_owner` and `posture_store.unowned_verdict` state the two questions.
- A connector-host child selects its gateway for the owner its pool key names, or as refused when the key names none. A child for no owner under a bound tree had selected the write gateway, and the pool refused it as disagreeing with its own verdict.
- A connector-host child now builds a control-system connector its parent registered
  under a short name, instead of failing with "Unknown control system type".
- The in-process simulator sends the writes of a batch together instead of one
  after the other, so a batch takes about as long as one write, and a write the
  simulator refuses at the send is still refused alone.

## [2026.12.0] - 2026-12-01

### Added

- Callers can read what used to take a private name through public ones: a
  connector's `control_target` and `limits_validator`, a limits validator's
  `database_version`, the simulator composite's `faulted` channel faults, and
  `control_context.record_path_under()`.
  `ConnectorFactory.build_control_system_connector()` and
  `create_control_system_connector()` take `per_type_limits=False` to build a
  connector with no type stamp, so `connect()` loads the deployment-wide
  `control_system.limits_checking` posture instead of the type's limits block
  and its refusals name the deployment-wide keys; the type config, gateways
  included, is the same either way. A test process can reset the package's
  process-wide memos with `control_system.clear_long_lived_session_mark()` and
  `types.reset_second_real_block_warnings()`, and
  `logger.QUIET_THIRD_PARTY_LOGGERS` names the loggers `configure_logging()`
  quiets.

## [2026.11.17] - 2026-11-30

### Added

- The engine plug-in protocol names an optional `served_settings(settings,
  carry)`. An engine whose settings name files beside the model's deck states
  it, and a facility build then carries those files into the simulator view
  with the deck and lists the settings naming the copies.
- `SimulatorView.warm` reads everything a view otherwise reads on first use: each
  file that is there, the models, the channel records and the served addresses.
  `SimulatorView.warm_project` is the call a process that answers requests from
  the view makes once as it starts: it warms the view the process holds, and
  waits once, two seconds at most, for a view written in the last two seconds,
  which is not held before then. A view still being rewritten after that wait, or
  dated ahead of the host's clock, is read again by its next caller.
  `SimulatorView.open` holds one view per directory however the path is spelled,
  gives the view the resolved path, and lets go of the view of a directory that a
  moved link no longer names.

### Changed

- The Kafka alarm feed folds a large batch of messages in chunks and gives the event loop a turn between them, so reading a long topic history no longer holds the process's other tasks.
- `SimulatorView.open`, `of_render`, `of_project` and `find` answer one view per
  directory for the life of the process and read it again only when a view file
  changed. A health run or a directory probe no longer parses the facility file
  on every call, which held a server's event loop for seconds on a large
  facility. `SimulatorView(path)` still reads afresh.

## [2026.11.16] - 2026-11-23

### Added

- The simulator serves a status that reads a stated value for a stated time after a write to its command (`responds`), and moves a readback when its start command is written (`started_by`). The in-process journal records each write's time (#2892, #2893).
- The simulator view reader refuses `started_by` on a setpoint a physics model serves; a setpoint the texture serves is moved by its start command (#2892).
- `osprey_connectors.command.fire` fires a command channel and waits for its status to leave and return to its idle value (#2892, #2893).
- The in-process simulator runs its time-driven models when its connector block
  states `evolve: true`: a request write takes a shot, reads, writes and the
  tick advance the models, and the tick wakes at the composite's next deadline
  to fire the subscriptions of what was emitted. The default is unchanged.
  `Composite.now()` reads the composite's clock.

### Changed

- A subscription to the in-process simulator receives the channel's current value as its first callback, as one to the served simulator does (#2892, #2893).
- A replay of the in-process simulator's writes journal restores the journalled
  values instead of writing them, so no model is told a client wrote them. On a
  connector that evolves, a journalled request therefore starts no second shot.

## [2026.11.15] - 2026-11-22

### Added

- `EPICSConnector` exposes `selected_gateway_role` and `write_gateway_configured`, read-only properties for the gateway role `connect()` selected and whether a write gateway is configured. (#2314)
- The simulated composite serves each further address a wiring record states
  under `also` as the record's `address`: one value at one instant for a read,
  and a write to either writes the record. `Binding.also`, `Binding.addresses`
  and `SimulatorView.record_address` name them.

### Changed

- **Breaking change:** simulation engines register under the entry-point group
  `osprey_connectors.simulation.engines`, which replaces
  `osprey.simulation.engines`; the old group is no longer read. Framework
  2026.11.0 registers its engines only under the old group, so it moves from
  the supported to the retired framework releases in the compatibility table,
  with this break recorded as the reason. A framework patch release registers
  the new group.

## [2026.11.14] - 2026-11-19

### Added

- The texture model copies a setpoint into a labelled readback by index. A
  labelled setpoint gives the index of its label, so a pair whose labels differ
  (`Clear / Set` into `Off / On`) follows state for state; a number written to a
  setpoint must be an integral index of the readback's labels. A write the
  readback refuses (a fraction, an index past its labels) holds nothing on
  either channel, and the readback starts at the state of its setpoint's start
  value. A pair of equal labels or of one unlabelled type copies as before.

## [2026.11.13] - 2026-11-19

### Added

- The Phoebus alarm feed (`phoebus_alarm_server`) logs in to a Kafka broker that asks for it: `settings.auth` takes `username` and `password_env`, sent as SASL (`mechanism`: `PLAIN`, `SCRAM-SHA-256` or `SCRAM-SHA-512`). A login goes over TLS, verified against `settings.tls.ca_bundle` or the system trust store; `auth.cleartext: true` sends it unencrypted for a listener with no TLS.
- An alarm relay for a broker the reader cannot reach: `python -m osprey_connectors.alarm_state.relay` follows a Phoebus alarm server's Kafka topic from beside the broker and serves the folded state over read-only HTTP, and the `osprey_alarm_relay` alarm-state backend reads it.
- `ChannelDirectory.list_servers(deadline)` lists every server the directory knows,
  one `osprey_connectors.directory.ServerRow(name, host, channel_count, inactive_count)`
  each. The list is complete or `Unavailable`, never partial. It is not abstract:
  a backend that does not list keeps the default, which answers `Unavailable`.
  The ChannelFinder backend lists the servers its channels name in `iocName`,
  reading every channel over the service's scroll route, and the simulator
  directory lists the simulated servers of the view.
- A read-only service backend may `GET` one percent-encoded segment under an
  allowed `/*` prefix, which is how a channel name travels as a path segment.
  The segment is refused unless it decodes to UTF-8 holding no `/`, `\` or
  control character and is neither `.` nor `..`.
- A scenario's `stopped_servers` stops simulated servers by name: `sim-<model>`
  for a served physics model, `sim-texture` for every channel no physics model
  owns (`osprey_connectors.simulation.servers`). While the scenario is active no
  channel of a stopped server answers: the in-process connector raises
  `ChannelUnreachableError` for a read, fails a write with nothing sent and tells
  subscriptions the channel disconnected, and `Composite.stopped()` lists the
  addresses. A channel answers again, with its current value, once the scenario
  is no longer active.

### Changed

- `service_targets` reads the directory section under `channel_directory`, the
  control-system-neutral name of the former `pv_directory` section. A config
  that has no `channel_directory` key is still read under `pv_directory`, which
  is what a framework release from before the rename hands over. Each
  `BackendSpec` carries the key it was read under in a new `section` field
  (default `channel_directory`, left out of equality), and `settings_key` is the
  config key of its settings: a settings error of a directory, alarm or put-log
  backend names the key that is in the config, `channel_directory.settings.url`
  or `pv_directory.settings.url`.
- The simulator view names its health signals in server words:
  `osprey_connectors.simulation.view.SERVER_HEALTH_SIGNALS`,
  `PERIODIC_SERVER_HEALTH` and `SimulatorView.server_health_by_model()`, read
  from the `server_health` key of `addresses.json`. The released names
  `IOC_HEALTH_SIGNALS`, `PERIODIC_IOC_HEALTH` and
  `SimulatorView.ioc_health_by_model()` stay as aliases of them, and a view whose
  `addresses.json` has no `server_health` is read under `ioc_health`, which is
  what a framework release from before the rename writes. The contract
  docstrings of the directory, alarm and put-log kinds say channel and server
  where they said PV and IOC.

### Removed

- Members that only the tests called are gone. No framework release uses any of them:

  - `osprey_connectors.connection.ConnectionSettings.credential_env_names`: read
    `login.env_names`, or `read_credential_env_names()` for a whole block.
  - `osprey_connectors.control_system.ChannelWriteResult.observed_number`:
    `observed_value` holds the reading in the type the channel reports.
  - `osprey_connectors.control_system.LimitsValidator.writable_addresses()`.
  - `osprey_connectors.config.ConfigBuilder._require_config()` and
    `osprey_connectors.errors.ChannelWriteFailedError._VALID_REASONS`, both
    private. A write failure's reason is still its outcome word, uppercased.

### Fixed

- A command pointed at a deployment with `--repo` keeps reading that deployment's
  config, facility timezone included, after it looks up an agent-data directory.
  Before, the lookup could switch the rest of the command to the config that
  `OSPREY_CONFIG` or the working directory named.
- A process pointed at its config with `CONFIG_FILE` keeps reading that file
  after it looks up an agent-data directory. Before, the lookup could switch the
  rest of the process to the file `OSPREY_CONFIG` or the working directory
  named. A connector-host child now reads the config file its parent handed it
  for every lookup.
- The record of which shell exports the env chain overrode now compares each
  export with the value actually applied. Before, a `.env` line with an inline
  `# comment` or a `${VAR}` reference could be reported as overriding an export
  it matched, and an export it did replace could go unreported.
- The `logging.rich_tracebacks`, `logging.show_traceback_locals` and
  `logging.show_full_paths` settings now read a quoted `"false"` or a
  `${VAR:-false}` value as off. Before, such a value read as on, so
  `show_traceback_locals: "false"` showed local variables in tracebacks. A value
  that is neither on nor off now falls back to the defaults (locals hidden, short
  paths) with a warning naming the setting.

## [2026.11.12] - 2026-11-16

### Added

- `osprey_connectors.errors.RecoveryRecord` names the `{"action", "text"}`
  record that `ConnectorUnavailableError.recovery`, `Recovery.as_dict()` and the
  connector-host errors carry.
- `osprey_connectors.simulation.records` names the shapes of the records a
  simulator view carries (channels, seeds, scenarios, archiver events, topoff
  records and the documents that hold them). `SimulatorView.document()`,
  `seed()` and `scenarios()` return them, and the simulation functions that read
  those records take them.
- Read-only connectors to the services beside a control system, one namespace and
  contract each: `directory` (ChannelFinder, the simulator), `alarm_state` (Phoebus
  alarm server over Kafka, a replay file; it also lists every channel's state with
  its severity counts), `alarm_log` (Phoebus alarm logger), `put_log` (caPutLog);
  shared answers in `service_answers`, which source answers on which target in
  `service_targets`.

  `osprey_connectors.archive_targets.APPLIANCE_TARGETS` is public again: the directory
  gives the facility's services the same targets the facility's archive serves.

  Built by `ConnectorFactory.create_service(spec)`; a backend of your own registers
  with `register_service(kind, name, cls)`. The Phoebus alarm-server backend needs
  the `alarm-state` extra.

### Changed

- Every archiver refuses `check_availability` with `RuntimeError` while it is not
  connected; the DOOCS archiver answered every channel `False` and the EPICS
  Archiver Appliance every channel unknown.
- `ArchiverMetadata.is_archived` and `check_availability` answer `None` when the
  archiver cannot say; the EPICS Archiver Appliance and DOOCS connectors no
  longer claim every channel archived. New `ArchiverConnector.store_extent()`,
  implemented by the MongoDB archiver.
- `osprey_connectors.config.get_config_value` is annotated to return `object`
  instead of `Any`. What it returns is unchanged, but code that type-checks
  against it must narrow the result (for example with `isinstance`) before using
  it as a specific type.
- **Breaking change:** a dotted connector or service `type` must name a subclass
  of its base (`ControlSystemConnector`, `ArchiverConnector`, or one of the four
  service bases); one that does not is refused with `ValueError` when the
  connector is built, instead of running duck-typed or failing on first use. A
  control-system class that is not a subclass never had its writes go through
  the write door.
- Malformed input now fails with the error the code documents instead of a
  stray `AttributeError`, `KeyError` or `TypeError`: a `control_system` or
  `archiver` section, `connector` block or per-type block that is not a mapping
  (an explicit `null` included) raises `ValueError` from the factory; a
  `file_paths` that is not a mapping raises `TypeError` from `get_agent_dir`; an
  Archiver Appliance reply of the wrong shape, a `retrieval_path` that is not a
  string, and a mock archiver `sample_rate_hz` that is not a number raise
  `ValueError`; and `model_status` on a connector whose simulator has no status
  raises its `ValueError`. A connector-host frame whose `dict` pairs or `blobs`
  list have the wrong shape is refused as a `FrameDecodeError`.
- A DOOCS or TANGO connector, or an EPICS read through aioca, used before
  `connect()` raises `ConnectorUnavailableError` instead of `AttributeError`; the
  MYA and MongoDB archivers raise `RuntimeError` saying they are not connected. A
  service row field of the wrong type reads as unset instead of passing through:
  a time, severity, status, message, user or client that is not a string, and an
  alarm `enabled` or `latching` that is not a boolean. An alarm replay file whose
  message key is neither a string nor null fails to load, naming the line. A
  MongoDB waveform document whose value is not a list is refused as no stored
  trace, and a document date that is not a datetime counts as undated. A
  connector host's `validate_channel` reply that is not a boolean is refused.
- The archivers' time-range helpers raise `TypeError` naming the channel when
  given a non-empty series that is not indexed by timestamps. An Archiver
  Appliance sample whose `secs` or `nanos` is not a number raises the archiver's
  `ValueError`, and a MongoDB document whose `date` is not a datetime is skipped
  with a warning, as `stored_extent` already documented.
- `resolve_tick_s` and `resolve_fast_tick_s` raise their documented `ValueError`
  for a `simulation:` section that is not a mapping instead of an
  `AttributeError`, and a simulator view channel whose `value_range` is not two
  numbers is refused when the view is read instead of being kept with the wrong
  length.
- `osprey-connectors` now depends on `typing-extensions>=4.4.0`. A simulator
  archive manifest whose `seeded_at` is not a timestamp reads as unseeded when
  its fingerprint is compared, as the framework already reads it.
- A call that misses its deadline in a connector-host child that still answers a
  ping raises a `TimeoutError` subclass whose `recovery`, holding the `child_kept`
  record, is set when it is made. An EPICS Channel Access call made
  before `connect()` raises `ConnectorUnavailableError` instead of `AttributeError`.
  `BackendSpec.target` and `Source.target` are typed as
  `osprey_connectors.types.ControlTarget` (`"live"`, `"va"` or `"standin"`).

### Fixed

- `configure_logging()` applies the `logging.*` settings again on every call, so
  an entry point that configures logging before it knows its deployment gets that
  deployment's settings by calling once more. Settings that cannot be read are no
  longer replaced by the defaults silently: the fallback is logged as one warning. (#2372)
- A lookup that names no config, and the connector factory called with no
  argument, read the config `resolve_config_path()` names: `OSPREY_CONFIG`, else
  `build/config.yml` under the working directory, else `config.yml` in it. With
  no config to find, the factory raises the error naming where it looked instead
  of building the mock archiver or the in-process simulator. (#2770)

## [2026.11.11] - 2026-11-12

### Changed

- `write_multiple_channels()` checks every write of a batch before it sends any,
  on every connector: if the checks refuse one, none is sent, and the held-back
  writes are refused with the new reason `BATCH_REFUSED`. A refusal the control
  system gives only at the send can follow writes already sent; each result says
  what happened to its own channel. A limits refusal in a batch is a `refused`
  result, not a raised `ChannelLimitsViolationError`. A batch that names a
  channel more than once is refused whole. The EPICS connector reads the stepped
  channels once and sends the puts together. `raise_for_write_results()` raises
  for the refused write of a batch, not for one the batch held back.

## [2026.11.10] - 2026-11-12

### Added

- The simulator view reads the inputs a model declares, each a producer address
  and an engine block, and is now written as `osprey.facility.simulator/4`; a
  released `/3` view still loads, with no inputs on any model.
- A `Composite` orders its children so every producer precedes its consumers and
  hands each consumer its producers' values through the engine's optional
  `take_inputs` before it advances; a facility without inputs is unchanged.

## [2026.11.9] - 2026-11-10

### Added

- A `Composite` built with `evolve=True` drives engines that state the time
  contract, the simulator view accepts the `fast` and `event` refresh words, and
  `resolve_fast_tick_s` reads `simulation.fast_tick_s` (default 0.1 s).
- `TextureModel.reach()` and `Composite.texture_reach()` name, for each setting no
  model binds, the channels a write to it can change.

### Removed

- Every name a public module lists now has a user outside that module or is a
  declared extension point. The names nothing used are gone or private:

  - `osprey_connectors.archiver`: `channel_address()` is gone; nothing decodes a
    field name back. `to_utc()`, `require_datetime()`, `resolve_processing()`,
    `long_frame()`, `decimate_raw()`, `aggregate_series()`, `reject_non_numeric()`
    and `Processing` are no longer offered as a helper kit for connector authors;
    they stay private to the in-tree archivers.
  - `osprey_connectors.archive_targets`: `ADDRESS_SETTINGS`, `APPLIANCE_TARGETS`,
    `ARCHIVER_SECTION_KEY`, `DEFAULT_ADDRESS_SETTING`, `NO_TARGETS`,
    `STORE_ARCHIVERS` and `STORE_TARGETS` are private; `archive_targets()` and
    `archive_withheld()` answer the questions.
  - `osprey_connectors.control_context`: `live_report_payloads()` and
    `live_statement_reports()` are gone; a view that shows the machine reads each
    of `report_paths()` with `read_report()` and keeps the reports whose
    `display_only` is true. `state_dir()` is gone: use
    `osprey_connectors.posture_store.state_dir()`. `parse_posture()` is gone: use
    `osprey_connectors.posture_store.parse_posture_value()`. `parse_report()`,
    `posture_mirror()`, `report_path_under()`, `is_foreign_process()`,
    `REACHABLE_STATES`, `SCHEMA_VERSION` and `WRITES_STATEMENT_KEYS` are private.
  - `osprey_connectors.posture_store`: `invalidate_cache()` is gone: use
    `osprey_connectors.control_context.invalidate_cache()`, which holds the cache.
    `LOGIN_TIERS_KEY` is gone; nothing read it. `agent_data_root()`,
    `AGENT_DATA_ROOT_ENV_VAR`, `LAUNCH_POSTURE_ALL_TARGETS` and `VALID_POSTURES`
    are private; `stamped_agent_data_root()` and `state_dir()` stay.
  - `osprey_connectors.standin`: `archive_belongs_to_standin()`,
    `DEPLOYED_SERVICES_KEY` and `ARCHIVER_RECORDER_SERVICE` are gone;
    `osprey_connectors.archive_targets` decides whose history a store holds.
  - `osprey_connectors.session_hold`: `SCHEMA_VERSION` and `EXCERPT_LIMIT` are
    private.
  - `osprey_connectors.settle`: `POLL_INTERVAL_S` is private.
  - `osprey_connectors.recovery`: `Origin` is private.
  - `osprey_connectors.write_target`: `FALLBACK_WRITE_TOOLS` is private.
  - `osprey_connectors.types`: `CLI_ARCHIVER_TYPES`, `TRANSPORT_DOOCS` and
    `TRANSPORT_TANGO` are private; `factory.BUILTIN_CONNECTORS` lists the
    built-in archivers.
  - `osprey_connectors.ipc`: `DEFAULT_PVA_PORT`, `MODE_ADDR_LIST`, `ROLE_PVA`,
    `SETTLE_TIMEOUT_S` and `verify_child_report()` are no longer in the
    namespace.
  - `osprey_connectors.simulation`: the package root no longer re-exports the
    active-scenario state helpers, `STATUS_NO_DECK` or `coerce`; import them from
    `simulation.state`, `simulation.status` and `simulation.values`.
  - `osprey_connectors.simulation.composite`: `ENGINE_GROUP`, `INSTANCES` and
    `UDF` are private, and `STATUS_NO_DECK` is no longer re-listed (it is
    `simulation.status.STATUS_NO_DECK`).
  - `osprey_connectors.simulation.pulse`: every shape constant,
    `SHAPE_CONSTANT_NAMES` and `shape_version()` are private; `trace()` and
    `SHAPE_VERSION` stay, and `SHAPE_VERSION` is unchanged, so no stored archive
    re-seeds.
  - `osprey_connectors.simulation.topoff`: `shape()` is gone (`tau_period()` gives
    its `tau` and period). `DECAY_FORM`, `LIFETIME_KEY`, `REFILL_PHASE`,
    `SECONDS_PER_HOUR`, `TOPOFF_KEY`, `SHAPE_CONSTANT_NAMES` and
    `shape_version()` are private; `SHAPE_VERSION` is unchanged.
  - `osprey_connectors.simulation.channel_faults`: `DISCONNECTED` and `FROZEN`
    are private; `CHANNEL_FAULTS` lists every fault.
  - `osprey_connectors.simulation.values`: `VALUE_TYPES` and `WAVEFORM` are
    private.
  - `osprey_connectors.simulation.view`: `NO_VIEW_MESSAGE` is private.
- `osprey_connectors.write_authorization` no longer lists the helpers nothing
  outside the module calls. `authorization_verdict()`, `spend_step()` and
  `read_ledger()` are gone: a write path takes `authorized_execution_verdict()`,
  and a listing takes `grant_standing()`. `auth_overlap()`, `grant_in_force()`,
  `issue_grant()`, `parse_grant()`, `parse_ledger()`, `parse_request()`,
  `pid_namespace()`, `process_start_time()`, `self_issued_grants()`,
  `SCHEMA_VERSION`, `SURFACES`, `APPROVAL_SURFACES`, `COMPLETIONS` and
  `PRUNE_AFTER_S` are private. No framework release uses any of them.

## [2026.11.8] - 2026-11-10

### Added

- `ChannelError` carries `commands_fired`: the commands, in order, that may have gone out when a batch of commands raised it; `None` otherwise. It is not a wire field.
- `osprey_connectors.ipc.declared_gateways(block)` classifies how a connector
  block spells its gateways table (`GATEWAYS_NONE_DECLARED` for an explicit
  `gateways: []`, `GATEWAYS_MISSING`, `GATEWAYS_ROWS`), and the derivation carries
  it as `gateways_declared`; `declares_no_endpoints` now reads that verdict.
- A connector block can say its target has nothing to probe with an explicit
  `gateways: []`. The derivation carries that as `declares_no_endpoints`, and
  child verification names it in plain words; a missing table is not read as
  that statement.
- The simulator view names its record roles (`SETPOINT`, `READBACK`, `MONITOR`, `OUTPUT`), refresh `PERIODIC`, the `COMMAND_MARK` and `MARKS`, and a `Binding` carries the `marks` its wiring record states; a view without marks reads as before.

### Changed

- `write_target_for_tool` places an application tool (keyed in the render's
  `app_approvals`) on the session's control target, as the hooks do.
- `Binding.engine_role`, `SimulatorView.bindings(engine_role=...)` and `ENGINE_ROLES` name what a model's engine says a wiring record is, apart from a channel's own `role`; the view file is schema `osprey.facility.simulator/3`.

### Fixed

- `osprey_connectors.ipc.encode_error` now tags a subclass of a vocabulary error
  with its registered ancestor, so the far side rebuilds that error instead of a
  `ConnectorInternalError`.
- A write authorization whose holder stopped renewing its lease no longer blocks
  another program's approval on the same channels until it expires: the
  `auth_overlap` check reads the holder's ledgers and skips a grant only when
  every one it finds shows its lease time passed more than a minute ago. A
  request or grant is also refused past three ceilings -- 100000 steps, an
  expiry 24 hours out and a 600-second lease -- whether a person approves it or
  the program issues it itself.

## [2026.11.7] - 2026-11-08

### Fixed

- The archive seed no longer fails a simulator view that has a model with no
  deck. `osprey_connectors.simulation.status.is_error()` is the one rule for
  which model statuses are errors: `ok` and `no deck` are not.

## [2026.11.6] - 2026-11-08

### Added

- Archiver scenarios have two new event shapes. A `burst` jumps by `amplitude` at its instant and decays exponentially over `decay_s`, optionally with a slower tail (`tail_share` of the amplitude decaying over `tail_decay_s`), as a vacuum gauge does after a gas burst. A `loss` drops a channel by `amount` in one step, and only the channel's top-off seed refills it: one shot a second from the first top-off refill after the loss. Neither moves a sample before its instant.

## [2026.11.5] - 2026-11-06

### Added

- The simulator view names its record roles (`SETPOINT`, `READBACK`, `MONITOR`, `OUTPUT`) and refresh `PERIODIC`.

## [2026.11.4] - 2026-11-05

### Changed

- Archiver events on a shared channel no longer block a scenario set: they compose in set order in the archive, so `[vacuum-burst, rf-thermal]` now activates together. Overrides, faults, channel faults and motion still compose only on disjoint targets.
- The package's PyPI page now lists every built-in connector by type name and the
  client library each one needs, groups the public modules by what they are for
  (adding the write-authorization, refusal, session-hold, recovery and
  deployment-machine modules it left out), and links the documentation, repository,
  issue tracker and this changelog.
- A scenario's `still` in the simulator view is always a list of addresses; a view stating anything else is refused.

### Removed

- **Breaking change:** the one-current-job slots for supervised children are
  removed: `process.JobSlots`, `ChildJob`, `ChildExit` and `ExitCause` had no
  user left once the LATTICE panel was retired. `process.terminate` and
  `reap_exit_code` stay. `simulation.view.TEXTURE` is now private.

### Fixed

- Simulation: a model that names no deck and wires no channel is left unbuilt with
  the status `no deck` instead of failing in its engine. (#2235)

### Security

- `osprey_connectors.config.apply_env_chain` sets the env chain into a process
  environment without the shell-only launch variables: a `.env` line that names
  `PATH`, `HOME`, a runtime's start-up or loader variable, or a tool's launch
  variable is skipped, and the names it skipped are returned.

## [2026.11.3] - 2026-11-03

### Added

- `osprey_connectors.write_authorization` defines a program's bounded write
  authorization: a grant naming one machine, its owner and holder, a range per
  channel, a step budget, an expiry and a renewed lease, with a ledger the
  holder and its connector child keep, one step per write call. Its readers fail
  closed, and `authorization_verdict()`, `spend_step()` and
  `authorized_execution_verdict()` judge a whole batch against it. `REASONS`
  gains `auth_unreadable`, `auth_holder`, `auth_channel`, `auth_range`,
  `auth_exhausted`, `auth_lease_lapsed`, `auth_expired`, `auth_revoked` and
  `auth_overlap`, and `WriteVerdict` gains `authorization`.

  A process that names an authorization (`OSPREY_WRITE_AUTHORIZATION`) has every
  write call checked against it by the connector's write guard: listed channels,
  values in range, a step left, a live lease, no stop. One call is one step,
  spent before anything is put; a batch — the base class's, which a connector's
  own `write_multiple_channels` gives way to under an authorization — is checked
  whole first, so a policy refusal writes nothing, and its per-channel writes
  are not checked again. The machine's switch may stay off, and turning it on
  does not lift the bounds. A process that names no authorization is checked
  exactly as before. The bounds hold a program that runs as written: the budget
  and the lease are the holder's own record, and the gateway is the boundary.

  `ConnectorHostPool.connector()` takes `owner=` and `authorization=`; a key that
  names either is `(target, execution_mode, owner, authorization)`, its child gets
  `OSPREY_CONTROL_OWNER` and `OSPREY_WRITE_AUTHORIZATION`, selects the write
  gateway when the authorization allows, and reports it as `authorization`. A
  child of such a key that came up before its authorization could write refuses
  `switching`, spending nothing, and that refusal comes back like any other.
  `authorized_write_verdict()` is the answer a gateway is chosen on.
- A stop through `control_context.set_switch()` (named machines, or `"all"`) now
  marks every program authorization on the stopped machines revoked inside the
  record lock, so the holder's next write refuses `auth_revoked`; `set_switch()`
  takes `by=` to name whose stop it was. `osprey_connectors.write_authorization`
  gains the holder's request (`write_request()`, `parse_request()`,
  `list_requests()`, `withdraw_request()`, `OSPREY_WRITE_REQUESTS_DIR`), the
  person's approval (`approve_request()`, which issues the grant under the
  request's id, and `approved_grant()`, which a holder waits on), `prune_grants()`,
  `grant_in_force()`, `read_ledger()`, and `listed_grants()` and
  `grant_standing()`, which every listing shares: a grant whose lease lapsed or
  whose steps are spent is shown ended, with its steps used. An approval or a
  self-issue refuses `auth_overlap` against another holder's live grant in the
  owner's own directory and the holders' self-issued grants, seen by an
  approver through its read-only view of their ledger directory
  (`OSPREY_WRITE_LEDGER_VIEW_DIR`, `self_issued_directories()`,
  `self_issued_grants()`); a grant file there that cannot be read is logged and
  left out, never a veto. `grant_in_force()` holds a self-issued grant in force
  only while its switch stands at `allowed`. `control_context.held_epoch()`
  holds the record lock around a writer that stamps the record's epoch. A stop
  whose revocation marks cannot be written moves the record's epoch instead,
  ending every grant of that owner, and the authorizations locks are created
  group-writable (0660) so every uid sharing a grants directory can take them.
- `ChannelWriteResult.verdict_reason` and `ChannelWriteBlockedError.verdict_reason`
  name the write verdict's reason for a `WRITES_DISABLED` refusal — `switch_off`,
  `switching`, `auth_exhausted`, `auth_range` and the rest — across the
  connector-host pipe as well, so a program can tell them apart without parsing
  the message. The pipe's frame protocol version is 2: a version-1 peer, which
  would drop the reason, is refused.

## [2026.11.2] - 2026-11-02

### Removed

- **Breaking change:** four more names nothing outside their own module used are
  no longer public API: `posture_store.launch_pin_term`, and
  `write_target.is_write_call`, `is_write_tool` and `short_tool_name`. Each is now
  underscore-prefixed and out of `__all__`.

### Security

- `osprey_connectors.config.apply_env_chain` sets the env chain into a process
  environment without the shell-only launch variables: a `.env` line that names
  `PATH`, `HOME`, a runtime's start-up or loader variable, or a tool's launch
  variable is skipped, and the names it skipped are returned.

## [2026.11.1] - 2026-11-02

### Added

- `archive_targets()` says which control targets the deployment's `archiver:`
  block serves: the deployment's own MongoDB store serves the virtual
  accelerator on every deployment that builds one; every other archiver but the
  mock (the EPICS appliance, MYA, DOOCS) is the facility's and serves the live
  machine and the stand-in that rehearses it, when its block names an address.
- `ControlSystemConnector.wait_stale()` raises `ConnectorUnavailableError` — the
  lost connector, which its supervisor replaces — once the connector's transport
  has gone stale: the IOC serves a channel again but the client library keeps it
  down. EPICS CA with a name server configured watches the channels that
  connected and went down: a channel counts once another channel connected
  after it went down, or once it has been down for 30 s with nothing
  connecting. Only channels that connected in this process count, so in a
  replacement a channel that never comes back cannot drive a restart loop.
  Every other connector waits for ever.

  Known limit: a process in which no channel has ever connected never reports
  stale.
- Connectors answer `channel_key(address)`, the one key every spelling of a
  channel shares: whitespace stripped, and on EPICS `ca://X`, `X.VAL` and `X`
  are one channel.
- A connector subscription can now say whether its channel is connected:
  `subscribe()` takes a keyword-only `on_connection` callback, which EPICS CA,
  PVA and the in-process simulator call with `True` before the first value and
  `False` on a drop (DOOCS and Tango accept it and never call it).
  `ChannelMetadata` now carries the control, warning and alarm limit pairs and
  whether this client may write the channel; a bound that is not a finite
  number, or a pair whose low is not below its high, reads as `None`.
- The simulator runs top-off: a `topoff` seed serves a stored
  current that decays with a lifetime and refills on a period, and a
  `topoff_lifetime` seed serves a readback of that lifetime, so current and
  lifetime agree live and in the archive.
- A control-context report may carry a machine `statement`: `reachable`
  (`yes` until the connector is lost) and `writes`, the execution verdict's
  `{allowed, position, reason, kind}` as `control_context.write_statement()`
  builds it. Such a report is a display process's: `live_reports` leaves it
  out and `live_statement_reports` reads it. A `statement` of any other shape
  states nothing.
- A simulated `step` series on a float channel may end at a given time, after
  which the channel returns to its baseline.
- `session_hold_refusal()` and `execution_verdict()` take `session_keys=`, the
  sessions a write belongs to, and refuse `session_held` while any one of them
  has an open flag, with that session's sources; a process that serves several
  sessions (a panel's data process) names them instead of the environment's
  one key. Without the keyword nothing changes.
- `mark_long_lived_session()` marks a process that holds one connector for
  hours, such as a panel backend, so a readonly refusal there uses the
  deployment-wide wording, as in an MCP server.
- `subscribe(..., on_connection=...)` works on every connector, including one a
  facility wrote before the keyword existed: when a subclass's `subscribe` does
  not take `on_connection`, the base class passes it a wrapped callback and
  reports `True` before the channel's first value (never `False`, since such a
  connector never says a channel dropped). A `subscribe` that takes the keyword
  receives it unchanged. The wrapper is a deprecated compatibility path: defining
  such a subclass emits a `DeprecationWarning` naming it, and the wrapper will be
  removed in osprey-connectors 2027.3.0.

### Changed

- EPICS CA subscriptions are served from one record per channel address,
  however many subscribers it has (`X` and `ca://X` share one). An IOC restart
  no longer delivers duplicate values, every subscription carries the channel's
  limits, and `get_metadata` of a subscribed address answers from its control
  data. `warm()` starts the CA context ahead of the first subscription.
- The simulated septum pulse's flat top now rings with a few damped components
  whose amplitude, phase and edge timing change from shot to shot. Archives
  seeded with the old pulse shape re-seed.

### Deprecated

- `standin.archive_belongs_to_standin`, `standin.ARCHIVER_RECORDER_SERVICE` and
  `standin.DEPLOYED_SERVICES_KEY` are kept only for the framework releases that
  import them and go in a later release: the deployment's store is the virtual
  accelerator's and no store belongs to the stand-in. Ask `archive_targets()`
  which targets an archive serves.

### Fixed

- A web terminal no longer follows a control-context record whose owner PID now belongs to another user's process. After an upgrade that put an init process at PID 1 of the container, the record left by the previous container still named PID 1 as its owning terminal; the new terminal read root's init as a live owner and refused every target switch with `context_owned_elsewhere`.
- An EPICS write now ends within `S + 2T` (`step_read_timeout_s` and `timeout_s`
  of its connector block): the `max_step` read, the put and the confirming read
  each get one deadline that covers their connection as well as their call, the
  confirming read reads the value and alarm state only (no lazy units, precision
  or limit fetches), and a string written to an enum channel is put as its state
  index with the labels fetched inside the put's deadline. A write runs on the
  connector's own executor, which starts a thread per phase, so neither one-shot
  reads filling the default executor nor other writes in flight can delay it.
  That executor holds at most 64 threads at once; a write submitted past the cap
  raises `ConnectorInternalError` before anything is sent.
- The in-process simulator accepts `on_connection` on `subscribe` and reports its channels connected, as every connector's subscription contract promises.
- A PVA subscription whose server goes away no longer goes silent on its last
  value: the drop arrives as a connection-down report on the same monitor, never
  as a value. `get_metadata` of a channel already subscribed answers from that
  subscription instead of opening a second request, and raises
  `ChannelUnreachableError` when no update arrives within `timeout_s`.

## [2026.11.0] - 2026-11-01

### Added

- Writes can be paused for one session: while a session has an unanswered hold,
  every write it executes is refused with the reason `session_held`, naming what
  raised the hold, and `execution_verdict` orders that refusal into the write
  verdict. The connection and gateway stay as they were across hold and release.

## [2026.10.2] - 2026-10-31

### Changed

- The real machine's banner now reads `Live — writes move hardware` and its refusal word is `the live machine`.

## [2026.10.1] - 2026-10-31

### Changed

- **Three-position write switch.** The login tier is three-valued
  (`never | asked | allowed`) and caps the switch. The switch record stores a
  position per machine, `asked` or `allowed` (absent is off); a stored `on`
  reads as `asked`, and an unknown position refuses. `set_switch` takes
  `asked`, `allowed`, and still `on` (as `asked`). An older package refuses
  every login against a login-tier map holding `asked`, so release this
  package before the framework.
- `osprey_connectors.errors.RefusalReason` is the one refusal-reason
  vocabulary; each member names who refuses and what to do next. A refused
  write result must name one; only a refused result may carry a reason, and
  only a refused, failed or unconfirmed one a message.
- `ChannelError` is the base of every per-channel failure and names the
  channel the same way in process and across the connector host; the IPC
  exception registry derives from it.
- Two failure roots: `ChannelUnreachableError` for a channel a connector
  cannot reach, `ConnectorUnavailableError` when its transport is gone (an
  unreachable archive service counts as the latter). The connector-host
  boundary carries both, and the pool replaces a child whose connector is
  unavailable.
- Connector recovery is decided by one policy, `osprey_connectors.recovery`:
  failure class and origin in, at most one act per child.
- Composite: a model failing while an active scenario faults it or overrides
  one of its setpoints names those scenarios first in its status. (#2188)
- `identity` names the spool directory a record is written into.

### Fixed

- `is_process_alive` no longer reads a Linux thread id as a running process.
  (#2172)
- The archive composite closes its state directory, and the mock archiver
  closes a composite it replaces or drops.
- A connector bug inside the connector-host child crosses the boundary as
  `ConnectorInternalError`, not as an unreachable control system; a reply the
  parent cannot rebuild fails only that call, and the connection stays up.
- `settle` raises `SettleReadError` only when the readback read failed with a
  `ChannelError` or answered no value; a lost connector propagates as its own
  error.
- Stopping the Channel Access loop closes the loop once its thread has ended.

## [2026.10.0] - 2026-10-29

The first release on the package's own calendar stream, cut independently of the
framework. Its public API is what the framework and external tools may rely on
from here on: names only the framework used have moved into the framework, and
the read-only run has one owner in `posture_env`. Framework 2026.9.0b1–b3 are
superseded and not supported with this release.

### Added

- `osprey_connectors.posture_env` is the one home of the read-only run:
  `POSTURE_ENV_VAR`, `SANDBOX_MODE` and `is_readonly_run()`. The module imports
  nothing from the package, so the posture store no longer imports the
  control-system connectors to ask it, and import-linter now holds every
  top-level module of the package in layers.

### Changed

- **Breaking change:** the EPICS connector and the connector-host pool choose
  the write gateway from the write verdict: a connector whose writes are allowed routes through
  `gateways.write_access`, otherwise it stays on `read_only`. A write allowed
  after the gateway was chosen is refused as `switching` until the connector
  reconnects. A machine with only a write gateway reads through it while its
  writes are off, refused in software; a read-only run on such a machine
  refuses to connect.

### Removed

- **Breaking change:** names only the framework used leave the public API
  before the first stable release. From `workspace`: the layer directories (`TIERS_DIRNAME`,
  `APPS_DIRNAME`, `LAYER_DIR_KINDS`, `LAYER_DIRNAMES`, `RETIRED_LAYER_DIRS`,
  `layer_dir_kind`), `PROFILE_FILENAME`, `STATE_DIR_NAME`, `IMAGE_DIR_NAME`,
  `container_image_context`, `RUNTIME_DATA_DIR_NAME`, `AUDIT_DIR_RELPATH`,
  `ARCHIVE_DIR_RELPATH`, `STATE_ZONE_DIRS`, `CHAT_UPLOADS_SUBDIR`,
  `SIMULATOR_STANDIN_LOG_SUBDIR`, `deployment_env_chain` and
  `repo_root_for_agent_data`. From `dotenv`: every `.env` writer and the
  compose-safety checks (`append_profile_env`, `write_env_merged`,
  `env_file_lock`, `env_lock_path`, `atomic_write`, `format_env_line`,
  `dotenv_line_var`, `compose_unsafe_vars`, `compose_unsafe_vars_in_chain`,
  `EnvConflict`, `ProfileEnvAppendResult` and the file banners); the chain
  reader stays. From `config`: `resolve_execution_method`,
  `EXECUTION_METHOD_SUBPROCESS`, `DEFAULT_EXECUTION_TIMEOUT_SECONDS`,
  `to_facility_iso`, `RUNTIME_WRITE_PATH_KEYS` and
  `find_runtime_write_paths_under_data`. The config load's runtime-write
  advisory now checks only `simulation.state_dir`: the other key it named,
  `services.channel_finder.pipelines.hierarchical.feedback.store_path`, is a
  spelling no reader uses, so it never matched a real config.
- `osprey_connectors.control_system` no longer exports `is_readonly_run`; import
  it from `osprey_connectors.posture_env`.
- **Breaking change:** `osprey_connectors.posture_store` no longer exports the
  old narrowing and store readers: `effective_writes`, `store_permits`,
  `store_verdict`, `store_verdict_detail`, `record_verdict_detail`,
  `StoreVerdict`, `StoreVerdictDetail`, `recorded_posture`, `target_posture`,
  `launch_permits`, `launch_narrowed_target` and `parse_launch_posture`. Ask
  `write_verdict(section, target)` instead — its `allowed` and `reason` replace
  the bool and the verdict member, and a run whose launch pin refuses answers
  `reason == "launch_pinned"`.
- **Breaking change:** names nothing outside their own module used are no longer
  public API. `config.get_framework_service_config` and `log_filter.LoggerFilter`
  are removed. These are now private: `config.RUNTIME_STATE_DIR`,
  `control_context.OWNER_KINDS`, `live_report_payloads`, `record_path_under`,
  `report_path` and `report_path_under`, `logger.QUIET_THIRD_PARTY_LOGGERS`,
  `log_filter.suppress_logger_level`,
  `process.REAP_WINDOW_S`, `standin.ARCHIVER_RECORDER_BLOCK_KEY` and
  `archive_recorder_configured`, `types.ARCHIVER_SETTINGS_LEAF`,
  `LIMITS_BLOCK_LEAVES` and `ONE_REAL_MACHINE`, `yaml_loader.safe_dumper`,
  `simulation.archive.DEFAULT_CHUNK_SIZE`, `DEFAULT_WORKERS`,
  `SEED_SCHEMA_VERSION`, `prepare_collection`, `seed_grid`,
  `synthesize_documents` and `write_manifest`,
  `simulation.composite.LOG_RECORD_MAX_BYTES`, `STATUS_MAX_BYTES` and
  `cap_status`, and `simulation.envelope.MOTION_SIGMAS` and `noise_sigma`.
  `factory` no longer exports the test-only registry helpers
  (`isolated_connector_registries`, `snapshot_connector_registries`,
  `restore_connector_registries`, `ConnectorRegistrySnapshot`).
  `control_system` no longer exports `METADATA_FIELDS`, `archiver` no longer
  exports `HOST_OVERRIDE_ENV` and `PORT_OVERRIDE_ENV`, and `ipc` no longer
  exports the wire codec and exception registry (`encode_request`,
  `FrameReader`, `ResultFrame`, `EXCEPTION_SPECS`, ...) or `CHILD`,
  `CHILD_MODULE`, `DEFAULT_CA_PORT`, `NEVER_LIVE_TYPES` and `same_endpoint`;
  `ipc` still exports `FrameDecodeError` and `FrameEncodeError`.
- **Breaking change:** `osprey_connectors.ipc` no longer exports
  `config_writes_enabled`. Ask `posture_store.write_verdict(section, target)`
  instead.
- **Breaking change:** `osprey_connectors.types` no longer exports the
  `writes_enabled` readers: `WRITES_ENABLED_KEY`, `TYPE_WRITES_ENABLED_LEAF`,
  `type_writes_enabled`, `target_writes_enabled`, `target_writes_enabled_key`,
  `session_posture`, `any_target_writes_enabled`,
  `any_armed_target_checks_limits`, `writes_enabled_key`,
  `writes_enabled_answering_key` and `writes_enabled_remedy`. Use `WRITES_KEY`
  with `tier_writes(section)` or `tier_allows(section)`, which no longer read
  the retired keys.

### Fixed

- Limits checking in `optional` mode with no `database_path` no longer needs a limits database: every channel is written as unlisted. A configured path must still exist.
