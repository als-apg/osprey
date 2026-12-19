# Changelog

All notable changes to `osprey-facility` will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this package adheres to [Calendar Versioning](https://calver.org/).

The package has its own calendar stream, released from its own
`osprey-facility-vYYYY.M.P` tags by
`.github/workflows/release-package.yml`, independently of the framework's `v*` tags.
Changes from before this stream began are recorded in the repository's root
`CHANGELOG.md`, under the framework releases that shipped them.

Unreleased changes are written as fragments in `changelog.d/` beside this file
and folded into the `[Unreleased]` section below when a release is cut:

    python scripts/changelog_fragments.py apply --root packages/osprey-facility

## [Unreleased]

## [2026.12.5] - 2026-12-19

### Changed

- The package requires `osprey-connectors` 2026.12.4 or newer, the floor the framework states.

### Added

- A seed may state `alarm_limits`, the `warning` and `alarm` limits of a float
  channel, each `[low, high]` with either side null. The build checks their shape
  and carries them into the simulator view.
- A seed may state `stream` on a waveform channel (`rate_hz`, and optionally the
  bool channel `enable`) and `counts` on an int channel. The build refuses a
  `rate_hz` above 2 on a waveform of more than 100,000 elements.

## [2026.12.4] - 2026-12-17

### Added

- A pyaml layer reads a pyAML configuration through pyAML's own loader and
  writes its magnets, BPMs, RF plant, tune monitor, arrays and measurement tools
  as facility sources; it needs the new `pyaml` extra.
- A waveform channel may state `element_type`, the type of its elements: one of
  `float64` (the type of a channel that states none), `float32`, `uint8`, `int8`,
  `uint16`, `int16`, `uint32` and `int32`. Its `nominal_file` may name a NumPy
  array file (`.npy`), whose header the validator reads without NumPy and never
  unpickles: the array must have the channel's shape, or one dimension of as
  many elements, and its element type, in C order and the machine's byte order.
  An inline `nominal` or a text file on an integer type must hold whole numbers
  inside the type's range, and `pulse` on an integer waveform is refused.

### Changed

- The package requires `osprey-connectors` 2026.12.3 or newer, the floor the framework states.
- A view writer can give `ViewContext.matrix_rank`, which supersedes `matrix_drives_a_correction`, and `ViewSection.notes` carries why a kind left out a tune or chromaticity correction.

## [2026.12.3] - 2026-12-12

### Added

- The configuration export accepts an ownership row that states the status of
  its value. A row with no fact path whose value is not measured, or that is a
  function file, generates nothing and is counted instead of stopping the
  export; a text `Inf` or `-Inf` among a fact's numbers is read as the number;
  and the generated accelerator data names a loader that sets the lattice alone.
- The link recorders of the Middle Layer sessions take a kind `record_read`: the
  record of such a call (`calls/NNNN.json`, kind `read`) holds `readings`, one
  element per channel with the value the library returned for it. A channel that
  a channel rule matches is recorded as the credential marker.
- A scenario may state `writes_per_step`, a whole number of one or more, beside
  `clock: passes`: the step is counted from the client's writes. The build
  refuses it without `clock: passes`.
- The MATLAB stand-in answers a prompt by its kind (buttons, fields, list,
  choice, text, wait, pass), with a fixed value, a sequence of answers, the
  controls of a panel, or a stop after a number of passes.
- A wiring record may state `sum`: its elements take its own written value plus
  each listed record's value times its weight. A scenario may state `clock`
  (`wall` or `passes`). The build checks both.

### Changed

- **Breaking change:** every input of the configuration export is keyed by its
  ring and mode (`<ring>-<mode>-form.csv`, `<ring>-<mode>-owner-log.csv`,
  `<ring>-<mode>-control-room.csv`); a file under its unkeyed name is refused and
  named.
- `osprey_facility.engine_packages` is a public module: the framework reads a machine's engine declaration through it, and it now lists `package_files` among its public names.
- The measurement check holds a single-pass model of any engine to the kinds that
  run single pass: `trm`, `crm`, `dispersion` and `chromaticity_monitor` stop on a
  model whose deck its engine prepares as a path that does not close, where only a
  `pyat` model stating `solve: single_pass` stopped before.

### Removed

- **Breaking change:** `osprey_facility.layers.FORMER_HEADER` is removed. A file
  that still opens with `# Seeded once by the mml import; edit this file by hand.`
  is now read as hand-written; set its first line to `HEADER` to keep it seeded.

## [2026.12.2] - 2026-12-06

### Added

- A machine repository can declare the engine packages it needs in `simulation/engines.yaml`, and the facility loader and validator read that file.

### Fixed

- `osprey facility validate` holds a response block of origin `model` against the model as designed, every slice `factor` taken as 1, so a facility that states a magnet's own `factor` no longer fails the response check of a matrix computed from the design deck; a measured block is still held against the model as wired, factors included.

## [2026.12.1] - 2026-12-04

### Added

- `osprey_facility.layers.mml` writes a configuration in the mml format from
  the facility description. `configuration.export_configuration` gives every
  file of it for one ring and mode of a facility folder. `generate` forms the
  start-up state, the data files, the stage files and the write files from the
  model and an ownership table, `lattice` adds the parts that come from the
  deck, `record` reads and writes MATLAB values as typed JSON, and `state`
  reads and writes a state record whole or as a chain of deltas. The MATLAB
  files the layer ships record a running session in the same form, so a
  generated configuration can be compared with a recorded one value by value.

## [2026.12.0] - 2026-12-03

### Added

- A command's seed states `momentary: {for_s}`, the seconds the simulated command reads a written value before its nominal; the build stops `seed-invalid` or `value-invalid` on a misplaced one.
- A scenario states `requests`, the requests and notices people filed before it starts, each with its kind, sender, time, facts, origin, thread and outcome; the build stops `value-invalid` on an unknown kind, a decline without a reason, or a notice accepted, made live or declined.
- A wiring slice states a `factor`, what one magnet gives of its design at the same setpoint (a finite number above 0, absent means 1); the build stops `pair-invalid` on any other.
- A waveform's seed states `nominal_file`, a text file of its start value by its path relative to the facility tree, in place of an inline `nominal`; the build stops `seed-invalid` or `value-invalid` on a path or a file that does not fit.

### Changed

- The package requires `osprey-connectors>=2026.12.0`, the framework's own floor.
- A model's `inputs` may name a channel no model wires, not only a record another model wires; an address that is no channel of the facility still stops the build `reference-missing`.

## [2026.11.2] - 2026-11-29

### Added

- A status channel's seed states `responds: {to, for_s, value}`; the build checks it against the command and the status's `idle` (`seed-invalid`, `value-invalid`). (#2892)
- A setpoint channel states the command that starts its move as `started_by`; the build checks it (`command-invalid`). (#2892)
- A positioner's setpoint states the command that stops it as `stopped_by`; the build checks it (`command-invalid`). (#2892)
- A device may state `acquire` and `results`: it is then a detector; the build checks both (`detector-invalid`). (#2893)
- A command states how soon its status leaves `idle` after a write as `start_window_s`, at most its `timeout_s`; the build checks it (`command-invalid`).
- The signal vocabulary names the stage and detector roles `position_setpoint`, `position_readback`, `move_command`, `move_status`, `stop_command`, `acquire_command` and `acquire_status`.

### Changed

- A responding status whose seed leaves out `responds.value` carries it in the built facility file, the label that is not `idle`, recorded in `provenance.defaults` as `simulation.responds.value`.
- A further address of a wiring record (under `also`) states only its id, place, names, description and label; every other channel slot, `unit` and `role` included, is its record's, and stating one stops the build naming the record's address.
- `import mml` names a differing or unrecorded limits record in the words of the validate report (`min_value 0.0, no max_value`) instead of `[0,-]`.
- The `limit-invalid` stop for `writable: true` names only the bound the record lacks. `import mml` names a wired setpoint it leaves not writable as `limits not writable: <address>: <what it lacks>`, in the words of the validate report, and stops when a family field writes an address the tune block reads.
- `osprey_facility.plan_names.is_plan_name` says whether a Bluesky run can record a name: one that holds no `.` or `/`. The build checks a detector's id and each of its result addresses with it, and stops on a result address that holds either (`detector-invalid`).

## [2026.11.1] - 2026-11-27

### Added

- A `RetiredLayoutRefused` message says how its block ends. It opens with
  `errors.PASTE_HEADER` and closes with `osprey init --revalidate <repo>` when
  the block can be pasted whole; with a clash, or no line to run, it opens with
  `errors.MOVE_HEADER` and closes with a line asking to place what is listed.
  `errors.refusal_ending(script, repo, finishes=...)` gives that closing line to
  any refusal built on the move machinery. `refuse_retired(machine_dir,
  content_dir, repo=None)` takes the deployment repo the closing command names;
  without one it names the git work tree holding the content root, or the
  directory holding that root. `render_script` runs its moves in stages, each
  against the tree the moves before it leave: a move gets its own `mkdir -p`
  immediately before it, and `git mv` is chosen where its source lies before any
  move. A source tracked by a repository nested inside the script's own moves
  with `git -C <that repository> mv`, and a tracked delete falls back to `rm`
  when git refuses it. `render_script(..., after=moves)` and
  `move_script(layout, after=moves)` name moves an earlier script makes, so the
  moves they render are traced back through them.
- `osprey_facility.source_tree` declares the files and directories of a facility
  tree once. The reader, the validator, the importers and the build messages take
  their paths from it.

### Changed

- `osprey_facility.source_tree.display_path()` now names a facility path as
  `facility/<relative>`, the facility tree's place at the deployment root, where
  it named `data/facility/<relative>`. Messages and refusals that quote a source
  path follow; a caller comparing against the old spelling must be updated.
- **Breaking change:** a facility tree is read from new paths, and a tree
  holding a retired path is refused, not read. `osprey_facility.source_tree`
  now places `classes` and `signals` under `vocabulary/`; `models`, `seeds`,
  `scenarios`, `measurement` and `decks` under `simulation/`; `fixes`,
  `documents` and `policy` under `provenance/`; and the benchmark queries under
  `benchmarks/channel_finder/`. Each slot names its former path as retired, and
  `source_tree.retired_moves()` lists them; the old paths are never read. The
  new `osprey_facility.retired` module finds what a tree still holds at them
  (`find_retired`), builds the shell lines that move it (`move_script`), and
  `refuse_retired` raises `RetiredLayoutRefused`, a `FacilityError` whose message
  carries those lines. Code that spelled the old paths, or the old `deck:` prefix
  `decks/`, must take them from `source_tree` or be updated.
- `osprey_facility.retired` now offers its move machinery for any tree, not
  only a facility tree. `place_moves(root, moves, hidden=False)` reports how
  each `(old, new)` path under a root moves or what blocks it, and
  `render_script(moves, line_edits, deletes, line_deletes=())` renders the moves,
  one-line text edits, whole-line deletions (`LineDelete`) and path deletions as
  one shell script per repository, and
  `deck_line_edits(layout)` gives a facility layout's deck edits in the form
  `render_script` takes. `DeckEdit` is renamed
  `LineEdit`; `RetiredLayout.deck_edits` holds `LineEdit`s with the same fields.
  An explicitly listed retired path whose name starts with `.` now counts, and a
  retired directory whose successor, or a directory the move needs, is a file is
  reported as a `Clash` instead of a move. What `find_retired`, `refuse_retired`
  and `move_script` report for a facility tree is otherwise unchanged.

## [2026.11.0] - 2026-11-26

### Added

- A status channel states `idle` and a command states `timeout_s`; the build checks both (`command-invalid`). (#2892)
- A status channel that states `idle` is never followed from a setpoint; `idle` on a string status is the text it reads when no act runs, and a waveform channel is never a status.
- First version of `osprey-facility`: the facility description and its build,
  moved out of the framework under the import root `osprey_facility`. It declares
  its public modules, registers the five built-in measurement kinds under the
  `osprey_facility.kinds` entry-point group, ships the published `facility.json`
  JSON Schema (`osprey_facility.schema.published_schema()`), and installs and
  tests without the framework; the MML layer needs the `mml` extra.
- A scenario states the simulator instances it starts on with `start_on`, a list of `va` and `standin`: `start_on: [standin]` starts it on the live stand-in alone. `start: true` still starts it on every instance; a scenario that states both, an unknown instance or an empty list is refused as `value-invalid`. `osprey_facility.start` holds the reading (`start_targets`, `start_error`).

### Changed

- The package requires `osprey-connectors>=2026.11.16`, the first release whose simulator serves what a `responds` seed states.
- A further address of a wiring record (under `also`) states no `tolerance` of its own: the build stops with `value-invalid`, naming the record's address.
- The published `facility.json` JSON Schema now carries `$schema` and a public
  `$id` (`https://als-apg.github.io/osprey/latest/schemas/facility/<N>.schema.json`).
  The compatibility check treats both as identity, not as a breaking addition,
  and the package's compatibility window against framework releases is now
  enforced in CI as osprey-connectors' is.

### Fixed

- A limits record with `writable: true` now makes a bool, enum, string or waveform setpoint writable. Before, only a record with both bounds was writable, and such a channel may carry none. The same record on a float or int setpoint without both `min_value` and `max_value` now stops the build.
- The schema description of a limits record's `confirm` says that it is false when absent on a command that states `timeout_s`, whose status confirms the write.
