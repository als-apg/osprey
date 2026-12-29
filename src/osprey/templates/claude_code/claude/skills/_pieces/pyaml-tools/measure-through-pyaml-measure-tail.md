- A kind the model's measurement file does not allow is refused, naming the group or instrument it needs.

### Step sizes

- Each step comes from the model's measurement file, under the step key its kind lists above.
- The tool shrinks a step until no setpoint's largest single write exceeds half its `max_step` in `data/facility/limits.yaml`; the result names the setpoint that bounded it in `delta_limited_by` (`rf_limited_by` for the RF).
- A setpoint with no `max_step` in limits.yaml is stepped by the measurement file's value.

### A group stepped as one knob

- `by: group` moves every magnet of the group by the same integrated strength, once, from its present setting. Group stepping is unipolar: an omitted modulation is unipolar, and `modulation: bipolar` is refused.
- The group step is sized so the tune or chromaticity moves no more than under the strongest single-magnet step of the view's `trm.json` or `crm.json`, and no magnet moves by more than one magnet's step; then each member is held to half its `max_step`.
- `delta_basis` says what sized it: `tune excursion`, `chromaticity excursion`, `magnet step` or `max_step`.
- The group column is per unit integrated strength: the sum of its members' magnet-by-magnet columns.
- `crm` by group needs the view's `crm.json`, written whenever every member of the sextupole group has a modelled column; a group with an unmodelled member has none and refuses it.

### A magnet set from shared supplies

- Some magnets have no setpoint per strength: a few supplies feed the windings together. pyAML sets one strength of such a magnet by writing every supply of it, and the first step moves each supply to pyAML's split of the magnet's strengths.
- A measurement that steps such a magnet is two calls: preview, show the numbers, then measure.
- `mcp__python__pyaml_measure_preview(kind, model, correctors, modulation, by)` takes the measurement's arguments, runs read-only and asks for no approval. It returns `record` and `shared_supplies`: each shared supply with the setpoint it holds (`before`) and the one the first step's split gives it (`after`).
- Show the operator each supply's `before` and `after`, then call `pyaml_measure` with the same arguments and `record`. The approval prompt lists the same numbers.
- `pyaml_measure` refuses when a supply's `before` or `after` is no longer what the record shows, within its settle bound, or when a supply has no `max_step`. Preview again then.
- The run writes every such supply back to its setpoint before the run when it completes, stops or fails; `restored` names them, and `resplit` lists each supply the first step moved.
- A measurement that writes no shared supply takes no `record`; `pyaml_measure` without one says when a preview is needed.

### Bipolar or unipolar

- Bipolar is the default. The MATLAB Middle Layer measures tune and chromaticity responses unipolar because of magnet hysteresis: choose `unipolar` when a magnet must approach its setting from one side.

### The result

- `rows` and `columns` name each reading and each stepped setpoint by its address and device id; `deltas` gives each step by address, or by array name for a group.
- The matrix is in the file `data_file` names and in the artifact `artifact_id` names; the result carries its `shape`, never the matrix.
- A result with `completed` false stopped part-way: report every entry of `moved` (address, device, value before the call) to the operator. `restored` lists the addresses written back to that value; say so for each. `not_restored`, present when any is not back, maps every other one to why; report each with its reason, also for a completed run.
- A result with `timed_out` was stopped by the execution timeout: report it as a stopped run, and do not repeat the same call. A killed run answers an error instead, naming only the channels it attempted (and `shared_supplies`, each with its `before`, for a run on a preview record). Read them and report them to the operator.
- `missing` names what was not measured with the run's text: name every entry to the operator (see the Partial answers rule).

---
