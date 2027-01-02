## After a cancel or a failure

Nothing is restored: the machine keeps the last setpoints written, which can lie
between two points. Never say that it stands at a point the run evaluated.

Read `mcp__optimizer__get_job` until the status is no longer `cancelling`, then
tell the operator what `interrupted_move` says:

- `known` is true: its `detail`, and for each knob its `last_written` value.
  - `uncertain` is true: a write to the knob, later than `last_written` if there
    is one, may or may not have landed. Ask the operator to check that knob.
  - `last_written` is null and `uncertain` is false: this move did not write the
    knob.
- `known` is false: where the run left the knobs is not known. Ask the operator
  to check the machine.
- It is null: the run reports no stopped move, which does not mean that none was
  stopped. Give the job's `error_message` when it has one.

Offer `mcp__optimizer__preview_restore`; a person confirms a restore elsewhere.
