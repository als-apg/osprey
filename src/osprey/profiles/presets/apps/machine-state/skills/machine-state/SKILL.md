---
name: machine-state
description: >
  Save the real machine's settings and compare them with a saved state, the
  marked reference or a past time from the archiver. Use for "what is different
  from the reference", "what changed since Monday", "did all settings come back
  after the shutdown", "save the machine state", "take a snapshot of the
  machine", "which states are saved" and "make this state the reference". NOT
  for the history of one channel, and not for restoring values: nothing here
  writes to the machine.
---

# Machine state

A machine state holds the values of the facility's chosen channels on the real
machine at one moment. The agent and the Machine state view in the Channels tab
read the same states and the same comparisons.

## Compare

`machine_state_compare(a, b)` takes two sides, each one of `now`, `reference`,
`state:<id>` or `at:<ISO time with zone>`. Put the older one first. When the
person names no moment, compare `reference` with `now`; when no reference is
marked, ask which saved state or time they mean. `machine_state_list` gives the
ids.

- `rows` holds the settings and switches that differ. `counts` has every group;
  ask for another with `groups`. Differing readings are a group of their own:
  they change with beam.
- When `rows_shown` is below `rows_total`, say so. Narrow with `systems`, raise
  `max_rows`, or give the person the link.
- Give the link of the answer with the result.

**No difference is no proof of an unchanged machine.** The list does not hold
every setting, and a channel without a value was not compared. Say how many
channels are the same, and how many had no value or could not be compared.

A comparison does not say who changed a channel. Where `put_history` is
offered, it lists the logged writes of one channel with the user and the time.

## Save and mark

Call `machine_state_save` or `machine_state_mark` only when the person
asks for it. Both ask them to confirm.

- `at` is `now` or a past time. A state holds the whole list, never a part.
- Tell the person the `channel_count` and the `missing_count` of the answer.
  To name the channels without a value, call `machine_state_open` with the
  state's id and `only_missing`: each `cell` states the reason in `missing`.
- After an error that says the save may have been done, read
  `machine_state_list` before trying again.

There is no tool to delete a state or to write its values back. A person
deletes a state in the Machine state view; values are restored with the
facility's own tools.

## When a tool refuses

Machine states exist for the real machine only. Pass the sentence of the
refusal on, and do not read the channels one by one instead.
`machine_state_status` says what this login can do and whether past times can be
read.
