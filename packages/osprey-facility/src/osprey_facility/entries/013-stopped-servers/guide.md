# List the channels a scenario silences

A scenario used to stop a simulated server. It now lists the channels that give
no answer:

| Before | Now |
| --- | --- |
| `stopped_servers: [sim-BTS]` | `channel_faults: {unreachable: [{place: BTS}]}` |

`sim-<model>` served every channel the model owned, and `sim-texture` every
channel no simulated model owned. No selection means "the channels of this
model", because a scenario names no model any more. Which places, groups or
addresses the scenario should silence is yours to choose.

## Already done?

When nothing is listed under "What is left", there is nothing to do.

## How to finish

1. For each server listed below, add the channels to
   `channel_faults.unreachable` in the same file. An entry is an address, or a
   selection by `place` or `group`, which `signal`, `engine_role` and `plane`
   narrow:

   ```yaml
   channel_faults:
     unreachable:
       - {place: BTS, signal: current_setpoint}
       - SR:DIAG:DCCT:01:CURRENT:RB
   ```

   A `place` takes in every channel at it and under it, whether or not the
   model owned the channel. It takes in none of a device that states no place;
   name the groups of such devices instead. The example facility's `LINE` devices
   state none, so its `sim-LINE` becomes the groups `LINE/BPM`, `LINE/HCM`,
   `LINE/VCM`, `LINE/QF` and `LINE/QD`, each as `{group: LINE/BPM}`.
2. When the file states `channel_faults` already, add to that block. A channel
   may stand under one fault word only.
3. A stopped server also took down its own status and health addresses. They
   are no channel records, so a scenario can no longer silence them: leave them
   out, and correct a `description` that promises it.
4. Delete `stopped_servers`.
5. When the file is a link or lies in another git repository, change it there
   and commit in that repository.
6. Run `osprey upgrade` again, then `osprey build`. The build stops on a
   selection that matches no channel.
