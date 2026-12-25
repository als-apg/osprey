# Finish listing the channels a scenario silences

A scenario used to stop a simulated server. It now lists the channels that give
no answer:

| Before | Now |
| --- | --- |
| `stopped_servers: [sim-BR]` | `channel_faults: {unreachable: [BR:DIAG:DCCT:01:CURRENT:RB, ...]}` |

`sim-<model>` served every channel the model wires, and `sim-texture` every
channel no simulated model wires. The step `scenario-servers-and-selections`
replaced each server whose channels the facility's own files decide. The servers
it left are listed below, each with its file and line. It leaves:

- a server of a model the facility does not have;
- a server that served no channel;
- a server with a channel that already stands under another fault word, such as
  `stuck`, and any server beside a selection under such a word;
- a list that uses a YAML anchor or alias, or a scenario written on one line in
  braces;
- a scenario that is a link or lies in another git repository;
- every server, while a file the step reads does not load, or while
  `provenance/fixes.yaml` changes the model's wiring in a way it does not read.

## Already done?

When nothing is listed under "What is left", there is nothing to do.

## How to finish

1. **The server has no model, or served nothing**: correct its name, or delete
   it.
2. **Any other server**: list its channels under `channel_faults.unreachable` in
   the same file, in the block that is there already. An entry is an address, or
   a selection by `place` or `group`, which `signal`, `engine_role` and `plane`
   narrow:

   ```yaml
   channel_faults:
     stuck:
       - BR:MAG:QF:01:CURRENT:SP
     unreachable:
       - {group: BR/BPM}
       - BR:DIAG:DCCT:01:CURRENT:RB
   ```

   A `place` takes in every channel at it and under it, whichever model wires
   the channel, and none of a device that states no place.
3. **A channel under another fault word**: a channel stands under one word only.
   A stopped server gave no answer whatever else was set, so `unreachable` is
   what the scenario did. To keep it, take the channel out of the other word. To
   keep the other fault, leave the channel out of `unreachable`.
4. Delete `stopped_servers`. A server's own status and health addresses answer
   again: they are no channel records, so no scenario can name them. Correct a
   `description` that promises otherwise.
5. When the file is a link or lies in another git repository, change it there
   and commit in that repository.
6. Run `osprey upgrade` again, then `osprey build`. The build stops on a
   selection that matches no channel.
