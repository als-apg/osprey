# Settle each text that does not fit its channel

A channel with `value_type: string` holds at most 39 bytes, like the value of an
EPICS string record. A channel that also states a length as `shape` holds one
byte less than that length. A character such as `ü` takes more than one byte.

The listed texts are longer. Here `OPS:MESSAGE` starts at a text of 44 bytes:

```yaml
# records/channels.yaml
- {id: OPS:MESSAGE, value_type: string}

# simulation/behaviours.yaml
OPS:MESSAGE: {start: "User beam at 500 mA, top-up every 30 seconds"}
```

## What is the channel on the machine?

Decide this for each listed channel. `cainfo OPS:MESSAGE` shows its type and its
element count.

1. **A long character array** (`DBF_CHAR`). State its element count as `shape`:

   ```yaml
   - {id: OPS:MESSAGE, value_type: string, shape: [256]}
   ```

   `shape: [1024]` keeps what the virtual accelerator served until now. On a
   setpoint or its readback, state the same `shape` on both: OSPREY pairs them by
   itself only when it is the same.

2. **A string** (`DBF_STRING`). Shorten the text where the list names it:

   ```yaml
   OPS:MESSAGE: {start: "User beam at 500 mA"}
   ```

## The file of an imported layer

Do not edit it, because the next import writes it again. Correct the source and
import again, or state a fix in `provenance/fixes.yaml`. For answer 1:

```yaml
- op: set
  kind: channel
  id: OPS:MESSAGE
  fields: {shape: [256]}
  why: The record is an array of 256 characters.
```

For answer 2, `set` the whole `simulation` block:

```yaml
- op: set
  kind: channel
  id: OPS:MESSAGE
  fields: {simulation: {start: "User beam at 500 mA"}}
  was: {simulation: {epics: {start: "User beam at 500 mA, top-up every 30 seconds"}}}
  why: The record is a string.
```

`epics` is the folder of the layer under `imported`. Keep one fix for each
channel: when one is there already, change that one.

When a file is a link or lies in another git repository, change it there and
commit in that repository. Then run `osprey upgrade` again, and `osprey build`.
