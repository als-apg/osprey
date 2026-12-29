# Say which input is a record's own setpoint

A wiring record of several inputs is set from their sum. `setpoint` names the
input that is the quantity's own setpoint, the channel it is written by. It is one
of the record's inputs, without a `weight` or with weight 1:

```yaml
- inputs:
    - {address: QD:SP}
    - {address: QD:TRIM}
  setpoint: QD:SP
  element: QD
  engine: {attribute: PolynomB, index: 1}
```

`setpoint: null` says that the record has none and is set from its inputs alone, as
a strength that several shared supplies make.

## What to do

- **The list says `setpoint: …`**: write that line into the record. It keeps what the
  record had.
- **The channel is also the setpoint of another record**: one channel is the setpoint
  of one record of a model. Decide which of the two it belongs to. When it is the
  other one, write `setpoint: null` here, or name another input. When it is this one,
  write `setpoint` here and correct the other record: add the input it lacks and state
  its own `setpoint`, or delete it.
- **A file to repair**: the step changed nothing because it could not read the file, or
  because a value has the wrong shape. Repair it, set `facility` in `.osprey-format` at
  the root of the facility tree to `25`, and run `osprey upgrade` again. The step then
  does its work.

## Where to write it

- **In the file the list names**, beside the `inputs`. In a fix, that is under `fields`
  or `record`.
- **In an imported layer**: state it in the source of the import too, or the next
  import takes it out again.
- **In a block shared by an anchor or a merge (`<<`)**: write the record out, then add
  the key.
- **In a link or another git repository**: change the file there and commit in that
  repository.

Then run `osprey upgrade` again, and `osprey build`.
