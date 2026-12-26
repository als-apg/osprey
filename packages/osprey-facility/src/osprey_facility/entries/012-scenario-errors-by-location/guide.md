# Finish stating scenario errors by where they sit

`faults` stated each error under a model. `errors` states it where it sits in
the machine:

```yaml
errors:
  channels:                  # one channel's readout or supply
    SR:DIAG:BPM:17:POSITION:X: {polarity: -1}
  devices:                   # every lattice element of a device
    SR/BPM17: {roll: 0.002}
  elements:                  # one lattice element, under its place
    SR: {QF03: {dx: 0.0002}}
  places:                    # the whole lattice at a place
    SR: {circumference_error: 1.0e-4}
```

The step `scenario-errors-address-keys` moved each entry whose place the
facility's own files decide. The entries it left are listed below, each with its
file and line.

## How to finish

1. **A lattice element**: state it under `errors.elements.<place>`, with a place
   whose devices belong to that one model. When the name is not one the model
   wires or lists under `error_elements`, correct it. When you mean every
   element of a device, state the error once under `errors.devices.<device>`
   instead.
2. **`lattice`**: state it under `errors.places.<place>`, with the place that
   holds the model's whole lattice and no other model's devices. When there is
   none, add one to `records/places.yaml`.
3. **A monitor's `roll`**: state it under `errors.devices.<device>`, with a
   device whose only wired element is the monitor. The entry's other fields stay
   with the address, under `errors.channels`.
4. **A negative `cal_factor`**: a factor takes no sign. On a magnet supply state
   `polarity: -1` and the factor without its sign. With a `cal_offset` beside
   it, turn the offset's sign too. With a `polarity` beside it, state the one
   polarity the two make together. Any other supply, such as a cavity voltage,
   takes no `polarity`, so state a factor from 0 to 5 or delete the error.
5. **A bare value**: it is not an error.
   - For a setpoint, state the value under `overrides`, by address, once.
   - For a reading, state its error under `errors.channels`, such as
     `{offset: 0.5}`, or delete the value: the model computes the reading.
   - List a channel that holds a fault word such as `stuck` under
     `channel_faults.<word>`.
   - When no channel carries the value, delete it.
6. **A value for a setpoint `limits.yaml` locks**: the build refuses an override
   of it. Delete the value. Only when the machine may be written there, make the
   setpoint writable in `limits.yaml` and state the value under `overrides`.
   That file also holds the limits of real writes.
7. **An address**: state its error once under `errors.channels`. When
   `errors.channels` states it already, or `faults` states one field twice, keep
   the value you mean. When the model it stands under does not wire it, or
   `records/channels.yaml` does not list it, correct the address or delete the
   error.
8. Delete `faults` once it is empty. Write out any YAML anchor or alias you
   move.
9. Repair each file listed as one that cannot be read, then check the list
   again.
10. When the file is a link or lies in another git repository, change it there
    and commit in that repository.
11. Run `osprey upgrade` again, then `osprey build`. The build names each error
    it cannot place.
