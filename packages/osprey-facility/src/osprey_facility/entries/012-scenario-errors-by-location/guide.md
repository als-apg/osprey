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

The step `scenario-errors-address-keys` moved each error stated on the address
of a channel record. The errors it left are listed below, each with its file
and line. They are yours to place: `faults` names a model and an element, and
only you know which place or device of your facility is meant.

## Already done?

When nothing is listed under "What is left", there is nothing to do.

## How to finish

1. **A lattice element**: state it under `errors.elements.<place>`, with a place
   whose devices belong to that one model. When you mean every element of a
   device, state it once under `errors.devices.<device>` instead.
2. **`lattice`**: state it under `errors.places.<place>`, with the place that
   holds the model's whole lattice.
3. **A monitor's `roll`**: state it under `errors.devices.<device>`, with the
   monitor's device. Its other fields stay with the address, under
   `errors.channels`.
4. **A bare value**: it is not an error. State a channel's value under
   `overrides`, by address, and list a channel that holds a fault word such as
   `stuck` under `channel_faults.<word>`. When no channel carries the value,
   delete it.
5. **An address**: state it once under `errors.channels`. When two models state
   it, or `errors.channels` states it already, keep the values you mean. When
   `records/channels.yaml` does not list it, correct the address or delete the
   error.
6. Delete `faults` once it is empty. Write out any YAML anchor or alias you
   move.
7. When the file is a link or lies in another git repository, change it there
   and commit in that repository.
8. Run `osprey upgrade` again, then `osprey build`. The build names each error
   it cannot place.
