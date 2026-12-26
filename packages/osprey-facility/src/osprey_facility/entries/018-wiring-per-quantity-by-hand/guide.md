# Finish stating a model's wiring per quantity

A wiring record states one quantity of a device or place, such as the gradient
of a magnet, with every channel that sets it or reads it back. The step
`wiring-per-quantity` joined the records that stated one channel address each.
The records and fixes it left are listed below, each with its file and line.

The old form of one quantity:

```yaml
- address: QD:SP
  element: QD
  engine: {attribute: PolynomB, index: 1}
  calibration: {curve: {linear: {gain: 0.01, offset: 0.0}}}
- address: QD:RB
  also: [QD:RACK]
  element: QD
  engine: {attribute: PolynomB, index: 1}
  calibration: {curve: {linear: {gain: 0.01, offset: 0.0}}}
```

The new form:

```yaml
- inputs:
    - {address: QD:SP}
  reads:
    - {address: QD:RB, also: [QD:RACK]}
  element: QD
  engine: {attribute: PolynomB, index: 1}
  calibration: {curve: {linear: {gain: 0.01, offset: 0.0}}}
```

A channel whose role is `setpoint` goes under `inputs`, any other under `reads`.
Only `also` and a reading's own `calibration`, where it differs, stand beside the
address. The record is on the device or place its channels are on. When they are
on different ones, state it on the record, as `on: {device: SR/QD}`.

A fix in `provenance/fixes.yaml` names a record as
`<model>/<device or place>/<quantity>`, so `SR/QD:SP` becomes
`SR/SR/QD/QD.PolynomB[1]`: model `SR`, device `SR/QD`, attribute `PolynomB` with
index 1 on element `QD`.

## How to finish

Take one quantity at a time: its records in every models file, and its fixes.

1. **A file to repair**: the step changed nothing because it could not read the
   file, or because a value has the wrong shape, such as text where a list
   belongs. Repair it, set `facility` in `.osprey-format` at the root of the
   facility tree to `16`, and run `osprey upgrade` again. The step then does its
   work.
2. **Two setpoints for one quantity**, in one file or in two, or a `sum`. A model
   takes one record that sets a quantity, whatever device its channels are on.
   - When their values add up, as for a main and a trim supply on one magnet,
     list both under `inputs` of one record, the main one first. Both need the
     same unit. When the second counts differently, give it a `weight`. Only the
     `pyat` engine takes more than one input. A later step of this upgrade,
     `record-setpoint`, states the first as the record's `setpoint`.
   - When the record states a `sum`, list each of its terms under `inputs` too,
     after the record's own channel, with the term's `weight`, and delete `sum`.
     State the record's `on` when a term is on another device or place. A term's
     own record that names no `element`, `slices` or `engine` goes, in the new
     form too: move its `also` beside the term. So does such a record of a
     channel that a `weight` names.
   - When they are two names of one setpoint, list the second under `also` of
     the first. What the second's channel record still states, such as `role`, is
     settled later in this upgrade, by `further-address-facts` and
     `further-address-facts-by-hand`.
   - Otherwise keep the setpoint that drives the element and delete the other
     record.

   In two files, state the whole record in one of them and delete the old
   records from the other. The quantity's readings go under `reads`.
3. **Readings with different slices.** One record has one `slices` list. When
   both lists name the same elements, keep the setpoint's list, and give a
   reading on another scale its own `calibration`. When a reading reads other
   elements, it is a quantity of its own: give it a record with its own `slices`
   and only `reads`. When the build says that two such records have one id, put
   one of them on another device or place with `on`.
4. **A fix whose `was` is stale or missing.** The layer changed after the fix was
   written. Compare the fix with what the layer states now. When the layer is
   right, delete the fix. When the fix is still right, name the new record in
   `id`, state the change under `fields`, and state in `was` what each layer
   holds now. A change of `also` or of a reading's `calibration` is a change of
   `reads`: state the full list in `fields` and in `was`. When `was` is wrong,
   the build prints the fix with the right one.
5. **Two files that contradict each other** about one channel. Decide which value
   is right. When it is the imported one, delete the other from
   `simulation/models.yaml`. When it is the one in `simulation/models.yaml`,
   delete it there too and state it in a `set` fix of the imported record. When
   two imported layers differ, keep both and state the right value in a fix,
   with what each layer holds in `was`.
6. **Two fixes of one channel or quantity**: make them one fix.
7. **A fix of a record that only `simulation/models.yaml` states**: make the
   change in that file and delete the fix.
8. **A fix that changes `element`, or names other slices**: it moves the channel to
   another quantity. Take the channel out of its record and state it in the
   record of the quantity you mean, with one fix for each record.
9. **A fix of an address no record wires**: correct the address, or delete the
   fix.
10. **A channel on no device or place, on two, or with no record** in
    `records/channels.yaml`: give it a record with one `on`, or delete it from
    the wiring.
11. **Anything else**: write the record in the new form by hand. Add a channel to
    the record of its quantity when there is one already. Delete a key that is
    empty or that no record has; a `sum` is item 2. Write out any YAML anchor or
    alias you move.
12. When the file is a link or lies in another git repository, change it there
    and commit in that repository.
13. Run `osprey upgrade` again, then `osprey build`. The build names each record
    it cannot place and each fix that does not match its layer.
