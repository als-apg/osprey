# Settle what a channel under `also` states for itself

In `simulation/models.yaml` and `imported/<layer>/models.yaml`, a channel under
`also` is the channel of the `address` beside it, under a second name. It has the
role, type, unit and every other fact of that address. The build refuses it when
it states one itself, or has a behaviour. Its `on`, `endpoint_of`, `names`,
`former_addresses`, `label` and `description` may stay.

Here `RACK3:QD:RB` is a second name of `QD:RB` and states a `precision`:

```yaml
# simulation/models.yaml
- name: SR
  engine: pyat
  wiring:
    - inputs: [{address: QD:SP}]
      reads: [{address: QD:RB, also: [RACK3:QD:RB]}]
      element: QD
      engine: {attribute: PolynomB, index: 1}

# records/channels.yaml
- {id: QD:SP, role: setpoint, signal: current_setpoint, unit: A, on: {device: SR/QD}}
- {id: QD:RB, signal: current_readback, unit: A, on: {device: SR/QD}}
- {id: RACK3:QD:RB, precision: 3, on: {device: SR/QD}}
```

## Is it one channel under two names?

Decide this for each listed channel.

1. **Yes, and the fact is right for both.** Move it to the main address:

   ```yaml
   - {id: QD:RB, signal: current_readback, unit: A, precision: 3, on: {device: SR/QD}}
   - {id: RACK3:QD:RB, on: {device: SR/QD}}
   ```

2. **Yes, and the fact is not needed.** Delete it. Do this too when the list says
   that the main address states the same:

   ```yaml
   - {id: RACK3:QD:RB, on: {device: SR/QD}}
   ```

3. **No, it is a channel of its own.** Take it out of `also`, and state the facts
   the list gives on its record. The model then no longer sets or reads it.

   ```yaml
   # simulation/models.yaml
   - name: SR
     engine: pyat
     wiring:
       - inputs: [{address: QD:SP}]
         reads: [{address: QD:RB}]
         element: QD
         engine: {attribute: PolynomB, index: 1}

   # records/channels.yaml
   - {id: QD:SP, role: setpoint, signal: current_setpoint, unit: A, on: {device: SR/QD}}
   - {id: QD:RB, signal: current_readback, unit: A, on: {device: SR/QD}}
   - {id: RACK3:QD:RB, unit: A, precision: 3, on: {device: SR/QD}}
   ```

   For a readback the list leaves out the `signal`: a setpoint finds its readback
   by the signal, and finds none when two on one device have it. To state it, also
   state `pair: QD:RB` on the setpoint.

## Where the fact stands

- **In a fix** in `provenance/fixes.yaml`: delete it under `fields` or `record`,
  and under `was`. Delete a fix with no field left.
- **In the file of an imported layer**: delete it there and in the source of the
  import, or the next import brings it back. A fix cannot take a fact away.
- **In the wiring of an imported layer**: to take a name out of `also`, correct the
  source, or state a fix with the whole list:

  ```yaml
  - op: set
    kind: wiring
    id: SR/SR/QD/QD.PolynomB[1]
    fields: {reads: [{address: QD:RB}]}
    was: {reads: {mml: [{address: QD:RB, also: [RACK3:QD:RB]}]}}
    why: RACK3:QD:RB is a channel of its own.
  ```

  The `id` is `<model>/<device or place>/<quantity>`, and `mml` is the folder of
  the layer.
- **In a block shared by an anchor or a merge (`<<`)**: write out what each channel
  states, then delete the fact on this one.
- **In a link or another git repository**: change the file there and commit in that
  repository.

Then run `osprey upgrade` again, and `osprey build`.
