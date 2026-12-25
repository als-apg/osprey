# Give each wired channel one source for its value

A channel is wired when a model names it under `inputs` or `reads` in
`simulation/models.yaml` or `imported/<layer>/models.yaml`: as an `address`,
under `also`, or as the `weight` of an input. The model then gives the channel
its value. The keys `linear`, `gate`, `pulse` and `topoff_lifetime` of a
channel's behaviour give it a value as well, so OSPREY refuses them on a wired
channel. Each one is listed below with its file and line.

Here the model `SR` computes the reading `BPM1:X`, and `linear` makes it the sum
of two other channels:

```yaml
# simulation/models.yaml
- name: SR
  engine: pyat
  wiring:
    - reads:
        - {address: BPM1:X}
      element: BPM1
      engine: {axis: x}
```

```yaml
# simulation/behaviours.yaml
BPM1:X:
  linear: {HCM1:RB: 0.5, HCM2:RB: 0.5}
  noise: {absolute: 0.01}
```

## Already done?

When nothing is listed under "What is left", there is nothing to do.

## Which one gives the channel its value?

Decide this for each listed channel.

- **The model should**, because it computes the quantity from the lattice or the
  state it simulates. Delete the key. `noise`, `drift`, `clamp`, `alarm_limits`
  and `follows` may stay. A name under `also` states no behaviour of its own: put
  what may stay on the `address` it stands with.
- **The key should**, because the model does not describe what the channel
  shows. Take the channel out of the wiring. The model then neither sets the
  channel nor reads it, so a setpoint you take out no longer moves the model.

The answer also matters when `simulation.models` in `profile.yml` leaves the
model out. No model runs there, and the key alone gave the channel its value.
Without the key, a readback that follows no setpoint stays at the value it starts
with. To keep the key's value, take the channel out of the wiring.

## How to finish

1. **Delete the key** where the list names it.
   - In `simulation/behaviours.yaml` or `records/channels.yaml`, delete the key
     and everything under it. When nothing else is left of the behaviour, delete
     the address too, or the `simulation` of the channel record.
   - In the file of an imported layer, do not edit the file, because the next
     import writes it again. Correct the source and import again, or state the
     behaviour without the key in `provenance/fixes.yaml`:

     ```yaml
     - op: set
       kind: channel
       id: BPM1:X
       fields: {simulation: {noise: {absolute: 0.01}}}
       was: {simulation: {mml: {linear: {HCM1:RB: 0.5}, noise: {absolute: 0.01}}}}
       why: The model SR computes this reading.
     ```

   - In a fix, delete the key under its `fields` or `record`. Leave `was` as it
     is: it repeats what each layer states.
2. **Or take the channel out of the wiring.** Find its address in
   `simulation/models.yaml` and in each `imported/<layer>/models.yaml`.
   - In `simulation/models.yaml`, delete its entry under `inputs` or `reads`, or
     its name under `also`. Delete the whole record when it lists no other
     channel.
   - In an imported file, state a fix. `drop` removes a record that lists no
     other channel:

     ```yaml
     - op: drop
       kind: wiring
       id: SR/SR/BPM1/BPM1.x
       why: BPM1:X is the mean of two correctors.
     ```

     Otherwise a `set` fix states the full list without the channel:

     ```yaml
     - op: set
       kind: wiring
       id: SR/SR/QD/QD.PolynomB[1]
       fields: {reads: [{address: QD:RB}]}
       was: {reads: {mml: [{address: QD:RB}, {address: QD:MEAN}]}}
       why: QD:MEAN is a mean of other channels.
     ```

     The `id` is `<model>/<device or place>/<quantity>`.
   - A name under `also` had its `role`, `value_type`, `options` and `shape` from
     its record. State those it needs on its own channel record.
   - A channel that only a `weight` names: write the weight as a number.
3. **Keep one fix for each channel and each wiring record.** When there is one
   already, change it instead of adding a second. When you changed what a layer
   states, repeat the new content in `was`. When `was` is wrong, the build prints
   the fix with the right one.
4. When the file is a link or lies in another git repository, change it there
   and commit in that repository.
5. Run `osprey upgrade` again, then `osprey build`.
