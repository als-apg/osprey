# Settle each readback that states other weights than its setpoint

In a pyAT model a readback belongs to the setpoint that names the same elements,
`attribute` and `index`. The setpoint alone says how its value is split between
the elements. Here `PS2:RB` states weights of its own:

```yaml
# simulation/models.yaml
- name: LTB
  engine: pyat
  wiring:
    - inputs: [{address: PS1:SP}]
      slices: [{element: Q11, weight: 0.5}, {element: Q12, weight: 0.25}]
      engine: {attribute: PolynomB, index: 1}
      calibration: {curve: {linear: {gain: 0.1, offset: 0.0}}}
    - reads: [{address: PS2:RB}]
      slices: [{element: Q11, weight: 0.5}, {element: Q12, weight: 0.5}]
      engine: {attribute: PolynomB, index: 1}
```

## What should the readback show?

Decide this for each listed record, and change the file the list names.

1. **The value of the setpoint.** Delete each `weight` of the readback, and its
   `calibration` when it differs from the setpoint's:

   ```yaml
   - reads: [{address: PS2:RB}]
     slices: [{element: Q11}, {element: Q12}]
     engine: {attribute: PolynomB, index: 1}
   ```

2. **The value of the setpoint on another scale.** Delete each `weight` and state
   the readback's own `calibration`:

   ```yaml
   - reads: [{address: PS2:RB}]
     slices: [{element: Q11}, {element: Q12}]
     engine: {attribute: PolynomB, index: 1}
     calibration: {curve: {linear: {gain: 0.2, offset: 0.0}}}
   ```

3. **A value that stays still**, as in the last release. Delete the record, and
   give each of its channels, those under `also` too, a `start` in
   `simulation/behaviours.yaml`. Add `follows: none` when a setpoint names the
   channel as its `pair`:

   ```yaml
   PS2:RB: {start: 80.0, follows: none}
   ```

## The file of an imported layer

Do not edit it, because the next import writes it again. Correct the source and
import again, or state a fix in `provenance/fixes.yaml`. For answers 1 and 2, `set`
the `slices`, and the `calibration` in the same way:

```yaml
- op: set
  kind: wiring
  id: LTB/LTB/PS2/Q11+1.PolynomB[1]
  fields: {slices: [{element: Q11}, {element: Q12}]}
  was: {slices: {mml: [{element: Q11, weight: 0.5}, {element: Q12, weight: 0.5}]}}
  why: PS1:SP states how its value is split.
```

For answer 3, `drop` the record:

```yaml
- op: drop
  kind: wiring
  id: LTB/LTB/PS2/Q11+1.PolynomB[1]
  why: PS2:RB does not read this supply.
```

The `id` is `<model>/<device or place>/<quantity>`. Keep one fix for each record:
when there is one already, change it.

When a file is a link or lies in another git repository, change it there and
commit in that repository.

Run `osprey upgrade` again when the list is empty, then `osprey build`.
