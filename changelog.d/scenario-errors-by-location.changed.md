**Breaking change:** a scenario states its errors under `errors`, by where
each sits (`channels`, `devices`, `elements`, `places`), and the build finds
the model; `faults` is refused. Write

```yaml
errors:
  channels:
    SR:DIAG:BPM:17:POSITION:X: {polarity: -1}
  devices:
    SR/BPM17: {roll: 0.002}
```

where you wrote `faults: {SR: {SR:DIAG:BPM:17:POSITION:X: {polarity: -1}}}`;
a monitor's `roll` now goes on its device, and the example scenario
`orm-dual-fault` is now `orm-dual-error`. `osprey upgrade` moves each entry
whose place the facility's own files decide (facility entry
`009-scenario-errors-address-keys`) and lists what is left under `faults` for
you to place (`012-scenario-errors-by-location`). A bare value on a setpoint
moves to `overrides`: one of a model your deployment does not simulate, which
did nothing, can take effect in the simulator for the first time.

Upgrade entry: facility/009-scenario-errors-address-keys, facility/012-scenario-errors-by-location
