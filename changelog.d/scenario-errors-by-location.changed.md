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
`orm-dual-fault` is now `orm-dual-error`.
