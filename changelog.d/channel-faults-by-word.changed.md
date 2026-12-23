**Breaking change:** a scenario's `channel_faults` is keyed by the fault word
(`stuck`, `frozen`, `disconnected`, `unreachable`), each listing addresses and
selections as `still` does; the form `{<address>: <word>}` stops the build.
Write

```yaml
channel_faults:
  stuck: [SR:MAG:HCM:01:CURRENT:SP]
  frozen:
    - {place: SR, signal: position_x_readback}
```

where you wrote `channel_faults: {SR:MAG:HCM:01:CURRENT:SP: stuck}`.
