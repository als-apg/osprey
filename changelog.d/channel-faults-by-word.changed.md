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
`osprey upgrade` regroups the entries under their words, comments included (the
facility entry `008-channel-faults-by-word`), and `011-channel-faults-by-word-by-hand`
lists, by file and line, each entry it leaves for you, such as one whose word is
not a fault word.

Upgrade entry: facility/008-channel-faults-by-word, facility/011-channel-faults-by-word-by-hand
