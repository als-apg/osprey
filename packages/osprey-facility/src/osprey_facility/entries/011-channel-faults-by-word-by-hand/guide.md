# Finish keying `channel_faults` by the fault word

A scenario's `channel_faults` states each fault word once, with the addresses
it faults:

```yaml
channel_faults:
  stuck:
    - SR:MAG:HCM:01:CURRENT:SP
```

The step `channel-faults-by-word` regrouped the entries written as
`<address>: <word>`. Each one it left is listed below with its file and line.

## Already done?

When nothing is listed under "What is left", there is nothing to do.

## How to finish

1. **The word is not a fault word**: choose the one the scenario means and list
   the address under it, or delete the entry. `stuck` holds a setpoint: it takes
   a write and nothing moves. `frozen` keeps a reading at the value it had when
   the scenario began. `disconnected` serves no usable value, and `unreachable`
   gives no answer at all.
2. **The word is a fault word**: move the address into the list under that word,
   adding the word when the block does not state it yet. Write out any YAML
   anchor or alias the entry uses.
3. When the file is a link or lies in another git repository, change it there
   and commit in that repository.
4. Run `osprey upgrade` again.
