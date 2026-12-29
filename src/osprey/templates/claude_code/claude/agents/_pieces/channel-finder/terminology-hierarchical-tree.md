- `class` holds the device classes.
- `device` holds the device ids.
- `leaf` holds one channel, keyed by its signal (or signal:role when one device
  has two channels of a signal, or its address when it has no signal or shares
  both with another channel of its device).
- `{absent_node}` at any level means none: a device in no place of that level, a channel on
  a place rather than a device.

### Terminology Mapping

Operators use domain language.
