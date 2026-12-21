A client write outside a channel's `value_range`, or a waveform with an element
outside it, is refused with `WriteRefusedError` and leaves the channel as it
was; a restore still puts any value back.
