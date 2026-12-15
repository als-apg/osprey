The simulator serves a waveform channel in the element type its record states
(`element_type`: `float64`, `float32`, `uint8`, `int8`, `uint16`, `int16`,
`uint32` or `int32`); a channel that states none is served as 64-bit floats, as
before. A waveform's `nominal_file` may name a NumPy array file (`.npy`): the
build copies it into the simulator view under `arrays/` and the seed names the
copy, so a large frame is never written into `seeds.json`. `seeds.json` states
schema `osprey.facility.seeds/3` only when a seed names an array; any other
view is written byte for byte as before. `max_array_bytes` counts a sample of
an integer waveform as 4 bytes on Channel Access, and one of `uint32` as 8.
