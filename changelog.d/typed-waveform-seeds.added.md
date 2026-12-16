The simulator serves a waveform channel in the element type its record states
(`element_type`: `float64`, `float32`, `uint8`, `int8`, `uint16`, `int16`,
`uint32` or `int32`); a channel that states none is served as 64-bit floats, as
before. A waveform's `nominal_file` may name a NumPy array file (`.npy`): the
build copies it into the simulator view under `arrays/` and the seed names the
copy, so a large frame is never written into `seeds.json`. `seeds.json` states
schema `osprey.facility.seeds/3` only when a seed names an array; any other
view is written byte for byte as before. `max_array_bytes` counts a sample as
Channel Access carries it. The serving library is `lume-pva-apg` 0.2.0: on
Channel Access `uint8` and `int8` are `CHAR`, `int16` is `SHORT`, `uint16` and
`int32` are `LONG` and `uint32` is `DOUBLE`, and on PVAccess the dimensions of
an NTNDArray are in the standard order, so a client reads an array of rows and
columns back in that shape.
