A waveform channel may state `element_type`, the type of its elements: one of
`float64` (the type of a channel that states none), `float32`, `uint8`, `int8`,
`uint16`, `int16`, `uint32` and `int32`. Its `nominal_file` may name a NumPy
array file (`.npy`), whose header the validator reads without NumPy and never
unpickles: the array must have the channel's shape, or one dimension of as
many elements, and its element type, in C order and the machine's byte order.
An inline `nominal` or a text file on an integer type must hold whole numbers
inside the type's range, and `pulse` on an integer waveform is refused.
