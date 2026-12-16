A simulator model holds a waveform that states its `element_type` as a flat,
read-only NumPy array of that type, from the seed's array file to every read,
and no longer as a list of Python floats: a facility with many camera frames
of a million pixels each cost some twenty times the frames' bytes and could
not be served. Channels whose seeds name the same array file hold one array
until one of them is written; a write holds another array and changes none in
place. A read of such a channel is a read-only view of the held array, and
`TextureModel.held` and `Composite.held` answer with the array. A written
array is checked whole and refused in the same words as before. A waveform
that states no `element_type` is held as the list it was; it states
`element_type: float64` to be held as an array. One change to the public API
is a stated exception to the V1 freeze: the type `values.StoredValue` is
widened by the array, and every value it took before it still takes.
