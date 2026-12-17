The archive seed applies a size rule to waveforms. `SeedKnobs` takes
`waveform_max_elements` (default 500,000) and `waveform_oversize` (`omit`, the
default, or `downsample`), read from the config's `va_archiver` block like the
other knobs, and `seed_base` leaves a waveform above the limit out or stores it
as block means, with one log line naming each such channel. The seed reduces an
unchanging waveform once, lists it once per chunk and writes its documents in
inserts of bounded size, so thousands of instants of a large frame cost a few
frames of memory. A reduced document states its reduction under `reduction`,
and `MongoDBArchiverConnector.get_data` reports it per channel in the frame's
`attrs["waveform_reductions"]`; it refuses a window that holds one channel
under more than one reduction. `seed_fingerprint` counts the two knobs only
away from their defaults, so a store seeded before them still matches. The
additions to the public API are a stated exception to the V1 freeze: each is
optional and additive, and no existing call, document or view changes. They
are the fields `SeedKnobs.waveform_max_elements` and
`SeedKnobs.waveform_oversize`, the methods `SeedKnobs.stored_waveform` and
`SeedKnobs.waveform_note`, the class `StoredWaveform` (`shape`, `factors`,
`stored_shape`, `reduced`, `reduce`, `metadata`), the constant
`REDUCTION_FIELD`, and one optional keyword argument: `waveform_document` takes
`stored`, how the rule stores the channel.
