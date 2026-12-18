The archive's size rule takes the size of a reduced waveform apart from the
limit. `SeedKnobs.waveform_reduced_elements` (default `None`, which is
`waveform_max_elements`; never above it) is the most elements the block means
of a waveform above the limit have, read from the config's `va_archiver` block
like the other knobs. `SeedKnobs.stored_waveform` reduces to it,
`SeedKnobs.waveform_note` names it where it is stated, and `seed_fingerprint`
counts it only where it is not the limit, so a store seeded before the knob
still matches.
