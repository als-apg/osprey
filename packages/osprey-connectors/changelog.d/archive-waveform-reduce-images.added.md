The archive's size rule can store an image by its dimensions.
`SeedKnobs.waveform_reduce_images` (default `False`, read from the config's
`va_archiver` block; it needs `waveform_reduced_elements`) makes
`SeedKnobs.stored_waveform` reduce a waveform of two or more axes longer than
one to `waveform_reduced_elements`, or keep it whole where it has no more,
whatever the limit and the mode say. `SeedKnobs.waveform_on_reduced_grid`
says whether a stored waveform has the cadence of the reduced ones
(`waveform_grid_s`): one stored as block means, and every image under the
knob. `seed_base` writes on that grid, `SeedKnobs.waveform_cost_notes` counts
the waveforms on it, and `seed_fingerprint` counts the knob only where it is
on, so a store seeded before it still matches.
