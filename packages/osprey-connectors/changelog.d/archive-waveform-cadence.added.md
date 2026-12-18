The archive seed takes a cadence for the waveforms it stores as block means.
`SeedKnobs.waveform_reduced_cadence_sec` (default `None`, the tail cadence) is
the seconds between the stored traces of such a waveform, a whole multiple of
`tail_cadence_sec`, read from the config's `va_archiver` block like the other
knobs; `SeedKnobs.waveform_grid_s` is that cadence in force. `seed_base` stores
a reduced waveform's traces on that grid and a whole waveform's on the tail
grid, each kept for the retention span. `SeedKnobs.waveform_cost_notes` states
each cadence, the documents it makes of a channel, the size of each reduced
channel's documents, of the waveforms stored whole and of all archived
waveforms before the store compresses them, and warns above 100 GB;
`seed_base` logs those lines. `seed_fingerprint` counts the cadence only where
it is not the tail cadence, so a store seeded before the knob still matches.
`SeedKnobs.from_config` refuses a config that states `waveform_cadence_sec`,
the unreleased spelling under which the key slowed every waveform. The seed
also encodes an unchanging waveform's stored trace once, with the store
driver's encoder where it is installed, and writes that encoding into each of
the trace's documents.
