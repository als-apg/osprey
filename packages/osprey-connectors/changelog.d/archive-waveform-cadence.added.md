The archive seed takes a cadence for waveforms. `SeedKnobs.waveform_cadence_sec`
(default `None`, the tail cadence) is the seconds between the stored traces of
every waveform channel, a whole multiple of `tail_cadence_sec`, read from the
config's `va_archiver` block like the other knobs; `SeedKnobs.waveform_grid_s`
is the cadence in force. `seed_base` stores a waveform's traces on that grid,
each kept for the retention span. `SeedKnobs.waveform_cost_notes` states the
cadence, the documents it makes of a channel, the size of each reduced
channel's documents and of all archived waveforms before the store compresses
them, and warns above 100 GB; `seed_base` logs those lines. `seed_fingerprint`
counts the cadence only where it is not the tail cadence, so a store seeded
before the knob still matches. The seed also encodes an unchanging waveform's
stored trace once, with the store driver's encoder where it is installed, and
writes that encoding into each of the trace's documents. The three new names
are a stated exception to the V1 freeze: each is optional and additive.
