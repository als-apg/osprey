The `va_archiver:` block takes `waveform_cadence_sec`, the seconds between the
archived traces of a waveform channel, apart from the cadence of the scalars.
It applies to every archived waveform, reduced or not, and must be a whole
multiple of `tail_cadence_sec`, so every trace sits on an instant that also
holds a sample of each scalar. Left out, it is `tail_cadence_sec`, and an
archive seeded without it is kept as it is; stating another value reseeds. The
seed and the recorder follow it alike, and every trace is kept for
`retention_days`. Where a waveform is stored as block means, `osprey build`
and the seed job's log state the cadence in force, the documents it makes of
one channel and their size before the store compresses them, and warn where
the archived waveforms together are above 100 GB.
