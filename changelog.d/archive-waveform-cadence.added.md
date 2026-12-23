The `va_archiver:` block takes `waveform_reduced_cadence_sec`, the seconds
between the archived traces of a waveform stored as block means, apart from the
cadence of everything else. A waveform archived whole keeps one trace every
`tail_cadence_sec`. The key must be a whole multiple of `tail_cadence_sec`, so
every trace sits on an instant that also holds a sample of each scalar. Left
out, it is `tail_cadence_sec`, and an archive seeded without it is kept as it
is; stating another value reseeds. The seed and the recorder follow it alike,
and every trace is kept for `retention_days`. Where a waveform is stored as
block means, `osprey build` and the seed job's log state each cadence in
force, the documents it makes of one channel and their size before the store
compresses them, and warn where the archived waveforms together are above
100 GB.
The spelling `waveform_cadence_sec`, under which the key slowed every waveform
before a release carried it, is refused by name.
