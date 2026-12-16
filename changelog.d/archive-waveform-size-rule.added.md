The `va_archiver:` block states a size rule for archived waveforms.
`waveform_max_elements` (default 500,000, at most 1,000,000, what one document
of the store holds) is the most elements a waveform channel may have to be
archived as it is, and `waveform_oversize` says what happens to a larger one:
`omit` (the default) leaves the channel out of the archive, `downsample` stores
it as block means over its `shape`. One block length is used on every axis, the
smallest that brings the trace to the limit or below; an axis the block length
does not divide ends in a shorter block whose mean is taken over the elements
it has. The means are stored as 64-bit floats. The seed and the recorder apply
the same rule, and `osprey build`, the seed job's log and the recorder's log
name every channel left out or reduced, with its size, the limit and the
factors. A reduced trace states its reduction in its document (`shape`,
`stored_shape`, `factors`, `values: mean`) and every read reports it: the
archiver connector in the frame's `attrs["waveform_reductions"]`,
`archiver_read` as `reduction` in the channel's summary entry and series and in
`summary.waveforms.reduced`, `archiver_downsample` and the gallery's chart data
as `reduction` per channel. Changing either key reseeds the archive; an archive
seeded before the keys existed is kept as it is. Until now a waveform above
about a million elements stopped the seed at `osprey up`, when the store
refused its document.
