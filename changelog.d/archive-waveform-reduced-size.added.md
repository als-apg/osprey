The `va_archiver:` block takes `waveform_reduced_elements`, the most elements
the block means of a waveform above `waveform_max_elements` may have (default:
that limit, and never above it). The limit says which waveform is reduced and
the new key to what, so an image can be archived as a thumbnail while every
waveform at the limit or below is archived whole. With
`waveform_reduced_cadence_sec` a profile states "what is above the limit is
stored as block means of at most N elements every T seconds, and nothing else
changes". An archive seeded without the key is kept as it is; stating a value
below the limit reseeds.
