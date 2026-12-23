The `va_archiver:` block takes `waveform_reduce_images` (default `false`). Set
to `true`, an image, a waveform whose `shape` has two or more axes longer than
one, is archived by its dimensions and not by its size: as block means of at
most `waveform_reduced_elements` elements, each axis cut by the same factor
(whole where it has no more elements), every `waveform_reduced_cadence_sec`,
whatever `waveform_max_elements` and `waveform_oversize` say. A waveform of
one axis keeps the rule of its size, so a profile states "every image as a
thumbnail once an hour, every trace as before" without a list of channels.
`osprey build` counts the waveforms on the reduced grid, how many as images
and how many for being above the limit, with their cadence and their size
beside those of the waveforms archived whole. A profile without the key
builds, seeds and records as before.
