A raw read with `archiver_read` no longer counts a sample from before the
requested window as a point: the saved arrays of a raw read start inside the
window, and the older sample is `last_before`, with its own time. A channel
with nothing recorded in the window reads `points: 0` with a coverage verdict.
Where the archiver has a word on the channel's state now, it is in
`archiver_says`. The same holds for a labelled (bool or enum) channel in any
read, because it is always read raw.
