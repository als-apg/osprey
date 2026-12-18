A `Composite` built with `streams=True` posts each waveform whose seed states
`stream` at its rate: the post is a deadline, is emitted, and is counted, and
`Composite.stream_posts` returns the count. The seeded archive
history leaves out a channel whose seed states `counts`.
