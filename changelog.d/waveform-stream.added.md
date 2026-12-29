A waveform seed in `simulation/seeds.yaml` may state `stream`, and the served
virtual accelerator then posts the waveform `rate_hz` times a second at an
unchanged value, as a detector posts each frame it acquires. `enable` names
the bool channel that switches the posts, and an int channel whose seed states
`counts` reads their number, which is also the `uniqueId` of the array on
PVAccess.
