`SimulatorView.warm` reads everything a view otherwise reads on first use: each
file that is there, the models, the channel records and the served addresses.
`SimulatorView.warm_project` is the call a process that answers requests from
the view makes once as it starts: it warms the view the process holds, and
waits once, two seconds at most, for a view written in the last two seconds,
which is not held before then. A view still being rewritten after that wait, or
dated ahead of the host's clock, is read again by its next caller. `SimulatorView.open` holds one view per directory however the
path is spelled, gives the view the resolved path, and lets go of the view of a
directory that a moved link no longer names.
