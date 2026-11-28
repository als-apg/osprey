`SimulatorView.warm` reads everything a view otherwise reads on first use: each
file that is there, the models, the channel records and the served addresses.
A process that answers requests from the view calls it once as it starts.
`SimulatorView.open` holds one view per directory however the path is spelled.
