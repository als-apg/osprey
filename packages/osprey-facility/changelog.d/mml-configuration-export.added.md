`osprey_facility.layers.mml` writes a configuration in the mml format from
the facility description. `configuration.export_configuration` gives every
file of it for one ring and mode of a facility folder. `generate` forms the
start-up state, the data files, the stage files and the write files from the
model and an ownership table, `lattice` adds the parts that come from the
deck, `record` reads and writes MATLAB values as typed JSON, and `state`
reads and writes a state record whole or as a chain of deltas. The MATLAB
files the layer ships record a running session in the same form, so a
generated configuration can be compared with a recorded one value by value.
