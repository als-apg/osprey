A magnet group role of a measurement file (`hcor`, `vcor`, `quad`, `sext`) now
holds only the setpoints that set a magnet: those the model wires to a lattice
element, by `element` or by `slices`. A written input wired with no element on
a member device, such as an input a supply sums into its setpoint, used to be
a member too. A role a registered kind declares is unchanged.
