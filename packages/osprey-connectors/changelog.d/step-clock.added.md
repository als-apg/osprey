A served machine can read its keyed motion and stamp its posts at a step
clock: `osprey_connectors.simulation.step_clock` counts the ticks of the
serving step, and a scenario that states `clock: passes` selects it while
active, so every read between two ticks reads the same instant. The default,
`wall`, is unchanged.
