A pulsed magnet of a turn-by-turn ring states its designed setting: `start` in
a `pulsed_kick` record's engine block is the value the record holds from boot
and after a reset, in the record's own unit, until a write or a scenario
replaces it. The trajectory response matrix tracks its particle with every
pulsed magnet at its `start`, so a ring whose launch needs the kick to pass the
first turn is answered. Unstated, a record starts at 0 and the response is
computed without pulsed kicks, as before.
